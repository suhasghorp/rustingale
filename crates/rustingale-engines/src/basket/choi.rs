//! Choi's engine for European options on baskets and spreads
//! (`ql/pricingengines/basket/choibasketengine.{hpp,cpp}`).

use std::cell::RefCell;
use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;

use rustingale_core::{
    OptionType, QL_EPSILON, QlError, Real, Result, Size, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{BasketOption, BasketType, OptionResults, PricingEngine};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{GaussHermiteIntegration, MultiDimGaussianIntegration};
use rustingale_math::matrix_utilities::{
    HouseholderReflection, HouseholderTransformation, Svd, cholesky_decomposition, get_covariance,
};
use rustingale_math::{Array, Matrix, dot_product, norm2};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::extractor;
use super::single_factor::{plain_vanilla, single_factor_price};
use crate::vanilla::expired_results;

/// `boost::math::sign`.
fn sign(x: Real) -> Real {
    if x > 0.0 {
        1.0
    } else if x < 0.0 {
        -1.0
    } else {
        0.0
    }
}

/// The weights of an average basket, or `[1, -1]` for a spread (C++ turns a
/// spread payoff into an average one).
pub(super) fn average_weights(option: &BasketOption) -> Result<Vec<Real>> {
    match option.payoff().basket_type() {
        BasketType::Average { weights } => Ok(weights.clone()),
        BasketType::Spread => Ok(vec![1.0, -1.0]),
        _ => Err(QlError::InvalidArgument(
            "average or spread basket payoff expected".into(),
        )),
    }
}

/// Prices European options on a weighted sum of correlated Black-Scholes
/// assets (`QuantLib::ChoiBasketEngine`; Choi 2018, "Sum of all
/// Black-Scholes-Merton models").
///
/// The basket is priced exactly along one direction of the covariance by
/// [`super::SingleFactorBsmBasketEngine`]'s formula, and integrated over the
/// other directions by Gauss-Hermite quadrature. `lambda` (default 10) sets
/// the quadrature orders, which are scaled down until their product fits
/// `max_integration_steps` (default unlimited). Spread payoffs are taken as
/// averages with weights 1 and -1.
///
/// With `with_forward_delta` the forward deltas are given as the additional
/// results `"forwardDelta k"`; `with_control_variate` also corrects the value
/// by the quadrature's error on the forwards.
#[derive(Clone, Debug)]
pub struct ChoiBasketEngine {
    processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
    rho: Matrix,
    lambda: Real,
    max_integration_steps: Size,
    calc_fwd_delta: bool,
    control_variate: bool,
}

impl ChoiBasketEngine {
    /// The engine on `processes` correlated by `rho`, with C++'s defaults.
    ///
    /// # Errors
    /// Returns an error if no process is given or `rho` does not match.
    pub fn new(processes: Vec<Arc<GeneralizedBlackScholesProcess>>, rho: Matrix) -> Result<Self> {
        let n = processes.len();
        ql_require!(n > 0, "No Black-Scholes process is given.");
        ql_require!(
            n == rho.rows() && rho.rows() == rho.columns(),
            "process and correlation matrix must have the same size."
        );
        Ok(Self {
            processes,
            rho,
            lambda: 10.0,
            max_integration_steps: Size::MAX,
            calc_fwd_delta: false,
            control_variate: false,
        })
    }

    /// Sets the quadrature scale `lambda`.
    ///
    /// # Errors
    /// Returns an error if `lambda` is not positive.
    pub fn with_lambda(mut self, lambda: Real) -> Result<Self> {
        ql_require!(lambda > 0.0, "lambda must be positive");
        self.lambda = lambda;
        Ok(self)
    }

    /// Caps the product of the quadrature orders.
    #[must_use]
    pub const fn with_max_integration_steps(mut self, steps: Size) -> Self {
        self.max_integration_steps = steps;
        self
    }

    /// Gives the forward deltas.
    #[must_use]
    pub const fn with_forward_delta(mut self) -> Self {
        self.calc_fwd_delta = true;
        self
    }

    /// Corrects the value with the forward deltas as control variate (and
    /// so gives them too).
    #[must_use]
    pub const fn with_control_variate(mut self) -> Self {
        self.calc_fwd_delta = true;
        self.control_variate = true;
        self
    }
}

impl PricingEngine<BasketOption> for ChoiBasketEngine {
    type Results = OptionResults;

    #[expect(
        clippy::too_many_lines,
        clippy::many_single_char_names,
        reason = "C++'s calculate, step by step"
    )]
    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let n = self.processes.len();
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European exercise"
        );
        let maturity = exercise.last_date()?;
        let today = self.processes[0].risk_free_rate().reference_date();
        if maturity < today {
            return Ok(expired_results());
        }
        if maturity == today {
            return extractor::expiry_day_results(&self.processes, option);
        }

        let s = extractor::spots(&self.processes);
        let dq = extractor::dividend_discounts(&self.processes, maturity)?;
        let dr0 = extractor::interest_rate_discount(&self.processes, maturity)?;
        let std_dev: Vec<Real> = extractor::black_variances(&self.processes, maturity)?
            .into_iter()
            .map(|v| v.sqrt().max(QL_EPSILON * QL_EPSILON))
            .collect();
        let fwd = Array::from_vec((0..n).map(|i| s[i] * dq[i] / dr0).collect());

        let weights = average_weights(option)?;
        ql_require!(
            n == weights.len() && n > 1,
            "wrong number of weights arguments in payoff"
        );
        let payoff = plain_vanilla(option.payoff().base_payoff())?;

        let wf = Array::from_vec((0..n).map(|i| weights[i] * fwd[i]).collect());
        let g = &wf / norm2(&wf);

        let sigma = get_covariance(&std_dev, &self.rho)?;
        let mut v_star1 = &sigma * &g;
        v_star1 = &v_star1 / dot_product(&g, &v_star1).sqrt();

        let c = cholesky_decomposition(&sigma, false)?;

        let eps = 100.0 * QL_EPSILON.sqrt();
        // the publication sets tol = 0, PyFENG 0.01
        let tol = 100.0 * QL_EPSILON.sqrt();

        let mut flip = false;
        for i in 0..n {
            if sign(g[i]) * v_star1[i] < tol * std_dev[i] {
                flip = true;
                v_star1[i] = eps * sign(g[i]) * std_dev[i];
            }
        }

        let mut q1 = Array::new(n);
        if flip {
            // q1 = C^-1 v*1
            for i in 0..n {
                let partial: Real = (0..i).map(|j| c[(i, j)] * q1[j]).sum();
                q1[i] = (v_star1[i] - partial) / c[(i, i)];
            }
            v_star1 = &v_star1 / norm2(&q1);
        } else {
            q1 = &c.transpose() * &g;
        }
        q1 = &q1 / norm2(&q1);

        let mut e1 = Array::new(n);
        e1[0] = 1.0;
        let r =
            HouseholderTransformation::new(HouseholderReflection::new(e1).reflection_vector(&q1)?)
                .get_matrix();
        let mut r_2_n = Matrix::zeros(n, n - 1);
        for i in 0..n {
            for j in 1..n {
                r_2_n[(i, j - 1)] = r[(i, j)];
            }
        }

        let svd = Svd::new(&(&c * &r_2_n));
        let (u, sv) = (svd.u(), svd.singular_values());
        let mut v = Matrix::zeros(n, n - 1);
        for i in 0..n - 1 {
            for k in 0..n {
                v[(k, i)] = sv[i] * u[(k, i)];
            }
        }

        let mut n_int_order = vec![0; n - 1];
        let mut lambda = self.lambda;
        let alpha = 1.0 / dot_product(&g, &v_star1).abs();
        loop {
            let int_scale = lambda * alpha;
            for i in 0..n - 1 {
                n_int_order[i] = (1.0 + int_scale * sv[i]).round() as Size;
            }
            lambda *= 0.9;
            ql_require!(
                lambda / self.lambda > 1e-10,
                "can not rescale lambda to fit max integration order"
            );
            let product = n_int_order.iter().fold(1.0, |acc, &o| acc * o as Real);
            if product <= self.max_integration_steps as Real {
                break;
            }
        }

        // the single-factor engine on Black processes with forwards f and
        // constant volatilities v*1 / sqrt(t), as C++ builds them
        let discounts = self
            .processes
            .iter()
            .map(|p| p.risk_free_rate().discount(maturity, false))
            .collect::<Result<Vec<Real>>>()?;
        let single_std_devs = self
            .processes
            .iter()
            .zip(v_star1.iter())
            .map(|(p, vs)| {
                let vol_ts = p.black_volatility();
                let t = vol_ts
                    .day_counter()
                    .year_fraction(vol_ts.reference_date(), maturity);
                let vol = vs / t.sqrt();
                vol * vol_ts.time_from_reference(maturity).sqrt()
            })
            .collect::<Vec<Real>>();

        let vq: Vec<Real> = (0..n)
            .map(|i| 0.5 * (0..n - 1).map(|j| v[(i, j)] * v[(i, j)]).sum::<Real>())
            .collect();

        let ghq = MultiDimGaussianIntegration::new(&n_int_order, |order| {
            Ok(GaussHermiteIntegration::with_order(order)?.into_quadrature())
        })?;
        let norm_factor = PI.powf(-0.5 * n_int_order.len() as Real);

        // the quadrature's integrand cannot fail, so errors are kept aside
        let d_store = RefCell::new(Vec::with_capacity(ghq.weights().len()));
        let failure = RefCell::new(None);
        let bsm_1d_pricer = |z: &Array| -> Real {
            let vz = &v * z;
            let forwards: Vec<Real> = (0..n)
                .map(|i| {
                    let f = (-SQRT_2 * vz[i] - vq[i]).exp() * fwd[i];
                    weights[i] * f * discounts[i] / dr0
                })
                .collect();
            match single_factor_price(&forwards, &single_std_devs, payoff, dr0, 1e4 * QL_EPSILON) {
                Ok((npv, Some(d))) => {
                    d_store.borrow_mut().push(d);
                    (-dot_product(z, z)).exp() * npv
                }
                Ok((_, None)) => {
                    failure.replace(Some(QlError::MissingData(
                        "no exercise boundary at zero volatility".into(),
                    )));
                    0.0
                }
                Err(e) => {
                    failure.replace(Some(e));
                    0.0
                }
            }
        };
        let mut value = ghq.integrate(bsm_1d_pricer) * norm_factor;
        if let Some(e) = failure.into_inner() {
            return Err(e);
        }
        let mut results = OptionResults::from_value(value);

        if self.calc_fwd_delta {
            let put_indicator = match payoff.option_type() {
                OptionType::Call => 0.0,
                OptionType::Put => -1.0,
            };
            let d_store = d_store.into_inner();
            let normal = CumulativeNormalDistribution::standard();
            let row_dot =
                |k: Size, z: &Array| -> Real { (0..n - 1).map(|j| v[(k, j)] * z[j]).sum() };

            let mut fwd_delta = vec![0.0; n];
            for k in 0..n {
                let counter = RefCell::new(0_usize);
                let delta_pricer = |z: &Array| -> Real {
                    let mut i = counter.borrow_mut();
                    let d = d_store[*i];
                    *i += 1;
                    let f = (-SQRT_2 * row_dot(k, z) - vq[k]).exp();
                    (-dot_product(z, z)).exp() * f * normal.value(d + v_star1[k])
                };
                fwd_delta[k] =
                    dr0 * weights[k] * (ghq.integrate(delta_pricer) * norm_factor + put_indicator);
                results
                    .additional_results
                    .insert(format!("forwardDelta {k}"), fwd_delta[k]);
            }

            if self.control_variate {
                let mut correction = 0.0;
                for k in 0..n {
                    let f_hat_pricer = |z: &Array| -> Real {
                        let f = (-SQRT_2 * row_dot(k, z) - vq[k]).exp();
                        (-dot_product(z, z)).exp() * f
                    };
                    let f_hat = ghq.integrate(f_hat_pricer) * norm_factor;
                    correction += fwd_delta[k] * fwd[k] * (f_hat - 1.0);
                }
                value -= correction;
                results.value = value;
            }
        }
        Ok(results)
    }
}
