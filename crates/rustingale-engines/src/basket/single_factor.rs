//! Baskets whose assets are all driven by one Brownian motion
//! (`ql/pricingengines/basket/singlefactorbsmbasketengine.{hpp,cpp}`).

use std::cell::Cell;
use std::sync::Arc;

use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, QL_EPSILON, QlError, Real, Result, Size, StrikedPayoff,
    StrikedTypePayoff, close_enough, ql_require,
};
use rustingale_instruments::{BasketOption, BasketType, OptionResults, PricingEngine};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::solvers1d::{Brent, Halley, Newton, Ridder};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::extractor;
use crate::vanilla::expired_results;

/// The root-finding method of [`SumExponentialsRootSolver::root`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SumExponentialsStrategy {
    /// Ridder's method.
    Ridder,
    /// Newton's method.
    Newton,
    /// Brent's method.
    Brent,
    /// Halley's method.
    Halley,
}

/// Solves `sum_i a_i exp(sig_i x) = K` for `x` (C++
/// `detail::SumExponentialsRootSolver`), counting the evaluations of the
/// function and its derivatives.
#[derive(Debug)]
pub struct SumExponentialsRootSolver {
    a: Vec<Real>,
    sig: Vec<Real>,
    k: Real,
    f_ctr: Cell<Size>,
    f_prime_ctr: Cell<Size>,
    f_double_prime_ctr: Cell<Size>,
}

impl SumExponentialsRootSolver {
    /// The equation `sum_i a_i exp(sig_i x) = k`.
    ///
    /// # Errors
    /// Returns an error if `a` and `sig` differ in length.
    pub fn new(a: Vec<Real>, sig: Vec<Real>, k: Real) -> Result<Self> {
        ql_require!(a.len() == sig.len(), "Arrays must have the same size");
        Ok(Self {
            a,
            sig,
            k,
            f_ctr: Cell::new(0),
            f_prime_ctr: Cell::new(0),
            f_double_prime_ctr: Cell::new(0),
        })
    }

    fn sum(&self, x: Real, power: i32) -> Real {
        self.a
            .iter()
            .zip(&self.sig)
            .map(|(a, s)| a * s.powi(power) * (s * x).exp())
            .sum()
    }

    /// `sum_i a_i exp(sig_i x) - k`.
    pub fn value(&self, x: Real) -> Real {
        self.f_ctr.set(self.f_ctr.get() + 1);
        self.a
            .iter()
            .zip(&self.sig)
            .map(|(a, s)| a * (s * x).exp())
            .sum::<Real>()
            - self.k
    }

    /// The first derivative.
    pub fn derivative(&self, x: Real) -> Real {
        self.f_prime_ctr.set(self.f_prime_ctr.get() + 1);
        self.sum(x, 1)
    }

    /// The second derivative.
    pub fn second_derivative(&self, x: Real) -> Real {
        self.f_double_prime_ctr
            .set(self.f_double_prime_ctr.get() + 1);
        self.a
            .iter()
            .zip(&self.sig)
            .map(|(a, s)| a * (s * s) * (s * x).exp())
            .sum()
    }

    /// The number of function evaluations so far.
    pub fn function_count(&self) -> Size {
        self.f_ctr.get()
    }

    /// The number of first-derivative evaluations so far.
    pub fn derivative_count(&self) -> Size {
        self.f_prime_ctr.get()
    }

    /// The number of second-derivative evaluations so far.
    pub fn second_derivative_count(&self) -> Size {
        self.f_double_prime_ctr.get()
    }

    /// The root to accuracy `x_tol`, starting from the linear approximation
    /// clamped to `[-10, 10]`.
    ///
    /// # Errors
    /// Returns an error if some `a_i sig_i` is negative, if all `a_i` are
    /// positive and `k` is not, or if the solver fails.
    pub fn root(&self, x_tol: Real, strategy: SumExponentialsStrategy) -> Result<Real> {
        let attr: Vec<Real> = self.a.iter().zip(&self.sig).map(|(a, s)| a * s).collect();
        ql_require!(
            attr.iter().all(|&x| x >= 0.0),
            "a*sig should not be negative"
        );
        let log_prob = self.a.iter().all(|&x| x > 0.0);
        ql_require!(
            self.k > 0.0 || !log_prob,
            "non-positive strikes only allowed for spread options"
        );

        // linear approximation
        let denom: Real = attr.iter().sum();
        let x_init = if denom.abs() > 1000.0 * QL_EPSILON {
            ((self.k - self.a.iter().sum::<Real>()) / denom).clamp(-10.0, 10.0)
        } else {
            0.0
        };

        let f = |x| self.value(x);
        let df = |x| self.derivative(x);
        let d2f = |x| self.second_derivative(x);
        match strategy {
            SumExponentialsStrategy::Brent => Brent::new().solve_with_step(f, x_tol, x_init, 1.0),
            SumExponentialsStrategy::Newton => {
                Newton::new().solve_with_step((f, df), x_tol, x_init, 1.0)
            }
            SumExponentialsStrategy::Ridder => Ridder::new().solve_with_step(f, x_tol, x_init, 1.0),
            SumExponentialsStrategy::Halley => {
                Halley::new().solve_with_step((f, df, d2f), x_tol, x_init, 1.0)
            }
        }
    }
}

/// The price of `payoff` on `sum_i f_i exp(sigma_i z - sigma_i^2 / 2)`
/// with `z` standard normal, discounted by `discount`, and the root `d`
/// (absent when all `sigma_i` are zero): the core of C++
/// `SingleFactorBsmBasketEngine::calculate`.
pub(super) fn single_factor_price(
    forwards: &[Real],
    std_devs: &[Real],
    payoff: &PlainVanillaPayoff,
    discount: Real,
    x_tol: Real,
) -> Result<(Real, Option<Real>)> {
    // all volatilities zero: the intrinsic value
    if std_devs.iter().all(|&x| close_enough(x, 0.0)) {
        return Ok((discount * payoff.value(forwards.iter().sum()), None));
    }
    let strike = payoff.strike();
    let a = forwards
        .iter()
        .zip(std_devs)
        .map(|(f, s)| f * (-0.5 * (s * s)).exp())
        .collect();
    let d = -SumExponentialsRootSolver::new(a, std_devs.to_vec(), strike)?
        .root(x_tol, SumExponentialsStrategy::Brent)?;
    let n = CumulativeNormalDistribution::standard();
    let cp = match payoff.option_type() {
        OptionType::Call => 1.0,
        OptionType::Put => -1.0,
    };
    let sum = forwards
        .iter()
        .zip(std_devs)
        .fold(-strike * n.value(cp * d), |acc, (f, s)| {
            acc + f * n.value(cp * (d + s))
        });
    Ok((cp * discount * sum, Some(d)))
}

/// The plain-vanilla payoff of a basket, or the C++ error.
pub(super) fn plain_vanilla(payoff: &StrikedPayoff) -> Result<&PlainVanillaPayoff> {
    match payoff {
        StrikedPayoff::PlainVanilla(p) => Ok(p),
        _ => Err(QlError::InvalidArgument(
            "non-plain vanilla payoff given".into(),
        )),
    }
}

/// Prices European options on a weighted sum of Black-Scholes assets
/// driven by a single Brownian motion, exactly (Choi 2018,
/// `QuantLib::SingleFactorBsmBasketEngine`).
///
/// The volatilities may be negative: an asset with a negative volatility
/// moves against the factor. The result carries the root `d` of the
/// exercise boundary as the additional result `"d"`, unless all
/// volatilities are zero.
#[derive(Clone, Debug)]
pub struct SingleFactorBsmBasketEngine {
    processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
    x_tol: Real,
}

impl SingleFactorBsmBasketEngine {
    /// The engine on `processes`, solving to C++'s default accuracy
    /// `1e4 * QL_EPSILON`.
    pub fn new(processes: Vec<Arc<GeneralizedBlackScholesProcess>>) -> Self {
        Self {
            processes,
            x_tol: 1e4 * QL_EPSILON,
        }
    }

    /// Solves for the exercise boundary to accuracy `x_tol`.
    #[must_use]
    pub const fn with_accuracy(mut self, x_tol: Real) -> Self {
        self.x_tol = x_tol;
        self
    }
}

impl PricingEngine<BasketOption> for SingleFactorBsmBasketEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let BasketType::Average { weights } = option.payoff().basket_type() else {
            return Err(QlError::InvalidArgument(
                "average basket payoff expected".into(),
            ));
        };
        let payoff = plain_vanilla(option.payoff().base_payoff())?;
        ql_require!(
            self.processes.len() == weights.len(),
            "wrong number of weights arguments in payoff"
        );
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European exercise"
        );
        let maturity = exercise.last_date()?;
        if maturity < self.processes[0].risk_free_rate().reference_date() {
            return Ok(expired_results());
        }

        let s = extractor::spots(&self.processes);
        let dq = extractor::dividend_discounts(&self.processes, maturity)?;
        let dr0 = extractor::interest_rate_discount(&self.processes, maturity)?;
        let std_devs = extractor::black_std_devs(&self.processes, maturity)?;
        let forwards: Vec<Real> = (0..s.len())
            .map(|i| weights[i] * s[i] * dq[i] / dr0)
            .collect();
        let (value, d) = single_factor_price(&forwards, &std_devs, payoff, dr0, self.x_tol)?;
        let mut results = OptionResults::from_value(value);
        if let Some(d) = d {
            results.additional_results.insert("d".into(), d);
        }
        Ok(results)
    }
}
