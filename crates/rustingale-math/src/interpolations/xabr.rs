//! Generic XABR (SABR-family) smile interpolation framework matching
//! `ql/math/interpolations/xabrinterpolation.hpp` and `ql/termstructures/volatility/volatilitytype.hpp`.

use crate::array::Array;
use crate::distributions::CumulativeNormalDistribution;
use crate::interpolations::interpolation::{GridData, InterpolationImpl};
use crate::optimization::{
    CostFunction, EndCriteria, EndCriteriaType, LevenbergMarquardt, NoConstraint,
    OptimizationMethod, Problem, ProjectedCostFunction,
};
use crate::randomnumbers::HaltonRsg;
use crate::solvers1d::NewtonSafe;
use rustingale_core::constants::M_PI;
use rustingale_core::{
    Natural, OptionType, QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, Size, Time, ql_require,
};
use std::fmt;
use std::marker::PhantomData;
use std::sync::{Arc, Mutex};

/// Volatility quoting convention (`QuantLib::VolatilityType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum VolatilityType {
    /// Shifted lognormal (Black) volatility.
    #[default]
    ShiftedLognormal,
    /// Normal (Bachelier) volatility.
    Normal,
}

/// Calibration parameter state replacing `(Option<Real>, bool)` fixed-flag pairs.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CalibParam {
    /// Free parameter calibrated by optimization, with optional initial guess.
    Free(Option<Real>),
    /// Parameter held fixed at the given value during calibration.
    Fixed(Real),
}

impl Default for CalibParam {
    fn default() -> Self {
        Self::Free(None)
    }
}

impl CalibParam {
    /// Converts `self` into `(Option<Real>, is_fixed)` parts.
    #[must_use]
    pub const fn into_parts(self) -> (Option<Real>, bool) {
        match self {
            Self::Free(v) => (v, false),
            Self::Fixed(v) => (Some(v), true),
        }
    }
}

impl fmt::Display for VolatilityType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ShiftedLognormal => f.write_str("ShiftedLognormal"),
            Self::Normal => f.write_str("Normal"),
        }
    }
}

#[inline]
fn check_black_parameters(strike: Real, forward: Real, displacement: Real) -> Result<()> {
    ql_require!(
        displacement >= 0.0,
        "displacement ({displacement}) must be non-negative"
    );
    ql_require!(
        strike + displacement >= 0.0,
        "strike + displacement ({strike} + {displacement}) must be non-negative"
    );
    ql_require!(
        forward + displacement > 0.0,
        "forward + displacement ({forward} + {displacement}) must be positive"
    );
    Ok(())
}

/// Derivative of Black-76 formula with respect to `std_dev`
/// (`QuantLib::blackFormulaStdDevDerivative`).
pub(crate) fn black_formula_std_dev_derivative(
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_black_parameters(strike, forward, displacement)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let f = forward + displacement;
    let k = strike + displacement;
    if std_dev == 0.0 || k == 0.0 {
        return Ok(0.0);
    }

    let d1 = (f / k).ln() / std_dev + 0.5 * std_dev;
    Ok(discount * f * CumulativeNormalDistribution::standard().derivative(d1))
}

/// Brenner-Subrahmanyan / Corrado-Miller approximation for Black implied standard deviation.
pub(crate) fn black_formula_implied_std_dev_approximation(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    black_price: Real,
    discount: Real,
    displacement: Real,
) -> Result<Real> {
    check_black_parameters(strike, forward, displacement)?;
    ql_require!(
        black_price >= 0.0,
        "blackPrice ({black_price}) must be non-negative"
    );
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");

    let f = forward + displacement;
    let k = strike + displacement;
    let std_dev = if (k - f).abs() == 0.0 {
        black_price / discount * (2.0 * M_PI).sqrt() / f
    } else {
        let moneyness_delta = option_type.sign() * (f - k);
        let moneyness_delta_2 = 0.5 * moneyness_delta;
        let temp = black_price / discount - moneyness_delta_2;
        let moneyness_delta_pi = moneyness_delta * moneyness_delta / M_PI;
        let temp2 = (temp * temp - moneyness_delta_pi).max(0.0).sqrt();
        (temp + temp2) * (2.0 * M_PI).sqrt() / (f + k)
    };
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    Ok(std_dev)
}

/// Black-76 implied standard deviation (`QuantLib::blackFormulaImpliedStdDev`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub(crate) fn black_formula_implied_std_dev(
    mut option_type: OptionType,
    strike: Real,
    forward: Real,
    mut black_price: Real,
    discount: Real,
    displacement: Real,
    guess: Option<Real>,
    accuracy: Real,
    max_iterations: Natural,
) -> Result<Real> {
    check_black_parameters(strike, forward, displacement)?;
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    ql_require!(
        black_price >= 0.0,
        "option price ({black_price}) must be non-negative"
    );

    let other_option_price = black_price - option_type.sign() * (forward - strike) * discount;
    ql_require!(
        other_option_price >= 0.0,
        "negative put/call price ({other_option_price}) implied by put-call parity"
    );

    if option_type == OptionType::Put && strike > forward {
        option_type = OptionType::Call;
        black_price = other_option_price;
    } else if option_type == OptionType::Call && strike < forward {
        option_type = OptionType::Put;
        black_price = other_option_price;
    }

    let k = strike + displacement;
    let f = forward + displacement;
    let init_guess = match guess {
        Some(g) => {
            ql_require!(g >= 0.0, "stdDev guess ({g}) must be non-negative");
            g
        }
        None => black_formula_implied_std_dev_approximation(
            option_type,
            k,
            f,
            black_price,
            discount,
            0.0,
        )?,
    };

    let half_option_type = 0.5 * option_type.sign();
    let signed_strike = option_type.sign() * k;
    let signed_forward = option_type.sign() * f;
    let undiscounted_price = black_price / discount;
    let signed_moneyness = option_type.sign() * (f / k).ln();
    let n_dist = CumulativeNormalDistribution::standard();

    let f_obj = |std_dev: Real| -> Real {
        if std_dev == 0.0 {
            return (signed_forward - signed_strike).max(0.0) - undiscounted_price;
        }
        let temp = half_option_type * std_dev;
        let d = signed_moneyness / std_dev;
        let signed_d1 = d + temp;
        let signed_d2 = d - temp;
        let res =
            signed_forward * n_dist.value(signed_d1) - signed_strike * n_dist.value(signed_d2);
        res.max(0.0) - undiscounted_price
    };

    let df_obj = |std_dev: Real| -> Real {
        let signed_d1 = signed_moneyness / std_dev + half_option_type * std_dev;
        signed_forward * n_dist.derivative(signed_d1)
    };

    let mut solver = NewtonSafe::new();
    solver.set_max_evaluations(max_iterations as Size);
    let std_dev = solver.solve_with_bracket((f_obj, df_obj), accuracy, init_guess, 0.0, 24.0)?;
    ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
    Ok(std_dev)
}

/// Evaluatable volatility smile model instance created by [`XabrSpecs`].
pub trait XabrModelInstance: Send + Sync {
    /// Evaluates the implied volatility at `strike` for `volatility_type`.
    fn volatility(&self, strike: Real, volatility_type: VolatilityType) -> Result<Real>;

    /// Clones this model instance into a boxed trait object.
    fn clone_box(&self) -> Box<dyn XabrModelInstance>;
}

/// Parameterization trait for XABR-style smile interpolations (`SABRSpecs`, `NoArbSabrSpecs`, `ZabrSpecs`).
pub trait XabrSpecs: Send + Sync + Clone + Default + 'static {
    /// Number of model parameters.
    fn dimension(&self) -> Size;

    /// Populates `params` defaults for `None` entries and adjusts `param_is_fixed`.
    fn default_values(
        &self,
        params: &mut [Option<Real>],
        resolved: &mut Vec<Real>,
        param_is_fixed: &mut [bool],
        forward: Real,
        expiry_time: Time,
        add_params: &[Real],
    );

    /// Produces a randomized starting guess from a Halton draw `r`.
    fn guess(
        &self,
        values: &mut Array,
        param_is_fixed: &[bool],
        forward: Real,
        expiry_time: Time,
        r: &[Real],
        add_params: &[Real],
    );

    /// Maps constrained model parameters `y` to unconstrained optimizer coordinates `x`.
    fn inverse(&self, y: &Array, param_is_fixed: &[bool], params: &[Real], forward: Real) -> Array;

    /// Maps unconstrained optimizer coordinates `x` to constrained model parameters `y`.
    fn direct(&self, x: &Array, param_is_fixed: &[bool], params: &[Real], forward: Real) -> Array;

    /// Calibration weight for strike `strike` and ATM/point `std_dev`.
    fn weight(
        &self,
        strike: Real,
        forward: Real,
        std_dev: Real,
        add_params: &[Real],
    ) -> Result<Real>;

    /// Constructs a model instance for the given parameters.
    fn instance(
        &self,
        t: Time,
        forward: Real,
        params: &[Real],
        add_params: &[Real],
    ) -> Result<Box<dyn XabrModelInstance>>;
}

/// Calibrated parameter state for XABR interpolations (`QuantLib::detail::XABRCoeffHolder`).
pub struct XabrCoeffHolder {
    /// Option expiry time.
    pub t: Time,
    /// Forward rate/price.
    pub forward: Real,
    /// Calibrated model parameters.
    pub params: Vec<Real>,
    /// Fixed-parameter mask.
    pub param_is_fixed: Vec<bool>,
    /// Normalized strike weights used in calibration.
    pub weights: Vec<Real>,
    /// RMS calibration error.
    pub error: Option<Real>,
    /// Max absolute calibration error.
    pub max_error: Option<Real>,
    /// Optimization termination reason.
    pub end_criteria: EndCriteriaType,
    /// Additional model parameters (e.g. shift).
    pub add_params: Vec<Real>,
    pub(crate) model_instance: Box<dyn XabrModelInstance>,
}

impl Clone for XabrCoeffHolder {
    fn clone(&self) -> Self {
        Self {
            t: self.t,
            forward: self.forward,
            params: self.params.clone(),
            param_is_fixed: self.param_is_fixed.clone(),
            weights: self.weights.clone(),
            error: self.error,
            max_error: self.max_error,
            end_criteria: self.end_criteria,
            add_params: self.add_params.clone(),
            model_instance: self.model_instance.clone_box(),
        }
    }
}

impl fmt::Debug for XabrCoeffHolder {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XabrCoeffHolder")
            .field("t", &self.t)
            .field("forward", &self.forward)
            .field("params", &self.params)
            .field("error", &self.error)
            .field("max_error", &self.max_error)
            .field("end_criteria", &self.end_criteria)
            .finish_non_exhaustive()
    }
}

struct XabrError<M: XabrSpecs> {
    x_vals: Vec<Real>,
    y_vals: Vec<Real>,
    weights: Vec<Real>,
    t: Time,
    forward: Real,
    param_is_fixed: Vec<bool>,
    fixed_params: Vec<Real>,
    add_params: Vec<Real>,
    volatility_type: VolatilityType,
    _marker: PhantomData<M>,
}

impl<M: XabrSpecs> CostFunction for XabrError<M> {
    fn value(&self, x: &Array) -> Result<Real> {
        let specs = M::default();
        let y = specs.direct(x, &self.param_is_fixed, &self.fixed_params, self.forward);
        let inst = specs.instance(self.t, self.forward, y.as_slice(), &self.add_params)?;
        let mut total_error = 0.0;
        for i in 0..self.x_vals.len() {
            let err = inst.volatility(self.x_vals[i], self.volatility_type)? - self.y_vals[i];
            total_error += err * err * self.weights[i];
        }
        Ok(total_error)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let specs = M::default();
        let y = specs.direct(x, &self.param_is_fixed, &self.fixed_params, self.forward);
        let inst = specs.instance(self.t, self.forward, y.as_slice(), &self.add_params)?;
        let mut results = Array::new(self.x_vals.len());
        for i in 0..self.x_vals.len() {
            let err = inst.volatility(self.x_vals[i], self.volatility_type)? - self.y_vals[i];
            results[i] = err * self.weights[i].sqrt();
        }
        Ok(results)
    }
}

/// Generic XABR interpolation implementation (`QuantLib::detail::XABRInterpolationImpl`).
#[derive(Clone)]
pub(crate) struct XabrInterpolationImpl<M: XabrSpecs> {
    pub(crate) grid: GridData,
    pub(crate) coeffs: XabrCoeffHolder,
    end_criteria: EndCriteria,
    opt_method: Arc<Mutex<dyn OptimizationMethod>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
    vega_weighted: bool,
    volatility_type: VolatilityType,
    _marker: PhantomData<M>,
}

impl<M: XabrSpecs> fmt::Debug for XabrInterpolationImpl<M> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("XabrInterpolationImpl")
            .field("coeffs", &self.coeffs)
            .field("vega_weighted", &self.vega_weighted)
            .finish_non_exhaustive()
    }
}

impl<M: XabrSpecs> XabrInterpolationImpl<M> {
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "matches QuantLib API signature"
    )]
    pub(crate) fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        t: Time,
        forward: Real,
        mut params: Vec<Option<Real>>,
        param_is_fixed: Vec<bool>,
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
        add_params: Vec<Real>,
        volatility_type: VolatilityType,
    ) -> Result<Self> {
        let grid = GridData::new(x, y, 1)?;
        let specs = M::default();
        let dim = specs.dimension();

        ql_require!(t > 0.0, "expiry time must be positive: {t} not allowed");
        ql_require!(
            params.len() == dim,
            "wrong number of parameters ({}), should be {dim}",
            params.len()
        );
        ql_require!(
            param_is_fixed.len() == dim,
            "wrong number of fixed parameters flags ({}), should be {dim}",
            param_is_fixed.len()
        );

        let mut fixed_flags = vec![false; dim];
        for i in 0..dim {
            if params[i].is_some() {
                fixed_flags[i] = param_is_fixed[i];
            }
        }
        let mut resolved_params = Vec::with_capacity(dim);
        specs.default_values(
            &mut params,
            &mut resolved_params,
            &mut fixed_flags,
            forward,
            t,
            &add_params,
        );
        let model_instance = specs.instance(t, forward, &resolved_params, &add_params)?;

        let n = grid.len();
        let coeffs = XabrCoeffHolder {
            t,
            forward,
            params: resolved_params,
            param_is_fixed: fixed_flags,
            weights: vec![1.0 / (n as Real); n],
            error: None,
            max_error: None,
            end_criteria: EndCriteriaType::None,
            add_params,
            model_instance,
        };

        let opt_method = opt_method.unwrap_or_else(|| {
            Arc::new(Mutex::new(LevenbergMarquardt::new(
                1.0e-8, 1.0e-8, 1.0e-8, false,
            )))
        });
        let end_criteria = match end_criteria {
            Some(ec) => ec,
            None => EndCriteria::with_all(60_000, 100, 1.0e-8, 1.0e-8, 1.0e-8)?,
        };

        Ok(Self {
            grid,
            coeffs,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
            vega_weighted,
            volatility_type,
            _marker: PhantomData,
        })
    }

    fn update_model_instance(&mut self) -> Result<()> {
        self.coeffs.model_instance = M::default().instance(
            self.coeffs.t,
            self.coeffs.forward,
            &self.coeffs.params,
            &self.coeffs.add_params,
        )?;
        Ok(())
    }

    fn interpolation_squared_error(&self) -> Result<Real> {
        let mut total_error = 0.0;
        for i in 0..self.grid.len() {
            let err = self.value(self.grid.x[i])? - self.grid.y[i];
            total_error += err * err * self.coeffs.weights[i];
        }
        Ok(total_error)
    }

    fn interpolation_error(&self) -> Result<Real> {
        let n = self.grid.len();
        let sq = self.interpolation_squared_error()?;
        let denom = if n == 1 { 1.0 } else { (n - 1) as Real };
        Ok(((n as Real) * sq / denom).sqrt())
    }

    fn interpolation_max_error(&self) -> Result<Real> {
        let mut max_error = QL_MIN_REAL;
        for i in 0..self.grid.len() {
            let err = (self.value(self.grid.x[i])? - self.grid.y[i]).abs();
            max_error = max_error.max(err);
        }
        Ok(max_error)
    }
}

impl<M: XabrSpecs> InterpolationImpl for XabrInterpolationImpl<M> {
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn update(&mut self) -> Result<()> {
        self.update_model_instance()?;
        let specs = M::default();

        if self.vega_weighted {
            let mut weights = Vec::with_capacity(self.grid.len());
            let mut weights_sum = 0.0;
            for i in 0..self.grid.len() {
                let y = self.grid.y[i];
                let std_dev = (y * y * self.coeffs.t).sqrt();
                let w = specs.weight(
                    self.grid.x[i],
                    self.coeffs.forward,
                    std_dev,
                    &self.coeffs.add_params,
                )?;
                weights.push(w);
                weights_sum += w;
            }
            for w in &mut weights {
                *w /= weights_sum;
            }
            self.coeffs.weights = weights;
        }

        if self.coeffs.param_is_fixed.iter().all(|&f| f) {
            self.coeffs.error = Some(self.interpolation_error()?);
            self.coeffs.max_error = Some(self.interpolation_max_error()?);
            self.coeffs.end_criteria = EndCriteriaType::None;
            return Ok(());
        }

        let dim = specs.dimension();
        let free_parameters = self.coeffs.param_is_fixed.iter().filter(|&&f| !f).count();
        let mut halton = HaltonRsg::with_seed(free_parameters, 42)?;

        let cost_function = XabrError::<M> {
            x_vals: self.grid.x.clone(),
            y_vals: self.grid.y.clone(),
            weights: self.coeffs.weights.clone(),
            t: self.coeffs.t,
            forward: self.coeffs.forward,
            param_is_fixed: self.coeffs.param_is_fixed.clone(),
            fixed_params: self.coeffs.params.clone(),
            add_params: self.coeffs.add_params.clone(),
            volatility_type: self.volatility_type,
            _marker: PhantomData,
        };

        let mut guess = Array::from_slice(&self.coeffs.params);
        let mut iterations = 0;
        let mut best_error = QL_MAX_REAL;
        let mut best_parameters = Array::new(dim);
        let mut tmp_interp_error;

        loop {
            if iterations > 0 {
                let seq = halton.next_sequence().value.clone();
                specs.guess(
                    &mut guess,
                    &self.coeffs.param_is_fixed,
                    self.coeffs.forward,
                    self.coeffs.t,
                    &seq,
                    &self.coeffs.add_params,
                );
                for i in 0..dim {
                    if self.coeffs.param_is_fixed[i] {
                        guess[i] = self.coeffs.params[i];
                    }
                }
            }

            let inv_guess = specs.inverse(
                &guess,
                &self.coeffs.param_is_fixed,
                &self.coeffs.params,
                self.coeffs.forward,
            );
            let projected_fn = ProjectedCostFunction::new(
                &cost_function,
                &inv_guess,
                self.coeffs.param_is_fixed.clone(),
            )?;
            let projected_guess = projected_fn.projection().project(&inv_guess);
            let constraint = NoConstraint;
            let mut problem = Problem::new(&projected_fn, &constraint, projected_guess?);

            let tmp_end_criteria = {
                let mut method = self.opt_method.lock().map_err(|_| {
                    QlError::InvalidOperation("optimizer mutex poisoned".to_string())
                })?;
                method.minimize(&mut problem, &self.end_criteria)?
            };

            let transf_result = projected_fn.projection().include(problem.current_value())?;
            let result = specs.direct(
                &transf_result,
                &self.coeffs.param_is_fixed,
                &self.coeffs.params,
                self.coeffs.forward,
            );

            self.coeffs.params = result.as_slice().to_vec();
            self.update_model_instance()?;
            tmp_interp_error = if self.use_max_error {
                self.interpolation_max_error()?
            } else {
                self.interpolation_error()?
            };

            if tmp_interp_error < best_error {
                best_error = tmp_interp_error;
                best_parameters = result;
                self.coeffs.end_criteria = tmp_end_criteria;
            }

            iterations += 1;
            if iterations >= self.max_guesses || tmp_interp_error <= self.error_accept {
                break;
            }
        }

        self.coeffs.params = best_parameters.as_slice().to_vec();
        self.update_model_instance()?;
        self.coeffs.error = Some(self.interpolation_error()?);
        self.coeffs.max_error = Some(self.interpolation_max_error()?);
        Ok(())
    }

    fn x_min(&self) -> Real {
        self.grid.x_min()
    }

    fn x_max(&self) -> Real {
        self.grid.x_max()
    }

    fn x_values(&self) -> &[Real] {
        &self.grid.x
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.grid.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        self.coeffs
            .model_instance
            .volatility(x, self.volatility_type)
    }

    fn primitive(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "XABR primitive not implemented".to_string(),
        ))
    }

    fn derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "XABR derivative not implemented".to_string(),
        ))
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "XABR secondDerivative not implemented".to_string(),
        ))
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}
