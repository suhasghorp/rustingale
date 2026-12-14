//! Hull-White model with time-dependent speed and volatility
//! (`ql/experimental/shortrate/generalizedhullwhite.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, DiscountFactor, OptionType, QlError, Rate, Real, Result, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_math::interpolations::{Extrapolator, Interpolation, Interpolator, LinearFlat};
use rustingale_math::optimization::{Constraint, NoConstraint, PositiveConstraint};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::{Lattice, TrinomialTree};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::calibration::{
    AffineModel, CalibratedModel, CalibratedModelBase, CalibrationResult, Parameter, ParameterImpl,
    ShortRateModel, TermStructureConsistentModel, TermStructureFittingParameter,
};
use rustingale_models::shortrate::{
    OneFactorAffineModel, OneFactorModel, OneFactorShortRateDynamics, OneFactorShortRateTree,
};
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::{Date, Frequency, TimeGrid};

use super::GeneralizedOrnsteinUhlenbeckProcess;

/// Steps per year, and the most steps, of the numerical integrals.
const STEPS_PER_YEAR: Real = 365.0;
const MAX_STEPS: Real = 2000.0;

/// Widest range searched for the fitting parameter at each step of a tree.
const FITTING_RANGE: Real = 50.0;

/// The function of the short rate that reverts to a mean, and its inverse:
/// the logarithm and the exponential for a Black-Karasinski model.
#[derive(Clone)]
pub struct RateTransform {
    function: Arc<dyn Fn(Rate) -> Real + Send + Sync>,
    inverse: Arc<dyn Fn(Real) -> Rate + Send + Sync>,
}

impl std::fmt::Debug for RateTransform {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RateTransform").finish_non_exhaustive()
    }
}

impl RateTransform {
    /// A function and its inverse.
    pub fn new(
        function: impl Fn(Rate) -> Real + Send + Sync + 'static,
        inverse: impl Fn(Real) -> Rate + Send + Sync + 'static,
    ) -> Self {
        Self {
            function: Arc::new(function),
            inverse: Arc::new(inverse),
        }
    }

    /// The natural logarithm, for rates that stay positive.
    pub fn logarithm() -> Self {
        Self::new(Rate::ln, Real::exp)
    }
}

/// Parameter interpolated between values at given times
/// (`QuantLib::InterpolationParameter`).
struct InterpolatedParameter {
    times: Vec<Time>,
    interpolator: Arc<dyn Interpolator>,
}

impl InterpolatedParameter {
    fn curve(&self, values: &Array) -> Result<Interpolation> {
        let mut curve = self
            .interpolator
            .interpolate(self.times.clone(), values.as_slice().to_vec())?;
        curve.enable_extrapolation();
        Ok(curve)
    }
}

impl ParameterImpl for InterpolatedParameter {
    fn value(&self, params: &Array, t: Time) -> Real {
        self.curve(params)
            .and_then(|curve| curve.value(t))
            .unwrap_or(Real::NAN)
    }
}

/// The speed `a` and the volatility `sigma` as functions of time, with the
/// integrals of Gurrieri, Nakabayashi and Wong, "Calibration Methods of
/// Hull-White Model" (2009).
#[derive(Clone)]
struct Coefficients {
    speed: Interpolation,
    volatility: Interpolation,
}

impl Coefficients {
    /// The integral of the speed, from a fixed time.
    fn exponent(&self, t: Time) -> Result<Real> {
        self.speed.primitive(t)
    }

    /// Number of steps and half the step between two times.
    fn steps(start: Time, end: Time) -> (Real, Time) {
        let n = ((end - start) * STEPS_PER_YEAR)
            .clamp(1.0, MAX_STEPS)
            .floor();
        (n, 0.5 * (end - start) / n)
    }

    /// Simpson's rule between two times.
    fn integrate(start: Time, end: Time, f: impl Fn(Time) -> Result<Real>) -> Result<Real> {
        let (n, half) = Self::steps(start, end);
        let mut total = 0.0;
        let mut left = f(start)?;
        let mut i = 0.0;
        while i < n {
            let t = start + 2.0 * half * i;
            let right = f(t + 2.0 * half)?;
            total += left + 4.0 * f(t + half)? + right;
            left = right;
            i += 1.0;
        }
        Ok(total * half / 3.0)
    }

    /// Sensitivity of a bond to the short rate, equations (30) and (31).
    fn b(&self, start: Time, end: Time) -> Result<Real> {
        let from = self.exponent(start)?;
        Self::integrate(start, end, |t| Ok((from - self.exponent(t)?).exp()))
    }

    /// Variance of the short rate, equation (37).
    fn variance(&self, start: Time, end: Time) -> Result<Real> {
        let to = self.exponent(end)?;
        Self::integrate(start, end, |t| {
            let vol = self.volatility.value(t)? * (self.exponent(t)? - to).exp();
            Ok(vol * vol)
        })
    }

    /// Excess of the expected short rate over the forward one: the integral
    /// to `t` of the variance, reduced by the reversion from then on.
    fn convexity(&self, t: Time) -> Result<Real> {
        let to = self.exponent(t)?;
        let decay = |u: Time| -> Result<Real> { Ok((to - self.exponent(u)?).exp()) };
        // both integrals are over u and v < u; taking v last, backwards, they
        // need a single pass
        let (n, half) = Self::steps(0.0, t);
        let weight = |u: Time| -> Result<Real> {
            let vol = self.volatility.value(u)? / decay(u)?;
            Ok(vol * vol)
        };
        let half_step = |u: Time| -> Result<Real> {
            Ok((decay(u - half)? + 4.0 * decay(u - 0.5 * half)? + decay(u)?) * half / 6.0)
        };
        let mut tail = 0.0;
        let mut right = 0.0;
        let mut total = 0.0;
        let mut i = n;
        while i > 0.0 {
            let end = 2.0 * half * i;
            tail += half_step(end)?;
            let middle = weight(end - half)? * tail;
            tail += half_step(end - half)?;
            let left = weight(end - 2.0 * half)? * tail;
            total += left + 4.0 * middle + right;
            right = left;
            i -= 1.0;
        }
        Ok(total * half / 3.0)
    }
}

/// Hull-White model with speed and volatility interpolated between dates
/// (`QuantLib::GeneralizedHullWhite`).
///
/// The short rate `r` follows `df(r) = (theta(t) - a(t) f(r)) dt + sigma(t)
/// dW`, where `f` is the identity unless a [`RateTransform`] is
/// [given](Self::with_transform), and `theta` fits the model to a curve.
///
/// With a transform there are only trees: the prices of bonds and of their
/// options are errors, as are the dynamics. C++ returns there the prices for
/// the identity.
///
/// The integrals follow Simpson's rule throughout. C++ takes the integrand of
/// `B` at the end of each step, and the speed after it in the variance, so
/// its values differ by some hundredths of a percent.
#[derive(Clone)]
pub struct GeneralizedHullWhite {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    shapes: [Arc<InterpolatedParameter>; 2],
    coefficients: Coefficients,
    transform: Option<RateTransform>,
}

impl std::fmt::Debug for GeneralizedHullWhite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneralizedHullWhite")
            .field("params", &self.base.params())
            .field("has_transform", &self.transform.is_some())
            .finish_non_exhaustive()
    }
}

impl GeneralizedHullWhite {
    /// Model fitted to `term_structure`, with the `speeds` and `volatilities`
    /// at the dates given, linear between them and flat outside.
    ///
    /// # Errors
    /// Returns an error if there are no dates, they don't increase, the sizes
    /// differ, or a volatility isn't positive.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        speeds: &[(Date, Real)],
        volatilities: &[(Date, Real)],
    ) -> Result<Self> {
        let linear = || Arc::new(LinearFlat) as Arc<dyn Interpolator>;
        Self::with_interpolators(term_structure, speeds, volatilities, linear(), linear())
    }

    /// Model with other interpolations of the speed and of the volatility.
    ///
    /// # Errors
    /// As [`new`](Self::new).
    pub fn with_interpolators(
        term_structure: Arc<dyn YieldTermStructure>,
        speeds: &[(Date, Real)],
        volatilities: &[(Date, Real)],
        speed_interpolator: Arc<dyn Interpolator>,
        volatility_interpolator: Arc<dyn Interpolator>,
    ) -> Result<Self> {
        let argument = |nodes: &[(Date, Real)],
                        interpolator: Arc<dyn Interpolator>,
                        constraint: Arc<dyn Constraint>| {
            let shape = Arc::new(InterpolatedParameter {
                times: nodes
                    .iter()
                    .map(|&(date, _)| term_structure.time_from_reference(date))
                    .collect(),
                interpolator,
            });
            let values = Array::from_iter(nodes.iter().map(|&(_, value)| value));
            let curve = shape.curve(&values)?;
            let parameter = Parameter::with_params(
                values,
                Arc::clone(&shape) as Arc<dyn ParameterImpl>,
                constraint,
            )?;
            Ok::<_, QlError>((parameter, shape, curve))
        };
        let (a, a_shape, speed) = argument(speeds, speed_interpolator, Arc::new(NoConstraint))?;
        let (sigma, sigma_shape, volatility) = argument(
            volatilities,
            volatility_interpolator,
            Arc::new(PositiveConstraint),
        )?;
        let mut base = CalibratedModelBase::new(2);
        base.set_argument(0, a)?;
        base.set_argument(1, sigma)?;
        Ok(Self {
            base,
            term_structure,
            shapes: [a_shape, sigma_shape],
            coefficients: Coefficients { speed, volatility },
            transform: None,
        })
    }

    /// The plain Hull-White model, with a constant speed and volatility.
    ///
    /// # Errors
    /// Returns an error if the volatility isn't positive.
    pub fn constant(
        term_structure: Arc<dyn YieldTermStructure>,
        speed: Real,
        volatility: Real,
    ) -> Result<Self> {
        let today = term_structure.reference_date();
        Self::new(term_structure, &[(today, speed)], &[(today, volatility)])
    }

    /// Makes `transform` of the short rate revert to a mean, instead of the
    /// rate itself.
    #[must_use]
    pub fn with_transform(mut self, transform: RateTransform) -> Self {
        self.transform = Some(transform);
        self
    }

    /// The speed of reversion at time 0.
    pub fn a(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// The volatility at time 0.
    pub fn sigma(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// The speed of reversion at time `t`.
    ///
    /// # Errors
    /// Returns an error if it cannot be interpolated.
    pub fn speed(&self, t: Time) -> Result<Real> {
        self.coefficients.speed.value(t)
    }

    /// The volatility at time `t`.
    ///
    /// # Errors
    /// Returns an error if it cannot be interpolated.
    pub fn volatility(&self, t: Time) -> Result<Real> {
        self.coefficients.volatility.value(t)
    }

    /// Which parameters to keep fixed to calibrate the volatilities alone.
    pub fn fixed_reversion(&self) -> Vec<bool> {
        self.base
            .arguments()
            .iter()
            .enumerate()
            .flat_map(|(i, argument)| std::iter::repeat_n(i == 0, argument.size()))
            .collect()
    }

    fn require_identity(&self) -> Result<()> {
        ql_require!(
            self.transform.is_none(),
            "only trees are available if the model has a function of the short rate"
        );
        Ok(())
    }

    fn forward_rate(&self, t: Time) -> Result<Rate> {
        Ok(self
            .term_structure
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, false)?
            .rate())
    }

    fn process(&self) -> Arc<GeneralizedOrnsteinUhlenbeckProcess> {
        let function = |curve: &Interpolation| {
            let curve = curve.clone();
            Arc::new(move |t| curve.value(t).unwrap_or(Real::NAN))
        };
        Arc::new(GeneralizedOrnsteinUhlenbeckProcess::new(
            function(&self.coefficients.speed),
            function(&self.coefficients.volatility),
            0.0,
            0.0,
        ))
    }
}

/// Short-rate dynamics of a [`GeneralizedHullWhite`] model
/// (`QuantLib::GeneralizedHullWhite::Dynamics`): `f(r) = x + phi(t)`.
#[derive(Debug, Clone)]
pub struct GeneralizedHullWhiteDynamics {
    process: Arc<GeneralizedOrnsteinUhlenbeckProcess>,
    fitting: Parameter,
    transform: Option<RateTransform>,
}

impl OneFactorShortRateDynamics for GeneralizedHullWhiteDynamics {
    fn variable(&self, t: Time, r: Rate) -> Real {
        let y = self.transform.as_ref().map_or(r, |f| (f.function)(r));
        y - self.fitting.value(t)
    }

    fn short_rate(&self, t: Time, x: Real) -> Rate {
        let y = x + self.fitting.value(t);
        self.transform.as_ref().map_or(y, |f| (f.inverse)(y))
    }

    fn process(&self) -> Arc<dyn StochasticProcess1D> {
        Arc::clone(&self.process) as Arc<dyn StochasticProcess1D>
    }
}

/// The expected short rate, for a model without transform
/// (`QuantLib::GeneralizedHullWhite::FittingParameter`, which is only right
/// for constant parameters).
struct ExpectedRate(GeneralizedHullWhite);

impl ParameterImpl for ExpectedRate {
    fn value(&self, _params: &Array, t: Time) -> Real {
        let model = &self.0;
        model
            .forward_rate(t)
            .and_then(|forward| Ok(forward + model.coefficients.convexity(t)?))
            .unwrap_or(Real::NAN)
    }
}

impl CalibratedModel for GeneralizedHullWhite {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let curve = |i: usize| self.shapes[i].curve(self.base.arguments()[i].params());
        self.coefficients = Coefficients {
            speed: curve(0)?,
            volatility: curve(1)?,
        };
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl TermStructureConsistentModel for GeneralizedHullWhite {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ShortRateModel for GeneralizedHullWhite {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        let phi = TermStructureFittingParameter::new(Arc::clone(&self.term_structure));
        let process = self.process();
        let trinomial = TrinomialTree::new(process.as_ref(), grid.clone(), false)?;
        let dynamics = GeneralizedHullWhiteDynamics {
            process,
            fitting: phi.as_parameter().clone(),
            transform: self.transform.clone(),
        };
        let tree = OneFactorShortRateTree::new(trinomial, Arc::new(dynamics))?;
        let fitting = phi
            .numerical_impl()
            .ok_or_else(|| QlError::InvalidOperation("expected numerical fitting impl".into()))?;
        fitting.reset();

        let rate = |y: Real| self.transform.as_ref().map_or(y, |f| (f.inverse)(y));
        let mut value = 1.0;
        for i in 0..grid.len().saturating_sub(1) {
            let discount = self.term_structure.discount_time(grid[i + 1], false)?;
            let state_prices = tree.state_prices(i)?;
            let dt = grid.dt(i);
            let mut solver = Brent::new();
            solver.set_max_evaluations(2000);
            value = solver.solve_with_bracket(
                |theta| {
                    let bond: Real = (0..tree.size(i))
                        .map(|j| {
                            state_prices[j] * (-rate(theta + tree.underlying(i, j)) * dt).exp()
                        })
                        .sum();
                    discount - bond
                },
                1e-8,
                value,
                -FITTING_RANGE,
                FITTING_RANGE,
            )?;
            fitting.set(grid[i], value);
        }
        Ok(Arc::new(tree))
    }
}

impl OneFactorModel for GeneralizedHullWhite {
    /// The dynamics of the model (C++ `HWdynamics`, which takes the speed and
    /// the volatility at time 0 for all times).
    fn dynamics(&self) -> Result<Arc<dyn OneFactorShortRateDynamics>> {
        self.require_identity()?;
        Ok(Arc::new(GeneralizedHullWhiteDynamics {
            process: self.process(),
            fitting: Parameter::new(
                0,
                Arc::new(ExpectedRate(self.clone())),
                Arc::new(NoConstraint),
            ),
            transform: None,
        }))
    }
}

impl AffineModel for GeneralizedHullWhite {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        self.term_structure.discount_time(t, false)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(!factors.is_empty(), "discount_bond requires the short rate");
        self.discount_bond_rate(now, maturity, factors[0])
    }

    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        self.discount_bond_option_with_start(option_type, strike, maturity, maturity, bond_maturity)
    }

    /// C++ takes the bond as if it started at the option's maturity.
    fn discount_bond_option_with_start(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_start: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        self.require_identity()?;
        let b = self.coefficients.b(maturity, bond_maturity)?
            - self.coefficients.b(maturity, bond_start)?;
        let std_dev = b * self.coefficients.variance(0.0, maturity)?.sqrt();
        let forward = self.term_structure.discount_time(bond_maturity, false)?;
        let strike = self.term_structure.discount_time(bond_start, false)? * strike;
        black_formula(option_type, strike, forward, std_dev, 1.0, 0.0)
    }
}

impl OneFactorAffineModel for GeneralizedHullWhite {
    /// Equation (43).
    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let b = self.b_factor(t, maturity)?;
        let exponent =
            b * self.forward_rate(t)? - 0.5 * b * b * self.coefficients.variance(0.0, t)?;
        Ok(
            exponent.exp() * self.term_structure.discount_time(maturity, false)?
                / self.term_structure.discount_time(t, false)?,
        )
    }

    fn b_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        self.require_identity()?;
        self.coefficients.b(t, maturity)
    }
}
