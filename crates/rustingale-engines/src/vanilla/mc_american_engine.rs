//! Least-squares Monte Carlo engine for American options
//! (`ql/pricingengines/vanilla/mcamericanengine.{hpp,cpp}`, on
//! `ql/pricingengines/mclongstaffschwartzengine.hpp`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{
    BigNatural, Payoff, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::{InverseCumulative, InverseCumulativeRsg, RngTraits};
use rustingale_methods::montecarlo::{
    BasisFunction, EarlyExercisePathPricer, LongstaffSchwartzPathPricer, LsmBasisSystem,
    MonteCarloModel, Path, PathGenerator, PathPricer, PolynomialType,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{ExerciseType, TimeGrid};

use super::analytic_european_engine::{AnalyticEuropeanEngine, expired_results};
use crate::lsm::{
    CALIBRATION_SEED, DEFAULT_CALIBRATION_SAMPLES, check_polynomial_type, early_exercise_grid,
    step_discounts,
};
use crate::mc_simulation::{McAccuracy, McTimeSteps, mc_value};

/// Prices American and Bermudan options by least-squares Monte Carlo on the
/// Black-Scholes process
/// (`QuantLib::MCAmericanEngine<RNG, S, RNG_Calibration>`).
///
/// `R` is the random-number family of the pricing paths and `C` that of the
/// regression's own paths, which is `R` unless
/// [`Self::with_calibration_generator`] changes it: regress on
/// pseudo-random numbers even if pricing on low-discrepancy ones, whose
/// seed does nothing.
///
/// The defaults are C++'s `MakeMCAmericanEngine`'s: seed 0, no antithetic
/// or control variates, 2048 calibration paths and monomials up to order 2.
/// The calibration seed is 2147483647 whatever the pricing seed, as in
/// QuantLib 1.44, which means to use the pricing seed plus 1768237423 but
/// doesn't. The share of pricing paths exercised is the additional result
/// `"exerciseProbability"`.
///
/// A zero strike is rejected: C++ scales the regression state by
/// `1 / strike` and prices NaN.
pub struct McAmericanEngine<R, C = R> {
    process: Arc<GeneralizedBlackScholesProcess>,
    time_steps: McTimeSteps,
    accuracy: McAccuracy,
    seed: BigNatural,
    antithetic_variate: bool,
    control_variate: bool,
    polynomial_order: Size,
    polynomial_type: PolynomialType,
    calibration_samples: Size,
    calibration_antithetic_variate: Option<bool>,
    calibration_seed: BigNatural,
    _rng: PhantomData<fn() -> (R, C)>,
}

impl<R, C> Clone for McAmericanEngine<R, C> {
    fn clone(&self) -> Self {
        Self {
            process: Arc::clone(&self.process),
            ..*self
        }
    }
}

impl<R, C> std::fmt::Debug for McAmericanEngine<R, C> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McAmericanEngine")
            .field("time_steps", &self.time_steps)
            .field("accuracy", &self.accuracy)
            .field("seed", &self.seed)
            .field("antithetic_variate", &self.antithetic_variate)
            .field("control_variate", &self.control_variate)
            .field("polynomial_order", &self.polynomial_order)
            .field("polynomial_type", &self.polynomial_type)
            .field("calibration_samples", &self.calibration_samples)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits> McAmericanEngine<R> {
    /// Engine simulating `time_steps` until `accuracy` is met.
    ///
    /// # Errors
    /// Returns an error if a tolerance is asked of a generator family that
    /// gives no error estimate.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        time_steps: McTimeSteps,
        accuracy: McAccuracy,
    ) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            process,
            time_steps,
            accuracy,
            seed: 0,
            antithetic_variate: false,
            control_variate: false,
            polynomial_order: 2,
            polynomial_type: PolynomialType::Monomial,
            calibration_samples: DEFAULT_CALIBRATION_SAMPLES,
            calibration_antithetic_variate: None,
            calibration_seed: CALIBRATION_SEED,
            _rng: PhantomData,
        })
    }
}

impl<R, C> McAmericanEngine<R, C> {
    /// Regresses on paths drawn from the generator family `C2`.
    #[must_use]
    pub fn with_calibration_generator<C2: RngTraits>(self) -> McAmericanEngine<R, C2> {
        McAmericanEngine {
            process: self.process,
            time_steps: self.time_steps,
            accuracy: self.accuracy,
            seed: self.seed,
            antithetic_variate: self.antithetic_variate,
            control_variate: self.control_variate,
            polynomial_order: self.polynomial_order,
            polynomial_type: self.polynomial_type,
            calibration_samples: self.calibration_samples,
            calibration_antithetic_variate: self.calibration_antithetic_variate,
            calibration_seed: self.calibration_seed,
            _rng: PhantomData,
        }
    }

    /// Seeds the pricing generator with `seed` (`0`: C++'s seed generator
    /// picks one).
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.seed = seed;
        self
    }

    /// Averages each path with its antithetic one; the regression's too,
    /// unless [`Self::with_calibration_antithetic_variate`] says otherwise.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.antithetic_variate = antithetic_variate;
        self
    }

    /// Uses the European option as a control variate.
    ///
    /// C++ takes a plain-vanilla payoff on the paths whatever the option's,
    /// and so misprices digital ones; here it is the option's own.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: bool) -> Self {
        self.control_variate = control_variate;
        self
    }

    /// Regresses on polynomials up to `order`.
    #[must_use]
    pub const fn with_polynomial_order(mut self, order: Size) -> Self {
        self.polynomial_order = order;
        self
    }

    /// Regresses on the `polynomial_type` family: monomials, Laguerre,
    /// Hermite, hyperbolic or Chebyshev of the second kind.
    #[must_use]
    pub const fn with_basis_system(mut self, polynomial_type: PolynomialType) -> Self {
        self.polynomial_type = polynomial_type;
        self
    }

    /// Regresses on `samples` calibration paths.
    #[must_use]
    pub const fn with_calibration_samples(mut self, samples: Size) -> Self {
        self.calibration_samples = samples;
        self
    }

    /// Sets whether the calibration paths come with antithetic ones.
    #[must_use]
    pub const fn with_calibration_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.calibration_antithetic_variate = Some(antithetic_variate);
        self
    }

    /// Seeds the calibration generator.
    #[must_use]
    pub const fn with_calibration_seed(mut self, seed: BigNatural) -> Self {
        self.calibration_seed = seed;
        self
    }

    fn paths<G: RngTraits>(
        &self,
        grid: &TimeGrid,
        seed: BigNatural,
    ) -> Result<PathGenerator<InverseCumulativeRsg<G::Ursg, G::Ic>>>
    where
        G::Ic: Default + InverseCumulative,
    {
        PathGenerator::new(
            Arc::clone(&self.process) as Arc<dyn StochasticProcess1D>,
            grid.clone(),
            G::make_sequence_generator(grid.len() - 1, seed)?,
            false,
        )
    }
}

/// The payoff on the spot scaled by `1 / strike`, regressed on polynomials
/// in it and the payoff itself (`QuantLib::AmericanPathPricer`).
struct AmericanPathPricer {
    payoff: StrikedPayoff,
    scaling: Real,
    basis: Vec<BasisFunction<Real>>,
}

impl AmericanPathPricer {
    fn new(payoff: StrikedPayoff, order: Size, polynomial_type: PolynomialType) -> Result<Self> {
        check_polynomial_type(polynomial_type)?;
        ql_require!(payoff.strike() != 0.0, "zero strike not handled");
        let scaling = 1.0 / payoff.strike();
        let mut basis = LsmBasisSystem::path_basis_system(order, polynomial_type);
        basis.push(Arc::new(move |state: &Real| payoff.value(state / scaling)));
        Ok(Self {
            payoff,
            scaling,
            basis,
        })
    }
}

impl EarlyExercisePathPricer<Path, Real> for AmericanPathPricer {
    fn exercise_value(&self, path: &Path, t: Size) -> Real {
        self.payoff.value(self.state(path, t) / self.scaling)
    }

    fn state(&self, path: &Path, t: Size) -> Real {
        path.value(t) * self.scaling
    }

    fn basis_system(&self) -> Vec<BasisFunction<Real>> {
        self.basis.clone()
    }
}

/// The discounted payoff at maturity.
struct EuropeanPathPricer {
    payoff: StrikedPayoff,
    discount: Real,
}

impl PathPricer<Path> for EuropeanPathPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        Ok(self.payoff.value(path.value(path.length() - 1)) * self.discount)
    }
}

impl<R, C> PricingEngine<VanillaOption> for McAmericanEngine<R, C>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
    C: RngTraits,
    C::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() != ExerciseType::European,
            "wrong exercise given"
        );
        ql_require!(!exercise.payoff_at_expiry(), "payoff at expiry not handled");
        let risk_free_rate = self.process.risk_free_rate();
        let last_date = exercise.last_date()?;
        if last_date < risk_free_rate.reference_date() {
            return Ok(expired_results());
        }
        let payoff = *option.payoff();
        let grid = early_exercise_grid(exercise, self.time_steps, |date| self.process.time(date))?;
        let pricer = Arc::new(LongstaffSchwartzPathPricer::from_step_discounts(
            step_discounts(risk_free_rate.as_ref(), &grid)?,
            Arc::new(AmericanPathPricer::new(
                payoff,
                self.polynomial_order,
                self.polynomial_type,
            )?),
        )?);

        MonteCarloModel::new(
            self.paths::<C>(&grid, self.calibration_seed)?,
            Arc::clone(&pricer),
            self.calibration_antithetic_variate
                .unwrap_or(self.antithetic_variate),
        )
        .add_samples(self.calibration_samples)?;
        pricer.calibrate()?;

        let mut model = MonteCarloModel::new(
            self.paths::<R>(&grid, self.seed)?,
            Arc::clone(&pricer),
            self.antithetic_variate,
        );
        if self.control_variate {
            let european = VanillaOption::european(payoff, last_date);
            let value = AnalyticEuropeanEngine::new(Arc::clone(&self.process))
                .calculate(&european)?
                .value;
            let maturity = grid[grid.len() - 1];
            let control = EuropeanPathPricer {
                payoff,
                discount: risk_free_rate.discount_time(maturity, false)?,
            };
            model = model.with_control_variate(Box::new(control), value);
        }
        let mut value = mc_value(&mut model, self.accuracy)?;
        if self.control_variate {
            // the correction may take worthless options below zero
            value = value.max(0.0);
        }
        let mut results = OptionResults::from_value(value);
        if R::ALLOWS_ERROR_ESTIMATE {
            results.error_estimate = Some(model.sample_accumulator().error_estimate()?);
        }
        results
            .additional_results
            .insert("exerciseProbability".into(), pricer.exercise_probability()?);
        Ok(results)
    }
}
