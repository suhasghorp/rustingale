//! Monte Carlo engines for basket options: European
//! (`ql/pricingengines/basket/mceuropeanbasketengine.{hpp,cpp}`) and
//! American by least squares (`mcamericanbasketengine.{hpp,cpp}`, on
//! `ql/pricingengines/mclongstaffschwartzengine.hpp`).

use std::sync::Arc;

use rustingale_core::{BigNatural, Payoff, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{BasketOption, BasketPayoff, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_math::{Array, Matrix};
use rustingale_methods::montecarlo::{
    BasisFunction, EarlyExercisePathPricer, LongstaffSchwartzPathPricer, LsmBasisSystem, MultiPath,
    PathPricer, PolynomialType,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::lsm::{
    CALIBRATION_SEED, DEFAULT_CALIBRATION_SAMPLES, check_polynomial_type, early_exercise_grid,
    step_discounts,
};
use crate::mc_simulation::{McAccuracy, McTimeSteps};
use crate::multi_asset_simulation::MultiAssetSimulation;
use crate::vanilla::expired_results;

/// The builder methods both engines share (C++'s `MakeMC*BasketEngine`).
macro_rules! mc_basket_builder {
    ($engine:ident) => {
        impl<R: RngTraits> $engine<R> {
            /// Engine on `processes`, correlated by `correlation`,
            /// simulating `time_steps` until `accuracy` is met. The first
            /// process discounts and measures times.
            ///
            /// # Errors
            /// Returns an error if no process is given, the correlation
            /// matrix does not match them, or a tolerance is asked of a
            /// generator family that gives no error estimate.
            pub fn new(
                processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
                correlation: &Matrix,
                time_steps: McTimeSteps,
                accuracy: McAccuracy,
            ) -> Result<Self> {
                let simulation = MultiAssetSimulation::new(processes, correlation, accuracy)?;
                Ok(Self::from_simulation(simulation, time_steps))
            }
        }

        impl<R> $engine<R> {
            /// Seeds the generator with `seed` (`0`: C++'s seed generator
            /// picks one).
            #[must_use]
            pub fn with_seed(mut self, seed: BigNatural) -> Self {
                self.simulation = self.simulation.with_seed(seed);
                self
            }

            /// Builds the paths with a Brownian bridge.
            #[must_use]
            pub fn with_brownian_bridge(mut self, brownian_bridge: bool) -> Self {
                self.simulation = self.simulation.with_brownian_bridge(brownian_bridge);
                self
            }

            /// Averages each path with its antithetic one.
            #[must_use]
            pub fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
                self.simulation = self.simulation.with_antithetic_variate(antithetic_variate);
                self
            }
        }
    };
}

/// Prices European basket options by Monte Carlo simulation of correlated
/// Black-Scholes processes (`QuantLib::MCEuropeanBasketEngine<RNG, S>`,
/// built as `MakeMCEuropeanBasketEngine` does: seed 0, no Brownian bridge,
/// no antithetic variates). See [`MultiAssetSimulation`].
#[derive(Clone, Debug)]
pub struct McEuropeanBasketEngine<R> {
    simulation: MultiAssetSimulation<R>,
    time_steps: McTimeSteps,
}

mc_basket_builder!(McEuropeanBasketEngine);

impl<R> McEuropeanBasketEngine<R> {
    const fn from_simulation(simulation: MultiAssetSimulation<R>, time_steps: McTimeSteps) -> Self {
        Self {
            simulation,
            time_steps,
        }
    }
}

/// The discounted payoff on the assets' last prices (C++
/// `EuropeanMultiPathPricer`).
#[derive(Debug, Clone)]
struct EuropeanBasketPathPricer {
    payoff: BasketPayoff,
    discount: Real,
}

impl PathPricer<MultiPath> for EuropeanBasketPathPricer {
    fn price(&self, multi_path: &MultiPath) -> Result<Real> {
        ql_require!(multi_path.path_size() > 0, "the path cannot be empty");
        let last = multi_path.path_size() - 1;
        let prices: Vec<Real> = multi_path.paths().iter().map(|p| p.value(last)).collect();
        Ok(self.payoff.value(&prices)? * self.discount)
    }
}

impl<R> PricingEngine<BasketOption> for McEuropeanBasketEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let risk_free = self.simulation.risk_free_rate();
        let maturity = option.exercise().last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let grid = self.time_steps.grid(self.simulation.time(maturity)?)?;
        let pricer = EuropeanBasketPathPricer {
            payoff: option.payoff().clone(),
            discount: risk_free.discount(maturity, false)?,
        };
        self.simulation.simulate(&grid, pricer)
    }
}

/// Prices American and Bermudan basket options by least-squares Monte Carlo
/// on correlated Black-Scholes processes (`QuantLib::MCAmericanBasketEngine<RNG>`,
/// built as `MakeMCAmericanBasketEngine` does: seed 0, no Brownian bridge,
/// no antithetic variates, 2048 calibration paths, monomials up to order 2).
///
/// The regression runs on paths of its own, drawn with the pricing
/// settings from a fixed seed, as QuantLib 1.44 does in effect (it means
/// to draw them from the pricing seed plus 1768237423, but a bug makes it
/// use 2147483647 whatever the seed); with seed 0 the calibration
/// is still reproducible, while the pricing paths are not. The share of
/// pricing paths exercised is the additional result
/// `"exerciseProbability"`, as in C++. A zero
/// strike is rejected: C++ scales the regression state by `1 / strike`
/// and prices NaN.
///
/// **Warning:** the method is intrinsically weak for out-of-the-money options.
#[derive(Clone, Debug)]
pub struct McAmericanBasketEngine<R> {
    simulation: MultiAssetSimulation<R>,
    time_steps: McTimeSteps,
    calibration_samples: Size,
    polynomial_order: Size,
    polynomial_type: PolynomialType,
}

mc_basket_builder!(McAmericanBasketEngine);

impl<R> McAmericanBasketEngine<R> {
    const fn from_simulation(simulation: MultiAssetSimulation<R>, time_steps: McTimeSteps) -> Self {
        Self {
            simulation,
            time_steps,
            calibration_samples: DEFAULT_CALIBRATION_SAMPLES,
            polynomial_order: 2,
            polynomial_type: PolynomialType::Monomial,
        }
    }

    /// Regresses on `samples` calibration paths.
    #[must_use]
    pub const fn with_calibration_samples(mut self, samples: Size) -> Self {
        self.calibration_samples = samples;
        self
    }

    /// Regresses on polynomials up to `order` in the assets.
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
}

/// The basket payoff on the assets scaled by `1 / strike`, regressed on
/// polynomials in them and the payoff itself (C++
/// `AmericanBasketPathPricer`).
struct AmericanBasketPathPricer {
    payoff: BasketPayoff,
    assets: Size,
    scaling: Real,
    basis: Vec<BasisFunction<Array>>,
}

impl AmericanBasketPathPricer {
    fn new(
        payoff: BasketPayoff,
        assets: Size,
        order: Size,
        polynomial_type: PolynomialType,
    ) -> Result<Self> {
        check_polynomial_type(polynomial_type)?;
        let strike = payoff.base_payoff().strike();
        ql_require!(strike != 0.0, "zero strike not handled");
        // fails here, and not on every path, if the basket cannot take the
        // assets
        payoff.accumulate(&vec![1.0; assets])?;
        let scaling = 1.0 / strike;
        let mut basis = LsmBasisSystem::multi_path_basis_system(assets, order, polynomial_type)?;
        let in_basis = payoff.clone();
        basis.push(Arc::new(move |state: &Array| {
            scaled_payoff(&in_basis, scaling, state.as_slice())
        }));
        Ok(Self {
            payoff,
            assets,
            scaling,
            basis,
        })
    }
}

/// The payoff on the scaled `state`.
fn scaled_payoff(payoff: &BasketPayoff, scaling: Real, state: &[Real]) -> Real {
    let value = payoff
        .accumulate(state)
        .expect("the basket was checked against the number of assets");
    payoff.base_payoff().value(value / scaling)
}

impl EarlyExercisePathPricer<MultiPath, Array> for AmericanBasketPathPricer {
    fn exercise_value(&self, path: &MultiPath, t: Size) -> Real {
        debug_assert_eq!(path.asset_number(), self.assets, "invalid multipath");
        if self.assets <= 8 {
            let mut buf = [0.0; 8];
            for (dst, p) in buf[..self.assets].iter_mut().zip(path.paths()) {
                *dst = p.value(t) * self.scaling;
            }
            scaled_payoff(&self.payoff, self.scaling, &buf[..self.assets])
        } else {
            let state = self.state(path, t);
            scaled_payoff(&self.payoff, self.scaling, state.as_slice())
        }
    }

    fn state(&self, path: &MultiPath, t: Size) -> Array {
        debug_assert_eq!(path.asset_number(), self.assets, "invalid multipath");
        Array::from_vec(
            path.paths()
                .iter()
                .map(|p| p.value(t) * self.scaling)
                .collect(),
        )
    }

    fn basis_system(&self) -> Vec<BasisFunction<Array>> {
        self.basis.clone()
    }
}

impl<R> PricingEngine<BasketOption> for McAmericanBasketEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() != ExerciseType::European,
            "wrong exercise given"
        );
        ql_require!(!exercise.payoff_at_expiry(), "payoff at expiry not handled");
        let risk_free = self.simulation.risk_free_rate();
        if exercise.last_date()? < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let grid =
            early_exercise_grid(exercise, self.time_steps, |date| self.simulation.time(date))?;
        let exercise_pricer = AmericanBasketPathPricer::new(
            option.payoff().clone(),
            self.simulation.assets(),
            self.polynomial_order,
            self.polynomial_type,
        )?;
        let pricer = Arc::new(LongstaffSchwartzPathPricer::from_step_discounts(
            step_discounts(risk_free.as_ref(), &grid)?,
            Arc::new(exercise_pricer),
        )?);

        self.simulation
            .model(&grid, CALIBRATION_SEED, Arc::clone(&pricer))?
            .add_samples(self.calibration_samples)?;
        pricer.calibrate()?;

        let mut results = self.simulation.simulate(&grid, Arc::clone(&pricer))?;
        results
            .additional_results
            .insert("exerciseProbability".into(), pricer.exercise_probability()?);
        Ok(results)
    }
}
