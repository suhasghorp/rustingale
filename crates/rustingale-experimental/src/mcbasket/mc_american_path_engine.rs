//! Least-squares Monte Carlo engine for path-dependent options
//! (`ql/experimental/mcbasket/mcamericanpathengine.hpp`, on
//! `mclongstaffschwartzpathengine.hpp`).

use rustingale_core::{Result, Size};
use rustingale_engines::{McTimeSteps, MultiAssetSimulation};
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::PolynomialType;

use super::{LongstaffSchwartzMultiPathPricer, PathMultiAssetOption, PayoffOnPaths};

/// Prices path-dependent options that can be exercised at their fixings, by
/// least-squares Monte Carlo on correlated Black-Scholes processes
/// (`QuantLib::MCAmericanPathEngine<RNG>`, built as
/// `MakeMCAmericanPathEngine` does: 2048 calibration paths, monomials up to
/// order 2).
///
/// As in C++ the exercise rule is calibrated on the first of the very paths
/// it prices, which makes the value slightly too high.
///
/// **Warning:** the method is intrinsically weak for out-of-the-money options.
#[derive(Debug, Clone)]
pub struct McAmericanPathEngine<R> {
    simulation: MultiAssetSimulation<R>,
    time_steps: McTimeSteps,
    calibration_samples: Size,
    polynomial_order: Size,
    polynomial_type: PolynomialType,
}

impl<R> McAmericanPathEngine<R> {
    /// Engine that simulates the assets in `time_steps` and at the fixings.
    pub const fn new(simulation: MultiAssetSimulation<R>, time_steps: McTimeSteps) -> Self {
        Self {
            simulation,
            time_steps,
            calibration_samples: 2048,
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

    /// Regresses on polynomials up to `order` in the states.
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

impl<R> PricingEngine<PathMultiAssetOption> for McAmericanPathEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = OptionResults;

    fn calculate(&self, option: &PathMultiAssetOption) -> Result<OptionResults> {
        if option.is_expired(self.simulation.risk_free_rate().reference_date())? {
            return Ok(OptionResults::expired());
        }
        let (payoff, grid) = PayoffOnPaths::on_grid(option, &self.simulation, self.time_steps)?;
        let pricer = LongstaffSchwartzMultiPathPricer::calibrated(
            payoff,
            self.polynomial_order,
            self.polynomial_type,
            |visitor| {
                self.simulation
                    .visit_paths(&grid, self.calibration_samples, visitor)
            },
        )?;
        self.simulation.simulate(&grid, pricer)
    }
}
