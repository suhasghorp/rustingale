//! European payoffs integrated over the Heston density
//! (`ql/pricingengines/vanilla/analyticpdfhestonengine.{hpp,cpp}`).

use std::cell::RefCell;
use std::sync::{Arc, RwLock};

use rustingale_core::{Payoff, QlError, Real, Result, Size, Time, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::HestonProcess;
use rustingale_models::rnd::{HestonRndCalculator, RiskNeutralDensityCalculator};
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;

/// Prices any European payoff under the Heston model by integrating it
/// over the density of the log-spot (`QuantLib::AnalyticPDFHestonEngine`),
/// given by Dragulescu and Yakovenko, *Probability distribution of returns
/// in the Heston model with stochastic volatility* (2002).
///
/// Only the value is provided.
#[derive(Debug, Clone)]
pub struct AnalyticPdfHestonEngine {
    model: Arc<RwLock<HestonModel>>,
    accuracy: Real,
    max_iterations: Size,
}

impl AnalyticPdfHestonEngine {
    /// Engine whose adaptive integrals have the absolute `accuracy` (C++
    /// default 1e-6) and take at most 10,000 steps.
    pub const fn new(model: Arc<RwLock<HestonModel>>, accuracy: Real) -> Self {
        Self {
            model,
            accuracy,
            max_iterations: 10_000,
        }
    }

    /// Sets the largest number of integration steps.
    #[must_use]
    pub const fn with_max_iterations(mut self, max_iterations: Size) -> Self {
        self.max_iterations = max_iterations;
        self
    }

    fn process(&self) -> Result<Arc<HestonProcess>> {
        let guard = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        Ok(Arc::clone(guard.process()))
    }

    fn density(&self) -> Result<HestonRndCalculator> {
        HestonRndCalculator::with_params(self.process()?, self.accuracy, self.max_iterations)
    }

    /// The density of the logarithm of the spot at `t` (C++ `Pv`).
    ///
    /// # Errors
    /// Returns an error if the integration does not converge.
    pub fn pdf(&self, log_spot: Real, t: Time) -> Result<Real> {
        self.density()?.pdf(log_spot, t)
    }

    /// The probability that the spot is at most `spot` at `t`.
    ///
    /// # Errors
    /// Returns an error if the integration does not converge.
    pub fn cdf(&self, spot: Real, t: Time) -> Result<Real> {
        ql_require!(
            spot > 0.0 && spot.is_finite(),
            "spot must be positive: {spot}"
        );
        self.density()?.cdf(spot.ln(), t)
    }
}

impl PricingEngine<VanillaOption> for AnalyticPdfHestonEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = self.process()?;
        let maturity = exercise.last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let t = process.time(maturity)?;
        let (kappa, theta, v0) = (process.kappa(), process.theta(), process.v0());
        let variance = if kappa.abs() < 1e-12 {
            v0 * t
        } else {
            theta * t + (v0 - theta) * (1.0 - (-kappa * t).exp()) / kappa
        };
        let width = 8.0 * variance.sqrt();
        let discount = process.risk_free_rate().discount_time(t, false)?;
        let dividend_discount = process.dividend_yield().discount_time(t, false)?;
        let s0 = process.s0().value()?;
        ql_require!(s0 > 0.0 && s0.is_finite(), "spot must be positive: {s0}");
        // the forward; C++ moves the spot by the rates the wrong way
        let centre = (s0 * dividend_discount / discount).ln();

        let density = self.density()?;
        let failure = RefCell::new(None);
        let payoff = option.payoff();
        let value = GaussLobattoIntegral::with_defaults(self.max_iterations, self.accuracy)?
            .integrate(
                &|x| {
                    let payoff = payoff.value(x.exp());
                    if payoff == 0.0 {
                        return 0.0;
                    }
                    payoff
                        * density.pdf(x, t).unwrap_or_else(|error| {
                            failure.borrow_mut().get_or_insert(error);
                            0.0
                        })
                },
                centre - width,
                centre + width,
            )?;
        failure
            .into_inner()
            .map_or_else(|| Ok(OptionResults::from_value(value * discount)), Err)
    }
}
