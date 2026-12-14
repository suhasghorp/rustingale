//! Analytic engine for American digital options
//! (`ql/pricingengines/vanilla/analyticdigitalamericanengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use crate::american_payoff::{AmericanPayoffAtExpiry, AmericanPayoffAtHit};

/// Prices American cash-or-nothing and asset-or-nothing options, whose strike
/// is a barrier (`QuantLib::AnalyticDigitalAmericanEngine` and, with
/// [`knock_out`](Self::knock_out), `AnalyticDigitalAmericanKOEngine`).
///
/// A payoff collected on hitting the strike gives the value, delta, gamma and
/// rho; one paid at expiry (the exercise's `payoff_at_expiry`) gives the value
/// only. The knock-out engine pays at expiry only if the strike was never
/// touched.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticDigitalAmericanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    knock_in: bool,
}

impl AnalyticDigitalAmericanEngine {
    /// Knock-in engine: the digital pays once the strike is touched.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            knock_in: true,
        }
    }

    /// Knock-out engine: the digital pays at expiry unless the strike is
    /// touched.
    pub const fn knock_out(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            knock_in: false,
        }
    }

    /// Whether touching the strike knocks the option in (or out).
    pub const fn knock_in(&self) -> bool {
        self.knock_in
    }
}

impl PricingEngine<VanillaOption> for AnalyticDigitalAmericanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::American,
            "non-American exercise given"
        );
        let process = &self.process;
        let black_vol = process.black_volatility();
        ql_require!(
            exercise.date(0)? <= black_vol.reference_date(),
            "American option with window exercise not handled yet"
        );
        let last_date = exercise.last_date()?;
        let risk_free = process.risk_free_rate();
        if last_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");

        let variance = black_vol.black_variance(last_date, payoff.strike(), false)?;
        let dividend_discount = process.dividend_yield().discount(last_date, false)?;
        let risk_free_discount = risk_free.discount(last_date, false)?;

        if exercise.payoff_at_expiry() {
            let pricer = AmericanPayoffAtExpiry::new(
                spot,
                risk_free_discount,
                dividend_discount,
                variance,
                payoff,
                self.knock_in,
            )?;
            return Ok(OptionResults::from_value(pricer.value()));
        }
        // C++ prices the knock-out engine's at-hit payoff as a knock-in
        let pricer = AmericanPayoffAtHit::new(
            spot,
            risk_free_discount,
            dividend_discount,
            variance,
            payoff,
        )?;
        let t = risk_free
            .day_counter()
            .year_fraction(risk_free.reference_date(), last_date);
        Ok(OptionResults {
            delta: Some(pricer.delta()),
            gamma: Some(pricer.gamma()),
            rho: Some(pricer.rho(t)?),
            ..OptionResults::from_value(pricer.value())
        })
    }
}
