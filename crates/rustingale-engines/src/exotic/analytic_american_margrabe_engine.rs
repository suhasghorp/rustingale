//! Analytic engine for American exchange options
//! (`ql/pricingengines/exotic/analyticamericanmargrabeengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, Result, SimpleQuote, ql_require};
use rustingale_instruments::{
    MargrabeOption, MargrabeOptionResults, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::{Calendar, ExerciseType};

use super::expired_margrabe_results;
use crate::BjerksundStenslandApproximationEngine;

/// Prices American options to exchange one asset for another
/// (`QuantLib::AnalyticAmericanMargrabeEngine`; Bjerksund and Stensland,
/// 1993).
///
/// As in C++, the option is an American call on `q1 S1` struck at `q2 S2`,
/// in a flat market where the first asset's dividend yield is the dividend
/// yield, the second's is the risk-free rate, and the volatility is that of
/// the ratio of the two; the yields are the flat rates over the option's
/// life and the volatilities the Black volatilities at expiry and at the
/// spots. It is priced by [`BjerksundStenslandApproximationEngine`]. Only
/// the value is given. An option whose exercise date is before the first
/// risk-free curve's reference date is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticAmericanMargrabeEngine {
    process1: Arc<GeneralizedBlackScholesProcess>,
    process2: Arc<GeneralizedBlackScholesProcess>,
    correlation: Real,
}

impl AnalyticAmericanMargrabeEngine {
    /// Engine on the first asset's `process1`, the second's `process2` and
    /// their `correlation`.
    pub const fn new(
        process1: Arc<GeneralizedBlackScholesProcess>,
        process2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
    ) -> Self {
        Self {
            process1,
            process2,
            correlation,
        }
    }
}

impl PricingEngine<MargrabeOption> for AnalyticAmericanMargrabeEngine {
    type Results = MargrabeOptionResults;

    fn calculate(&self, option: &MargrabeOption) -> Result<MargrabeOptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::American,
            "not an American option"
        );
        let (p1, p2) = (&self.process1, &self.process2);
        let risk_free = p1.risk_free_rate();
        let today = risk_free.reference_date();
        let maturity = exercise.last_date()?;
        if maturity < today {
            return Ok(expired_margrabe_results());
        }
        let rfdc = risk_free.day_counter().clone();
        let t = rfdc.year_fraction(today, maturity);

        let s1 = p1.state_variable().value()?;
        let s2 = p2.state_variable().value()?;
        let spot = SimpleQuote::new(Real::from(option.q1()) * s1).into_arc();
        let payoff = PlainVanillaPayoff::new(OptionType::Call, Real::from(option.q2()) * s2);

        let q1 = -p1.dividend_yield().discount(maturity, false)?.ln() / t;
        let q2 = -p2.dividend_yield().discount(maturity, false)?.ln() / t;
        let variance1 = p1.black_volatility().black_variance(maturity, s1, false)?;
        let variance2 = p2.black_volatility().black_variance(maturity, s2, false)?;
        let variance =
            variance1 + variance2 - 2.0 * self.correlation * variance1.sqrt() * variance2.sqrt();
        let volatility = (variance / t).sqrt();

        let process = Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
            spot,
            Arc::new(FlatForward::continuous(today, q1, rfdc.clone())?),
            Arc::new(FlatForward::continuous(today, q2, rfdc.clone())?),
            Arc::new(BlackConstantVol::new(
                today,
                Calendar::new(NullCalendar::new()),
                volatility,
                rfdc,
            )),
        )?);
        let value = BjerksundStenslandApproximationEngine::new(process)
            .calculate(&VanillaOption::new(payoff, exercise.clone()))?
            .value;
        Ok(MargrabeOptionResults {
            results: OptionResults::from_value(value),
            ..MargrabeOptionResults::default()
        })
    }
}
