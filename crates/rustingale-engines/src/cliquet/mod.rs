//! Cliquet and performance option engines (`ql/pricingengines/cliquet/`).

mod analytic_cliquet_engine;
mod analytic_performance_engine;
mod mc_performance_engine;

pub use analytic_cliquet_engine::AnalyticCliquetEngine;
pub use analytic_performance_engine::AnalyticPerformanceEngine;
pub use mc_performance_engine::McPerformanceEngine;

use rustingale_core::{PercentageStrikePayoff, Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::CliquetOption;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Date;

/// Inputs shared by the analytic engines: the spot and the periods'
/// `(start, end)` dates, from the first reset date to the exercise date.
struct Schedule {
    spot: Real,
    payoff: PercentageStrikePayoff,
    periods: Vec<(Date, Date)>,
}

impl Schedule {
    /// The periods of `option`, or `None` if it has expired.
    fn new(
        process: &GeneralizedBlackScholesProcess,
        option: &CliquetOption,
    ) -> Result<Option<Self>> {
        let maturity = option.exercise().last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(None);
        }
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let dates: Vec<Date> = option
            .reset_dates()
            .iter()
            .copied()
            .chain(std::iter::once(maturity))
            .collect();
        Ok(Some(Self {
            spot,
            payoff: option.payoff(),
            periods: dates.windows(2).map(|pair| (pair[0], pair[1])).collect(),
        }))
    }

    /// The moneyness.
    fn moneyness(&self) -> Real {
        self.payoff.strike()
    }
}
