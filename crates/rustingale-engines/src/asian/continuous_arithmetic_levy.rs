//! Levy engine for continuous arithmetic average-price Asian options
//! (`ql/pricingengines/asian/continuousarithmeticasianlevyengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, QL_EPSILON, Quote, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Date, ExerciseType};

use super::zero_rate;
use crate::vanilla::expired_results;

/// Prices European options on the continuous arithmetic average of the
/// underlying with Levy's lognormal approximation
/// (`QuantLib::ContinuousArithmeticAsianLevyEngine`; Haug, *Option Pricing
/// Formulas*, 2nd ed., p. 99).
///
/// Averaging runs from a start date on or before the evaluation date: the
/// option's own ([`ContinuousAveragingAsianOption::seasoned`]), or else the
/// engine's ([`with_start_date`](Self::with_start_date)). Once averaging
/// has started the current average is needed
/// ([`with_current_average`](Self::with_current_average)). All times are on
/// the risk-free curve's day counter. Only the value is given.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Clone)]
pub struct ContinuousArithmeticAsianLevyEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    current_average: Option<Arc<dyn Quote>>,
    start_date: Option<Date>,
}

impl std::fmt::Debug for ContinuousArithmeticAsianLevyEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ContinuousArithmeticAsianLevyEngine")
            .field("current_average", &self.current_average.is_some())
            .field("start_date", &self.start_date)
            .finish_non_exhaustive()
    }
}

impl ContinuousArithmeticAsianLevyEngine {
    /// Engine on `process`, with no current average and no start date.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            current_average: None,
            start_date: None,
        }
    }

    /// Uses `current_average` as the average so far (C++ `currentAverage`).
    #[must_use]
    pub fn with_current_average(mut self, current_average: Arc<dyn Quote>) -> Self {
        self.current_average = Some(current_average);
        self
    }

    /// Averages from `start_date` when the option has no start date of its
    /// own (C++ `startDate`).
    #[must_use]
    pub const fn with_start_date(mut self, start_date: Date) -> Self {
        self.start_date = Some(start_date);
        self
    }
}

impl PricingEngine<ContinuousAveragingAsianOption> for ContinuousArithmeticAsianLevyEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let maturity = option.exercise().last_date()?;
        if maturity < reference_date {
            return Ok(expired_results());
        }
        ql_require!(
            option.average_type() == AverageType::Arithmetic,
            "not an Arithmetic average option"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        // the option's start date first, then the engine's
        let Some(start_date) = option.start_date().or(self.start_date) else {
            return Err(rustingale_core::QlError::InvalidArgument(
                "start date not provided".into(),
            ));
        };
        ql_require!(
            start_date <= reference_date,
            "start date must be earlier than or equal to reference date"
        );

        let rf_dc = risk_free.day_counter();
        let spot = process.state_variable().value()?;
        let payoff = option.payoff();
        // original and remaining time to maturity
        let t = rf_dc.year_fraction(start_date, maturity);
        let t2 = rf_dc.year_fraction(reference_date, maturity);
        let strike = payoff.strike();
        let volatility = process
            .black_volatility()
            .black_vol(maturity, strike, false)?;
        let risk_free_rate = zero_rate(risk_free.as_ref(), maturity)?;
        let dividend_yield = zero_rate(process.dividend_yield().as_ref(), maturity)?;
        let b = risk_free_rate - dividend_yield;
        let carry = b.abs() > 1000.0 * QL_EPSILON;

        let se = if carry {
            (spot / (t * b)) * (((b - risk_free_rate) * t2).exp() - (-risk_free_rate * t2).exp())
        } else {
            spot * t2 / t * (-risk_free_rate * t2).exp()
        };

        let x = if t2 < t {
            let current_average = match &self.current_average {
                Some(quote) if quote.is_valid() => quote.value()?,
                _ => {
                    return Err(rustingale_core::QlError::InvalidArgument(
                        "current average required for seasoned option".into(),
                    ));
                }
            };
            strike - ((t - t2) / t) * current_average
        } else {
            strike
        };

        if maturity == reference_date {
            // on the last day the average is known (`x` is the strike less
            // it) and the formulas below degenerate to 0/0; C++ counts the
            // option as expired instead
            let value = match payoff.option_type() {
                OptionType::Call => (-x).max(0.0),
                OptionType::Put => x.max(0.0),
            };
            return Ok(OptionResults::from_value(value));
        }

        let m = if carry {
            ((b * t2).exp() - 1.0) / b
        } else {
            t2
        };
        let vol_sq = volatility * volatility;
        let big_m = (2.0 * spot * spot / (b + vol_sq))
            * ((((2.0 * b + vol_sq) * t2).exp() - 1.0) / (2.0 * b + vol_sq) - m);
        let d = big_m / (t * t);
        let v = d.ln() - 2.0 * (risk_free_rate * t2 + se.ln());
        let d1 = (1.0 / v.sqrt()) * (d.ln() / 2.0 - x.ln());
        let d2 = d1 - v.sqrt();

        let f = CumulativeNormalDistribution::standard();
        let discounted_strike = x * (-risk_free_rate * t2).exp();
        let call = se * f.value(d1) - discounted_strike * f.value(d2);
        let value = match payoff.option_type() {
            OptionType::Call => call,
            OptionType::Put => call - se + discounted_strike,
        };
        Ok(OptionResults::from_value(value))
    }
}
