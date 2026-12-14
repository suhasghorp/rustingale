//! Analytic engine for discrete geometric average-strike Asian options
//! (`ql/pricingengines/asian/analytic_discr_geom_av_strike.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::zero_rate;
use crate::vanilla::expired_results;

/// Prices European options paying the spot at expiry against the
/// geometric average of discrete fixings (calls) or the reverse (puts)
/// (`QuantLib::AnalyticDiscreteGeometricAverageStrikeAsianEngine`).
///
/// The fixing times are measured from the first fixing date, on the
/// volatility's day counter; the volatility is read at the spot. Seasoned
/// options are an error, as in C++, and the payoff's strike is ignored.
/// Only the value is given.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticDiscreteGeometricAverageStrikeAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticDiscreteGeometricAverageStrikeAsianEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<DiscreteAveragingAsianOption>
    for AnalyticDiscreteGeometricAverageStrikeAsianEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let ex_date = option.exercise().last_date()?;
        // past fixings are refused, so on the last day every fixing is today:
        // the average is the spot and the option is worth nothing (the
        // formulas below would give 0/0)
        if ex_date <= risk_free.reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            option.average_type() == AverageType::Geometric,
            "not a geometric average option"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let averaging = option.averaging(risk_free.reference_date())?;
        ql_require!(
            averaging.past_fixings == 0,
            "past fixings currently not managed"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let Some(&first_fixing) = averaging.fixing_dates.first() else {
            return Err(QlError::InvalidArgument("no fixing dates given".into()));
        };

        let dividends = process.dividend_yield();
        let black_vol = process.black_volatility();
        let vol_dc = black_vol.day_counter();
        let fixing_times: Vec<Time> = averaging
            .fixing_dates
            .iter()
            .filter(|&&date| date >= first_fixing)
            .map(|&date| vol_dc.year_fraction(first_fixing, date))
            .collect();

        // with no past fixings, C++'s past-average terms all vanish
        let number_of_fixings = fixing_times.len();
        let n = number_of_fixings as Real;
        let time_sum: Time = fixing_times.iter().sum();
        let residual_time = risk_free.day_counter().year_fraction(first_fixing, ex_date);

        let underlying = process.state_variable().value()?;
        ql_require!(underlying > 0.0, "positive underlying value required");
        let volatility = black_vol.black_vol(ex_date, underlying, false)?;

        let dividend_rate = zero_rate(dividends.as_ref(), ex_date)?;
        let risk_free_rate = zero_rate(risk_free.as_ref(), ex_date)?;
        let nu = risk_free_rate - dividend_rate - 0.5 * volatility * volatility;

        let temp: Real = (1..number_of_fixings)
            .map(|i| fixing_times[i - 1] * (n - i as Real))
            .sum();
        let vol_sq = volatility * volatility;
        let variance = vol_sq / n / n * (time_sum + 2.0 * temp);
        let covariance_term = vol_sq / n * time_sum;
        let sigma_sum_2 = variance + vol_sq * residual_time - 2.0 * covariance_term;

        let mu_g = underlying.ln() + nu * time_sum / n;

        let f = CumulativeNormalDistribution::standard();
        let y1 = (underlying.ln() + (risk_free_rate - dividend_rate) * residual_time
            - mu_g
            - variance / 2.0
            + sigma_sum_2 / 2.0)
            / sigma_sum_2.sqrt();
        let y2 = y1 - sigma_sum_2.sqrt();

        let spot_leg = underlying * (-dividend_rate * residual_time).exp();
        let average_leg = (mu_g + variance / 2.0 - risk_free_rate * residual_time).exp();
        let value = match payoff.option_type() {
            OptionType::Call => spot_leg * f.value(y1) - average_leg * f.value(y2),
            OptionType::Put => -spot_leg * f.value(-y1) + average_leg * f.value(-y2),
        };
        Ok(OptionResults::from_value(value))
    }
}
