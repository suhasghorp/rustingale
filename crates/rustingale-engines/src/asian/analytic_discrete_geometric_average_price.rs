//! Analytic engine for discrete geometric average-price Asian options
//! (`ql/pricingengines/asian/analytic_discr_geom_av_price.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QL_EPSILON, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, Time,
    ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::{year_fraction, zero_rate};
use crate::BlackCalculator;
use crate::vanilla::{black_scholes_theta, expired_results};

/// Prices European options on the geometric average of discrete fixings
/// with a Black formula (`QuantLib::AnalyticDiscreteGeometricAveragePriceAsianEngine`;
/// Clewlow and Strickland, *Implementing Derivatives Models*, p. 118).
///
/// The fixing times are on the volatility's day counter from the risk-free
/// curve's reference date; fixings before it count only through the running
/// product. Gives the value and all the Black-Scholes Greeks, with theta
/// from the Black-Scholes PDE.
///
/// As in C++, an arithmetic option is priced as if geometric and unseasoned
/// (the engine serves as the arithmetic engines' control variate).
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticDiscreteGeometricAveragePriceAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticDiscreteGeometricAveragePriceAsianEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<DiscreteAveragingAsianOption>
    for AnalyticDiscreteGeometricAveragePriceAsianEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let ex_date = option.exercise().last_date()?;
        if ex_date < reference_date {
            return Ok(expired_results());
        }
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let averaging = option.averaging(reference_date)?;
        // the arithmetic case is the control variate: unseasoned, and C++'s
        // log of the running product is 1
        let (running_log, past_fixings) = match option.average_type() {
            AverageType::Geometric => (averaging.running_accumulator.ln(), averaging.past_fixings),
            AverageType::Arithmetic => (1.0, 0),
        };
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();

        let dividends = process.dividend_yield();
        let black_vol = process.black_volatility();
        let vol_dc = black_vol.day_counter();
        let fixing_times: Vec<Time> = averaging
            .fixing_dates
            .iter()
            .filter(|&&date| date >= reference_date)
            .map(|&date| vol_dc.year_fraction(reference_date, date))
            .collect();

        let number_of_fixings = past_fixings + fixing_times.len();
        ql_require!(number_of_fixings > 0, "no fixings given");
        let n = number_of_fixings as Real;
        let past_weight = past_fixings as Real / n;
        let future_weight = 1.0 - past_weight;
        let time_sum: Time = fixing_times.iter().sum();

        let vola = black_vol.black_vol(ex_date, strike, false)?;
        // C++ sums t_{i-pastFixings-1} (N - i) for i = pastFixings+1..N-1
        let temp: Real = (past_fixings + 1..number_of_fixings)
            .map(|i| fixing_times[i - past_fixings - 1] * (n - i as Real))
            .sum();
        let variance = vola * vola / n / n * (time_sum + 2.0 * temp);
        let dsig_g_dsig = (time_sum + 2.0 * temp).sqrt() / n;
        let sig_g = vola * dsig_g_dsig;
        let dmu_g_dsig = -(vola * time_sum) / n;

        let dividend_rate = zero_rate(dividends.as_ref(), ex_date)?;
        let risk_free_rate = zero_rate(risk_free.as_ref(), ex_date)?;
        let nu = risk_free_rate - dividend_rate - 0.5 * vola * vola;

        let s = process.state_variable().value()?;
        ql_require!(s > 0.0, "positive underlying value required");

        let m = past_fixings.max(1) as Real;
        let mu_g = past_weight * running_log / m + future_weight * s.ln() + nu * time_sum / n;
        let forward_price = (mu_g + variance / 2.0).exp();

        let risk_free_discount = risk_free.discount(ex_date, false)?;
        let black = BlackCalculator::with_payoff(
            option.payoff(),
            forward_price,
            variance.sqrt(),
            risk_free_discount,
        )?;

        let value = black.value();
        let black_delta = black.delta(forward_price)?;
        let delta = future_weight * black_delta * forward_price / s;
        let gamma = forward_price * future_weight / (s * s)
            * (black.gamma(forward_price)? * future_weight * forward_price
                - past_weight * black_delta);

        let (cum_x1, density_x1) = if sig_g > QL_EPSILON {
            let x1 = (mu_g - strike.ln() + variance) / sig_g;
            (
                CumulativeNormalDistribution::standard().value(x1),
                NormalDistribution::standard().value(x1),
            )
        } else {
            (if mu_g > strike.ln() { 1.0 } else { 0.0 }, 0.0)
        };
        let mut vega = forward_price
            * risk_free_discount
            * ((dmu_g_dsig + sig_g * dsig_g_dsig) * cum_x1 + density_x1 * dsig_g_dsig);
        if payoff.option_type() == OptionType::Put {
            vega -= risk_free_discount * forward_price * (dmu_g_dsig + sig_g * dsig_g_dsig);
        }

        let t_rho = year_fraction(risk_free.as_ref(), ex_date);
        let rho = black.rho(t_rho)? * time_sum / (n * t_rho) - (t_rho - time_sum / n) * value;
        let t_div = year_fraction(dividends.as_ref(), ex_date);
        let dividend_rho = black.dividend_rho(t_div)? * time_sum / (n * t_div);

        Ok(OptionResults {
            delta: Some(delta),
            gamma: Some(gamma),
            vega: Some(vega),
            rho: Some(rho),
            dividend_rho: Some(dividend_rho),
            strike_sensitivity: Some(black.strike_sensitivity()),
            theta: Some(black_scholes_theta(process, value, delta, gamma)?),
            ..OptionResults::from_value(value)
        })
    }
}
