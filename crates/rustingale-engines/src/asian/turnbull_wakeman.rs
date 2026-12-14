//! Turnbull-Wakeman engine for discrete arithmetic average-price Asian
//! options (`ql/pricingengines/asian/turnbullwakemanasianengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices European options on the arithmetic average of discrete fixings by
/// matching the first two moments of the average to a lognormal one
/// (`QuantLib::TurnbullWakemanAsianEngine`; Turnbull and Wakeman, 1991;
/// Haug, *Option Pricing Formulas*, 2nd ed., p. 191).
///
/// Each fixing's forward and variance come from the curves and the vol
/// surface (read at the effective strike, the strike less the accrued part
/// of the average), so term structures of rates and volatility are used.
/// When the effective strike is not positive the option is certain to end in
/// the money (a call, worth its discounted forward payoff) or worthless (a
/// put). Gives the value, delta and gamma, and the additional results
/// `accrued`, `discount`, `strike`, `effective_strike` and, when the moments
/// are matched, `forward`, `exp_A_2`, `tte` and `sigma` (C++'s vector results
/// `times`, `spotVols` and `forwards` are not kept).
///
/// As in C++, every fixing date of an option built with
/// [`DiscreteAveragingAsianOption::seasoned`] counts as a future fixing.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct TurnbullWakemanAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl TurnbullWakemanAsianEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<DiscreteAveragingAsianOption> for TurnbullWakemanAsianEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let ex_date = option.exercise().last_date()?;
        if ex_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not a European Option"
        );
        ql_require!(
            option.average_type() == AverageType::Arithmetic,
            "must be Arithmetic Average::Type"
        );
        let averaging = option.averaging(risk_free.reference_date())?;
        ql_require!(
            !averaging.fixing_dates.is_empty(),
            "no future fixing dates given"
        );

        // the accrued part of the average
        let past_fixings = averaging.past_fixings;
        let future_fixings = averaging.fixing_dates.len();
        let m = (past_fixings + future_fixings) as Real;
        let accrued_average = if past_fixings == 0 {
            0.0
        } else {
            averaging.running_accumulator / m
        };
        let discount = risk_free.discount(ex_date, false)?;
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();
        // the volatility is read off the surface at the effective strike
        let effective_strike = strike - accrued_average;

        let mut results = OptionResults::from_value(0.0);
        for (key, value) in [
            ("accrued", accrued_average),
            ("discount", discount),
            ("strike", strike),
            ("effective_strike", effective_strike),
        ] {
            results.additional_results.insert(key.into(), value);
        }

        if effective_strike <= 0.0 {
            let (value, delta) = certain_exercise(
                process,
                &averaging.fixing_dates,
                payoff.option_type(),
                strike,
                accrued_average,
                m,
                discount,
            )?;
            return Ok(OptionResults {
                value,
                delta: Some(delta),
                gamma: Some(0.0),
                ..results
            });
        }

        let (ea, ea2, tn) = moments(process, &averaging.fixing_dates, effective_strike, m)?;
        // on the last day every remaining fixing is today and the average
        // is known: zero volatility (C++ counts the option as expired)
        let sigma = if tn > 0.0 {
            ((ea2 / (ea * ea)).ln() / tn).sqrt()
        } else {
            0.0
        };
        let black = BlackCalculator::new(
            payoff.option_type(),
            effective_strike,
            ea,
            sigma * tn.sqrt(),
            discount,
        )?;
        for (key, value) in [
            ("forward", ea),
            ("exp_A_2", ea2),
            ("tte", tn),
            ("sigma", sigma),
        ] {
            results.additional_results.insert(key.into(), value);
        }
        let spot = process.state_variable().value()?;
        Ok(OptionResults {
            value: black.value(),
            delta: Some(black.delta(spot)?),
            gamma: Some(black.gamma(spot)?),
            ..results
        })
    }
}

/// The value and delta when the effective strike is not positive: a call
/// will be exercised and is worth its discounted forward payoff, a put is
/// worthless (Haug, *Option Pricing Formulas*, 2nd ed., p. 193).
fn certain_exercise(
    process: &GeneralizedBlackScholesProcess,
    fixing_dates: &[rustingale_time::Date],
    option_type: OptionType,
    strike: Real,
    accrued_average: Real,
    m: Real,
    discount: Real,
) -> Result<(Real, Real)> {
    match option_type {
        OptionType::Call => {
            let spot = process.state_variable().value()?;
            let dividends = process.dividend_yield();
            let risk_free = process.risk_free_rate();
            let mut s_a_hat = accrued_average;
            for &date in fixing_dates {
                s_a_hat +=
                    spot * dividends.discount(date, false)? / risk_free.discount(date, false)? / m;
            }
            Ok((
                discount * (s_a_hat - strike),
                discount * (s_a_hat - accrued_average) / spot,
            ))
        }
        OptionType::Put => Ok((0.0, 0.0)),
    }
}

/// The first and second moments of the average, `E[A]` and `E[A²]`, from
/// each fixing's forward and Black variance at `effective_strike`, and the
/// time to the last fixing. With past fixings `m` exceeds the number of
/// future ones.
fn moments(
    process: &GeneralizedBlackScholesProcess,
    fixing_dates: &[rustingale_time::Date],
    effective_strike: Real,
    m: Real,
) -> Result<(Real, Real, Time)> {
    let spot = process.state_variable().value()?;
    let dividends = process.dividend_yield();
    let risk_free = process.risk_free_rate();
    let black_vol = process.black_volatility();
    let mut forwards = Vec::with_capacity(fixing_dates.len());
    let mut spot_vars = Vec::with_capacity(fixing_dates.len());
    let mut tn = 0.0;
    for &date in fixing_dates {
        forwards.push(spot * dividends.discount(date, false)? / risk_free.discount(date, false)?);
        tn = black_vol.time_from_reference(date);
        spot_vars.push(black_vol.black_variance_time(tn, effective_strike, false)?);
    }
    let ea = forwards.iter().sum::<Real>() / m;

    let mut ea2 = 0.0;
    for (i, &forward_i) in forwards.iter().enumerate() {
        ea2 += forward_i * forward_i * spot_vars[i].exp();
        for (&forward_j, &spot_var_j) in forwards[..i].iter().zip(&spot_vars) {
            ea2 += 2.0 * forward_i * forward_j * spot_var_j.exp();
        }
    }
    Ok((ea, ea2 / (m * m), tn))
}
