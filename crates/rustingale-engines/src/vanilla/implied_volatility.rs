//! Implied volatility of a vanilla option (`QuantLib::VanillaOption::impliedVolatility`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{Real, Result, Size, Volatility, ql_require};
use rustingale_instruments::{PricingEngine, VanillaOption, implied_volatility};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_time::ExerciseType;

use super::{AnalyticDividendEuropeanEngine, AnalyticEuropeanEngine, FdBlackScholesVanillaEngine};

/// The flat Black volatility at which `option` is worth `target_value` under
/// `process` (`QuantLib::VanillaOption::impliedVolatility`).
///
/// For each trial volatility the process is rebuilt with a [`BlackConstantVol`] on
/// the original vol surface's reference date, calendar and day counter, and the
/// option is repriced: analytically for a European exercise, and with a default
/// [`FdBlackScholesVanillaEngine`] for American and Bermudan ones. `process` itself
/// is untouched.
///
/// Use [`vanilla_implied_volatility_with_dividends`] for a stock paying discrete
/// cash dividends.
///
/// C++ defaults: `accuracy = 1e-4`, `max_evaluations = 100`, `min_vol = 1e-7`,
/// `max_vol = 4.0`.
///
/// # Errors
/// Returns an error if the option has expired or the solver or an engine fails.
pub fn vanilla_implied_volatility(
    option: &VanillaOption,
    target_value: Real,
    process: &GeneralizedBlackScholesProcess,
    accuracy: Real,
    max_evaluations: Size,
    min_vol: Volatility,
    max_vol: Volatility,
) -> Result<Volatility> {
    vanilla_implied_volatility_with_dividends(
        option,
        target_value,
        process,
        &[],
        accuracy,
        max_evaluations,
        min_vol,
        max_vol,
    )
}

/// The flat Black volatility at which `option` on a stock paying the cash
/// `dividends` is worth `target_value` under `process` (the C++
/// `VanillaOption::impliedVolatility` overload taking a `DividendSchedule`).
///
/// As [`vanilla_implied_volatility`], but a European option is repriced with
/// [`AnalyticDividendEuropeanEngine`] and an American or Bermudan one with an
/// [`FdBlackScholesVanillaEngine`] paying `dividends`; with no dividends the two
/// functions agree.
///
/// # Errors
/// Returns an error if the option has expired or the solver or an engine fails.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the C++ impliedVolatility overload"
)]
pub fn vanilla_implied_volatility_with_dividends(
    option: &VanillaOption,
    target_value: Real,
    process: &GeneralizedBlackScholesProcess,
    dividends: &[Arc<dyn Dividend>],
    accuracy: Real,
    max_evaluations: Size,
    min_vol: Volatility,
    max_vol: Volatility,
) -> Result<Volatility> {
    let maturity = option.exercise().last_date()?;
    ql_require!(
        maturity >= process.risk_free_rate().reference_date(),
        "option expired"
    );
    let exercise_type = option.exercise().exercise_type();
    let black_vol = process.black_volatility();
    implied_volatility(
        target_value,
        accuracy,
        max_evaluations,
        min_vol,
        max_vol,
        |vol| {
            let flat_vol = Arc::new(BlackConstantVol::new(
                black_vol.reference_date(),
                black_vol.calendar().clone(),
                vol,
                black_vol.day_counter().clone(),
            ));
            let trial = Arc::new(GeneralizedBlackScholesProcess::new(
                Arc::clone(process.state_variable()),
                Arc::clone(process.dividend_yield()),
                Arc::clone(process.risk_free_rate()),
                flat_vol,
            ));
            let results = match exercise_type {
                ExerciseType::European if dividends.is_empty() => {
                    AnalyticEuropeanEngine::new(trial).calculate(option)?
                }
                ExerciseType::European => {
                    AnalyticDividendEuropeanEngine::new(trial, dividends.to_vec())
                        .calculate(option)?
                }
                ExerciseType::American | ExerciseType::Bermudan => {
                    FdBlackScholesVanillaEngine::new(trial)
                        .with_dividends(dividends.to_vec())
                        .calculate(option)?
                }
                _ => {
                    return Err(rustingale_core::QlError::InvalidArgument(format!(
                        "unsupported exercise type: {exercise_type:?}"
                    )));
                }
            };
            Ok(results.value)
        },
    )
}
