//! Implied volatility of a barrier option
//! (`QuantLib::BarrierOption::impliedVolatility`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{QlError, Real, Result, Size, Volatility, ql_require};
use rustingale_instruments::{
    BarrierOption, DoubleBarrierOption, PricingEngine, SoftBarrierOption, implied_volatility,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_time::ExerciseType;

use super::{
    AnalyticBarrierEngine, AnalyticDoubleBarrierEngine, AnalyticSoftBarrierEngine,
    FdBlackScholesBarrierEngine,
};

/// The flat Black volatility at which the European barrier `option` is worth
/// `target_value` under `process` (`QuantLib::BarrierOption::impliedVolatility`
/// without dividends).
///
/// For each trial volatility the process is rebuilt with a [`BlackConstantVol`]
/// on the original vol surface's reference date, calendar and day counter, and
/// the option is repriced with [`AnalyticBarrierEngine`]. `process` itself is
/// untouched.
///
/// C++ defaults: `accuracy = 1e-4`, `max_evaluations = 100`, `min_vol = 1e-7`,
/// `max_vol = 4.0`.
///
/// # Errors
/// Returns an error if the option has expired or is not European, or if the
/// solver or the engine fails.
pub fn barrier_implied_volatility(
    option: &BarrierOption,
    target_value: Real,
    process: &GeneralizedBlackScholesProcess,
    accuracy: Real,
    max_evaluations: Size,
    min_vol: Volatility,
    max_vol: Volatility,
) -> Result<Volatility> {
    barrier_implied_volatility_with_dividends(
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

/// The flat Black volatility at which the European barrier `option` on a
/// stock paying the cash `dividends` is worth `target_value` under `process`
/// (the C++ `BarrierOption::impliedVolatility` overload taking a
/// `DividendSchedule`).
///
/// As [`barrier_implied_volatility`], to which it reduces with no dividends;
/// with dividends the option is repriced with an
/// [`FdBlackScholesBarrierEngine`] paying them, on C++'s default grid.
///
/// # Errors
/// Returns an error if the option has expired or is not European, or if the
/// solver or the engine fails.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors the C++ impliedVolatility overload"
)]
pub fn barrier_implied_volatility_with_dividends(
    option: &BarrierOption,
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
    if option.exercise().exercise_type() != ExerciseType::European {
        return Err(QlError::InvalidArgument(
            "engine not available for non-European barrier option".into(),
        ));
    }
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
            let results = if dividends.is_empty() {
                AnalyticBarrierEngine::new(trial).calculate(option)?
            } else {
                FdBlackScholesBarrierEngine::new(trial)
                    .with_dividends(dividends.to_vec())
                    .calculate(option)?
            };
            Ok(results.value)
        },
    )
}

/// The flat Black volatility at which the European double-barrier `option`
/// is worth `target_value` under `process`
/// (`QuantLib::DoubleBarrierOption::impliedVolatility`).
///
/// For each trial volatility the process is rebuilt with a [`BlackConstantVol`]
/// on the original vol surface's reference date, calendar and day counter, and
/// the option is repriced with [`AnalyticDoubleBarrierEngine`]. `process`
/// itself is untouched.
///
/// C++ defaults: `accuracy = 1e-4`, `max_evaluations = 100`, `min_vol = 1e-7`,
/// `max_vol = 4.0`.
///
/// # Errors
/// Returns an error if the option has expired or is not European, or if the
/// solver or the engine fails.
pub fn double_barrier_implied_volatility(
    option: &DoubleBarrierOption,
    target_value: Real,
    process: &GeneralizedBlackScholesProcess,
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
    if option.exercise().exercise_type() != ExerciseType::European {
        return Err(QlError::InvalidArgument(
            "engine not available for non-European barrier option".into(),
        ));
    }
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
            Ok(AnalyticDoubleBarrierEngine::new(trial)
                .calculate(option)?
                .value)
        },
    )
}

/// The flat Black volatility at which the European soft-barrier `option`
/// is worth `target_value` under `process`
/// (`QuantLib::SoftBarrierOption::impliedVolatility`).
///
/// For each trial volatility the process is rebuilt with a [`BlackConstantVol`]
/// on the original vol surface's reference date, calendar and day counter, and
/// the option is repriced with [`AnalyticSoftBarrierEngine`]. `process`
/// itself is untouched.
///
/// C++ defaults: `accuracy = 1e-4`, `max_evaluations = 100`, `min_vol = 1e-6`,
/// `max_vol = 4.0`.
///
/// # Errors
/// Returns an error if the option has expired or is not European, or if the
/// solver or the engine fails.
pub fn soft_barrier_implied_volatility(
    option: &SoftBarrierOption,
    target_value: Real,
    process: &GeneralizedBlackScholesProcess,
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
    if option.exercise().exercise_type() != ExerciseType::European {
        return Err(QlError::InvalidArgument(
            "engine not available for non-European soft barrier option".into(),
        ));
    }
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
            Ok(AnalyticSoftBarrierEngine::new(trial)
                .calculate(option)?
                .value)
        },
    )
}
