//! Market data of several Black-Scholes processes at one date (C++
//! `detail::VectorBsmProcessExtractor`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, close_enough};
use rustingale_instruments::{BasketOption, OptionResults};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::Date;

/// One value per process.
fn extract(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    f: impl Fn(&GeneralizedBlackScholesProcess) -> Result<Real>,
) -> Result<Vec<Real>> {
    processes.iter().map(|p| f(p)).collect()
}

/// The spots.
pub(super) fn spots(processes: &[Arc<GeneralizedBlackScholesProcess>]) -> Vec<Real> {
    processes.iter().map(|p| p.x0()).collect()
}

/// The dividend discount factors to `date`.
pub(super) fn dividend_discounts(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    date: Date,
) -> Result<Vec<Real>> {
    extract(processes, |p| p.dividend_yield().discount(date, false))
}

/// The Black variances to `date` at the spots.
pub(super) fn black_variances(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    date: Date,
) -> Result<Vec<Real>> {
    extract(processes, |p| {
        p.black_volatility().black_variance(date, p.x0(), false)
    })
}

/// The Black volatilities to `date` at the spots times the square roots of
/// their times (C++ `getBlackStdDev`, which keeps the volatilities' signs).
pub(super) fn black_std_devs(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    date: Date,
) -> Result<Vec<Real>> {
    extract(processes, |p| {
        let vol_ts = p.black_volatility();
        let maturity = vol_ts.time_from_reference(date);
        Ok(vol_ts.black_vol(date, p.x0(), false)? * maturity.sqrt())
    })
}

/// The common risk-free discount factor to `date` (C++
/// `getInterestRateDf`).
pub(super) fn interest_rate_discount(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    date: Date,
) -> Result<Real> {
    let discounts = extract(processes, |p| p.risk_free_rate().discount(date, false))?;
    if discounts[1..]
        .iter()
        .all(|&d| close_enough(d, discounts[0]))
    {
        Ok(discounts[0])
    } else {
        Err(QlError::InvalidArgument(
            "interest rates need to be the same for all underlyings".into(),
        ))
    }
}

/// An option on its expiry day: worth its payoff on today's spots.
/// Rust-only: C++'s instrument counts an option expiring today as expired
/// and never calls the engine, while here it is alive until the day after
/// its last date, as for the other options.
///
/// # Errors
/// Returns an error if the payoff cannot be evaluated on the spots.
pub(super) fn expiry_day_results(
    processes: &[Arc<GeneralizedBlackScholesProcess>],
    option: &BasketOption,
) -> Result<OptionResults> {
    Ok(OptionResults {
        value: option.payoff().value(&spots(processes))?,
        ..OptionResults::default()
    })
}
