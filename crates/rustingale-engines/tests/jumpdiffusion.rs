//! Port of QuantLib `test-suite/jumpdiffusion.cpp`.
//!
//! C++ reprices one option after setting quotes and moving the global evaluation
//! date. Here each scenario builds its own immutable market and engine; a moved
//! evaluation date is a market built on that date. `Date::todaysDate()` is
//! replaced by a fixed date.

use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::JumpDiffusionEngine;
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::processes::Merton76Process;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

const CALL: OptionType = OptionType::Call;
const PUT: OptionType = OptionType::Put;

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

/// C++ `timeToDays` (Actual/360 days).
fn time_to_days(today: Date, t: Real) -> Date {
    today + (t * 360.0 + 0.5) as i32
}

/// Merton-76 market on `today`, all curves Actual/360 (C++ `flatRate`/`flatVol`).
#[expect(
    clippy::too_many_arguments,
    reason = "one argument per market quantity"
)]
fn merton76(
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    intensity: Real,
    mean_log_jump: Real,
    jump_vol: Real,
) -> Arc<Merton76Process> {
    let dc = DayCounter::new(Actual360::new());
    Arc::new(Merton76Process::new(
        SimpleQuote::new(s).into_arc(),
        Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap()),
        Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap()),
        Arc::new(BlackConstantVol::new(
            today,
            Calendar::new(NullCalendar::new()),
            v,
            dc,
        )),
        SimpleQuote::new(intensity).into_arc(),
        SimpleQuote::new(mean_log_jump).into_arc(),
        SimpleQuote::new(jump_vol).into_arc(),
    ))
}

/// C++ `HaugMertonData`: type, strike, spot, q, r, t, total vol, jump intensity,
/// share of the variance from jumps (Haug's gamma), value, tolerance.
type HaugMertonData = (
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

/// Haug, "Option pricing formulas", McGraw-Hill 1998, p. 9. Haug truncates the
/// series at 11 terms, which does not guarantee 1e-2; values that differ from
/// Haug's are noted.
#[expect(clippy::approx_constant, reason = "Haug's table")]
const HAUG_MERTON_VALUES: &[HaugMertonData] = &[
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 20.67, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 21.74, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 23.63, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 20.65, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 21.70, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 23.61, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 20.64, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 21.70, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 23.61, 1e-2,
    ), // Haug 23.28
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 11.00, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 12.74, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 15.40, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 10.98, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 12.75, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 15.42, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 10.98, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 12.75, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 15.42, 1e-2,
    ), // Haug 15.20
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 3.42, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 5.88, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 8.95, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 3.51, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 5.96, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 9.02, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 3.53, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 5.97, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 9.03, 1e-2,
    ), // Haug 8.89
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 0.55, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 2.11, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 4.67, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 0.56, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 2.16, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 4.73, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 0.56, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 2.17, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 4.74, 1e-2,
    ), // Haug 4.66
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.25, 0.10, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.25, 0.64, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.25, 2.23, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.25, 0.06, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.25, 0.63, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.25, 2.25, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.25, 0.05, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.25, 0.62, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.25, 2.25, 1e-2,
    ), // Haug 2.21
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 20.72, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 21.83, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 23.71, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 20.66, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 21.73, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 23.63, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 20.65, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 21.71, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 23.61, 1e-2,
    ), // Haug 23.28
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 11.04, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 12.72, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 15.34, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 11.02, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 12.76, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 15.41, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 11.00, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 12.75, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 15.41, 1e-2,
    ), // Haug 15.18
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 3.14, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 5.58, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 8.71, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 3.39, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 5.87, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 8.96, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 3.46, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 5.93, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 9.00, 1e-2,
    ), // Haug 8.85
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 0.53, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 1.93, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 4.42, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 0.58, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 2.11, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 4.67, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 0.57, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 2.14, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 4.71, 1e-2,
    ), // Haug 4.62
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.50, 0.19, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.50, 0.71, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.50, 2.15, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.50, 0.10, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.50, 0.66, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.50, 2.23, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.50, 0.07, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.50, 0.64, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.50, 2.24, 1e-2,
    ), // Haug 2.19
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 20.79, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 21.96, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 23.86, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 20.68, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 21.78, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 23.67, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 20.66, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 21.74, 1e-2,
    ),
    (
        CALL, 80.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 23.64, 1e-2,
    ), // Haug 23.30
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 11.11, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 12.75, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 15.30, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 11.09, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 12.78, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 15.39, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 11.04, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 12.76, 1e-2,
    ),
    (
        CALL, 90.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 15.40, 1e-2,
    ), // Haug 15.17
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 2.70, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 5.08, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 8.24, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 3.16, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 5.71, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 8.85, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 3.33, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 5.85, 1e-2,
    ),
    (
        CALL, 100.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 8.95, 1e-2,
    ), // Haug 8.79
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 0.54, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 1.69, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 3.99, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 0.62, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 2.05, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 4.57, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 0.60, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 2.11, 1e-2,
    ),
    (
        CALL, 110.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 4.66, 1e-2,
    ), // Haug 4.56
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 1.0, 0.75, 0.29, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 1.0, 0.75, 0.84, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 1.0, 0.75, 2.09, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 5.0, 0.75, 0.15, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 5.0, 0.75, 0.71, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 5.0, 0.75, 2.21, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.10, 0.25, 10.0, 0.75, 0.11, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.25, 0.25, 10.0, 0.75, 0.67, 1e-2,
    ),
    (
        CALL, 120.00, 100.00, 0.00, 0.08, 0.50, 0.25, 10.0, 0.75, 2.23, 1e-2,
    ), // Haug 2.17
];

#[test]
fn test_merton76() {
    let today = today();
    for &(option_type, strike, s, q, r, t, v, intensity, gamma, expected, tol) in HAUG_MERTON_VALUES
    {
        // delta and z in Haug's notation
        let jump_vol = v * (gamma / intensity).sqrt();
        let diffusion_vol = v * (1.0 - gamma).sqrt();
        // Haug assumes a zero mean jump
        let mean_log_jump = (1.0_f64 + 0.0).ln() - 0.5 * jump_vol * jump_vol;
        let total_vol = (intensity * jump_vol * jump_vol + diffusion_vol * diffusion_vol).sqrt();
        assert!(
            (total_vol - v).abs() < 1e-13,
            "{} mismatch",
            (total_vol - v).abs()
        );

        let engine = JumpDiffusionEngine::new(merton76(
            today,
            s,
            q,
            r,
            diffusion_vol,
            intensity,
            mean_log_jump,
            jump_vol,
        ));
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(time_to_days(today, t)),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        assert!(
            (calculated - expected).abs() <= tol,
            "{option_type:?} K={strike} t={t} v={v} intensity={intensity} gamma={gamma}: \
             expected {expected}, calculated {calculated}"
        );
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "C++'s nested scenario loops")]
fn test_greeks() {
    let today = today();
    let u = 100.0;
    let t = 5.0;
    let v = 0.11;
    let dc = DayCounter::new(Actual360::new());
    for option_type in [PUT, CALL] {
        for strike in [50.0, 100.0, 150.0] {
            for intensity in [1.0, 5.0] {
                for mean_log_jump in [-0.20, 0.0, 0.20] {
                    for jump_vol in [0.01, 0.25] {
                        let option = VanillaOption::new(
                            PlainVanillaPayoff::new(option_type, strike),
                            Exercise::european(time_to_days(today, t)),
                        );
                        for q in [-0.05, 0.0, 0.05] {
                            for r in [0.0, 0.01, 0.2] {
                                // the greeks are sensitive to the convergence level
                                let price = |today: Date,
                                             s: Real,
                                             q: Real,
                                             r: Real,
                                             v: Real|
                                 -> OptionResults {
                                    JumpDiffusionEngine::new(merton76(
                                        today,
                                        s,
                                        q,
                                        r,
                                        v,
                                        intensity,
                                        mean_log_jump,
                                        jump_vol,
                                    ))
                                    .with_relative_accuracy(1e-8)
                                    .calculate(&option)
                                    .unwrap()
                                };
                                let results = price(today, u, q, r, v);
                                if results.value <= u * 1.0e-5 {
                                    continue;
                                }
                                let du = u * 1.0e-5;
                                let (up, down) =
                                    (price(today, u + du, q, r, v), price(today, u - du, q, r, v));
                                let dr = 1.0e-5;
                                let dq = 1.0e-5;
                                let dv = v * 1.0e-4;
                                let dt = dc.year_fraction(today - 1, today + 1);
                                let expected = [
                                    (
                                        "delta",
                                        (up.value - down.value) / (2.0 * du),
                                        results.delta().unwrap(),
                                        1.0e-4,
                                    ),
                                    (
                                        "gamma",
                                        (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du),
                                        results.gamma().unwrap(),
                                        1.0e-4,
                                    ),
                                    (
                                        "rho",
                                        (price(today, u, q, r + dr, v).value
                                            - price(today, u, q, r - dr, v).value)
                                            / (2.0 * dr),
                                        results.rho().unwrap(),
                                        1.0e-4,
                                    ),
                                    (
                                        "divRho",
                                        (price(today, u, q + dq, r, v).value
                                            - price(today, u, q - dq, r, v).value)
                                            / (2.0 * dq),
                                        results.dividend_rho().unwrap(),
                                        1.0e-4,
                                    ),
                                    (
                                        "vega",
                                        (price(today, u, q, r, v + dv).value
                                            - price(today, u, q, r, v - dv).value)
                                            / (2.0 * dv),
                                        results.vega().unwrap(),
                                        1.0e-4,
                                    ),
                                    (
                                        "theta",
                                        (price(today + 1, u, q, r, v).value
                                            - price(today - 1, u, q, r, v).value)
                                            / dt,
                                        results.theta().unwrap(),
                                        1.1e-4,
                                    ),
                                ];
                                for (greek, expected, calculated, tol) in expected {
                                    let error = (expected - calculated).abs();
                                    assert!(
                                        error <= tol,
                                        "{option_type:?} K={strike} q={q} r={r} intensity={intensity} \
                                         mean log jump={mean_log_jump} jump vol={jump_vol}: {greek} \
                                         expected {expected}, calculated {calculated}, error {error}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}
