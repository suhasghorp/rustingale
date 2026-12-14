//! Port of QuantLib `test-suite/barrieroption.cpp`: the analytic,
//! finite-difference (Black-Scholes and Heston), binomial and Monte Carlo
//! engines' cases. The perturbative and vanna-volga cases test
//! `ql/experimental` and are in `rustingale-experimental`.
//!
//! C++ reprices one option after setting quotes and relinking handles; here
//! each scenario builds its own immutable market.

use std::sync::{Arc, RwLock};

use rustingale_cashflows::{Dividend, FixedDividend};

use rustingale_core::{
    CashOrNothingPayoff, OptionType, Payoff, PlainVanillaPayoff, Real, SimpleQuote, StrikedPayoff,
};
use rustingale_engines::vanilla::{BinomialTreeType, FdBlackScholesVanillaEngine};
use rustingale_engines::{
    AnalyticBarrierEngine, AnalyticEuropeanEngine, BarrierDiscretization, BinomialBarrierEngine,
    FdBlackScholesBarrierEngine, FdBlackScholesRebateEngine, FdHestonBarrierEngine,
    FdHestonRebateEngine, McAccuracy, McBarrierEngine, McTimeSteps, barrier_implied_volatility,
    barrier_implied_volatility_with_dividends,
};
use rustingale_instruments::{BarrierOption, BarrierType, PricingEngine, VanillaOption};
use rustingale_math::interpolations::Bicubic;
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::equity::HestonModel;
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::{
    BlackScholesProcess, GeneralizedBlackScholesProcess, HestonProcess,
};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTimeExtrapolation, LocalConstantVol,
};
use rustingale_termstructures::yields::{FlatForward, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Business252};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use BarrierType::{DownIn, DownOut, UpIn, UpOut};
use OptionType::{Call, Put};

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn flat_vol(today: Date, v: Real, dc: DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        v,
        dc,
    ))
}

/// Flat Black-Scholes-Merton market on `today`, all curves `dc`.
fn process_on(
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap()),
            flat_vol(today, v, dc.clone()),
        )
        .unwrap(),
    )
}

fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process_on(today(), s, q, r, v, &a360())
}

fn value(option: &BarrierOption, process: Arc<GeneralizedBlackScholesProcess>) -> Real {
    AnalyticBarrierEngine::new(process)
        .calculate(option)
        .unwrap()
        .value
}

#[test]
fn test_parity() {
    let today = today();
    let r_ts = Arc::new(FlatForward::continuous(today, 0.01, a360()).unwrap());
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let exercise = Exercise::european(today + Period::new(6, TimeUnit::Months));
    let knock_in = BarrierOption::new(DownIn, 90.0, 0.0, payoff, exercise.clone());
    let knock_out = BarrierOption::new(DownOut, 90.0, 0.0, payoff, exercise.clone());
    let european = VanillaOption::new(payoff, exercise);
    // again with different day counters: the engine's mu is (r - q) / vol^2,
    // r on the rates' times and vol^2 on the vol's, so the knock-in and
    // knock-out no longer add up to the Black price exactly. The gap depends
    // on the business days in the period: 4.3e-7 on the fixture date, above
    // C++'s 1e-7, which its run dates may or may not meet.
    let business252 = DayCounter::new(Business252::new(Calendar::new(Target::new())));
    for (vol_dc, tolerance) in [(a360(), 1e-7), (business252, 1e-6)] {
        let process = Arc::new(
            BlackScholesProcess::with_constant_vol(
                SimpleQuote::new(100.0).into_arc(),
                r_ts.clone(),
                flat_vol(today, 0.20, vol_dc),
            )
            .unwrap()
            .into_inner(),
        );
        let replicated =
            value(&knock_in, Arc::clone(&process)) + value(&knock_out, Arc::clone(&process));
        let expected = AnalyticEuropeanEngine::new(process)
            .calculate(&european)
            .unwrap()
            .value;
        let error = (replicated - expected).abs();
        assert!(
            error <= tolerance,
            "replicated {replicated}, expected {expected}, error {error}"
        );
    }
}

#[test]
fn test_put_call_symmetry() {
    let cases = [
        (90.0, 95.0, DownOut, 111.11111, 105.26315, UpOut),
        (95.0, 95.0, DownOut, 105.26315, 105.26315, UpOut),
        (100.0, 95.0, DownOut, 100.0, 105.26315, UpOut),
        (105.0, 95.0, DownOut, 95.23809, 105.26315, UpOut),
        (110.0, 95.0, DownOut, 90.90909, 105.26315, UpOut),
        (90.0, 120.0, UpOut, 111.11111, 83.33333, DownOut),
        (95.0, 120.0, UpOut, 105.26315, 83.33333, DownOut),
        (100.0, 120.0, UpOut, 100.0, 83.33333, DownOut),
        (105.0, 120.0, UpOut, 95.23809, 83.33333, DownOut),
        (110.0, 120.0, UpOut, 90.90909, 83.33333, DownOut),
    ];
    let r = 0.01;
    let spot = 100.0;
    let exercise = Exercise::european(today() + 360);
    let call_process = process(spot, 0.0, r, 0.25);
    let put_process = process(spot, r, 0.0, 0.25);
    for (call_strike, call_barrier, call_type, put_strike, put_barrier, put_type) in cases {
        let put = BarrierOption::new(
            put_type,
            put_barrier,
            0.0,
            PlainVanillaPayoff::new(Put, put_strike),
            exercise.clone(),
        );
        let call = BarrierOption::new(
            call_type,
            call_barrier,
            0.0,
            PlainVanillaPayoff::new(Call, call_strike),
            exercise.clone(),
        );
        let put_value = value(&put, Arc::clone(&put_process));
        let call_value = value(&call, Arc::clone(&call_process));
        let error = (put_value - put_strike / spot * call_value).abs();
        assert!(error <= 1e-4, "call strike {call_strike}: error {error}");
    }
}

/// `(barrier type, barrier, rebate, type, American, strike, spot, q, r, t,
/// vol, result, tol)`.
type NewBarrierOptionData = (
    BarrierType,
    Real,
    Real,
    OptionType,
    bool,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

#[rustfmt::skip]
const HAUG_VALUES: [NewBarrierOptionData; 96] = [
    // "Option pricing formulas", E.G. Haug, McGraw-Hill 1998 pag. 72
    (DownOut, 95.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 9.0246, 1.0e-4),
    (DownOut, 95.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 6.7924, 1.0e-4),
    (DownOut, 95.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.8759, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.6789, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.3580, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.3453, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 7.7627, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.0109, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.0576, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 13.8333, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 7.8494, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.9795, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 14.1112, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 8.4482, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.5910, 1.0e-4),
    (DownOut, 95.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 8.8334, 1.0e-4),
    (DownOut, 95.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 7.0285, 1.0e-4),
    (DownOut, 95.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 5.4137, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.6341, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.4389, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.4315, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 9.0093, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 5.1370, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.8517, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 14.8816, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 9.2045, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 5.3043, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 15.2098, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 9.7278, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 5.8350, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.2798, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.2947, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.6252, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.7760, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 5.4932, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 7.5187, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.9586, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 6.5677, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 11.9752, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.2845, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 5.9085, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 11.6465, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 1.4653, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.3721, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 7.0846, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.4170, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.4258, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.6246, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.0000, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 4.2293, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 5.8032, 1.0e-4),
    (UpOut, 105.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 7.5649, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.8769, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 7.7989, 1.0e-4),
    (DownIn, 95.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 13.3078, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 3.3328, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 7.2636, 1.0e-4),
    (DownIn, 100.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 12.9713, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 90.0, 100.0, 0.04, 0.08, 0.50, 0.30, 2.0658, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 100.0, 100.0, 0.04, 0.08, 0.50, 0.30, 4.4226, 1.0e-4),
    (UpIn, 105.0, 3.0, Put, false, 110.0, 100.0, 0.04, 0.08, 0.50, 0.30, 8.3686, 1.0e-4),
    // American exercise: values computed with 400 steps of Haug's VBA code
    // (handles only out options)
    (DownOut, 95.0, 0.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 10.4655, 1.0e-4),
    (DownOut, 95.0, 0.0, Call, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.5159, 1.0e-4),
    (DownOut, 95.0, 0.0, Call, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.5971, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Call, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (UpOut, 105.0, 0.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 11.8076, 1.0e-4),
    (UpOut, 105.0, 0.0, Call, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.3993, 1.0e-4),
    (UpOut, 105.0, 3.0, Call, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.3457, 1.0e-4),
    (DownOut, 95.0, 3.0, Put, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.2795, 1.0e-4),
    (DownOut, 95.0, 0.0, Put, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.3512, 1.0e-4),
    (DownOut, 95.0, 0.0, Put, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 11.5773, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (DownOut, 100.0, 3.0, Put, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.0000, 1.0e-4),
    (UpOut, 105.0, 0.0, Put, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 1.4763, 1.0e-4),
    (UpOut, 105.0, 0.0, Put, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 3.3001, 1.0e-4),
    (UpOut, 105.0, 0.0, Put, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 10.0000, 1.0e-4),
    // some American in-options: results (roughly) verified with other
    // numerical methods
    (DownIn, 95.0, 3.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 7.7615, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, true, 100.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.0118, 1.0e-4),
    (DownIn, 95.0, 3.0, Call, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 2.0544, 1.0e-4),
    (DownIn, 100.0, 3.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 13.8308, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, true, 90.0, 100.0, 0.04, 0.08, 0.50, 0.25, 14.1150, 1.0e-4),
    (UpIn, 105.0, 3.0, Call, true, 110.0, 100.0, 0.04, 0.08, 0.50, 0.25, 4.5900, 1.0e-4),
];

/// The analytic engine's part of C++'s `testHaugValues`: European values, and
/// a zero spot, a triggered barrier or an American exercise refused. The
/// finite-difference and binomial engines' parts follow with those engines.
#[test]
fn test_haug_values() {
    let mut priced = 0;
    let mut tree_priced = 0;
    for (
        barrier_type,
        barrier,
        rebate,
        option_type,
        is_american,
        strike,
        s,
        q,
        r,
        t,
        v,
        expected,
        tol,
    ) in HAUG_VALUES
    {
        let ex_date = today() + (t * 360.0).round() as i32;
        let exercise = if is_american {
            Exercise::american_until(ex_date, false)
        } else {
            Exercise::european(ex_date)
        };
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let triggered_barrier = if barrier_type.is_down() {
            s * 1.01
        } else {
            s * 0.99
        };
        for (zero_spot, triggered) in [(false, false), (true, false), (false, true)] {
            let option = BarrierOption::new(
                barrier_type,
                if triggered {
                    triggered_barrier
                } else {
                    barrier
                },
                rebate,
                payoff,
                exercise.clone(),
            );
            let process = process(if zero_spot { 0.0 } else { s }, q, r, v);
            let analytic = AnalyticBarrierEngine::new(Arc::clone(&process)).calculate(&option);
            let fd = FdBlackScholesBarrierEngine::new(Arc::clone(&process))
                .with_t_grid(200)
                .with_x_grid(400)
                .calculate(&option);
            if !zero_spot && !triggered && !is_american {
                for (engine, result, tol) in [("analytic", analytic, tol), ("fd", fd, 5.0e-3)] {
                    let calculated = result.unwrap().value;
                    let error = (calculated - expected).abs();
                    assert!(
                        error <= tol,
                        "{engine} {barrier_type} {option_type:?} barrier {barrier} strike \
                         {strike} vol {v}: expected {expected}, calculated {calculated}, \
                         error {error}"
                    );
                }
                priced += 1;
            } else {
                assert!(
                    analytic.is_err(),
                    "{barrier_type} {option_type:?}: no error"
                );
                assert!(fd.is_err(), "fd {barrier_type} {option_type:?}: no error");
            }
            // both trees with C++'s Boyle-Lau steps (the C++ comment says
            // Derman-Kani runs without them, but its code does not)
            for (discretization, tol) in [
                (BarrierDiscretization::Plain, 1.1e-2),
                (BarrierDiscretization::DermanKani, 4e-2),
            ] {
                let result = BinomialBarrierEngine::new(
                    Arc::clone(&process),
                    BinomialTreeType::CoxRossRubinstein,
                    400,
                )
                .unwrap()
                .with_discretization(discretization)
                .calculate(&option);
                if !zero_spot && !triggered {
                    let calculated = result.unwrap().value;
                    let error = (calculated - expected).abs();
                    assert!(
                        error <= tol,
                        "{discretization:?} {barrier_type} {option_type:?} american \
                         {is_american} barrier {barrier} strike {strike} vol {v}: expected \
                         {expected}, calculated {calculated}, error {error}"
                    );
                    tree_priced += 1;
                } else {
                    assert!(result.is_err(), "{discretization:?}: no error");
                }
            }
        }
    }
    assert_eq!(priced, 72);
    assert_eq!(tree_priced, 2 * 96);
}

#[test]
fn test_babsiri_values_analytic() {
    // "Simulating Path-Dependent Options: A New Approach" - M. El Babsiri and
    // G. Noel, Journal of Derivatives; Winter 1998; 6, 2
    let values = [
        (DownIn, 0.10, 100.0, 90.0, 0.07187, 0.0),
        (DownIn, 0.15, 100.0, 90.0, 0.60638, 0.0),
        (DownIn, 0.20, 100.0, 90.0, 1.64005, 0.0),
        (DownIn, 0.25, 100.0, 90.0, 2.98495, 0.0),
        (DownIn, 0.30, 100.0, 90.0, 4.50952, 0.0),
        (UpIn, 0.10, 100.0, 110.0, 4.79148, 0.0),
        (UpIn, 0.15, 100.0, 110.0, 7.08268, 0.0),
        (UpIn, 0.20, 100.0, 110.0, 9.11008, 0.0),
        (UpIn, 0.25, 100.0, 110.0, 11.06148, 0.0),
        (UpIn, 0.30, 100.0, 110.0, 12.98351, 0.0),
    ];
    let (underlying_price, rebate, r, q) = (100.0, 0.0, 0.05, 0.02);
    let exercise = Exercise::european(today() + 360);
    for (barrier_type, v, strike, barrier, call_value, _) in values {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(Call, strike),
            exercise.clone(),
        );
        let calculated = value(&option, process(underlying_price, q, r, v));
        let error = (calculated - call_value).abs();
        assert!(
            error <= 1.0e-5,
            "{barrier_type} vol {v}: {calculated} vs {call_value}"
        );
    }
}

#[test]
fn test_beaglehole_values_analytic() {
    // "Going to Extreme: Correcting Simulation Bias in Exotic Option
    // Valuation" - D.R. Beaglehole, P.H. Dybvig and G. Zhou, Financial
    // Analysts Journal; Jan / Feb 1997; 53, 1
    let values = [(DownOut, 0.50, 50.0, 45.0, 5.477, 0.0)];
    let (underlying_price, rebate, r, q) = (50.0, 0.0, (1.0_f64 + 0.1).ln(), 0.00);
    let exercise = Exercise::european(today() + 360);
    for (barrier_type, v, strike, barrier, call_value, _) in values {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(Call, strike),
            exercise.clone(),
        );
        let calculated = value(&option, process(underlying_price, q, r, v));
        let error = (calculated - call_value).abs();
        assert!(
            error <= 1.0e-3,
            "{barrier_type} barrier {barrier}: {calculated} vs {call_value}"
        );
    }
}

/// The analytic half of C++'s `testImpliedVolatility`; the half with
/// dividends needs the finite-difference engine.
#[test]
fn test_implied_volatility_analytic() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(11, Month::February, 2018).unwrap();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let bs_process = process_on(today, 100.0, 0.0, 0.05, 0.0, &dc);
    let (strike, rebate) = (105.0, 5.0);
    let payoff = PlainVanillaPayoff::new(Put, strike);
    let exercise = Exercise::european(maturity);
    for (barrier, barrier_type, target) in [
        (90.0, DownOut, 1.0),
        (110.0, UpOut, 1.0),
        (90.0, DownIn, 5.0),
        (110.0, UpIn, 5.0),
    ] {
        let option = BarrierOption::new(barrier_type, barrier, rebate, payoff, exercise.clone());
        let implied =
            barrier_implied_volatility(&option, target, &bs_process, 1e-6, 100, 1e-7, 4.0).unwrap();
        let calculated = value(&option, process_on(today, 100.0, 0.0, 0.05, implied, &dc));
        let diff = (calculated - target).abs();
        assert!(diff <= 1e-5, "{barrier_type}: {calculated} vs {target}");
    }
}

#[test]
fn test_low_volatility() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(11, Month::February, 2018).unwrap();
    let maturity = today + Period::new(1, TimeUnit::Years);
    #[rustfmt::skip]
    let checks = [
        // strike, type, barrier, barrier type, rebate, r, q, expected
        (105.0, Put, 107.0, UpOut, 4.0, 0.03, 0.01, 3.0),  // fwd = 102, put, ITM, k < H
        (109.0, Put, 107.0, UpOut, 4.0, 0.03, 0.01, 7.0),  // fwd = 102, put, ITM, k > H
        (100.0, Put, 107.0, UpOut, 4.0, 0.03, 0.01, 0.0),  // fwd = 102, put, OTM
        (99.0, Put, 101.0, UpOut, 4.0, 0.03, 0.01, 4.0),   // fwd = 102, knocked out, k < H
        (105.0, Put, 101.0, UpOut, 4.0, 0.03, 0.01, 4.0),  // fwd = 102, knocked out, k > H
        (105.0, Call, 107.0, UpOut, 4.0, 0.03, 0.01, 0.0), // fwd = 102, call, OTM, k < H
        (109.0, Call, 107.0, UpOut, 4.0, 0.03, 0.01, 0.0), // fwd = 102, call, OTM, k > H
        (100.0, Call, 107.0, UpOut, 4.0, 0.03, 0.01, 2.0), // fwd = 102, call, ITM
        (105.0, Call, 101.0, UpOut, 4.0, 0.03, 0.01, 4.0), // fwd = 102, knocked out, k < H
        (99.0, Call, 101.0, UpOut, 4.0, 0.03, 0.01, 4.0),  // fwd = 102, knocked out, k > H
        (105.0, Put, 107.0, UpIn, 4.0, 0.03, 0.0, 4.0),    // fwd = 103, not triggered, k < H
        (109.0, Put, 107.0, UpIn, 4.0, 0.03, 0.0, 4.0),    // fwd = 103, not triggered, k > H
        (105.0, Put, 101.0, UpIn, 4.0, 0.03, 0.0, 2.0),    // fwd = 103, put, ITM
        (100.0, Put, 101.0, UpIn, 4.0, 0.03, 0.0, 0.0),    // fwd = 103, put, OTM, k < H
        (102.0, Put, 101.0, UpIn, 4.0, 0.03, 0.0, 0.0),    // fwd = 103, put, OTM, k > H
        (105.0, Call, 107.0, UpIn, 4.0, 0.03, 0.0, 4.0),   // fwd = 103, not triggered, k < H
        (109.0, Call, 107.0, UpIn, 4.0, 0.03, 0.0, 4.0),   // fwd = 103, not triggered, k > H
        (105.0, Call, 101.0, UpIn, 4.0, 0.03, 0.0, 0.0),   // fwd = 103, call, OTM
        (100.0, Call, 101.0, UpIn, 4.0, 0.03, 0.0, 3.0),   // fwd = 103, call, ITM, k < H
        (102.0, Call, 101.0, UpIn, 4.0, 0.03, 0.0, 1.0),   // fwd = 103, call, ITM, k > H
        (91.0, Put, 93.0, DownOut, 4.0, 0.01, 0.03, 0.0),  // fwd = 98, put, OTM, k < H
        (95.0, Put, 93.0, DownOut, 4.0, 0.01, 0.03, 0.0),  // fwd = 98, put, OTM, k > H
        (100.0, Put, 93.0, DownOut, 4.0, 0.01, 0.03, 2.0), // fwd = 98, put, ITM
        (97.0, Put, 99.0, DownOut, 4.0, 0.01, 0.03, 4.0),  // fwd = 98, knocked out, k < H
        (101.0, Put, 99.0, DownOut, 4.0, 0.01, 0.03, 4.0), // fwd = 98, knocked out, k > H
        (91.0, Call, 93.0, DownOut, 4.0, 0.01, 0.03, 7.0), // fwd = 98, call, ITM
        (95.0, Call, 93.0, DownOut, 4.0, 0.01, 0.03, 3.0), // fwd = 98, call, ITM
        (100.0, Call, 93.0, DownOut, 4.0, 0.01, 0.03, 0.0), // fwd = 98, call, OTM
        (95.0, Call, 99.0, DownOut, 4.0, 0.01, 0.03, 4.0), // fwd = 98, knocked out, k < H
        (101.0, Call, 99.0, DownOut, 4.0, 0.01, 0.03, 4.0), // fwd = 98, knocked out, k > H
        (91.0, Put, 93.0, DownIn, 4.0, 0.01, 0.04, 4.0),   // fwd = 97, not triggered, k < H
        (95.0, Put, 93.0, DownIn, 4.0, 0.01, 0.04, 4.0),   // fwd = 97, not triggered, k > H
        (100.0, Put, 99.0, DownIn, 4.0, 0.01, 0.04, 3.0),  // fwd = 97, put, ITM
        (95.0, Put, 99.0, DownIn, 4.0, 0.01, 0.04, 0.0),   // fwd = 97, put, OTM, k < H
        (95.0, Put, 99.0, DownIn, 4.0, 0.01, 0.04, 0.0),   // fwd = 97, put, OTM, k > H
        (91.0, Call, 93.0, DownIn, 4.0, 0.01, 0.04, 4.0),  // fwd = 97, not triggered, k < H
        (95.0, Call, 93.0, DownIn, 4.0, 0.01, 0.04, 4.0),  // fwd = 97, not triggered, k > H
        (98.0, Call, 99.0, DownIn, 4.0, 0.01, 0.04, 0.0),  // fwd = 97, call, OTM, k < H
        (100.0, Call, 99.0, DownIn, 4.0, 0.01, 0.04, 0.0), // fwd = 97, call, OTM, k > H
        (95.0, Call, 99.0, DownIn, 4.0, 0.01, 0.04, 2.0),  // fwd = 97, call, ITM
    ];
    for (strike, option_type, barrier, barrier_type, rebate, r, q, expected) in checks {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(maturity),
        );
        let calculated = value(&option, process_on(today, 100.0, q, r, 1e-7, &dc));
        assert!(
            !calculated.is_nan() && (calculated - expected).abs() <= 0.5,
            "{barrier_type} {option_type:?} strike {strike} barrier {barrier}: \
             {calculated} vs {expected}"
        );
    }
}

/// A cash-or-nothing payoff is refused by the analytic engine.
#[test]
fn analytic_engine_errors() {
    let exercise = Exercise::european(today() + 180);
    let engine = AnalyticBarrierEngine::new(process(100.0, 0.02, 0.05, 0.2));
    let err = |option: &BarrierOption| engine.calculate(option).unwrap_err().to_string();
    let digital: StrikedPayoff = CashOrNothingPayoff::new(Call, 100.0, 10.0).into();
    assert!(
        err(&BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            digital,
            exercise.clone()
        ))
        .contains("non-plain payoff given")
    );
    assert!(
        err(&BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            PlainVanillaPayoff::new(Call, 0.0),
            exercise.clone()
        ))
        .contains("strike must be positive")
    );
    assert!(
        err(&BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            PlainVanillaPayoff::new(Call, 100.0),
            Exercise::american_until(today() + 180, false)
        ))
        .contains("only european style option are supported")
    );
    assert!(
        err(&BarrierOption::new(
            DownOut,
            101.0,
            0.0,
            PlainVanillaPayoff::new(Call, 100.0),
            exercise
        ))
        .contains("barrier touched")
    );
}

/// The rebates: a knock-out's is paid at the hit, so deep below the barrier
/// with no volatility it is worth the rebate at once; a knock-in's is paid at
/// expiry when the barrier was never touched.
#[test]
fn rebates() {
    let exercise = Exercise::european(today() + 360);
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let r = 0.05;
    // the forward falls through the barrier, at 102 * exp(-0.03 t) = 100:
    // t = ln(1.02) / 0.03
    let hit = (1.02_f64).ln() / 0.03;
    let ko = value(
        &BarrierOption::new(DownOut, 100.0, 4.0, call, exercise.clone()),
        process(102.0, 0.08, r, 1e-6),
    );
    assert!((ko - 4.0 * (-r * hit).exp()).abs() < 1e-6, "{ko}");
    // never touched: the knock-in pays its rebate at expiry
    let ki = value(
        &BarrierOption::new(UpIn, 120.0, 4.0, call, exercise.clone()),
        process(100.0, 0.0, r, 1e-6),
    );
    assert!((ki - 4.0 * (-r * 1.0_f64).exp()).abs() < 1e-9, "{ki}");
    // and with volatility, in + out = European + the discounted rebate's
    // share: the rebate is paid either way, at expiry or at the hit, so the
    // sum lies between its value at expiry and today
    let process = process(100.0, 0.02, r, 0.25);
    let european = AnalyticEuropeanEngine::new(Arc::clone(&process))
        .calculate(&VanillaOption::new(call, exercise.clone()))
        .unwrap()
        .value;
    for (knock_in, knock_out, barrier) in [(DownIn, DownOut, 90.0), (UpIn, UpOut, 115.0)] {
        let sum = value(
            &BarrierOption::new(knock_in, barrier, 4.0, call, exercise.clone()),
            Arc::clone(&process),
        ) + value(
            &BarrierOption::new(knock_out, barrier, 4.0, call, exercise.clone()),
            Arc::clone(&process),
        );
        let rebate = sum - european;
        assert!(
            rebate > 4.0 * (-r * 1.0_f64).exp() && rebate < 4.0,
            "{knock_in}: {rebate}"
        );
    }
}

#[test]
fn expired_and_implied_volatility_errors() {
    let expired = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() - 1),
    );
    let process = process(100.0, 0.02, 0.05, 0.25);
    let results = AnalyticBarrierEngine::new(Arc::clone(&process))
        .calculate(&expired)
        .unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    let err = barrier_implied_volatility(&expired, 1.0, &process, 1e-6, 100, 1e-7, 4.0)
        .unwrap_err()
        .to_string();
    assert!(err.contains("option expired"), "{err}");
    // expiring today is still alive
    let today_only = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today()),
    );
    let err = barrier_implied_volatility(&today_only, 1.0, &process, 1e-6, 100, 1e-7, 4.0)
        .unwrap_err()
        .to_string();
    assert!(!err.contains("option expired"), "{err}");
    let american = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::american_until(today() + 180, false),
    );
    let err = barrier_implied_volatility(&american, 1.0, &process, 1e-6, 100, 1e-7, 4.0)
        .unwrap_err()
        .to_string();
    assert!(
        err.contains("engine not available for non-European barrier option"),
        "{err}"
    );
}

#[test]
fn barrier_type_helpers() {
    assert!(DownIn.is_down() && DownOut.is_down() && !UpIn.is_down() && !UpOut.is_down());
    assert!(
        DownIn.is_knock_in()
            && UpIn.is_knock_in()
            && !DownOut.is_knock_in()
            && !UpOut.is_knock_in()
    );
    assert!(DownOut.triggered(90.0, 89.9) && !DownOut.triggered(90.0, 90.0));
    assert!(UpIn.triggered(110.0, 110.1) && !UpIn.triggered(110.0, 110.0));
    assert_eq!(
        [DownIn, UpIn, DownOut, UpOut].map(|b| b.to_string()),
        ["Down-and-in", "Up-and-in", "Down-and-out", "Up-and-out"]
    );
    let option = BarrierOption::new(
        UpOut,
        110.0,
        2.0,
        PlainVanillaPayoff::new(Put, 95.0),
        Exercise::european(today()),
    );
    assert_eq!(
        (
            option.barrier(),
            option.rebate(),
            option.strike(),
            option.option_type()
        ),
        (110.0, 2.0, 95.0, Put)
    );
    assert_eq!(option.barrier_type(), UpOut);
}

/// An option expiring today is priced, not expired: with no time left the
/// formulas reduce to the intrinsic value.
#[test]
fn expiring_today() {
    let option = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 95.0),
        Exercise::european(today()),
    );
    let results = AnalyticBarrierEngine::new(process(100.0, 0.02, 0.05, 0.25))
        .calculate(&option)
        .unwrap();
    assert!((results.value - 5.0).abs() < 1e-12, "{}", results.value);
}

/// The implied volatility keeps the vol surface's day counter: a market with
/// the vol on Actual/360 and the curves on Actual/365 round-trips its vol.
#[test]
fn implied_volatility_keeps_vol_day_counter() {
    let a365 = DayCounter::new(Actual365Fixed::new());
    let process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(100.0).into_arc(),
            Arc::new(FlatForward::continuous(today(), 0.01, a365.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today(), 0.05, a365).unwrap()),
            flat_vol(today(), 0.25, a360()),
        )
        .unwrap(),
    );
    let option = BarrierOption::new(
        DownIn,
        85.0,
        0.0,
        PlainVanillaPayoff::new(Put, 105.0),
        Exercise::european(today() + 365),
    );
    let target = value(&option, Arc::clone(&process));
    let implied =
        barrier_implied_volatility(&option, target, &process, 1e-10, 100, 1e-7, 4.0).unwrap();
    assert!((implied - 0.25).abs() < 1e-7, "{implied}");
}

/// C++'s market of the dividend tests: 11 Feb 2018, Actual/365, spot 100.
fn dividend_market(r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    let dc = DayCounter::new(Actual365Fixed::new());
    process_on(dividend_today(), 100.0, 0.0, r, v, &dc)
}

fn dividend_today() -> Date {
    Date::new(11, Month::February, 2018).unwrap()
}

fn cash_dividend(amount: Real, date: Date) -> Vec<Arc<dyn Dividend>> {
    vec![Arc::new(FixedDividend::new(amount, date))]
}

/// The FD schemes of C++'s `testDividendBarrierOption`; its Heston engine
/// is `dividend_heston`.
fn dividend_engines(
    process: &Arc<GeneralizedBlackScholesProcess>,
    dividends: &[Arc<dyn Dividend>],
) -> Vec<(&'static str, FdBlackScholesBarrierEngine)> {
    [
        ("Douglas", FdmSchemeDesc::douglas()),
        ("Crank-Nicolson", FdmSchemeDesc::crank_nicolson()),
        ("TR-BDF2", FdmSchemeDesc::tr_bdf2()),
        ("Craig-Sneyd", FdmSchemeDesc::craig_sneyd()),
        ("Hundsdorfer", FdmSchemeDesc::hundsdorfer()),
        (
            "method of lines",
            FdmSchemeDesc::method_of_lines(0.001, 0.01),
        ),
    ]
    .into_iter()
    .map(|(name, scheme)| {
        let engine = FdBlackScholesBarrierEngine::new(Arc::clone(process))
            .with_dividends(dividends.to_vec())
            .with_t_grid(100)
            .with_x_grid(100)
            .with_damping_steps(0)
            .with_scheme(scheme);
        (name, engine)
    })
    .collect()
}

#[test]
fn test_dividend_barrier_option() {
    let today = dividend_today();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let (spot, strike, rebate, r) = (100.0, 105.0, 5.0, 0.05);
    let process = dividend_market(r, 0.02);
    let (div_amount, div_date) = (30.0, today + Period::new(6, TimeUnit::Months));
    let dividends = cash_dividend(div_amount, div_date);
    let payoff = PlainVanillaPayoff::new(Put, strike);
    let exercise = Exercise::european(maturity);
    let risk_free = process.risk_free_rate();
    let discount = |d| risk_free.discount(d, false).unwrap();
    // the dividend drops the forward through the down barrier, never
    // reaching the up one
    let expected = [
        (DownOut, 80.0, discount(div_date) * rebate),
        (
            UpOut,
            120.0,
            payoff.value((spot - div_amount * discount(div_date)) / discount(maturity))
                * discount(maturity),
        ),
        (DownIn, 80.0, 29.154),
        (UpIn, 120.0, 4.765),
    ];
    let rel_tol = 2e-4;
    for (barrier_type, barrier, expected) in expected {
        let option = BarrierOption::new(barrier_type, barrier, rebate, payoff, exercise.clone());
        for (name, engine) in dividend_engines(&process, &dividends) {
            let calculated = engine.calculate(&option).unwrap().value;
            let diff = (calculated - expected).abs();
            assert!(
                diff <= rel_tol * expected,
                "{name} {barrier_type}: expected {expected}, calculated {calculated}, diff {diff}"
            );
        }
    }
}

#[test]
fn test_dividend_barrier_option_with_dividends_past_maturity() {
    let today = dividend_today();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let process = dividend_market(0.05, 0.02);
    let dividends = cash_dividend(30.0, today + Period::new(18, TimeUnit::Months));
    let payoff = PlainVanillaPayoff::new(Put, 105.0);
    for (barrier_type, barrier) in [(DownOut, 90.0), (UpOut, 110.0)] {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            5.0,
            payoff,
            Exercise::european(maturity),
        );
        let engine = FdBlackScholesBarrierEngine::new(Arc::clone(&process));
        let without = engine.clone().calculate(&option).unwrap().value;
        let with = engine
            .with_dividends(dividends.clone())
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (with - without).abs() <= 1e-12,
            "{barrier_type}: {with} vs {without}"
        );
    }
}

#[test]
fn test_implied_volatility_with_dividends() {
    let today = dividend_today();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let bs_process = dividend_market(0.05, 0.0);
    let dividends = cash_dividend(10.0, today + Period::new(6, TimeUnit::Months));
    let payoff = PlainVanillaPayoff::new(Put, 105.0);
    let exercise = Exercise::european(maturity);
    for (barrier_type, barrier, target) in [
        (DownOut, 90.0, 8.0),
        (UpOut, 110.0, 12.0),
        (DownIn, 90.0, 9.0),
        (UpIn, 110.0, 8.0),
    ] {
        let option = BarrierOption::new(barrier_type, barrier, 5.0, payoff, exercise.clone());
        let implied = barrier_implied_volatility_with_dividends(
            &option,
            target,
            &bs_process,
            &dividends,
            1e-6,
            100,
            1e-7,
            4.0,
        )
        .unwrap();
        let calculated =
            FdBlackScholesBarrierEngine::new(process_on(today, 100.0, 0.0, 0.05, implied, &dc))
                .with_dividends(dividends.clone())
                .calculate(&option)
                .unwrap()
                .value;
        assert!(
            (calculated - target).abs() <= 1e-5,
            "{barrier_type}: {calculated} vs {target}"
        );
    }
}

// ---------------------------------------------------------------------------
// Rust-only tests of the FD engines
// ---------------------------------------------------------------------------

/// FD delta, gamma and theta against bumped analytic values (the analytic
/// engine gives the value only), for knock-outs and for knock-ins, which
/// combine the vanilla, rebate and knock-out grids.
#[test]
fn fd_greeks_against_analytic() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = dividend_today();
    let maturity = today + 365;
    let (q, r, v) = (0.02, 0.05, 0.25);
    let analytic = |option: &BarrierOption, s: Real, on: Date| {
        AnalyticBarrierEngine::new(process_on(on, s, q, r, v, &dc))
            .calculate(option)
            .unwrap()
            .value
    };
    for (barrier_type, barrier, option_type) in [
        (DownOut, 85.0, Call),
        (UpOut, 120.0, Put),
        (DownIn, 85.0, Put),
        (UpIn, 120.0, Call),
    ] {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            3.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(maturity),
        );
        let fd = FdBlackScholesBarrierEngine::new(process_on(today, 100.0, q, r, v, &dc))
            .with_t_grid(200)
            .with_x_grid(400)
            .calculate(&option)
            .unwrap();
        let h = 0.5;
        let (up, mid, down) = (
            analytic(&option, 100.0 + h, today),
            analytic(&option, 100.0, today),
            analytic(&option, 100.0 - h, today),
        );
        let delta = (up - down) / (2.0 * h);
        let gamma = (up - 2.0 * mid + down) / (h * h);
        let theta = (analytic(&option, 100.0, today + 1) - mid) * 365.0;
        let label = format!("{barrier_type} {option_type:?}");
        assert!(
            (fd.value - mid).abs() < 1e-2,
            "{label} value {} vs {mid}",
            fd.value
        );
        assert!(
            (fd.delta.unwrap() - delta).abs() < 2e-3,
            "{label} delta {:?} vs {delta}",
            fd.delta
        );
        assert!(
            (fd.gamma.unwrap() - gamma).abs() < 5e-4,
            "{label} gamma {:?} vs {gamma}",
            fd.gamma
        );
        assert!(
            (fd.theta.unwrap() - theta).abs() < 2e-2,
            "{label} theta {:?} vs {theta}",
            fd.theta
        );
    }
}

/// The rebate engine prices the rebate alone, paid at the hit or at expiry:
/// the analytic knock-in and knock-out with the rebate, less without it.
#[test]
fn rebate_engine_against_analytic() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = dividend_today();
    let process = process_on(today, 100.0, 0.02, 0.05, 0.25, &dc);
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let exercise = Exercise::european(today + 365);
    for (knock_in, knock_out, barrier) in [(DownIn, DownOut, 85.0), (UpIn, UpOut, 120.0)] {
        let pair = |rebate| {
            value(
                &BarrierOption::new(knock_in, barrier, rebate, payoff, exercise.clone()),
                Arc::clone(&process),
            ) + value(
                &BarrierOption::new(knock_out, barrier, rebate, payoff, exercise.clone()),
                Arc::clone(&process),
            )
        };
        let expected = pair(4.0) - pair(0.0);
        for barrier_type in [knock_in, knock_out] {
            let calculated = FdBlackScholesRebateEngine::new(Arc::clone(&process))
                .with_x_grid(200)
                .calculate(&BarrierOption::new(
                    barrier_type,
                    barrier,
                    4.0,
                    payoff,
                    exercise.clone(),
                ))
                .unwrap()
                .value;
            assert!(
                (calculated - expected).abs() < 2e-3,
                "{barrier_type}: {calculated} vs {expected}"
            );
        }
    }
}

/// The knock-in's rebate grid is a fifth of the spot points, at least 50, and
/// its damping steps are one if the engine's are two or more: none of the
/// grid choices moves the price far.
#[test]
fn fd_knock_in_grid_choices() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let option = BarrierOption::new(
        DownIn,
        90.0,
        3.0,
        PlainVanillaPayoff::new(Put, 100.0),
        Exercise::european(today() + 360),
    );
    let expected = value(&option, Arc::clone(&process));
    for (x_grid, damping) in [(100, 0), (100, 1), (100, 2), (400, 4), (60, 0)] {
        let calculated = FdBlackScholesBarrierEngine::new(Arc::clone(&process))
            .with_x_grid(x_grid)
            .with_damping_steps(damping)
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (calculated - expected).abs() < 2e-2,
            "{x_grid} {damping}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn fd_expiry_and_errors() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let expired = BarrierOption::new(DownIn, 90.0, 0.0, payoff, Exercise::european(today() - 1));
    for results in [
        FdBlackScholesBarrierEngine::new(Arc::clone(&process))
            .calculate(&expired)
            .unwrap(),
        FdBlackScholesRebateEngine::new(Arc::clone(&process))
            .calculate(&expired)
            .unwrap(),
    ] {
        assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    }
    let err = |option: &BarrierOption| {
        FdBlackScholesBarrierEngine::new(Arc::clone(&process))
            .calculate(option)
            .unwrap_err()
            .to_string()
    };
    let american = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        payoff,
        Exercise::american_until(today() + 90, false),
    );
    assert!(err(&american).contains("only european style option are supported"));
    assert!(
        FdBlackScholesRebateEngine::new(Arc::clone(&process))
            .calculate(&american)
            .unwrap_err()
            .to_string()
            .contains("only european style option are supported")
    );
    let zero_strike = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 0.0),
        Exercise::european(today() + 90),
    );
    assert!(err(&zero_strike).contains("strike must be positive"));
    let touched = BarrierOption::new(UpOut, 99.0, 0.0, payoff, Exercise::european(today() + 90));
    assert!(err(&touched).contains("barrier touched"));
}

/// An option expiring today is priced on the grid, not given the expired
/// results: worth its intrinsic value.
#[test]
fn fd_expiring_today() {
    let option = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 95.0),
        Exercise::european(today()),
    );
    let value = FdBlackScholesBarrierEngine::new(process(100.0, 0.02, 0.05, 0.25))
        .calculate(&option)
        .unwrap()
        .value;
    assert!((value - 5.0).abs() < 1e-10, "{value}");
}

/// C++'s knock-in recipe, exactly: the vanilla FD engine on the same grid
/// without damping steps, plus the rebate engine on a fifth of the spot
/// points (at least 50) with one damping step if the engine has two or
/// more, minus the knock-out; value and Greeks.
#[test]
fn fd_knock_in_recipe() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let payoff = PlainVanillaPayoff::new(Put, 100.0);
    let exercise = Exercise::european(today() + 360);
    for (x_grid, damping, rebate_x_grid, rebate_damping) in [
        (100, 0, 50, 0),
        (400, 1, 80, 0),
        (400, 4, 80, 1),
        (120, 2, 50, 1),
    ] {
        let knock_in = BarrierOption::new(DownIn, 90.0, 3.0, payoff, exercise.clone());
        let knock_out = BarrierOption::new(DownOut, 90.0, 3.0, payoff, exercise.clone());
        let engine = FdBlackScholesBarrierEngine::new(Arc::clone(&process))
            .with_x_grid(x_grid)
            .with_damping_steps(damping);
        let calculated = engine.calculate(&knock_in).unwrap();
        let ko = engine.calculate(&knock_out).unwrap();
        let vanilla = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
            .with_x_grid(x_grid)
            .calculate(&VanillaOption::new(payoff, exercise.clone()))
            .unwrap();
        let rebate = FdBlackScholesRebateEngine::new(Arc::clone(&process))
            .with_x_grid(rebate_x_grid)
            .with_damping_steps(rebate_damping)
            .calculate(&knock_in)
            .unwrap();
        let label = format!("x {x_grid} damping {damping}");
        let close = |a: Real, b: Real| (a - b).abs() < 1e-12 * b.abs().max(1.0);
        assert!(
            close(calculated.value, vanilla.value + rebate.value - ko.value),
            "{label}"
        );
        for (k, v, r, o) in [
            (calculated.delta, vanilla.delta, rebate.delta, ko.delta),
            (calculated.gamma, vanilla.gamma, rebate.gamma, ko.gamma),
            (calculated.theta, vanilla.theta, rebate.theta, ko.theta),
        ] {
            assert!(
                close(k.unwrap(), v.unwrap() + r.unwrap() - o.unwrap()),
                "{label}"
            );
        }
    }
}

/// The damping steps reach the knock-out's grid.
#[test]
fn fd_damping_steps_used() {
    let option = BarrierOption::new(
        UpOut,
        120.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 360),
    );
    let engine = FdBlackScholesBarrierEngine::new(process(100.0, 0.02, 0.05, 0.25))
        .with_scheme(FdmSchemeDesc::crank_nicolson());
    let plain = engine.clone().calculate(&option).unwrap().value;
    let damped = engine
        .with_damping_steps(2)
        .calculate(&option)
        .unwrap()
        .value;
    assert!((plain - damped).abs() > 1e-8, "{plain} vs {damped}");
}

// ---------------------------------------------------------------------------
// Rust-only tests of the binomial engine
// ---------------------------------------------------------------------------

fn tree(
    process: &Arc<GeneralizedBlackScholesProcess>,
    tree: BinomialTreeType,
    steps: usize,
    discretization: BarrierDiscretization,
) -> BinomialBarrierEngine {
    BinomialBarrierEngine::new(Arc::clone(process), tree, steps)
        .unwrap()
        .with_discretization(discretization)
}

/// Tree delta, gamma and theta against bumped analytic values.
#[test]
fn binomial_greeks_against_analytic() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = dividend_today();
    let (q, r, v) = (0.02, 0.05, 0.25);
    let analytic = |option: &BarrierOption, s: Real, on: Date| {
        AnalyticBarrierEngine::new(process_on(on, s, q, r, v, &dc))
            .calculate(option)
            .unwrap()
            .value
    };
    let process = process_on(today, 100.0, q, r, v, &dc);
    for (barrier_type, barrier, option_type) in [
        (DownOut, 80.0, Call),
        (UpOut, 125.0, Put),
        (DownIn, 80.0, Put),
        (UpIn, 125.0, Call),
    ] {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            0.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today + 365),
        );
        for discretization in [
            BarrierDiscretization::Plain,
            BarrierDiscretization::DermanKani,
        ] {
            let results = tree(
                &process,
                BinomialTreeType::CoxRossRubinstein,
                800,
                discretization,
            )
            .calculate(&option)
            .unwrap();
            let h = 0.5;
            let (up, mid, down) = (
                analytic(&option, 100.0 + h, today),
                analytic(&option, 100.0, today),
                analytic(&option, 100.0 - h, today),
            );
            let delta = (up - down) / (2.0 * h);
            let gamma = (up - 2.0 * mid + down) / (h * h);
            let theta = (analytic(&option, 100.0, today + 1) - mid) * 365.0;
            let label = format!("{discretization:?} {barrier_type} {option_type:?}");
            assert!(
                (results.value - mid).abs() < 2e-2,
                "{label} value {} vs {mid}",
                results.value
            );
            assert!(
                (results.delta.unwrap() - delta).abs() < 5e-3,
                "{label} delta {:?} vs {delta}",
                results.delta
            );
            assert!(
                (results.gamma.unwrap() - gamma).abs() < 2e-3,
                "{label} gamma {:?} vs {gamma}",
                results.gamma
            );
            assert!(
                (results.theta.unwrap() - theta).abs() < 0.1,
                "{label} theta {:?} vs {theta}",
                results.theta
            );
        }
    }
}

/// Against QuantLib 1.44 itself: a small C++ program on this file's market
/// (8 Dec 2026, Actual/360, spot 100, q 2%, r 5%, vol 25%) priced each
/// barrier type with C++'s trees, Boyle-Lau off (`maxTimeSteps =
/// timeSteps`), and its FD engine (Crank-Nicolson, 2 damping steps), and
/// the American options with Boyle-Lau on. Value and Greeks to 1e-9.
#[test]
#[expect(clippy::too_many_lines, reason = "the C++ reference table")]
fn binomial_and_fd_against_cpp() {
    // (type, barrier, option type, steps, plain value, delta, gamma, theta,
    // Derman-Kani value, delta, gamma, theta)
    #[rustfmt::skip]
    let trees = [
        (DownOut, 91.0, Call, 50, 7.6199804844444774, 0.62045715485174646, 0.011491675672287711, -5.0728673194501805, 7.4512364708903176, 0.62820684423080042, 0.014496908684223233, -6.0439095985739488),
        (DownOut, 91.0, Call, 400, 7.5616284872788144, 0.62940122221905981, 0.010560172786982167, -4.8103379929877121, 7.4863480901287494, 0.63727850384141138, 0.010024270301481765, -4.6702611299604513),
        (UpOut, 109.0, Put, 50, 6.3037323602763404, -0.46427464090800008, 0.014772662171878717, -2.908749979901426, 5.9687772424309884, -0.47954586296209983, 0.02106600219528865, -4.8467767259657624),
        (UpOut, 109.0, Put, 400, 6.0977016453878088, -0.48897094369273647, 0.013038204335566919, -2.3026608985261987, 6.0428342716921533, -0.49419969578946638, 0.01291018148884901, -2.2497091554960491),
        (DownIn, 91.0, Put, 50, 6.8608794037080791, -0.36235867303708058, 0.020535650215459399, -4.9880799540924503, 6.8337844001684056, -0.36169463312148847, 0.02100671326608252, -5.1386679758493869),
        (DownIn, 91.0, Put, 400, 6.8495140520990363, -0.36358475159075637, 0.020494030055475898, -4.971255090956106, 6.8414298716036148, -0.36228871772991056, 0.020433604282220869, -4.9566640463886813),
        (UpIn, 109.0, Call, 50, 8.3323958131498621, 0.49815099259495521, 0.021850038830813059, -7.9078660447654769, 8.2651187938159563, 0.49633915022298536, 0.02306448658300567, -8.2853925206417323),
        (UpIn, 109.0, Call, 400, 8.307100707989477, 0.49554641969675717, 0.021543344374919834, -7.8038133292245959, 8.2976368148073103, 0.49463469381578146, 0.021550728562330389, -7.8038588612756143),
    ];
    // (type, barrier, option type, plain, Derman-Kani): strike 105, rebate 1,
    // American from today to 360 days, 400 steps with Boyle-Lau
    #[rustfmt::skip]
    let american = [
        (DownOut, 91.0, Call, 7.0802329434882783, 7.0771285096761325),
        (UpOut, 109.0, Put, 7.5207777920197154, 7.5185946354050381),
        (DownIn, 91.0, Put, 11.373713121581922, 11.373850046491993),
        (UpIn, 109.0, Call, 9.1868681804916967, 9.1867602770428753),
    ];
    // (type, barrier, option type, value, delta, gamma, theta)
    #[rustfmt::skip]
    let fd = [
        (DownOut, 91.0, Call, 7.4939664620533364, 0.63674385768101138, 0.0099194667658759009, -4.6479590010127545),
        (UpOut, 109.0, Put, 6.0472992679386914, -0.4936554339127624, 0.012779226855474573, -2.2168241430585991),
        (DownIn, 91.0, Put, 6.8378123197140663, -0.36341158240746263, 0.02048645406184009, -4.9791934889528333),
        (UpIn, 109.0, Call, 8.2943142416327689, 0.49629852870473928, 0.021600697606254167, -7.833785162064876),
    ];
    let process = process(100.0, 0.02, 0.05, 0.25);
    let check =
        |label: &str, results: &rustingale_instruments::OptionResults, expected: [Real; 4]| {
            let calculated = [
                results.value,
                results.delta.unwrap(),
                results.gamma.unwrap(),
                results.theta.unwrap(),
            ];
            for (name, (c, e)) in ["value", "delta", "gamma", "theta"]
                .iter()
                .zip(calculated.into_iter().zip(expected))
            {
                assert!(
                    (c - e).abs() <= 1e-9 * e.abs().max(1.0),
                    "{label} {name}: {c} vs C++ {e}"
                );
            }
        };
    let european = |barrier_type, barrier, option_type| {
        BarrierOption::new(
            barrier_type,
            barrier,
            2.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today() + 180),
        )
    };
    for (barrier_type, barrier, option_type, steps, pv, pd, pg, pt, dv, dd, dg, dt) in trees {
        let option = european(barrier_type, barrier, option_type);
        for (discretization, expected) in [
            (BarrierDiscretization::Plain, [pv, pd, pg, pt]),
            (BarrierDiscretization::DermanKani, [dv, dd, dg, dt]),
        ] {
            let results = tree(
                &process,
                BinomialTreeType::CoxRossRubinstein,
                steps,
                discretization,
            )
            .with_max_time_steps(steps)
            .unwrap()
            .calculate(&option)
            .unwrap();
            check(
                &format!("{discretization:?} {barrier_type} {steps}"),
                &results,
                expected,
            );
        }
    }
    for (barrier_type, barrier, option_type, plain, derman_kani) in american {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            1.0,
            PlainVanillaPayoff::new(option_type, 105.0),
            Exercise::american(today(), today() + 360, false).unwrap(),
        );
        for (discretization, expected) in [
            (BarrierDiscretization::Plain, plain),
            (BarrierDiscretization::DermanKani, derman_kani),
        ] {
            let calculated = tree(
                &process,
                BinomialTreeType::CoxRossRubinstein,
                400,
                discretization,
            )
            .calculate(&option)
            .unwrap()
            .value;
            assert!(
                (calculated - expected).abs() <= 1e-9 * expected,
                "American {discretization:?} {barrier_type}: {calculated} vs C++ {expected}"
            );
        }
    }
    for (barrier_type, barrier, option_type, v, d, g, t) in fd {
        let results = FdBlackScholesBarrierEngine::new(Arc::clone(&process))
            .with_damping_steps(2)
            .with_scheme(FdmSchemeDesc::crank_nicolson())
            .calculate(&european(barrier_type, barrier, option_type))
            .unwrap();
        check(&format!("FD {barrier_type}"), &results, [v, d, g, t]);
    }
}

/// More C++ references for the tree's edges, same market:
/// - the spot on the barrier (not touched, strict) puts nodes exactly on it:
///   knock-outs are worth their rebate, knock-ins the vanilla; with the
///   divisor zero, Boyle-Lau keeps the 100 steps;
/// - American exercise from day 90 to 360;
/// - Boyle-Lau from 10 steps to 618 (barrier 99), and capped at 100;
/// - one step fails, as in C++.
#[test]
#[expect(clippy::too_many_lines, reason = "the C++ reference tables")]
fn binomial_edges_against_cpp() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let both = [
        BarrierDiscretization::Plain,
        BarrierDiscretization::DermanKani,
    ];
    #[rustfmt::skip]
    let on_barrier = [
        (DownOut, Call, 2.0),
        (UpOut, Put, 2.0),
        (DownIn, Put, 6.1917385930931435),
        (UpIn, Call, 7.6656564529586166),
    ];
    for (barrier_type, option_type, expected) in on_barrier {
        let option = BarrierOption::new(
            barrier_type,
            100.0,
            2.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today() + 180),
        );
        for discretization in both {
            let calculated = tree(
                &process,
                BinomialTreeType::CoxRossRubinstein,
                100,
                discretization,
            )
            .calculate(&option)
            .unwrap()
            .value;
            assert!(
                (calculated - expected).abs() <= 1e-9 * expected,
                "on barrier {discretization:?} {barrier_type}: {calculated} vs C++ {expected}"
            );
        }
    }
    #[rustfmt::skip]
    let window = [
        (DownOut, 91.0, Call, 7.0802329434882783, 7.0771285096761325),
        (UpOut, 109.0, Put, 7.5068967461169169, 7.5046952431070491),
        (DownIn, 91.0, Put, 11.369881910843375, 11.370018835753452),
        (UpIn, 109.0, Call, 9.1868681804916967, 9.1867602770428753),
    ];
    for (barrier_type, barrier, option_type, plain, derman_kani) in window {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            1.0,
            PlainVanillaPayoff::new(option_type, 105.0),
            Exercise::american(today() + 90, today() + 360, false).unwrap(),
        );
        for (discretization, expected) in both.into_iter().zip([plain, derman_kani]) {
            let calculated = tree(
                &process,
                BinomialTreeType::CoxRossRubinstein,
                400,
                discretization,
            )
            .calculate(&option)
            .unwrap()
            .value;
            assert!(
                (calculated - expected).abs() <= 1e-9 * expected,
                "window {discretization:?} {barrier_type}: {calculated} vs C++ {expected}"
            );
        }
    }
    let option = BarrierOption::new(
        DownOut,
        99.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 360),
    );
    let plain = |steps, max_steps: Option<usize>| {
        let engine = tree(
            &process,
            BinomialTreeType::CoxRossRubinstein,
            steps,
            BarrierDiscretization::Plain,
        );
        let engine = match max_steps {
            Some(max_steps) => engine.with_max_time_steps(max_steps).unwrap(),
            None => engine,
        };
        engine.calculate(&option)
    };
    for (steps, max_steps, expected) in [
        (10, None, 1.1302863247520345),
        (300, None, 1.1302863247520345),
        (10, Some(100), 2.6586459185121343),
        // zero restores the default cap, max(1000, 5 steps): 618 needs 1000
        (10, Some(0), 1.1302863247520345),
    ] {
        let calculated = plain(steps, max_steps).unwrap().value;
        assert!(
            (calculated - expected).abs() <= 1e-9 * expected,
            "{steps} {max_steps:?}: {calculated} vs C++ {expected}"
        );
    }
    assert!(
        plain(1, None)
            .unwrap_err()
            .to_string()
            .contains("Expect 3 nodes in grid at second step")
    );
}

/// An option expiring today is not expired: the tree has no time to span,
/// and fails, as in C++.
#[test]
fn binomial_expiring_today() {
    let option = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today()),
    );
    let result = tree(
        &process(100.0, 0.02, 0.05, 0.25),
        BinomialTreeType::CoxRossRubinstein,
        100,
        BarrierDiscretization::Plain,
    )
    .calculate(&option);
    assert!(
        result
            .unwrap_err()
            .to_string()
            .contains("negative or zero end time not allowed")
    );
}

/// Without Boyle-Lau the barrier falls between nodes; Derman-Kani's
/// interpolation brings knock-outs closer to the analytic value. (Not
/// knock-ins: with 50 to 200 steps their errors are of the same size either
/// way, in C++ too, as the reference values above show.)
#[test]
fn derman_kani_helps_knock_outs() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    for (barrier_type, barrier, option_type) in [(DownOut, 91.0, Call), (UpOut, 109.0, Put)] {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            2.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today() + 180),
        );
        let expected = value(&option, Arc::clone(&process));
        for steps in [30, 50, 75, 100, 150, 200] {
            let error = |discretization| {
                let calculated = tree(
                    &process,
                    BinomialTreeType::CoxRossRubinstein,
                    steps,
                    discretization,
                )
                .with_max_time_steps(steps)
                .unwrap()
                .calculate(&option)
                .unwrap()
                .value;
                (calculated - expected).abs()
            };
            let (plain, derman_kani) = (
                error(BarrierDiscretization::Plain),
                error(BarrierDiscretization::DermanKani),
            );
            assert!(
                derman_kani < 0.75 * plain,
                "{barrier_type} {steps}: {derman_kani} vs {plain}"
            );
        }
    }
}

/// Boyle-Lau only applies to Cox-Ross-Rubinstein trees; others run their
/// own step count, and still converge.
#[test]
fn binomial_other_trees() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let option = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 360),
    );
    let expected = value(&option, Arc::clone(&process));
    let crr = |steps| {
        tree(
            &process,
            BinomialTreeType::CoxRossRubinstein,
            steps,
            BarrierDiscretization::Plain,
        )
        .calculate(&option)
        .unwrap()
        .value
    };
    // Boyle-Lau moves both counts to the same layered tree
    assert_eq!(crr(400), crr(401));
    let jarrow_rudd = |steps| {
        tree(
            &process,
            BinomialTreeType::JarrowRudd,
            steps,
            BarrierDiscretization::DermanKani,
        )
        .calculate(&option)
        .unwrap()
        .value
    };
    assert!((jarrow_rudd(400) - jarrow_rudd(401)).abs() > 1e-8);
    assert!((jarrow_rudd(1000) - expected).abs() < 2e-2);
}

/// American exercise is worth at least European, and an up-and-out American
/// call deep in the money is worth exercising at once.
#[test]
fn binomial_american_exercise() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    for discretization in [
        BarrierDiscretization::Plain,
        BarrierDiscretization::DermanKani,
    ] {
        for (barrier_type, barrier, option_type) in [
            (DownOut, 90.0, Put),
            (UpOut, 120.0, Call),
            (DownIn, 90.0, Put),
            (UpIn, 120.0, Call),
        ] {
            let price = |exercise: Exercise| {
                tree(
                    &process,
                    BinomialTreeType::CoxRossRubinstein,
                    400,
                    discretization,
                )
                .calculate(&BarrierOption::new(
                    barrier_type,
                    barrier,
                    1.0,
                    PlainVanillaPayoff::new(option_type, 105.0),
                    exercise,
                ))
                .unwrap()
                .value
            };
            let european = price(Exercise::european(today() + 360));
            let american = price(Exercise::american_until(today() + 360, false));
            let bermudan =
                price(Exercise::bermudan(vec![today() + 180, today() + 360], false).unwrap());
            assert!(
                american >= bermudan - 1e-12 && bermudan >= european - 1e-12,
                "{discretization:?} {barrier_type}"
            );
            if barrier_type == DownOut {
                assert!(
                    american > european + 1e-3,
                    "{discretization:?}: {american} vs {european}"
                );
            }
        }
        let deep = tree(
            &process_at_spot(119.0),
            BinomialTreeType::CoxRossRubinstein,
            400,
            discretization,
        )
        .calculate(&BarrierOption::new(
            UpOut,
            120.0,
            0.0,
            PlainVanillaPayoff::new(Call, 80.0),
            Exercise::american_until(today() + 360, false),
        ))
        .unwrap()
        .value;
        assert!((deep - 39.0).abs() < 1e-9, "{discretization:?}: {deep}");
    }
}

fn process_at_spot(s: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process(s, 0.02, 0.05, 0.25)
}

#[test]
fn binomial_expiry_and_errors() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let crr = BinomialTreeType::CoxRossRubinstein;
    assert!(
        BinomialBarrierEngine::new(Arc::clone(&process), crr, 0)
            .unwrap_err()
            .to_string()
            .contains("timeSteps must be positive")
    );
    let engine = BinomialBarrierEngine::new(Arc::clone(&process), crr, 100).unwrap();
    assert!(
        engine
            .clone()
            .with_max_time_steps(99)
            .unwrap_err()
            .to_string()
            .contains("maxTimeSteps must be zero or greater than or equal to timeSteps")
    );
    assert!(engine.clone().with_max_time_steps(100).is_ok());
    // zero restores the default: max(1000, 5 steps)
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let option = BarrierOption::new(
        DownOut,
        90.0,
        0.0,
        payoff,
        Exercise::european(today() + 360),
    );
    let default = engine.calculate(&option).unwrap().value;
    let restored = engine
        .clone()
        .with_max_time_steps(0)
        .unwrap()
        .calculate(&option)
        .unwrap()
        .value;
    let capped = engine
        .clone()
        .with_max_time_steps(100)
        .unwrap()
        .calculate(&option)
        .unwrap()
        .value;
    assert_eq!(default, restored);
    assert!((default - capped).abs() > 1e-8);
    let expired = BarrierOption::new(DownOut, 90.0, 0.0, payoff, Exercise::european(today() - 1));
    let results = engine.calculate(&expired).unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    let err = |option: BarrierOption| engine.calculate(&option).unwrap_err().to_string();
    assert!(
        err(BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            PlainVanillaPayoff::new(Call, 0.0),
            Exercise::european(today() + 90)
        ))
        .contains("strike must be positive")
    );
    assert!(
        err(BarrierOption::new(
            UpOut,
            99.0,
            0.0,
            payoff,
            Exercise::european(today() + 90)
        ))
        .contains("barrier touched")
    );
    assert!(
        BinomialBarrierEngine::new(process_at_spot(0.0), crr, 100)
            .unwrap()
            .calculate(&option)
            .unwrap_err()
            .to_string()
            .contains("negative or null underlying given")
    );
}

// ---------------------------------------------------------------------------
// Monte Carlo
// ---------------------------------------------------------------------------

/// C++'s Babsiri and Beaglehole Monte Carlo settings: Sobol, one step a
/// year, Brownian bridge, 2^17 - 1 samples.
fn babsiri_mc(
    process: Arc<GeneralizedBlackScholesProcess>,
    seed: u64,
) -> McBarrierEngine<LowDiscrepancy> {
    McBarrierEngine::<LowDiscrepancy>::new(
        process,
        McTimeSteps::PerYear(1),
        McAccuracy::Samples(131_071),
    )
    .unwrap()
    .with_brownian_bridge(true)
    .with_seed(seed)
}

/// The Monte Carlo half of C++'s `testBabsiriValues`.
#[test]
fn test_babsiri_values_mc() {
    let values = [
        (DownIn, 0.10, 100.0, 90.0, 0.07187),
        (DownIn, 0.15, 100.0, 90.0, 0.60638),
        (DownIn, 0.20, 100.0, 90.0, 1.64005),
        (DownIn, 0.25, 100.0, 90.0, 2.98495),
        (DownIn, 0.30, 100.0, 90.0, 4.50952),
        (UpIn, 0.10, 100.0, 110.0, 4.79148),
        (UpIn, 0.15, 100.0, 110.0, 7.08268),
        (UpIn, 0.20, 100.0, 110.0, 9.11008),
        (UpIn, 0.25, 100.0, 110.0, 11.06148),
        (UpIn, 0.30, 100.0, 110.0, 12.98351),
    ];
    for (barrier_type, v, strike, barrier, expected) in values {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            0.0,
            PlainVanillaPayoff::new(Call, strike),
            Exercise::european(today() + 360),
        );
        let calculated = babsiri_mc(process(100.0, 0.02, 0.05, v), 5)
            .calculate(&option)
            .unwrap()
            .value;
        let error = (calculated - expected).abs() / expected;
        assert!(
            error <= 2.0e-2,
            "{barrier_type} vol {v}: {calculated} vs {expected}, {error}"
        );
    }
}

/// The Monte Carlo half of C++'s `testBeagleholeValues`.
#[test]
fn test_beaglehole_values_mc() {
    let option = BarrierOption::new(
        DownOut,
        45.0,
        0.0,
        PlainVanillaPayoff::new(Call, 50.0),
        Exercise::european(today() + 360),
    );
    let calculated = babsiri_mc(process(50.0, 0.0, (1.0_f64 + 0.1).ln(), 0.5), 10)
        .calculate(&option)
        .unwrap()
        .value;
    let error = (calculated - 5.477).abs() / 5.477;
    assert!(error <= 0.01, "{calculated} vs 5.477, {error}");
}

/// Against QuantLib 1.44: the same market (8 Dec 2026, Actual/360, spot
/// 100, q 2%, r 5%, vol 25%), rebate 3, strike 100, 180 days, priced by
/// C++'s `MakeMCBarrierEngine` in five set-ups; the random numbers are the
/// same, so the values agree to rounding:
/// 1. pseudo-random, 20 steps, 2000 samples, seed 42 (value and error);
/// 2. the same, antithetic, Brownian bridge;
/// 3. pseudo-random, 40 steps a year, 2000 samples, seed 42, biased;
/// 4. Sobol, one step a year, Brownian bridge, 4095 samples, seed 5;
/// 5. pseudo-random, 10 steps, absolute tolerance 0.05, seed 7 (value and
///    error).
#[test]
fn mc_against_cpp() {
    #[rustfmt::skip]
    let expected = [
        (DownOut, 91.0, Call, [7.7293785595475342, 0.21831440755011142, 7.9906832228302553, 8.0122609153020576, 7.9912350580184386, 8.1172485052967556, 0.049797770073329917]),
        (UpOut, 109.0, Put, [6.686662551461529, 0.16277071671656465, 6.6470656013036233, 6.9528073836822184, 6.5081908285417365, 6.6213943262533315, 0.049258242217730321]),
        (DownIn, 91.0, Put, [7.1856334650649405, 0.17369972083935376, 7.2291115383923987, 7.2902933787320059, 7.2268698614532925, 7.1951221285473848, 0.049476904369551794]),
        (UpIn, 109.0, Call, [8.2290018416789223, 0.2297589232214641, 8.6443345972617429, 8.3474282437027387, 8.6254805054061734, 8.7085855294005565, 0.049910190897332903]),
    ];
    let process = process(100.0, 0.02, 0.05, 0.25);
    let pseudo = |steps, accuracy| {
        McBarrierEngine::<PseudoRandom>::new(Arc::clone(&process), steps, accuracy).unwrap()
    };
    for (barrier_type, barrier, option_type, e) in expected {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            3.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today() + 180),
        );
        let plain = pseudo(McTimeSteps::Total(20), McAccuracy::Samples(2000))
            .with_seed(42)
            .calculate(&option)
            .unwrap();
        let antithetic = pseudo(McTimeSteps::Total(20), McAccuracy::Samples(2000))
            .with_seed(42)
            .with_antithetic_variate(true)
            .with_brownian_bridge(true)
            .calculate(&option)
            .unwrap();
        let biased = pseudo(McTimeSteps::PerYear(40), McAccuracy::Samples(2000))
            .with_seed(42)
            .with_bias(true)
            .calculate(&option)
            .unwrap();
        let sobol = McBarrierEngine::<LowDiscrepancy>::new(
            Arc::clone(&process),
            McTimeSteps::PerYear(1),
            McAccuracy::Samples(4095),
        )
        .unwrap()
        .with_brownian_bridge(true)
        .with_seed(5)
        .calculate(&option)
        .unwrap();
        let tolerance = pseudo(
            McTimeSteps::Total(10),
            McAccuracy::Tolerance {
                tolerance: 0.05,
                max_samples: None,
            },
        )
        .with_seed(7)
        .calculate(&option)
        .unwrap();
        let calculated = [
            plain.value,
            plain.error_estimate.unwrap(),
            antithetic.value,
            biased.value,
            sobol.value,
            tolerance.value,
            tolerance.error_estimate.unwrap(),
        ];
        assert_eq!(sobol.error_estimate, None);
        for (k, (c, x)) in calculated.into_iter().zip(e).enumerate() {
            assert!(
                (c - x).abs() <= 1e-10 * x.abs().max(1.0),
                "{barrier_type} set-up {k}: {c} vs C++ {x}"
            );
        }
    }
}

#[test]
fn mc_expiry_and_errors() {
    let process = process(100.0, 0.02, 0.05, 0.25);
    let engine = McBarrierEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(10),
        McAccuracy::Samples(100),
    )
    .unwrap();
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let expired = BarrierOption::new(DownOut, 90.0, 0.0, payoff, Exercise::european(today() - 1));
    let results = engine.calculate(&expired).unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    let err = |option: BarrierOption| engine.calculate(&option).unwrap_err().to_string();
    let exercise = Exercise::european(today() + 90);
    assert!(
        err(BarrierOption::new(
            UpOut,
            99.0,
            0.0,
            payoff,
            exercise.clone()
        ))
        .contains("barrier touched")
    );
    assert!(
        err(BarrierOption::new(
            DownOut,
            0.0,
            0.0,
            payoff,
            exercise.clone()
        ))
        .contains("barrier less/equal zero not allowed")
    );
    assert!(
        err(BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            CashOrNothingPayoff::new(Call, 100.0, 1.0),
            exercise.clone()
        ))
        .contains("non-plain payoff given")
    );
    assert!(
        McBarrierEngine::<PseudoRandom>::new(
            process_at_spot(0.0),
            McTimeSteps::Total(10),
            McAccuracy::Samples(100)
        )
        .unwrap()
        .calculate(&BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            payoff,
            exercise.clone()
        ))
        .unwrap_err()
        .to_string()
        .contains("negative or null underlying given")
    );
    assert!(
        McBarrierEngine::<LowDiscrepancy>::new(
            Arc::clone(&process),
            McTimeSteps::Total(10),
            McAccuracy::Tolerance {
                tolerance: 0.1,
                max_samples: None
            },
        )
        .unwrap_err()
        .to_string()
        .contains("chosen random generator policy does not allow an error estimate")
    );
    // an option expiring today has no time to simulate
    assert!(
        engine
            .calculate(&BarrierOption::new(
                DownOut,
                90.0,
                0.0,
                payoff,
                Exercise::european(today())
            ))
            .is_err()
    );
}

/// With a term structure of volatility the step's extreme takes the local
/// volatility at the step's start, as C++ does: QuantLib 1.44 gives
/// 8.3318556652719842 on this market with Black vols 15% at 90 days and 30%
/// at 180 (pseudo-random, 20 steps, 2000 samples, seed 42).
#[test]
fn mc_term_volatility_against_cpp() {
    let dc = a360();
    let curve = BlackVarianceCurve::new(
        today(),
        &[today() + 90, today() + 180],
        &[0.15, 0.30],
        dc.clone(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    // C++ picks `LocalVolCurve` from the vol's type; here its constructor
    let process = Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(100.0).into_arc(),
        Arc::new(FlatForward::continuous(today(), 0.02, dc.clone()).unwrap()),
        Arc::new(FlatForward::continuous(today(), 0.05, dc).unwrap()),
        Arc::new(curve),
    ));
    let option = BarrierOption::new(
        DownOut,
        91.0,
        3.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 180),
    );
    let calculated = McBarrierEngine::<PseudoRandom>::new(
        process,
        McTimeSteps::Total(20),
        McAccuracy::Samples(2000),
    )
    .unwrap()
    .with_seed(42)
    .calculate(&option)
    .unwrap()
    .value;
    let expected = 8.3318556652719842;
    assert!(
        (calculated - expected).abs() <= 1e-10 * expected,
        "{calculated} vs C++ {expected}"
    );
}

/// Seed 0, the default, draws a random seed, as in C++: two runs differ.
#[test]
fn mc_default_seed_is_random() {
    let option = BarrierOption::new(
        DownOut,
        91.0,
        3.0,
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::european(today() + 180),
    );
    let run = || {
        McBarrierEngine::<PseudoRandom>::new(
            process(100.0, 0.02, 0.05, 0.25),
            McTimeSteps::Total(5),
            McAccuracy::Samples(200),
        )
        .unwrap()
        .calculate(&option)
        .unwrap()
        .value
    };
    assert!((run() - run()).abs() > 1e-12);
}

// ---------------------------------------------------------------------------
// Heston
// ---------------------------------------------------------------------------

/// C++'s market of `testLocalVolAndHestonComparison` (as in
/// `europeanoption.rs`'s `testLocalVolatility`).
fn local_vol_market() -> Arc<GeneralizedBlackScholesProcess> {
    let settlement = Date::new(5, Month::July, 2002).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let t = [13, 41, 75, 165, 256, 345, 524, 703];
    let r = [
        0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401,
    ];
    let mut dates = vec![settlement];
    let mut rates = vec![0.0357];
    dates.extend(t.iter().map(|&d| settlement + d));
    rates.extend(r);
    let r_ts = Arc::new(ZeroCurve::new(dates.clone(), rates, dc.clone()).unwrap());
    let q_ts = Arc::new(FlatForward::continuous(settlement, 0.0, dc.clone()).unwrap());

    let strikes = vec![
        100.0, 500.0, 2000.0, 3400.0, 3600.0, 3800.0, 4000.0, 4200.0, 4400.0, 4500.0, 4600.0,
        4800.0, 5000.0, 5200.0, 5400.0, 5600.0, 7500.0, 10000.0, 20000.0, 30000.0,
    ];
    #[rustfmt::skip]
    let v = [
        1.015873, 1.015873, 1.015873, 0.89729, 0.796493, 0.730914, 0.631335, 0.568895,
        0.711309, 0.711309, 0.711309, 0.641309, 0.635593, 0.583653, 0.508045, 0.463182,
        0.516034, 0.500534, 0.500534, 0.500534, 0.448706, 0.416661, 0.375470, 0.353442,
        0.516034, 0.482263, 0.447713, 0.387703, 0.355064, 0.337438, 0.316966, 0.306859,
        0.497587, 0.464373, 0.430764, 0.374052, 0.344336, 0.328607, 0.310619, 0.301865,
        0.479511, 0.446815, 0.414194, 0.361010, 0.334204, 0.320301, 0.304664, 0.297180,
        0.461866, 0.429645, 0.398092, 0.348638, 0.324680, 0.312512, 0.299082, 0.292785,
        0.444801, 0.413014, 0.382634, 0.337026, 0.315788, 0.305239, 0.293855, 0.288660,
        0.428604, 0.397219, 0.368109, 0.326282, 0.307555, 0.298483, 0.288972, 0.284791,
        0.420971, 0.389782, 0.361317, 0.321274, 0.303697, 0.295302, 0.286655, 0.282948,
        0.413749, 0.382754, 0.354917, 0.316532, 0.300016, 0.292251, 0.284420, 0.281164,
        0.400889, 0.370272, 0.343525, 0.307904, 0.293204, 0.286549, 0.280189, 0.277767,
        0.390685, 0.360399, 0.334344, 0.300507, 0.287149, 0.281380, 0.276271, 0.274588,
        0.383477, 0.353434, 0.327580, 0.294408, 0.281867, 0.276746, 0.272655, 0.271617,
        0.379106, 0.349214, 0.323160, 0.289618, 0.277362, 0.272641, 0.269332, 0.268846,
        0.377073, 0.347258, 0.320776, 0.286077, 0.273617, 0.269057, 0.266293, 0.266265,
        0.399925, 0.369232, 0.338895, 0.289042, 0.265509, 0.255589, 0.249308, 0.249665,
        0.423432, 0.406891, 0.373720, 0.314667, 0.281009, 0.263281, 0.246451, 0.242166,
        0.453704, 0.453704, 0.453704, 0.381255, 0.334578, 0.305527, 0.268909, 0.251367,
        0.517748, 0.517748, 0.517748, 0.416577, 0.364770, 0.331595, 0.287423, 0.264285,
    ];
    let n_dates = dates.len() - 1;
    let matrix = Matrix::from_fn(strikes.len(), n_dates, |i, j| v[i * n_dates + j]);
    let mut vol_ts = BlackVarianceSurface::new(
        settlement,
        Calendar::new(Target::new()),
        &dates[1..],
        strikes.clone(),
        &matrix,
        dc,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();
    vol_ts.set_interpolation(&Bicubic).unwrap();
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(4500.0).into_arc(),
        q_ts,
        r_ts,
        Arc::new(vol_ts),
    ))
}

fn heston_model(process: HestonProcess) -> Arc<RwLock<HestonModel>> {
    Arc::new(RwLock::new(HestonModel::new(Arc::new(process)).unwrap()))
}

#[test]
fn test_local_vol_and_heston_comparison() {
    let local_vol_process = local_vol_market();
    let settlement = Date::new(5, Month::July, 2002).unwrap();
    let model = heston_model(HestonProcess::new(
        Arc::clone(local_vol_process.risk_free_rate()),
        Arc::clone(local_vol_process.dividend_yield()),
        SimpleQuote::new(4500.0).into_arc(),
        0.195662,
        5.6628,
        0.0745911,
        1.1619,
        -0.511493,
    ));
    let option = BarrierOption::new(
        DownOut,
        3000.0,
        100.0,
        PlainVanillaPayoff::new(Put, 4500.0),
        Exercise::european(settlement + Period::new(20, TimeUnit::Months)),
    );
    let heston = FdHestonBarrierEngine::new(model)
        .with_t_grid(100)
        .with_x_grid(400)
        .with_v_grid(50)
        .calculate(&option)
        .unwrap()
        .value;
    let local_vol = FdBlackScholesBarrierEngine::new(local_vol_process)
        .with_t_grid(100)
        .with_x_grid(400)
        .with_volatility(FdmBlackScholesVolatility::Local {
            illegal_local_vol_overwrite: Some(0.35),
        })
        .calculate(&option)
        .unwrap()
        .value;
    let tol = 0.01;
    assert!(
        (heston - 111.5).abs() <= tol * 111.5,
        "Heston {heston} vs 111.5"
    );
    assert!(
        (local_vol - 132.8).abs() <= tol * 132.8,
        "local vol {local_vol} vs 132.8"
    );
}

/// C++'s Heston engine of the dividend tests: `v0 = theta = v²`, kappa 1,
/// sigma 0.005, no correlation, 50 time steps, 101 spot and 3 variance
/// points.
fn dividend_heston(
    process: &Arc<GeneralizedBlackScholesProcess>,
    v: Real,
    dividends: &[Arc<dyn Dividend>],
) -> FdHestonBarrierEngine {
    let model = heston_model(HestonProcess::new(
        Arc::clone(process.risk_free_rate()),
        Arc::clone(process.dividend_yield()),
        Arc::clone(process.state_variable()),
        v * v,
        1.0,
        v * v,
        0.005,
        0.0,
    ));
    FdHestonBarrierEngine::new(model)
        .with_dividends(dividends.to_vec())
        .with_t_grid(50)
        .with_x_grid(101)
        .with_v_grid(3)
}

/// The Heston engine of C++'s `testDividendBarrierOption`.
#[test]
fn test_dividend_barrier_option_heston() {
    let today = dividend_today();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let (spot, strike, rebate, v) = (100.0, 105.0, 5.0, 0.02);
    let process = dividend_market(0.05, v);
    let (div_amount, div_date) = (30.0, today + Period::new(6, TimeUnit::Months));
    let dividends = cash_dividend(div_amount, div_date);
    let payoff = PlainVanillaPayoff::new(Put, strike);
    let risk_free = process.risk_free_rate();
    let discount = |d| risk_free.discount(d, false).unwrap();
    let expected = [
        (DownOut, 80.0, discount(div_date) * rebate),
        (
            UpOut,
            120.0,
            payoff.value((spot - div_amount * discount(div_date)) / discount(maturity))
                * discount(maturity),
        ),
        (DownIn, 80.0, 29.154),
        (UpIn, 120.0, 4.765),
    ];
    let engine = dividend_heston(&process, v, &dividends);
    for (barrier_type, barrier, expected) in expected {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            payoff,
            Exercise::european(maturity),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        assert!(
            (calculated - expected).abs() <= 2e-4 * expected,
            "{barrier_type}: {calculated} vs {expected}"
        );
    }
}

/// The Heston engine of C++'s
/// `testDividendBarrierOptionWithDividendsPastMaturity`.
#[test]
fn test_dividend_barrier_option_with_dividends_past_maturity_heston() {
    let today = dividend_today();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let process = dividend_market(0.05, 0.02);
    let dividends = cash_dividend(30.0, today + Period::new(18, TimeUnit::Months));
    let payoff = PlainVanillaPayoff::new(Put, 105.0);
    for (barrier_type, barrier) in [(DownOut, 90.0), (UpOut, 110.0)] {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            5.0,
            payoff,
            Exercise::european(maturity),
        );
        let without = dividend_heston(&process, 0.02, &[])
            .calculate(&option)
            .unwrap()
            .value;
        let with = dividend_heston(&process, 0.02, &dividends)
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (with - without).abs() <= 1e-12,
            "{barrier_type}: {with} vs {without}"
        );
    }
}

/// The Heston market of the C++ comparisons: `today()`, Actual/360, spot
/// 100, q 2%, r 5%; v0 0.0625, kappa 1.5, theta 0.06, sigma 0.4, rho -0.6.
fn heston_market() -> Arc<RwLock<HestonModel>> {
    let dc = a360();
    heston_model(HestonProcess::new(
        Arc::new(FlatForward::continuous(today(), 0.05, dc.clone()).unwrap()),
        Arc::new(FlatForward::continuous(today(), 0.02, dc).unwrap()),
        SimpleQuote::new(100.0).into_arc(),
        0.0625,
        1.5,
        0.06,
        0.4,
        -0.6,
    ))
}

/// Against QuantLib 1.44 itself: a small C++ program on `heston_market`
/// priced each barrier type (strike 100, rebate 3, 360 days) with
/// `FdHestonBarrierEngine` on 50 time steps: 60 × 30 points, no damping;
/// 100 × 48 points and 2 damping steps (the rebate engine then gets 25 × 12
/// points and one damping step); 60 × 30 and one damping step (none for the
/// rebate engine); and 60 × 30 with a constant 1.1 leverage function and
/// mixing factor 0.8, which C++'s knock-in recipe leaves out of the vanilla
/// and rebate engines; and 300 time steps on 60 × 30 points, where the
/// variance mesher averages over 6 steps instead of the minimum 5. Value and
/// Greeks to 1e-8.
#[test]
fn heston_against_cpp() {
    #[rustfmt::skip]
    let expected = [
        ("plain", DownOut, 90.0, Call, 9.5635286289236632, 0.7087300494384593, 0.010619701025884797, -2.6404414283453317),
        ("plain", UpOut, 110.0, Put, 7.4418405974181496, -0.44707327504023125, 0.0031897930455719666, -0.71356801957272165),
        ("plain", DownIn, 90.0, Put, 8.7361910925751243, -0.25765247955449078, 0.012255525919971876, -2.4391286906954721),
        ("plain", UpIn, 110.0, Call, 11.382236084737977, 0.5695440353743535, 0.016371939242820672, -5.3335605613719927),
        ("damped", DownOut, 90.0, Call, 9.5605769668842946, 0.70835104229374368, 0.010646395516178145, -2.6440749047698402),
        ("damped", UpOut, 110.0, Put, 7.4411308913026861, -0.44700137953467972, 0.0031350377549072589, -0.7164837736893187),
        ("damped", DownIn, 90.0, Put, 8.7247293843066824, -0.25788647930818037, 0.012138097368895071, -2.4528733622068271),
        ("damped", UpIn, 110.0, Call, 11.361371826430348, 0.56973245701103514, 0.016288025005920956, -5.3421059815176344),
        ("one damping", DownOut, 90.0, Call, 9.5589131805354022, 0.70847474689820145, 0.0106520981165657, -2.6462391232908229),
        ("one damping", UpOut, 110.0, Put, 7.4374954542751013, -0.44661969319388162, 0.0031982759967095452, -0.72039561675006458),
        ("one damping", DownIn, 90.0, Put, 8.726348565756231, -0.25818013056752254, 0.012323025652782503, -2.4510048306066667),
        ("one damping", UpIn, 110.0, Call, 11.372460621258643, 0.57052313450754744, 0.016387511356359762, -5.3479476010674656),
        ("slv", DownOut, 90.0, Call, 10.015233464225814, 0.73191653289234238, 0.0070294410864150617, -2.4373003552027521),
        ("slv", UpOut, 110.0, Put, 7.8491466336866678, -0.49161255075727522, 0.0030270172434663355, -0.6076658613884709),
        ("slv", DownIn, 90.0, Put, 8.6111585186656541, -0.26358043212318177, 0.013217666056479368, -2.4408678711863958),
        ("slv", UpIn, 110.0, Call, 11.359868819592828, 0.57244038317764867, 0.016172001234186231, -5.3144820915799302),
        ("long", DownOut, 90.0, Call, 9.5672546751590719, 0.70891995540416686, 0.010596498781390828, -2.6365238658429835),
        ("long", UpOut, 110.0, Put, 7.4450297992078882, -0.44744979980819527, 0.0031936501912038992, -0.71043510779581298),
        ("long", DownIn, 90.0, Put, 8.7440462472426486, -0.25719764662460576, 0.012201574397545524, -2.4299708872446262),
        ("long", UpIn, 110.0, Call, 11.39085860460041, 0.56862422713998895, 0.016362628026547279, -5.3214489455128176),
    ];
    let model = heston_market();
    let engine = |label: &str| {
        let base = FdHestonBarrierEngine::new(Arc::clone(&model)).with_t_grid(50);
        match label {
            "plain" => base.with_x_grid(60).with_v_grid(30),
            "damped" => base.with_x_grid(100).with_v_grid(48).with_damping_steps(2),
            "one damping" => base.with_x_grid(60).with_v_grid(30).with_damping_steps(1),
            "long" => base.with_t_grid(300).with_x_grid(60).with_v_grid(30),
            _ => base
                .with_x_grid(60)
                .with_v_grid(30)
                .with_leverage_function(Arc::new(LocalConstantVol::new(today(), 1.1, a360())))
                .with_mixing_factor(0.8),
        }
    };
    for (label, barrier_type, barrier, option_type, value, delta, gamma, theta) in expected {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            3.0,
            PlainVanillaPayoff::new(option_type, 100.0),
            Exercise::european(today() + 360),
        );
        let results = engine(label).calculate(&option).unwrap();
        let label = format!("{label} {barrier_type}");
        let close = |x: Option<Real>, y: Real| x.is_some_and(|x| (x - y).abs() <= 1e-8);
        assert!(
            (results.value - value).abs() <= 1e-8,
            "{label} value {} vs {value}",
            results.value
        );
        assert!(
            close(results.delta, delta),
            "{label} delta {:?} vs {delta}",
            results.delta
        );
        assert!(
            close(results.gamma, gamma),
            "{label} gamma {:?} vs {gamma}",
            results.gamma
        );
        assert!(
            close(results.theta, theta),
            "{label} theta {:?} vs {theta}",
            results.theta
        );
    }
}

/// Both Heston engines: an option expiring today is solved, worth its
/// intrinsic value (or, for the rebate engine, the rebate); one expired
/// yesterday gets the expired results.
#[test]
fn heston_expiry() {
    let model = heston_market();
    let option = |exercise_date| {
        BarrierOption::new(
            DownOut,
            90.0,
            3.0,
            PlainVanillaPayoff::new(Call, 95.0),
            Exercise::european(exercise_date),
        )
    };
    let barrier = FdHestonBarrierEngine::new(Arc::clone(&model));
    let rebate = FdHestonRebateEngine::new(model);
    let today_value = barrier.calculate(&option(today())).unwrap().value;
    assert!((today_value - 5.0).abs() < 1e-10, "{today_value}");
    let today_rebate = rebate.calculate(&option(today())).unwrap().value;
    assert!((today_rebate - 3.0).abs() < 1e-10, "{today_rebate}");
    for results in [
        barrier.calculate(&option(today() - 1)).unwrap(),
        rebate.calculate(&option(today() - 1)).unwrap(),
    ] {
        assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    }
}
