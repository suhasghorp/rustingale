//! Port of QuantLib `test-suite/binaryoption.cpp`: cash-or-nothing and
//! asset-or-nothing barrier options with the analytic binary barrier engine.

use std::sync::Arc;

use rustingale_core::{
    AssetOrNothingPayoff, CashOrNothingPayoff, OptionType, Real, SimpleQuote, StrikedPayoff,
};
use rustingale_engines::AnalyticBinaryBarrierEngine;
use rustingale_instruments::{BarrierOption, BarrierType, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use BarrierType::{DownIn, DownOut, UpIn, UpOut};
use OptionType::{Call, Put};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// Flat Black-Scholes-Merton market on `today`, all curves Actual/360.
fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today(), q, dc()).unwrap()),
            Arc::new(FlatForward::continuous(today(), r, dc()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

/// American exercise from today, paid at expiry, `today + round(360 t)`.
fn at_expiry(t: Real) -> Exercise {
    Exercise::american(today(), today() + (t * 360.0).round() as i32, true).unwrap()
}

/// C++ `BinaryOptionData`: `(barrier type, barrier, cash, type, strike, spot,
/// q, r, t, vol, value, tol)`.
type BinaryOptionData = (
    BarrierType,
    Real,
    Real,
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

fn check(values: &[BinaryOptionData], make: impl Fn(OptionType, Real, Real) -> StrikedPayoff) {
    for &(barrier_type, barrier, cash, option_type, strike, s, q, r, t, v, expected, tol) in values
    {
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            0.0,
            make(option_type, strike, cash),
            at_expiry(t),
        );
        let calculated = AnalyticBinaryBarrierEngine::new(process(s, q, r, v))
            .calculate(&option)
            .unwrap()
            .value;
        let error = (calculated - expected).abs();
        assert!(
            error <= tol,
            "{option_type:?} {barrier_type} barrier {barrier} strike {strike} spot {s} q {q} r \
             {r} vol {v}: expected {expected}, calculated {calculated}, error {error}"
        );
    }
}

fn cash(option_type: OptionType, strike: Real, cash: Real) -> StrikedPayoff {
    CashOrNothingPayoff::new(option_type, strike, cash).into()
}

fn asset(option_type: OptionType, strike: Real, _: Real) -> StrikedPayoff {
    AssetOrNothingPayoff::new(option_type, strike).into()
}

#[test]
fn test_cash_or_nothing_haug_values() {
    // "Option pricing formulas 2nd Ed.", E.G. Haug, McGraw-Hill 2007 pag. 180 -
    // cases 13,14,17,18,21,22,25,26; q is the dividend rate, while the book
    // gives b, the cost of carry (q = r - b)
    let values = [
        (
            DownIn, 100.0, 15.0, Call, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 4.9289, 1e-4,
        ),
        (
            DownIn, 100.0, 15.0, Call, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 6.2150, 1e-4,
        ),
        // following value is wrong in book
        (
            UpIn, 100.0, 15.0, Call, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 5.8926, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Call, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 7.4519, 1e-4,
        ),
        // 17,18
        (
            DownIn, 100.0, 15.0, Put, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 4.4314, 1e-4,
        ),
        (
            DownIn, 100.0, 15.0, Put, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 3.1454, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Put, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 5.3297, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Put, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 3.7704, 1e-4,
        ),
        // 21,22
        (
            DownOut, 100.0, 15.0, Call, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 4.8758, 1e-4,
        ),
        (
            DownOut, 100.0, 15.0, Call, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 4.9081, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Call, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Call, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 0.0407, 1e-4,
        ),
        // 25,26
        (
            DownOut, 100.0, 15.0, Put, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 0.0323, 1e-4,
        ),
        (
            DownOut, 100.0, 15.0, Put, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Put, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 3.0461, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Put, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 3.0054, 1e-4,
        ),
        // other values calculated with book vba
        (
            UpIn, 100.0, 15.0, Call, 102.0, 95.0, -0.14, 0.10, 0.5, 0.20, 8.6806, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Call, 102.0, 95.0, 0.03, 0.10, 0.5, 0.20, 5.3112, 1e-4,
        ),
        // degenerate conditions (barrier touched)
        (
            DownIn, 100.0, 15.0, Call, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 7.4926, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Call, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 11.1231, 1e-4,
        ),
        // 17,18
        (
            DownIn, 100.0, 15.0, Put, 102.0, 98.0, 0.00, 0.10, 0.5, 0.20, 7.1344, 1e-4,
        ),
        (
            UpIn, 100.0, 15.0, Put, 102.0, 101.0, 0.00, 0.10, 0.5, 0.20, 5.9299, 1e-4,
        ),
        // 21,22
        (
            DownOut, 100.0, 15.0, Call, 98.0, 99.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Call, 98.0, 101.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        // 25,26
        (
            DownOut, 100.0, 15.0, Put, 98.0, 99.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 15.0, Put, 98.0, 101.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
    ];
    check(&values, cash);
}

#[test]
fn test_asset_or_nothing_haug_values() {
    // "Option pricing formulas 2nd Ed.", E.G. Haug, McGraw-Hill 2007 pag. 180 -
    // cases 15,16,19,20,23,24,27,28
    let values = [
        (
            DownIn, 100.0, 0.0, Call, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 37.2782, 1e-4,
        ),
        (
            DownIn, 100.0, 0.0, Call, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 45.8530, 1e-4,
        ),
        (
            UpIn, 100.0, 0.0, Call, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 44.5294, 1e-4,
        ),
        (
            UpIn, 100.0, 0.0, Call, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 54.9262, 1e-4,
        ),
        // 19,20
        (
            DownIn, 100.0, 0.0, Put, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 27.5644, 1e-4,
        ),
        (
            DownIn, 100.0, 0.0, Put, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 18.9896, 1e-4,
        ),
        // following value is wrong in book
        (
            UpIn, 100.0, 0.0, Put, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 33.1723, 1e-4,
        ),
        (
            UpIn, 100.0, 0.0, Put, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 22.7755, 1e-4,
        ),
        // 23,24
        (
            DownOut, 100.0, 0.0, Call, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 39.9391, 1e-4,
        ),
        (
            DownOut, 100.0, 0.0, Call, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 40.1574, 1e-4,
        ),
        (
            UpOut, 100.0, 0.0, Call, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 0.0, Call, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 0.2676, 1e-4,
        ),
        // 27,28
        (
            DownOut, 100.0, 0.0, Put, 102.0, 105.0, 0.00, 0.10, 0.5, 0.20, 0.2183, 1e-4,
        ),
        (
            DownOut, 100.0, 0.0, Put, 98.0, 105.0, 0.00, 0.10, 0.5, 0.20, 0.0000, 1e-4,
        ),
        (
            UpOut, 100.0, 0.0, Put, 102.0, 95.0, 0.00, 0.10, 0.5, 0.20, 17.2983, 1e-4,
        ),
        (
            UpOut, 100.0, 0.0, Put, 98.0, 95.0, 0.00, 0.10, 0.5, 0.20, 17.0306, 1e-4,
        ),
    ];
    check(&values, asset);
}

#[test]
fn test_cash_or_nothing_low_volatility() {
    let values = [
        (
            DownOut,
            90.0,
            10.0,
            Call,
            95.0,
            100.0,
            0.03,
            -0.02,
            1.0,
            0.003,
            6.797_152_649_161_316,
            1e-8,
        ),
        (
            UpOut,
            110.0,
            10.0,
            Put,
            105.0,
            100.0,
            0.00,
            0.03,
            1.0,
            0.001,
            9.704_455_335_485_082,
            1e-8,
        ),
        (
            DownOut, 90.0, 10.0, Call, 100.0, 100.0, 0.00, -0.02, 1.0, 0.001, 0.0, 1e-8,
        ),
    ];
    check(&values, cash);
}

// ---------------------------------------------------------------------------
// Rust-only tests
// ---------------------------------------------------------------------------

/// Knocked in, the option is the European digital, Greeks included;
/// knocked out, it is worth nothing with zero Greeks.
#[test]
fn degenerate_results() {
    use rustingale_engines::AnalyticEuropeanEngine;
    use rustingale_instruments::VanillaOption;
    let process = process(95.0, 0.02, 0.06, 0.25);
    let payoff = CashOrNothingPayoff::new(Call, 98.0, 15.0);
    let knocked_in = AnalyticBinaryBarrierEngine::new(Arc::clone(&process))
        .calculate(&BarrierOption::new(
            DownIn,
            100.0,
            0.0,
            payoff,
            at_expiry(0.5),
        ))
        .unwrap();
    let european = AnalyticEuropeanEngine::new(Arc::clone(&process))
        .calculate(&VanillaOption::european(payoff, today() + 180))
        .unwrap();
    assert_eq!(knocked_in.value, european.value);
    for (a, b) in [
        (knocked_in.delta, european.delta),
        (knocked_in.gamma, european.gamma),
        (knocked_in.vega, european.vega),
        (knocked_in.theta, european.theta),
        (knocked_in.rho, european.rho),
        (knocked_in.dividend_rho, european.dividend_rho),
    ] {
        assert_eq!(a, b);
        assert!(a.unwrap() != 0.0);
    }
    // on the barrier counts as touched
    let on_barrier = AnalyticBinaryBarrierEngine::new(process_at(100.0))
        .calculate(&BarrierOption::new(
            UpOut,
            100.0,
            0.0,
            payoff,
            at_expiry(0.5),
        ))
        .unwrap();
    assert_eq!(on_barrier.value, 0.0);
    for greek in [
        on_barrier.delta,
        on_barrier.gamma,
        on_barrier.vega,
        on_barrier.theta,
        on_barrier.rho,
        on_barrier.dividend_rho,
    ] {
        assert_eq!(greek, Some(0.0));
    }
    let on_barrier_in = AnalyticBinaryBarrierEngine::new(process_at(100.0))
        .calculate(&BarrierOption::new(
            DownIn,
            100.0,
            0.0,
            payoff,
            at_expiry(0.5),
        ))
        .unwrap();
    assert!(on_barrier_in.delta.is_some());
}

fn process_at(s: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process(s, 0.02, 0.06, 0.25)
}

/// In and out add up to the European digital, for every barrier side and
/// payoff, also at small variance (where `(H/S)^(2 mu)` overflows).
#[test]
fn in_out_parity() {
    use rustingale_engines::AnalyticEuropeanEngine;
    use rustingale_instruments::VanillaOption;
    for (s, barrier, (knock_in, knock_out)) in [
        (105.0, 100.0, (DownIn, DownOut)),
        (95.0, 100.0, (UpIn, UpOut)),
    ] {
        for strike in [97.0, 103.0] {
            for option_type in [Call, Put] {
                for payoff in [
                    cash(option_type, strike, 10.0),
                    asset(option_type, strike, 0.0),
                ] {
                    for (q, r, v) in [(0.01, 0.05, 0.3), (0.03, -0.02, 2e-4), (0.0, 0.03, 0.002)] {
                        let process = process(s, q, r, v);
                        let price = |barrier_type| {
                            AnalyticBinaryBarrierEngine::new(Arc::clone(&process))
                                .calculate(&BarrierOption::new(
                                    barrier_type,
                                    barrier,
                                    0.0,
                                    payoff,
                                    at_expiry(1.0),
                                ))
                                .unwrap()
                                .value
                        };
                        let (vin, vout) = (price(knock_in), price(knock_out));
                        let european = AnalyticEuropeanEngine::new(Arc::clone(&process))
                            .calculate(&VanillaOption::european(payoff, today() + 360))
                            .unwrap()
                            .value;
                        assert!(
                            vin.is_finite() && vout.is_finite(),
                            "{knock_in} {payoff:?} q {q} r {r} v {v}: {vin} {vout}"
                        );
                        assert!(
                            (vin + vout - european).abs() < 1e-9 * european.max(1.0),
                            "{knock_in} {payoff:?} q {q} r {r} v {v}: {vin} + {vout} vs {european}"
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn errors() {
    use rustingale_core::PlainVanillaPayoff;
    let engine = AnalyticBinaryBarrierEngine::new(process(100.0, 0.02, 0.05, 0.2));
    let payoff = CashOrNothingPayoff::new(Call, 102.0, 10.0);
    let err = |option: BarrierOption| engine.calculate(&option).unwrap_err().to_string();
    assert!(
        err(BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            payoff,
            Exercise::european(today() + 180)
        ))
        .contains("non-American exercise given")
    );
    let at_hit = Exercise::american(today(), today() + 180, false).unwrap();
    assert!(
        err(BarrierOption::new(DownOut, 90.0, 0.0, payoff, at_hit))
            .contains("payoff must be at expiry")
    );
    let window = Exercise::american(today() + 1, today() + 180, true).unwrap();
    assert!(
        err(BarrierOption::new(DownOut, 90.0, 0.0, payoff, window))
            .contains("American option with window exercise not handled yet")
    );
    assert!(
        err(BarrierOption::new(
            DownOut,
            0.0,
            0.0,
            payoff,
            at_expiry(0.5)
        ))
        .contains("positive barrier value required")
    );
    assert!(
        err(BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            PlainVanillaPayoff::new(Call, 102.0),
            at_expiry(0.5)
        ))
        .contains("cash-or-nothing or asset-or-nothing payoff required")
    );
    let zero_spot = AnalyticBinaryBarrierEngine::new(process(0.0, 0.02, 0.05, 0.2));
    assert!(
        zero_spot
            .calculate(&BarrierOption::new(
                DownOut,
                90.0,
                0.0,
                payoff,
                at_expiry(0.5)
            ))
            .unwrap_err()
            .to_string()
            .contains("negative or null underlying given")
    );
    // expired
    let expired = Exercise::american(today() - 10, today() - 1, true).unwrap();
    let results = engine
        .calculate(&BarrierOption::new(DownOut, 90.0, 0.0, payoff, expired))
        .unwrap();
    assert_eq!((results.value, results.delta), (0.0, Some(0.0)));
    // expiring today is not expired
    let today_only = Exercise::american(today(), today(), true).unwrap();
    let results = AnalyticBinaryBarrierEngine::new(process(100.0, 0.02, 0.05, 0.2))
        .calculate(&BarrierOption::new(DownIn, 100.5, 0.0, payoff, today_only));
    assert!(results.is_ok());
}

/// Below machine-epsilon variance C++ replaces the probabilities by
/// indicators of the logarithms' signs, whatever the option's and the
/// barrier's directions; ported as is. Here a down-and-in put on 97: the
/// forward falls through the barrier and ends above the strike, so the true
/// value is zero, but the indicator of `ln(S/K) > 0` pays the cash.
#[test]
fn below_epsilon_variance_as_in_cpp() {
    let (q, r) = (0.03, -0.02);
    let discount = (-r * 1.0_f64).exp();
    let price = |payoff: StrikedPayoff, barrier_type| {
        AnalyticBinaryBarrierEngine::new(process(105.0, q, r, 1e-9))
            .calculate(&BarrierOption::new(
                barrier_type,
                100.0,
                0.0,
                payoff,
                at_expiry(1.0),
            ))
            .unwrap()
            .value
    };
    let put = cash(Put, 97.0, 10.0);
    assert!((price(put, DownIn) - 10.0 * discount).abs() < 1e-12);
    // down-and-out put below the barrier: always zero
    assert_eq!(price(put, DownOut), 0.0);
    // down-and-out call above the barrier: N(x1) - N(y1) (H/S)^(2 mu) with
    // the power overflowing: C++'s NaN
    assert!(price(cash(Call, 103.0, 10.0), DownOut).is_nan());
}

/// At small volatility the forward path is nearly deterministic. With
/// q - r = 5% the spot 105 drifts down through the barrier 100 at
/// t = ln(1.05) / 0.05 ≈ 0.976 and ends at 99.88: the down-and-in is the
/// European digital and the down-and-out worth nothing. Here
/// `(H/S)^(2 mu)` overflows and the reflected terms are taken in logs.
#[test]
fn small_volatility_deterministic_path() {
    use rustingale_engines::AnalyticEuropeanEngine;
    use rustingale_instruments::VanillaOption;
    let (q, r) = (0.03, -0.02);
    for payoff in [cash(Call, 97.0, 10.0), asset(Call, 97.0, 0.0)] {
        // 2e-4 is the overflow branch, 1e-7 (variance 1e-14) the band
        // between machine epsilon and 1e-12
        for v in [2e-4, 1e-7] {
            let process = process(105.0, q, r, v);
            let price = |barrier_type| {
                AnalyticBinaryBarrierEngine::new(Arc::clone(&process))
                    .calculate(&BarrierOption::new(
                        barrier_type,
                        100.0,
                        0.0,
                        payoff,
                        at_expiry(1.0),
                    ))
                    .unwrap()
                    .value
            };
            let european = AnalyticEuropeanEngine::new(Arc::clone(&process))
                .calculate(&VanillaOption::european(payoff, today() + 360))
                .unwrap()
                .value;
            assert!(european > 1.0);
            let (vin, vout) = (price(DownIn), price(DownOut));
            assert!(
                (vin - european).abs() < 1e-9 * european,
                "v {v} {payoff:?}: {vin} vs {european}"
            );
            assert!(vout.abs() < 1e-6, "v {v} {payoff:?}: {vout}");
        }
    }
}

/// C++'s below-epsilon indicators are strict: at spot = strike `ln(S/K) = 0`
/// counts as out of the money.
#[test]
fn below_epsilon_spot_at_strike() {
    let value = AnalyticBinaryBarrierEngine::new(process(105.0, 0.0, 0.05, 1e-9))
        .calculate(&BarrierOption::new(
            DownOut,
            100.0,
            0.0,
            cash(Call, 105.0, 10.0),
            at_expiry(1.0),
        ))
        .unwrap()
        .value;
    assert_eq!(value, 0.0);
}

/// An option expiring today goes through the pricing formulas, not C++'s
/// expired results (zero value and Greeks); with no time left C++'s
/// formula divides by a zero variance, so only the path is checked: no
/// Greeks, as for any option priced at expiry.
#[test]
fn expiring_today_is_priced() {
    let today_only = Exercise::american(today(), today(), true).unwrap();
    let results = AnalyticBinaryBarrierEngine::new(process(100.0, 0.02, 0.05, 0.2))
        .calculate(&BarrierOption::new(
            DownOut,
            90.0,
            0.0,
            cash(Call, 98.0, 10.0),
            today_only,
        ))
        .unwrap();
    assert_eq!(results.delta, None);
}

/// Where `(H/S)^(2 mu)` overflows yet the reflected term is about 1%: the
/// spot 100.5 sits 20 standard deviations above the barrier 100 and the
/// drift carries it there by expiry (t = 0.1). Against the reflection
/// principle, `P(S_T > max(K, H), min S > H)`, evaluated independently in
/// Python with an asymptotic `ln N` (the reflected term is
/// `exp(779.3 + ln N(-39.48))`). Strike 100 takes the `K >= H` branch,
/// strike 97 the other; both have the same value.
#[test]
fn overflowing_power_with_material_reflection() {
    let process = process(100.5, 0.03, -0.02, 8e-4);
    for strike in [97.0, 100.0] {
        for (payoff, expected) in [
            (cash(Call, strike, 10.0), 4.711_661_006_964_626),
            (asset(Call, strike, 0.0), 47.126_104_366_585_395),
        ] {
            let calculated = AnalyticBinaryBarrierEngine::new(Arc::clone(&process))
                .calculate(&BarrierOption::new(
                    DownOut,
                    100.0,
                    0.0,
                    payoff,
                    at_expiry(0.1),
                ))
                .unwrap()
                .value;
            assert!(
                (calculated - expected).abs() < 1e-9 * expected,
                "{payoff:?}: {calculated} vs {expected}"
            );
        }
    }
}
