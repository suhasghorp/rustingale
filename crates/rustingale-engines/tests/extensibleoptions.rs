//! Port of QuantLib `test-suite/extensibleoptions.cpp`: the analytic engines
//! for holder- and writer-extensible options.
//!
//! C++ prices on today's date; here on 8 December 2026. Values "of QuantLib
//! 1.44" were computed with the reference C++ build.

use std::sync::Arc;

use rustingale_core::{
    OptionType::{self, Call, Put},
    PlainVanillaPayoff, Real, SimpleQuote,
};
use rustingale_engines::{
    AnalyticEuropeanEngine, AnalyticHolderExtensibleOptionEngine,
    AnalyticWriterExtensibleOptionEngine, BlackCalculator,
};
use rustingale_instruments::{
    HolderExtensibleOption, Instrument, PricingEngine, VanillaOption, WriterExtensibleOption,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn european(days: i32) -> Exercise {
    Exercise::european(today() + days)
}

/// Flat Black-Scholes-Merton market, all curves Actual/360.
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

#[track_caller]
fn assert_near(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}, tolerance {tolerance}"
    );
}

fn vanilla(payoff: PlainVanillaPayoff, days: i32, p: &Arc<GeneralizedBlackScholesProcess>) -> Real {
    AnalyticEuropeanEngine::new(Arc::clone(p))
        .calculate(&VanillaOption::new(payoff, european(days)))
        .unwrap()
        .value
}

/// Holder-extensible option: first strike and expiry, second strike and
/// expiry, premium.
fn holder(
    option_type: OptionType,
    (x1, days1): (Real, i32),
    (x2, days2): (Real, i32),
    premium: Real,
    p: &Arc<GeneralizedBlackScholesProcess>,
) -> Real {
    let option = HolderExtensibleOption::new(
        premium,
        today() + days2,
        x2,
        PlainVanillaPayoff::new(option_type, x1),
        european(days1),
    )
    .unwrap();
    AnalyticHolderExtensibleOptionEngine::new(Arc::clone(p))
        .calculate(&option)
        .unwrap()
        .value
}

fn writer(
    option_type: OptionType,
    (x1, days1): (Real, i32),
    (x2, days2): (Real, i32),
    p: &Arc<GeneralizedBlackScholesProcess>,
) -> Real {
    let option = WriterExtensibleOption::new(
        PlainVanillaPayoff::new(option_type, x1),
        european(days1),
        PlainVanillaPayoff::new(option_type, x2),
        european(days2),
    )
    .unwrap();
    AnalyticWriterExtensibleOptionEngine::new(Arc::clone(p))
        .calculate(&option)
        .unwrap()
        .value
}

/// The discounted expectation, by the trapezoidal rule on the normal
/// variable, of `at_first_expiry(spot, value)`, where `value` is that of the
/// second option at the first expiry.
fn expectation(
    option_type: OptionType,
    t1: Real,
    (x2, t2): (Real, Real),
    (s, q, r, v): (Real, Real, Real, Real),
    at_first_expiry: impl Fn(Real, Real) -> Real,
) -> Real {
    const N: i32 = 100_000;
    let tau = t2 - t1;
    let dz = 16.0 / Real::from(N);
    let sum: Real = (0..=N)
        .map(|i| {
            let z = -8.0 + Real::from(i) * dz;
            let spot = s * ((r - q - 0.5 * v * v) * t1 + v * t1.sqrt() * z).exp();
            let forward = spot * ((r - q) * tau).exp();
            let value =
                BlackCalculator::new(option_type, x2, forward, v * tau.sqrt(), (-r * tau).exp())
                    .unwrap()
                    .value();
            at_first_expiry(spot, value) * (-0.5 * z * z).exp()
        })
        .sum();
    (-r * t1).exp() * sum * dz / (2.0 * std::f64::consts::PI).sqrt()
}

/// Haug's value, and that of QuantLib 1.44 with dividends (whose critical
/// spots are only found to 1e-3).
#[test]
fn test_analytic_holder_extensible_option_engine() {
    let value = |q| {
        holder(
            Call,
            (100.0, 180),
            (105.0, 270),
            1.0,
            &process(100.0, q, 0.08, 0.25),
        )
    };
    assert_near(value(0.0), 9.4233, 1e-4);
    assert_near(value(0.0), 9.423_264_068_637_566, 1e-6);
    assert_near(value(0.03), 8.442_612_906_636_766, 1e-6);
}

/// The holder takes the best of exercising and extending: calls and puts
/// against a numerical integration of that payoff. Covers finite, null and
/// infinite critical spots; C++'s puts fail this, and its calls do where an
/// infinite critical spot is assumed despite the dividends.
#[test]
fn test_holder_extensible_options_are_worth_the_best_choice() {
    let market = |q| (100.0, q, 0.08, 0.25);
    for (option_type, x1, x2, premium, q) in [
        (Call, 100.0, 105.0, 1.0, 0.0),
        (Call, 100.0, 105.0, 1.0, 0.03),
        (Call, 100.0, 90.0, 1.0, 0.0),
        (Call, 100.0, 90.0, 1.0, 0.10),
        (Put, 100.0, 105.0, 1.0, 0.0),
        (Put, 100.0, 105.0, 1.0, 0.03),
        (Put, 100.0, 95.0, 1.0, 0.03),
        (Put, 100.0, 95.0, 0.1, 0.12),
        (Put, 90.0, 110.0, 2.0, 0.03),
    ] {
        let (s, q, r, v) = market(q);
        let expected = expectation(option_type, 0.5, (x2, 0.75), (s, q, r, v), |spot, value| {
            (option_type.sign() * (spot - x1))
                .max(0.0)
                .max(value - premium)
        });
        let p = process(s, q, r, v);
        let calculated = holder(option_type, (x1, 180), (x2, 270), premium, &p);
        // the engine's bivariate normal distribution, Drezner's as in C++,
        // has six digits: with West's the two agree to 1e-8
        assert_near(calculated, expected, 5e-5);
    }
}

#[test]
fn test_holder_extensible_option_is_vanilla_when_extending_is_too_expensive() {
    let p = process(100.0, 0.03, 0.08, 0.25);
    for option_type in [Call, Put] {
        let expected = vanilla(PlainVanillaPayoff::new(option_type, 100.0), 180, &p);
        let value = holder(option_type, (100.0, 180), (105.0, 270), 50.0, &p);
        assert_near(value, expected, 1e-13);
    }
}

/// Haug's value, and QuantLib 1.44's own with dividends and for a put.
#[test]
fn test_analytic_writer_extensible_option_engine() {
    let value = writer(
        Call,
        (90.0, 180),
        (82.0, 270),
        &process(80.0, 0.0, 0.10, 0.30),
    );
    assert_near(value, 6.8238, 1e-4);
    assert_near(value, 6.823_766_782_917_851, 1e-13);
    let p = process(80.0, 0.04, 0.10, 0.30);
    let call = writer(Call, (90.0, 180), (82.0, 500), &p);
    assert_near(call, 8.676_576_700_457_332, 1e-13);
    let put = writer(Put, (90.0, 180), (82.0, 500), &p);
    assert_near(put, 11.784_927_824_086_24, 1e-13);
}

#[test]
fn test_writer_extensible_options_are_extended_when_out_of_the_money() {
    for option_type in [Call, Put] {
        let expected = expectation(
            option_type,
            0.5,
            (82.0, 1.25),
            (80.0, 0.04, 0.10, 0.30),
            |spot, value| {
                let exercise = option_type.sign() * (spot - 90.0);
                if exercise > 0.0 { exercise } else { value }
            },
        );
        let p = process(80.0, 0.04, 0.10, 0.30);
        let calculated = writer(option_type, (90.0, 180), (82.0, 450), &p);
        // the payoff jumps at the first strike, hence the tolerance
        assert_near(calculated, expected, 2e-3);
    }
}

#[test]
fn test_invalid_extensible_options_are_rejected() {
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let holder = |premium, days| {
        HolderExtensibleOption::new(premium, today() + days, 105.0, payoff, european(180))
    };
    assert!(holder(1.0, 181).is_ok());
    assert!(holder(1.0, 180).is_err());
    assert!(holder(0.0, 270).is_err());
    let writer =
        |second, days| WriterExtensibleOption::new(payoff, european(180), second, european(days));
    assert!(writer(payoff, 181).is_ok());
    assert!(writer(payoff, 180).is_err());
    assert!(writer(PlainVanillaPayoff::new(Put, 100.0), 270).is_err());
}

#[test]
fn test_extensible_option_expiry() {
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let p = process(100.0, 0.0, 0.08, 0.25);
    let holder =
        HolderExtensibleOption::new(1.0, today() + 90, 105.0, payoff, european(-1)).unwrap();
    assert!(holder.is_expired(today()).unwrap());
    let engine = AnalyticHolderExtensibleOptionEngine::new(Arc::clone(&p));
    assert_eq!(engine.calculate(&holder).unwrap().value, 0.0);

    let engine = AnalyticWriterExtensibleOptionEngine::new(p);
    let writer = |days1, days2| {
        WriterExtensibleOption::new(payoff, european(days1), payoff, european(days2)).unwrap()
    };
    assert!(!writer(-1, 90).is_expired(today()).unwrap());
    assert!(engine.calculate(&writer(-1, 90)).is_err());
    assert!(writer(-2, -1).is_expired(today()).unwrap());
    assert_eq!(engine.calculate(&writer(-2, -1)).unwrap().value, 0.0);
}
