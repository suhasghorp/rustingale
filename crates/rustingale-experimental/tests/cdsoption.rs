//! Port of QuantLib `test-suite/cdsoption.cpp`.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real};
use rustingale_engines::{IntegralCdsEngine, MidPointCdsEngine};
use rustingale_experimental::{
    BlackCdsOptionEngine, CdsOption, CdsOptionImpliedVolatility, CdsOptionResults,
    cds_option_implied_volatility,
};
use rustingale_instruments::{CreditDefaultSwap, Instrument, PricingEngine, ProtectionSide};
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    MakeSchedule, Month, Period, TimeUnit,
};

use BusinessDayConvention::ModifiedFollowing;
use ProtectionSide::{Buyer, Seller};

const RECOVERY: Real = 0.4;

fn today() -> Date {
    Date::new(10, Month::December, 2007).unwrap()
}

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn advance(date: Date, n: i32, unit: TimeUnit) -> Date {
    Calendar::new(Target::new())
        .advance(date, n, unit, BusinessDayConvention::Following, false)
        .unwrap()
}

fn expiry() -> Date {
    advance(today(), 9, TimeUnit::Months)
}

fn discount_curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            today(),
            0.02,
            a360(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn probability(hazard_rate: Rate) -> Arc<dyn DefaultProbabilityTermStructure> {
    Arc::new(
        FlatHazardRate::from_settlement_days(
            today(),
            0,
            Calendar::new(Target::new()),
            hazard_rate,
            a360(),
        )
        .unwrap(),
    )
}

/// The C++ case's seven-year swap, starting a month after the expiry.
fn swap(side: ProtectionSide, spread: Rate) -> CreditDefaultSwap {
    let start = advance(expiry(), 1, TimeUnit::Months);
    let schedule = MakeSchedule::new()
        .from(start)
        .to(advance(start, 7, TimeUnit::Years))
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(Calendar::new(Target::new()))
        .with_convention(ModifiedFollowing)
        .with_termination_date_convention(ModifiedFollowing)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();
    CreditDefaultSwap::builder(
        side,
        1_000_000.0,
        spread,
        schedule,
        ModifiedFollowing,
        a360(),
    )
    .build()
    .unwrap()
}

fn option(side: ProtectionSide, spread: Rate) -> CdsOption {
    CdsOption::new(swap(side, spread), Exercise::european(expiry())).unwrap()
}

fn engine(hazard_rate: Rate, volatility: Real) -> BlackCdsOptionEngine {
    BlackCdsOptionEngine::new(
        probability(hazard_rate),
        RECOVERY,
        discount_curve(),
        volatility,
        today(),
    )
}

#[test]
fn test_cached() {
    let swap_engine =
        MidPointCdsEngine::new(probability(0.001), RECOVERY, discount_curve(), today());
    let strike = swap_engine
        .calculate(&swap(Seller, 0.001))
        .unwrap()
        .fair_spread()
        .unwrap();
    for side in [Seller, Buyer] {
        let calculated = engine(0.001, 0.20)
            .calculate(&option(side, strike))
            .unwrap()
            .value;
        assert!(
            (calculated - 270.976348).abs() <= 1.0e-5,
            "{side:?}: calculated {calculated}"
        );
    }
}

/// Values, risky annuities and forward spreads of QuantLib 1.44 away from the
/// money, with and without knock-out, at a volatility of 40%.
#[test]
fn test_against_quantlib() {
    // (hazard rate, strike, [value of the receiver, of the payer, of the
    // payer without knock-out, annuity, forward spread])
    #[rustfmt::skip]
    let cases = [
        (0.001, 0.0005, [232.59747727965711, 889.31511396985752, 1340.5269912172107, 6467984.8186819889, 0.00060153357731968567]),
        (0.001, 0.001, [2633.7054348794727, 56.430662228096232, 507.6425394754495, 6467984.8186825719, 0.00060153357731963146]),
        (0.001, 0.012, [73725.107778155099, 0.0, 451.21187724735324, 6467984.818682191, 0.00060153357731966691]),
        (0.02, 0.0005, [0.0, 68766.012085175666, 77725.085201132926, 5963714.6324294386, 0.012030734839531121]),
        (0.02, 0.001, [5.3973890034303304e-10, 65784.154768960987, 74743.227884918248, 5963714.632429935, 0.01203073483953012]),
        (0.02, 0.012, [9851.9471549983282, 10035.240967233702, 18994.31408319097, 5963714.6324295849, 0.012030734839530828]),
    ];
    for (hazard_rate, strike, [receiver, payer, no_knock_out, annuity, forward]) in cases {
        let engine = engine(hazard_rate, 0.4);
        let options = [
            (option(Seller, strike), receiver),
            (option(Buyer, strike), payer),
            (
                option(Buyer, strike).without_knock_out().unwrap(),
                no_knock_out,
            ),
        ];
        for (option, expected) in options {
            let results = engine.calculate(&option).unwrap();
            assert!(
                (results.value - expected).abs() <= 1.0e-6,
                "hazard rate {hazard_rate}, strike {strike}, {:?}: {} against {expected}",
                option.underlying().side(),
                results.value
            );
            assert!((results.risky_annuity / annuity - 1.0).abs() <= 1.0e-11);
            assert!((results.atm_rate / forward - 1.0).abs() <= 1.0e-11);
        }
    }
}

#[test]
fn implied_volatility_recovers_the_volatility() {
    let settings = CdsOptionImpliedVolatility {
        accuracy: 1.0e-10,
        ..CdsOptionImpliedVolatility::default()
    };
    for option in [
        option(Seller, 0.0007),
        option(Buyer, 0.0007),
        option(Buyer, 0.0007).without_knock_out().unwrap(),
    ] {
        for volatility in [0.05, 0.3, 1.2] {
            let price = engine(0.001, volatility).calculate(&option).unwrap().value;
            // the engine's own volatility does not matter
            let implied =
                cds_option_implied_volatility(&option, price, &engine(0.001, 0.9), settings)
                    .unwrap();
            assert!(
                (implied - volatility).abs() < 1.0e-6,
                "{implied} against {volatility}"
            );
        }
        // below the intrinsic value
        assert!(
            cds_option_implied_volatility(&option, -1.0, &engine(0.001, 0.2), settings).is_err()
        );
    }
}

#[test]
fn swap_engine_gives_the_forward_and_annuity() {
    let integral = IntegralCdsEngine::new(
        Period::new(1, TimeUnit::Days),
        probability(0.02),
        RECOVERY,
        discount_curve(),
        today(),
    );
    let underlying = integral.calculate(&swap(Buyer, 0.01)).unwrap();
    let results = engine(0.02, 0.4)
        .with_swap_engine(Arc::new(integral))
        .calculate(&option(Buyer, 0.01))
        .unwrap();
    assert!((results.atm_rate - underlying.fair_spread().unwrap()).abs() < 1.0e-15);
    let midpoint = engine(0.02, 0.4).calculate(&option(Buyer, 0.01)).unwrap();
    assert!((results.value - midpoint.value).abs() > 1.0e-6);
    assert!((results.value / midpoint.value - 1.0).abs() < 0.01);
}

#[test]
fn expired_option_is_worthless_and_bad_options_are_refused() {
    let option = option(Buyer, 0.001);
    assert!(!option.is_expired(expiry() - 1).unwrap());
    assert!(option.is_expired(expiry()).unwrap());
    let engine = BlackCdsOptionEngine::new(
        probability(0.001),
        RECOVERY,
        discount_curve(),
        0.2,
        expiry(),
    );
    assert_eq!(
        engine.calculate(&option).unwrap(),
        CdsOptionResults::default()
    );
    assert!(
        cds_option_implied_volatility(&option, 1.0, &engine, CdsOptionImpliedVolatility::default())
            .is_err()
    );

    // receivers must knock out
    assert!(self::option(Seller, 0.001).without_knock_out().is_err());
    // the swap must start after the exercise, which must be European
    let late = advance(expiry(), 6, TimeUnit::Months);
    assert!(CdsOption::new(swap(Buyer, 0.001), Exercise::european(late)).is_err());
    let american = Exercise::american(today(), expiry(), false).unwrap();
    assert!(CdsOption::new(swap(Buyer, 0.001), american).is_err());
    // no upfront
    let schedule = MakeSchedule::new()
        .from(advance(expiry(), 1, TimeUnit::Months))
        .to(advance(expiry(), 61, TimeUnit::Months))
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(Calendar::new(Target::new()))
        .build()
        .unwrap();
    let with_upfront =
        CreditDefaultSwap::builder(Buyer, 1.0e6, 0.01, schedule, ModifiedFollowing, a360())
            .with_upfront(0.01)
            .build()
            .unwrap();
    assert!(CdsOption::new(with_upfront, Exercise::european(expiry())).is_err());
}
