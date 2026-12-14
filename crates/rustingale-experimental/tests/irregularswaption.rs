//! Irregular swaps and swaptions against QuantLib, which has no test of its
//! own for them (`ql/experimental/swaptions/`). Expected values come from
//! `tools/quantlib-defects/irregular_swaption.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{FixedRateLeg, IborLeg, Leg};
use rustingale_core::{Compounding, Rate, Real, Spread};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_experimental::{
    HaganIrregularSwaptionEngine, IrregularSwap, IrregularSwapBasket, IrregularSwaption,
    irregular_swaption_implied_volatility,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::{IborIndex, Index};
use rustingale_instruments::{Instrument, PricingEngine, SettlementType, SwapType};
use rustingale_termstructures::volatility::ConstantSwaptionVolatility;
use rustingale_termstructures::yields::{FlatForward, InterpolatedZeroCurve};
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    Month, Period, Schedule, TimeUnit,
};

const CONVENTION: BusinessDayConvention = BusinessDayConvention::ModifiedFollowing;

fn today() -> Date {
    Date::new(15, Month::May, 2023).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn discount_curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            today(),
            0.02,
            act365(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn euribor6m() -> Arc<IborIndex> {
    let dates = [0, 2, 5, 12].map(|n| today() + years(n)).to_vec();
    let forwarding =
        InterpolatedZeroCurve::new(dates, vec![0.02, 0.025, 0.032, 0.035], act365()).unwrap();
    Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::new(forwarding)))
            .unwrap()
            .into_ibor(),
    )
}

fn start() -> Date {
    target().adjust(today() + years(1), BusinessDayConvention::Following)
}

fn schedule(tenor: Period) -> Schedule {
    Schedule::new(
        start(),
        start() + years(5),
        tenor,
        target(),
        CONVENTION,
        CONVENTION,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap()
}

/// Each value twice, for the two floating periods of a fixed one.
fn twice(values: &[Real]) -> Vec<Real> {
    values.iter().flat_map(|&v| [v, v]).collect()
}

fn legs(nominals: &[Real], rates: &[Rate], spreads: &[Spread]) -> (Leg, Leg) {
    let fixed = FixedRateLeg::new(schedule(years(1)))
        .with_notionals(nominals.to_vec())
        .with_coupon_rates(
            rates,
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .with_payment_adjustment(CONVENTION)
        .build()
        .unwrap();
    let floating = IborLeg::new(schedule(Period::new(6, TimeUnit::Months)), euribor6m())
        .with_notionals(twice(nominals))
        .with_spreads(twice(spreads))
        .with_payment_day_counter(DayCounter::new(Actual360::new()))
        .with_payment_adjustment(CONVENTION)
        .build()
        .unwrap();
    (fixed, floating)
}

/// Notionals, rates and spreads by year.
struct Terms {
    nominals: [Real; 5],
    rates: &'static [Rate],
    spreads: &'static [Spread],
}

impl Terms {
    fn swap(&self, swap_type: SwapType) -> IrregularSwap {
        let (fixed, floating) = legs(&self.nominals, self.rates, self.spreads);
        IrregularSwap::new(swap_type, fixed, floating).unwrap()
    }
}

const FLAT: Terms = Terms {
    nominals: [100.0; 5],
    rates: &[0.035],
    spreads: &[0.0],
};
const AMORTIZING: Terms = Terms {
    nominals: [100.0, 80.0, 60.0, 40.0, 20.0],
    rates: &[0.035],
    spreads: &[0.0],
};
const ACCRETING: Terms = Terms {
    nominals: [100.0, 120.0, 150.0, 170.0, 200.0],
    rates: &[0.03, 0.032, 0.034, 0.036, 0.038],
    spreads: &[0.0],
};
const WITH_SPREAD: Terms = Terms {
    nominals: AMORTIZING.nominals,
    rates: &[0.035],
    spreads: &[0.002],
};
const WITH_SPREADS: Terms = Terms {
    nominals: [100.0, 120.0, 90.0, 40.0, 20.0],
    rates: &[0.03, 0.035, 0.04, 0.035, 0.03],
    spreads: &[0.001, 0.001, 0.002, 0.002, 0.003],
};

fn swaption(swap: IrregularSwap) -> IrregularSwaption {
    let exercise = euribor6m()
        .fixing_calendar()
        .advance(
            start(),
            -2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    IrregularSwaption::new(swap, Exercise::european(exercise), SettlementType::Physical)
}

fn engine(
    volatility: Real,
    vol_type: VolatilityType,
) -> rustingale_core::Result<HaganIrregularSwaptionEngine> {
    let surface = ConstantSwaptionVolatility::new(
        today(),
        target(),
        CONVENTION,
        volatility,
        act365(),
        vol_type,
        0.0,
    );
    HaganIrregularSwaptionEngine::new(Arc::new(surface), discount_curve(), today())
}

fn check(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() < tolerance,
        "{what}: calculated {calculated}, expected {expected}"
    );
}

#[test]
fn irregular_swaps_match_quantlib() {
    let engine = DiscountingSwapEngine::new(discount_curve(), today());
    for (name, terms, value, fixed, floating, fixed_bps, floating_bps) in [
        (
            "flat",
            FLAT,
            -0.0865212407697307,
            -16.159769870142,
            16.0732486293723,
            -0.0461707710575486,
            0.0470726060998411,
        ),
        (
            "amortizing",
            AMORTIZING,
            -0.505663006570265,
            -9.82874158548624,
            9.32307857891598,
            -0.028082118815675,
            0.0286252559417137,
        ),
        (
            "accreting",
            ACCRETING,
            0.691217502130243,
            -23.4777519685687,
            24.168969470699,
            -0.0678608739243998,
            0.0691923122387222,
        ),
        (
            "spreads",
            WITH_SPREADS,
            0.120441290756013,
            -11.9702272600446,
            12.0906685508006,
            -0.0346332471262005,
            0.0353006022846485,
        ),
    ] {
        for (swap_type, sign) in [(SwapType::Payer, 1.0), (SwapType::Receiver, -1.0)] {
            let results = engine.calculate(&terms.swap(swap_type)).unwrap();
            check(results.value, sign * value, 1e-11, name);
            check(results.leg_npv[0], sign * fixed, 1e-11, name);
            check(results.leg_npv[1], sign * floating, 1e-11, name);
            check(results.leg_bps[0], sign * fixed_bps, 1e-13, name);
            check(results.leg_bps[1], sign * floating_bps, 1e-13, name);
        }
    }
}

#[test]
fn fair_rate_and_spread_make_the_swap_worthless() {
    // QuantLib returns 0 for both
    let engine = DiscountingSwapEngine::new(discount_curve(), today());
    for swap_type in [SwapType::Payer, SwapType::Receiver] {
        for terms in [FLAT, AMORTIZING, ACCRETING, WITH_SPREAD, WITH_SPREADS] {
            let swap = terms.swap(swap_type);
            let results = engine.calculate(&swap).unwrap();
            let at = |rates: &[Rate], spreads: &[Spread]| {
                let (fixed, floating) = legs(&terms.nominals, rates, spreads);
                engine
                    .calculate(&IrregularSwap::new(swap_type, fixed, floating).unwrap())
                    .unwrap()
                    .value
            };
            let rate = swap.fair_rate(&results).unwrap();
            check(at(&[rate], terms.spreads), 0.0, 1e-11, "at the fair rate");
            if terms.spreads.len() == 1 {
                let spread = swap.fair_spread(&results).unwrap();
                check(at(terms.rates, &[spread]), 0.0, 1e-11, "at the fair spread");
            } else {
                assert!(swap.fair_spread(&results).is_err());
            }
        }
    }
}

#[test]
fn hagan_engine_matches_quantlib() {
    let engine = engine(0.008, VolatilityType::Normal).unwrap();
    for (name, terms, payer, receiver) in [
        ("flat", FLAT, 1.42868134242164, 1.51520226256047),
        ("amortizing", AMORTIZING, 0.663775851328115, 1.1694609653749),
        ("accreting", ACCRETING, 2.53651132846754, 1.84527039885045),
        ("spread", WITH_SPREAD, 0.927756377307388, 0.8609373560413),
        ("spreads", WITH_SPREADS, 1.16669005447109, 1.04630640389789),
    ] {
        for (swap_type, expected) in [(SwapType::Payer, payer), (SwapType::Receiver, receiver)] {
            let value = engine
                .calculate(&swaption(terms.swap(swap_type)))
                .unwrap()
                .value;
            check(value, expected, 1e-11, &format!("{name} {swap_type}"));
        }
    }
}

#[test]
fn basket_matches_quantlib() {
    for (terms, weights, excess, rate) in [
        (
            ACCRETING,
            [
                -20.8717508109832,
                -30.6334106102837,
                -20.327833642273,
                -29.9855414311261,
                200.42235322433,
            ],
            -1.3688597111198,
            0.0357567703465979,
        ),
        (
            WITH_SPREADS,
            [
                -20.5895106585217,
                29.9959851759542,
                50.361336570431,
                19.9112570464638,
                19.8529814619207,
            ],
            -0.466212708075534,
            0.0372764102444686,
        ),
    ] {
        let swap = terms.swap(SwapType::Payer);
        let basket = IrregularSwapBasket::new(&swap, discount_curve(), today()).unwrap();
        for (&weight, expected) in basket.weights(0.001).iter().zip(weights) {
            check(weight, expected, 1e-10, "weight");
        }
        check(basket.excess_value(0.001), excess, 1e-11, "excess value");
        let component = basket.component(3, 0.001).unwrap();
        check(component.fixed_rate(), rate, 1e-13, "component's rate");
        assert!(basket.component(5, 0.0).is_err());
        let shift = basket.matching_shift().unwrap();
        check(basket.excess_value(shift), 0.0, 1e-5, "at the match");
    }
}

#[test]
fn implied_volatility_gives_the_value_back() {
    // QuantLib's always fails
    for swap_type in [SwapType::Payer, SwapType::Receiver] {
        let swaption = swaption(WITH_SPREADS.swap(swap_type));
        let value = engine(0.008, VolatilityType::Normal)
            .unwrap()
            .calculate(&swaption)
            .unwrap()
            .value;
        let volatility = irregular_swaption_implied_volatility(
            &swaption,
            value,
            &discount_curve(),
            1e-10,
            today(),
        )
        .unwrap();
        check(volatility, 0.008, 1e-9, "implied volatility");
    }
}

#[test]
fn unsuitable_swaps_and_swaptions_are_refused() {
    assert!(engine(0.2, VolatilityType::ShiftedLognormal).is_err());
    let (fixed, floating) = legs(&FLAT.nominals, FLAT.rates, FLAT.spreads);
    for (first, second) in [
        (floating.clone(), floating.clone()),
        (fixed.clone(), fixed.clone()),
        (Leg::new(), floating),
    ] {
        assert!(IrregularSwap::new(SwapType::Payer, first, second).is_err());
    }
    let engine = engine(0.008, VolatilityType::Normal).unwrap();
    let on = |exercise| {
        IrregularSwaption::new(
            FLAT.swap(SwapType::Payer),
            exercise,
            SettlementType::Physical,
        )
    };
    let bermudan = Exercise::bermudan(vec![today() + years(1), today() + years(2)], false).unwrap();
    assert!(engine.calculate(&on(bermudan)).is_err());
    let expired = on(Exercise::european(today()));
    assert!(expired.is_expired(today()).unwrap());
    check(
        engine.calculate(&expired).unwrap().value,
        0.0,
        1e-15,
        "expired",
    );
}
