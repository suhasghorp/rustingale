//! Stripped, quanto, proxy and digital CMS-spread coupons against QuantLib,
//! which has no test of its own for them (`ql/experimental/coupons/`).
//! Expected values come from `tools/quantlib-defects/coupons.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlow, DigitalReplication, FloatingRateCouponPricer, IborLeg, Leg,
    LinearTsrPricer, LinearTsrSettings, ReplicationType, SimpleCashFlow, downcast_cashflow,
    set_coupon_pricer,
};
use rustingale_core::{Compounding, Position, Quote, Rate, Real, SimpleQuote};
use rustingale_experimental::{
    DigitalCmsSpreadLeg, LognormalCmsSpreadPricer, StrippedCappedFlooredCoupon, SwapSpreadIndex,
    strip_capped_floored_leg,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::swap::EuriborSwapIsdaFixA;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_termstructures::volatility::swaption::ConstantSwaptionVolatility;
use rustingale_termstructures::volatility::{BlackConstantVol, ConstantOptionletVolatility};
use rustingale_termstructures::yields::FlatForward;
use rustingale_termstructures::{OptionletVolatilityStructure, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

fn may(day: i32, year: i32) -> Date {
    Date::new(day, Month::May, year).unwrap()
}

fn today() -> Date {
    may(15, 2023)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn act360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn check(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() < tolerance,
        "{what}: calculated {calculated}, expected {expected}"
    );
}

fn flat_curve(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            today(),
            rate,
            act365(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

/// Six-month Euribor at 3%, which fixed today at 3.1%.
fn euribor() -> Arc<IborIndex> {
    let index = Euribor::with_forwarding(months(6), Some(flat_curve(0.03)))
        .unwrap()
        .into_ibor();
    index.add_fixing(today(), 0.031, true).unwrap();
    Arc::new(index)
}

fn schedule(start: Date, end: Date, tenor: Period) -> Schedule {
    Schedule::new(
        start,
        end,
        tenor,
        target(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap()
}

fn ibor_leg() -> IborLeg {
    IborLeg::new(schedule(may(17, 2023), may(17, 2026), months(6)), euribor())
        .with_notional(100.0)
        .with_payment_day_counter(act360())
}

fn optionlet_vol(
    vol: Real,
    vol_type: VolatilityType,
    shift: Real,
) -> Arc<dyn OptionletVolatilityStructure> {
    Arc::new(ConstantOptionletVolatility::new(
        today(),
        target(),
        BusinessDayConvention::Following,
        vol,
        act365(),
        vol_type,
        shift,
    ))
}

fn rates(leg: &Leg) -> Vec<Rate> {
    leg.iter()
        .map(|c| c.as_coupon().unwrap().rate(today()).unwrap())
        .collect()
}

fn check_rates(leg: &Leg, expected: &[Rate], tolerance: Real, what: &str) {
    let calculated = rates(leg);
    assert_eq!(calculated.len(), expected.len());
    for (&calculated, &expected) in calculated.iter().zip(expected) {
        check(calculated, expected, tolerance, what);
    }
}

#[test]
fn stripped_coupons_pay_the_embedded_options() {
    let pricer = || {
        BlackIborCouponPricer::new(Some(optionlet_vol(
            0.25,
            VolatilityType::ShiftedLognormal,
            0.0,
        )))
        .into_arc()
    };
    let cap: &[Rate] = &[
        0.0,
        0.000751574734084357,
        0.00151064043384085,
        0.00214174720746683,
        0.0026877196492866,
        0.00317575979377789,
    ];
    let floor: &[Rate] = &[
        0.0,
        0.000906950546106526,
        0.00164000683539334,
        0.00223272348108115,
        0.00273629943633679,
        0.00318297757050049,
    ];
    // QuantLib has minus these, although all options are long
    let geared_cap: &[Rate] = &[
        0.0,
        0.00331580483661937,
        0.00460872311827076,
        0.00560814213615069,
        0.00644104835379873,
        0.00717241339959646,
    ];
    let geared_floor: &[Rate] = &[
        0.0,
        0.000938971203723773,
        0.00202041220449254,
        0.00294293171316977,
        0.00374925469464451,
        0.00447411521016342,
    ];
    let difference =
        |a: &[Rate], b: &[Rate]| -> Vec<Rate> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
    let collar = difference(floor, cap);
    let geared_collar = difference(geared_floor, geared_cap);

    for (gearing, spread, has_cap, has_floor, expected) in [
        (1.0, 0.001, true, false, cap),
        (1.0, 0.001, false, true, floor),
        (1.0, 0.001, true, true, &collar),
        (-1.5, 0.08, true, false, geared_cap),
        (-1.5, 0.08, false, true, geared_floor),
        (-1.5, 0.08, true, true, &geared_collar),
    ] {
        let plain = ibor_leg().with_gearing(gearing).with_spread(spread);
        let mut optioned = plain.clone();
        if has_cap {
            optioned = optioned.with_cap(0.035);
        }
        if has_floor {
            optioned = optioned.with_floor(0.028);
        }
        let (plain, optioned) = (plain.build().unwrap(), optioned.build().unwrap());
        let stripped = strip_capped_floored_leg(&optioned);
        set_coupon_pricer(&plain, pricer()).unwrap();
        // the stripped coupons share the pricer of the others
        set_coupon_pricer(&stripped, pricer()).unwrap();
        check_rates(&stripped, expected, 1e-14, "stripped");

        // a long floor is what the coupon gains, and a long cap what it loses
        let sign = if has_floor { 1.0 } else { -1.0 };
        for ((a, b), c) in rates(&optioned)
            .iter()
            .zip(rates(&plain))
            .zip(rates(&stripped))
        {
            check(a - b, sign * c, 1e-15, "parity");
        }

        let coupon =
            downcast_cashflow::<StrippedCappedFlooredCoupon>(stripped[3].as_ref()).unwrap();
        assert_eq!(coupon.is_cap(), has_cap);
        assert_eq!(coupon.is_floor(), has_floor);
        assert_eq!(coupon.is_collar(), has_cap && has_floor);
        assert_eq!(coupon.cap(), has_cap.then_some(0.035));
        assert_eq!(coupon.floor(), has_floor.then_some(0.028));
        check(
            coupon.amount(today()).unwrap(),
            100.0 * expected[3] * 182.0 / 360.0,
            1e-12,
            "amount",
        );
    }
}

#[test]
fn stripping_a_leg_keeps_its_other_cash_flows() {
    let mut leg = ibor_leg().with_cap(0.035).build().unwrap();
    leg.push(Arc::new(SimpleCashFlow::new(100.0, may(17, 2026)).unwrap()));
    leg.push(ibor_leg().build().unwrap()[0].clone());
    let stripped = strip_capped_floored_leg(&leg);
    let is_stripped = |c: &Arc<dyn CashFlow>| {
        downcast_cashflow::<StrippedCappedFlooredCoupon>(c.as_ref()).is_some()
    };
    assert_eq!(stripped.len(), 8);
    assert!(stripped[..6].iter().all(is_stripped));
    assert!(!stripped[6..].iter().any(is_stripped));
    // no pricer yet
    assert!(stripped[1].amount(today()).is_err());
}

#[test]
#[expect(clippy::too_many_lines, reason = "a table of cases")]
fn quanto_pricer_matches_quantlib() {
    let fixing = 0.032;
    for (vol, vol_type, shift, plain, floored, in_arrears) in [
        (
            0.25,
            VolatilityType::ShiftedLognormal,
            0.0,
            [
                fixing,
                0.0309923440372842,
                0.031176072516248,
                0.0313544202782731,
                0.0315365922984023,
                0.0317198576237109,
            ],
            [
                fixing,
                0.0318534584322606,
                0.0327104182213302,
                0.0334207316506745,
                0.0340468283834605,
                0.0346181483817474,
            ],
            [
                0.0300064583257148,
                0.0302049513672806,
                0.0303975481745329,
                0.0305978583078193,
                0.0307933043094084,
                0.0309968884889538,
            ],
        ),
        (
            0.008,
            VolatilityType::Normal,
            0.0,
            [
                fixing,
                0.0310050366489661,
                0.0312001954733629,
                0.0313890366489661,
                0.0315805106215693,
                0.031771984594172,
            ],
            [
                fixing,
                0.0320784598219211,
                0.0330476722923509,
                0.0338399035653458,
                0.0345308731630279,
                0.0351562990922178,
            ],
            [
                0.0300211036707058,
                0.0302326704716035,
                0.0304369665861132,
                0.0306474706895011,
                0.0308516780192879,
                0.0310625194409128,
            ],
        ),
        (
            0.2,
            VolatilityType::ShiftedLognormal,
            0.01,
            [
                fixing,
                0.0310045911627739,
                0.0312002666704725,
                0.0313904845625989,
                0.0315842912175173,
                0.0317790278196715,
            ],
            [
                fixing,
                0.0320022539145836,
                0.032938407152357,
                0.0337096382387005,
                0.0343869542107402,
                0.035003690084288,
            ],
            [
                0.0300206618766062,
                0.0302330676645613,
                0.0304393548272102,
                0.0306532052452439,
                0.0308618553520708,
                0.0310786087839135,
            ],
        ),
    ] {
        let pricer = || -> Arc<dyn FloatingRateCouponPricer> {
            BlackIborCouponPricer::new(Some(optionlet_vol(vol, vol_type, shift)))
                .with_quanto_adjustment(
                    Arc::new(BlackConstantVol::new(today(), target(), 0.12, act365())),
                    1.0,
                    quote(0.4),
                )
                .into_arc()
        };
        for (leg, expected, what) in [
            (ibor_leg().with_spread(0.001), plain, "plain"),
            (
                ibor_leg().with_spread(0.001).with_floor(0.028),
                floored,
                "floored",
            ),
            (
                ibor_leg().in_arrears(true).with_fixing_days(2),
                in_arrears,
                "in arrears",
            ),
        ] {
            let leg = leg.build().unwrap();
            set_coupon_pricer(&leg, pricer()).unwrap();
            check_rates(&leg, &expected, 1e-14, what);
        }
    }
}

#[test]
fn proxy_index_adds_its_spread() {
    // QuantLib multiplies by the spread: without any, its rate is zero
    let index = euribor();
    let proxy = |spread| {
        IborIndex::new(
            "Proxy",
            months(6),
            2,
            index.currency().clone(),
            target(),
            BusinessDayConvention::ModifiedFollowing,
            false,
            act360(),
        )
        .with_proxy(Arc::clone(&index), quote(1.1), quote(spread))
    };
    let date = may(15, 2024);
    let fixing = |index: &IborIndex, date| index.fixing(date, today(), false).unwrap();
    check(fixing(&index, date), 0.0298151434185683, 1e-14, "index");
    for spread in [0.0, 0.002] {
        let proxy = proxy(spread);
        check(
            fixing(&proxy, date),
            1.1 * 0.0298151434185683 + spread,
            1e-14,
            "forecast",
        );
        check(
            fixing(&proxy, today()),
            1.1 * 0.031 + spread,
            1e-15,
            "today",
        );
        assert!(proxy.fixing(may(12, 2023), today(), false).is_err());
        assert_eq!(proxy.name(), "Proxy6M Actual/360");
        assert_eq!(
            proxy
                .maturity_date(proxy.value_date(date).unwrap())
                .unwrap(),
            Date::new(18, Month::November, 2024).unwrap()
        );
    }

    // coupons take the rate of the index over their own dates
    let leg = |index| {
        IborLeg::new(schedule(may(17, 2024), may(17, 2026), months(6)), index)
            .with_notional(100.0)
            .build()
            .unwrap()
    };
    let (base, followed) = (leg(Arc::clone(&index)), leg(Arc::new(proxy(0.002))));
    for leg in [&base, &followed] {
        set_coupon_pricer(leg, BlackIborCouponPricer::default().into_arc()).unwrap();
    }
    for (base, followed) in rates(&base).into_iter().zip(rates(&followed)) {
        check(followed, 1.1 * base + 0.002, 1e-15, "coupon");
    }

    // another curve is one for the index that it follows
    let moved = proxy(0.002).clone_with_forwarding(Some(flat_curve(0.05)));
    let expected = index.clone_with_forwarding(Some(flat_curve(0.05)));
    check(
        fixing(&moved, date),
        1.1 * fixing(&expected, date) + 0.002,
        1e-15,
        "other curve",
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "a table of cases")]
fn digital_cms_spread_leg_matches_quantlib() {
    let curve = flat_curve(0.03);
    let swap_index = |years| {
        Arc::new(
            EuriborSwapIsdaFixA::with_curves(
                Period::new(years, TimeUnit::Years),
                Some(Arc::clone(&curve)),
                Some(Arc::clone(&curve)),
            )
            .unwrap()
            .into_swap_index(),
        )
    };
    let index = Arc::new(SwapSpreadIndex::new("s", swap_index(10), swap_index(2)).unwrap());
    let cms_pricer = LinearTsrPricer::new(
        Arc::new(ConstantSwaptionVolatility::new(
            today(),
            target(),
            BusinessDayConvention::Following,
            0.2,
            act365(),
            VolatilityType::ShiftedLognormal,
            0.0,
        )),
        quote(0.01),
        Some(Arc::clone(&curve)),
        LinearTsrSettings::default(),
        None,
    )
    .unwrap();
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(
        LognormalCmsSpreadPricer::new(Arc::new(cms_pricer), quote(0.6), Some(curve))
            .unwrap()
            .with_integration_points(32)
            .unwrap(),
    );
    let leg = || {
        DigitalCmsSpreadLeg::new(
            schedule(
                may(17, 2024),
                may(17, 2028),
                Period::new(1, TimeUnit::Years),
            ),
            Arc::clone(&index),
        )
        .with_notionals([100.0])
        .with_payment_day_counter(act360())
        .with_gearings([2.0])
        .with_spreads([0.005])
    };
    for (leg, expected, what) in [
        (
            leg(),
            [
                0.00531251522899017,
                0.00560423910337773,
                0.00583754203588832,
                0.00614969578371525,
            ],
            "no options",
        ),
        (
            leg().with_call_strikes([0.006]).with_call_payoffs([0.01]),
            [
                0.0100487704743033,
                0.0104832920576668,
                0.0107796926859236,
                0.011148785957572,
            ],
            "cash call",
        ),
        (
            leg()
                .with_call_strikes([0.006])
                .with_call_position(Position::Short),
            [
                -0.00155539046547462,
                -0.00330117835351879,
                -0.00462245581954108,
                -0.00568588947940765,
            ],
            "short asset call",
        ),
        (
            leg()
                .with_put_strikes([0.004, 0.005])
                .with_put_payoffs([0.02])
                .with_naked_option(true),
            [
                0.0090190368419861,
                0.00968932808245761,
                0.00964954557498253,
                0.00958462412102151,
            ],
            "cash put alone",
        ),
        (
            leg()
                .with_call_strikes([0.008])
                .with_call_payoffs([0.01])
                .with_put_strikes([0.003])
                .with_put_payoffs([0.02])
                .with_replication(DigitalReplication::new(ReplicationType::Sub, 1e-3)),
            [
                0.0170350425948275,
                0.0181221992122047,
                0.0186961968323748,
                0.0191814126311968,
            ],
            "both",
        ),
    ] {
        let leg = leg.build().unwrap();
        set_coupon_pricer(&leg, Arc::clone(&pricer)).unwrap();
        check_rates(&leg, &expected, 1e-8, what);
    }
    assert!(leg().with_call_payoffs([0.01]).build().is_err());
    assert!(leg().with_put_strikes([0.01; 5]).build().is_err());
}
