//! The BMA swap, the rate helpers and the quotes that QuantLib's test suite
//! uses with few of their options, with values from QuantLib 1.44.
//! `piecewiseyieldcurve.rs` bootstraps on them.

use std::sync::Arc;

use rustingale_core::{Quote, SimpleQuote};
use rustingale_engines::{
    BMASwapRateHelper, DiscountingSwapEngine, ForwardSwapQuote, FuturesConvAdjustmentQuote,
    FuturesRateHelper, FxSwapRateHelper, FxSwapTenor, SwapRateHelper, SwapRateHelperTerms,
    cpi_bond_helper, fixed_rate_bond_helper,
};
use rustingale_indexes::{
    BMAIndex, CpiInterpolationType, Euribor3M, Euribor6M, EuriborSwapIsdaFixA, Index, UKRPI,
    USDLibor,
};
use rustingale_instruments::{
    BMASwap, BMASwapTerms, BondPriceType, CPIBondTerms, ExCoupon, FixedRateBondTerms, FuturesType,
    InstrumentResults, PricingEngine, SwapType,
};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::inflation::InterpolatedZeroInflationCurve;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NullCalendar, Target, UnitedKingdom, UnitedKingdomMarket,
    UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{
    Asx, BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Imm,
    MakeSchedule, Month, Period, Schedule, TimeUnit,
};

use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};

type Curve = Arc<dyn YieldTermStructure>;

fn date(year: i32, month: i32, day: i32) -> Date {
    Date::from_ymd(year, Month::from_number(month).unwrap(), day).unwrap()
}

fn today() -> Date {
    date(2026, 6, 15)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn thirty360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

fn flat(rate: f64) -> Curve {
    Arc::new(FlatForward::continuous(today(), rate, a365()).unwrap())
}

fn quote(value: f64) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn assert_close(actual: f64, expected: f64) {
    assert!(
        (actual - expected).abs() <= 1.0e-11 * expected.abs().max(1.0),
        "{actual} instead of {expected}"
    );
}

#[test]
fn forward_swap_quote_matches_cpp() {
    let quote_on = |discount: Option<Curve>, spread, forward_start| {
        let index = match discount {
            Some(curve) => {
                EuriborSwapIsdaFixA::with_curves(years(5), Some(flat(0.03)), Some(curve))
            }
            None => EuriborSwapIsdaFixA::with_forwarding(years(5), Some(flat(0.03))),
        }
        .unwrap()
        .into_swap_index();
        ForwardSwapQuote::new(Arc::new(index), spread, forward_start, today()).unwrap()
    };
    let swap = quote_on(Some(flat(0.02)), Some(quote(0.001)), years(1));
    assert!(swap.is_valid());
    assert_close(swap.value().unwrap(), 0.031_431_849_960_717_163);
    assert_eq!(swap.value_date(), date(2026, 6, 17));
    assert_eq!(swap.start_date(), date(2027, 6, 17));
    assert_eq!(swap.fixing_date(), date(2027, 6, 15));
    assert_close(
        quote_on(None, None, months(18)).value().unwrap(),
        0.030_488_445_068_373_886,
    );

    let empty: Arc<dyn Quote> = Arc::new(SimpleQuote::empty());
    assert!(!quote_on(None, Some(empty), months(18)).is_valid());
    let no_curve = Arc::new(
        EuriborSwapIsdaFixA::new(years(5))
            .unwrap()
            .into_swap_index(),
    );
    let unpriced = ForwardSwapQuote::new(no_curve, None, months(6), today()).unwrap();
    assert!(!unpriced.is_valid());
}

#[test]
fn futures_helpers_match_cpp() {
    let index = USDLibor::new(months(3)).unwrap().into_ibor();
    let adjustment = FuturesConvAdjustmentQuote::from_imm_code(
        &index,
        "H8",
        quote(96.2),
        quote(0.012),
        quote(0.03),
        today(),
    )
    .unwrap();
    let start = date(2028, 3, 15);
    assert_eq!(adjustment.imm_date(), start);
    assert_close(adjustment.value().unwrap(), 0.000_278_467_289_666_928_48);

    let curve = flat(0.04);
    let helper = FuturesRateHelper::from_index(
        quote(96.2),
        start,
        &index,
        Some(Arc::new(adjustment)),
        FuturesType::Imm,
    )
    .unwrap();
    assert_close(
        helper.implied_quote(&*curve).unwrap(),
        96.006_992_624_896_57,
    );
    assert_eq!(helper.maturity_date(), date(2028, 6, 15));

    // without an end date, the rate ends on the next quarter's date
    let next = |start, day_counter: &DayCounter, futures_type| {
        FuturesRateHelper::from_dates(quote(96.2), start, None, day_counter, None, futures_type)
    };
    let imm = next(start, &a360(), FuturesType::Imm).unwrap();
    assert_close(imm.implied_quote(&*curve).unwrap(), 96.033_533_262_368_24);
    assert_eq!(imm.maturity_date(), Imm::date("M8", today()).unwrap());
    let asx_start = Asx::next_date(today(), false).unwrap();
    let asx = next(asx_start, &a365(), FuturesType::Asx).unwrap();
    assert_close(asx.implied_quote(&*curve).unwrap(), 95.979_988_327_019_58);
    assert_eq!(asx.maturity_date(), date(2026, 10, 9));

    // a custom contract needs an end date
    assert!(next(start, &a360(), FuturesType::Custom).is_err());
    assert!(next(start, &a360(), FuturesType::Asx).is_err());
    assert!(next(asx_start, &a360(), FuturesType::Imm).is_err());
}

#[test]
fn bma_swap_matches_cpp() {
    let nyse = Calendar::new(UnitedStates::new(UnitedStatesMarket::NYSE));
    let bma = Arc::new(BMAIndex::new(Some(flat(0.02))));
    let libor = Arc::new(
        USDLibor::with_forwarding(months(3), Some(flat(0.03)))
            .unwrap()
            .into_ibor(),
    );
    bma.add_fixing(date(2026, 6, 3), 0.0205, false).unwrap();
    bma.add_fixing(date(2026, 6, 10), 0.021, false).unwrap();
    libor.add_fixing(today(), 0.031, false).unwrap();

    let start = date(2026, 6, 17);
    let schedule = |tenor, calendar, convention| {
        MakeSchedule::new()
            .from(start)
            .to(date(2029, 6, 17))
            .with_tenor(tenor)
            .with_calendar(calendar)
            .with_convention(convention)
            .backwards()
            .build()
            .unwrap()
    };
    let engine = DiscountingSwapEngine::new(flat(0.04), today());
    for (swap_type, sign) in [(SwapType::Payer, 1.0), (SwapType::Receiver, -1.0)] {
        let swap = BMASwap::new(BMASwapTerms {
            swap_type,
            nominal: 1_000_000.0,
            libor_schedule: schedule(months(3), libor.fixing_calendar(), ModifiedFollowing),
            libor_fraction: 0.7,
            libor_spread: 0.001,
            libor_index: Arc::clone(&libor),
            libor_day_count: a360(),
            bma_schedule: schedule(months(6), bma.fixing_calendar(), Following),
            bma_index: Arc::clone(&bma),
            bma_day_count: DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        })
        .unwrap();
        let results = engine.calculate(&swap).unwrap();
        assert_close(results.npv(), sign * 6_394.868_608_107_499);
        assert_close(results.leg_npv(0).unwrap(), sign * 62_467.411_158_759_6);
        assert_close(results.leg_npv(1).unwrap(), sign * -56_072.542_550_652_1);
        assert_close(results.leg_bps(0).unwrap(), sign * 285.619_369_253_826_33);
        assert_close(results.leg_bps(1).unwrap(), sign * -280.045_611_684_014_83);
        assert_close(
            swap.fair_libor_fraction(&results).unwrap(),
            0.624_906_616_305_701_1,
        );
        assert_close(
            swap.fair_libor_spread(&results).unwrap(),
            -0.001_238_947_808_341_548_4,
        );
    }

    let helper = BMASwapRateHelper::new(
        quote(0.7),
        years(5),
        2,
        &nyse,
        months(3),
        Following,
        a360(),
        bma,
        libor,
        today(),
    )
    .unwrap();
    assert_close(
        helper.implied_quote(&*flat(0.02)).unwrap(),
        0.672_326_662_367_674_35,
    );
    assert_eq!(helper.earliest_date(), start);
    let last = date(2031, 6, 20);
    assert_eq!(helper.latest_date(), last);
    assert_eq!(helper.pillar_date(), last);
    assert_eq!(helper.maturity_date(), last);
}

/// Earliest, maturity, latest relevant and pillar dates.
fn dates(helper: &SwapRateHelper) -> [Date; 4] {
    [
        helper.earliest_date(),
        helper.maturity_date(),
        helper.latest_relevant_date(),
        helper.pillar_date(),
    ]
}

#[test]
fn swap_helpers_match_cpp() {
    let curve = flat(0.03);
    let euribor6m = || Arc::new(Euribor6M::new().into_ibor());
    let plain = || {
        SwapRateHelperTerms::tenor(
            years(7),
            target(),
            Frequency::Annual,
            ModifiedFollowing,
            thirty360(),
        )
    };
    let helper = |terms| SwapRateHelper::new(quote(0.03), euribor6m(), terms, today()).unwrap();

    let spot_start = helper(plain());
    assert_close(
        spot_start.implied_quote(&*curve).unwrap(),
        0.030_478_737_191_195_968,
    );
    let (start, end) = (date(2026, 6, 17), date(2033, 6, 17));
    assert_eq!(dates(&spot_start), [start, end, end, end]);

    let every_option = helper(
        SwapRateHelperTerms {
            fixed_frequency: Frequency::Semiannual,
            fixed_day_count: a365(),
            spread: Some(quote(0.002)),
            discount_curve: Some(flat(0.02)),
            pillar: PillarChoice::MaturityDate,
            end_of_month: true,
            use_indexed_coupons: Some(true),
            floating_convention: Some(Following),
            ..plain()
        }
        .with_forward_start(months(6))
        .with_settlement_days(3),
    );
    assert_close(
        every_option.implied_quote(&*curve).unwrap(),
        0.032_254_446_630_506_986,
    );
    let end = date(2033, 12, 19);
    assert_eq!(
        dates(&every_option),
        [date(2026, 12, 18), end, date(2033, 12, 20), end]
    );

    let custom = |pillar| SwapRateHelperTerms {
        pillar: PillarChoice::CustomDate,
        custom_pillar_date: pillar,
        ..plain()
    };
    let pillar = date(2033, 6, 1);
    assert_eq!(helper(custom(Some(pillar))).pillar_date(), pillar);
    for pillar in [None, Some(date(2026, 6, 16)), Some(date(2033, 6, 18))] {
        let outside = SwapRateHelper::new(quote(0.03), euribor6m(), custom(pillar), today());
        assert!(outside.is_err(), "{pillar:?}");
    }
}

#[test]
fn swap_helpers_between_dates_and_on_indexes_match_cpp() {
    let curve = flat(0.03);
    let between = |frequency| {
        let terms = SwapRateHelperTerms {
            spread: Some(quote(-0.001)),
            discount_curve: Some(flat(0.04)),
            ..SwapRateHelperTerms::dates(
                date(2026, 7, 1),
                date(2030, 1, 3),
                target(),
                frequency,
                Unadjusted,
                a360(),
            )
        };
        SwapRateHelper::new(
            quote(0.03),
            Arc::new(Euribor6M::new().into_ibor()),
            terms,
            today(),
        )
    };
    let dated = between(Frequency::Quarterly).unwrap();
    assert_close(
        dated.implied_quote(&*curve).unwrap(),
        0.028_669_912_794_421_493,
    );
    let end = date(2030, 1, 3);
    assert_eq!(dates(&dated), [date(2026, 7, 1), end, end, end]);
    assert!(between(Frequency::Once).is_err());

    let index = EuriborSwapIsdaFixA::with_forwarding(years(5), Some(flat(0.03)))
        .unwrap()
        .into_swap_index();
    let from_index = SwapRateHelper::from_swap_index(quote(0.03), &index, today()).unwrap();
    assert_close(
        from_index.implied_quote(&*curve).unwrap(),
        0.030_471_979_538_127_143,
    );
    assert_eq!(from_index.maturity_date(), date(2031, 6, 17));

    let once = SwapRateHelperTerms::tenor(
        months(9),
        target(),
        Frequency::Once,
        ModifiedFollowing,
        a360(),
    );
    let single_payment = SwapRateHelper::new(
        quote(0.03),
        Arc::new(Euribor3M::new().into_ibor()),
        once,
        today(),
    )
    .unwrap();
    assert_eq!(single_payment.swap().fixed_leg().len(), 1);
    assert_close(
        single_payment.implied_quote(&*curve).unwrap(),
        0.029_923_502_722_311_49,
    );
}

#[test]
fn fx_swap_helpers_match_cpp() {
    let curve = flat(0.03);
    let trade_date = date(2026, 7, 1);
    let europe: Calendar = JointCalendar::new(
        vec![
            target(),
            Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement)),
        ],
        JointCalendarRule::JoinHolidays,
    )
    .into();
    let half_year = FxSwapTenor {
        tenor: months(6),
        fixing_days: 2,
        calendar: europe,
        convention: ModifiedFollowing,
        end_of_month: true,
        trading_calendar: None,
    };
    let through_new_york = FxSwapTenor {
        trading_calendar: Some(Calendar::new(UnitedStates::new(
            UnitedStatesMarket::Settlement,
        ))),
        ..half_year.clone()
    };
    let overnight = FxSwapTenor {
        tenor: Period::new(1, TimeUnit::Days),
        fixing_days: 0,
        convention: Following,
        end_of_month: false,
        ..through_new_york.clone()
    };
    let helper = |tenor, base_is_collateral| {
        FxSwapRateHelper::new(
            quote(0.01),
            quote(0.86),
            tenor,
            base_is_collateral,
            flat(0.04),
            trade_date,
        )
        .unwrap()
    };
    let dated = FxSwapRateHelper::from_dates(
        quote(0.01),
        quote(0.86),
        date(2026, 7, 7),
        date(2027, 3, 8),
        false,
        flat(0.04),
    );
    for (helper, points, start, end) in [
        (
            helper(&half_year, true),
            -0.004_347_876_211_252_852_5,
            date(2026, 7, 3),
            date(2027, 1, 4),
        ),
        (
            helper(&through_new_york, false),
            0.004_346_288_289_550_339_7,
            date(2026, 7, 6),
            date(2027, 1, 6),
        ),
        (
            helper(&overnight, false),
            2.356_196_660_072_473_7e-5,
            trade_date,
            date(2026, 7, 2),
        ),
        (
            dated,
            0.005_768_299_959_679_202,
            date(2026, 7, 7),
            date(2027, 3, 8),
        ),
    ] {
        assert_close(helper.implied_quote(&*curve).unwrap(), points);
        assert_eq!(helper.earliest_date(), start);
        assert_eq!(helper.latest_date(), end);
        assert_eq!(helper.pillar_date(), end);
    }
}

#[test]
fn bond_helpers_match_cpp() {
    let curve = flat(0.03);
    let schedule = Schedule::new(
        date(2024, 1, 15),
        date(2031, 1, 15),
        months(6),
        target(),
        Unadjusted,
        Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    let terms = FixedRateBondTerms::new(3, 100.0, schedule.clone(), vec![0.04], thirty360());
    let next_coupon = date(2026, 7, 15);
    let check = |helper: &dyn BootstrapHelper<dyn YieldTermStructure>, price| {
        assert_close(helper.implied_quote(&*curve).unwrap(), price);
        assert_eq!(helper.earliest_date(), next_coupon);
        assert_eq!(helper.latest_date(), date(2031, 1, 15));
    };

    let clean =
        fixed_rate_bond_helper(quote(100.0), terms.clone(), BondPriceType::Clean, today()).unwrap();
    check(&clean, 104.127_625_228_346_12);

    let redeemed_above_par = FixedRateBondTerms {
        redemption: 101.0,
        issue_date: Some(date(2024, 1, 15)),
        ..terms.clone()
    };
    let dirty = fixed_rate_bond_helper(
        quote(100.0),
        redeemed_above_par,
        BondPriceType::Dirty,
        today(),
    )
    .unwrap();
    check(&dirty, 106.699_225_244_363_9);

    // settling without the next coupon
    let ex_coupon = FixedRateBondTerms {
        settlement_days: 1,
        ex_coupon: Some(
            ExCoupon::new(Period::new(10, TimeUnit::Days))
                .with_calendar(Calendar::new(NullCalendar::new())),
        ),
        ..terms
    };
    let ex = fixed_rate_bond_helper(
        quote(100.0),
        ex_coupon,
        BondPriceType::Clean,
        date(2026, 7, 6),
    )
    .unwrap();
    check(&ex, 104.083_222_921_826_48);

    let inflation = InterpolatedZeroInflationCurve::new(
        today(),
        vec![date(2026, 4, 1), date(2036, 4, 1)],
        vec![0.025, 0.03],
        Frequency::Monthly,
        a365(),
        None,
    )
    .unwrap();
    let rpi = UKRPI::new(Some(Arc::new(inflation))).into_zero_inflation();
    let (mut month, mut level) = (date(2023, 6, 1), 300.0);
    while month <= date(2026, 4, 1) {
        rpi.add_fixing(month, level, false).unwrap();
        month += months(1);
        level += 1.0;
    }
    let linker = cpi_bond_helper(
        quote(100.0),
        CPIBondTerms::new(
            3,
            100.0,
            Some(302.0),
            months(3),
            Arc::new(rpi),
            CpiInterpolationType::Linear,
            schedule,
            vec![0.01],
            a365(),
        ),
        BondPriceType::Clean,
        today(),
    )
    .unwrap();
    check(&linker, 113.939_487_665_619_23);
}
