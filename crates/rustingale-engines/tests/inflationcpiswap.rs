//! Port of QuantLib `test-suite/inflationcpiswap.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{CPICoupon, InflationCoupon};
use rustingale_core::{Quote, Real, SimpleQuote};
use rustingale_engines::{
    DiscountingBondEngine, DiscountingSwapEngine, ZeroCouponInflationSwapHelper,
};
use rustingale_indexes::{
    Cpi, CpiInterpolationType, GBPLibor, IborIndex, Index, InflationIndex, UKRPI,
    ZeroInflationIndex,
};
use rustingale_instruments::{
    CPIBond, CPIBondTerms, CPISwap, CPISwapTerms, Instrument, PricingEngine, SwapType,
    ZeroCouponInflationSwap, ZeroCouponInflationSwapTerms,
};
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::{
    PiecewiseZeroInflationCurve, YieldTermStructure, ZeroCurve, ZeroInflationTermStructure,
};
use rustingale_time::calendars::united_kingdom::UnitedKingdom;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};
use CpiInterpolationType::Flat;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn uk() -> Calendar {
    Calendar::new(UnitedKingdom::default())
}

fn act_act() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

struct CommonVars {
    evaluation_date: Date,
    ii: Arc<ZeroInflationIndex>,
    nominal_ts: Arc<dyn YieldTermStructure>,
}

/// UK RPI fixings from July 2007, monthly.
const FIX_DATA: [Real; 27] = [
    206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8, 216.5,
    217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4, 213.4, 213.4,
    214.4,
];

/// Nominal zero rates, in percent.
const NOMINAL_DATA: [(i32, Month, i32, Real); 29] = [
    (26, Month::November, 2009, 0.475),
    (2, Month::December, 2009, 0.47498),
    (29, Month::December, 2009, 0.49988),
    (25, Month::February, 2010, 0.59955),
    (18, Month::March, 2010, 0.65361),
    (25, Month::May, 2010, 0.82830),
    (16, Month::September, 2010, 0.78960),
    (16, Month::December, 2010, 0.93762),
    (17, Month::March, 2011, 1.12037),
    (16, Month::June, 2011, 1.31308),
    (22, Month::September, 2011, 1.52011),
    (25, Month::November, 2011, 1.78399),
    (26, Month::November, 2012, 2.41170),
    (25, Month::November, 2013, 2.83935),
    (25, Month::November, 2014, 3.12888),
    (25, Month::November, 2015, 3.34298),
    (25, Month::November, 2016, 3.50632),
    (27, Month::November, 2017, 3.63666),
    (26, Month::November, 2018, 3.74723),
    (25, Month::November, 2019, 3.83988),
    (25, Month::November, 2021, 4.00508),
    (25, Month::November, 2024, 4.16042),
    (26, Month::November, 2029, 4.15577),
    (27, Month::November, 2034, 4.04933),
    (25, Month::November, 2039, 3.95217),
    (25, Month::November, 2049, 3.80932),
    (25, Month::November, 2059, 3.80849),
    (25, Month::November, 2069, 3.72677),
    (27, Month::November, 2079, 3.63082),
];

/// Zero-coupon swap quotes, in percent.
const ZCIIS_DATA: [(i32, Month, i32, Real); 17] = [
    (25, Month::November, 2010, 3.0495),
    (25, Month::November, 2011, 2.93),
    (26, Month::November, 2012, 2.9795),
    (25, Month::November, 2013, 3.029),
    (25, Month::November, 2014, 3.1425),
    (25, Month::November, 2015, 3.211),
    (25, Month::November, 2016, 3.2675),
    (25, Month::November, 2017, 3.3625),
    (25, Month::November, 2018, 3.405),
    (25, Month::November, 2019, 3.48),
    (25, Month::November, 2021, 3.576),
    (25, Month::November, 2024, 3.649),
    (26, Month::November, 2029, 3.751),
    (27, Month::November, 2034, 3.77225),
    (25, Month::November, 2039, 3.77),
    (25, Month::November, 2049, 3.734),
    (25, Month::November, 2059, 3.714),
];

impl CommonVars {
    fn new() -> Self {
        let evaluation_date = uk().adjust(date(25, Month::November, 2009), ModifiedFollowing);
        let rpi_schedule = MakeSchedule::new()
            .from(date(1, Month::July, 2007))
            .to(date(1, Month::September, 2009))
            .with_frequency(Frequency::Monthly)
            .unwrap()
            .build()
            .unwrap();
        let rpi = Arc::new(UKRPI::default().into_zero_inflation());
        for (d, &f) in rpi_schedule.dates().iter().zip(&FIX_DATA) {
            rpi.add_fixing(*d, f, true).unwrap();
        }
        let (dates, rates): (Vec<Date>, Vec<Real>) = NOMINAL_DATA
            .iter()
            .map(|&(d, m, y, r)| (date(d, m, y), r / 100.0))
            .unzip();
        let nominal_ts: Arc<dyn YieldTermStructure> =
            Arc::new(ZeroCurve::new(dates, rates, act_act()).unwrap());

        let helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> = ZCIIS_DATA
            .iter()
            .map(|&(d, m, y, rate)| {
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(rate / 100.0));
                Arc::new(
                    ZeroCouponInflationSwapHelper::new(
                        quote,
                        months(2),
                        None,
                        date(d, m, y),
                        uk(),
                        ModifiedFollowing,
                        act_act(),
                        Arc::clone(&rpi),
                        Flat,
                        PillarChoice::LastRelevantDate,
                        None,
                        evaluation_date,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
            })
            .collect();
        let cpi_ts: Arc<dyn ZeroInflationTermStructure> = Arc::new(
            PiecewiseZeroInflationCurve::new(
                evaluation_date,
                rpi.last_fixing_date().unwrap(),
                rpi.frequency(),
                act_act(),
                helpers,
                None,
                Linear,
            )
            .unwrap(),
        );
        let ii = Arc::new(rpi.clone_with_ts(Some(cpi_ts)));
        Self {
            evaluation_date,
            ii,
            nominal_ts,
        }
    }
}

const NOMINAL: Real = 1_000_000.0;
const BASE_CPI: Real = 206.1;
const FIXED_RATE: Real = 0.1;

fn semiannual(convention: BusinessDayConvention) -> Schedule {
    MakeSchedule::new()
        .from(date(2, Month::October, 2007))
        .to(date(2, Month::October, 2052))
        .with_tenor(months(6))
        .with_calendar(uk())
        .with_convention(convention)
        .backwards()
        .build()
        .unwrap()
}

/// The swap of the `consistency` and `cpibondconsistency` cases, with
/// C++'s past Libor and CPI fixings.
fn semiannual_swap(common: &CommonVars, subtract_inflation_nominal: bool) -> CPISwap {
    let float_index: Arc<IborIndex> = Arc::new(
        GBPLibor::with_forwarding(months(6), Some(Arc::clone(&common.nominal_ts)))
            .unwrap()
            .into_ibor(),
    );
    let float_schedule = semiannual(ModifiedFollowing);
    let swap = CPISwap::new(CPISwapTerms {
        swap_type: SwapType::Payer,
        nominal: NOMINAL,
        subtract_inflation_nominal,
        spread: 0.0,
        float_day_count: a365(),
        float_schedule: float_schedule.clone(),
        float_payment_roll: ModifiedFollowing,
        fixing_days: 0,
        float_index: Some(Arc::clone(&float_index)),
        fixed_rate: FIXED_RATE,
        base_cpi: Some(BASE_CPI),
        fixed_day_count: a365(),
        fixed_schedule: semiannual(Unadjusted),
        fixed_payment_roll: ModifiedFollowing,
        observation_lag: months(3),
        fixed_index: Arc::clone(&common.ii),
        observation_interpolation: Flat,
        inflation_nominal: None,
    })
    .unwrap();
    let float_fix = [0.06255, 0.05975, 0.0637, 0.018425, 0.0073438];
    let cpi_fix = [211.4, 217.2, 211.4, 213.4];
    let limit = common
        .evaluation_date
        .checked_sub_period(months(1))
        .unwrap();
    for (i, &d) in float_schedule.dates().iter().enumerate() {
        if d < common.evaluation_date {
            float_index.add_fixing(d, float_fix[i], true).unwrap();
        }
        if let Some(coupon) = swap.cpi_leg()[i].as_any().downcast_ref::<CPICoupon>() {
            let fixing_date = coupon.fixing_date().unwrap();
            if fixing_date < limit {
                common.ii.add_fixing(fixing_date, cpi_fix[i], true).unwrap();
            }
        }
    }
    swap
}

/// C++ `consistency`: the CPI leg is its discounted flows, each coupon is
/// the real rate on the index ratio, and the swap's value is C++'s stored
/// one; legs, BPS and fair rates against QuantLib's.
#[test]
fn test_consistency() {
    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let swap = semiannual_swap(&common, true);
    let engine = DiscountingSwapEngine::new(Arc::clone(&common.nominal_ts), eval);
    let results = engine.calculate(&swap).unwrap();

    let mut inflation_leg_npv = 0.0;
    for cf in swap.cpi_leg() {
        if cf.date() > eval {
            inflation_leg_npv +=
                cf.amount(eval).unwrap() * common.nominal_ts.discount(cf.date(), false).unwrap();
        }
        if let Some(coupon) = cf.as_any().downcast_ref::<CPICoupon>() {
            let expected = FIXED_RATE * coupon.index_fixing(eval).unwrap() / BASE_CPI;
            let rate = rustingale_cashflows::Coupon::rate(coupon, eval).unwrap();
            assert!(
                (rate - expected).abs() < 1e-8,
                "coupon on {}: {rate} vs {expected}",
                cf.date()
            );
        }
    }
    let leg0 = CPISwap::fixed_leg_npv(&results).unwrap();
    assert!(
        (inflation_leg_npv - leg0).abs() < 1e-5,
        "{inflation_leg_npv} vs {leg0}"
    );
    assert!(
        (1.0 - results.value / 4191797.54).abs() < 1e-5,
        "NPV {}",
        results.value
    );

    // QuantLib's values
    for (what, c, q) in [
        ("NPV", results.value, 4191797.542881852),
        ("CPI leg", leg0, 4997512.0363210756),
        (
            "float leg",
            CPISwap::float_leg_npv(&results).unwrap(),
            -805714.49343922373,
        ),
        ("CPI leg BPS", results.leg_bps[0], 2078.3754071896997),
        ("float leg BPS", results.leg_bps[1], -2078.5036094542716),
        (
            "fair rate",
            swap.fair_rate(&results).unwrap(),
            -0.10168625592764502,
        ),
        (
            "fair spread",
            swap.fair_spread(&results).unwrap(),
            0.20167381590366559,
        ),
    ] {
        assert!(
            (c - q).abs() <= 1e-9 * q.abs().max(1.0),
            "{what}: {c}, QuantLib {q}"
        );
    }
}

/// C++ `zciisconsistency`: a zero-coupon inflation swap and the CPI swap
/// replicating it both reprice to zero, leg for leg.
#[test]
fn test_zciis_consistency() {
    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let end_date = date(25, Month::November, 2059);
    let quote = 0.03714;
    let engine = DiscountingSwapEngine::new(Arc::clone(&common.nominal_ts), eval);
    let zciis = ZeroCouponInflationSwap::new(ZeroCouponInflationSwapTerms::new(
        SwapType::Payer,
        NOMINAL,
        eval,
        end_date,
        uk(),
        ModifiedFollowing,
        act_act(),
        quote,
        Arc::clone(&common.ii),
        months(2),
        Flat,
    ))
    .unwrap();
    let z = engine.calculate(&zciis).unwrap();
    assert!(z.value.abs() < 1e-3, "ZCIIS NPV {}", z.value);

    let one_date = Schedule::from_dates(
        vec![end_date],
        uk(),
        ModifiedFollowing,
        None,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();
    let base_cpi = Cpi::lagged_fixing(&common.ii, eval, eval, months(2), Flat).unwrap();
    assert!((base_cpi - 214.4).abs() < 1e-12, "base CPI {base_cpi}");
    let cpi_swap = CPISwap::new(CPISwapTerms {
        swap_type: SwapType::Payer,
        nominal: NOMINAL * (1.0 + quote).powi(50),
        subtract_inflation_nominal: true,
        spread: 0.0,
        float_day_count: a365(),
        float_schedule: one_date.clone(),
        float_payment_roll: ModifiedFollowing,
        fixing_days: 0,
        float_index: None,
        fixed_rate: 0.0,
        base_cpi: Some(base_cpi),
        fixed_day_count: a365(),
        fixed_schedule: one_date,
        fixed_payment_roll: ModifiedFollowing,
        observation_lag: months(2),
        fixed_index: Arc::clone(&common.ii),
        observation_interpolation: Flat,
        inflation_nominal: Some(NOMINAL),
    })
    .unwrap();
    let c = engine.calculate(&cpi_swap).unwrap();
    assert!(c.value.abs() < 1e-3, "CPI swap NPV {}", c.value);
    for i in 0..2 {
        assert!(
            (c.leg_npv[i] - z.leg_npv[i]).abs() < 1e-3,
            "leg {i}: {} vs {}",
            c.leg_npv[i],
            z.leg_npv[i]
        );
    }
    // QuantLib's leg values
    assert!(
        (c.leg_npv[0] - 773432.71759489377).abs() < 1e-6,
        "{}",
        c.leg_npv[0]
    );
    assert!(
        (z.leg_npv[0] - 773432.71759489377).abs() < 1e-6,
        "{}",
        z.leg_npv[0]
    );
}

/// C++ `cpibondconsistency`: a CPI bond is worth the CPI leg of the
/// equivalent swap paying the inflated notional.
#[test]
fn test_cpi_bond_consistency() {
    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let swap = semiannual_swap(&common, false);
    let results = DiscountingSwapEngine::new(Arc::clone(&common.nominal_ts), eval)
        .calculate(&swap)
        .unwrap();
    let bond = CPIBond::new(CPIBondTerms::new(
        1,
        NOMINAL,
        Some(BASE_CPI),
        months(3),
        Arc::clone(&common.ii),
        Flat,
        semiannual(Unadjusted),
        vec![FIXED_RATE],
        a365(),
    ))
    .unwrap();
    let bond_npv = DiscountingBondEngine::new(Arc::clone(&common.nominal_ts), eval)
        .calculate(&bond)
        .unwrap()
        .value;
    let leg0 = CPISwap::fixed_leg_npv(&results).unwrap();
    assert!(
        (bond_npv - leg0).abs() < 1e-5,
        "bond {bond_npv} vs swap leg {leg0}"
    );
    // QuantLib's values
    assert!(
        (bond_npv - 5193012.5995778181).abs() < 1e-6,
        "bond {bond_npv}"
    );
    assert!(
        (results.value - 4191797.5428818511).abs() < 1e-6,
        "NPV {}",
        results.value
    );
}

/// A one-date CPI swap on a nominal of `nominal` (the next two C++ cases).
fn one_date_swap(common: &CommonVars, nominal: Real) -> CPISwap {
    let eval = common.evaluation_date;
    let one_date = Schedule::from_dates(
        vec![date(25, Month::November, 2059)],
        uk(),
        ModifiedFollowing,
        None,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();
    let base_cpi = Cpi::lagged_fixing(&common.ii, eval, eval, months(2), Flat).unwrap();
    CPISwap::new(CPISwapTerms {
        swap_type: SwapType::Payer,
        nominal,
        subtract_inflation_nominal: true,
        spread: 0.0,
        float_day_count: a365(),
        float_schedule: one_date.clone(),
        float_payment_roll: ModifiedFollowing,
        fixing_days: 0,
        float_index: None,
        fixed_rate: 0.1,
        base_cpi: Some(base_cpi),
        fixed_day_count: a365(),
        fixed_schedule: one_date,
        fixed_payment_roll: ModifiedFollowing,
        observation_lag: months(2),
        fixed_index: Arc::clone(&common.ii),
        observation_interpolation: Flat,
        inflation_nominal: None,
    })
    .unwrap()
}

/// C++ `testZeroBpsFairRateAndSpread`.
#[test]
fn test_zero_bps_fair_rate_and_spread() {
    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let swap = one_date_swap(&common, 0.0);
    let results = DiscountingSwapEngine::new(Arc::clone(&common.nominal_ts), eval)
        .calculate(&swap)
        .unwrap();
    assert!(!swap.is_expired(eval).unwrap());
    assert_eq!(results.leg_bps[0], 0.0);
    assert_eq!(results.leg_bps[1], 0.0);
    assert!(
        swap.fair_rate(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
    assert!(
        swap.fair_spread(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
}

/// C++ `testExpiredSwapFairRateAndSpread`.
#[test]
fn test_expired_swap_fair_rate_and_spread() {
    let common = CommonVars::new();
    let swap = one_date_swap(&common, NOMINAL);
    let later = date(25, Month::November, 2060);
    assert!(swap.is_expired(later).unwrap());
    let results = DiscountingSwapEngine::new(Arc::clone(&common.nominal_ts), later)
        .calculate(&swap)
        .unwrap();
    assert!(
        swap.fair_rate(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
    assert!(
        swap.fair_spread(&results)
            .unwrap_err()
            .to_string()
            .contains("result not available")
    );
}

/// The swap's checks (Rust-only).
#[test]
fn test_errors() {
    let common = CommonVars::new();
    let mut terms = one_date_swap(&common, NOMINAL).terms().clone();
    terms.float_schedule = semiannual(ModifiedFollowing);
    let error = CPISwap::new(terms).unwrap_err().to_string();
    assert!(error.contains("no floating index given"), "{error}");
}

/// A CPI leg's coupons and notional flow, and the CPI coupon pricer on
/// them (Rust-only).
#[test]
fn test_cpi_leg_and_pricer() {
    use rustingale_cashflows::{
        CPICashFlow, CPICouponPricer, CPILeg, CashFlow, Coupon, InflationCouponPricer,
    };
    use rustingale_time::calendars::NullCalendar;

    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let schedule = MakeSchedule::new()
        .from(date(2, Month::October, 2010))
        .to(date(2, Month::October, 2015))
        .with_tenor(months(6))
        .with_calendar(uk())
        .with_convention(Unadjusted)
        .build()
        .unwrap();
    let base_date = date(1, Month::July, 2009);
    let leg = CPILeg::new(schedule, Arc::clone(&common.ii), None, months(3))
        .with_notional(NOMINAL)
        .with_fixed_rate(0.01)
        .with_payment_adjustment(Unadjusted)
        .with_observation_interpolation(CpiInterpolationType::Linear)
        .with_subtract_inflation_nominal(false)
        .with_base_date(base_date)
        .with_ex_coupon_period(
            Period::new(7, TimeUnit::Days),
            Calendar::new(NullCalendar::new()),
            Unadjusted,
            false,
        )
        .build()
        .unwrap();
    assert_eq!(leg.len(), 11);
    let pricer = CPICouponPricer::new(None, Some(Arc::clone(&common.nominal_ts)));
    assert!(pricer.nominal_term_structure().is_some());
    assert!(pricer.caplet_volatility().is_none());
    for cf in &leg[..10] {
        let coupon = cf.as_any().downcast_ref::<CPICoupon>().unwrap();
        assert!(cf.as_inflation_coupon().is_some());
        assert_eq!(coupon.base_cpi(), None);
        assert_eq!(coupon.base_date(), Some(base_date));
        assert_eq!(
            coupon.observation_interpolation(),
            CpiInterpolationType::Linear
        );
        assert_eq!(coupon.observation_lag(), months(3));
        assert_eq!(coupon.fixing_days(), 0);
        let payment = coupon.date();
        assert_eq!(cf.ex_coupon_date(), Some(payment - 7));

        // accrued: nothing at the start or after payment; in the
        // ex-coupon period it counts down to nothing at payment, as C++'s
        // accrued period does
        assert_eq!(
            coupon
                .accrued_amount(coupon.accrual_start_date(), eval)
                .unwrap(),
            0.0
        );
        assert_eq!(coupon.accrued_amount(payment + 1, eval).unwrap(), 0.0);
        assert_eq!(coupon.accrued_amount(payment, eval).unwrap(), 0.0);
        assert!(coupon.accrued_amount(payment - 3, eval).unwrap() < 0.0);
        assert!(coupon.accrued_amount(payment - 10, eval).unwrap() > 0.0);

        // the pricer discounts the swaplet on the nominal curve
        let rate = pricer.swaplet_rate(coupon, eval).unwrap();
        let price = pricer.swaplet_price(coupon, eval).unwrap();
        let expected =
            rate * coupon.accrual_period() * common.nominal_ts.discount(payment, false).unwrap();
        assert!((price - expected).abs() <= 1e-15, "{price} vs {expected}");
        assert!(pricer.check_coupon(coupon).is_ok());
        assert!(pricer.caplet_price(coupon, 0.02, eval).is_err());
        assert!(pricer.caplet_rate(coupon, 0.02, eval).is_err());
        assert!(pricer.floorlet_price(coupon, 0.0, eval).is_err());
        assert!(pricer.floorlet_rate(coupon, 0.0, eval).is_err());
    }
    let notional = leg[10].as_any().downcast_ref::<CPICashFlow>().unwrap();
    assert_eq!(notional.notional(), NOMINAL);
    assert_eq!(notional.interpolation(), CpiInterpolationType::Linear);
    assert!(!notional.growth_only());
}

/// The CPI coupon pricer without a nominal curve, with a volatility
/// surface, and on a coupon of another kind (Rust-only).
#[test]
fn test_cpi_coupon_pricer() {
    use rustingale_cashflows::{
        CPICouponPricer, CPILeg, InflationCouponPricer, YoYInflationCoupon,
    };
    use rustingale_indexes::YoYInflationIndex;
    use rustingale_termstructures::volatility::ConstantCPIVolatility;

    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let leg = CPILeg::new(
        semiannual(Unadjusted),
        Arc::clone(&common.ii),
        Some(BASE_CPI),
        months(3),
    )
    .with_notional(NOMINAL)
    .with_fixed_rate(0.01)
    .build()
    .unwrap();
    let pricer = CPICouponPricer::new(None, Some(Arc::clone(&common.nominal_ts)));
    // without a nominal curve, the pricer cannot discount
    let coupon = leg[leg.len() - 2]
        .as_any()
        .downcast_ref::<CPICoupon>()
        .unwrap();
    assert!(
        CPICouponPricer::default()
            .swaplet_price(coupon, eval)
            .is_err()
    );
    // with a volatility surface
    let vol: Arc<dyn rustingale_termstructures::volatility::CPIVolatilitySurface> = Arc::new(
        ConstantCPIVolatility::from_settlement_days(
            0.01,
            eval,
            0,
            uk(),
            ModifiedFollowing,
            act_act(),
            months(3),
            Frequency::Monthly,
            false,
        )
        .unwrap(),
    );
    assert!(
        CPICouponPricer::new(Some(vol), None)
            .caplet_volatility()
            .is_some()
    );
    // a year-on-year coupon is not for this pricer
    let yoy_index = Arc::new(YoYInflationIndex::from_underlying(
        Arc::clone(&common.ii),
        None,
    ));
    let yoy = YoYInflationCoupon::new(
        date(2, Month::October, 2011),
        NOMINAL,
        date(2, Month::October, 2010),
        date(2, Month::October, 2011),
        0,
        yoy_index,
        months(3),
        Flat,
        act_act(),
        1.0,
        0.0,
        date(2, Month::October, 2010),
        date(2, Month::October, 2011),
    )
    .unwrap();
    assert!(pricer.check_coupon(&yoy).is_err());
}

/// The CPI swap's terms, and its notional flow growing only (Rust-only).
#[test]
fn test_cpi_swap_terms() {
    use rustingale_cashflows::{CPICashFlow, CashFlow, Coupon};

    let common = CommonVars::new();
    let eval = common.evaluation_date;
    let swap = semiannual_swap(&common, true);
    assert_eq!(swap.inflation_nominal(), NOMINAL);
    assert!(swap.subtract_inflation_nominal());
    assert!(!semiannual_swap(&common, false).subtract_inflation_nominal());
    assert_eq!(swap.base_cpi(), Some(BASE_CPI));
    assert_eq!(
        swap.float_leg().len(),
        semiannual(ModifiedFollowing).len() - 1
    );
    let last = swap.cpi_leg().last().unwrap();
    let flow = last.as_any().downcast_ref::<CPICashFlow>().unwrap();
    assert!(flow.growth_only());
    let coupon = swap.cpi_leg()[0]
        .as_any()
        .downcast_ref::<CPICoupon>()
        .unwrap();
    assert_eq!(coupon.base_cpi(), Some(BASE_CPI));
    // without an ex-coupon period, all of a future coupon is accrued at
    // payment
    let future = swap
        .cpi_leg()
        .iter()
        .filter_map(|cf| cf.as_any().downcast_ref::<CPICoupon>())
        .find(|c| c.accrual_start_date() > eval)
        .unwrap();
    let amount = future.amount(eval).unwrap();
    let accrued = future.accrued_amount(future.date(), eval).unwrap();
    assert!(amount > 0.0);
    assert!(
        (accrued - amount).abs() <= 1e-9 * amount,
        "{accrued} vs {amount}"
    );
}
