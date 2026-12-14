//! Integration tests ported from QuantLib C++ `test-suite/cashflows.cpp`
//! (all 16 C++ test cases faithfully ported, plus additional rustingale-cashflows analytics tests).

use std::sync::{Arc, RwLock};

use rustingale_cashflows::{
    AmortizingPayment, ArithmeticAveragedOvernightIndexedCouponPricer, AverageBMALeg,
    BlackCompoundingOvernightIndexedCouponPricer, BlackIborCouponPricer, CashFlow, CashFlows,
    Coupon, DigitalIborCoupon, DigitalIborLeg, DigitalReplication, DurationType, FixedDividend,
    FixedRateCoupon, FixedRateLeg, FloatingCoupon, FloatingRateCoupon, FloatingRateCouponPricer,
    FractionalDividend, IborCoupon, IborLeg, Leg, OvernightIndexedCoupon, OvernightLeg, Redemption,
    ReplicationType, SimpleCashFlow, StubIborCoupon, StubIndexConvention, StubIndexSelection,
    BorrowedZeroSpreadedTermStructure, TimeBasket, dividend_vector, set_coupon_pricer,
};
use rustingale_core::{Compounding, Position, Quote, Real, Result, close_enough};
use rustingale_currencies::NZDCurrency;
use rustingale_indexes::{
    BMAIndex, Bkbm1M, Bkbm2M, Bkbm3M, Bkbm6M, Eonia, Euribor3M, FixingHistory, IborIndex, Index,
    InterestRateIndex, OvernightIndex, RateAveragingType, USDLibor,
};
use rustingale_termstructures::{
    ConstantOptionletVolatility, FlatForward, OptionletVolatilityStructure, VolatilityType,
    YieldTermStructure,
};
use rustingale_time::calendars::new_zealand::NewZealand;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::calendars::target::Target;
use rustingale_time::calendars::united_states::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, InterestRate,
    MakeSchedule, Month, Period, Schedule, TimeUnit,
};

#[derive(Debug)]
struct MutableQuote(RwLock<Real>);

impl MutableQuote {
    fn new(val: Real) -> Arc<Self> {
        Arc::new(Self(RwLock::new(val)))
    }

    fn set(&self, val: Real) {
        *self.0.write().unwrap() = val;
    }
}

impl Quote for MutableQuote {
    fn value(&self) -> Result<Real> {
        Ok(*self.0.read().unwrap())
    }

    fn is_valid(&self) -> bool {
        true
    }
}

#[test]
fn test_settings() {
    let today = Date::new(15, Month::January, 2020).unwrap();

    // cash flows at T+0, T+1, T+2
    let mut leg: Leg = Vec::with_capacity(3);
    for i in 0..3 {
        leg.push(Arc::new(
            SimpleCashFlow::new(1.0, today.checked_add_days(i).unwrap()).unwrap(),
        ));
    }

    let check_inclusion = |n: usize,
                           days: i32,
                           expected: bool,
                           include_ref: bool,
                           include_todays: Option<bool>| {
        let d = today.checked_add_days(days).unwrap();
        let included = !leg[n].has_occurred_on(d, today, Some(include_ref), include_todays);
        assert_eq!(
            included, expected,
            "cashflow at T+{n} inclusion mismatch at T+{days} (include_ref={include_ref}, include_todays={include_todays:?})"
        );
    };

    // case 1: don't include reference-date payments, no override at today's date
    check_inclusion(0, 0, false, false, None);
    check_inclusion(0, 1, false, false, None);
    check_inclusion(1, 0, true, false, None);
    check_inclusion(1, 1, false, false, None);
    check_inclusion(1, 2, false, false, None);
    check_inclusion(2, 1, true, false, None);
    check_inclusion(2, 2, false, false, None);
    check_inclusion(2, 3, false, false, None);

    // case 2: same, but with explicit setting at today's date
    check_inclusion(0, 0, false, false, Some(false));
    check_inclusion(0, 1, false, false, Some(false));
    check_inclusion(1, 0, true, false, Some(false));
    check_inclusion(1, 1, false, false, Some(false));
    check_inclusion(1, 2, false, false, Some(false));
    check_inclusion(2, 1, true, false, Some(false));
    check_inclusion(2, 2, false, false, Some(false));
    check_inclusion(2, 3, false, false, Some(false));

    // case 3: do include reference-date payments, no override at today's date
    check_inclusion(0, 0, true, true, None);
    check_inclusion(0, 1, false, true, None);
    check_inclusion(1, 0, true, true, None);
    check_inclusion(1, 1, true, true, None);
    check_inclusion(1, 2, false, true, None);
    check_inclusion(2, 1, true, true, None);
    check_inclusion(2, 2, true, true, None);
    check_inclusion(2, 3, false, true, None);

    // case 4: do include reference-date payments, explicit (and same) setting at today's date
    check_inclusion(0, 0, true, true, Some(true));
    check_inclusion(0, 1, false, true, Some(true));
    check_inclusion(1, 0, true, true, Some(true));
    check_inclusion(1, 1, true, true, Some(true));
    check_inclusion(1, 2, false, true, Some(true));
    check_inclusion(2, 1, true, true, Some(true));
    check_inclusion(2, 2, true, true, Some(true));
    check_inclusion(2, 3, false, true, Some(true));

    // case 5: do include reference-date payments, override at today's date
    check_inclusion(0, 0, false, true, Some(false));
    check_inclusion(0, 1, false, true, Some(false));
    check_inclusion(1, 0, true, true, Some(false));
    check_inclusion(1, 1, true, true, Some(false));
    check_inclusion(1, 2, false, true, Some(false));
    check_inclusion(2, 1, true, true, Some(false));
    check_inclusion(2, 2, true, true, Some(false));
    check_inclusion(2, 3, false, true, Some(false));

    // no discount to make calculations easier
    let no_discount = InterestRate::new(
        0.0,
        DayCounter::new(Actual365Fixed::new()),
        Compounding::Continuous,
        Frequency::Annual,
    )
    .unwrap();

    let npv_false = CashFlows::npv_yield(&leg, &no_discount, false, today, today, today).unwrap();
    assert!((npv_false - 2.0).abs() <= 1e-6, "npv_false={npv_false}");

    let npv_true = CashFlows::npv_yield(&leg, &no_discount, true, today, today, today).unwrap();
    assert!((npv_true - 3.0).abs() <= 1e-6, "npv_true={npv_true}");
}

#[test]
fn test_access_violation() {
    let todays_date = Date::new(7, Month::April, 2010).unwrap();
    let settlement_date = Date::new(9, Month::April, 2010).unwrap();
    let calendar = Calendar::new(Target::new());

    let rh_term_structure: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(
            settlement_date,
            0.04875825,
            DayCounter::new(Actual365Fixed::new()),
        )
        .unwrap(),
    );

    let volatility = 0.10;
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(
        ConstantOptionletVolatility::from_settlement_days(
            todays_date,
            2,
            calendar,
            BusinessDayConvention::ModifiedFollowing,
            volatility,
            DayCounter::new(Actual365Fixed::new()),
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );

    let index3m: Arc<dyn InterestRateIndex> = Arc::new(
        USDLibor::with_forwarding(
            Period::new(3, TimeUnit::Months),
            Some(Arc::clone(&rh_term_structure)),
        )
        .unwrap()
        .into_ibor(),
    );

    let pay_date = Date::new(20, Month::December, 2013).unwrap();
    let start_date = Date::new(20, Month::September, 2013).unwrap();
    let end_date = Date::new(20, Month::December, 2013).unwrap();
    let spread = 0.0115;

    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(BlackIborCouponPricer::new(Some(vol)));
    let coupon = FloatingCoupon::new(
        pay_date,
        100.0,
        start_date,
        end_date,
        Some(2),
        index3m,
        1.0,
        spread / 100.0,
        None,
        None,
        None,
        false,
        None,
        BusinessDayConvention::Preceding,
    )
    .unwrap();

    if coupon.set_pricer(Some(pricer)).is_ok() {
        assert!(coupon.amount(todays_date).is_err());
    }
}

#[test]
fn test_default_settlement_date() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let cal = Calendar::new(Target::new());
    let schedule = MakeSchedule::new()
        .from(
            today
                .checked_sub_period(Period::new(2, TimeUnit::Months))
                .unwrap(),
        )
        .to(today
            .checked_add_period(Period::new(4, TimeUnit::Months))
            .unwrap())
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(cal.clone())
        .with_convention(BusinessDayConvention::Unadjusted)
        .backwards()
        .build()
        .unwrap();

    let leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(
            0.03,
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .with_payment_calendar(cal)
        .with_payment_adjustment(BusinessDayConvention::Following)
        .build()
        .unwrap();

    let accrued_period = CashFlows::accrued_period(&leg, false, today, today);
    assert_ne!(
        accrued_period, 0.0,
        "null accrued period with default settlement date"
    );

    let accrued_days = CashFlows::accrued_days(&leg, false, today, today);
    assert_ne!(
        accrued_days, 0,
        "no accrued days with default settlement date"
    );

    let accrued_amount = CashFlows::accrued_amount(&leg, false, today, today).unwrap();
    assert_ne!(
        accrued_amount, 0.0,
        "null accrued amount with default settlement date"
    );
}

#[test]
fn test_null_fixing_days() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let schedule = MakeSchedule::new()
        .from(
            today
                .checked_sub_period(Period::new(2, TimeUnit::Months))
                .unwrap(),
        )
        .to(today
            .checked_add_period(Period::new(4, TimeUnit::Months))
            .unwrap())
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_calendar(Target::new())
        .with_convention(BusinessDayConvention::Following)
        .backwards()
        .build()
        .unwrap();

    let index = USDLibor::new(Period::new(6, TimeUnit::Months))
        .unwrap()
        .into_ibor()
        .into_arc();
    let leg = IborLeg::new(schedule, Arc::clone(&index))
        .with_notional(100.0)
        .with_fixing_days_opt(None)
        .build()
        .unwrap();
    assert!(!leg.is_empty());
    let first = leg[0].as_any().downcast_ref::<IborCoupon>().unwrap();
    assert_eq!(first.fixing_days(), index.fixing_days());
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "faithful 1:1 port of QuantLib C++ testExCouponDates"
)]
fn test_ex_coupon_dates() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let target = Calendar::new(Target::new());
    let null_cal = Calendar::new(NullCalendar::new());
    let act360 = DayCounter::new(Actual360::new());

    let schedule = MakeSchedule::new()
        .from(today)
        .to(today
            .checked_add_period(Period::new(5, TimeUnit::Years))
            .unwrap())
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .with_calendar(target.clone())
        .with_convention(BusinessDayConvention::Following)
        .build()
        .unwrap();

    // no ex-coupon dates
    let l1 = FixedRateLeg::new(schedule.clone())
        .with_notional(100.0)
        .with_coupon_rate(0.03, act360.clone(), Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();
    for cf in &l1 {
        let c = cf.as_coupon().unwrap();
        assert_eq!(
            c.ex_coupon_date(),
            None,
            "ex-coupon date found (none expected)"
        );
    }

    // same for floating legs
    let index = Euribor3M::new().into_ibor().into_arc();
    let l2 = IborLeg::new(schedule.clone(), Arc::clone(&index))
        .with_notional(100.0)
        .build()
        .unwrap();
    for cf in &l2 {
        let c = cf.as_coupon().unwrap();
        assert_eq!(
            c.ex_coupon_date(),
            None,
            "ex-coupon date found (none expected)"
        );
    }

    // calendar days
    let l5 = FixedRateLeg::new(schedule.clone())
        .with_notional(100.0)
        .with_coupon_rate(0.03, act360, Compounding::Simple, Frequency::Annual)
        .unwrap()
        .with_ex_coupon_period(
            Period::new(2, TimeUnit::Days),
            null_cal.clone(),
            BusinessDayConvention::Unadjusted,
            false,
        )
        .build()
        .unwrap();
    for cf in &l5 {
        let c = cf.as_coupon().unwrap();
        let expected = c.accrual_end_date().checked_add_days(-2).unwrap();
        assert_eq!(c.ex_coupon_date(), Some(expected));
    }

    let l6 = IborLeg::new(schedule.clone(), Arc::clone(&index))
        .with_notional(100.0)
        .with_ex_coupon_period(
            Period::new(2, TimeUnit::Days),
            null_cal,
            BusinessDayConvention::Unadjusted,
            false,
        )
        .build()
        .unwrap();
    for cf in &l6 {
        let c = cf.as_coupon().unwrap();
        let expected = c.accrual_end_date().checked_add_days(-2).unwrap();
        assert_eq!(c.ex_coupon_date(), Some(expected));
    }

    // business days
    let l7 = FixedRateLeg::new(schedule.clone())
        .with_notional(100.0)
        .with_coupon_rate(
            0.03,
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .with_ex_coupon_period(
            Period::new(2, TimeUnit::Days),
            target.clone(),
            BusinessDayConvention::Preceding,
            false,
        )
        .build()
        .unwrap();
    for cf in &l7 {
        let c = cf.as_coupon().unwrap();
        let expected = target
            .advance(
                c.accrual_end_date(),
                -2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        assert_eq!(c.ex_coupon_date(), Some(expected));
    }

    let l8 = IborLeg::new(schedule, index)
        .with_notional(100.0)
        .with_ex_coupon_period(
            Period::new(2, TimeUnit::Days),
            target.clone(),
            BusinessDayConvention::Preceding,
            false,
        )
        .build()
        .unwrap();
    for cf in &l8 {
        let c = cf.as_coupon().unwrap();
        let expected = target
            .advance(
                c.accrual_end_date(),
                -2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        assert_eq!(c.ex_coupon_date(), Some(expected));
    }
}

#[test]
fn test_irregular_first_coupon_reference_dates_at_end_of_month() {
    let schedule = MakeSchedule::new()
        .from(Date::new(17, Month::January, 2017).unwrap())
        .to(Date::new(28, Month::February, 2018).unwrap())
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .end_of_month(true)
        .backwards()
        .build()
        .unwrap();

    let leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(
            0.01,
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();

    let first_coupon = leg[0].as_coupon().unwrap();
    assert_eq!(
        first_coupon.reference_period_start(),
        Date::new(31, Month::August, 2016).unwrap(),
        "Expected reference start date at end of month, got {}",
        first_coupon.reference_period_start()
    );
}

#[test]
fn test_irregular_first_coupon_reference_dates_at_end_of_calendar_month() {
    let schedule = MakeSchedule::new()
        .with_calendar(UnitedStates::new(UnitedStatesMarket::GovernmentBond))
        .from(Date::new(30, Month::September, 2017).unwrap())
        .to(Date::new(30, Month::September, 2022).unwrap())
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_termination_date_convention(BusinessDayConvention::Unadjusted)
        .with_first_date(Date::new(31, Month::March, 2018).unwrap())
        .with_next_to_last_date(Date::new(31, Month::March, 2022).unwrap())
        .end_of_month(true)
        .backwards()
        .build()
        .unwrap();

    let leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(
            0.01875,
            DayCounter::new(ActualActual::new(ActualActualConvention::ISMA)),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();

    let first_coupon = leg[0].as_coupon().unwrap();
    assert_eq!(
        first_coupon.reference_period_start(),
        Date::new(30, Month::September, 2017).unwrap(),
        "Expected reference start date at end of calendar day of the month, got {}",
        first_coupon.reference_period_start()
    );

    let amt = leg[0]
        .amount(Date::new(30, Month::September, 2017).unwrap())
        .unwrap();
    assert!(
        (amt - 0.9375).abs() <= 0.0001 * 0.9375,
        "first_coupon.amount() = {amt}, expected 0.9375"
    );
}

#[test]
fn test_irregular_last_coupon_reference_dates_at_end_of_month() {
    let schedule = MakeSchedule::new()
        .from(Date::new(17, Month::January, 2017).unwrap())
        .to(Date::new(15, Month::September, 2018).unwrap())
        .with_next_to_last_date(Date::new(28, Month::February, 2018).unwrap())
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .end_of_month(true)
        .backwards()
        .build()
        .unwrap();

    let leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(
            0.01,
            DayCounter::new(Actual360::new()),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();

    let last_coupon = leg.last().unwrap().as_coupon().unwrap();
    assert_eq!(
        last_coupon.reference_period_end(),
        Date::new(31, Month::August, 2018).unwrap(),
        "Expected reference end date at end of month, got {}",
        last_coupon.reference_period_end()
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "faithful 1:1 port of QuantLib C++ testPartialScheduleLegConstruction"
)]
fn test_partial_schedule_leg_construction() {
    // schedule with irregular first and last period
    let schedule = MakeSchedule::new()
        .from(Date::new(15, Month::September, 2017).unwrap())
        .to(Date::new(30, Month::September, 2020).unwrap())
        .with_next_to_last_date(Date::new(25, Month::September, 2020).unwrap())
        .with_frequency(Frequency::Semiannual)
        .unwrap()
        .backwards()
        .build()
        .unwrap();

    let null_cal = Calendar::new(NullCalendar::new());
    // same schedule, date based, with metadata
    let schedule2 = Schedule::from_dates(
        schedule.dates().to_vec(),
        null_cal.clone(),
        BusinessDayConvention::Unadjusted,
        Some(BusinessDayConvention::Unadjusted),
        Some(Period::new(6, TimeUnit::Months)),
        None,
        schedule.end_of_month(),
        schedule.is_regular().unwrap().to_vec(),
    )
    .unwrap();

    // same schedule, date based, without metadata
    let schedule3 = Schedule::from_dates(
        schedule.dates().to_vec(),
        null_cal,
        BusinessDayConvention::Unadjusted,
        None,
        None,
        None,
        None,
        vec![],
    )
    .unwrap();

    let isma_dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISMA));

    let leg = FixedRateLeg::new(schedule.clone())
        .with_notional(100.0)
        .with_coupon_rate(
            0.01,
            isma_dc.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();
    let leg2 = FixedRateLeg::new(schedule2.clone())
        .with_notional(100.0)
        .with_coupon_rate(
            0.01,
            isma_dc.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();
    let leg3 = FixedRateLeg::new(schedule3.clone())
        .with_notional(100.0)
        .with_coupon_rate(
            0.01,
            isma_dc.clone(),
            Compounding::Simple,
            Frequency::Annual,
        )
        .unwrap()
        .build()
        .unwrap();

    let d_mar_17 = Date::new(25, Month::March, 2017).unwrap();
    let d_sep_17 = Date::new(25, Month::September, 2017).unwrap();
    let d_sep_20 = Date::new(25, Month::September, 2020).unwrap();
    let d_mar_21 = Date::new(25, Month::March, 2021).unwrap();
    let d_15_sep_17 = Date::new(15, Month::September, 2017).unwrap();
    let d_30_sep_20 = Date::new(30, Month::September, 2020).unwrap();

    let first_cpn = leg[0].as_any().downcast_ref::<FixedRateCoupon>().unwrap();
    let last_cpn = leg
        .last()
        .unwrap()
        .as_any()
        .downcast_ref::<FixedRateCoupon>()
        .unwrap();
    assert_eq!(first_cpn.reference_period_start(), d_mar_17);
    assert_eq!(first_cpn.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn.reference_period_end(), d_mar_21);

    let first_cpn2 = leg2[0].as_any().downcast_ref::<FixedRateCoupon>().unwrap();
    let last_cpn2 = leg2
        .last()
        .unwrap()
        .as_any()
        .downcast_ref::<FixedRateCoupon>()
        .unwrap();
    assert_eq!(first_cpn2.reference_period_start(), d_mar_17);
    assert_eq!(first_cpn2.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn2.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn2.reference_period_end(), d_mar_21);

    let first_cpn3 = leg3[0].as_any().downcast_ref::<FixedRateCoupon>().unwrap();
    let last_cpn3 = leg3
        .last()
        .unwrap()
        .as_any()
        .downcast_ref::<FixedRateCoupon>()
        .unwrap();
    assert_eq!(first_cpn3.reference_period_start(), d_15_sep_17);
    assert_eq!(first_cpn3.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn3.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn3.reference_period_end(), d_30_sep_20);

    // same check as above for a floating leg
    let ibor_index = USDLibor::new(Period::new(3, TimeUnit::Months))
        .unwrap()
        .into_ibor()
        .into_arc();
    let leg_f = IborLeg::new(schedule, Arc::clone(&ibor_index))
        .with_notional(100.0)
        .with_payment_day_counter(isma_dc.clone())
        .build()
        .unwrap();
    let leg_f2 = IborLeg::new(schedule2, Arc::clone(&ibor_index))
        .with_notional(100.0)
        .with_payment_day_counter(isma_dc.clone())
        .build()
        .unwrap();
    let leg_f3 = IborLeg::new(schedule3, ibor_index)
        .with_notional(100.0)
        .with_payment_day_counter(isma_dc)
        .build()
        .unwrap();

    let first_cpn_f = leg_f[0].as_floating_coupon().unwrap();
    let last_cpn_f = leg_f.last().unwrap().as_floating_coupon().unwrap();
    assert_eq!(first_cpn_f.reference_period_start(), d_mar_17);
    assert_eq!(first_cpn_f.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn_f.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn_f.reference_period_end(), d_mar_21);

    let first_cpn_f2 = leg_f2[0].as_floating_coupon().unwrap();
    let last_cpn_f2 = leg_f2.last().unwrap().as_floating_coupon().unwrap();
    assert_eq!(first_cpn_f2.reference_period_start(), d_mar_17);
    assert_eq!(first_cpn_f2.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn_f2.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn_f2.reference_period_end(), d_mar_21);

    let first_cpn_f3 = leg_f3[0].as_floating_coupon().unwrap();
    let last_cpn_f3 = leg_f3.last().unwrap().as_floating_coupon().unwrap();
    assert_eq!(first_cpn_f3.reference_period_start(), d_15_sep_17);
    assert_eq!(first_cpn_f3.reference_period_end(), d_sep_17);
    assert_eq!(last_cpn_f3.reference_period_start(), d_sep_20);
    assert_eq!(last_cpn_f3.reference_period_end(), d_30_sep_20);
}

#[test]
fn test_fixed_ibor_coupon_without_forecast_curve() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let history = FixingHistory::new();
    let index = USDLibor::new(Period::new(6, TimeUnit::Months))
        .unwrap()
        .into_ibor()
        .with_fixing_history(history)
        .into_arc();
    let calendar = index.fixing_calendar();

    let fixing_date = calendar
        .advance_period(
            today,
            Period::new(-2, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let past_fixing = 0.01;
    index.add_fixing(fixing_date, past_fixing, false).unwrap();

    let start_date = index.value_date(fixing_date).unwrap();
    let end_date = index.maturity_date(fixing_date).unwrap();

    let coupon = IborCoupon::new(
        end_date,
        100.0,
        start_date,
        end_date,
        Some(index.fixing_days()),
        index,
        1.0,
        0.0,
        None,
        None,
        None,
        false,
        None,
        BusinessDayConvention::Preceding,
    )
    .unwrap()
    .with_pricer(BlackIborCouponPricer::default().into_arc())
    .unwrap();

    let amount = coupon.amount(today).unwrap();
    let expected = past_fixing * coupon.nominal() * coupon.accrual_period();
    assert!(
        (amount - expected).abs() <= 1e-8,
        "amount mismatch: calculated={amount}, expected={expected}"
    );
}

fn ibor_coupon_for_fixing_date(
    index: &Arc<IborIndex>,
    fixing_date: Date,
    enforce_todays_historic_fixings: bool,
) -> IborCoupon {
    let start_date = index.value_date(fixing_date).unwrap();
    let end_date = index.maturity_date(fixing_date).unwrap();

    IborCoupon::new(
        end_date,
        100.0,
        start_date,
        end_date,
        Some(index.fixing_days()),
        Arc::clone(index),
        1.0,
        0.0,
        None,
        None,
        None,
        false,
        None,
        BusinessDayConvention::Preceding,
    )
    .unwrap()
    .with_enforce_todays_historic_fixings(enforce_todays_historic_fixings)
    .with_pricer(BlackIborCouponPricer::default().into_arc())
    .unwrap()
}

#[test]
fn test_ibor_coupon_knows_when_it_has_fixed() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let history = FixingHistory::new();
    let index = Euribor3M::new()
        .into_ibor()
        .with_fixing_history(history)
        .into_arc();
    let calendar = index.fixing_calendar();

    {
        let past_fixing_date = calendar
            .advance(
                today,
                -1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let coupon = ibor_coupon_for_fixing_date(&index, past_fixing_date, false);
        index.clear_fixings().unwrap();
        // this should not return an error if the fixing is missing
        assert!(coupon.has_fixed(today, false));
        // but this should
        assert!(coupon.rate(today).is_err());
    }

    {
        let coupon = ibor_coupon_for_fixing_date(&index, today, false);
        index.clear_fixings().unwrap();
        assert!(!coupon.has_fixed(today, false));
    }

    {
        let coupon = ibor_coupon_for_fixing_date(&index, today, false);
        index
            .add_fixing(coupon.fixing_date().unwrap(), 0.01, false)
            .unwrap();
        assert!(coupon.has_fixed(today, false));
    }

    {
        let coupon = ibor_coupon_for_fixing_date(&index, today, true);
        index.clear_fixings().unwrap();
        assert!(coupon.has_fixed(today, true));
        assert!(coupon.rate(today).is_err());
    }

    {
        let future_fixing_date = calendar
            .advance(
                today,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let coupon = ibor_coupon_for_fixing_date(&index, future_fixing_date, false);
        assert!(!coupon.has_fixed(today, false));
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "faithful 1:1 port of QuantLib C++ testInterpolatedIborStubCoupon"
)]
fn test_interpolated_ibor_stub_coupon() {
    let today = Date::new(27, Month::May, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let two_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.02, dc.clone()).unwrap());
    let three_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.04, dc.clone()).unwrap());

    let calendar = Calendar::new(NewZealand::default());
    let bkbm2m = IborIndex::with_forwarding(
        "Bkbm",
        Period::new(2, TimeUnit::Months),
        0,
        NZDCurrency::new(),
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        false,
        dc.clone(),
        Some(two_month_curve),
    )
    .into_arc();
    let bkbm3m = IborIndex::with_forwarding(
        "Bkbm",
        Period::new(3, TimeUnit::Months),
        0,
        NZDCurrency::new(),
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        false,
        dc,
        Some(three_month_curve),
    )
    .into_arc();

    let start = Date::new(29, Month::May, 2026).unwrap();
    let maturity = Date::new(28, Month::February, 2027).unwrap();

    let schedule = MakeSchedule::new()
        .from(start)
        .to(maturity)
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(calendar)
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .backwards()
        .build()
        .unwrap();
    assert!(!schedule.is_regular_period(1).unwrap());
    assert_eq!(schedule[1], Date::new(28, Month::August, 2026).unwrap());

    let convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm2m), Arc::clone(&bkbm3m)],
    )
    .unwrap();
    let leg = IborLeg::new(schedule.clone(), Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(convention.clone())
        .build()
        .unwrap();

    let coupon = leg[0]
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon for irregular first period");
    assert!(leg[1].as_any().downcast_ref::<StubIborCoupon>().is_none());

    let fixing_date = coupon.fixing_date().unwrap();
    let short_maturity = bkbm2m.maturity_date(start).unwrap();
    let long_maturity = bkbm3m.maturity_date(start).unwrap();
    assert_eq!(short_maturity, Date::new(29, Month::July, 2026).unwrap());
    assert_eq!(long_maturity, Date::new(31, Month::August, 2026).unwrap());

    let short_rate = bkbm2m.fixing(fixing_date, today, false).unwrap();
    let long_rate = bkbm3m.fixing(fixing_date, today, false).unwrap();
    let weight = Real::from(coupon.accrual_end_date() - short_maturity)
        / Real::from(long_maturity - short_maturity);
    let expected = short_rate + (long_rate - short_rate) * weight;
    assert!((coupon.index_fixing(today).unwrap() - expected).abs() < 1.0e-14);

    let closest = StubIndexSelection::new(
        StubIndexConvention::ClosestIndex,
        vec![Arc::clone(&bkbm2m), Arc::clone(&bkbm3m)],
    )
    .unwrap();
    let closest_leg = IborLeg::new(schedule.clone(), Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(closest)
        .build()
        .unwrap();
    let closest_coupon = closest_leg[0]
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon");
    assert!((closest_coupon.index_fixing(today).unwrap() - long_rate).abs() < 1.0e-14);

    // stub index conventions require indexed coupons...
    assert!(
        IborLeg::new(schedule.clone(), Arc::clone(&bkbm3m))
            .with_notional(1.0)
            .with_indexed_coupons(Some(false))
            .with_stub_index_selection(convention)
            .build()
            .is_err()
    );

    // ...and candidates with distinct maturities
    let duplicate = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![
            Arc::clone(&bkbm2m),
            Arc::clone(&bkbm3m),
            Arc::clone(&bkbm3m),
        ],
    )
    .unwrap();
    assert!(
        IborLeg::new(schedule.clone(), Arc::clone(&bkbm3m))
            .with_notional(1.0)
            .with_indexed_coupons(Some(true))
            .with_stub_index_selection(duplicate)
            .build()
            .is_err()
    );

    // a default-constructed configuration is empty and leaves the leg alone
    assert!(StubIndexSelection::default().is_empty());
    let default_leg = IborLeg::new(schedule, bkbm3m)
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(StubIndexSelection::default())
        .build()
        .unwrap();
    assert!(
        default_leg[0]
            .as_any()
            .downcast_ref::<StubIborCoupon>()
            .is_none()
    );

    // configurations without usable candidates are rejected on construction
    assert!(StubIndexSelection::new(StubIndexConvention::Interpolated, vec![]).is_err());
    assert!(
        StubIndexSelection::from_options(
            StubIndexConvention::Interpolated,
            vec![Some(bkbm2m), None]
        )
        .is_err()
    );
}

#[test]
fn test_ibor_stub_interpolation_endpoints_and_regular_schedule() {
    let today = Date::new(27, Month::May, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let two_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.02, dc.clone()).unwrap());
    let three_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.04, dc).unwrap());
    let bkbm2m = Bkbm2M::with_forwarding(Some(two_month_curve))
        .into_ibor()
        .into_arc();
    let bkbm3m = Bkbm3M::with_forwarding(Some(three_month_curve))
        .into_ibor()
        .into_arc();

    let start = Date::new(29, Month::May, 2026).unwrap();
    let convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm2m), Arc::clone(&bkbm3m)],
    )
    .unwrap();

    for endpoint in [&bkbm2m, &bkbm3m] {
        let end = endpoint.maturity_date(start).unwrap();
        let endpoint_schedule = Schedule::from_dates(
            vec![start, end],
            endpoint.fixing_calendar(),
            BusinessDayConvention::ModifiedFollowing,
            None,
            Some(Period::new(3, TimeUnit::Months)),
            Some(DateGenerationRule::Backward),
            Some(true),
            vec![false],
        )
        .unwrap();
        let leg = IborLeg::new(endpoint_schedule, Arc::clone(&bkbm3m))
            .with_notional(1.0)
            .with_indexed_coupons(Some(true))
            .with_stub_index_selection(convention.clone())
            .build()
            .unwrap();
        let coupon = leg[0]
            .as_any()
            .downcast_ref::<StubIborCoupon>()
            .expect("expected StubIborCoupon");
        let ep_fixing = endpoint
            .fixing(coupon.fixing_date().unwrap(), today, false)
            .unwrap();
        assert!((coupon.index_fixing(today).unwrap() - ep_fixing).abs() < 1.0e-14);
    }

    let regular_end = bkbm3m.maturity_date(start).unwrap();
    let regular_schedule = Schedule::from_dates(
        vec![start, regular_end],
        bkbm3m.fixing_calendar(),
        BusinessDayConvention::ModifiedFollowing,
        None,
        Some(Period::new(3, TimeUnit::Months)),
        Some(DateGenerationRule::Backward),
        Some(true),
        vec![true],
    )
    .unwrap();
    let default_leg = IborLeg::new(regular_schedule.clone(), Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .build()
        .unwrap();
    let configured_leg = IborLeg::new(regular_schedule, bkbm3m)
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(convention)
        .build()
        .unwrap();
    assert!(
        configured_leg[0]
            .as_any()
            .downcast_ref::<StubIborCoupon>()
            .is_none()
    );
    let default_coupon = default_leg[0]
        .as_any()
        .downcast_ref::<IborCoupon>()
        .unwrap();
    let configured_coupon = configured_leg[0]
        .as_any()
        .downcast_ref::<IborCoupon>()
        .unwrap();
    assert!(
        (default_coupon.rate(today).unwrap() - configured_coupon.rate(today).unwrap()).abs()
            < 1.0e-14
    );
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "faithful 1:1 port of QuantLib C++ testFinalAndLongIborStubCoupons"
)]
fn test_final_and_long_ibor_stub_coupons() {
    let today = Date::new(27, Month::May, 2026).unwrap();
    let calendar = Calendar::new(NewZealand::default());
    let dc = DayCounter::new(Actual365Fixed::new());

    let one_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.01, dc.clone()).unwrap());
    let three_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.03, dc.clone()).unwrap());
    let six_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.06, dc).unwrap());

    let bkbm1m = Bkbm1M::with_forwarding(Some(one_month_curve))
        .into_ibor()
        .into_arc();
    let bkbm3m = Bkbm3M::with_forwarding(Some(three_month_curve))
        .into_ibor()
        .into_arc();
    let bkbm6m = Bkbm6M::with_forwarding(Some(six_month_curve))
        .into_ibor()
        .into_arc();

    let final_stub_schedule = Schedule::from_dates(
        vec![
            Date::new(29, Month::May, 2026).unwrap(),
            Date::new(31, Month::August, 2026).unwrap(),
            Date::new(30, Month::October, 2026).unwrap(),
        ],
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        None,
        Some(Period::new(3, TimeUnit::Months)),
        Some(DateGenerationRule::Forward),
        Some(true),
        vec![true, false],
    )
    .unwrap();
    let final_convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm1m), Arc::clone(&bkbm3m)],
    )
    .unwrap();
    let final_stub_leg = IborLeg::new(final_stub_schedule, Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(final_convention)
        .build()
        .unwrap();
    assert!(
        final_stub_leg[0]
            .as_any()
            .downcast_ref::<StubIborCoupon>()
            .is_none()
    );
    let final_coupon = final_stub_leg
        .last()
        .unwrap()
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon for final period");

    let final_start = final_coupon.accrual_start_date();
    let one_month_maturity = bkbm1m.maturity_date(final_start).unwrap();
    let three_month_maturity = bkbm3m.maturity_date(final_start).unwrap();
    let final_weight = Real::from(final_coupon.accrual_end_date() - one_month_maturity)
        / Real::from(three_month_maturity - one_month_maturity);
    let f1m = bkbm1m
        .fixing(final_coupon.fixing_date().unwrap(), today, false)
        .unwrap();
    let f3m = bkbm3m
        .fixing(final_coupon.fixing_date().unwrap(), today, false)
        .unwrap();
    let expected_final = f1m + (f3m - f1m) * final_weight;
    assert!((final_coupon.index_fixing(today).unwrap() - expected_final).abs() < 1.0e-14);

    let long_start = Date::new(29, Month::May, 2026).unwrap();
    let long_end = Date::new(30, Month::October, 2026).unwrap();
    let long_stub_schedule = Schedule::from_dates(
        vec![long_start, long_end],
        calendar,
        BusinessDayConvention::ModifiedFollowing,
        None,
        Some(Period::new(3, TimeUnit::Months)),
        Some(DateGenerationRule::Backward),
        Some(true),
        vec![false],
    )
    .unwrap();
    let long_convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm3m), Arc::clone(&bkbm6m)],
    )
    .unwrap();
    let long_stub_leg = IborLeg::new(long_stub_schedule, Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(long_convention)
        .build()
        .unwrap();
    let long_coupon = long_stub_leg[0]
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon for long stub period");

    let three_month_long_maturity = bkbm3m.maturity_date(long_start).unwrap();
    let six_month_maturity = bkbm6m.maturity_date(long_start).unwrap();
    let long_weight = Real::from(long_end - three_month_long_maturity)
        / Real::from(six_month_maturity - three_month_long_maturity);
    let fl3m = bkbm3m
        .fixing(long_coupon.fixing_date().unwrap(), today, false)
        .unwrap();
    let fl6m = bkbm6m
        .fixing(long_coupon.fixing_date().unwrap(), today, false)
        .unwrap();
    let expected_long = fl3m + (fl6m - fl3m) * long_weight;
    assert!((long_coupon.index_fixing(today).unwrap() - expected_long).abs() < 1.0e-14);
}

#[test]
fn test_ibor_stub_coupon_historical_fixings_and_relinking() {
    let fixing_date = Date::new(29, Month::May, 2026).unwrap();
    let start = fixing_date;
    let end = Date::new(28, Month::August, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let two_month_quote = MutableQuote::new(0.02);
    let two_month_curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::with_quote(
            fixing_date,
            Arc::clone(&two_month_quote) as Arc<dyn Quote>,
            dc.clone(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    );
    let three_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(fixing_date, 0.04, dc).unwrap());

    let history = FixingHistory::new();
    let bkbm2m = Bkbm2M::with_forwarding(Some(two_month_curve))
        .with_fixing_history(history.clone())
        .into_ibor()
        .into_arc();
    let bkbm3m = Bkbm3M::with_forwarding(Some(three_month_curve))
        .with_fixing_history(history)
        .into_ibor()
        .into_arc();

    let convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm2m), Arc::clone(&bkbm3m)],
    )
    .unwrap();
    let schedule = Schedule::from_dates(
        vec![start, end],
        bkbm3m.fixing_calendar(),
        BusinessDayConvention::ModifiedFollowing,
        None,
        Some(Period::new(3, TimeUnit::Months)),
        Some(DateGenerationRule::Backward),
        Some(true),
        vec![false],
    )
    .unwrap();
    let leg = IborLeg::new(schedule, Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(convention)
        .build()
        .unwrap();
    let coupon = leg[0]
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon");

    let eval_before = Date::new(27, Month::May, 2026).unwrap();
    let initial_rate = coupon.rate(eval_before).unwrap();
    two_month_quote.set(0.03);
    assert!((coupon.rate(eval_before).unwrap() - initial_rate).abs() > 1.0e-6);

    let eval_after = Date::new(1, Month::June, 2026).unwrap();
    bkbm2m.add_fixing(fixing_date, 0.05, false).unwrap();
    bkbm3m.add_fixing(fixing_date, 0.08, false).unwrap();
    let short_maturity = bkbm2m.maturity_date(start).unwrap();
    let long_maturity = bkbm3m.maturity_date(start).unwrap();
    let weight = Real::from(end - short_maturity) / Real::from(long_maturity - short_maturity);
    let expected = 0.05 + (0.08 - 0.05) * weight;
    assert!((coupon.index_fixing(eval_after).unwrap() - expected).abs() < 1.0e-14);

    bkbm2m.clear_fixings().unwrap();
    bkbm3m.clear_fixings().unwrap();
}

#[test]
fn test_ibor_stub_coupon_has_fixed_uses_selected_indices() {
    let fixing_date = Date::new(29, Month::May, 2026).unwrap();
    let start = fixing_date;
    let end = Date::new(28, Month::August, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let two_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(fixing_date, 0.02, dc.clone()).unwrap());
    let three_month_curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(fixing_date, 0.04, dc).unwrap());

    let history = FixingHistory::new();
    let bkbm2m = Bkbm2M::with_forwarding(Some(two_month_curve))
        .with_fixing_history(history.clone())
        .into_ibor()
        .into_arc();
    let bkbm3m = Bkbm3M::with_forwarding(Some(three_month_curve))
        .with_fixing_history(history)
        .into_ibor()
        .into_arc();

    let convention = StubIndexSelection::new(
        StubIndexConvention::Interpolated,
        vec![Arc::clone(&bkbm2m), Arc::clone(&bkbm3m)],
    )
    .unwrap();
    let schedule = Schedule::from_dates(
        vec![start, end],
        bkbm3m.fixing_calendar(),
        BusinessDayConvention::ModifiedFollowing,
        None,
        Some(Period::new(3, TimeUnit::Months)),
        Some(DateGenerationRule::Backward),
        Some(true),
        vec![false],
    )
    .unwrap();
    let leg = IborLeg::new(schedule, Arc::clone(&bkbm3m))
        .with_notional(1.0)
        .with_indexed_coupons(Some(true))
        .with_stub_index_selection(convention)
        .build()
        .unwrap();
    let coupon = leg[0]
        .as_any()
        .downcast_ref::<StubIborCoupon>()
        .expect("expected StubIborCoupon");
    assert_eq!(coupon.fixing_date().unwrap(), fixing_date);
    assert!(!coupon.has_fixed(fixing_date, false));

    // The leg index's own print must not flip the stub to fixed: the coupon
    // reads the bracketing candidates, and the 2M print is still missing.
    bkbm3m.add_fixing(fixing_date, 0.08, false).unwrap();
    assert!(!coupon.has_fixed(fixing_date, false));

    bkbm2m.add_fixing(fixing_date, 0.05, false).unwrap();
    assert!(coupon.has_fixed(fixing_date, false));

    let short_maturity = bkbm2m.maturity_date(start).unwrap();
    let long_maturity = bkbm3m.maturity_date(start).unwrap();
    let weight = Real::from(end - short_maturity) / Real::from(long_maturity - short_maturity);
    assert!(
        (coupon.index_fixing(fixing_date).unwrap() - (0.05 + (0.08 - 0.05) * weight)).abs()
            < 1.0e-14
    );

    bkbm2m.clear_fixings().unwrap();
    bkbm3m.clear_fixings().unwrap();
}

// ---------------------------------------------------------------------------
// Additional rustingale-cashflows analytics, digital, overnight, and BMA tests
// ---------------------------------------------------------------------------

#[test]
fn test_yield_duration_convexity_bpv_yvbp() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(Target::new());
    let start = Date::new(1, Month::February, 2020).unwrap();
    let maturity = Date::new(1, Month::February, 2025).unwrap();
    let schedule = MakeSchedule::new()
        .from(start)
        .to(maturity)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal)
        .with_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .build()
        .unwrap();

    let mut leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(0.05, dc.clone(), Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();
    // redeemed with the last coupon (1 February 2025 is a Saturday, so the
    // coupon is paid on Monday): QuantLib requires date-sorted legs
    let last_payment = leg.last().unwrap().date();
    leg.push(Arc::new(Redemption::new(100.0, last_payment).unwrap()));

    let y =
        InterestRate::new(0.04, dc.clone(), Compounding::Compounded, Frequency::Annual).unwrap();
    let npv = CashFlows::npv_yield(&leg, &y, false, start, start, start).unwrap();
    assert!(npv > 100.0);

    let implied_y = CashFlows::yield_rate(
        &leg,
        npv,
        &dc,
        Compounding::Compounded,
        Frequency::Annual,
        false,
        start,
        start,
        start,
        1e-12,
        100,
        0.05,
    )
    .unwrap();
    assert!((implied_y - 0.04).abs() < 1e-10, "implied_y={implied_y}");

    let simple_d =
        CashFlows::duration(&leg, &y, DurationType::Simple, false, start, start, start).unwrap();
    let mod_d =
        CashFlows::duration(&leg, &y, DurationType::Modified, false, start, start, start).unwrap();
    let mac_d =
        CashFlows::duration(&leg, &y, DurationType::Macaulay, false, start, start, start).unwrap();
    assert!(simple_d > 0.0 && mod_d > 0.0 && mac_d > mod_d);
    assert!((mac_d - mod_d * 1.04).abs() < 1e-12);

    let conv = CashFlows::convexity(&leg, &y, false, start, start, start).unwrap();
    assert!(conv > 0.0);

    let bpv = CashFlows::basis_point_value(&leg, &y, false, start, start, start).unwrap();
    let y_up = InterestRate::new(
        0.04 + 0.0001,
        dc,
        Compounding::Compounded,
        Frequency::Annual,
    )
    .unwrap();
    let npv_up = CashFlows::npv_yield(&leg, &y_up, false, start, start, start).unwrap();
    assert!(((npv_up - npv) - bpv).abs() < 1e-6);

    let yvbp = CashFlows::yield_value_basis_point(&leg, &y, false, start, start, start).unwrap();
    assert!(yvbp < 0.0);
    let mod_d_check = -bpv / (npv * 0.0001);
    assert!((mod_d_check - mod_d).abs() < 0.01);
}

#[test]
fn test_z_spread() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(Target::new());
    let curve = FlatForward::new(
        today,
        0.02,
        dc.clone(),
        Compounding::Continuous,
        Frequency::NoFrequency,
    )
    .unwrap();

    let maturity = today
        .checked_add_period(Period::new(5, TimeUnit::Years))
        .unwrap();
    let schedule = MakeSchedule::new()
        .from(today)
        .to(maturity)
        .with_tenor(Period::new(1, TimeUnit::Years))
        .with_calendar(cal)
        .forwards()
        .build()
        .unwrap();
    let mut leg = FixedRateLeg::new(schedule)
        .with_notional(100.0)
        .with_coupon_rate(0.05, dc.clone(), Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();
    leg.push(Arc::new(Redemption::new(100.0, maturity).unwrap()));

    let true_z = 0.015;
    let spreaded = BorrowedZeroSpreadedTermStructure::new(
        &curve,
        true_z,
        Compounding::Continuous,
        Frequency::NoFrequency,
    );
    let target_npv =
        CashFlows::npv(&leg, &spreaded, false, Some(today), Some(today), today).unwrap();

    let solved_z = CashFlows::z_spread(
        &leg,
        target_npv,
        &curve,
        &dc,
        Compounding::Continuous,
        Frequency::NoFrequency,
        false,
        Some(today),
        Some(today),
        today,
        1e-12,
        100,
        0.01,
    )
    .unwrap();
    assert!(
        (solved_z - true_z).abs() < 1e-10,
        "solved_z={solved_z}, true_z={true_z}"
    );
}

#[test]
fn test_npv_bps_atm_rate() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve = FlatForward::new(
        today,
        0.035,
        dc.clone(),
        Compounding::Continuous,
        Frequency::NoFrequency,
    )
    .unwrap();
    let maturity = today
        .checked_add_period(Period::new(4, TimeUnit::Years))
        .unwrap();
    let schedule = MakeSchedule::new()
        .from(today)
        .to(maturity)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(cal)
        .forwards()
        .build()
        .unwrap();

    let fixed_rate = 0.04;
    let leg = FixedRateLeg::new(schedule)
        .with_notional(1_000_000.0)
        .with_coupon_rate(fixed_rate, dc, Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();

    let (npv, bps) =
        CashFlows::npvbps(&leg, &curve, false, Some(today), Some(today), today).unwrap();
    assert!(
        (npv - CashFlows::npv(&leg, &curve, false, Some(today), Some(today), today).unwrap()).abs()
            < 1e-8
    );
    assert!(
        (bps - CashFlows::bps(&leg, &curve, false, Some(today), Some(today), today).unwrap()).abs()
            < 1e-8
    );

    let atm =
        CashFlows::atm_rate(&leg, &curve, false, Some(today), Some(today), today, None).unwrap();
    assert!(
        (atm - fixed_rate).abs() < 1e-10,
        "atm={atm}, fixed_rate={fixed_rate}"
    );
}

#[test]
fn test_cashflow_inspectors() {
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let start = Date::new(1, Month::January, 2021).unwrap();
    let mid = Date::new(1, Month::July, 2021).unwrap();
    let end = Date::new(1, Month::January, 2022).unwrap();
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(cal)
        .with_convention(BusinessDayConvention::Unadjusted)
        .forwards()
        .build()
        .unwrap();
    let leg = FixedRateLeg::new(sched)
        .with_notional(1000.0)
        .with_coupon_rate(0.05, dc, Compounding::Simple, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();

    assert_eq!(CashFlows::start_date(&leg), Some(start));
    assert_eq!(CashFlows::maturity_date(&leg), Some(end));
    assert!(!CashFlows::is_expired(&leg, false, mid, mid));
    let last_pay = leg.last().unwrap().date();
    assert!(CashFlows::is_expired(&leg, false, last_pay, last_pay));

    let probe = Date::new(1, Month::October, 2021).unwrap();
    assert_eq!(
        CashFlows::previous_cashflow_date(&leg, false, probe, probe),
        Some(mid)
    );
    assert_eq!(
        CashFlows::next_cashflow_date(&leg, false, probe, probe),
        Some(last_pay)
    );
    assert!(close_enough(
        CashFlows::previous_coupon_rate(&leg, false, probe, probe).unwrap(),
        0.05
    ));
    assert!(close_enough(
        CashFlows::next_coupon_rate(&leg, false, probe, probe).unwrap(),
        0.05
    ));
    assert!(close_enough(
        CashFlows::nominal(&leg, false, probe, probe),
        1000.0
    ));
    assert_eq!(
        CashFlows::accrual_start_date(&leg, false, probe, probe),
        Some(mid)
    );
    assert_eq!(
        CashFlows::accrual_end_date(&leg, false, probe, probe),
        Some(end)
    );
    assert!(CashFlows::accrual_days(&leg, false, probe, probe) > 180);
    assert!(CashFlows::accrued_days(&leg, false, probe, probe) > 90);
    assert!(CashFlows::accrued_period(&leg, false, probe, probe) > 0.0);
    assert!(CashFlows::accrued_amount(&leg, false, probe, probe).unwrap() > 0.0);
    assert!(CashFlows::previous_cashflow_amount(&leg, false, probe, probe).unwrap() > 0.0);
    assert!(CashFlows::next_cashflow_amount(&leg, false, probe, probe).unwrap() > 0.0);
}

#[test]
fn test_simple_cashflow_redemption_dividend_timebasket() {
    let d1 = Date::new(1, Month::March, 2022).unwrap();
    let d2 = Date::new(1, Month::June, 2022).unwrap();
    let d3 = Date::new(1, Month::September, 2022).unwrap();

    let cf = SimpleCashFlow::new(42.5, d1).unwrap();
    let red = Redemption::new(1000.0, d3).unwrap();
    let amort = AmortizingPayment::new(250.0, d2).unwrap();
    assert!((cf.amount(d1).unwrap() - 42.5).abs() < 1e-12);
    assert!((red.amount(d1).unwrap() - 1000.0).abs() < 1e-12);
    assert!((amort.amount(d1).unwrap() - 250.0).abs() < 1e-12);

    let fdiv = FixedDividend::new(2.5, d1);
    let frdiv = FractionalDividend::with_nominal(0.03, 100.0, d2);
    assert!((fdiv.amount(d1).unwrap() - 2.5).abs() < 1e-12);
    assert!((frdiv.amount(d1).unwrap() - 3.0).abs() < 1e-12);
    let divs = dividend_vector(&[d1, d2], &[1.25, 1.50]).unwrap();
    assert_eq!(divs.len(), 2);

    let mut basket = TimeBasket::from_dates_and_values(&[d1, d2], &[10.0, 20.0]).unwrap();
    assert_eq!(basket.len(), 2);
    let rebinned = basket.rebin(&[d1, d3]).unwrap();
    let total_rebinned = rebinned.get(d1).unwrap() + rebinned.get(d3).unwrap();
    assert!((total_rebinned - 30.0).abs() < 1e-12);
    basket.insert(d3, 5.0);
    assert!(basket.has_date(d3));
}

#[test]
#[expect(clippy::too_many_lines, reason = "digital coupon and replication test")]
fn test_digital_ibor_coupon_and_replication() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let dc = DayCounter::new(Actual360::new());
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::new(
            today,
            0.04,
            dc.clone(),
            Compounding::Continuous,
            Frequency::NoFrequency,
        )
        .unwrap(),
    );
    let vol: Arc<dyn OptionletVolatilityStructure> = Arc::new(ConstantOptionletVolatility::new(
        today,
        cal.clone(),
        BusinessDayConvention::Following,
        0.20,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
    ));
    let pricer: Arc<dyn FloatingRateCouponPricer> = Arc::new(BlackIborCouponPricer::new(Some(vol)));
    let index = Arc::new(
        USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(Arc::clone(&curve)))
            .unwrap()
            .into_ibor(),
    );

    let start = cal
        .advance(
            today,
            5,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end = start
        .checked_add_period(Period::new(2, TimeUnit::Years))
        .unwrap();
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(cal)
        .forwards()
        .build()
        .unwrap();

    let rep = DigitalReplication::new(ReplicationType::Central, 1e-4);
    let leg = DigitalIborLeg::new(sched.clone(), Arc::clone(&index))
        .with_notional(100_000.0)
        .with_call_strike(0.03)
        .with_long_call_option(Position::Long)
        .with_call_payoff(0.01)
        .with_replication(rep)
        .build()
        .unwrap();
    set_coupon_pricer(&leg, Arc::clone(&pricer)).unwrap();

    let npv = CashFlows::npv(&leg, &*curve, false, Some(today), Some(today), today).unwrap();
    assert!(npv > 0.0);

    let first_start = sched.date(2).unwrap();
    let first_end = sched.date(3).unwrap();
    let underlying = Arc::new(
        IborCoupon::new(
            first_end,
            100_000.0,
            first_start,
            first_end,
            Some(2),
            index,
            1.0,
            0.0,
            Some(first_start),
            Some(first_end),
            Some(dc),
            false,
            None,
            BusinessDayConvention::Following,
        )
        .unwrap(),
    );
    underlying.set_pricer(Some(pricer)).unwrap();
    let naked = DigitalIborCoupon::new(
        Arc::clone(&underlying),
        Some(0.03),
        Position::Long,
        true,
        Some(0.01),
        None,
        Position::Long,
        false,
        None,
        rep,
        true,
    )
    .unwrap();
    let full = DigitalIborCoupon::new(
        Arc::clone(&underlying),
        Some(0.03),
        Position::Long,
        true,
        Some(0.01),
        None,
        Position::Long,
        false,
        None,
        rep,
        false,
    )
    .unwrap();
    let r_naked = naked.rate(today).unwrap();
    let r_full = full.rate(today).unwrap();
    assert!(r_naked > 0.0 && r_naked < 0.01);
    assert!((r_full - (underlying.rate(today).unwrap() + r_naked)).abs() < 1e-12);
}

#[test]
fn test_overnight_and_bma_coupons() {
    let today = Date::new(15, Month::March, 2021).unwrap();
    let cal = Calendar::new(Target::new());
    let dc = DayCounter::new(Actual360::new());
    let curve: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::new(
            today,
            0.01,
            dc.clone(),
            Compounding::Continuous,
            Frequency::NoFrequency,
        )
        .unwrap(),
    );
    let eonia: Arc<OvernightIndex> =
        Arc::new(Eonia::with_forwarding(Some(Arc::clone(&curve))).into_overnight());

    let start = cal
        .advance(
            today,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end = cal
        .advance_period(
            start,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::ModifiedFollowing,
            false,
        )
        .unwrap();
    let sched = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(Period::new(6, TimeUnit::Months))
        .with_calendar(cal)
        .forwards()
        .build()
        .unwrap();

    let leg_comp = OvernightLeg::new(sched.clone(), Arc::clone(&eonia))
        .with_notional(1_000_000.0)
        .with_averaging_method(RateAveragingType::Compound)
        .build(None)
        .unwrap();
    let leg_avg = OvernightLeg::new(sched, Arc::clone(&eonia))
        .with_notional(1_000_000.0)
        .with_averaging_method(RateAveragingType::Simple)
        .build(None)
        .unwrap();

    let c_comp = leg_comp[0]
        .as_any()
        .downcast_ref::<OvernightIndexedCoupon>()
        .unwrap();
    let c_avg = leg_avg[0]
        .as_any()
        .downcast_ref::<OvernightIndexedCoupon>()
        .unwrap();
    assert!(c_comp.rate(today).unwrap() > c_avg.rate(today).unwrap());

    let _p_avg = ArithmeticAveragedOvernightIndexedCouponPricer::new(true);
    let p_blk = BlackCompoundingOvernightIndexedCouponPricer::new(None, false);
    assert!(p_blk.swaplet_rate(c_comp, today).unwrap() > 0.0);

    let bma_hist = FixingHistory::new();
    let bma_idx = Arc::new(BMAIndex::new(Some(Arc::clone(&curve))).with_fixing_history(bma_hist));
    let us_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond));
    let bma_sched = MakeSchedule::new()
        .from(Date::new(24, Month::March, 2021).unwrap())
        .to(Date::new(24, Month::September, 2021).unwrap())
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(us_cal)
        .forwards()
        .build()
        .unwrap();
    let bma_leg = AverageBMALeg::new(bma_sched, bma_idx)
        .with_notional(1_000_000.0)
        .with_payment_day_counter(dc)
        .build()
        .unwrap();
    assert_eq!(bma_leg.len(), 2);
    assert!(bma_leg[0].amount(today).unwrap() > 0.0);
}

#[test]
fn test_send_sync_bounds() {
    fn assert_send_sync<T: Send + Sync + ?Sized>() {}

    assert_send_sync::<dyn CashFlow>();
    assert_send_sync::<dyn Coupon>();
    assert_send_sync::<dyn FloatingRateCoupon>();
    assert_send_sync::<dyn FloatingRateCouponPricer>();
    assert_send_sync::<dyn rustingale_cashflows::InflationCoupon>();
    assert_send_sync::<dyn rustingale_cashflows::InflationCouponPricer>();
    assert_send_sync::<dyn rustingale_cashflows::EquityCashFlowPricer>();

    assert_send_sync::<Leg>();
    assert_send_sync::<SimpleCashFlow>();
    assert_send_sync::<Redemption>();
    assert_send_sync::<AmortizingPayment>();
    assert_send_sync::<FixedDividend>();
    assert_send_sync::<FractionalDividend>();
    assert_send_sync::<TimeBasket>();
    assert_send_sync::<FixedRateCoupon>();
    assert_send_sync::<IborCoupon>();
    assert_send_sync::<StubIborCoupon>();
    assert_send_sync::<FloatingCoupon>();
    assert_send_sync::<BlackIborCouponPricer>();
    assert_send_sync::<rustingale_cashflows::CappedFlooredCoupon>();
    assert_send_sync::<DigitalIborCoupon>();
    assert_send_sync::<DigitalReplication>();
    assert_send_sync::<OvernightIndexedCoupon>();
    assert_send_sync::<BlackCompoundingOvernightIndexedCouponPricer>();
    assert_send_sync::<ArithmeticAveragedOvernightIndexedCouponPricer>();
    assert_send_sync::<rustingale_cashflows::MultipleResetsCoupon>();
    assert_send_sync::<rustingale_cashflows::AverageBMACoupon>();
    assert_send_sync::<rustingale_cashflows::CmsCoupon>();
    assert_send_sync::<rustingale_cashflows::RangeAccrualFloatersCoupon>();
    assert_send_sync::<rustingale_cashflows::IndexedCashFlow>();
    assert_send_sync::<rustingale_cashflows::EquityCashFlow>();
    assert_send_sync::<rustingale_cashflows::EquityQuantoCashFlowPricer>();
    assert_send_sync::<rustingale_cashflows::YoYInflationCoupon>();
    assert_send_sync::<rustingale_cashflows::CappedFlooredYoYInflationCoupon>();
    assert_send_sync::<rustingale_cashflows::BlackYoYInflationCouponPricer>();
    assert_send_sync::<rustingale_cashflows::CPICoupon>();
    assert_send_sync::<rustingale_cashflows::CPICashFlow>();
    assert_send_sync::<rustingale_cashflows::ZeroInflationCashFlow>();
    assert_send_sync::<BorrowedZeroSpreadedTermStructure>();
}
