//! Integration tests ported from QuantLib C++ `test-suite/multipleresetscoupons.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{
    AveragingMultipleResetsPricer, CashFlow, CashFlows, CompoundingMultipleResetsPricer, Coupon,
    FloatingRateCoupon, FloatingRateCouponPricer, IborCoupon, IborLeg, Leg, MultipleResetsCoupon,
    MultipleResetsLeg,
};
use rustingale_core::{Rate, Spread};
use rustingale_indexes::{
    Euribor1M, FixingHistory, IborIndex, Index, InterestRateIndex, RateAveragingType,
};
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

struct CommonVars {
    today: Date,
    calendar: Calendar,
    #[allow(dead_code)]
    day_count: DayCounter,
    business_convention: BusinessDayConvention,
    euribor: Arc<IborIndex>,
    euribor_curve: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let day_count = DayCounter::new(Actual365Fixed::new());
        let business_convention = BusinessDayConvention::ModifiedFollowing;

        let calendar = Calendar::new(Target::new());
        let today = calendar.adjust(
            Date::new(15, Month::March, 2021).unwrap(),
            BusinessDayConvention::Following,
        );

        let euribor_curve: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(today, 0.007, day_count.clone()).unwrap());

        let history = FixingHistory::new();
        let euribor = Euribor1M::with_forwarding(Some(Arc::clone(&euribor_curve)))
            .with_fixing_history(history)
            .into_ibor()
            .into_arc();

        euribor
            .add_fixing(Date::new(13, Month::January, 2021).unwrap(), 0.0077, false)
            .unwrap();
        euribor
            .add_fixing(Date::new(11, Month::February, 2021).unwrap(), 0.0075, false)
            .unwrap();
        euribor
            .add_fixing(Date::new(11, Month::March, 2021).unwrap(), 0.0073, false)
            .unwrap();

        Self {
            today,
            calendar,
            day_count,
            business_convention,
            euribor,
            euribor_curve,
        }
    }

    fn create_schedule(&self, start: Date, end: Date) -> Schedule {
        MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(self.euribor.tenor())
            .with_calendar(self.euribor.fixing_calendar())
            .with_convention(self.euribor.business_day_convention())
            .build()
            .unwrap()
    }

    fn create_ibor_leg(&self, schedule: Schedule, spread: Spread) -> Leg {
        IborLeg::new(schedule, Arc::clone(&self.euribor))
            .with_notional(1.0)
            .with_spread(spread)
            .with_ex_coupon_period(
                Period::new(2, TimeUnit::Days),
                self.calendar.clone(),
                self.business_convention,
                false,
            )
            .with_payment_lag(1)
            .with_fixing_days(self.euribor.fixing_days())
            .build()
            .unwrap()
    }

    fn create_multiple_resets_coupon(
        &self,
        schedule: &Schedule,
        rate_spread: Spread,
        averaging: RateAveragingType,
    ) -> Arc<MultipleResetsCoupon> {
        let payment_calendar = self.euribor.fixing_calendar();
        let payment_bdc = self.euribor.business_day_convention();
        let last_date = schedule.end_date().unwrap();
        let payment_date = payment_calendar
            .advance(last_date, 1, TimeUnit::Days, payment_bdc, false)
            .unwrap();
        let ex_coupon_date = payment_calendar
            .advance(payment_date, -2, TimeUnit::Days, payment_bdc, false)
            .unwrap();

        let cpn = Arc::new(
            MultipleResetsCoupon::new(
                payment_date,
                1.0,
                schedule,
                Some(self.euribor.fixing_days()),
                Arc::clone(&self.euribor),
                1.0,
                0.0,
                rate_spread,
                None,
                None,
                None,
                Some(ex_coupon_date),
            )
            .unwrap(),
        );
        let pricer: Arc<dyn FloatingRateCouponPricer> = match averaging {
            RateAveragingType::Compound => CompoundingMultipleResetsPricer::new().into_arc(),
            RateAveragingType::Simple => AveragingMultipleResetsPricer::new().into_arc(),
            _ => unreachable!("unhandled RateAveragingType"),
        };
        cpn.set_pricer(Some(pricer)).unwrap();
        cpn
    }

    fn create_multiple_resets_leg(&self, start: Date, end: Date) -> MultipleResetsLeg {
        let s = self.create_schedule(start, end);
        MultipleResetsLeg::new(s, Arc::clone(&self.euribor), 6)
            .unwrap()
            .with_notional(1.0)
            .with_ex_coupon_period(
                Period::new(2, TimeUnit::Days),
                self.calendar.clone(),
                self.business_convention,
                false,
            )
            .with_payment_lag(1)
            .with_fixing_days(2)
            .with_rate_spread(0.0)
            .with_coupon_spread(0.0)
            .with_averaging_method(RateAveragingType::Compound)
    }
}

#[test]
fn test_compounded_coupon_with_multiple_resets() {
    let vars = CommonVars::new();

    let start = vars
        .today
        .checked_sub_period(Period::new(2, TimeUnit::Months))
        .unwrap();
    let end = start
        .checked_add_period(Period::new(6, TimeUnit::Months))
        .unwrap();

    let spread = 0.001;
    let schedule = vars.create_schedule(start, end);

    let ibor_leg = vars.create_ibor_leg(schedule.clone(), spread);
    let test_cpn =
        vars.create_multiple_resets_coupon(&schedule, spread, RateAveragingType::Compound);

    let tolerance = 1.0e-14;
    let actual_payment = test_cpn.amount(vars.today).unwrap();

    let mut compound = 1.0;
    for cf in &ibor_leg {
        let cpn = cf.as_any().downcast_ref::<IborCoupon>().unwrap();
        let year_fraction = cpn.accrual_period();
        let fixing = vars
            .euribor
            .fixing(cpn.fixing_date().unwrap(), vars.today, false)
            .unwrap();
        compound *= 1.0 + year_fraction * (fixing + cpn.spread());
    }
    let expected_payment = compound - 1.0;

    assert!(
        (actual_payment - expected_payment).abs() <= tolerance,
        "unable to replicate compounded multiple-resets coupon payment: calculated={actual_payment}, expected={expected_payment}"
    );
}

#[test]
fn test_averaged_coupon_with_multiple_resets() {
    let vars = CommonVars::new();

    let start = vars
        .today
        .checked_sub_period(Period::new(2, TimeUnit::Months))
        .unwrap();
    let end = start
        .checked_add_period(Period::new(6, TimeUnit::Months))
        .unwrap();

    let spread = 0.001;
    let schedule = vars.create_schedule(start, end);

    let ibor_leg = vars.create_ibor_leg(schedule.clone(), spread);
    let test_cpn = vars.create_multiple_resets_coupon(&schedule, spread, RateAveragingType::Simple);

    let tolerance = 1.0e-14;
    let actual_payment = test_cpn.amount(vars.today).unwrap();

    let mut expected_payment = 0.0;
    for cf in &ibor_leg {
        let cpn = cf.as_any().downcast_ref::<IborCoupon>().unwrap();
        let year_fraction = cpn.accrual_period();
        let fixing: Rate = vars
            .euribor
            .fixing(cpn.fixing_date().unwrap(), vars.today, false)
            .unwrap();
        expected_payment += year_fraction * (fixing + cpn.spread());
    }

    assert!(
        (actual_payment - expected_payment).abs() <= tolerance,
        "unable to replicate averaged multiple-resets coupon payment: calculated={actual_payment}, expected={expected_payment}"
    );
}

#[test]
fn test_ex_coupon_cash_flow() {
    let vars = CommonVars::new();

    let start = vars
        .calendar
        .advance_period(
            vars.today,
            Period::new(-6, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let end = vars.today;
    let schedule = vars.create_schedule(start, end);

    let payment_calendar = vars.euribor.fixing_calendar();
    let payment_date = payment_calendar
        .advance(
            end,
            2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let ex_coupon_date = payment_calendar
        .advance(
            end,
            -2,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let cpn: Arc<dyn CashFlow> = Arc::new(
        MultipleResetsCoupon::new(
            payment_date,
            1.0,
            &schedule,
            Some(2),
            Arc::clone(&vars.euribor),
            1.0,
            0.0,
            0.0,
            None,
            None,
            None,
            Some(ex_coupon_date),
        )
        .unwrap()
        .with_pricer(CompoundingMultipleResetsPricer::new().into_arc())
        .unwrap(),
    );

    let leg = vec![cpn];
    let npv = CashFlows::npv(
        &leg,
        &*vars.euribor_curve,
        false,
        Some(vars.today),
        Some(vars.today),
        vars.today,
    )
    .unwrap();

    let tolerance = 1.0e-14;
    assert!(
        npv.abs() <= tolerance,
        "cash flow was expected to go ex-coupon: calculated={npv}, expected=0.0"
    );
}

#[test]
fn test_multiple_resets_leg_consistency_checks() {
    let vars = CommonVars::new();

    let start = Date::new(18, Month::March, 2021).unwrap();
    let end = Date::new(18, Month::March, 2031).unwrap();

    let valid_leg = vars.create_multiple_resets_leg(start, end).build().unwrap();
    let n = valid_leg.len();

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_notionals(vec![])
            .build()
            .is_err(),
        "expected error for empty notionals"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_notionals(vec![1.0; n + 1])
            .build()
            .is_err(),
        "expected error for too many notionals"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_fixing_days_vec(vec![2; n + 1])
            .build()
            .is_err(),
        "expected error for too many fixing days"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_gearing(0.0)
            .build()
            .is_err(),
        "expected error for zero gearing"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_gearings(vec![1.0; n + 1])
            .build()
            .is_err(),
        "expected error for too many gearings"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_coupon_spreads(vec![0.0; n + 1])
            .build()
            .is_err(),
        "expected error for too many coupon spreads"
    );

    assert!(
        vars.create_multiple_resets_leg(start, end)
            .with_rate_spreads(vec![0.0; n + 1])
            .build()
            .is_err(),
        "expected error for too many rate spreads"
    );
}

#[test]
fn test_multiple_resets_leg_regression() {
    let schedule = MakeSchedule::new()
        .from(Date::new(1, Month::August, 2024).unwrap())
        .to(Date::new(1, Month::August, 2025).unwrap())
        .with_frequency(Frequency::Monthly)
        .unwrap()
        .with_calendar(Target::new())
        .build()
        .unwrap();

    let resets_per_coupon = 3;
    let leg = MultipleResetsLeg::new(
        schedule,
        Euribor1M::new().into_ibor().into_arc(),
        resets_per_coupon,
    )
    .unwrap()
    .with_notional(100.0)
    .with_averaging_method(RateAveragingType::Compound)
    .build()
    .unwrap();

    for cf in &leg {
        let c = cf
            .as_any()
            .downcast_ref::<MultipleResetsCoupon>()
            .expect("expected MultipleResetsCoupon");
        assert_eq!(
            c.fixing_dates().len(),
            3,
            "Unexpected number of fixing dates ({}) in coupon paying on {}",
            c.fixing_dates().len(),
            c.date()
        );
    }
}
