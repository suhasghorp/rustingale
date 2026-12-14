//! Regression tests for Layer 3 fixes in `rustingale-instruments`.

use rustingale_cashflows::FixedRateLeg;
use rustingale_core::{Compounding, OptionType, PlainVanillaPayoff};
use rustingale_instruments::{
    AverageType, BarrierOption, BarrierType, BasketPayoff, Bond, DiscreteAveragingAsianOption,
    DoubleBarrierOption, DoubleBarrierType,
};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Frequency,
    MakeSchedule, Month,
};

#[test]
fn bond_new_computes_maturity_from_sorted_coupons() {
    let cal = Calendar::new(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let issue = Date::new(15, Month::January, 2025).unwrap();
    let maturity = Date::new(15, Month::January, 2028).unwrap();

    let schedule = MakeSchedule::new()
        .from(issue)
        .to(maturity)
        .with_calendar(cal.clone())
        .with_frequency(Frequency::Annual)
        .unwrap()
        .with_convention(BusinessDayConvention::Unadjusted)
        .with_rule(DateGenerationRule::Forward)
        .build()
        .unwrap();

    let mut coupons = FixedRateLeg::new(schedule)
        .with_notionals(vec![100.0])
        .with_coupon_rate(0.05, dc, Compounding::Compounded, Frequency::Annual)
        .unwrap()
        .build()
        .unwrap();

    // Reverse coupon order so input is unsorted (last coupon is earliest).
    coupons.reverse();

    let bond = Bond::new(2, cal, Some(issue), coupons).unwrap();
    assert_eq!(bond.maturity_date(), Some(maturity));
}

#[test]
fn discrete_asian_option_sorts_dates_and_computes_averaging_without_extra_allocs() {
    let d1 = Date::new(15, Month::March, 2025).unwrap();
    let d2 = Date::new(15, Month::June, 2025).unwrap();
    let d3 = Date::new(15, Month::September, 2025).unwrap();
    let d4 = Date::new(15, Month::December, 2025).unwrap();
    let eval = Date::new(1, Month::July, 2025).unwrap();

    let payoff = PlainVanillaPayoff::new(OptionType::Call, 100.0);
    // Deliberately pass unsorted fixing dates.
    let opt = DiscreteAveragingAsianOption::with_past_fixings(
        AverageType::Arithmetic,
        vec![d4, d2, d3, d1],
        payoff,
        Exercise::european(d4),
        vec![102.0, 104.0],
    );

    assert_eq!(opt.fixing_dates(), &[d1, d2, d3, d4]);
    let avg = opt.averaging(eval).unwrap();
    assert_eq!(avg.past_fixings, 2);
    assert!((avg.running_accumulator - 206.0).abs() < 1e-12);
    assert_eq!(avg.fixing_dates, vec![d3, d4]);
}

#[test]
fn fallible_barrier_and_basket_constructors_validate_inputs() {
    let expiry = Date::new(15, Month::January, 2026).unwrap();
    let ex = Exercise::european(expiry);
    let payoff = PlainVanillaPayoff::new(OptionType::Call, 100.0);

    assert!(
        BarrierOption::try_new(BarrierType::DownOut, 0.0, 0.0, payoff, ex.clone()).is_err()
    );
    assert!(
        BarrierOption::try_new(BarrierType::DownOut, f64::NAN, 0.0, payoff, ex.clone()).is_err()
    );
    assert!(
        BarrierOption::try_new(BarrierType::DownOut, 80.0, f64::INFINITY, payoff, ex.clone())
            .is_err()
    );
    assert!(
        BarrierOption::try_new(BarrierType::DownOut, 80.0, 0.0, payoff, ex.clone()).is_ok()
    );

    assert!(
        DoubleBarrierOption::try_new(
            DoubleBarrierType::KnockOut,
            110.0,
            90.0,
            0.0,
            payoff,
            ex.clone(),
        )
        .is_err()
    );
    assert!(
        DoubleBarrierOption::try_new(
            DoubleBarrierType::KnockOut,
            0.0,
            120.0,
            0.0,
            payoff,
            ex.clone(),
        )
        .is_err()
    );
    assert!(
        DoubleBarrierOption::try_new(DoubleBarrierType::KnockOut, 80.0, 120.0, 0.0, payoff, ex)
            .is_ok()
    );

    assert!(BasketPayoff::try_equally_weighted(payoff, 0).is_err());
    let basket = BasketPayoff::try_equally_weighted(payoff, 4).unwrap();
    assert!(format!("{basket:?}").contains("BasketPayoff"));
}
