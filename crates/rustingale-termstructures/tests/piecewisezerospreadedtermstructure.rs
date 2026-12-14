//! Integration tests for `PiecewiseZeroSpreadedTermStructure`, ported from
//! `reference/QuantLib/test-suite/piecewisezerospreadedtermstructure.cpp`.

use rustingale_core::{Compounding, Quote, Rate, SimpleQuote};
use rustingale_math::interpolations::{
    BackwardFlat, BoundaryCondition, Cubic, DerivativeApprox, Extrapolator, ForwardFlat, Linear,
};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::bootstrap::BootstrapQuote;
use rustingale_termstructures::yields::{
    InterpolatedPiecewiseZeroSpreadedTermStructure, PiecewiseZeroSpreadedTermStructure,
    YieldTermStructure, ZeroCurve,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, TimeUnit,
};
use std::sync::Arc;

struct CommonVars {
    calendar: Calendar,
    day_count: DayCounter,
    compounding: Compounding,
    term_structure: Arc<dyn YieldTermStructure>,
    today: Date,
    settlement_date: Date,
}

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(Target::new());
        let settlement_days = 2;
        let today = Date::from_ymd(2009, Month::June, 9).unwrap();
        let compounding = Compounding::Continuous;
        let day_count = DayCounter::new(Actual360::new());
        let settlement_date = calendar
            .advance(
                today,
                settlement_days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();

        let ts = [13, 41, 75, 165, 256, 345, 524, 703];
        let r = [0.035, 0.033, 0.034, 0.034, 0.036, 0.037, 0.039, 0.040];
        let mut rates = vec![0.035];
        let mut dates = vec![settlement_date];
        for i in 0..8 {
            dates.push(
                calendar
                    .advance(
                        today,
                        ts[i],
                        TimeUnit::Days,
                        BusinessDayConvention::Following,
                        false,
                    )
                    .unwrap(),
            );
            rates.push(r[i]);
        }
        let term_structure: Arc<dyn YieldTermStructure> =
            Arc::new(ZeroCurve::new(dates, rates, day_count.clone()).unwrap());

        Self {
            calendar,
            day_count,
            compounding,
            term_structure,
            today,
            settlement_date,
        }
    }

    fn advance_days(&self, n: i32) -> Date {
        self.calendar
            .advance(
                self.today,
                n,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    }

    fn advance_months(&self, n: i32) -> Date {
        self.calendar
            .advance(
                self.today,
                n,
                TimeUnit::Months,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap()
    }
}

fn sq(val: Rate) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(val))
}

#[test]
fn test_flat_interpolation_left() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spreads = vec![spread1.clone(), spread2];

    let spread_dates = vec![vars.advance_months(8), vars.advance_months(15)];
    let interpolation_date = vars.advance_months(6);

    let spreaded = PiecewiseZeroSpreadedTermStructure::linear(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread1.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_flat_interpolation_right() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spreads = vec![spread1, spread2.clone()];

    let spread_dates = vec![vars.advance_months(8), vars.advance_months(15)];
    let interpolation_date = vars.advance_months(20);

    let mut spreaded = PiecewiseZeroSpreadedTermStructure::linear(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
    )
    .unwrap();
    spreaded.enable_extrapolation();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, true)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread2.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_linear_interpolation_multiple_spreads() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.02);
    let spread3 = sq(0.035);
    let spread4 = sq(0.04);
    let spreads = vec![spread1.clone(), spread2, spread3, spread4];

    let spread_dates = vec![
        vars.advance_days(90),
        vars.advance_days(150),
        vars.advance_months(30),
        vars.advance_months(40),
    ];
    let interpolation_date = vars.advance_days(120);

    let spreaded = PiecewiseZeroSpreadedTermStructure::linear(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread1.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_linear_interpolation() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spreads = vec![spread1, spread2];

    let spread_dates = vec![vars.advance_days(100), vars.advance_days(150)];
    let interpolation_date = vars.advance_days(120);

    let spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        vars.compounding,
        Frequency::NoFrequency,
        Linear,
    )
    .unwrap();

    let d0 = vars.advance_days(100);
    let d1 = vars.advance_days(150);
    let d2 = vars.advance_days(120);

    let m = (0.03 - 0.02) / vars.day_count.year_fraction(d0, d1);
    let expected_rate = m * vars.day_count.year_fraction(d0, d2) + 0.054;

    let t = vars
        .day_count
        .year_fraction(vars.settlement_date, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_forward_flat_interpolation() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spreads = vec![spread1.clone(), spread2];

    let spread_dates = vec![vars.advance_days(75), vars.advance_days(260)];
    let interpolation_date = vars.advance_days(100);

    let spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        vars.compounding,
        Frequency::NoFrequency,
        ForwardFlat,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread1.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_backward_flat_interpolation() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spread3 = sq(0.04);
    let spreads = vec![spread1, spread2.clone(), spread3];

    let spread_dates = vec![
        vars.advance_days(100),
        vars.advance_days(200),
        vars.advance_days(300),
    ];
    let interpolation_date = vars.advance_days(110);

    let spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        vars.compounding,
        Frequency::NoFrequency,
        BackwardFlat,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread2.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_default_interpolation() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.02);
    let spreads = vec![spread1.clone(), spread2];

    let spread_dates = vec![vars.advance_days(75), vars.advance_days(160)];
    let interpolation_date = vars.advance_days(100);

    let spreaded = PiecewiseZeroSpreadedTermStructure::linear(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + spread1.value().unwrap();

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_set_interpolation_factory() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spread3 = sq(0.01);
    let spreads = vec![spread1, spread2, spread3];

    let spread_dates = vec![
        vars.advance_months(8),
        vars.advance_months(15),
        vars.advance_months(25),
    ];
    let interpolation_date = vars.advance_months(11);

    let cubic = Cubic::new(
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    );

    let spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        vars.compounding,
        Frequency::NoFrequency,
        cubic,
    )
    .unwrap();

    let t = vars.day_count.year_fraction(vars.today, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();

    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + 0.026_065_770_863;

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}

#[test]
fn test_max_date() {
    let vars = CommonVars::new();

    let spread1 = sq(0.02);
    let spread2 = sq(0.03);
    let spreads = vec![spread1, spread2];

    let spread_dates = vec![vars.advance_months(8), vars.advance_months(15)];

    let spreaded = PiecewiseZeroSpreadedTermStructure::linear(
        vars.term_structure.clone(),
        spreads,
        spread_dates.clone(),
    )
    .unwrap();

    let max_date = spreaded.max_date();
    let expected_date = vars.term_structure.max_date().min(spread_dates[1]);

    assert_eq!(
        max_date, expected_date,
        "unable to reproduce max date: calculated={max_date:?}, expected={expected_date:?}"
    );
}

#[test]
fn test_quote_changing() {
    let vars = CommonVars::new();

    let spread1 = Arc::new(BootstrapQuote::new(0.02));
    let spread2 = Arc::new(BootstrapQuote::new(0.03));
    let spreads: Vec<Arc<dyn Quote>> = vec![spread1, spread2.clone()];

    let spread_dates = vec![vars.advance_days(100), vars.advance_days(150)];
    let interpolation_date = vars.advance_days(120);

    let spreaded = InterpolatedPiecewiseZeroSpreadedTermStructure::new(
        vars.term_structure.clone(),
        spreads,
        spread_dates,
        vars.compounding,
        Frequency::NoFrequency,
        BackwardFlat,
    )
    .unwrap();

    let t = vars
        .day_count
        .year_fraction(vars.settlement_date, interpolation_date);
    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();
    let tolerance = 1e-9;
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + 0.03;

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );

    spread2.set_value(0.025);

    let interpolated_zero_rate = spreaded
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate();
    let expected_rate = vars
        .term_structure
        .zero_rate_time(t, vars.compounding, Frequency::Annual, false)
        .unwrap()
        .rate()
        + 0.025;

    assert!(
        (interpolated_zero_rate - expected_rate).abs() <= tolerance,
        "unable to reproduce interpolated rate after quote update: calculated={interpolated_zero_rate}, expected={expected_rate}"
    );
}
