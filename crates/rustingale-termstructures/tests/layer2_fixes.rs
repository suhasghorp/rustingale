//! Regression tests for Layer 2 fixes in `rustingale-termstructures`.

use rustingale_core::{Compounding, Real, Result, Time, Volatility};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::{
    BlackVarianceTermStructure, BlackVolTermStructure, FlatForward, RelinkableYieldTermStructure,
    TermStructure, VolatilityTermStructure, YieldTermStructure, ZeroInflationCurve,
    ZeroInflationTermStructure, volatility::black_vol_term_structure::black_variance_vol_impl,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Date, DayCounter, Frequency, InterestRate, Month, Period, TimeUnit,
};
use std::sync::Arc;

#[test]
fn zero_inflation_rate_with_lag_interpolates_at_lagged_date() {
    let ref_date = Date::new(1, Month::January, 2025).unwrap();
    let base_date = Date::new(1, Month::October, 2024).unwrap();
    let obs_lag = Period::new(3, TimeUnit::Months);
    let dc = DayCounter::new(Actual365Fixed::new());

    let dates = vec![
        base_date,
        Date::new(1, Month::January, 2025).unwrap(),
        Date::new(1, Month::January, 2026).unwrap(),
    ];
    let rates = vec![0.02, 0.03, 0.05];
    let curve = ZeroInflationCurve::new(
        ref_date,
        dates,
        rates,
        Frequency::Monthly,
        dc,
        None,
    )
    .unwrap();

    // Query at mid-month 15 May 2025 with 3M lag -> d_lagged = 15 Feb 2025 (month = Feb 2025)
    let d = Date::new(15, Month::May, 2025).unwrap();
    let d_lagged = Date::new(15, Month::February, 2025).unwrap();
    let (p_start, p_end) =
        rustingale_termstructures::inflation_period(d_lagged, Frequency::Monthly).unwrap();
    let p_next = p_end.checked_add_days(1).unwrap();
    let t1 = curve.time_from_reference(p_start);
    let t2 = curve.time_from_reference(p_next);
    let z1 = curve.zero_rate_impl(t1).unwrap();
    let z2 = curve.zero_rate_impl(t2).unwrap();
    let expected =
        z1 + (z2 - z1) * (Date::days_between(p_start, d_lagged) / Date::days_between(p_start, p_next));

    let calculated = curve.zero_rate_with_lag(d, obs_lag, true, false).unwrap();
    assert!(
        (calculated - expected).abs() < 1e-12,
        "calculated {calculated} != expected {expected}"
    );

    // Date just past max_date (1 Jan 2026) whose d_lagged (15 Nov 2025) is within curve range
    let beyond_max = Date::new(15, Month::February, 2026).unwrap();
    assert!(
        curve
            .zero_rate_with_lag(beyond_max, obs_lag, true, false)
            .is_ok()
    );
}

#[derive(Debug, Clone)]
struct NegativeVarianceCurve {
    ref_date: Date,
    dc: DayCounter,
    extrapolate: bool,
}

impl Extrapolator for NegativeVarianceCurve {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }
    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }
    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for NegativeVarianceCurve {
    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn max_date(&self) -> Date {
        Date::max_date()
    }
    fn calendar(&self) -> &rustingale_time::Calendar {
        static CAL: std::sync::OnceLock<rustingale_time::Calendar> = std::sync::OnceLock::new();
        CAL.get_or_init(|| rustingale_time::Calendar::new(rustingale_time::calendars::NullCalendar::new()))
    }
}

impl VolatilityTermStructure for NegativeVarianceCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }
    fn min_strike(&self) -> Real {
        0.0
    }
    fn max_strike(&self) -> Real {
        Real::MAX
    }
}

impl BlackVolTermStructure for NegativeVarianceCurve {
    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }
    fn black_variance_impl(&self, _t: Time, _strike: Real) -> Result<Real> {
        Ok(-0.05)
    }
}

impl BlackVarianceTermStructure for NegativeVarianceCurve {}

#[test]
fn black_vol_rejects_negative_variance_cleanly() {
    let curve = NegativeVarianceCurve {
        ref_date: Date::new(15, Month::January, 2025).unwrap(),
        dc: DayCounter::new(Actual365Fixed::new()),
        extrapolate: false,
    };
    assert!(curve.black_vol_time(0.5, 100.0, false).is_err());
    assert!(curve.black_forward_vol_time(0.0, 0.0, 100.0, false).is_err());
}

#[test]
fn relinkable_yield_curve_delegates_metadata_atomically() {
    let ref1 = Date::new(15, Month::January, 2025).unwrap();
    let ref2 = Date::new(20, Month::January, 2025).unwrap();
    let target = Date::new(15, Month::January, 2026).unwrap();

    let c1 = Arc::new(
        FlatForward::continuous(ref1, 0.04, DayCounter::new(Actual365Fixed::new())).unwrap(),
    );
    let c2 =
        Arc::new(FlatForward::continuous(ref2, 0.06, DayCounter::new(Actual360::new())).unwrap());

    let handle = RelinkableYieldTermStructure::new(c1.clone());
    assert!(
        (handle.discount(target, false).unwrap() - c1.discount(target, false).unwrap()).abs()
            < 1e-14
    );

    handle.link_to(c2.clone());
    assert!(
        (handle.time_from_reference(target) - c2.time_from_reference(target)).abs() < 1e-14
    );
    assert!(
        (handle.discount(target, false).unwrap() - c2.discount(target, false).unwrap()).abs()
            < 1e-14
    );
}

#[test]
fn flat_forward_discount_matches_interest_rate_across_compounding() {
    let ref_date = Date::new(15, Month::January, 2025).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let t = 1.75;
    let r = 0.045;

    for (comp, freq) in [
        (Compounding::Continuous, Frequency::NoFrequency),
        (Compounding::Simple, Frequency::NoFrequency),
        (Compounding::Compounded, Frequency::Semiannual),
        (Compounding::Compounded, Frequency::Annual),
    ] {
        let curve = FlatForward::new(ref_date, r, dc.clone(), comp, freq).unwrap();
        let expected = InterestRate::new(r, dc.clone(), comp, freq)
            .unwrap()
            .discount_factor(t)
            .unwrap();
        let got = curve.discount_time(t, false).unwrap();
        assert!((got - expected).abs() < 1e-14, "{comp:?}: {got} != {expected}");
    }
}
