//! Integration tests for `PiecewiseBlackVarianceSurface`, `SabrVolTermStructure`,
//! `SviSmileSection`, `LocalVolSurface`, and `BlackVolSmileSection`, matching
//! `reference/QuantLib/test-suite/piecewiseblackvariancesurface.cpp`.

use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, Quote, Real, Result, SimpleQuote};
use rustingale_math::interpolations::{Extrapolator, Linear};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::equityfx_surfaces::{
    PiecewiseBlackVarianceSurface, SabrVolTermStructure,
};
use rustingale_termstructures::volatility::local_vol::{LocalVolSurface, LocalVolTermStructure};
use rustingale_termstructures::volatility::smiles::{
    InterpolatedSmileSection, SabrSmileSection, SviSmileSection,
};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVolSmileSection, BlackVolTermStructure, FlatSmileSection, SmileSection,
    VolatilityTermStructure, VolatilityType,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};
use std::sync::{Arc, RwLock};

#[derive(Debug)]
struct MutableQuote(RwLock<Real>);

impl MutableQuote {
    fn new(v: Real) -> Self {
        Self(RwLock::new(v))
    }

    fn set_value(&self, v: Real) {
        *self.0.write().unwrap() = v;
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
fn test_exact_repricing() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let d1 = today + Period::new(3, TimeUnit::Months);
    let d2 = today + Period::new(6, TimeUnit::Months);
    let d3 = today + Period::new(1, TimeUnit::Years);

    let dates = vec![d1, d2, d3];
    let sections: Vec<Arc<dyn SmileSection>> = vec![
        Arc::new(
            FlatSmileSection::from_date(
                d1,
                0.20,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
        Arc::new(
            FlatSmileSection::from_date(
                d2,
                0.25,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
        Arc::new(
            FlatSmileSection::from_date(
                d3,
                0.30,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
    ];

    let surface = PiecewiseBlackVarianceSurface::new(today, &dates, sections.clone(), dc).unwrap();
    let tol = 1.0e-12;
    let strike = 100.0;

    for (i, &d) in dates.iter().enumerate() {
        let expected = sections[i].variance(strike).unwrap();
        let calculated = surface.black_variance(d, strike, false).unwrap();
        assert!(
            (calculated - expected).abs() <= tol,
            "tenor {i}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_interpolation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let (vol1, vol2) = (0.20_f64, 0.30_f64);

    let dates = vec![d1, d2];
    let sections: Vec<Arc<dyn SmileSection>> = vec![
        Arc::new(
            FlatSmileSection::from_date(
                d1,
                vol1,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
        Arc::new(
            FlatSmileSection::from_date(
                d2,
                vol2,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
    ];

    let mut surface =
        PiecewiseBlackVarianceSurface::new(today, &dates, sections, dc.clone()).unwrap();
    surface.enable_extrapolation();

    let strike = 100.0;
    let t1 = dc.year_fraction(today, d1);
    let t2 = dc.year_fraction(today, d2);
    let var1 = vol1 * vol1 * t1;
    let var2 = vol2 * vol2 * t2;

    let t_mid = Real::midpoint(t1, t2);
    let d_mid = today + (t_mid * 365.0).round() as i32;
    let t_mid_actual = dc.year_fraction(today, d_mid);
    let alpha = (t_mid_actual - t1) / (t2 - t1);
    let expected_var = var1 + (var2 - var1) * alpha;
    let calculated = surface.black_variance(d_mid, strike, false).unwrap();
    let tol = 1.0e-12;
    assert!((calculated - expected_var).abs() <= tol);

    let d_early = today + Period::new(1, TimeUnit::Months);
    let t_early = dc.year_fraction(today, d_early);
    let expected_early = var1 * t_early / t1;
    let calculated_early = surface.black_variance(d_early, strike, false).unwrap();
    assert!((calculated_early - expected_early).abs() <= tol);
}

#[test]
fn test_black_vol_derivation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);

    let section: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d1,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let surface =
        PiecewiseBlackVarianceSurface::from_single_section(today, d1, section, dc.clone()).unwrap();

    let strike = 100.0;
    let var = surface.black_variance(d1, strike, false).unwrap();
    let t = dc.year_fraction(today, d1);
    let expected_vol = (var / t).sqrt();
    let calculated_vol = surface.black_vol(d1, strike, false).unwrap();
    assert!((calculated_vol - expected_vol).abs() <= 1.0e-12);
}

#[test]
fn test_extrapolation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let (vol1, vol2) = (0.20_f64, 0.30_f64);

    let dates = vec![d1, d2];
    let sections: Vec<Arc<dyn SmileSection>> = vec![
        Arc::new(
            FlatSmileSection::from_date(
                d1,
                vol1,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
        Arc::new(
            FlatSmileSection::from_date(
                d2,
                vol2,
                dc.clone(),
                today,
                None,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        ),
    ];

    let mut surface =
        PiecewiseBlackVarianceSurface::new(today, &dates, sections, dc.clone()).unwrap();
    surface.enable_extrapolation();

    let strike = 100.0;
    let t2 = dc.year_fraction(today, d2);
    let var2 = vol2 * vol2 * t2;

    let d_beyond = today + Period::new(2, TimeUnit::Years);
    let t_beyond = dc.year_fraction(today, d_beyond);
    let expected_var = var2 * t_beyond / t2;
    let tol = 1.0e-12;
    assert!((surface.black_variance(d_beyond, strike, true).unwrap() - expected_var).abs() <= tol);
    assert!((surface.black_vol(d_beyond, strike, true).unwrap() - vol2).abs() <= tol);
}

#[test]
fn test_observer_quote_propagation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let t1 = dc.year_fraction(today, d1);
    let sqrt_t = t1.sqrt();

    let strikes = vec![80.0, 100.0, 120.0];
    let q0 = Arc::new(MutableQuote::new(0.25 * sqrt_t));
    let q1 = Arc::new(MutableQuote::new(0.25 * sqrt_t));
    let q2 = Arc::new(MutableQuote::new(0.25 * sqrt_t));

    let section: Arc<dyn SmileSection> = Arc::new(
        InterpolatedSmileSection::from_time_with_quotes(
            t1,
            strikes,
            vec![
                Arc::clone(&q0) as Arc<dyn Quote>,
                Arc::clone(&q1) as Arc<dyn Quote>,
                Arc::clone(&q2) as Arc<dyn Quote>,
            ],
            Arc::new(SimpleQuote::new(100.0)),
            &Linear,
            dc.clone(),
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );

    let surface =
        PiecewiseBlackVarianceSurface::from_single_section(today, d1, section, dc).unwrap();
    let var_before = surface.black_variance(d1, 100.0, false).unwrap();
    assert!((var_before - 0.25 * 0.25 * t1).abs() < 1e-12);

    q1.set_value(0.30 * sqrt_t);
    let var_after = surface.black_variance(d1, 100.0, false).unwrap();
    assert!((var_after - 0.30 * 0.30 * t1).abs() < 1e-12);
}

#[test]
fn test_strike_dependence() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(1, TimeUnit::Years);
    let t1 = dc.year_fraction(today, d1);
    let sqrt_t = t1.sqrt();

    let strikes = vec![80.0, 100.0, 120.0];
    let std_devs = vec![0.30 * sqrt_t, 0.25 * sqrt_t, 0.20 * sqrt_t];

    let section: Arc<dyn SmileSection> = Arc::new(
        InterpolatedSmileSection::from_date(
            d1,
            strikes.clone(),
            &std_devs,
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );

    let surface =
        PiecewiseBlackVarianceSurface::from_single_section(today, d1, Arc::clone(&section), dc)
            .unwrap();
    for &k in &strikes {
        assert!(
            (surface.black_variance(d1, k, false).unwrap() - section.variance(k).unwrap()).abs()
                <= 1.0e-12
        );
    }
    assert!(
        surface.black_variance(d1, 80.0, false).unwrap()
            > surface.black_variance(d1, 120.0, false).unwrap()
    );
}

#[test]
fn test_multi_tenor_smile_interpolation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let t1 = dc.year_fraction(today, d1);
    let t2 = dc.year_fraction(today, d2);

    let strikes = vec![80.0, 100.0, 120.0];
    let s1 = Arc::new(
        InterpolatedSmileSection::from_date(
            d1,
            strikes.clone(),
            &[0.25 * t1.sqrt(), 0.20 * t1.sqrt(), 0.18 * t1.sqrt()],
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );
    let s2 = Arc::new(
        InterpolatedSmileSection::from_date(
            d2,
            strikes.clone(),
            &[0.35 * t2.sqrt(), 0.25 * t2.sqrt(), 0.20 * t2.sqrt()],
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );

    let surface = PiecewiseBlackVarianceSurface::new(
        today,
        &[d1, d2],
        vec![
            Arc::clone(&s1) as Arc<dyn SmileSection>,
            Arc::clone(&s2) as Arc<dyn SmileSection>,
        ],
        dc.clone(),
    )
    .unwrap();

    let d_mid = today + Period::new(9, TimeUnit::Months);
    let t_mid = dc.year_fraction(today, d_mid);
    let alpha = (t_mid - t1) / (t2 - t1);
    let tol = 1.0e-12;

    for &k in &strikes {
        let expected =
            s1.variance(k).unwrap() + (s2.variance(k).unwrap() - s1.variance(k).unwrap()) * alpha;
        assert!((surface.black_variance(d_mid, k, false).unwrap() - expected).abs() <= tol);
    }

    let var_80 = surface.black_variance(d_mid, 80.0, false).unwrap();
    let var_100 = surface.black_variance(d_mid, 100.0, false).unwrap();
    let var_120 = surface.black_variance(d_mid, 120.0, false).unwrap();
    assert!(var_80 > var_100 && var_100 > var_120);

    for &k in &strikes {
        let v1 = surface.black_variance(d1, k, false).unwrap();
        let v_mid = surface.black_variance(d_mid, k, false).unwrap();
        let v2 = surface.black_variance(d2, k, false).unwrap();
        assert!(v1 <= v_mid + tol);
        assert!(v_mid <= v2 + tol);
    }

    let dk = 1.0;
    for &k in &[85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0] {
        let w = surface.black_variance(d_mid, k, false).unwrap();
        let wp = surface.black_variance(d_mid, k + dk, false).unwrap();
        let wm = surface.black_variance(d_mid, k - dk, false).unwrap();
        let d2w = (wp + wm - 2.0 * w) / (dk * dk);
        assert!(d2w >= -1.0e-10);
    }
}

#[test]
fn test_make_from_grid() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);

    let strikes = vec![80.0, 100.0, 120.0];
    let black_vols =
        Matrix::from_rows(&[&[0.25, 0.30][..], &[0.20, 0.25][..], &[0.18, 0.20][..]]).unwrap();
    let dates = vec![d1, d2];

    let surface = PiecewiseBlackVarianceSurface::make_from_grid(
        today,
        &dates,
        &strikes,
        &black_vols,
        dc.clone(),
    )
    .unwrap();
    let tol = 1.0e-12;

    for (j, &d) in dates.iter().enumerate() {
        let t = dc.year_fraction(today, d);
        for (i, &k) in strikes.iter().enumerate() {
            let expected_var = black_vols[(i, j)] * black_vols[(i, j)] * t;
            assert!((surface.black_variance(d, k, false).unwrap() - expected_var).abs() <= tol);
        }
    }

    assert!(
        surface.black_variance(d1, 80.0, false).unwrap()
            > surface.black_variance(d1, 120.0, false).unwrap()
    );

    let t1 = dc.year_fraction(today, d1);
    let vol90 = Real::midpoint(black_vols[(0, 0)], black_vols[(1, 0)]);
    let expected_var90 = vol90 * vol90 * t1;
    assert!((surface.black_variance(d1, 90.0, false).unwrap() - expected_var90).abs() <= tol);

    let t2 = dc.year_fraction(today, d2);
    let d_mid = today + Period::new(9, TimeUnit::Months);
    let t_mid = dc.year_fraction(today, d_mid);
    let alpha = (t_mid - t1) / (t2 - t1);
    let var1_100 = black_vols[(1, 0)] * black_vols[(1, 0)] * t1;
    let var2_100 = black_vols[(1, 1)] * black_vols[(1, 1)] * t2;
    let expected_mid = var1_100 + (var2_100 - var1_100) * alpha;
    assert!((surface.black_variance(d_mid, 100.0, false).unwrap() - expected_mid).abs() <= tol);
}

#[test]
fn test_constructor_validation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);

    let s1: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d1,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let s2: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d2,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );

    assert!(PiecewiseBlackVarianceSurface::new(today, &[], vec![], dc.clone()).is_err());
    assert!(
        PiecewiseBlackVarianceSurface::new(today, &[d1, d2], vec![Arc::clone(&s1)], dc.clone())
            .is_err()
    );
    let s_today: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            today,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    assert!(
        PiecewiseBlackVarianceSurface::new(today, &[today], vec![s_today], dc.clone()).is_err()
    );
    assert!(
        PiecewiseBlackVarianceSurface::new(
            today,
            &[d2, d1],
            vec![Arc::clone(&s2), Arc::clone(&s1)],
            dc.clone()
        )
        .is_err()
    );
    assert!(
        PiecewiseBlackVarianceSurface::new(
            today,
            &[d1, d1],
            vec![Arc::clone(&s1), Arc::clone(&s1)],
            dc
        )
        .is_err()
    );
}

#[test]
fn test_make_from_grid_validation() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let dates = vec![d1];
    let strikes = vec![80.0, 100.0, 120.0];

    let wrong_rows = Matrix::from_elem(2, 1, 0.20);
    assert!(
        PiecewiseBlackVarianceSurface::make_from_grid(
            today,
            &dates,
            &strikes,
            &wrong_rows,
            dc.clone()
        )
        .is_err()
    );

    let wrong_cols = Matrix::from_elem(3, 2, 0.20);
    assert!(
        PiecewiseBlackVarianceSurface::make_from_grid(today, &dates, &strikes, &wrong_cols, dc)
            .is_err()
    );
}

#[test]
fn test_accessors() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);

    let s1: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d1,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let s2: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d2,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let surface =
        PiecewiseBlackVarianceSurface::new(today, &[d1, d2], vec![s1, s2], dc.clone()).unwrap();
    assert_eq!(surface.day_counter().name(), dc.name());
    assert_eq!(surface.max_date(), d2);
    assert_eq!(surface.min_strike(), QL_MIN_REAL);
    assert_eq!(surface.max_strike(), QL_MAX_REAL);
}

#[test]
fn test_zero_time_variance() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let s1: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d1,
            0.25,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let surface = PiecewiseBlackVarianceSurface::from_single_section(today, d1, s1, dc).unwrap();
    assert!((surface.black_variance(today, 100.0, false).unwrap() - 0.0).abs() < 1e-16);
}

#[test]
fn test_single_tenor_surface() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(1, TimeUnit::Years);
    let vol = 0.25;
    let t1 = dc.year_fraction(today, d1);
    let s1: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            d1,
            vol,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let mut surface =
        PiecewiseBlackVarianceSurface::from_single_section(today, d1, s1, dc.clone()).unwrap();
    surface.enable_extrapolation();

    let strike = 100.0;
    let var1 = vol * vol * t1;
    let tol = 1.0e-12;
    assert!((surface.black_variance(d1, strike, false).unwrap() - var1).abs() <= tol);

    let d_early = today + Period::new(3, TimeUnit::Months);
    let t_early = dc.year_fraction(today, d_early);
    assert!(
        (surface.black_variance(d_early, strike, false).unwrap() - var1 * t_early / t1).abs()
            <= tol
    );

    let d_late = today + Period::new(2, TimeUnit::Years);
    let t_late = dc.year_fraction(today, d_late);
    assert!(
        (surface.black_variance(d_late, strike, true).unwrap() - var1 * t_late / t1).abs() <= tol
    );
}

#[test]
fn test_ragged_strike_grids() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let t1 = dc.year_fraction(today, d1);
    let t2 = dc.year_fraction(today, d2);

    let strikes1 = vec![80.0, 100.0, 120.0];
    let s1 = Arc::new(
        InterpolatedSmileSection::from_date(
            d1,
            strikes1.clone(),
            &[0.30 * t1.sqrt(), 0.20 * t1.sqrt(), 0.18 * t1.sqrt()],
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );

    let strikes2 = vec![70.0, 90.0, 110.0, 130.0];
    let s2 = Arc::new(
        InterpolatedSmileSection::from_date(
            d2,
            strikes2.clone(),
            &[
                0.35 * t2.sqrt(),
                0.25 * t2.sqrt(),
                0.22 * t2.sqrt(),
                0.20 * t2.sqrt(),
            ],
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );

    let mut surface = PiecewiseBlackVarianceSurface::new(
        today,
        &[d1, d2],
        vec![
            Arc::clone(&s1) as Arc<dyn SmileSection>,
            Arc::clone(&s2) as Arc<dyn SmileSection>,
        ],
        dc.clone(),
    )
    .unwrap();

    let tol = 1.0e-12;
    for &k in &strikes1 {
        assert!(
            (surface.black_variance(d1, k, false).unwrap() - s1.variance(k).unwrap()).abs() <= tol
        );
    }
    for &k in &strikes2 {
        assert!(
            (surface.black_variance(d2, k, false).unwrap() - s2.variance(k).unwrap()).abs() <= tol
        );
    }

    let d_mid = today + Period::new(9, TimeUnit::Months);
    assert!(surface.black_variance(d_mid, 75.0, false).is_err());

    surface.enable_extrapolation();
    let t_mid = dc.year_fraction(today, d_mid);
    let alpha = (t_mid - t1) / (t2 - t1);
    let expected = s1.variance(75.0).unwrap()
        + (s2.variance(75.0).unwrap() - s1.variance(75.0).unwrap()) * alpha;
    assert!((surface.black_variance(d_mid, 75.0, false).unwrap() - expected).abs() <= tol);

    for &k in &[70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0] {
        let v1 = surface.black_variance(d1, k, true).unwrap();
        let v_mid = surface.black_variance(d_mid, k, true).unwrap();
        let v2 = surface.black_variance(d2, k, true).unwrap();
        assert!(v1 <= v_mid + tol);
        assert!(v_mid <= v2 + tol);
    }
}

#[test]
fn test_single_section_constructor() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let expiry = today + Period::new(6, TimeUnit::Months);
    let vol = 0.20;

    let smile: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            expiry,
            vol,
            dc.clone(),
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let mut surface =
        PiecewiseBlackVarianceSurface::from_single_section(today, expiry, smile, dc).unwrap();
    surface.enable_extrapolation();

    for (n, u) in [
        (1, TimeUnit::Months),
        (3, TimeUnit::Months),
        (6, TimeUnit::Months),
        (1, TimeUnit::Years),
        (2, TimeUnit::Years),
    ] {
        let d = today + Period::new(n, u);
        assert!((surface.black_vol(d, 100.0, true).unwrap() - vol).abs() <= 1.0e-12);
    }
}

#[test]
fn test_sabr_equivalence() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let (alpha, beta, nu, rho, s0, r) = (0.2, 0.8, 0.4, -0.3, 100.0, 0.05);
    let sabr_surface = SabrVolTermStructure::new(alpha, beta, nu, rho, s0, r, today, dc.clone());
    let tol = 1.0e-10;
    let strikes = [80.0, 90.0, 100.0, 110.0, 120.0];

    for (n, u) in [
        (3, TimeUnit::Months),
        (6, TimeUnit::Months),
        (1, TimeUnit::Years),
        (2, TimeUnit::Years),
    ] {
        let expiry = today + Period::new(n, u);
        let t = dc.year_fraction(today, expiry);
        let fwd = s0 * (r * t).exp();
        let smile: Arc<dyn SmileSection> = Arc::new(
            SabrSmileSection::from_time(
                t,
                fwd,
                &[alpha, beta, nu, rho],
                0.0,
                VolatilityType::ShiftedLognormal,
            )
            .unwrap(),
        );
        let adapter =
            PiecewiseBlackVarianceSurface::from_single_section(today, expiry, smile, dc.clone())
                .unwrap();

        for &strike in &strikes {
            let expected = sabr_surface.black_vol(expiry, strike, true).unwrap();
            let calculated = adapter.black_vol(expiry, strike, false).unwrap();
            assert!((calculated - expected).abs() <= tol);
        }
    }
}

#[test]
fn test_svi_smile_section() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let forward = 100.0;
    let expiry = today + Period::new(6, TimeUnit::Months);
    let t = dc.year_fraction(today, expiry);

    let svi_smile =
        Arc::new(SviSmileSection::from_time(t, forward, &[0.04, 0.1, 0.3, -0.4, 0.0]).unwrap());
    let surface = PiecewiseBlackVarianceSurface::from_single_section(
        today,
        expiry,
        Arc::clone(&svi_smile) as Arc<dyn SmileSection>,
        dc,
    )
    .unwrap();

    for &strike in &[80.0, 90.0, 100.0, 110.0, 120.0] {
        assert!(
            (svi_smile.volatility(strike).unwrap()
                - surface.black_vol(expiry, strike, false).unwrap())
            .abs()
                <= 1.0e-10
        );
    }

    let vol_low = surface.black_vol(expiry, 80.0, false).unwrap();
    let vol_atm = surface.black_vol(expiry, 100.0, false).unwrap();
    let vol_high = surface.black_vol(expiry, 120.0, false).unwrap();
    assert!((vol_low - vol_atm).abs() > 1.0e-6 || (vol_high - vol_atm).abs() > 1.0e-6);
}

#[test]
fn test_local_vol_from_sabr_smiles() {
    // The Dupire local volatilities alone; `testLocalVolFdPricingFromSabrSmiles`,
    // which prices with them, is in `rustingale-engines/tests`.
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let (s0, r, q) = (100.0, 0.03, 0.01);

    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap());

    let sabr_params = [0.3, 0.7, 0.4, -0.4];
    let tenors = [
        (3, TimeUnit::Months),
        (6, TimeUnit::Months),
        (1, TimeUnit::Years),
        (2, TimeUnit::Years),
    ];
    let mut dates = Vec::new();
    let mut smiles: Vec<Arc<dyn SmileSection>> = Vec::new();
    for &(n, u) in &tenors {
        let expiry = today + Period::new(n, u);
        let t = dc.year_fraction(today, expiry);
        let fwd = s0 * ((r - q) * t).exp();
        dates.push(expiry);
        smiles.push(Arc::new(
            SabrSmileSection::from_time(
                t,
                fwd,
                &sabr_params,
                0.0,
                VolatilityType::ShiftedLognormal,
            )
            .unwrap(),
        ));
    }

    let mut vol_surface = PiecewiseBlackVarianceSurface::new(today, &dates, smiles, dc).unwrap();
    vol_surface.enable_extrapolation();
    let vol_arc: Arc<dyn BlackVolTermStructure> = Arc::new(vol_surface);

    let local_vol = LocalVolSurface::new(vol_arc, r_ts, q_ts, s0);
    for (n, u) in [(6, TimeUnit::Months), (1, TimeUnit::Years)] {
        let expiry = today + Period::new(n, u);
        for &strike in &[90.0, 100.0, 110.0] {
            let lv = local_vol.local_vol(expiry, strike, true).unwrap();
            assert!(lv.is_finite() && lv > 0.01 && lv < 1.0, "lv={lv}");
        }
    }
}

#[test]
fn test_smile_section_from_black_vol_surface() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let flat_vol = 0.20;
    let const_vol: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        flat_vol,
        dc.clone(),
    ));
    let maturity = today + Period::new(1, TimeUnit::Years);
    let smile = BlackVolSmileSection::from_date(const_vol, maturity, false).unwrap();
    for &k in &[80.0, 100.0, 120.0] {
        assert!((smile.volatility(k).unwrap() - flat_vol).abs() <= 1.0e-12);
    }

    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    let t1 = dc.year_fraction(today, d1);
    let t2 = dc.year_fraction(today, d2);
    let std_devs1: Vec<Real> = [0.30, 0.25, 0.20, 0.22, 0.28]
        .iter()
        .map(|&v| v * t1.sqrt())
        .collect();
    let std_devs2: Vec<Real> = [0.28, 0.23, 0.19, 0.21, 0.26]
        .iter()
        .map(|&v| v * t2.sqrt())
        .collect();

    let s1: Arc<dyn SmileSection> = Arc::new(
        InterpolatedSmileSection::from_date(
            d1,
            strikes.clone(),
            &std_devs1,
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );
    let s2: Arc<dyn SmileSection> = Arc::new(
        InterpolatedSmileSection::from_date(
            d2,
            strikes.clone(),
            &std_devs2,
            Some(100.0),
            dc.clone(),
            &Linear,
            today,
            VolatilityType::ShiftedLognormal,
            0.0,
            false,
        )
        .unwrap(),
    );
    let surface = Arc::new(
        PiecewiseBlackVarianceSurface::new(
            today,
            &[d1, d2],
            vec![Arc::clone(&s1), Arc::clone(&s2)],
            dc,
        )
        .unwrap(),
    );

    let smile1 = PiecewiseBlackVarianceSurface::smile_section(&surface, d1, false).unwrap();
    assert!(Arc::ptr_eq(&smile1, &s1));
    let smile2 = PiecewiseBlackVarianceSurface::smile_section(&surface, d2, false).unwrap();
    assert!(Arc::ptr_eq(&smile2, &s2));

    for &k in &strikes {
        assert!(
            (surface.black_vol(d1, k, false).unwrap() - smile1.volatility(k).unwrap()).abs()
                <= 1.0e-12
        );
    }

    let d_mid = today + Period::new(9, TimeUnit::Months);
    let smile_mid = PiecewiseBlackVarianceSurface::smile_section(&surface, d_mid, false).unwrap();
    assert!(!Arc::ptr_eq(&smile_mid, &s1));
    assert!(!Arc::ptr_eq(&smile_mid, &s2));
    for &k in &strikes {
        assert!(
            (surface.black_vol(d_mid, k, false).unwrap() - smile_mid.volatility(k).unwrap()).abs()
                <= 1.0e-12
        );
    }
}
