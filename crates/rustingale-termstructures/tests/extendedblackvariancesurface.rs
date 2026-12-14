//! Integration tests for `ExtendedBlackVarianceSurface`, `BlackVarianceCurve`,
//! `BlackVarianceSurface`, `ImpliedVolTermStructure`, and `FixedLocalVolSurface`,
//! matching `reference/QuantLib/test-suite/extendedblackvariancesurface.cpp`.

use rustingale_core::{Quote, Real, Result, SimpleQuote};
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::volatility::equityfx_surfaces::{
    BlackVarianceCurve, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTimeExtrapolation, ExtendedBlackVarianceSurface, ImpliedVolTermStructure,
};
use rustingale_termstructures::volatility::local_vol::{
    FixedLocalVolSurface, LocalConstantVol, LocalVolCurve, LocalVolTermStructure,
};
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
fn test_variances_at_nodes() {
    let today = Date::new(15, Month::September, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(NullCalendar::new());

    let dates = vec![
        today + Period::new(1, TimeUnit::Years),
        today + Period::new(2, TimeUnit::Years),
    ];
    let strikes = vec![90.0, 100.0, 110.0];

    let mut volatilities: Vec<Arc<dyn Quote>> = Vec::new();
    for i in 0..strikes.len() {
        for j in 0..dates.len() {
            volatilities.push(Arc::new(SimpleQuote::new(
                0.10 + 0.10 * (i as Real) + 0.01 * (j as Real),
            )));
        }
    }

    let surface = ExtendedBlackVarianceSurface::new(
        today,
        cal,
        &dates,
        strikes.clone(),
        volatilities,
        dc.clone(),
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();

    for (i, &k) in strikes.iter().enumerate() {
        for (j, &d) in dates.iter().enumerate() {
            let t = dc.year_fraction(today, d);
            let sigma = 0.10 + 0.10 * (i as Real) + 0.01 * (j as Real);
            let expected = t * sigma * sigma;
            let calculated = surface.black_variance(d, k, false).unwrap();
            assert!(
                (calculated - expected).abs() <= 1.0e-10,
                "failed to reproduce variance at strike {k}, t={t}: {calculated} vs {expected}"
            );
        }
    }
}

#[test]
fn test_extended_surface_quote_update_and_constant_extrapolation() {
    let today = Date::new(15, Month::September, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(NullCalendar::new());

    let dates = vec![
        today + Period::new(1, TimeUnit::Years),
        today + Period::new(2, TimeUnit::Years),
    ];
    let strikes = vec![90.0, 100.0, 110.0];

    let q_mid = Arc::new(MutableQuote::new(0.20));
    let mut volatilities: Vec<Arc<dyn Quote>> = Vec::new();
    for (i, _) in strikes.iter().enumerate() {
        for (j, _) in dates.iter().enumerate() {
            if i == 1 && j == 0 {
                volatilities.push(Arc::clone(&q_mid) as Arc<dyn Quote>);
            } else {
                volatilities.push(Arc::new(SimpleQuote::new(
                    0.10 + 0.10 * (i as Real) + 0.01 * (j as Real),
                )));
            }
        }
    }

    let mut surface = ExtendedBlackVarianceSurface::new(
        today,
        cal,
        &dates,
        strikes,
        volatilities,
        dc.clone(),
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
    )
    .unwrap();
    surface.enable_extrapolation();

    let v_before = surface.black_vol(dates[0], 100.0, false).unwrap();
    assert!((v_before - 0.20).abs() < 1e-12);

    q_mid.set_value(0.205);
    let v_after = surface.black_vol(dates[0], 100.0, false).unwrap();
    assert!((v_after - 0.205).abs() < 1e-12);

    // Constant strike extrapolation clamps below 90 to 90 and above 110 to 110
    assert!(
        (surface.black_vol(dates[0], 70.0, true).unwrap()
            - surface.black_vol(dates[0], 90.0, false).unwrap())
        .abs()
            < 1e-12
    );
    assert!(
        (surface.black_vol(dates[0], 150.0, true).unwrap()
            - surface.black_vol(dates[0], 110.0, false).unwrap())
        .abs()
            < 1e-12
    );
}

#[test]
fn test_black_variance_curve_surface_implied_and_local_vol() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(NullCalendar::new());

    let d1 = today + Period::new(6, TimeUnit::Months);
    let d2 = today + Period::new(1, TimeUnit::Years);
    let d3 = today + Period::new(2, TimeUnit::Years);
    let dates = vec![d1, d2, d3];

    let curve = Arc::new(
        BlackVarianceCurve::new(
            today,
            &dates,
            &[0.20, 0.22, 0.24],
            dc.clone(),
            true,
            BlackVolTimeExtrapolation::FlatVolatility,
        )
        .unwrap(),
    );
    assert!((curve.black_vol(d2, 100.0, false).unwrap() - 0.22).abs() < 1e-12);

    let local_curve = LocalVolCurve::new(Arc::clone(&curve));
    let lv = local_curve.local_vol(d2, 100.0, true).unwrap();
    assert!(lv > 0.20 && lv < 0.30);

    let local_const = LocalConstantVol::new(today, 0.21, dc.clone());
    assert!((local_const.local_vol(d2, 100.0, false).unwrap() - 0.21).abs() < 1e-12);

    let implied = ImpliedVolTermStructure::new(curve as Arc<dyn BlackVolTermStructure>, d1);
    assert_eq!(implied.reference_date(), d1);
    let fwd_vol = implied.black_vol(d2, 100.0, false).unwrap();
    assert!(fwd_vol > 0.20);

    let vols = Matrix::from_rows(&[&[0.25, 0.24, 0.23][..], &[0.20, 0.21, 0.22][..]]).unwrap();
    let surface = BlackVarianceSurface::new(
        today,
        cal,
        &dates,
        vec![90.0, 110.0],
        &vols,
        dc.clone(),
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
    )
    .unwrap();
    assert!((surface.black_vol(d2, 110.0, false).unwrap() - 0.21).abs() < 1e-12);

    let fixed_lv = FixedLocalVolSurface::from_dates(
        today,
        &dates,
        &[90.0, 110.0],
        vols,
        dc,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
    )
    .unwrap();
    assert!((fixed_lv.local_vol(d2, 90.0, false).unwrap() - 0.24).abs() < 1e-12);
    assert!((fixed_lv.local_vol(d2, 100.0, false).unwrap() - 0.225).abs() < 1e-12);
}

/// C++ extrapolates linearly at the surface's own times, whatever was asked
/// for, so its volatility jumps there.
#[test]
fn fixed_local_vol_extrapolates_alike_at_and_between_its_times() {
    let mut vols = Matrix::zeros(2, 2);
    for (j, vol) in [0.2, 0.3].into_iter().enumerate() {
        vols[(j, 0)] = vol;
        vols[(j, 1)] = vol;
    }
    let surface = |extrapolation| {
        FixedLocalVolSurface::from_times(
            Date::new(13, Month::March, 2020).unwrap(),
            &[1.0, 2.0],
            &[90.0, 110.0],
            vols.clone(),
            DayCounter::new(Actual365Fixed::new()),
            extrapolation,
            extrapolation,
        )
        .unwrap()
    };
    let constant = surface(BlackVarianceSurfaceExtrapolation::ConstantExtrapolation);
    let linear = surface(BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation);
    for t in [1.0, 1.001, 1.5, 2.0] {
        for (strike, flat, sloped) in [(70.0, 0.2, 0.1), (130.0, 0.3, 0.4)] {
            let vol = constant.local_vol_time(t, strike, true).unwrap();
            assert!((vol - flat).abs() < 1e-12, "constant, t={t}: {vol}");
            let vol = linear.local_vol_time(t, strike, true).unwrap();
            assert!((vol - sloped).abs() < 1e-12, "linear, t={t}: {vol}");
        }
    }
}
