//! Integration tests for `InterpolatedSmileSection`, `SabrSmileSection`,
//! `SabrInterpolatedSmileSection`, `AtmSmileSection`, `AtmAdjustedSmileSection`,
//! `SpreadedSmileSection`, `KahaleSmileSection`, `SviSmileSection`,
//! `SviInterpolatedSmileSection`, `ZabrSmileSection`, `ZabrInterpolatedSmileSection`,
//! and `AbcdCalibration`, matching `reference/QuantLib/test-suite/interpolatedsmilesection.cpp`.

use rustingale_core::{OptionType, Quote, Real, Result, SimpleQuote};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::interpolations::{
    Linear, ZabrShortMaturityLognormal, ZabrShortMaturityNormal,
};
use rustingale_termstructures::black_formula;
use rustingale_termstructures::volatility::smiles::{
    AbcdCalibration, AtmAdjustedSmileSection, AtmSmileSection, InterpolatedSmileSection,
    KahaleSmileSection, SabrInterpolatedSmileSection, SabrSmileSection, SpreadedSmileSection,
    SviInterpolatedSmileSection, SviSmileSection, ZabrInterpolatedSmileSection,
    ZabrLocalVolatility, ZabrSmileSection,
};
use rustingale_termstructures::volatility::{SmileSection, VolatilityType};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};
use std::sync::{Arc, RwLock};

fn linear_interp(x: Real, x1: Real, y1: Real, x2: Real, y2: Real) -> Real {
    if (x2 - x1).abs() < f64::EPSILON {
        y1
    } else {
        y1 + (y2 - y1) * ((x - x1) / (x2 - x1))
    }
}

fn assert_close_pct(calculated: f64, expected: f64, tol_pct: f64) {
    if expected == 0.0 {
        assert!(
            calculated.abs() <= tol_pct,
            "calculated {calculated} expected 0.0 within {tol_pct}"
        );
    } else {
        let rel_pct = ((calculated - expected).abs() / expected.abs()) * 100.0;
        assert!(
            rel_pct <= tol_pct,
            "calculated {calculated} vs expected {expected} (rel_pct={rel_pct}, tol_pct={tol_pct})"
        );
    }
}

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
fn test_interpolation_and_variance() {
    let expiry = 0.25_f64;
    let sqrt_t = expiry.sqrt();
    let strikes = vec![90.0, 100.0, 110.0];
    let std_devs = vec![0.20 * sqrt_t, 0.15 * sqrt_t, 0.18 * sqrt_t];
    let atm_level = 95.0;

    let section = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs.clone())
        .atm_level(atm_level)
        .build()
        .unwrap();

    let strike = 95.0;
    let v90 = std_devs[0] / sqrt_t;
    let v100 = std_devs[1] / sqrt_t;
    let expected_vol = linear_interp(strike, 90.0, v90, 100.0, v100);

    assert_close_pct(
        section.volatility_impl(strike).unwrap(),
        expected_vol,
        1e-12,
    );
    let expected_var = expected_vol * expected_vol * expiry;
    assert_close_pct(section.variance_impl(strike).unwrap(), expected_var, 1e-12);
}

#[test]
fn test_extrapolation_when_allowed() {
    let expiry = 0.25_f64;
    let sqrt_t = expiry.sqrt();
    let strikes = vec![90.0, 100.0, 110.0];
    let std_devs = vec![0.20 * sqrt_t, 0.15 * sqrt_t, 0.18 * sqrt_t];

    let section = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs.clone())
        .atm_level(95.0)
        .build()
        .unwrap();

    let v90 = std_devs[0] / sqrt_t;
    let v100 = std_devs[1] / sqrt_t;
    let strike_low = 80.0;
    let expected_low = linear_interp(strike_low, 90.0, v90, 100.0, v100);
    assert_close_pct(
        section.volatility_impl(strike_low).unwrap(),
        expected_low,
        1e-12,
    );

    let v110 = std_devs[2] / sqrt_t;
    let strike_high = 120.0;
    let expected_high = linear_interp(strike_high, 110.0, v110, 100.0, v100);
    assert_close_pct(
        section.volatility_impl(strike_high).unwrap(),
        expected_high,
        1e-12,
    );
}

#[test]
fn test_handles_update_propagates() {
    let expiry = 0.25_f64;
    let sqrt_t = expiry.sqrt();
    let strikes = vec![80.0, 90.0, 100.0];

    let q0 = Arc::new(MutableQuote::new(0.20 * sqrt_t));
    let q1 = Arc::new(MutableQuote::new(0.15 * sqrt_t));
    let q2 = Arc::new(MutableQuote::new(0.18 * sqrt_t));
    let atm = Arc::new(SimpleQuote::new(95.0));

    let section = InterpolatedSmileSection::from_time_with_quotes(
        expiry,
        strikes,
        vec![
            Arc::clone(&q0) as Arc<dyn Quote>,
            Arc::clone(&q1) as Arc<dyn Quote>,
            Arc::clone(&q2) as Arc<dyn Quote>,
        ],
        atm,
        &Linear,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
        false,
    )
    .unwrap();

    let v90 = q1.value().unwrap() / sqrt_t;
    let v100 = q2.value().unwrap() / sqrt_t;
    let expected_before = linear_interp(95.0, 90.0, v90, 100.0, v100);
    assert_close_pct(
        section.volatility_impl(95.0).unwrap(),
        expected_before,
        1e-12,
    );

    q1.set_value(0.20 * sqrt_t);
    let v90_after = q1.value().unwrap() / sqrt_t;
    let expected_after = linear_interp(95.0, 90.0, v90_after, 100.0, v100);
    assert_close_pct(
        section.volatility_impl(95.0).unwrap(),
        expected_after,
        1e-12,
    );
}

#[test]
fn test_flat_strike_extrapolation() {
    let expiry = 0.25_f64;
    let sqrt_t = expiry.sqrt();
    let strikes = vec![90.0, 100.0, 110.0];

    let q0 = Arc::new(MutableQuote::new(0.20 * sqrt_t));
    let q1 = Arc::new(MutableQuote::new(0.15 * sqrt_t));
    let q2 = Arc::new(MutableQuote::new(0.18 * sqrt_t));
    let atm = Arc::new(SimpleQuote::new(95.0));

    let section = InterpolatedSmileSection::from_time_with_quotes(
        expiry,
        strikes,
        vec![
            Arc::clone(&q0) as Arc<dyn Quote>,
            Arc::clone(&q1) as Arc<dyn Quote>,
            Arc::clone(&q2) as Arc<dyn Quote>,
        ],
        atm,
        &Linear,
        DayCounter::new(Actual365Fixed::new()),
        VolatilityType::ShiftedLognormal,
        0.0,
        true,
    )
    .unwrap();

    let v90 = q0.value().unwrap() / sqrt_t;
    assert_close_pct(section.volatility_impl(85.0).unwrap(), v90, 1e-12);

    let v110 = q2.value().unwrap() / sqrt_t;
    assert_close_pct(section.volatility_impl(120.0).unwrap(), v110, 1e-12);

    q0.set_value(0.21 * sqrt_t);
    let v90_after = q0.value().unwrap() / sqrt_t;
    assert_close_pct(section.volatility_impl(85.0).unwrap(), v90_after, 1e-12);
}

#[test]
fn test_error_throwing_when_non_sorted_strikes() {
    let expiry = 0.25_f64;
    let sqrt_t = expiry.sqrt();
    let strikes = vec![90.0, 110.0, 100.0];
    let std_devs = vec![0.20 * sqrt_t, 0.15 * sqrt_t, 0.18 * sqrt_t];

    let res = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs)
        .atm_level(95.0)
        .build();
    assert!(res.is_err());
}

#[test]
fn test_digital_option_price_at_large_strikes() {
    let expiry = 1.0_f64;
    let sqrt_t = expiry.sqrt();
    let vol = 0.20;
    let tol = 1e-4;
    let expected = CumulativeNormalDistribution::standard().value(-0.5 * vol * sqrt_t);

    for &atm_level in &[1.0e2, 1.0e3, 1.0e6, 1.0e11] {
        let strikes = vec![0.9 * atm_level, atm_level, 1.1 * atm_level];
        let std_devs = vec![vol * sqrt_t; 3];
        let section = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs)
            .atm_level(atm_level)
            .build()
            .unwrap();
        let calculated = section
            .digital_option_price(atm_level, OptionType::Call, 1.0, 1.0e-5)
            .unwrap();
        assert!(
            (calculated - expected).abs() <= tol,
            "strike={atm_level}: {calculated} vs {expected}"
        );
    }
}

#[test]
fn test_density_at_large_strikes() {
    let expiry = 1.0_f64;
    let sqrt_t = expiry.sqrt();
    let vol = 0.20;
    let tol = 1e-3;
    let d2 = -0.5 * vol * sqrt_t;
    let phi_d2 = NormalDistribution::standard().value(d2);

    for &atm_level in &[1.0e2, 2.5e3, 5.0e3, 3.8e4, 1.0e6, 1.0e11] {
        let strikes = vec![0.9 * atm_level, atm_level, 1.1 * atm_level];
        let std_devs = vec![vol * sqrt_t; 3];
        let section = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs)
            .atm_level(atm_level)
            .build()
            .unwrap();
        let calculated = section.density(atm_level, 1.0, 1.0e-4).unwrap();
        let expected = phi_d2 / (atm_level * vol * sqrt_t);
        assert!(calculated.is_finite());
        let rel_error = (calculated - expected).abs() / expected;
        assert!(
            rel_error <= tol,
            "strike={atm_level}: {calculated} vs {expected} (rel_error={rel_error})"
        );
    }
}

#[test]
fn test_density_honours_explicit_gap() {
    let expiry = 1.0_f64;
    let sqrt_t = expiry.sqrt();
    let vol = 0.20;
    let atm_level = 1.0e11;
    let gap = 1.0e10;

    let strikes = vec![0.9 * atm_level, atm_level, 1.1 * atm_level];
    let std_devs = vec![vol * sqrt_t; 3];
    let section = InterpolatedSmileSection::builder_from_time(expiry, strikes, std_devs)
        .atm_level(atm_level)
        .build()
        .unwrap();

    let calculated = section.density(atm_level, 1.0, gap).unwrap();
    let std_dev = vol * sqrt_t;
    let expected = (black_formula(
        OptionType::Call,
        atm_level - gap,
        atm_level,
        std_dev,
        1.0,
        0.0,
    )
    .unwrap()
        - 2.0 * black_formula(OptionType::Call, atm_level, atm_level, std_dev, 1.0, 0.0).unwrap()
        + black_formula(
            OptionType::Call,
            atm_level + gap,
            atm_level,
            std_dev,
            1.0,
            0.0,
        )
        .unwrap())
        / (gap * gap);
    let rel_error = (calculated - expected).abs() / expected;
    assert!(rel_error <= 1e-8, "rel_error={rel_error}");
}

#[test]
fn test_sabr_and_interpolated_sabr_smiles() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let expiry = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let fwd = 100.0;
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];

    let sabr = Arc::new(
        SabrSmileSection::from_date(
            expiry,
            fwd,
            &[0.2, 0.8, 0.4, -0.3],
            today,
            dc.clone(),
            0.0,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap(),
    );
    let sabr_vols: Vec<Real> = strikes
        .iter()
        .map(|&k| sabr.volatility(k).unwrap())
        .collect();
    let sabr_interp = SabrInterpolatedSmileSection::new(
        expiry,
        today,
        fwd,
        strikes.clone(),
        false,
        sabr.volatility(fwd).unwrap(),
        &sabr_vols,
        [Some(0.2), Some(0.8), Some(0.4), Some(-0.3)],
        [false, true, false, false],
        true,
        None,
        None,
        dc,
        0.0,
    )
    .unwrap();
    for (&k, &v) in strikes.iter().zip(sabr_vols.iter()) {
        assert!((sabr_interp.volatility(k).unwrap() - v).abs() < 1e-4);
    }
}

#[test]
fn test_atm_adjusted_and_spreaded_smiles() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let expiry = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let fwd = 100.0;
    let sabr: Arc<dyn SmileSection> = Arc::new(
        SabrSmileSection::from_date(
            expiry,
            fwd,
            &[0.2, 0.8, 0.4, -0.3],
            today,
            dc,
            0.0,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap(),
    );

    let atm_override = AtmSmileSection::new(Arc::clone(&sabr), Some(102.0));
    assert_eq!(atm_override.atm_level(), Some(102.0));
    assert!(
        (atm_override.volatility(100.0).unwrap() - sabr.volatility(100.0).unwrap()).abs() < 1e-12
    );

    let atm_adj = AtmAdjustedSmileSection::new(Arc::clone(&sabr), Some(102.0), true);
    assert!((atm_adj.volatility(102.0).unwrap() - sabr.volatility(100.0).unwrap()).abs() < 1e-12);

    let spreaded = SpreadedSmileSection::with_scalar_spread(Arc::clone(&sabr), 0.015);
    assert!(
        (spreaded.volatility(100.0).unwrap() - (sabr.volatility(100.0).unwrap() + 0.015)).abs()
            < 1e-12
    );
}

#[test]
fn test_kahale_smile_section() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let expiry = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let fwd = 100.0;
    let sabr: Arc<dyn SmileSection> = Arc::new(
        SabrSmileSection::from_date(
            expiry,
            fwd,
            &[0.2, 0.8, 0.4, -0.3],
            today,
            dc,
            0.0,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap(),
    );

    let kahale =
        KahaleSmileSection::new(sabr, Some(fwd), true, false, false, &[], 1.0e-3, None, None)
            .unwrap();
    let c_low = kahale.option_price(80.0, OptionType::Call, 1.0).unwrap();
    let c_mid = kahale.option_price(100.0, OptionType::Call, 1.0).unwrap();
    let c_hi = kahale.option_price(120.0, OptionType::Call, 1.0).unwrap();
    assert!(c_low > c_mid && c_mid > c_hi);
    assert!(c_low + c_hi - 2.0 * c_mid > 0.0);

    // Exact C++ markovfunctional::testKahaleSmileSection arbitrage-free case (atm = 0.05)
    let atm = 0.05_f64;
    let t = 1.0_f64;
    let k_grid: Vec<Real> = (1..=10).map(|i: i32| 0.01 * Real::from(i)).collect();
    let money: Vec<Real> = k_grid.iter().map(|&k| k / atm).collect();
    let calls: Vec<Real> = k_grid
        .iter()
        .map(|&k| black_formula(OptionType::Call, k, atm, 0.50 * t.sqrt(), 1.0, 0.0).unwrap())
        .collect();
    let std_devs: Vec<Real> = k_grid
        .iter()
        .zip(calls.iter())
        .map(|(&k, &c)| {
            rustingale_termstructures::black_formula_implied_std_dev(
                OptionType::Call,
                k,
                atm,
                c,
                1.0,
                0.0,
                None,
                1e-12,
                100,
            )
            .unwrap()
        })
        .collect();
    let src: Arc<dyn SmileSection> = Arc::new(
        InterpolatedSmileSection::builder_from_time(t, k_grid.clone(), std_devs)
            .atm_level(atm)
            .build()
            .unwrap(),
    );
    let ksec = KahaleSmileSection::new(
        Arc::clone(&src),
        Some(atm),
        false,
        false,
        false,
        &money,
        1.0e-5,
        None,
        None,
    )
    .unwrap();
    assert!((ksec.left_core_strike() - 0.01).abs() <= 1e-8);
    assert!((ksec.right_core_strike() - 0.10).abs() <= 1e-8);
    for &k in &k_grid {
        let p0 = src.option_price(k, OptionType::Call, 1.0).unwrap();
        let p1 = ksec.option_price(k, OptionType::Call, 1.0).unwrap();
        assert!((p0 - p1).abs() <= 1e-8);
    }
}

#[test]
fn test_svi_smile_sections() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let expiry = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let fwd = 100.0;
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];

    let svi =
        SviSmileSection::from_date(expiry, fwd, &[0.04, 0.1, 0.3, -0.4, 0.0], today, dc.clone())
            .unwrap();
    let svi_vols: Vec<Real> = strikes
        .iter()
        .map(|&k| svi.volatility(k).unwrap())
        .collect();
    let svi_interp = SviInterpolatedSmileSection::new(
        expiry,
        today,
        fwd,
        strikes.clone(),
        false,
        svi.volatility(fwd).unwrap(),
        &svi_vols,
        [Some(0.04), Some(0.1), Some(0.3), Some(-0.4), Some(0.0)],
        [false; 5],
        false,
        None,
        None,
        dc,
    )
    .unwrap();
    for (&k, &v) in strikes.iter().zip(svi_vols.iter()) {
        assert!((svi_interp.volatility(k).unwrap() - v).abs() < 5e-4);
    }
}

#[test]
fn test_zabr_smile_sections() {
    let today = Date::new(15, Month::January, 2026).unwrap();
    let expiry = today + Period::new(1, TimeUnit::Years);
    let dc = DayCounter::new(Actual365Fixed::new());
    let fwd = 100.0;
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];

    let zabr_params = [0.2, 0.8, 0.4, -0.3, 1.0];
    let zabr_ln = ZabrSmileSection::<ZabrShortMaturityLognormal>::from_date(
        expiry,
        fwd,
        &zabr_params,
        today,
        dc.clone(),
        &[],
        5,
    )
    .unwrap();
    let zabr_n = ZabrSmileSection::<ZabrShortMaturityNormal>::from_date(
        expiry,
        fwd,
        &zabr_params,
        today,
        dc.clone(),
        &[],
        5,
    )
    .unwrap();
    let zabr_lv = ZabrSmileSection::<ZabrLocalVolatility>::from_date(
        expiry,
        fwd,
        &zabr_params,
        today,
        dc.clone(),
        &[],
        3,
    )
    .unwrap();
    assert!(zabr_ln.volatility(100.0).unwrap() > 0.0);
    assert!(zabr_n.volatility(100.0).unwrap() > 0.0);
    assert!(zabr_lv.volatility(100.0).unwrap() > 0.0);

    let zabr_vols: Vec<Real> = strikes
        .iter()
        .map(|&k| zabr_ln.volatility(k).unwrap())
        .collect();
    let zabr_interp = ZabrInterpolatedSmileSection::<ZabrShortMaturityLognormal>::new(
        expiry,
        today,
        fwd,
        strikes,
        false,
        zabr_ln.volatility(fwd).unwrap(),
        &zabr_vols,
        [Some(0.2), Some(0.8), Some(0.4), Some(-0.3), Some(1.0)],
        [false, true, false, false, true],
        true,
        None,
        None,
        dc,
    )
    .unwrap();
    assert!(zabr_interp.rms_error().unwrap().unwrap() < 1e-3);
}

#[test]
fn test_abcd_calibration() {
    let times = vec![0.25, 0.5, 1.0, 2.0, 5.0];
    let target_vols = vec![0.14, 0.165, 0.185, 0.19, 0.18];
    let mut abcd_cal = AbcdCalibration::new(
        times,
        target_vols,
        -0.06,
        0.17,
        0.54,
        0.17,
        false,
        false,
        false,
        false,
        false,
        None,
        None,
    )
    .unwrap();
    abcd_cal.compute().unwrap();
    assert!(abcd_cal.error().unwrap() < 0.01);
}
