//! Integration tests mirroring `test-suite/volatilitymodels.cpp` plus Garman–Klass
//! and `Send + Sync` coverage.

use rustingale_core::{IntervalPrice, Real, Result, Volatility};
use rustingale_models::volatility::{
    ConstantEstimator, Garch11, Garch11Mode, GarmanKlassSigma1, GarmanKlassSigma3,
    GarmanKlassSigma4, GarmanKlassSigma5, GarmanKlassSigma6, GarmanKlassSimpleSigma,
    LocalVolatilityEstimator, ParkinsonSigma, SimpleLocalEstimator, VolatilityCompositor,
};
use rustingale_time::{Date, Month, TimeSeries};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn volatility_types_are_send_sync() {
    assert_send_sync::<SimpleLocalEstimator>();
    assert_send_sync::<ConstantEstimator>();
    assert_send_sync::<GarmanKlassSimpleSigma>();
    assert_send_sync::<ParkinsonSigma>();
    assert_send_sync::<GarmanKlassSigma4>();
    assert_send_sync::<GarmanKlassSigma5>();
    assert_send_sync::<GarmanKlassSigma1>();
    assert_send_sync::<GarmanKlassSigma3>();
    assert_send_sync::<GarmanKlassSigma6>();
    assert_send_sync::<Garch11Mode>();
    assert_send_sync::<Garch11>();
}

#[test]
fn test_construction() -> Result<()> {
    let mut ts = TimeSeries::<Real>::new();
    ts.insert(Date::from_ymd(2005, Month::March, 25)?, 1.2);
    ts.insert(Date::from_ymd(2005, Month::March, 29)?, 2.3);
    ts.insert(Date::from_ymd(2005, Month::March, 15)?, 0.3);

    let sle = SimpleLocalEstimator::new(1.0 / 360.0)?;
    let locale = sle.calculate(&ts)?;
    assert_eq!(locale.len(), 2);

    let ce = ConstantEstimator::new(1)?;
    let sv = ce.calculate(&locale)?;
    assert_eq!(sv.len(), 1);
    let expected_first_local = (1.2_f64 / 0.3_f64).ln().abs() * 360.0_f64.sqrt();
    let expected_sv = (0.5_f64 * expected_first_local * expected_first_local).sqrt();
    let sv_val = sv
        .values()
        .first()
        .copied()
        .ok_or_else(|| rustingale_core::QlError::MissingData("missing sv".into()))?;
    assert!((sv_val - expected_sv).abs() < 1e-12);
    Ok(())
}

#[test]
fn test_garman_klass_estimators() -> Result<()> {
    let mut ts = TimeSeries::<IntervalPrice>::new();
    let d1 = Date::from_ymd(2024, Month::January, 2)?;
    let d2 = Date::from_ymd(2024, Month::January, 3)?;
    ts.insert(d1, IntervalPrice::new(100.0, 102.0, 105.0, 98.0));
    ts.insert(d2, IntervalPrice::new(101.0, 103.0, 106.0, 99.5));

    let yf = 1.0 / 252.0;
    let simple = GarmanKlassSimpleSigma::new(yf)?.calculate(&ts)?;
    let parkinson = ParkinsonSigma::new(yf)?.calculate(&ts)?;
    let s4 = GarmanKlassSigma4::new(yf)?.calculate(&ts)?;
    let s5 = GarmanKlassSigma5::new(yf)?.calculate(&ts)?;
    let s1 = GarmanKlassSigma1::new(yf, 0.25)?.calculate(&ts)?;
    let s3 = GarmanKlassSigma3::new(yf, 0.25)?.calculate(&ts)?;
    let s6 = GarmanKlassSigma6::new(yf, 0.25)?.calculate(&ts)?;

    assert_eq!(simple.len(), 2);
    assert_eq!(parkinson.len(), 2);
    assert_eq!(s4.len(), 2);
    assert_eq!(s5.len(), 2);
    assert_eq!(s1.len(), 1);
    assert_eq!(s3.len(), 1);
    assert_eq!(s6.len(), 1);

    for v in simple
        .values()
        .into_iter()
        .chain(parkinson.values())
        .chain(s4.values())
        .chain(s5.values())
        .chain(s1.values())
        .chain(s3.values())
        .chain(s6.values())
    {
        let _: Volatility = v;
        assert!(v.is_finite() && v > 0.0);
    }
    Ok(())
}
