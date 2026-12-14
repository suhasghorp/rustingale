//! Integration tests for `BlackVolatilitySurfaceDelta`, `BlackDeltaCalculator`,
//! and `Send + Sync` bounds across all new Equity/FX volatility, local vol,
//! smile section, and Andreasen-Huge types, matching
//! `reference/QuantLib/test-suite/blackvolsurfacedelta.cpp`.

use rustingale_core::{OptionType, Quote, SimpleQuote};
use rustingale_math::interpolations::{
    Extrapolator, ZabrShortMaturityLognormal, ZabrShortMaturityNormal,
};
use rustingale_math::matrix::Matrix;
use rustingale_termstructures::volatility::andreasen_huge::{
    AndreasenHugeCalibrationOption, AndreasenHugeCalibrationType, AndreasenHugeConfig,
    AndreasenHugeInterpolationType, AndreasenHugeLocalVolAdapter, AndreasenHugeVolatilityAdapter,
    AndreasenHugeVolatilityInterpl,
};
use rustingale_termstructures::volatility::equityfx_surfaces::{
    AtmType, BlackDeltaCalculator, BlackVarianceCurve, BlackVarianceSurface,
    BlackVarianceSurfaceExtrapolation, BlackVolTimeExtrapolation, BlackVolatilitySurfaceDelta,
    BlackVolatilitySurfaceDeltaConfig, DeltaType, ExtendedBlackVarianceSurface,
    ImpliedVolTermStructure, PiecewiseBlackVarianceSurface, SabrVolTermStructure,
    SmileInterpolationMethod,
};
use rustingale_termstructures::volatility::local_vol::{
    FixedLocalVolSurface, LocalConstantVol, LocalVolCurve, LocalVolSurface, LocalVolTermStructure,
};
use rustingale_termstructures::volatility::smiles::{
    AtmAdjustedSmileSection, AtmSmileSection, InterpolatedSmileSection, KahaleSmileSection,
    SabrInterpolatedSmileSection, SabrSmileSection, SmileSectionUtils, SpreadedSmileSection,
    SviInterpolatedSmileSection, SviInterpolation, SviSmileSection, ZabrInterpolatedSmileSection,
    ZabrLocalVolatility, ZabrSmileSection,
};
use rustingale_termstructures::volatility::{BlackVolTermStructure, SmileSection};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{TermStructure, black_formula};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};
use std::sync::Arc;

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

fn assert_send_sync<T: Send + Sync + ?Sized>() {}

#[test]
fn test_equityfx_vol_send_sync_bounds() {
    assert_send_sync::<dyn LocalVolTermStructure>();
    assert_send_sync::<BlackVolTimeExtrapolation>();
    assert_send_sync::<BlackVarianceCurve>();
    assert_send_sync::<BlackVarianceSurfaceExtrapolation>();
    assert_send_sync::<BlackVarianceSurface>();
    assert_send_sync::<ExtendedBlackVarianceSurface>();
    assert_send_sync::<ImpliedVolTermStructure>();
    assert_send_sync::<DeltaType>();
    assert_send_sync::<AtmType>();
    assert_send_sync::<BlackDeltaCalculator>();
    assert_send_sync::<SmileInterpolationMethod>();
    assert_send_sync::<BlackVolatilitySurfaceDeltaConfig>();
    assert_send_sync::<BlackVolatilitySurfaceDelta>();
    assert_send_sync::<PiecewiseBlackVarianceSurface>();
    assert_send_sync::<SabrVolTermStructure>();

    assert_send_sync::<LocalConstantVol>();
    assert_send_sync::<LocalVolCurve>();
    assert_send_sync::<LocalVolSurface>();
    assert_send_sync::<FixedLocalVolSurface>();

    assert_send_sync::<InterpolatedSmileSection>();
    assert_send_sync::<SabrSmileSection>();
    assert_send_sync::<SabrInterpolatedSmileSection>();
    assert_send_sync::<AtmSmileSection>();
    assert_send_sync::<AtmAdjustedSmileSection>();
    assert_send_sync::<SpreadedSmileSection>();
    assert_send_sync::<SmileSectionUtils>();
    assert_send_sync::<KahaleSmileSection>();
    assert_send_sync::<SviSmileSection>();
    assert_send_sync::<SviInterpolation>();
    assert_send_sync::<SviInterpolatedSmileSection>();
    assert_send_sync::<ZabrSmileSection<ZabrShortMaturityLognormal>>();
    assert_send_sync::<ZabrSmileSection<ZabrShortMaturityNormal>>();
    assert_send_sync::<ZabrSmileSection<ZabrLocalVolatility>>();
    assert_send_sync::<ZabrInterpolatedSmileSection<ZabrShortMaturityLognormal>>();

    assert_send_sync::<AndreasenHugeInterpolationType>();
    assert_send_sync::<AndreasenHugeCalibrationType>();
    assert_send_sync::<AndreasenHugeCalibrationOption>();
    assert_send_sync::<AndreasenHugeConfig>();
    assert_send_sync::<AndreasenHugeVolatilityInterpl>();
    assert_send_sync::<AndreasenHugeVolatilityAdapter>();
    assert_send_sync::<AndreasenHugeLocalVolAdapter>();
}

#[test]
fn test_black_vol_surface_delta_constant_vol() {
    let ref_date = Date::new(1, Month::January, 2010).unwrap();
    let const_vol = 0.10;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::new(Target::new());

    let dates = vec![
        Date::new(1, Month::January, 2011).unwrap(),
        Date::new(1, Month::January, 2012).unwrap(),
    ];
    let put_deltas = vec![-0.25];
    let call_deltas = vec![0.25];
    let black_vol_matrix = Matrix::from_elem(2, 2, const_vol);

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let dts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.011,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );
    let fts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.012,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );

    let surface = BlackVolatilitySurfaceDelta::new(
        ref_date,
        dates,
        put_deltas,
        call_deltas,
        false,
        &black_vol_matrix,
        dc,
        cal,
        spot,
        dts,
        fts,
    )
    .unwrap();

    for &t in &[0.25, 0.5, 1.0, 1.5, 2.0, 2.5, 10.0] {
        let mut k = 0.5;
        while k < 2.0 {
            let vol = surface.black_vol_time(t, k, false).unwrap();
            assert_close_pct(vol, const_vol, 1e-12);
            k += 0.05;
        }
    }
}

#[test]
fn test_black_vol_surface_delta_non_constant_vol() {
    let ref_date = Date::new(1, Month::January, 2010).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::new(Target::new());

    let vols = Matrix::from_rows(&[
        &[0.15, 0.13, 0.135][..],
        &[0.14, 0.11, 0.125][..],
        &[0.13, 0.10, 0.12][..],
        &[0.125, 0.095, 0.115][..],
    ])
    .unwrap();

    let dates = vec![
        ref_date + Period::new(1, TimeUnit::Months),
        ref_date + Period::new(6, TimeUnit::Months),
        ref_date + Period::new(1, TimeUnit::Years),
        ref_date + Period::new(2, TimeUnit::Years),
    ];
    let put_deltas = vec![-0.25];
    let call_deltas = vec![0.25];

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.18));
    let dts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.02,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );
    let fts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.035,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );

    let surface = BlackVolatilitySurfaceDelta::new(
        ref_date,
        dates,
        put_deltas,
        call_deltas,
        true,
        &vols,
        dc,
        cal,
        spot,
        dts,
        fts,
    )
    .unwrap();

    let atm_strike = 1.18;
    let smile_1m = surface
        .black_vol_smile(ref_date + Period::new(1, TimeUnit::Months))
        .unwrap();
    assert_close_pct(
        smile_1m.volatility(atm_strike).unwrap(),
        0.13010360399,
        1e-8,
    );

    let smile_15d = surface
        .black_vol_smile(ref_date + Period::new(15, TimeUnit::Days))
        .unwrap();
    assert_close_pct(
        smile_15d.volatility(atm_strike).unwrap(),
        0.13007226607,
        1e-8,
    );

    let smile_3m = surface
        .black_vol_smile(ref_date + Period::new(3, TimeUnit::Months))
        .unwrap();
    assert_close_pct(
        smile_3m.volatility(atm_strike).unwrap(),
        0.115077252583,
        1e-8,
    );

    let smile_6m = surface
        .black_vol_smile(ref_date + Period::new(6, TimeUnit::Months))
        .unwrap();
    assert_close_pct(smile_6m.volatility(1.10).unwrap(), 0.1411379628132, 1e-8);
    assert_close_pct(smile_6m.volatility(1.30).unwrap(), 0.136291154962, 1e-8);
}

struct DeltaSurfaceFixture {
    ref_date: Date,
    dc: DayCounter,
    cal: Calendar,
    dates: Vec<Date>,
    put_deltas: Vec<f64>,
    call_deltas: Vec<f64>,
    vols: Matrix,
    spot: Arc<dyn Quote>,
    dts: Arc<dyn YieldTermStructure>,
    fts: Arc<dyn YieldTermStructure>,
}

fn delta_surface_fixture() -> DeltaSurfaceFixture {
    let ref_date = Date::new(1, Month::January, 2010).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::new(Target::new());
    let vols = Matrix::from_rows(&[
        &[0.15, 0.13, 0.135][..],
        &[0.14, 0.11, 0.125][..],
        &[0.13, 0.10, 0.12][..],
        &[0.125, 0.095, 0.115][..],
    ])
    .unwrap();
    let dates = vec![
        ref_date + Period::new(1, TimeUnit::Months),
        ref_date + Period::new(6, TimeUnit::Months),
        ref_date + Period::new(1, TimeUnit::Years),
        ref_date + Period::new(2, TimeUnit::Years),
    ];
    let put_deltas = vec![-0.25];
    let call_deltas = vec![0.25];
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.18));
    let dts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.02,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );
    let fts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::from_settlement_days(
            ref_date,
            0,
            cal.clone(),
            0.035,
            dc.clone(),
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::Annual,
        )
        .unwrap(),
    );
    DeltaSurfaceFixture {
        ref_date,
        dc,
        cal,
        dates,
        put_deltas,
        call_deltas,
        vols,
        spot,
        dts,
        fts,
    }
}

#[test]
fn test_time_extrapolation() {
    let DeltaSurfaceFixture {
        ref_date,
        dc,
        cal,
        dates,
        put_deltas,
        call_deltas,
        vols,
        spot,
        dts,
        fts,
    } = delta_surface_fixture();
    let atm_strike = 1.18;
    let d2y = ref_date + Period::new(2, TimeUnit::Years);
    let d3y = ref_date + Period::new(3, TimeUnit::Years);

    let make_extrap_surface = |time_extrapolation| {
        let cfg = BlackVolatilitySurfaceDeltaConfig {
            delta_type: DeltaType::Spot,
            atm_type: AtmType::AtmSpot,
            time_extrapolation,
            ..Default::default()
        };
        BlackVolatilitySurfaceDelta::with_config(
            ref_date,
            dates.clone(),
            put_deltas.clone(),
            call_deltas.clone(),
            true,
            &vols,
            dc.clone(),
            cal.clone(),
            Arc::clone(&spot),
            Arc::clone(&dts),
            Arc::clone(&fts),
            cfg,
        )
        .unwrap()
    };

    for time_extrap in [
        BlackVolTimeExtrapolation::FlatVolatility,
        BlackVolTimeExtrapolation::LinearVariance,
        BlackVolTimeExtrapolation::UseInterpolator,
    ] {
        let mut s = make_extrap_surface(time_extrap);
        if time_extrap == BlackVolTimeExtrapolation::UseInterpolator {
            s.enable_extrapolation();
        }
        assert_close_pct(s.black_vol(d2y, atm_strike, false).unwrap(), 0.095, 1e-8);
        assert_close_pct(
            s.black_vol(d2y, atm_strike - 0.1, false).unwrap(),
            0.11684859871,
            1e-8,
        );
        assert_close_pct(
            s.black_vol(d2y, atm_strike + 0.1, false).unwrap(),
            0.11438709864,
            1e-8,
        );
        let (exp_atm_3y, exp_low_3y, exp_hi_3y) = match time_extrap {
            BlackVolTimeExtrapolation::FlatVolatility => (0.095, 0.11684859871, 0.11438709864),
            _ => (0.09327379053, 0.11174756764, 0.11128755593),
        };
        assert_close_pct(
            s.black_vol(d3y, atm_strike, false).unwrap(),
            exp_atm_3y,
            1e-8,
        );
        assert_close_pct(
            s.black_vol(d3y, atm_strike - 0.1, false).unwrap(),
            exp_low_3y,
            1e-8,
        );
        assert_close_pct(
            s.black_vol(d3y, atm_strike + 0.1, false).unwrap(),
            exp_hi_3y,
            1e-8,
        );
    }
}

#[test]
fn test_smile_interpolation() {
    let DeltaSurfaceFixture {
        ref_date,
        dc,
        cal,
        dates,
        put_deltas,
        call_deltas,
        vols,
        spot,
        dts,
        fts,
    } = delta_surface_fixture();
    let atm_strike = 1.18;
    let d6m = ref_date + Period::new(6, TimeUnit::Months);

    let check_method = |method: SmileInterpolationMethod, expected: [f64; 7]| {
        let cfg = BlackVolatilitySurfaceDeltaConfig {
            delta_type: DeltaType::Spot,
            atm_type: AtmType::AtmSpot,
            interpolation_method: method,
            time_extrapolation: BlackVolTimeExtrapolation::FlatVolatility,
            ..Default::default()
        };
        let s = BlackVolatilitySurfaceDelta::with_config(
            ref_date,
            dates.clone(),
            put_deltas.clone(),
            call_deltas.clone(),
            true,
            &vols,
            dc.clone(),
            cal.clone(),
            Arc::clone(&spot),
            Arc::clone(&dts),
            Arc::clone(&fts),
            cfg,
        )
        .unwrap();
        let smile = s.black_vol_smile(d6m).unwrap();
        let strikes = [
            atm_strike,
            atm_strike - 0.1,
            atm_strike + 0.1,
            smile.min_strike() - 0.1,
            smile.max_strike() + 0.1,
            smile.min_strike() - 0.5,
            smile.max_strike() + 0.5,
        ];
        for (k, exp) in strikes.into_iter().zip(expected) {
            assert_close_pct(smile.volatility(k).unwrap(), exp, 1e-8);
        }
    };

    check_method(
        SmileInterpolationMethod::Linear,
        [
            0.11,
            0.14882625471,
            0.13265179475,
            0.17882625471,
            0.14765179475,
            0.33413127354,
            0.23825897375,
        ],
    );
    check_method(
        SmileInterpolationMethod::NaturalCubic,
        [
            0.11,
            0.15285738778,
            0.13548210924,
            0.16572286711,
            0.13314942082,
            0.0,
            0.0,
        ],
    );
    check_method(
        SmileInterpolationMethod::FinancialCubic,
        [
            0.11,
            0.15285738778,
            0.13548210924,
            0.16572286711,
            0.13314942082,
            0.0,
            0.0,
        ],
    );
    check_method(
        SmileInterpolationMethod::CubicSpline,
        [
            0.11,
            0.15226345029,
            0.13619688725,
            0.16765348886,
            0.12948693808,
            0.0,
            0.0,
        ],
    );
}

#[test]
fn test_smile_section_with_atm_level() {
    let ref_date = Date::new(1, Month::January, 2010).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::new(Target::new());

    let dates = vec![
        Date::new(1, Month::January, 2011).unwrap(),
        Date::new(1, Month::January, 2012).unwrap(),
    ];
    let put_deltas = vec![-0.25];
    let call_deltas = vec![0.25];
    let vol_matrix = Matrix::from_elem(2, 2, 0.10);

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let dts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.011, dc.clone()).unwrap());
    let fts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.012, dc.clone()).unwrap());

    let surface = Arc::new(
        BlackVolatilitySurfaceDelta::new(
            ref_date,
            dates,
            put_deltas,
            call_deltas,
            false,
            &vol_matrix,
            dc,
            cal,
            spot.clone(),
            dts.clone(),
            fts.clone(),
        )
        .unwrap(),
    );

    let maturity = Date::new(1, Month::July, 2011).unwrap();
    let smile = BlackVolatilitySurfaceDelta::smile_section(&surface, maturity, false).unwrap();

    let expected_fwd = spot.value().unwrap() * fts.discount(maturity, false).unwrap()
        / dts.discount(maturity, false).unwrap();
    let atm = smile.atm_level().unwrap();
    let tol = 1.0e-12;
    assert!(
        (atm - expected_fwd).abs() <= tol,
        "atm mismatch: {atm} vs {expected_fwd}"
    );

    let df = dts.discount(maturity, false).unwrap();
    let call_price = smile
        .option_price(expected_fwd, OptionType::Call, df)
        .unwrap();
    let t = surface.time_from_reference(maturity);
    let vol = smile.volatility(expected_fwd).unwrap();
    let expected_call = black_formula(
        OptionType::Call,
        expected_fwd,
        expected_fwd,
        vol * t.sqrt(),
        df,
        0.0,
    )
    .unwrap();
    assert!(
        (call_price - expected_call).abs() <= tol,
        "option_price mismatch: {call_price} vs {expected_call}"
    );
}
