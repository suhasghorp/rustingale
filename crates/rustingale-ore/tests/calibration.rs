#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! Swaption and FX calibration tests ported from `QuantExt/test/crossassetmodel.cpp`.

use rustingale_core::{Real, SimpleQuote};
use rustingale_currencies::{EURCurrency, GBPCurrency, USDCurrency};
use rustingale_indexes::{Euribor, GBPLibor, USDLibor};
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::{Matrix, SalvagingAlgorithm};
use rustingale_models::calibration::{CalibrationErrorType, CalibrationHelper};
use rustingale_models::shortrate::swaption_helper::{SwaptionHelper, SwaptionHelperTerms};
use rustingale_termstructures::{FlatForward, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};
use std::sync::Arc;

use rustingale_ore::models::cross_asset_model::{
    AssetType, CamParametrization, CrossAssetModel, Discretization, SharedCrossAssetModel,
};
use rustingale_ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale_ore::models::ir_lgm1f::IrLgm1fPiecewiseConstantParametrization;
use rustingale_ore::models::ir_model::IrMeasure;
use rustingale_ore::pricing_engines::analytic_cc_lgm_fx_option_engine::AnalyticCcLgmFxOptionEngine;
use rustingale_ore::pricing_engines::analytic_lgm_swaption_engine::{
    AnalyticLgmSwaptionEngine, FloatSpreadMapping,
};
use rustingale_ore::pricing_engines::fx_eq_option_helper::FxEqOptionHelper;

struct CalibrationFixture {
    ref_date: Date,
    volstepdates: Vec<Date>,
    volstepdates_fx: Vec<Date>,
    eur_yts: Arc<dyn YieldTermStructure>,
    usd_yts: Arc<dyn YieldTermStructure>,
    gbp_yts: Arc<dyn YieldTermStructure>,
    fx_eur_usd: Arc<SimpleQuote>,
    fx_eur_gbp: Arc<SimpleQuote>,
    shared_cam: SharedCrossAssetModel,
}

#[expect(clippy::too_many_lines, reason = "5-factor calibration fixture")]
fn build_calibration_fixture() -> CalibrationFixture {
    let ref_date = Date::new(12, Month::January, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone()).unwrap());
    let gbp_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.04, dc).unwrap());

    let fx_eur_usd = Arc::new(SimpleQuote::new(0.90));
    let fx_eur_gbp = Arc::new(SimpleQuote::new(1.35));

    let volstepdates = vec![
        Date::new(15, Month::July, 2016).unwrap(),
        Date::new(15, Month::July, 2017).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
        Date::new(15, Month::July, 2019).unwrap(),
        Date::new(15, Month::July, 2020).unwrap(),
    ];
    let volstepdates_fx = vec![
        Date::new(15, Month::July, 2016).unwrap(),
        Date::new(15, Month::October, 2016).unwrap(),
        Date::new(15, Month::May, 2017).unwrap(),
        Date::new(13, Month::September, 2017).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
    ];

    let ir_times: Vec<Real> = volstepdates
        .iter()
        .map(|&d| eur_yts.time_from_reference(d))
        .collect();
    let fx_times: Vec<Real> = volstepdates_fx
        .iter()
        .map(|&d| eur_yts.time_from_reference(d))
        .collect();

    let eur_vols: Vec<Real> = (0..=volstepdates.len())
        .map(|i| 0.0050 + (0.0080 - 0.0050) * (-0.3 * (i as Real)).exp())
        .collect();
    let usd_vols: Vec<Real> = (0..=volstepdates.len())
        .map(|i| 0.0030 + (0.0110 - 0.0030) * (-0.3 * (i as Real)).exp())
        .collect();
    let gbp_vols: Vec<Real> = (0..=volstepdates.len())
        .map(|i| 0.0070 + (0.0095 - 0.0070) * (-0.3 * (i as Real)).exp())
        .collect();
    let usd_sigma: Vec<Real> = (0..=volstepdates_fx.len())
        .map(|i| 0.15 + (0.20 - 0.15) * (-0.3 * (i as Real)).exp())
        .collect();
    let gbp_sigma: Vec<Real> = (0..=volstepdates_fx.len())
        .map(|i| 0.10 + (0.15 - 0.10) * (-0.3 * (i as Real)).exp())
        .collect();

    let eur_p = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            ir_times.clone(),
            &eur_vols,
            Vec::new(),
            &[0.02],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let usd_p = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            Arc::clone(&usd_yts),
            ir_times.clone(),
            &usd_vols,
            Vec::new(),
            &[0.03],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let gbp_p = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            GBPCurrency::new(),
            Arc::clone(&gbp_yts),
            ir_times,
            &gbp_vols,
            Vec::new(),
            &[0.04],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let fx_usd_p = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            fx_eur_usd.clone(),
            fx_times.clone(),
            &usd_sigma,
            None,
        )
        .unwrap(),
    );
    let fx_gbp_p = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            GBPCurrency::new(),
            fx_eur_gbp.clone(),
            fx_times,
            &gbp_sigma,
            None,
        )
        .unwrap(),
    );

    let mut corr = Matrix::identity(5);
    let set_c = |m: &mut Matrix, i: usize, j: usize, v: Real| {
        m[(i, j)] = v;
        m[(j, i)] = v;
    };
    set_c(&mut corr, 0, 1, 0.40);
    set_c(&mut corr, 0, 2, 0.30);
    set_c(&mut corr, 1, 2, 0.35);
    set_c(&mut corr, 0, 3, -0.20);
    set_c(&mut corr, 1, 3, 0.15);
    set_c(&mut corr, 0, 4, -0.10);
    set_c(&mut corr, 2, 4, 0.25);
    set_c(&mut corr, 3, 4, 0.50);

    let cam = CrossAssetModel::new(
        vec![
            CamParametrization::IrLgm1f(eur_p),
            CamParametrization::IrLgm1f(usd_p),
            CamParametrization::IrLgm1f(gbp_p),
            CamParametrization::FxBs(fx_usd_p),
            CamParametrization::FxBs(fx_gbp_p),
        ],
        Some(corr),
        SalvagingAlgorithm::None,
        IrMeasure::Lgm,
        Discretization::Exact,
        None,
        true,
    )
    .unwrap();

    CalibrationFixture {
        ref_date,
        volstepdates,
        volstepdates_fx,
        eur_yts,
        usd_yts,
        gbp_yts,
        fx_eur_usd,
        fx_eur_gbp,
        shared_cam: SharedCrossAssetModel::from_model(cam),
    }
}

#[test]
fn test_lgm5f_fx_calibration() {
    let mut fix = build_calibration_fixture();
    let mut eng_usd = AnalyticCcLgmFxOptionEngine::from_shared(&fix.shared_cam, 0);
    let mut eng_gbp = AnalyticCcLgmFxOptionEngine::from_shared(&fix.shared_cam, 1);
    eng_usd.set_cache(true);
    eng_gbp.set_cache(true);
    let eng_usd = Arc::new(eng_usd);
    let eng_gbp = Arc::new(eng_gbp);

    let mut helpers_usd = Vec::new();
    let mut helpers_gbp = Vec::new();
    for i in 0..=fix.volstepdates_fx.len() {
        let d = if i < fix.volstepdates_fx.len() {
            fix.volstepdates_fx[i]
        } else {
            fix.volstepdates_fx.last().unwrap().checked_add_days(365).unwrap()
        };
        let mut h_usd = FxEqOptionHelper::from_date(
            d,
            Some(0.90),
            &(fix.fx_eur_usd.clone() as Arc<dyn rustingale_core::Quote>),
            Arc::new(SimpleQuote::new(0.15)),
            &fix.eur_yts,
            &fix.usd_yts,
            CalibrationErrorType::RelativePriceError,
        )
        .unwrap();
        h_usd.set_pricing_engine(eng_usd.clone());
        helpers_usd.push(h_usd);

        let mut h_gbp = FxEqOptionHelper::from_date(
            d,
            Some(1.35),
            &(fix.fx_eur_gbp.clone() as Arc<dyn rustingale_core::Quote>),
            Arc::new(SimpleQuote::new(0.20)),
            &fix.eur_yts,
            &fix.gbp_yts,
            CalibrationErrorType::RelativePriceError,
        )
        .unwrap();
        h_gbp.set_pricing_engine(eng_gbp.clone());
        helpers_gbp.push(h_gbp);
    }

    let mut lm = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::new(1000, Some(500), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();

    fix.shared_cam
        .calibrate_bs_volatilities_iterative(AssetType::Fx, 0, &mut helpers_usd, &mut lm, &ec, None, &[])
        .unwrap();
    fix.shared_cam
        .calibrate_bs_volatilities_iterative(AssetType::Fx, 1, &mut helpers_gbp, &mut lm, &ec, None, &[])
        .unwrap();

    let snap = fix.shared_cam.snapshot();
    for (i, h) in helpers_usd.iter().enumerate() {
        let mkt = h.market_value();
        let mdl = h.model_value().unwrap();
        let vol = snap.fx_bs(0).unwrap().parameter_values(0)[i];
        assert!(
            (mkt - mdl).abs() < 1.0e-6,
            "USD FX helper #{i}: mkt={mkt}, mdl={mdl}"
        );
        assert!(
            (vol - 0.143).abs() < 0.015,
            "USD FX calibrated vol #{i}={vol}"
        );
    }
    for (i, h) in helpers_gbp.iter().enumerate() {
        let mkt = h.market_value();
        let mdl = h.model_value().unwrap();
        let vol = snap.fx_bs(1).unwrap().parameter_values(0)[i];
        assert!(
            (mkt - mdl).abs() < 1.0e-6,
            "GBP FX helper #{i}: mkt={mkt}, mdl={mdl}"
        );
        assert!(
            (vol - 0.193).abs() < 0.015,
            "GBP FX calibrated vol #{i}={vol}"
        );
    }
}

#[expect(clippy::too_many_lines, reason = "full 5-factor IR+FX calibration test")]
#[test]
fn test_lgm5f_full_calibration() {
    let mut fix = build_calibration_fixture();
    let euribor6m = Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&fix.eur_yts)))
            .unwrap()
            .into_ibor(),
    );
    let usdlibor3m = Arc::new(
        USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(Arc::clone(&fix.usd_yts)))
            .unwrap()
            .into_ibor(),
    );
    let gbplibor3m = Arc::new(
        GBPLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(Arc::clone(&fix.gbp_yts)))
            .unwrap()
            .into_ibor(),
    );

    let eur_eng = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &fix.shared_cam,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let usd_eng = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &fix.shared_cam,
            1,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let gbp_eng = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &fix.shared_cam,
            2,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );

    let dc_30_360 = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let dc_a360 = DayCounter::new(Actual360::new());

    let mut basket_eur = Vec::new();
    let mut basket_usd = Vec::new();
    let mut basket_gbp = Vec::new();

    for i in 0..=fix.volstepdates.len() {
        let d = if i < fix.volstepdates.len() {
            fix.volstepdates[i]
        } else {
            fix.volstepdates.last().unwrap().checked_add_days(365).unwrap()
        };
        let mut h_eur = SwaptionHelper::from_terms(
            &SwaptionHelperTerms {
                error_type: CalibrationErrorType::RelativePriceError,
                strike: Some(0.04),
                nominal: 1.0,
                volatility_type: VolatilityType::Normal,
                shift: 0.0,
                ..SwaptionHelperTerms::new(
                    d,
                    Period::new(10, TimeUnit::Years),
                    Arc::clone(&euribor6m),
                    Period::new(1, TimeUnit::Years),
                    dc_30_360.clone(),
                    dc_a360.clone(),
                )
            },
            Arc::new(SimpleQuote::new(0.015)),
            &fix.eur_yts,
            fix.ref_date,
        )
        .unwrap();
        h_eur.set_pricer(eur_eng.clone());
        basket_eur.push(h_eur);

        let mut h_usd = SwaptionHelper::from_terms(
            &SwaptionHelperTerms {
                error_type: CalibrationErrorType::RelativePriceError,
                strike: None,
                nominal: 1.0,
                volatility_type: VolatilityType::ShiftedLognormal,
                shift: 0.0,
                ..SwaptionHelperTerms::new(
                    d,
                    Period::new(10, TimeUnit::Years),
                    Arc::clone(&usdlibor3m),
                    Period::new(1, TimeUnit::Years),
                    dc_30_360.clone(),
                    dc_a360.clone(),
                )
            },
            Arc::new(SimpleQuote::new(0.30)),
            &fix.usd_yts,
            fix.ref_date,
        )
        .unwrap();
        h_usd.set_pricer(usd_eng.clone());
        basket_usd.push(h_usd);

        let mut h_gbp = SwaptionHelper::from_terms(
            &SwaptionHelperTerms {
                error_type: CalibrationErrorType::RelativePriceError,
                strike: Some(0.02),
                nominal: 1.0,
                volatility_type: VolatilityType::ShiftedLognormal,
                shift: 0.02,
                ..SwaptionHelperTerms::new(
                    d,
                    Period::new(10, TimeUnit::Years),
                    Arc::clone(&gbplibor3m),
                    Period::new(1, TimeUnit::Years),
                    dc_30_360.clone(),
                    dc_a360.clone(),
                )
            },
            Arc::new(SimpleQuote::new(0.30)),
            &fix.gbp_yts,
            fix.ref_date,
        )
        .unwrap();
        h_gbp.set_pricer(gbp_eng.clone());
        basket_gbp.push(h_gbp);
    }

    let mut eng_eur_usd = AnalyticCcLgmFxOptionEngine::from_shared(&fix.shared_cam, 0);
    let mut eng_eur_gbp = AnalyticCcLgmFxOptionEngine::from_shared(&fix.shared_cam, 1);
    eng_eur_usd.set_cache(true);
    eng_eur_gbp.set_cache(true);
    let eng_eur_usd = Arc::new(eng_eur_usd);
    let eng_eur_gbp = Arc::new(eng_eur_gbp);

    let mut basket_eur_usd = Vec::new();
    let mut basket_eur_gbp = Vec::new();
    for &d in &fix.volstepdates_fx {
        let mut h1 = FxEqOptionHelper::from_date(
            d,
            None,
            &(fix.fx_eur_usd.clone() as Arc<dyn rustingale_core::Quote>),
            Arc::new(SimpleQuote::new(0.20)),
            &fix.eur_yts,
            &fix.usd_yts,
            CalibrationErrorType::RelativePriceError,
        )
        .unwrap();
        h1.set_pricing_engine(eng_eur_usd.clone());
        basket_eur_usd.push(h1);

        let mut h2 = FxEqOptionHelper::from_date(
            d,
            None,
            &(fix.fx_eur_gbp.clone() as Arc<dyn rustingale_core::Quote>),
            Arc::new(SimpleQuote::new(0.20)),
            &fix.eur_yts,
            &fix.gbp_yts,
            CalibrationErrorType::RelativePriceError,
        )
        .unwrap();
        h2.set_pricing_engine(eng_eur_gbp.clone());
        basket_eur_gbp.push(h2);
    }

    let mut lm = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::new(1000, Some(500), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();

    fix.shared_cam
        .calibrate_ir_lgm1f_volatilities_iterative(0, &mut basket_eur, &mut lm, &ec, None, &[])
        .unwrap();
    fix.shared_cam
        .calibrate_ir_lgm1f_volatilities_iterative(1, &mut basket_usd, &mut lm, &ec, None, &[])
        .unwrap();
    fix.shared_cam
        .calibrate_ir_lgm1f_volatilities_iterative(2, &mut basket_gbp, &mut lm, &ec, None, &[])
        .unwrap();
    fix.shared_cam
        .calibrate_bs_volatilities_iterative(AssetType::Fx, 0, &mut basket_eur_usd, &mut lm, &ec, None, &[])
        .unwrap();
    fix.shared_cam
        .calibrate_bs_volatilities_iterative(AssetType::Fx, 1, &mut basket_eur_gbp, &mut lm, &ec, None, &[])
        .unwrap();

    for (name, basket) in [
        ("EUR", &basket_eur),
        ("USD", &basket_usd),
        ("GBP", &basket_gbp),
    ] {
        for (i, h) in basket.iter().enumerate() {
            let mkt = h.market_value();
            let mdl = h.model_value().unwrap();
            let rel = ((mdl - mkt) / mkt).abs();
            assert!(rel < 1.0e-6, "{name} swaption #{i}: rel err {rel}");
        }
    }
    for (name, basket) in [("EURUSD", &basket_eur_usd), ("EURGBP", &basket_eur_gbp)] {
        for (i, h) in basket.iter().enumerate() {
            let mkt = h.market_value();
            let mdl = h.model_value().unwrap();
            let rel = ((mdl - mkt) / mkt).abs();
            assert!(rel < 1.0e-6, "{name} fx #{i}: rel err {rel}");
        }
    }
    let _ = NullCalendar::new();
}
