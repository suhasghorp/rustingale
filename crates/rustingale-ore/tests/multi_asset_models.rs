#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! Integration tests for Phase 2 asset classes in `CrossAssetModel`:
//! Multi-factor Hull-White (`IrHw`), Equity Black-Scholes (`EqBs`) + analytic engine & calibration,
//! Inflation DK & JY (`InfDk`, `InfJy`), Credit LGM1F / CIR++ / CrState (`CrLgm1f`, `CrCirpp`, `CrState`),
//! and Commodity Schwartz (`CommoditySchwartz`), plus a unified all-7-asset-class Exact vs Euler test.

use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Real, SimpleQuote, Time};
use rustingale_currencies::{EURCurrency, GBPCurrency, USDCurrency};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::randomnumbers::{
    DirectionIntegers, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm};
use rustingale_methods::StochasticProcess;
use rustingale_models::calibration::{CalibrationErrorType, CalibrationHelper};
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::inflation::ZeroInflationCurve;
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, Month, Period, TimeGrid, TimeUnit};
use std::sync::Arc;

use rustingale_ore::models::com_schwartz::{
    CommoditySchwartzConstantParametrization, CommoditySchwartzDiscretization,
    CommoditySchwartzModel, CommoditySchwartzPiecewiseConstantParametrization,
    FlatPriceTermStructure, PriceTermStructure,
};
use rustingale_ore::models::cr_cirpp::{
    CrCirpp, CrCirppConstantParametrization, CrCirppConstantWithFellerParametrization,
};
use rustingale_ore::models::cr_lgm1f::CrLgm1fParametrization;
use rustingale_ore::models::cr_state::CrStateParametrization;
use rustingale_ore::models::cross_asset_analytics::{
    crstate_crstate_covariance, ir_crstate_covariance,
};
use rustingale_ore::models::cross_asset_model::{
    AssetType, CamParametrization, CrossAssetModel, Discretization, SharedCrossAssetModel,
};
use rustingale_ore::models::cross_asset_state_process::CrossAssetStateProcess;
use rustingale_ore::models::eq_bs::{
    EqBsConstantParametrization, EqBsPiecewiseConstantParametrization,
};
use rustingale_ore::models::fx_bs::{FxBsConstantParametrization, FxBsPiecewiseConstantParametrization};
use rustingale_ore::models::hw_model::{
    HwDiscretization, HwModel, IrHwConstantParametrization, IrHwParametrization,
    IrHwPiecewiseParametrization,
};
use rustingale_ore::models::inf_dk::{InfDkParametrization, InfLgm1fParametrization, inflation_growth};
use rustingale_ore::models::inf_jy::InfJyParametrization;
use rustingale_ore::models::ir_lgm1f::{
    IrLgm1fConstantParametrization, IrLgm1fPiecewiseConstantParametrization,
};
use rustingale_ore::models::ir_model::{IrMeasure, IrModel};
use rustingale_ore::pricing_engines::analytic_xasset_lgm_eq_option_engine::AnalyticXAssetLgmEquityOptionEngine;
use rustingale_ore::pricing_engines::fx_eq_option_helper::{FxEqOptionHelper, FxOptionPricer};

fn simulate_paths(
    process: &dyn StochasticProcess,
    horizon: Time,
    steps: usize,
    paths: usize,
    seed: u64,
) -> Vec<Array> {
    let grid = TimeGrid::new(horizon, steps).unwrap();
    let factors = process.factors();
    let mut rsg = SobolBrownianBridgeRsg::new(
        factors,
        steps,
        SobolBrownianGeneratorOrdering::Steps,
        seed,
        DirectionIntegers::JoeKuoD7,
    )
    .unwrap();

    let mut out = Vec::with_capacity(paths);
    for _ in 0..paths {
        let mut x = process.initial_values();
        let draw = rsg.next_sequence();
        for step in 0..steps {
            let t0 = grid.times()[step];
            let dt = grid.dt(step);
            let offset = step * factors;
            let dw = Array::from_vec(draw.value[offset..offset + factors].to_vec());
            x = process.evolve(t0, &x, dt, &dw).unwrap();
        }
        out.push(x);
    }
    out
}

fn mean_and_stderr(vals: &[Real]) -> (Real, Real) {
    let n = vals.len() as Real;
    let mean = vals.iter().sum::<Real>() / n;
    let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<Real>() / (n - 1.0);
    (mean, (var / n).sqrt())
}

#[test]
#[expect(clippy::too_many_lines, reason = "HW parametrization equivalence and multi-currency Euler simulation")]
fn test_hw_constant_vs_piecewise_and_euler_martingale() {
    let ref_date = Date::new(12, Month::January, 2024).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.03, dc.clone()).unwrap());
    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc).unwrap());

    let times = vec![1.0, 2.0, 3.0];
    let kappa = Array::from_vec(vec![0.01, 0.25, 0.85]);
    let sigma = Matrix::from_row_slice(2, 3, &[0.0070, 0.0080, 0.0020, 0.0060, 0.0090, 0.0040]);

    let pc = IrHwConstantParametrization::new(
        USDCurrency::new(),
        Arc::clone(&usd_yts),
        &sigma,
        &kappa,
        None,
    )
    .unwrap();
    let pw = IrHwPiecewiseParametrization::new(
        USDCurrency::new(),
        Arc::clone(&usd_yts),
        times.clone(),
        &vec![sigma.clone(); times.len() + 1],
        &vec![kappa.clone(); times.len() + 1],
        None,
    )
    .unwrap();

    let check_times = [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 10.0];
    for &t in &check_times {
        let sc = pc.sigma_x(t);
        let sw = pw.sigma_x(t);
        let yc = pc.y(t);
        let yw = pw.y(t);
        for i in 0..pc.m() {
            for j in 0..pc.n() {
                assert!((sc[(i, j)] - sw[(i, j)]).abs() < 1e-12);
            }
        }
        for i in 0..pc.n() {
            for j in 0..pc.n() {
                assert!((yc[(i, j)] - yw[(i, j)]).abs() < 1e-12);
            }
        }
        for &mat in &check_times {
            if mat < t {
                continue;
            }
            let gc = pc.g(t, mat).unwrap();
            let gw = pw.g(t, mat).unwrap();
            for i in 0..pc.n() {
                assert!((gc[i] - gw[i]).abs() < 1e-12);
            }
        }
    }

    // Multi-currency HW + FX Euler simulation in Ba measure
    let fx_usd: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.92));
    let eur_hw_p = Box::new(
        IrHwConstantParametrization::new(EURCurrency::new(), Arc::clone(&eur_yts), &sigma, &kappa, None)
            .unwrap(),
    );
    let usd_hw_p = Box::new(pc);
    let fx_usd_p = Box::new(
        FxBsConstantParametrization::new(USDCurrency::new(), fx_usd, 0.14, None).unwrap(),
    );

    let cam = Arc::new(
        CrossAssetModel::new(
            vec![
                CamParametrization::IrHw(eur_hw_p),
                CamParametrization::IrHw(usd_hw_p),
                CamParametrization::FxBs(fx_usd_p),
            ],
            None,
            SalvagingAlgorithm::None,
            IrMeasure::Ba,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );

    // Check HW dimensions: 3 states + 3 aux states for domestic IR, 3 states + 0 aux for foreign IR, 1 for FX = 10 states
    assert_eq!(cam.dimension(), 10);
    assert_eq!(cam.brownians(), 5);
    assert_eq!(cam.hw(0).unwrap().n_aux(), 3);

    let mut proc = CrossAssetStateProcess::new(Arc::clone(&cam)).unwrap();
    let t = 2.0;
    let t2 = 5.0;
    let steps = 40;
    proc.reset_cache(steps);
    let paths = simulate_paths(&proc, t, steps, 4000, 17);

    let mut disc_eur = Vec::with_capacity(paths.len());
    let mut disc_usd = Vec::with_capacity(paths.len());
    for st in &paths {
        let p_eur = cam.p_idx(AssetType::Ir, 0, 0).unwrap();
        let x_eur_all = Array::from_vec(st.as_slice()[p_eur..p_eur + 6].to_vec());
        let x_eur = Array::from_vec(st.as_slice()[p_eur..p_eur + 3].to_vec());
        let n_eur = cam.numeraire(0, t, &x_eur_all, None).unwrap();
        let bond_eur = cam.discount_bond(0, t, t2, &x_eur, None).unwrap();
        disc_eur.push(bond_eur / n_eur);

        let p_usd = cam.p_idx(AssetType::Ir, 1, 0).unwrap();
        let p_fx = cam.p_idx(AssetType::Fx, 0, 0).unwrap();
        let x_usd = Array::from_vec(st.as_slice()[p_usd..p_usd + 3].to_vec());
        let bond_usd = cam.discount_bond(1, t, t2, &x_usd, None).unwrap();
        disc_usd.push(bond_usd * st[p_fx].exp() / n_eur);
    }

    let (m_eur, se_eur) = mean_and_stderr(&disc_eur);
    let (m_usd, se_usd) = mean_and_stderr(&disc_usd);
    let exp_eur = eur_yts.discount_time(t2, true).unwrap();
    let exp_usd = 0.92 * usd_yts.discount_time(t2, true).unwrap();
    assert!(
        (m_eur - exp_eur).abs() < 4.0 * se_eur + 1e-4,
        "HW EUR ZCB martingale: got {m_eur} +- {se_eur}, expected {exp_eur}"
    );
    assert!(
        (m_usd - exp_usd).abs() < 4.0 * se_usd + 5e-4,
        "HW USD ZCB martingale: got {m_usd} +- {se_usd}, expected {exp_usd}"
    );

    // Keep explicit HwModel constructor covered
    let _hw_standalone = HwModel::new(cam.ir_hw(0).unwrap().clone_box(), IrMeasure::Ba, HwDiscretization::Euler, true);
}

#[test]
#[expect(clippy::too_many_lines, reason = "EQ BS analytic option vs MC pricing and iterative calibration")]
fn test_eq_bs_analytic_pricing_moments_and_calibration() {
    let ref_date = Date::new(12, Month::January, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::new(NullCalendar::new());

    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.035, dc.clone()).unwrap());
    let eq_div_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.015, dc).unwrap());

    let fx_eur_usd: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.90));
    let eq_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let ir_p_eur = Box::new(
        IrLgm1fConstantParametrization::new(EURCurrency::new(), Arc::clone(&eur_yts), 0.008, 0.02, None)
            .unwrap(),
    );
    let ir_p_usd = Box::new(
        IrLgm1fConstantParametrization::new(USDCurrency::new(), Arc::clone(&usd_yts), 0.009, 0.03, None)
            .unwrap(),
    );
    let fx_p_usd = Box::new(
        FxBsConstantParametrization::new(USDCurrency::new(), Arc::clone(&fx_eur_usd), 0.14, None)
            .unwrap(),
    );
    let eq_dates = vec![
        cal.advance(ref_date, 1, TimeUnit::Years, rustingale_time::BusinessDayConvention::Following, false)
            .unwrap(),
        cal.advance(ref_date, 2, TimeUnit::Years, rustingale_time::BusinessDayConvention::Following, false)
            .unwrap(),
        cal.advance(ref_date, 3, TimeUnit::Years, rustingale_time::BusinessDayConvention::Following, false)
            .unwrap(),
    ];
    let eq_sigmas = [0.22, 0.24, 0.21, 0.20];
    let eq_p = Box::new(
        EqBsPiecewiseConstantParametrization::from_dates(
            USDCurrency::new(),
            "SP500",
            Arc::clone(&eq_spot),
            Arc::clone(&fx_eur_usd),
            &eq_dates,
            &eq_sigmas,
            eur_yts.as_ref(),
            Arc::clone(&usd_yts),
            Arc::clone(&eq_div_yts),
            None,
        )
        .unwrap(),
    );

    let mut corr = Matrix::identity(4);
    corr[(0, 3)] = 0.25;
    corr[(3, 0)] = 0.25;
    corr[(1, 3)] = -0.30;
    corr[(3, 1)] = -0.30;
    corr[(2, 3)] = 0.40;
    corr[(3, 2)] = 0.40;

    let params = vec![
        CamParametrization::IrLgm1f(ir_p_eur),
        CamParametrization::IrLgm1f(ir_p_usd),
        CamParametrization::FxBs(fx_p_usd),
        CamParametrization::EqBs(eq_p),
    ];

    let cam_exact = Arc::new(CrossAssetModel::with_defaults(params.clone(), Some(corr.clone())).unwrap());
    let cam_euler = Arc::new(
        CrossAssetModel::new(
            params,
            Some(corr),
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );

    // 1. Analytic EQ option price vs Monte Carlo (USD equity priced in USD currency = ccy_idx 1)
    let expiry = ref_date.checked_add_days(3 * 365).unwrap();
    let t = eur_yts.time_from_reference(expiry);
    let engine = AnalyticXAssetLgmEquityOptionEngine::new(&cam_exact, 0, 1);
    let strike = 105.0;
    let call_opt = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, strike), expiry);
    let analytic_price = engine.calculate(&call_opt).unwrap().value;

    let mut proc_exact = CrossAssetStateProcess::new(Arc::clone(&cam_exact)).unwrap();
    proc_exact.reset_cache(1);
    let mut proc_euler = CrossAssetStateProcess::new(Arc::clone(&cam_euler)).unwrap();
    proc_euler.reset_cache(90);

    let paths_exact = simulate_paths(&proc_exact, t, 1, 8000, 42);
    let paths_euler = simulate_paths(&proc_euler, t, 90, 8000, 42);

    let mut mc_call_vals = Vec::with_capacity(paths_exact.len());
    let mut mc_eq_forward_vals = Vec::with_capacity(paths_exact.len());
    let p_ir0 = cam_exact.p_idx(AssetType::Ir, 0, 0).unwrap();
    let p_ir1 = cam_exact.p_idx(AssetType::Ir, 1, 0).unwrap();
    let p_fx = cam_exact.p_idx(AssetType::Fx, 0, 0).unwrap();
    let p_eq = cam_exact.p_idx(AssetType::Eq, 0, 0).unwrap();

    let mut eq_ex_s = Vec::with_capacity(paths_exact.len());
    let mut eq_eu_s = Vec::with_capacity(paths_euler.len());
    let fx0 = fx_eur_usd.value().unwrap();
    let usd_df0 = usd_yts.discount(expiry, true).unwrap();

    for (se, su) in paths_exact.iter().zip(paths_euler.iter()) {
        eq_ex_s.push(se[p_eq]);
        eq_eu_s.push(su[p_eq]);

        let spot_t = se[p_eq].exp();
        let fx_t = se[p_fx].exp();
        let n0_t = cam_exact.numeraire_scalar(0, t, se[p_ir0], None).unwrap();
        // Payoff in USD converted to EUR at T and deflated by EUR numeraire, divided by fx0
        let pv_usd = ((spot_t - strike).max(0.0) * fx_t / n0_t) / fx0;
        mc_call_vals.push(pv_usd);

        // Equity spot discounted under risk-neutral / LGM measure: E[S_T * FX_T / N_0(T)] == FX_0 * F_0 * P_USD(0, T)
        let _ = se[p_ir1];
        mc_eq_forward_vals.push(spot_t * fx_t / n0_t);
    }

    let (mc_call, mc_call_se) = mean_and_stderr(&mc_call_vals);
    assert!(
        (mc_call - analytic_price).abs() < 4.0 * mc_call_se + 5e-2,
        "EQ option analytic={analytic_price} vs MC={mc_call} +- {mc_call_se}"
    );

    let (m_eq_ex, se_eq_ex) = mean_and_stderr(&eq_ex_s);
    let (m_eq_eu, se_eq_eu) = mean_and_stderr(&eq_eu_s);
    assert!(
        (m_eq_ex - m_eq_eu).abs() < 4.0 * (se_eq_ex + se_eq_eu) + 5e-3,
        "EQ Exact ({m_eq_ex}) vs Euler ({m_eq_eu}) log-spot mean mismatch"
    );

    let expected_eq_disc =
        fx0 * eq_spot.value().unwrap() * eq_div_yts.discount(expiry, true).unwrap();
    let (m_fwd, se_fwd) = mean_and_stderr(&mc_eq_forward_vals);
    assert!(
        (m_fwd - expected_eq_disc).abs() < 4.0 * se_fwd + 0.1,
        "EQ martingale: got {m_fwd} +- {se_fwd}, expected {expected_eq_disc} (usd_df0={usd_df0})"
    );

    // 2. Iterative EQ volatility calibration
    let mut shared = SharedCrossAssetModel::from_model((*cam_exact).clone());
    let eq_engine: Arc<dyn FxOptionPricer> =
        Arc::new(AnalyticXAssetLgmEquityOptionEngine::from_shared(&shared, 0, 1));
    let mut helpers = Vec::new();
    for &yr in &[1_i32, 2, 3, 4] {
        let mut h = FxEqOptionHelper::from_maturity(
            &Period::new(yr, TimeUnit::Years),
            &cal,
            None,
            &eq_spot,
            Arc::new(SimpleQuote::new(0.25)),
            &usd_yts,
            &eq_div_yts,
            CalibrationErrorType::RelativePriceError,
        )
        .unwrap();
        h.set_pricing_engine(Arc::clone(&eq_engine));
        helpers.push(h);
    }
    let mut lm = LevenbergMarquardt::default();
    let ec = EndCriteria::new(100, Some(10), 1e-8, 1e-8, Some(1e-8)).unwrap();
    shared
        .calibrate_bs_volatilities_iterative(AssetType::Eq, 0, &mut helpers, &mut lm, &ec, None, &[])
        .unwrap();
    for (i, h) in helpers.iter().enumerate() {
        let mkt = h.market_value();
        let mdl = h.model_value().unwrap();
        assert!(
            (mkt - mdl).abs() < 1e-6,
            "EQ calibration helper #{i}: mkt={mkt}, mdl={mdl}"
        );
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "INF DK and JY inflation Exact vs Euler moments and martingale check")]
fn test_inf_dk_and_jy_moments_and_martingale() {
    let ref_date = Date::new(15, Month::January, 2024).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.035, dc.clone()).unwrap());
    let fx_usd: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.90));

    let dates = vec![
        ref_date.checked_add_period(Period::new(-3, TimeUnit::Months)).unwrap(),
        ref_date.checked_add_period(Period::new(1, TimeUnit::Years)).unwrap(),
        ref_date.checked_add_period(Period::new(5, TimeUnit::Years)).unwrap(),
        ref_date.checked_add_period(Period::new(10, TimeUnit::Years)).unwrap(),
    ];
    let inf_curve = Arc::new(
        ZeroInflationCurve::new(
            ref_date,
            dates,
            vec![0.02, 0.02, 0.025, 0.025],
            Frequency::Monthly,
            dc.clone(),
            None,
        )
        .unwrap(),
    );
    let inf_ts: Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure> = inf_curve;

    let ir0 = Box::new(
        IrLgm1fConstantParametrization::new(EURCurrency::new(), Arc::clone(&eur_yts), 0.008, 0.02, None)
            .unwrap(),
    );
    let ir1 = Box::new(
        IrLgm1fConstantParametrization::new(USDCurrency::new(), Arc::clone(&usd_yts), 0.009, 0.03, None)
            .unwrap(),
    );
    let fx0 = Box::new(
        FxBsConstantParametrization::new(USDCurrency::new(), fx_usd, 0.14, None).unwrap(),
    );

    // Part A: DK model
    let dk_p = Box::new(
        InfDkParametrization::constant(
            EURCurrency::new(),
            Arc::clone(&inf_ts),
            0.007,
            0.03,
            "HICP",
            None,
        )
        .unwrap(),
    );
    let mut corr_dk = Matrix::identity(4);
    corr_dk[(0, 3)] = 0.30;
    corr_dk[(3, 0)] = 0.30;

    let cam_dk_exact = Arc::new(
        CrossAssetModel::with_defaults(
            vec![
                CamParametrization::IrLgm1f(ir0.clone()),
                CamParametrization::IrLgm1f(ir1.clone()),
                CamParametrization::FxBs(fx0.clone()),
                CamParametrization::InfDk(dk_p.clone()),
            ],
            Some(corr_dk.clone()),
        )
        .unwrap(),
    );
    let cam_dk_euler = Arc::new(
        CrossAssetModel::new(
            vec![
                CamParametrization::IrLgm1f(ir0.clone()),
                CamParametrization::IrLgm1f(ir1.clone()),
                CamParametrization::FxBs(fx0.clone()),
                CamParametrization::InfDk(dk_p),
            ],
            Some(corr_dk),
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );

    let t = 2.0;
    let t2 = 5.0;
    let mut p_dk_ex = CrossAssetStateProcess::new(Arc::clone(&cam_dk_exact)).unwrap();
    p_dk_ex.reset_cache(1);
    let mut p_dk_eu = CrossAssetStateProcess::new(Arc::clone(&cam_dk_euler)).unwrap();
    p_dk_eu.reset_cache(60);

    let paths_ex = simulate_paths(&p_dk_ex, t, 1, 4000, 18);
    let paths_eu = simulate_paths(&p_dk_eu, t, 60, 4000, 18);

    let p_ir0 = cam_dk_exact.p_idx(AssetType::Ir, 0, 0).unwrap();
    let p_z = cam_dk_exact.p_idx(AssetType::Inf, 0, 0).unwrap();
    let p_y = cam_dk_exact.p_idx(AssetType::Inf, 0, 1).unwrap();

    let mut inf_mart = Vec::with_capacity(paths_ex.len());
    let mut z_ex = Vec::with_capacity(paths_ex.len());
    let mut z_eu = Vec::with_capacity(paths_eu.len());
    for (se, su) in paths_ex.iter().zip(paths_eu.iter()) {
        z_ex.push(se[p_y]);
        z_eu.push(su[p_y]);
        let (i_t, i_tilde) = cam_dk_exact.infdk_i(0, t, t2, se[p_z], se[p_y], Some(&dc)).unwrap();
        let bond = cam_dk_exact.discount_bond_scalar(0, t, t2, se[p_ir0], None).unwrap();
        let num = cam_dk_exact.numeraire_scalar(0, t, se[p_ir0], None).unwrap();
        inf_mart.push(i_t * i_tilde * bond / num);
    }

    let (m_inf, se_inf) = mean_and_stderr(&inf_mart);
    let expected_growth = inflation_growth(inf_ts.as_ref(), t2, Some(&dc)).unwrap()
        * eur_yts.discount_time(t2, true).unwrap();
    assert!(
        (m_inf - expected_growth).abs() < 4.0 * se_inf + 5e-4,
        "INF DK martingale: got {m_inf} +- {se_inf}, expected {expected_growth}"
    );
    let (mz_ex, sez_ex) = mean_and_stderr(&z_ex);
    let (mz_eu, sez_eu) = mean_and_stderr(&z_eu);
    assert!(
        (mz_ex - mz_eu).abs() < 4.0 * (sez_ex + sez_eu) + 1e-3,
        "INF DK y Exact ({mz_ex}) vs Euler ({mz_eu}) mismatch"
    );

    // Part B: JY model (5 Brownians: EUR, USD, FX_USD, JY_real_rate, JY_index)
    let rr = InfLgm1fParametrization::constant(EURCurrency::new(), Arc::clone(&inf_ts), 0.006, 0.02, None)
        .unwrap();
    let base_cpi: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let idx_vol = Box::new(
        FxBsConstantParametrization::new(EURCurrency::new(), base_cpi, 0.04, None).unwrap(),
    );
    let jy_p = Box::new(InfJyParametrization::new(rr, idx_vol, "HICP_JY", true));

    let mut corr_jy = Matrix::identity(5);
    corr_jy[(0, 3)] = 0.20;
    corr_jy[(3, 0)] = 0.20;
    corr_jy[(3, 4)] = -0.15;
    corr_jy[(4, 3)] = -0.15;

    let cam_jy_ex = Arc::new(
        CrossAssetModel::with_defaults(
            vec![
                CamParametrization::IrLgm1f(ir0.clone()),
                CamParametrization::IrLgm1f(ir1.clone()),
                CamParametrization::FxBs(fx0.clone()),
                CamParametrization::InfJy(jy_p.clone()),
            ],
            Some(corr_jy.clone()),
        )
        .unwrap(),
    );
    let cam_jy_eu = Arc::new(
        CrossAssetModel::new(
            vec![
                CamParametrization::IrLgm1f(ir0),
                CamParametrization::IrLgm1f(ir1),
                CamParametrization::FxBs(fx0),
                CamParametrization::InfJy(jy_p),
            ],
            Some(corr_jy),
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );

    let mut p_jy_ex =
        CrossAssetStateProcess::with_grid_day_counter(Arc::clone(&cam_jy_ex), Some(dc.clone()))
            .unwrap();
    p_jy_ex.reset_cache(1);
    let mut p_jy_eu =
        CrossAssetStateProcess::with_grid_day_counter(Arc::clone(&cam_jy_eu), Some(dc))
            .unwrap();
    p_jy_eu.reset_cache(60);

    let jy_ex_paths = simulate_paths(&p_jy_ex, t, 1, 4000, 19);
    let jy_eu_paths = simulate_paths(&p_jy_eu, t, 60, 4000, 19);
    let p_jy_idx = cam_jy_ex.p_idx(AssetType::Inf, 0, 1).unwrap();
    let idx_ex: Vec<Real> = jy_ex_paths.iter().map(|s| s[p_jy_idx]).collect();
    let idx_eu: Vec<Real> = jy_eu_paths.iter().map(|s| s[p_jy_idx]).collect();
    let (mj_ex, sej_ex) = mean_and_stderr(&idx_ex);
    let (mj_eu, sej_eu) = mean_and_stderr(&idx_eu);
    assert!(
        (mj_ex - mj_eu).abs() < 4.0 * (sej_ex + sej_eu) + 2e-3,
        "INF JY Exact ({mj_ex}) vs Euler ({mj_eu}) log-CPI mismatch"
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "CR LGM1F, CIR++, and CrState moments and martingales")]
fn test_cr_lgm1f_cirpp_crstate_moments_and_martingale() {
    let ref_date = Date::new(15, Month::January, 2024).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let gbp_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.04, dc.clone()).unwrap());
    let fx_gbp: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.18));

    let def_ts: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::new(ref_date, 0.025, dc));

    let ir0 = Box::new(
        IrLgm1fConstantParametrization::new(EURCurrency::new(), Arc::clone(&eur_yts), 0.008, 0.02, None)
            .unwrap(),
    );
    let ir1 = Box::new(
        IrLgm1fConstantParametrization::new(GBPCurrency::new(), Arc::clone(&gbp_yts), 0.010, 0.02, None)
            .unwrap(),
    );
    let fx0 = Box::new(FxBsConstantParametrization::new(GBPCurrency::new(), fx_gbp, 0.12, None).unwrap());
    let cr_lgm = Box::new(
        CrLgm1fParametrization::constant(
            EURCurrency::new(),
            Arc::clone(&def_ts),
            0.015,
            0.03,
            Some("CORP_LGM".to_string()),
        )
        .unwrap(),
    );
    let cr_state = Box::new(CrStateParametrization::new(0));

    let mut corr_ex = Matrix::identity(5);
    corr_ex[(0, 3)] = 0.25;
    corr_ex[(3, 0)] = 0.25;
    corr_ex[(0, 4)] = -0.35;
    corr_ex[(4, 0)] = -0.35;

    let cam_ex = Arc::new(
        CrossAssetModel::with_defaults(
            vec![
                CamParametrization::IrLgm1f(ir0.clone()),
                CamParametrization::IrLgm1f(ir1.clone()),
                CamParametrization::FxBs(fx0.clone()),
                CamParametrization::CrLgm1f(cr_lgm.clone()),
                CamParametrization::CrState(cr_state),
            ],
            Some(corr_ex.clone()),
        )
        .unwrap(),
    );

    let t = 2.0;
    let t2 = 5.0;
    let mut proc_ex = CrossAssetStateProcess::new(Arc::clone(&cam_ex)).unwrap();
    proc_ex.reset_cache(1);
    let paths_ex = simulate_paths(&proc_ex, t, 1, 5000, 21);

    let p_ir0 = cam_ex.p_idx(AssetType::Ir, 0, 0).unwrap();
    let p_crz = cam_ex.p_idx(AssetType::Cr, 0, 0).unwrap();
    let p_cry = cam_ex.p_idx(AssetType::Cr, 0, 1).unwrap();
    let p_crs = cam_ex.p_idx(AssetType::CrState, 0, 0).unwrap();

    let mut def_bond_vals = Vec::with_capacity(paths_ex.len());
    let mut ir_vals = Vec::with_capacity(paths_ex.len());
    let mut crs_vals = Vec::with_capacity(paths_ex.len());

    for st in &paths_ex {
        let (st_p, s_tilde) = cam_ex.crlgm1f_s(0, 0, t, t2, st[p_crz], st[p_cry]).unwrap();
        let bond = cam_ex.discount_bond_scalar(0, t, t2, st[p_ir0], None).unwrap();
        let num = cam_ex.numeraire_scalar(0, t, st[p_ir0], None).unwrap();
        def_bond_vals.push(st_p * s_tilde * bond / num);
        ir_vals.push(st[p_ir0]);
        crs_vals.push(st[p_crs]);
    }

    let (m_def, se_def) = mean_and_stderr(&def_bond_vals);
    let exp_def = eur_yts.discount_time(t2, true).unwrap() * def_ts.survival_probability_time(t2, true).unwrap();
    assert!(
        (m_def - exp_def).abs() < 4.0 * se_def + 5e-4,
        "CR LGM1F defaultable ZCB martingale: got {m_def} +- {se_def}, expected {exp_def}"
    );

    // Check CrState variance and IR-CrState covariance against analytical formulas
    let mean_crs = crs_vals.iter().sum::<Real>() / (crs_vals.len() as Real);
    let var_crs = crs_vals.iter().map(|v| (v - mean_crs).powi(2)).sum::<Real>() / ((crs_vals.len() - 1) as Real);
    let cov_ir_crs = ir_vals
        .iter()
        .zip(crs_vals.iter())
        .map(|(a, b)| a * b)
        .sum::<Real>()
        / ((ir_vals.len() - 1) as Real);
    let analytic_var_crs = crstate_crstate_covariance(&cam_ex, 0, 0, 0.0, t).unwrap();
    let analytic_cov_ir_crs = ir_crstate_covariance(&cam_ex, 0, 0, 0.0, t).unwrap();
    assert!((var_crs - analytic_var_crs).abs() < 0.05, "var_crs={var_crs} vs {analytic_var_crs}");
    assert!(
        (cov_ir_crs - analytic_cov_ir_crs).abs() < 0.002,
        "cov_ir_crs={cov_ir_crs} vs {analytic_cov_ir_crs}"
    );

    // CIR++ Euler martingale + standalone unshifted default_curve(asof_date)
    let cir_feller = CrCirppConstantWithFellerParametrization::new(
        EURCurrency::new(),
        None,
        0.35,
        0.03,
        0.08,
        0.02,
        false,
        false,
        2.0,
        Some("CIR_UNSHIFTED".to_string()),
    )
    .unwrap();
    let cir_model = CrCirpp::new(Box::new(cir_feller));
    let synth_curve = cir_model.default_curve(ref_date, None).unwrap();
    assert_eq!(synth_curve.reference_date(), ref_date);
    let s_1y = synth_curve.survival_probability_time(1.0, true).unwrap();
    assert!(s_1y > 0.0 && s_1y < 1.0);

    let cir_shifted = Box::new(
        CrCirppConstantParametrization::new(
            EURCurrency::new(),
            Some(Arc::clone(&def_ts)),
            0.30,
            0.03,
            0.08,
            0.02,
            true,
            Some("CIR_SHIFTED".to_string()),
        )
        .unwrap(),
    );
    let cam_cir = Arc::new(
        CrossAssetModel::new(
            vec![
                CamParametrization::IrLgm1f(ir0),
                CamParametrization::IrLgm1f(ir1),
                CamParametrization::FxBs(fx0),
                CamParametrization::CrLgm1f(cr_lgm),
                CamParametrization::CrCirpp(cir_shifted),
            ],
            None,
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );
    let steps = 100;
    let mut proc_cir = CrossAssetStateProcess::new(Arc::clone(&cam_cir)).unwrap();
    proc_cir.reset_cache(steps);
    let cir_paths = simulate_paths(&proc_cir, t, steps, 4000, 42);
    let p_cy = cam_cir.p_idx(AssetType::Cr, 1, 0).unwrap();
    let p_cs = cam_cir.p_idx(AssetType::Cr, 1, 1).unwrap();
    let mut cir_sp_vals = Vec::with_capacity(cir_paths.len());
    for st in &cir_paths {
        let (s_t, s_tilde) = cam_cir.crcirpp_s(1, t, t2, st[p_cy], st[p_cs]).unwrap();
        cir_sp_vals.push(s_t * s_tilde);
    }
    let (m_cir, se_cir) = mean_and_stderr(&cir_sp_vals);
    let exp_cir = def_ts.survival_probability_time(t2, true).unwrap();
    assert!(
        (m_cir - exp_cir).abs() < 4.0 * se_cir + 1e-3,
        "CR CIR++ Brigo-Alfonsi survival martingale: got {m_cir} +- {se_cir}, expected {exp_cir}"
    );
}

#[test]
#[expect(clippy::too_many_lines, reason = "COM Schwartz martingale and unified 7-asset-class Exact vs Euler test")]
fn test_com_schwartz_and_all_7_asset_classes_moments() {
    let ref_date = Date::new(15, Month::January, 2024).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.035, dc.clone()).unwrap());
    let eq_div_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.01, dc.clone()).unwrap());
    let fx_usd: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.90));
    let eq_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let base_cpi: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let dates = vec![
        ref_date.checked_add_period(Period::new(-3, TimeUnit::Months)).unwrap(),
        ref_date.checked_add_period(Period::new(1, TimeUnit::Years)).unwrap(),
        ref_date.checked_add_period(Period::new(5, TimeUnit::Years)).unwrap(),
        ref_date.checked_add_period(Period::new(10, TimeUnit::Years)).unwrap(),
    ];
    let inf_ts: Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure> =
        Arc::new(
            ZeroInflationCurve::new(
                ref_date,
                dates,
                vec![0.02, 0.02, 0.025, 0.025],
                Frequency::Monthly,
                dc.clone(),
                None,
            )
            .unwrap(),
        );
    let def_ts: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::new(ref_date, 0.02, dc.clone()));
    let price_ts: Arc<dyn PriceTermStructure> = Arc::new(
        FlatPriceTermStructure::new(ref_date, dc.clone(), EURCurrency::new(), 75.0).unwrap(),
    );

    // 1. Standalone COM Schwartz forward martingale check (drift_free_state = false and true)
    for drift_free in [false, true] {
        let com_p = Box::new(
            CommoditySchwartzPiecewiseConstantParametrization::new(
                EURCurrency::new(),
                "WTI",
                Arc::clone(&price_ts),
                Arc::clone(&fx_usd),
                0.25,
                0.40,
                vec![1.0, 2.0, 5.0],
                &[0.05, -0.02, 0.03],
                None,
                drift_free,
            )
            .unwrap(),
        );
        let com_model = CommoditySchwartzModel::new(com_p, CommoditySchwartzDiscretization::Exact);
        let proc = com_model.state_process();
        let paths = simulate_paths(proc.as_ref(), 3.0, 1, 8000, 42);
        let fwds: Vec<Real> = paths
            .iter()
            .map(|st| com_model.forward_price(3.0, 6.0, st, None).unwrap())
            .collect();
        let (mf, sef) = mean_and_stderr(&fwds);
        assert!(
            (mf - 75.0).abs() < 4.0 * sef + 0.25,
            "COM Schwartz (drift_free={drift_free}) E[F(t,T)]={mf} +- {sef} vs 75.0"
        );
    }

    // 2. Unified 7-asset-class CrossAssetModel Exact vs Euler comparison:
    // IR(EUR, USD) + FX(USDEUR) + INF(DK, JY) + CR(LGM1F) + EQ(BS) + COM(Schwartz) + CrState
    // Total Brownians = 2 (IR) + 1 (FX) + 1 (DK) + 2 (JY) + 1 (CR) + 1 (EQ) + 1 (COM) + 1 (CrState) = 10
    let ir0 = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            vec![1.0, 3.0],
            &[0.006, 0.007, 0.008],
            vec![2.0],
            &[0.02, 0.02],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let ir1 = Box::new(
        IrLgm1fConstantParametrization::new(USDCurrency::new(), Arc::clone(&usd_yts), 0.007, 0.03, None)
            .unwrap(),
    );
    let fx0 = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            Arc::clone(&fx_usd),
            vec![1.0, 3.0],
            &[0.14, 0.13, 0.12],
            None,
        )
        .unwrap(),
    );
    let inf_dk = Box::new(
        InfDkParametrization::constant(EURCurrency::new(), Arc::clone(&inf_ts), 0.006, 0.03, "DK_CPI", None)
            .unwrap(),
    );
    let jy_rr = InfLgm1fParametrization::constant(
        EURCurrency::new(),
        Arc::clone(&inf_ts),
        0.005,
        0.02,
        Some("JY_CPI".to_string()),
    )
    .unwrap();
    let jy_idx = Box::new(FxBsConstantParametrization::new(EURCurrency::new(), base_cpi, 0.03, None).unwrap());
    let inf_jy = Box::new(InfJyParametrization::new(jy_rr, jy_idx, "JY_CPI", true));
    let cr_lgm = Box::new(
        CrLgm1fParametrization::constant(
            EURCurrency::new(),
            def_ts,
            0.012,
            0.03,
            Some("CORP".to_string()),
        )
        .unwrap(),
    );
    let eq_bs = Box::new(
        EqBsConstantParametrization::new(
            EURCurrency::new(),
            "SX5E",
            eq_spot,
            Arc::clone(&fx_usd),
            0.18,
            Arc::clone(&eur_yts),
            eq_div_yts,
            None,
        )
        .unwrap(),
    );
    let com_bs = Box::new(
        CommoditySchwartzConstantParametrization::new(
            EURCurrency::new(),
            "BRENT",
            price_ts,
            fx_usd,
            0.22,
            0.35,
            0.0,
            false,
        )
        .unwrap(),
    );
    let cr_state = Box::new(CrStateParametrization::new(0));

    let mut corr = Matrix::identity(10);
    let set_c = |m: &mut Matrix, i: usize, j: usize, v: Real| {
        m[(i, j)] = v;
        m[(j, i)] = v;
    };
    set_c(&mut corr, 0, 2, -0.15); // IR0 - FX
    set_c(&mut corr, 0, 3, 0.20);  // IR0 - INF_DK
    set_c(&mut corr, 0, 6, 0.15);  // IR0 - CR
    set_c(&mut corr, 0, 7, 0.25);  // IR0 - EQ
    set_c(&mut corr, 7, 8, 0.30);  // EQ - COM
    set_c(&mut corr, 0, 9, -0.20); // IR0 - CrState

    let params = vec![
        CamParametrization::IrLgm1f(ir0),
        CamParametrization::IrLgm1f(ir1),
        CamParametrization::FxBs(fx0),
        CamParametrization::InfDk(inf_dk),
        CamParametrization::InfJy(inf_jy),
        CamParametrization::CrLgm1f(cr_lgm),
        CamParametrization::EqBs(eq_bs),
        CamParametrization::ComSchwartz(com_bs),
        CamParametrization::CrState(cr_state),
    ];

    let cam_ex = Arc::new(CrossAssetModel::with_defaults(params.clone(), Some(corr.clone())).unwrap());
    let cam_eu = Arc::new(
        CrossAssetModel::new(
            params,
            Some(corr),
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );

    assert_eq!(cam_ex.components(AssetType::Ir), 2);
    assert_eq!(cam_ex.components(AssetType::Fx), 1);
    assert_eq!(cam_ex.components(AssetType::Inf), 2);
    assert_eq!(cam_ex.components(AssetType::Cr), 1);
    assert_eq!(cam_ex.components(AssetType::Eq), 1);
    assert_eq!(cam_ex.components(AssetType::Com), 1);
    assert_eq!(cam_ex.components(AssetType::CrState), 1);
    assert_eq!(cam_ex.eq_index("SX5E").unwrap(), 0);
    assert_eq!(cam_ex.inf_index("JY_CPI").unwrap(), 1);
    assert_eq!(cam_ex.cr_name("CORP").unwrap(), 0);
    assert_eq!(cam_ex.com_index("BRENT").unwrap(), 0);

    let t = 1.5;
    let mut proc_ex =
        CrossAssetStateProcess::with_grid_day_counter(Arc::clone(&cam_ex), Some(dc.clone())).unwrap();
    proc_ex.reset_cache(1);
    let mut proc_eu = CrossAssetStateProcess::with_grid_day_counter(Arc::clone(&cam_eu), Some(dc)).unwrap();
    proc_eu.reset_cache(45);

    let ex_paths = simulate_paths(&proc_ex, t, 1, 2000, 99);
    let eu_paths = simulate_paths(&proc_eu, t, 45, 2000, 99);

    let dim = cam_ex.dimension();
    for state_idx in 0..dim {
        let v_ex: Vec<Real> = ex_paths.iter().map(|s| s[state_idx]).collect();
        let v_eu: Vec<Real> = eu_paths.iter().map(|s| s[state_idx]).collect();
        let (m_ex, se_ex) = mean_and_stderr(&v_ex);
        let (m_eu, se_eu) = mean_and_stderr(&v_eu);
        assert!(
            (m_ex - m_eu).abs() < 4.5 * (se_ex + se_eu) + 3e-3,
            "All-7-asset Exact ({m_ex} +- {se_ex}) vs Euler ({m_eu} +- {se_eu}) mean mismatch at state {state_idx}"
        );
    }
}
