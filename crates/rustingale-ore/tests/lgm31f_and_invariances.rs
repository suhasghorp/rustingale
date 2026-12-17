#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! Group 1 ORE `CrossAssetModel` integration tests:
//! - 31-factor (`Lgm31f`) PSD covariance, Exact vs Euler moments, and martingale check (`crossassetmodel2.cpp`)
//! - LGM MC shift invariance (`testLgmMcWithShift` in `crossassetmodel.cpp`)
//! - Cross-currency 3F foreign payouts vs `AnalyticCcLgmFxOptionEngine` (`testCcyLgm3fForeignPayouts`)
//! - LGM1F calibration (`testLgm1fCalibration`), vega bump (`crossassetmodelvega.cpp`), and pricing (`crossassetmodelpricing.cpp`)

use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Real, SimpleQuote};
use rustingale_currencies::{
    AUDCurrency, BGLCurrency, BYRCurrency, CADCurrency, CHFCurrency, CZKCurrency, DKKCurrency,
    EURCurrency, GBPCurrency, INRCurrency, JPYCurrency, NOKCurrency, PLNCurrency,
    SEKCurrency, SGDCurrency, USDCurrency,
};
use rustingale_indexes::Euribor;
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::matrix_utilities::SymmetricSchurDecomposition;
use rustingale_math::optimization::{BoundaryConstraint, Constraint, EndCriteria, LevenbergMarquardt};
use rustingale_math::randomnumbers::{
    DirectionIntegers, InverseCumulativeRsg, MersenneTwisterUniformRng,
    RandomSequenceGenerator, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm};
use rustingale_methods::StochasticProcess;
use rustingale_models::calibration::{CalibrationErrorType, CalibrationHelper};
use rustingale_models::shortrate::calibration_helpers::SwaptionPricer;
use rustingale_models::shortrate::swaption_helper::{SwaptionHelper, SwaptionHelperTerms};
use rustingale_termstructures::{FlatForward, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Month, Period, TimeGrid, TimeUnit};
use std::sync::Arc;

use rustingale_ore::models::cross_asset_model::{
    AssetType, CamParametrization, CrossAssetModel, Discretization, SharedCrossAssetModel,
};
use rustingale_ore::models::cross_asset_state_process::CrossAssetStateProcess;
use rustingale_ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale_ore::models::ir_lgm1f::{
    IrLgm1fConstantParametrization, IrLgm1fParametrization,
    IrLgm1fPiecewiseConstantHullWhiteAdaptor, IrLgm1fPiecewiseConstantParametrization,
};
use rustingale_ore::models::ir_model::IrMeasure;
use rustingale_ore::models::lgm::{IrLgm1fStateProcess, LinearGaussMarkovModel};
use rustingale_ore::pricing_engines::analytic_cc_lgm_fx_option_engine::AnalyticCcLgmFxOptionEngine;
use rustingale_ore::pricing_engines::analytic_lgm_swaption_engine::{
    AnalyticLgmSwaptionEngine, FloatSpreadMapping,
};

#[expect(clippy::too_many_lines, reason = "constructs 31-factor LGM IR+FX fixture matching ORE Lgm31fTestData")]
fn build_lgm31f_models() -> (Date, Arc<dyn YieldTermStructure>, Arc<CrossAssetModel>, Arc<CrossAssetModel>) {
    let ref_date = Date::new(18, Month::December, 2015).unwrap();
    let dc_isda = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc_isda).unwrap());

    // 16 IR currencies (EUR domestic + 15 foreign incl. 3 CPI proxy ccys from ORE Lgm31fTestData)
    let ir_ccys = [
        EURCurrency::new(),
        USDCurrency::new(),
        GBPCurrency::new(),
        CHFCurrency::new(),
        JPYCurrency::new(),
        AUDCurrency::new(),
        CADCurrency::new(),
        DKKCurrency::new(),
        NOKCurrency::new(),
        PLNCurrency::new(),
        SEKCurrency::new(),
        SGDCurrency::new(),
        INRCurrency::new(),
        BGLCurrency::new(),
        BYRCurrency::new(),
        CZKCurrency::new(),
    ];

    let fx_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let alpha_times = vec![1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0];
    let fx_times = vec![0.5, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0];

    let mut params = Vec::with_capacity(31);
    for (idx, ccy) in ir_ccys.iter().enumerate() {
        let base_alpha = 0.005 + 0.0005 * (idx % 5) as Real;
        let alphas: Vec<Real> = (0..=alpha_times.len())
            .map(|k| base_alpha * (1.0 + 0.05 * k as Real))
            .collect();
        let kap = 0.015 + 0.004 * (idx % 4) as Real;
        params.push(CamParametrization::IrLgm1f(Box::new(
            IrLgm1fPiecewiseConstantParametrization::new(
                ccy.clone(),
                Arc::clone(&yts),
                alpha_times.clone(),
                &alphas,
                vec![],
                &[kap],
                None,
                None,
                None,
            )
            .unwrap(),
        )));
    }
    for (idx, ccy) in ir_ccys.iter().skip(1).enumerate() {
        let base_sig = if idx >= 12 { 0.0075 } else { 0.08 + 0.01 * (idx % 6) as Real };
        let sigs: Vec<Real> = (0..=fx_times.len())
            .map(|k| base_sig * (1.0 - 0.02 * k as Real))
            .collect();
        params.push(CamParametrization::FxBs(Box::new(
            FxBsPiecewiseConstantParametrization::new(
                ccy.clone(),
                Arc::clone(&fx_spot),
                if idx >= 12 { vec![] } else { fx_times.clone() },
                if idx >= 12 { &[0.0075] } else { &sigs },
                None,
            )
            .unwrap(),
        )));
    }

    // Generate deterministic 31x31 PSD correlation matrix
    let mut rng = MersenneTwisterUniformRng::new(1234);
    let mut a = Matrix::zeros(31, 31);
    for i in 0..31 {
        for j in 0..=i {
            let v = rng.next_real() - 0.5;
            a[(i, j)] = v;
            a[(j, i)] = v;
        }
    }
    let b = &a * &a.transpose();
    let mut rho = Matrix::zeros(31, 31);
    for i in 0..31 {
        for j in 0..=i {
            let c = b[(i, j)] / (b[(i, i)] * b[(j, j)]).sqrt();
            rho[(i, j)] = c;
            rho[(j, i)] = c;
        }
    }

    let exact = Arc::new(
        CrossAssetModel::new(
            params.clone(),
            Some(rho.clone()),
            SalvagingAlgorithm::Spectral,
            IrMeasure::Lgm,
            Discretization::Exact,
            None,
            true,
        )
        .unwrap(),
    );
    let euler = Arc::new(
        CrossAssetModel::new(
            params,
            Some(rho),
            SalvagingAlgorithm::Spectral,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );
    (ref_date, yts, exact, euler)
}

#[test]
fn test_lgm31f_positive_covariance() {
    let (ref_date, _yts, exact, _euler) = build_lgm31f_models();
    let dc_isda = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::new(Target::new());

    let mut sim_times = vec![0.0];
    for i in 1..=118_i32 {
        let d = cal
            .advance(ref_date, i, TimeUnit::Months, BusinessDayConvention::Following, false)
            .unwrap();
        sim_times.push(dc_isda.year_fraction(ref_date, d));
    }
    for i in 1..=40_i32 {
        let d = cal
            .advance(
                ref_date,
                117 + 3 * i,
                TimeUnit::Months,
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        sim_times.push(dc_isda.year_fraction(ref_date, d));
    }
    for i in 1..=31_i32 {
        let d = cal
            .advance(ref_date, 19 + i, TimeUnit::Years, BusinessDayConvention::Following, false)
            .unwrap();
        sim_times.push(dc_isda.year_fraction(ref_date, d));
    }

    let p_exact = CrossAssetStateProcess::new(exact).unwrap();
    let x0 = p_exact.initial_values();
    for w in sim_times.windows(2) {
        let cov = p_exact.covariance(w[0], &x0, w[1] - w[0]).unwrap();
        let ssd = SymmetricSchurDecomposition::new(&cov).unwrap();
        for &ev in ssd.eigenvalues().as_slice() {
            assert!(
                ev >= -1.0e-12,
                "negative eigenvalue {ev} at step ({}, {})",
                w[0],
                w[1]
            );
        }
    }

    let big_cov = p_exact.covariance(0.0, &x0, *sim_times.last().unwrap()).unwrap();
    let ssd_big = SymmetricSchurDecomposition::new(&big_cov).unwrap();
    for &ev in ssd_big.eigenvalues().as_slice() {
        assert!(ev >= -1.0e-12, "negative eigenvalue {ev} for single 50Y step");
    }
}

#[test]
fn test_lgm31f_moments_and_martingale() {
    let (_ref_date, yts, exact, euler) = build_lgm31f_models();
    let p_exact = CrossAssetStateProcess::new(Arc::clone(&exact)).unwrap();
    let mut p_euler = CrossAssetStateProcess::new(Arc::clone(&euler)).unwrap();

    let t = 2.0;
    let steps = 20;
    let paths = 4000;
    let grid = TimeGrid::new(t, steps).unwrap();
    p_euler.reset_cache(steps);

    let x0 = p_exact.initial_values();
    let e_an = p_exact.expectation(0.0, &x0, t).unwrap();

    let factors = p_euler.factors();
    let mut rsg = SobolBrownianBridgeRsg::new(
        factors,
        steps,
        SobolBrownianGeneratorOrdering::Steps,
        42,
        DirectionIntegers::JoeKuoD7,
    )
    .unwrap();

    let dim = 31;
    let mut sums = vec![0.0; dim];
    let mut mart_sums = [0.0; 13];
    for _ in 0..paths {
        let mut x = x0.clone();
        let draw = rsg.next_sequence();
        for step in 0..steps {
            let t0 = grid.times()[step];
            let dt = grid.dt(step);
            let off = step * factors;
            let dw = Array::from_vec(draw.value[off..off + factors].to_vec());
            x = p_euler.evolve(t0, &x, dt, &dw).unwrap();
        }
        for k in 0..dim {
            sums[k] += x[k];
        }
        let n0 = exact.numeraire_scalar(0, t, x[0], None).unwrap();
        mart_sums[0] += 1.0 / n0;
        for ii in 1..13 {
            mart_sums[ii] += x[16 + ii - 1].exp() / n0;
        }
    }

    for k in 0..dim {
        let mean_k = sums[k] / Real::from(paths);
        assert!(
            (mean_k - e_an[k]).abs() < 5.0e-3,
            "31F mean mismatch at state {k}: MC={mean_k}, analytic={}",
            e_an[k]
        );
    }

    let theo_yield = -yts.discount_time(t, true).unwrap().ln() / t;
    for (ii, &ms) in mart_sums.iter().enumerate() {
        let sim_yield = -(ms / Real::from(paths)).ln() / t;
        assert!(
            (sim_yield - theo_yield).abs() < 5.0e-4,
            "31F martingale ccy {ii}: sim_yield={sim_yield}, theo_yield={theo_yield}"
        );
    }
}

#[test]
fn test_lgm_mc_with_shift() {
    let ref_date = Date::new(12, Month::January, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc).unwrap());
    let df_t = yts.discount_time(50.0, true).unwrap();

    let t = 50.0;
    let t_shifts: [Real; 6] = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0];
    let eom_tols = [0.17, 0.05, 0.02, 0.01, 0.005, 1.0e-12];
    let pairs = 10_000_usize;

    let mt = MersenneTwisterUniformRng::new(42);
    let unif = RandomSequenceGenerator::new(1, mt).unwrap();
    let mut rsg = InverseCumulativeRsg::<_, InverseCumulativeNormal>::new(unif);

    for (&ts, &tol) in t_shifts.iter().zip(eom_tols.iter()) {
        let mut lgm_p =
            IrLgm1fConstantParametrization::new(EURCurrency::new(), Arc::clone(&yts), 0.01, 0.01, None)
                .unwrap();
        lgm_p.set_shift(-(1.0 - (-0.01 * ts).exp()) / 0.01);
        let proc = IrLgm1fStateProcess::new(Box::new(lgm_p.clone()));
        let model = LinearGaussMarkovModel::new(
            Box::new(lgm_p),
            IrMeasure::Lgm,
            rustingale_ore::models::ir_model::LgmDiscretization::Exact,
            true,
            None,
        )
        .unwrap();

        let x0 = proc.initial_values();
        let mut vals = Vec::with_capacity(2 * pairs);
        for _ in 0..pairs {
            let z = rsg.next_sequence().value[0];
            let xp = proc.evolve(0.0, &x0, t, &Array::from_vec(vec![z])).unwrap();
            let xm = proc.evolve(0.0, &x0, t, &Array::from_vec(vec![-z])).unwrap();
            vals.push(1.0 / model.numeraire_scalar(t, xp[0], None).unwrap());
            vals.push(1.0 / model.numeraire_scalar(t, xm[0], None).unwrap());
        }
        let n = vals.len() as Real;
        let mean = vals.iter().sum::<Real>() / n;
        let var = vals.iter().map(|v| (v - mean).powi(2)).sum::<Real>() / (n - 1.0);
        let stderr = (var / n).sqrt();
        assert!(stderr / df_t <= tol, "shift={ts}: rel stderr {} > {tol}", stderr / df_t);
        assert!(
            (mean / df_t - 1.0).abs() <= tol,
            "shift={ts}: rel bias {} > {tol}",
            (mean / df_t - 1.0).abs()
        );
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "3-factor LGM foreign payouts MC vs analytic comparison")]
fn test_ccy_lgm3f_foreign_payouts() {
    let ref_date = Date::new(30, Month::July, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let usd_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.05, dc).unwrap());

    let dates_eur = [
        Date::new(15, Month::July, 2016).unwrap(),
        Date::new(15, Month::July, 2017).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
        Date::new(15, Month::July, 2019).unwrap(),
        Date::new(15, Month::July, 2020).unwrap(),
    ];
    let dates_usd = [
        Date::new(13, Month::April, 2016).unwrap(),
        Date::new(13, Month::September, 2016).unwrap(),
        Date::new(13, Month::April, 2017).unwrap(),
        Date::new(13, Month::September, 2017).unwrap(),
        Date::new(13, Month::April, 2018).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
        Date::new(13, Month::April, 2019).unwrap(),
        Date::new(13, Month::September, 2019).unwrap(),
    ];
    let dates_fx = [
        Date::new(15, Month::July, 2016).unwrap(),
        Date::new(15, Month::October, 2016).unwrap(),
        Date::new(15, Month::May, 2017).unwrap(),
        Date::new(13, Month::September, 2017).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
    ];

    let eur_vols: Vec<Real> = (0..=dates_eur.len())
        .map(|i| 0.0050 + 0.0030 * (-0.3 * i as Real).exp())
        .collect();
    let usd_vols: Vec<Real> = (0..=dates_usd.len())
        .map(|i| 0.0030 + 0.0080 * (-0.3 * i as Real).exp())
        .collect();
    let fx_vols: Vec<Real> = (0..=dates_fx.len())
        .map(|i| 0.15 + 0.05 * (-0.3 * i as Real).exp())
        .collect();

    let alpha_times_eur: Vec<Real> = dates_eur.iter().map(|&d| eur_yts.time_from_reference(d)).collect();
    let alpha_times_usd: Vec<Real> = dates_usd.iter().map(|&d| eur_yts.time_from_reference(d)).collect();
    let fx_times: Vec<Real> = dates_fx.iter().map(|&d| eur_yts.time_from_reference(d)).collect();

    let fx0_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.90));
    let eur_p = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            alpha_times_eur,
            &eur_vols,
            vec![],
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
            alpha_times_usd,
            &usd_vols,
            vec![],
            &[0.04],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let fx_p = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            Arc::clone(&fx0_quote),
            fx_times,
            &fx_vols,
            None,
        )
        .unwrap(),
    );

    let mut cam = CrossAssetModel::with_defaults(
        vec![
            CamParametrization::IrLgm1f(eur_p),
            CamParametrization::IrLgm1f(usd_p),
            CamParametrization::FxBs(fx_p),
        ],
        None,
    )
    .unwrap();
    cam.set_correlation(AssetType::Ir, 0, AssetType::Ir, 1, -0.2, 0, 0).unwrap();
    cam.set_correlation(AssetType::Ir, 0, AssetType::Fx, 0, 0.8, 0, 0).unwrap();
    cam.set_correlation(AssetType::Ir, 1, AssetType::Fx, 0, -0.5, 0, 0).unwrap();
    let cam = Arc::new(cam);

    let mut proc = CrossAssetStateProcess::new(Arc::clone(&cam)).unwrap();
    let expiry = ref_date.checked_add_days(5 * 365).unwrap();
    let t = eur_yts.time_from_reference(expiry);
    let steps = 10;
    proc.reset_cache(steps);
    let grid = TimeGrid::new(t, steps).unwrap();
    let paths = 16_384;
    let mut rsg = SobolBrownianBridgeRsg::new(
        proc.factors(),
        steps,
        SobolBrownianGeneratorOrdering::Steps,
        121,
        DirectionIntegers::JoeKuoD7,
    )
    .unwrap();

    let fx_engine = AnalyticCcLgmFxOptionEngine::new(&cam, 0);
    let fx_opt = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 0.9), expiry);
    let analytic_fx_npv = fx_engine.calculate(&fx_opt).unwrap().value;

    let mut cash_vals = Vec::with_capacity(paths);
    let mut fx_opt_vals = Vec::with_capacity(paths);
    for _ in 0..paths {
        let mut x = proc.initial_values();
        let draw = rsg.next_sequence();
        for step in 0..steps {
            let t0 = grid.times()[step];
            let dt = grid.dt(step);
            let off = step * proc.factors();
            let dw = Array::from_vec(draw.value[off..off + proc.factors()].to_vec());
            x = proc.evolve(t0, &x, dt, &dw).unwrap();
        }
        let fx_t = x[2].exp();
        let num_t = cam.numeraire_scalar(0, t, x[0], None).unwrap();
        cash_vals.push(fx_t / num_t);
        fx_opt_vals.push((fx_t - 0.9).max(0.0) / num_t);
    }

    let mean_cash = cash_vals.iter().sum::<Real>() / paths as Real;
    let mean_fx = fx_opt_vals.iter().sum::<Real>() / paths as Real;
    let expected_cash = usd_yts.discount_time(t, true).unwrap() * fx0_quote.value().unwrap();
    assert!(
        (mean_cash - expected_cash).abs() < 5.0e-4,
        "USD cashflow under EUR numeraire: MC={mean_cash}, expected={expected_cash}"
    );
    assert!(
        (mean_fx - analytic_fx_npv).abs() < 5.0e-4,
        "USD-EUR FX option: MC={mean_fx}, analytic={analytic_fx_npv}"
    );
}

fn build_swaption_helper(
    maturity: Date,
    tenor_years: i32,
    vol: Real,
    strike: Option<Real>,
    euribor6m: &Arc<rustingale_indexes::IborIndex>,
    eur_yts: &Arc<dyn YieldTermStructure>,
    pricer: Arc<dyn SwaptionPricer>,
) -> SwaptionHelper {
    let mut h = SwaptionHelper::from_terms(
        &SwaptionHelperTerms {
            error_type: CalibrationErrorType::RelativePriceError,
            strike,
            nominal: 1.0,
            volatility_type: VolatilityType::Normal,
            shift: 0.0,
            ..SwaptionHelperTerms::new(
                maturity,
                Period::new(tenor_years, TimeUnit::Years),
                Arc::clone(euribor6m),
                Period::new(1, TimeUnit::Years),
                DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
                DayCounter::new(Actual360::new()),
            )
        },
        Arc::new(SimpleQuote::new(vol)),
        eur_yts,
        eur_yts.reference_date(),
    )
    .unwrap();
    h.set_pricer(pricer);
    h
}

#[test]
#[expect(clippy::too_many_lines, reason = "calibration vega bump, iterative & global calibration, and strike pricing consistency")]
fn test_lgm1f_calibration_vega_bump_and_pricing() {
    let eval_date = Date::new(12, Month::January, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let eur_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, 0.02, dc).unwrap());
    let euribor6m = Arc::new(
        Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(Arc::clone(&eur_yts)))
            .unwrap()
            .into_ibor(),
    );

    let step_dates = vec![
        Date::new(15, Month::July, 2016).unwrap(),
        Date::new(15, Month::July, 2017).unwrap(),
        Date::new(15, Month::July, 2018).unwrap(),
        Date::new(15, Month::July, 2019).unwrap(),
        Date::new(15, Month::July, 2020).unwrap(),
    ];
    let step_times: Vec<Real> = step_dates.iter().map(|&d| eur_yts.time_from_reference(d)).collect();
    let sigmas = vec![0.005; step_dates.len() + 1];
    let kappas = vec![0.02; step_dates.len() + 1];

    let build_shared = |init_sig: &[Real]| {
        let p = Box::new(
            IrLgm1fPiecewiseConstantHullWhiteAdaptor::new(
                EURCurrency::new(),
                Arc::clone(&eur_yts),
                step_times.clone(),
                init_sig,
                step_times.clone(),
                &kappas,
                None,
                None,
                None,
            )
            .unwrap(),
        );
        SharedCrossAssetModel::from_model(
            CrossAssetModel::with_defaults(vec![CamParametrization::IrLgm1f(p)], None).unwrap(),
        )
    };

    let build_basket = |vols: &[Real], eng: Arc<dyn SwaptionPricer>| {
        vols.iter()
            .enumerate()
            .map(|(i, &v)| {
                let d = if i < step_dates.len() {
                    step_dates[i]
                } else {
                    step_dates.last().unwrap().checked_add_days(365).unwrap()
                };
                build_swaption_helper(
                    d,
                    10,
                    v,
                    Some(0.04),
                    &euribor6m,
                    &eur_yts,
                    Arc::clone(&eng),
                )
            })
            .collect::<Vec<_>>()
    };

    // 1. Vega bump test (crossassetmodelvega.cpp::testLgmCalibrationVegaBump)
    let bump = 1.0e-6;
    let base_vols = vec![0.015; step_dates.len() + 1];
    let mut bumped_vols = base_vols.clone();
    bumped_vols[3] += bump;

    let mut cam1 = build_shared(&sigmas);
    let mut cam2 = build_shared(&sigmas);
    let eng1: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &cam1,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let eng2: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &cam2,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let mut b1 = build_basket(&base_vols, eng1);
    let mut b2 = build_basket(&bumped_vols, eng2);
    let mut lm = LevenbergMarquardt::default();
    let ec = EndCriteria::new(1000, Some(500), 1e-12, 1e-12, Some(1e-12)).unwrap();

    cam1.calibrate_ir_lgm1f_volatilities_iterative(0, &mut b1, &mut lm, &ec, None, &[])
        .unwrap();
    cam2.calibrate_ir_lgm1f_volatilities_iterative(0, &mut b2, &mut lm, &ec, None, &[])
        .unwrap();

    for i in 0..b1.len() {
        let m1 = b1[i].model_value().unwrap();
        let m2 = b2[i].model_value().unwrap();
        let vega = (m1 - m2).abs() / bump;
        if i == 3 {
            assert!(vega > 0.0, "expected positive bumped swaption vega at index 3");
        } else {
            assert!(vega < 1.0e-4, "unbumped swaption #{i} vega={vega} >= 1e-4");
        }
    }

    // 2. Global + iterative calibration pricing consistency (crossassetmodelpricing.cpp & testLgm1fCalibration)
    let ramp_vols: Vec<Real> = (0..=step_dates.len()).map(|i| 0.020 + 0.005 * i as Real).collect();
    let mut cam3 = build_shared(&sigmas);
    let eng3: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &cam3,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let mut b3 = build_basket(&ramp_vols, eng3);
    cam3.calibrate_ir_lgm1f_volatilities_iterative(0, &mut b3, &mut lm, &ec, None, &[])
        .unwrap();
    for (i, h) in b3.iter().enumerate() {
        let diff = (h.market_value() - h.model_value().unwrap()).abs();
        assert!(diff < 1.0e-6, "iterative calibration fit failed at #{i}: diff={diff}");
    }

    // 2b. Iterative reversion calibration (starting with known alphas + perturbed kappas)
    let mut cam4 = build_shared(&sigmas);
    let eng4: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &cam4,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let mut b4_rev = build_basket(&ramp_vols, eng4);
    cam4.calibrate_ir_lgm1f_volatilities_iterative(0, &mut b4_rev, &mut lm, &ec, None, &[])
        .unwrap();
    cam4.calibrate_ir_lgm1f_reversions_iterative(0, &mut b4_rev, &mut lm, &ec, None, &[])
        .unwrap();
    for (i, h) in b4_rev.iter().enumerate() {
        let diff = (h.market_value() - h.model_value().unwrap()).abs();
        assert!(diff < 1.0e-6, "reversion calibration fit degraded at #{i}: diff={diff}");
    }

    // 2c. Global calibration over piecewise vols (6) + constant kappa (1) using a fresh model
    // and a self-consistent 12-swaption surface (5Y + 10Y tenors) implied from a target LGM model
    let cam5_p = Box::new(
        IrLgm1fPiecewiseConstantHullWhiteAdaptor::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            step_times.clone(),
            &sigmas,
            vec![],
            &[0.02],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let mut cam5 = SharedCrossAssetModel::from_model(
        CrossAssetModel::with_defaults(vec![CamParametrization::IrLgm1f(cam5_p)], None).unwrap(),
    );
    let eng5: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_shared_model(
            &cam5,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let target_sigmas: Vec<Real> = (0..=step_dates.len()).map(|i| 0.008 + 0.001 * i as Real).collect();
    let target_p = Box::new(
        IrLgm1fPiecewiseConstantHullWhiteAdaptor::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            step_times.clone(),
            &target_sigmas,
            vec![],
            &[0.035],
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let target_cam = CrossAssetModel::with_defaults(vec![CamParametrization::IrLgm1f(target_p)], None).unwrap();
    let target_eng: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_cross_asset_model(
            &target_cam,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let mut b5_global: Vec<SwaptionHelper> = Vec::with_capacity(12);
    for (i, _) in ramp_vols.iter().enumerate() {
        let d = if i < step_dates.len() {
            step_dates[i]
        } else {
            step_dates.last().unwrap().checked_add_days(365).unwrap()
        };
        for tenor in [2, 10] {
            let probe = build_swaption_helper(
                d,
                tenor,
                0.015,
                None,
                &euribor6m,
                &eur_yts,
                Arc::clone(&target_eng),
            );
            let target_px = probe.model_value().unwrap();
            let imp_vol = probe
                .implied_volatility(target_px, 1.0e-10, 200, 1.0e-4, 0.20)
                .unwrap();
            b5_global.push(build_swaption_helper(
                d,
                tenor,
                imp_vol,
                None,
                &euribor6m,
                &eur_yts,
                Arc::clone(&eng5),
            ));
        }
    }
    let mut lm_global = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec_global = EndCriteria::new(1000, Some(500), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();
    let global_constraint: Arc<dyn Constraint> = Arc::new(BoundaryConstraint::new(0.001, 0.5));
    cam5.calibrate_ir_lgm1f_global(
        0,
        &mut b5_global,
        &mut lm_global,
        &ec_global,
        Some(global_constraint),
        &[],
    )
    .unwrap();
    for (i, h) in b5_global.iter().enumerate() {
        let diff = (h.market_value() - h.model_value().unwrap()).abs();
        assert!(diff < 1.0e-6, "global calibration fit failed at #{i}: diff={diff}");
    }
    let cal_kappa = cam5.snapshot().ir_lgm1f(0).unwrap().parameter_values(1)[0];
    assert!(
        (cal_kappa - 0.035).abs() < 1.0e-3,
        "global calibration kappa recovery failed: got {cal_kappa}, expected 0.035"
    );

    // Higher calibrated vol regime produces strictly higher swaption prices across strikes [0%, 6%]
    let low_snap = cam1.snapshot();
    let high_snap = cam3.snapshot();
    let low_eng: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_cross_asset_model(
            &low_snap,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    let high_eng: Arc<dyn SwaptionPricer> = Arc::new(
        AnalyticLgmSwaptionEngine::from_cross_asset_model(
            &high_snap,
            0,
            None,
            FloatSpreadMapping::ProRata,
            0.0,
        )
        .unwrap(),
    );
    for k_step in 0..=3 {
        let strike = 0.02 * Real::from(k_step);
        for &d in &step_dates {
            let h_low = build_swaption_helper(
                d,
                10,
                0.02,
                Some(strike),
                &euribor6m,
                &eur_yts,
                Arc::clone(&low_eng),
            );
            let h_high = build_swaption_helper(
                d,
                10,
                0.02,
                Some(strike),
                &euribor6m,
                &eur_yts,
                Arc::clone(&high_eng),
            );
            let p_low = h_low.model_value().unwrap();
            let p_high = h_high.model_value().unwrap();
            assert!(
                p_high > p_low,
                "expected high-vol swaption ({p_high}) > low-vol ({p_low}) at strike={strike}"
            );
        }
    }
}
