#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! IR-FX CrossAssetModel moment, martingale, and Exact vs Euler tests
//! ported from `QuantExt/test/crossassetmodel.cpp`.

use rustingale_core::{Real, SimpleQuote, Time};
use rustingale_currencies::{EURCurrency, GBPCurrency, USDCurrency};
use rustingale_math::randomnumbers::{
    DirectionIntegers, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm};
use rustingale_methods::StochasticProcess;
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, TimeGrid};
use std::sync::Arc;

use rustingale_ore::models::cross_asset_model::{
    AssetType, CamParametrization, CrossAssetModel, Discretization,
};
use rustingale_ore::models::cross_asset_state_process::CrossAssetStateProcess;
use rustingale_ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale_ore::models::ir_lgm1f::IrLgm1fPiecewiseConstantParametrization;
use rustingale_ore::models::ir_model::IrMeasure;

struct Lgm5fFixture {
    cc_lgm_exact: Arc<CrossAssetModel>,
    cc_lgm_euler: Arc<CrossAssetModel>,
    eur_yts: Arc<dyn YieldTermStructure>,
    usd_yts: Arc<dyn YieldTermStructure>,
    gbp_yts: Arc<dyn YieldTermStructure>,
}

#[expect(clippy::too_many_lines, reason = "5-factor fixture setup")]
fn build_lgm5f_fixture() -> Lgm5fFixture {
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

    let ir_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let eur_alpha = [0.005, 0.006, 0.007, 0.008, 0.009, 0.009];
    let usd_alpha = [0.004, 0.005, 0.006, 0.007, 0.008, 0.008];
    let gbp_alpha = [0.006, 0.007, 0.008, 0.009, 0.010, 0.010];
    let kappa_times = vec![1.0, 3.0, 5.0];
    let eur_kappa = [0.03, 0.02, 0.01, 0.01];
    let usd_kappa = [0.04, 0.03, 0.02, 0.02];
    let gbp_kappa = [0.02, 0.02, 0.01, 0.01];

    let fx_times = vec![1.0, 2.0, 3.0, 4.0, 5.0];
    let usd_sigma = [0.20, 0.18, 0.17, 0.16, 0.15, 0.15];
    let gbp_sigma = [0.15, 0.14, 0.13, 0.12, 0.11, 0.11];

    let eur_p = Box::new(
        IrLgm1fPiecewiseConstantParametrization::new(
            EURCurrency::new(),
            Arc::clone(&eur_yts),
            ir_times.clone(),
            &eur_alpha,
            kappa_times.clone(),
            &eur_kappa,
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
            &usd_alpha,
            kappa_times.clone(),
            &usd_kappa,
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
            &gbp_alpha,
            kappa_times,
            &gbp_kappa,
            None,
            None,
            None,
        )
        .unwrap(),
    );
    let fx_usd_p = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            USDCurrency::new(),
            fx_eur_usd,
            fx_times.clone(),
            &usd_sigma,
            None,
        )
        .unwrap(),
    );
    let fx_gbp_p = Box::new(
        FxBsPiecewiseConstantParametrization::new(
            GBPCurrency::new(),
            fx_eur_gbp,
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

    let params = vec![
        CamParametrization::IrLgm1f(eur_p),
        CamParametrization::IrLgm1f(usd_p),
        CamParametrization::IrLgm1f(gbp_p),
        CamParametrization::FxBs(fx_usd_p),
        CamParametrization::FxBs(fx_gbp_p),
    ];

    let cc_lgm_exact = Arc::new(
        CrossAssetModel::new(
            params.clone(),
            Some(corr.clone()),
            SalvagingAlgorithm::None,
            IrMeasure::Lgm,
            Discretization::Exact,
            None,
            true,
        )
        .unwrap(),
    );
    let cc_lgm_euler = Arc::new(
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

    Lgm5fFixture {
        cc_lgm_exact,
        cc_lgm_euler,
        eur_yts,
        usd_yts,
        gbp_yts,
    }
}

fn simulate_terminal_states(
    model: Arc<CrossAssetModel>,
    horizon: Time,
    steps: usize,
    paths: usize,
) -> Vec<Array> {
    let dim = model.dimension();
    let factors = model.brownians() + model.aux_brownians();
    let mut proc = CrossAssetStateProcess::new(model).unwrap();
    let grid = TimeGrid::new(horizon, steps).unwrap();
    proc.reset_cache(steps);

    let mut rsg = SobolBrownianBridgeRsg::new(
        factors,
        steps,
        SobolBrownianGeneratorOrdering::Steps,
        42,
        DirectionIntegers::JoeKuoD7,
    )
    .unwrap();

    let mut terminal = Vec::with_capacity(paths);
    let x_init = proc.initial_values();
    for _ in 0..paths {
        let seq = rsg.next_sequence();
        let z = seq.value.as_slice();
        let mut x = x_init.clone();
        for s in 0..steps {
            let t0 = grid[s];
            let dt = grid.dt(s);
            let dw = Array::from_slice(&z[s * factors..(s + 1) * factors]);
            x = proc.evolve(t0, &x, dt, &dw).unwrap();
        }
        assert_eq!(x.len(), dim);
        terminal.push(x);
    }
    terminal
}

#[test]
fn test_lgm5f_moments_exact_vs_euler() {
    let fix = build_lgm5f_fixture();
    let t_horizon = 10.0;
    let steps = 100;
    let paths = 4096;

    let proc_exact = CrossAssetStateProcess::new(Arc::clone(&fix.cc_lgm_exact)).unwrap();
    let e_an = proc_exact
        .expectation(0.0, &proc_exact.initial_values(), t_horizon)
        .unwrap();
    let v_an = proc_exact
        .covariance(0.0, &proc_exact.initial_values(), t_horizon)
        .unwrap();

    let term_exact = simulate_terminal_states(Arc::clone(&fix.cc_lgm_exact), t_horizon, steps, paths);
    let term_euler = simulate_terminal_states(Arc::clone(&fix.cc_lgm_euler), t_horizon, steps, paths);

    let mut mean_ex = [0.0; 5];
    let mut mean_eu = [0.0; 5];
    for i in 0..paths {
        for j in 0..5 {
            mean_ex[j] += term_exact[i][j];
            mean_eu[j] += term_euler[i][j];
        }
    }
    for j in 0..5 {
        mean_ex[j] /= paths as Real;
        mean_eu[j] /= paths as Real;
    }

    let err_tol_mean = [2.0e-4, 2.0e-4, 2.0e-4, 2.0e-3, 2.0e-3];
    for j in 0..5 {
        assert!(
            (mean_ex[j] - e_an[j]).abs() < err_tol_mean[j],
            "Exact mean[{j}] = {}, expected {} (diff {})",
            mean_ex[j],
            e_an[j],
            mean_ex[j] - e_an[j]
        );
        assert!(
            (mean_eu[j] - e_an[j]).abs() < err_tol_mean[j],
            "Euler mean[{j}] = {}, expected {} (diff {})",
            mean_eu[j],
            e_an[j],
            mean_eu[j] - e_an[j]
        );
    }

    let mut cov_ex = Matrix::zeros(5, 5);
    let mut cov_eu = Matrix::zeros(5, 5);
    for i in 0..paths {
        for r in 0..5 {
            for c in 0..=r {
                cov_ex[(r, c)] += (term_exact[i][r] - mean_ex[r]) * (term_exact[i][c] - mean_ex[c]);
                cov_eu[(r, c)] += (term_euler[i][r] - mean_eu[r]) * (term_euler[i][c] - mean_eu[c]);
            }
        }
    }
    for r in 0..5 {
        for c in 0..=r {
            cov_ex[(r, c)] /= (paths - 1) as Real;
            cov_eu[(r, c)] /= (paths - 1) as Real;
            let tol = if r < 3 {
                2.0e-5
            } else if c < 3 {
                5.0e-5
            } else {
                2.0e-3
            };
            assert!(
                (cov_ex[(r, c)] - v_an[(r, c)]).abs() < tol,
                "Exact cov({r},{c}) = {}, expected {} (tol {tol})",
                cov_ex[(r, c)],
                v_an[(r, c)]
            );
            assert!(
                (cov_eu[(r, c)] - v_an[(r, c)]).abs() < tol,
                "Euler cov({r},{c}) = {}, expected {} (tol {tol})",
                cov_eu[(r, c)],
                v_an[(r, c)]
            );
        }
    }
}

#[test]
fn test_lgm5f_martingale_property() {
    let fix = build_lgm5f_fixture();
    let t = 5.0;
    let maturity = 10.0;
    let steps = 50;
    let paths = 4096;

    let term = simulate_terminal_states(Arc::clone(&fix.cc_lgm_exact), t, steps, paths);
    let mut pv_dom_bond = 0.0;
    let mut pv_usd_bond_in_eur = 0.0;
    let mut pv_gbp_bond_in_eur = 0.0;

    let p_ir0 = fix.cc_lgm_exact.p_idx(AssetType::Ir, 0, 0).unwrap();
    let p_ir1 = fix.cc_lgm_exact.p_idx(AssetType::Ir, 1, 0).unwrap();
    let p_ir2 = fix.cc_lgm_exact.p_idx(AssetType::Ir, 2, 0).unwrap();
    let p_fx0 = fix.cc_lgm_exact.p_idx(AssetType::Fx, 0, 0).unwrap();
    let p_fx1 = fix.cc_lgm_exact.p_idx(AssetType::Fx, 1, 0).unwrap();

    for x in &term {
        let num = fix.cc_lgm_exact.numeraire_scalar(0, t, x[p_ir0], None).unwrap();
        let b0 = fix
            .cc_lgm_exact
            .discount_bond_scalar(0, t, maturity, x[p_ir0], None)
            .unwrap();
        let b1 = fix
            .cc_lgm_exact
            .discount_bond_scalar(1, t, maturity, x[p_ir1], None)
            .unwrap();
        let b2 = fix
            .cc_lgm_exact
            .discount_bond_scalar(2, t, maturity, x[p_ir2], None)
            .unwrap();
        let fx_usd = x[p_fx0].exp();
        let fx_gbp = x[p_fx1].exp();

        pv_dom_bond += b0 / num;
        pv_usd_bond_in_eur += b1 * fx_usd / num;
        pv_gbp_bond_in_eur += b2 * fx_gbp / num;
    }

    pv_dom_bond /= paths as Real;
    pv_usd_bond_in_eur /= paths as Real;
    pv_gbp_bond_in_eur /= paths as Real;

    let ref_dom = fix.eur_yts.discount_time(maturity, true).unwrap();
    let ref_usd = 0.90 * fix.usd_yts.discount_time(maturity, true).unwrap();
    let ref_gbp = 1.35 * fix.gbp_yts.discount_time(maturity, true).unwrap();

    assert!(
        (pv_dom_bond - ref_dom).abs() < 1.0e-3,
        "EUR bond martingale failed: MC {pv_dom_bond} vs exact {ref_dom}"
    );
    assert!(
        (pv_usd_bond_in_eur - ref_usd).abs() < 2.5e-3,
        "USD bond in EUR martingale failed: MC {pv_usd_bond_in_eur} vs exact {ref_usd}"
    );
    assert!(
        (pv_gbp_bond_in_eur - ref_gbp).abs() < 3.0e-3,
        "GBP bond in EUR martingale failed: MC {pv_gbp_bond_in_eur} vs exact {ref_gbp}"
    );
    let _ = NullCalendar::new();
}
