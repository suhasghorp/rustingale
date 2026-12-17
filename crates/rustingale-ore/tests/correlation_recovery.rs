#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! Correlation-recovery tests ported from `QuantExt/test/crossassetmodel.cpp`:
//! - `testCorrelationRecovery`
//! - `testIrFxCrCorrelationRecovery`
//! - `testIrFxInfCrCorrelationRecovery`
//! - `testIrFxInfCrEqCorrelationRecovery`

use rustingale_core::{Quote, Rounding, SimpleQuote};
use rustingale_currencies::Currency;
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_math::{Matrix, SalvagingAlgorithm};
use rustingale_methods::StochasticProcess;
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::inflation::ZeroInflationCurve;
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Frequency, Month, Period, TimeUnit};
use std::sync::Arc;

use rustingale_ore::models::cr_lgm1f::CrLgm1fParametrization;
use rustingale_ore::models::cross_asset_model::{
    CamParametrization, CrossAssetModel, Discretization,
};
use rustingale_ore::models::cross_asset_state_process::CrossAssetStateProcess;
use rustingale_ore::models::eq_bs::EqBsPiecewiseConstantParametrization;
use rustingale_ore::models::fx_bs::FxBsPiecewiseConstantParametrization;
use rustingale_ore::models::inf_dk::InfDkParametrization;
use rustingale_ore::models::ir_lgm1f::IrLgm1fConstantParametrization;
use rustingale_ore::models::ir_model::IrMeasure;

fn pseudo_currency(id: usize) -> Currency {
    let code = format!("DUM{id:02}");
    Currency::new(
        format!("Dummy {id}"),
        code.clone(),
        id as i32,
        code,
        "",
        100,
        Rounding::none(),
    )
}

fn random_psd_correlation(dim: usize, rng: &mut MersenneTwisterUniformRng) -> Matrix {
    let mut b = Matrix::zeros(dim, dim);
    for _ in 0..100 {
        let mut a = Matrix::zeros(dim, dim);
        for i in 0..dim {
            for j in 0..=i {
                let u = rng.next_real() - 0.5;
                a[(i, j)] = u;
                a[(j, i)] = u;
            }
        }
        b = &a * &a.transpose();
        let all_pos = (0..dim).all(|i| b[(i, i)] >= 1.0e-5);
        if all_pos {
            break;
        }
    }
    let mut c = Matrix::zeros(dim, dim);
    for i in 0..dim {
        for j in 0..=i {
            let v = b[(i, j)] / (b[(i, i)] * b[(j, j)]).sqrt();
            c[(i, j)] = v;
            c[(j, i)] = v;
        }
    }
    c
}

#[test]
fn test_correlation_recovery_ir_fx() {
    let ref_date = Date::new(30, Month::July, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.01, dc).unwrap());
    let fx_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let mut rng = MersenneTwisterUniformRng::new(42);
    let dt = 1.0e-6;
    let tol = 1.0e-7;

    for &n_ccy in &[1_usize, 2, 3, 4, 5, 10, 20] {
        let ccys: Vec<Currency> = (0..n_ccy).map(pseudo_currency).collect();
        let dim = 2 * n_ccy - 1;
        let c = random_psd_correlation(dim, &mut rng);

        let mut params = Vec::with_capacity(dim);
        for ccy in &ccys {
            params.push(CamParametrization::IrLgm1f(Box::new(
                IrLgm1fConstantParametrization::new(ccy.clone(), Arc::clone(&yts), 0.01, 0.01, None)
                    .unwrap(),
            )));
        }
        for ccy in ccys.iter().skip(1) {
            params.push(CamParametrization::FxBs(Box::new(
                FxBsPiecewiseConstantParametrization::new(
                    ccy.clone(),
                    Arc::clone(&fx_spot),
                    vec![],
                    &[0.10],
                    None,
                )
                .unwrap(),
            )));
        }

        let m_exact = Arc::new(
            CrossAssetModel::new(
                params.clone(),
                Some(c.clone()),
                SalvagingAlgorithm::Spectral,
                IrMeasure::Lgm,
                Discretization::Exact,
                None,
                true,
            )
            .unwrap(),
        );
        let m_euler = Arc::new(
            CrossAssetModel::new(
                params,
                Some(c.clone()),
                SalvagingAlgorithm::Spectral,
                IrMeasure::Lgm,
                Discretization::Euler,
                None,
                true,
            )
            .unwrap(),
        );

        let p_euler = CrossAssetStateProcess::new(m_euler).unwrap();
        let p_exact = CrossAssetStateProcess::new(m_exact).unwrap();
        let x0 = p_euler.initial_values();
        let c1 = p_euler.covariance(dt, &x0, dt).unwrap();
        let c2 = p_exact.covariance(0.0, &x0, dt).unwrap();

        for i in 0..dim {
            for j in 0..=i {
                let r1 = c1[(i, j)] / (c1[(i, i)] * c1[(j, j)]).sqrt();
                let r2 = c2[(i, j)] / (c2[(i, i)] * c2[(j, j)]).sqrt();
                assert!(
                    (r1 - c[(i, j)]).abs() < tol,
                    "IR-FX Euler corr({i},{j}) mismatch: got {r1}, expected {}",
                    c[(i, j)]
                );
                assert!(
                    (r2 - c[(i, j)]).abs() < tol,
                    "IR-FX Exact corr({i},{j}) mismatch: got {r2}, expected {}",
                    c[(i, j)]
                );
            }
        }
    }
}

#[expect(clippy::too_many_arguments, reason = "builds parameter set across requested asset subsets")]
fn build_recovery_params(
    n_ccy: usize,
    n_inf: usize,
    n_cr: usize,
    n_eq: usize,
    yts: &Arc<dyn YieldTermStructure>,
    its: &Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure>,
    hts: &Arc<dyn DefaultProbabilityTermStructure>,
    fx_spot: &Arc<dyn Quote>,
    eq_spot: &Arc<dyn Quote>,
) -> Vec<CamParametrization> {
    let size_ir_fx = 2 * n_ccy - 1;
    let dim = size_ir_fx + n_inf + n_cr + n_eq;
    let ccys: Vec<Currency> = (0..n_ccy).map(pseudo_currency).collect();

    let mut params = Vec::with_capacity(dim);
    for ccy in &ccys {
        params.push(CamParametrization::IrLgm1f(Box::new(
            IrLgm1fConstantParametrization::new(ccy.clone(), Arc::clone(yts), 0.01, 0.01, None)
                .unwrap(),
        )));
    }
    for ccy in ccys.iter().skip(1) {
        params.push(CamParametrization::FxBs(Box::new(
            FxBsPiecewiseConstantParametrization::new(
                ccy.clone(),
                Arc::clone(fx_spot),
                vec![],
                &[0.10],
                None,
            )
            .unwrap(),
        )));
    }
    for idx in 0..n_inf {
        params.push(CamParametrization::InfDk(Box::new(
            InfDkParametrization::constant(
                ccys[0].clone(),
                Arc::clone(its),
                0.01,
                0.01,
                format!("HICP_{idx}"),
                None,
            )
            .unwrap(),
        )));
    }
    for idx in 0..n_cr {
        params.push(CamParametrization::CrLgm1f(Box::new(
            CrLgm1fParametrization::constant(
                ccys[0].clone(),
                Arc::clone(hts),
                0.01,
                0.01,
                Some(format!("CR_{idx}")),
            )
            .unwrap(),
        )));
    }
    for idx in 0..n_eq {
        params.push(CamParametrization::EqBs(Box::new(
            EqBsPiecewiseConstantParametrization::new(
                ccys[0].clone(),
                format!("EQ_{idx}"),
                Arc::clone(eq_spot),
                Arc::clone(fx_spot),
                vec![],
                &[0.10],
                Arc::clone(yts),
                Arc::clone(yts),
                None,
            )
            .unwrap(),
        )));
    }
    params
}

#[expect(clippy::too_many_arguments, reason = "shared correlation recovery test helper across asset subsets")]
fn verify_multi_asset_correlation_recovery(
    n_ccy: usize,
    n_inf: usize,
    n_cr: usize,
    n_eq: usize,
    yts: &Arc<dyn YieldTermStructure>,
    its: &Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure>,
    hts: &Arc<dyn DefaultProbabilityTermStructure>,
    fx_spot: &Arc<dyn Quote>,
    eq_spot: &Arc<dyn Quote>,
    rng: &mut MersenneTwisterUniformRng,
) {
    let dt = 1.0e-6;
    let tol = 1.0e-7;
    let size_ir_fx = 2 * n_ccy - 1;
    let dim = size_ir_fx + n_inf + n_cr + n_eq;
    let c = random_psd_correlation(dim, rng);
    let params = build_recovery_params(n_ccy, n_inf, n_cr, n_eq, yts, its, hts, fx_spot, eq_spot);

    let m_euler = Arc::new(
        CrossAssetModel::new(
            params.clone(),
            Some(c.clone()),
            SalvagingAlgorithm::Spectral,
            IrMeasure::Lgm,
            Discretization::Euler,
            None,
            true,
        )
        .unwrap(),
    );
    let m_exact = Arc::new(
        CrossAssetModel::new(
            params,
            Some(c.clone()),
            SalvagingAlgorithm::Spectral,
            IrMeasure::Lgm,
            Discretization::Exact,
            None,
            true,
        )
        .unwrap(),
    );

    let p_euler = CrossAssetStateProcess::new(m_euler).unwrap();
    let p_exact = CrossAssetStateProcess::new(m_exact).unwrap();
    let x0 = p_euler.initial_values();
    let c1 = p_euler.covariance(dt, &x0, dt).unwrap();
    let c2 = p_exact.covariance(0.0, &x0, dt).unwrap();

    for i in 0..dim {
        let sub_i = if i < size_ir_fx || i >= size_ir_fx + n_inf + n_cr {
            1
        } else {
            2
        };
        let base_i = if i < size_ir_fx {
            i
        } else if i < size_ir_fx + n_inf + n_cr {
            size_ir_fx + 2 * (i - size_ir_fx)
        } else {
            size_ir_fx + 2 * (n_inf + n_cr) + (i - size_ir_fx - n_inf - n_cr)
        };
        for j in 0..=i {
            let sub_j = if j < size_ir_fx || j >= size_ir_fx + n_inf + n_cr {
                1
            } else {
                2
            };
            let base_j = if j < size_ir_fx {
                j
            } else if j < size_ir_fx + n_inf + n_cr {
                size_ir_fx + 2 * (j - size_ir_fx)
            } else {
                size_ir_fx + 2 * (n_inf + n_cr) + (j - size_ir_fx - n_inf - n_cr)
            };
            for k1 in 0..sub_i {
                for k2 in 0..sub_j {
                    let i0 = base_i + k1;
                    let j0 = base_j + k2;
                    let r1 = c1[(i0, j0)] / (c1[(i0, i0)] * c1[(j0, j0)]).sqrt();
                    assert!(
                        (r1 - c[(i, j)]).abs() < tol,
                        "Euler ({n_ccy},{n_inf},{n_cr},{n_eq}) corr({i},{j})[{k1},{k2}]={r1} vs {}",
                        c[(i, j)]
                    );
                    if k1 == k2 {
                        let r2 = c2[(i0, j0)] / (c2[(i0, i0)] * c2[(j0, j0)]).sqrt();
                        assert!(
                            (r2 - c[(i, j)]).abs() < tol,
                            "Exact ({n_ccy},{n_inf},{n_cr},{n_eq}) corr({i},{j})[{k1},{k2}]={r2} vs {}",
                            c[(i, j)]
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn test_correlation_recovery_ir_fx_cr() {
    let ref_date = Date::new(30, Month::July, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.01, dc.clone()).unwrap());
    let hts: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(FlatHazardRate::new(ref_date, 0.01, dc.clone()));
    let its: Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure> = Arc::new(
        ZeroInflationCurve::new(
            ref_date,
            vec![ref_date.checked_add_period(Period::new(-3, TimeUnit::Months)).unwrap(), ref_date],
            vec![0.01, 0.01],
            Frequency::Monthly,
            dc,
            None,
        )
        .unwrap(),
    );
    let fx_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let eq_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let mut rng = MersenneTwisterUniformRng::new(42);

    for &n_ccy in &[1_usize, 2, 5, 10, 20] {
        for &n_cr in &[0_usize, 1, 5, 10] {
            verify_multi_asset_correlation_recovery(
                n_ccy, 0, n_cr, 0, &yts, &its, &hts, &fx_spot, &eq_spot, &mut rng,
            );
        }
    }
}

#[test]
fn test_correlation_recovery_ir_fx_inf_cr_and_eq() {
    let ref_date = Date::new(30, Month::July, 2015).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.01, dc.clone()).unwrap());
    let hts: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(FlatHazardRate::new(ref_date, 0.01, dc.clone()));
    let base_date = Date::new(1, Month::April, 2015).unwrap();
    let its: Arc<dyn rustingale_termstructures::inflation::ZeroInflationTermStructure> = Arc::new(
        ZeroInflationCurve::new(
            ref_date,
            vec![
                base_date,
                Date::new(30, Month::April, 2015).unwrap(),
                ref_date,
            ],
            vec![0.01, 0.01, 0.01],
            Frequency::Monthly,
            dc,
            None,
        )
        .unwrap(),
    );
    let fx_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let eq_spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let mut rng = MersenneTwisterUniformRng::new(42);

    for &n_ccy in &[1_usize, 3, 5, 10] {
        for &n_inf in &[0_usize, 1, 5] {
            for &n_cr in &[0_usize, 1, 5] {
                verify_multi_asset_correlation_recovery(
                    n_ccy, n_inf, n_cr, 0, &yts, &its, &hts, &fx_spot, &eq_spot, &mut rng,
                );
            }
        }
    }

    for &n_ccy in &[1_usize, 3, 5] {
        for &n_inf in &[0_usize, 1, 5] {
            for &n_cr in &[0_usize, 1, 5] {
                for &n_eq in &[0_usize, 1, 5] {
                    verify_multi_asset_correlation_recovery(
                        n_ccy, n_inf, n_cr, n_eq, &yts, &its, &hts, &fx_spot, &eq_spot, &mut rng,
                    );
                }
            }
        }
    }
}
