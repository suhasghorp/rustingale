//! Stochastic state process for [`CrossAssetModel`]
//! (`QuantExt::CrossAssetStateProcess`).

use crate::models::cross_asset_analytics::{
    aux_aux_covariance, aux_fx_covariance, aux_ir_covariance, com_com_covariance,
    com_expectation_1, crstate_crstate_covariance, cry_com_covariance, cry_cry_covariance,
    cry_eq_covariance, crz_com_covariance, crz_cry_covariance, crz_crz_covariance,
    crz_eq_covariance, eq_com_covariance, eq_eq_covariance, eq_expectation_1, eq_expectation_2,
    fx_com_covariance, fx_crstate_covariance, fx_cry_covariance, fx_crz_covariance,
    fx_eq_covariance, fx_expectation_1, fx_expectation_2, fx_fx_covariance, fx_infy_covariance,
    fx_infz_covariance, inf_jy_expectation_1, inf_jy_expectation_2, infy_com_covariance,
    infy_cry_covariance, infy_crz_covariance, infy_eq_covariance, infy_infy_covariance,
    infz_com_covariance, infz_cry_covariance, infz_crz_covariance, infz_eq_covariance,
    infz_infy_covariance, infz_infz_covariance, ir_com_covariance, ir_crstate_covariance,
    ir_cry_covariance, ir_crz_covariance, ir_eq_covariance, ir_expectation_1, ir_expectation_2,
    ir_fx_covariance, ir_infy_covariance, ir_infz_covariance, ir_ir_covariance,
};
use crate::models::cross_asset_model::{
    AssetType, CrossAssetModel, Discretization as CamDiscretization, ModelType,
};
use crate::models::inf_dk::lower_date;
use crate::models::ir_model::IrMeasure;
use crate::models::parametrization::Parametrization;
use rustingale_core::{Compounding, Real, Result, Size, Time, ql_require};
use rustingale_math::{Array, Matrix, SalvagingAlgorithm, pseudo_sqrt};
use rustingale_methods::{Discretization, EulerDiscretization, StochasticProcess};
use rustingale_time::{DayCounter, Frequency};
use std::sync::{Arc, Mutex, PoisonError};

/// Multi-dimensional state process for [`CrossAssetModel`] (`QuantExt::CrossAssetStateProcess`).
///
/// Supports `Exact` (LGM1F-based models) and `Euler` (LGM1F and multi-factor Hull-White,
/// including CIR++ credit and Schwartz commodity) discretizations with optional per-step
/// drift/covariance caching.
#[derive(Debug)]
pub struct CrossAssetStateProcess {
    model: Arc<CrossAssetModel>,
    grid_day_counter: Option<DayCounter>,
    sqrt_correlation: Matrix,
    cirpp_count: Size,
    exact_cache: Mutex<ExactCache>,
    euler_cache: Mutex<EulerCache>,
}

#[derive(Debug, Default)]
struct ExactCache {
    not_ready_m: bool,
    not_ready_d: bool,
    not_ready_v: bool,
    steps_m: Size,
    steps_d: Size,
    steps_v: Size,
    cursor_m: Size,
    cursor_d: Size,
    cursor_v: Size,
    cache_m: Vec<Array>,
    cache_d: Vec<Matrix>,
    cache_v: Vec<Matrix>,
}

#[derive(Debug, Default)]
struct EulerCache {
    not_ready_m: bool,
    not_ready_d: bool,
    steps_m: Size,
    steps_d: Size,
    cursor_m: Size,
    cursor_d: Size,
    cache_m: Vec<Array>,
    cache_d: Vec<Matrix>,
}

#[inline]
fn set_sym(mat: &mut Matrix, r: Size, c: Size, val: Real) {
    mat[(r, c)] = val;
    mat[(c, r)] = val;
}

impl CrossAssetStateProcess {
    /// Creates a new [`CrossAssetStateProcess`] wrapping `model`.
    pub fn new(model: Arc<CrossAssetModel>) -> Result<Self> {
        Self::with_grid_day_counter(model, None)
    }

    /// Creates a new [`CrossAssetStateProcess`] with an explicit simulation grid day counter
    /// (used for Jarrow-Yildirim inflation lag conversions).
    pub fn with_grid_day_counter(
        model: Arc<CrossAssetModel>,
        grid_day_counter: Option<DayCounter>,
    ) -> Result<Self> {
        let sqrt_correlation = if model.discretization() == CamDiscretization::Exact {
            Matrix::zeros(0, 0)
        } else {
            pseudo_sqrt(model.correlation_matrix(), model.salvaging_algorithm())?
        };
        let mut cirpp_count = 0;
        for i in 0..model.components(AssetType::Cr) {
            if model.model_type(AssetType::Cr, i)? == ModelType::Cirpp {
                cirpp_count += 1;
            }
        }
        let mut p = Self {
            model,
            grid_day_counter,
            sqrt_correlation,
            cirpp_count,
            exact_cache: Mutex::new(ExactCache::default()),
            euler_cache: Mutex::new(EulerCache::default()),
        };
        p.reset_cache(0);
        Ok(p)
    }

    /// Underlying [`CrossAssetModel`].
    #[inline]
    pub fn model(&self) -> &Arc<CrossAssetModel> {
        &self.model
    }

    /// Cholesky / pseudo-square-root of the correlation matrix (used in Euler mode).
    #[inline]
    pub fn sqrt_correlation(&self) -> &Matrix {
        &self.sqrt_correlation
    }

    /// Enables (if `time_steps > 0`) and resets path-independent drift/covariance caches.
    pub fn reset_cache(&mut self, time_steps: Size) {
        if self.model.discretization() != CamDiscretization::Exact
            && let Ok(sq) = pseudo_sqrt(
                self.model.correlation_matrix(),
                self.model.salvaging_algorithm(),
            )
        {
            self.sqrt_correlation = sq;
        }
        {
            let mut ec = self.exact_cache.lock().unwrap_or_else(PoisonError::into_inner);
            ec.not_ready_m = true;
            ec.not_ready_d = true;
            ec.not_ready_v = true;
            ec.steps_m = time_steps;
            ec.steps_d = time_steps;
            ec.steps_v = time_steps;
            ec.cursor_m = 0;
            ec.cursor_d = 0;
            ec.cursor_v = 0;
            ec.cache_m.clear();
            ec.cache_d.clear();
            ec.cache_v.clear();
        }
        {
            let mut euc = self.euler_cache.lock().unwrap_or_else(PoisonError::into_inner);
            euc.not_ready_m = true;
            euc.not_ready_d = true;
            euc.steps_m = time_steps;
            euc.steps_d = time_steps;
            euc.cursor_m = 0;
            euc.cursor_d = 0;
            euc.cache_m.clear();
            euc.cache_d.clear();
        }
    }

    fn diffusion_on_correlated_brownians(&self, t: Time, x: &Array) -> Result<Matrix> {
        let mut euc = self.euler_cache.lock().unwrap_or_else(PoisonError::into_inner);
        if euc.not_ready_d {
            let tmp = self.diffusion_on_correlated_brownians_impl(t, x)?;
            if euc.steps_d > 0 {
                euc.cache_d.push(tmp.clone());
                if euc.cache_d.len() == euc.steps_d {
                    euc.not_ready_d = false;
                }
            }
            Ok(tmp)
        } else {
            let tmp = euc.cache_d[euc.cursor_d].clone();
            euc.cursor_d += 1;
            if euc.cursor_d == euc.steps_d {
                euc.cursor_d = 0;
            }
            Ok(tmp)
        }
    }

    fn diffusion_on_correlated_brownians_impl(&self, t: Time, x: &Array) -> Result<Matrix> {
        let mut res = Matrix::zeros(self.model.dimension(), self.model.brownians());
        let n = self.model.components(AssetType::Ir);
        let m = self.model.components(AssetType::Fx);
        let d = self.model.components(AssetType::Inf);
        let c = self.model.components(AssetType::Cr);
        let e = self.model.components(AssetType::Eq);
        let com = self.model.components(AssetType::Com);
        let crstates = self.model.components(AssetType::CrState);

        for i in 0..n {
            let alphai = self.model.ir_lgm1f(i)?.alpha(t);
            let r = self.model.p_idx(AssetType::Ir, i, 0)?;
            let col = self.model.w_idx(AssetType::Ir, i, 0)?;
            res[(r, col)] = alphai;
        }
        for i in 0..m {
            let p0 = self.model.p_idx(AssetType::Fx, i, 0)?;
            let fxm = self.model.fx_model(i)?;
            let s = Array::from_vec(x.as_slice()[p0..p0 + fxm.n()].to_vec());
            let sigmai = fxm.volatility(t, &s)?;
            let col = self.model.w_idx(AssetType::Fx, i, 0)?;
            res[(p0, col)] = sigmai;
        }
        for i in 0..d {
            match self.model.model_type(AssetType::Inf, i)? {
                ModelType::Dk => {
                    let dk = self.model.inf_dk(i)?.dk_lgm_param();
                    let alphai = dk.alpha(t);
                    let hi = dk.h(t);
                    let p0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                    let p1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                    let w0 = self.model.w_idx(AssetType::Inf, i, 0)?;
                    res[(p0, w0)] = alphai;
                    res[(p1, w0)] = alphai * hi;
                }
                ModelType::Jy => {
                    let jy = self.model.inf_jy(i)?;
                    let p0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                    let p1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                    let w0 = self.model.w_idx(AssetType::Inf, i, 0)?;
                    let w1 = self.model.w_idx(AssetType::Inf, i, 1)?;
                    res[(p0, w0)] = jy.real_rate().alpha(t);
                    res[(p1, w1)] = jy.index().sigma(t);
                }
                _ => {}
            }
        }
        for i in 0..c {
            if self.model.model_type(AssetType::Cr, i)? != ModelType::Lgm1f {
                continue;
            }
            let cr = self.model.cr_lgm1f(i)?;
            let alphai = cr.alpha(t);
            let hi = cr.h(t);
            let p0 = self.model.p_idx(AssetType::Cr, i, 0)?;
            let p1 = self.model.p_idx(AssetType::Cr, i, 1)?;
            let w0 = self.model.w_idx(AssetType::Cr, i, 0)?;
            res[(p0, w0)] = alphai;
            res[(p1, w0)] = alphai * hi;
        }
        for i in 0..e {
            let p0 = self.model.p_idx(AssetType::Eq, i, 0)?;
            let w0 = self.model.w_idx(AssetType::Eq, i, 0)?;
            res[(p0, w0)] = self.model.eq_bs(i)?.sigma(t);
        }
        for i in 0..com {
            let p0 = self.model.p_idx(AssetType::Com, i, 0)?;
            let w0 = self.model.w_idx(AssetType::Com, i, 0)?;
            res[(p0, w0)] = self.model.com_bs(i)?.sigma(t);
        }
        for i in 0..crstates {
            let p0 = self.model.p_idx(AssetType::CrState, i, 0)?;
            let w0 = self.model.w_idx(AssetType::CrState, i, 0)?;
            res[(p0, w0)] = 1.0;
        }
        if self.model.measure() == IrMeasure::Ba {
            let h0 = self.model.ir_lgm1f(0)?.h(t);
            let a0 = self.model.ir_lgm1f(0)?.alpha(t);
            let r = self.model.p_idx(AssetType::Ir, 0, 1)?;
            let col = self.model.w_idx(AssetType::Ir, 0, 0)?;
            res[(r, col)] = a0 * h0;
        }
        Ok(res)
    }

    fn exact_drift_impl1(&self, t0: Time, dt: Time) -> Result<Array> {
        let n = self.model.components(AssetType::Ir);
        let m = self.model.components(AssetType::Fx);
        let d = self.model.components(AssetType::Inf);
        let e = self.model.components(AssetType::Eq);
        let c = self.model.components(AssetType::Com);
        let mut res = Array::new(self.model.dimension());
        for i in 0..n {
            let idx = self.model.p_idx(AssetType::Ir, i, 0)?;
            res[idx] = ir_expectation_1(&self.model, i, t0, dt)?;
        }
        for j in 0..m {
            let idx = self.model.p_idx(AssetType::Fx, j, 0)?;
            res[idx] = fx_expectation_1(&self.model, j, t0, dt)?;
        }
        for k in 0..e {
            let idx = self.model.p_idx(AssetType::Eq, k, 0)?;
            res[idx] = eq_expectation_1(&self.model, k, t0, dt)?;
        }
        for k in 0..c {
            let idx = self.model.p_idx(AssetType::Com, k, 0)?;
            res[idx] = com_expectation_1(&self.model, k, t0, dt)?;
        }
        for i in 0..d {
            if self.model.model_type(AssetType::Inf, i)? == ModelType::Jy {
                let (e0, e1) = inf_jy_expectation_1(
                    &self.model,
                    i,
                    t0,
                    dt,
                    self.grid_day_counter.as_ref(),
                )?;
                let p0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                let p1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                res[p0] = e0;
                res[p1] = e1;
            }
        }
        Ok(res)
    }

    fn exact_drift_impl2(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        let n = self.model.components(AssetType::Ir);
        let m = self.model.components(AssetType::Fx);
        let d = self.model.components(AssetType::Inf);
        let c = self.model.components(AssetType::Cr);
        let e = self.model.components(AssetType::Eq);
        let com = self.model.components(AssetType::Com);
        let u = self.model.components(AssetType::CrState);
        let mut res = Array::new(self.model.dimension());
        let x0s = x0.as_slice();
        if self.model.measure() == IrMeasure::Ba {
            let idx = self.model.p_idx(AssetType::Ir, 0, 1)?;
            res[idx] += x0s[idx];
        }
        for i in 0..n {
            let idx = self.model.p_idx(AssetType::Ir, i, 0)?;
            res[idx] += ir_expectation_2(x0s[idx]);
        }
        for j in 0..m {
            let p_fx = self.model.p_idx(AssetType::Fx, j, 0)?;
            let p_ir_j1 = self.model.p_idx(AssetType::Ir, j + 1, 0)?;
            let p_ir_0 = self.model.p_idx(AssetType::Ir, 0, 0)?;
            res[p_fx] += fx_expectation_2(
                &self.model,
                j,
                t0,
                x0s[p_fx],
                x0s[p_ir_j1],
                x0s[p_ir_0],
                dt,
            )?;
        }
        for k in 0..e {
            let p_eq = self.model.p_idx(AssetType::Eq, k, 0)?;
            let eq_ccy = self.model.ccy_index(self.model.eq_bs(k)?.currency())?;
            let p_ir_eq = self.model.p_idx(AssetType::Ir, eq_ccy, 0)?;
            res[p_eq] += eq_expectation_2(&self.model, k, t0, x0s[p_eq], x0s[p_ir_eq], dt)?;
        }
        for i in 0..d {
            let p0 = self.model.p_idx(AssetType::Inf, i, 0)?;
            let p1 = self.model.p_idx(AssetType::Inf, i, 1)?;
            if self.model.model_type(AssetType::Inf, i)? == ModelType::Jy {
                let i_i = self.model.ccy_index(self.model.inf_jy(i)?.currency())?;
                let zi_i_0 = x0s[self.model.p_idx(AssetType::Ir, i_i, 0)?];
                let (e0, e1) =
                    inf_jy_expectation_2(&self.model, i, t0, (x0s[p0], x0s[p1]), zi_i_0, dt)?;
                res[p0] = e0;
                res[p1] = e1;
            } else {
                res[p0] = x0s[p0];
                res[p1] = x0s[p1];
            }
        }
        for i in 0..c {
            let p0 = self.model.p_idx(AssetType::Cr, i, 0)?;
            let p1 = self.model.p_idx(AssetType::Cr, i, 1)?;
            res[p0] = x0s[p0];
            res[p1] = x0s[p1];
        }
        for i in 0..com {
            let p0 = self.model.p_idx(AssetType::Com, i, 0)?;
            let cm = self.model.com_model(i)?;
            let com0 = x0s[p0];
            res[p0] = if cm.parametrization().drift_free_state() {
                com0
            } else {
                com0 * (-cm.parametrization().kappa_parameter() * dt).exp()
            };
        }
        for i in 0..u {
            let p0 = self.model.p_idx(AssetType::CrState, i, 0)?;
            res[p0] += x0s[p0];
        }
        Ok(res)
    }

    #[expect(clippy::too_many_lines, reason = "populates symmetric full 7-asset covariance matrix")]
    fn exact_covariance_impl(&self, t0: Time, dt: Time) -> Result<Matrix> {
        let mut res = Matrix::zeros(self.model.dimension(), self.model.dimension());
        let n = self.model.components(AssetType::Ir);
        let m = self.model.components(AssetType::Fx);
        let d = self.model.components(AssetType::Inf);
        let c = self.model.components(AssetType::Cr);
        let e = self.model.components(AssetType::Eq);
        let com = self.model.components(AssetType::Com);
        let u = self.model.components(AssetType::CrState);

        if self.model.measure() == IrMeasure::Ba {
            let p_aux = self.model.p_idx(AssetType::Ir, 0, 1)?;
            res[(p_aux, p_aux)] = aux_aux_covariance(&self.model, t0, dt)?;
            for j in 0..n {
                let pj = self.model.p_idx(AssetType::Ir, j, 0)?;
                set_sym(&mut res, p_aux, pj, aux_ir_covariance(&self.model, j, t0, dt)?);
            }
            for j in 0..m {
                let pj = self.model.p_idx(AssetType::Fx, j, 0)?;
                set_sym(&mut res, p_aux, pj, aux_fx_covariance(&self.model, j, t0, dt)?);
            }
        }

        // IR - IR
        for i in 0..n {
            let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
            for j in 0..=i {
                let pj = self.model.p_idx(AssetType::Ir, j, 0)?;
                set_sym(&mut res, pi, pj, ir_ir_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR - FX
        for i in 0..n {
            let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
            for j in 0..m {
                let pj = self.model.p_idx(AssetType::Fx, j, 0)?;
                set_sym(&mut res, pi, pj, ir_fx_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // FX - FX
        for i in 0..m {
            let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
            for j in 0..=i {
                let pj = self.model.p_idx(AssetType::Fx, j, 0)?;
                set_sym(&mut res, pi, pj, fx_fx_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR, FX, INF - INF
        for j in 0..d {
            let pj0 = self.model.p_idx(AssetType::Inf, j, 0)?;
            let pj1 = self.model.p_idx(AssetType::Inf, j, 1)?;
            for i in 0..=j {
                let pi0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                set_sym(&mut res, pi0, pj0, infz_infz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi0, pj1, infz_infy_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj0, infz_infy_covariance(&self.model, j, i, t0, dt)?);
                set_sym(&mut res, pi1, pj1, infy_infy_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..n {
                let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
                set_sym(&mut res, pi, pj0, ir_infz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi, pj1, ir_infy_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..m {
                let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
                set_sym(&mut res, pi, pj0, fx_infz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi, pj1, fx_infy_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR, FX, INF, CR - CR (LGM1F)
        for j in 0..c {
            if self.model.model_type(AssetType::Cr, j)? != ModelType::Lgm1f {
                continue;
            }
            let pj0 = self.model.p_idx(AssetType::Cr, j, 0)?;
            let pj1 = self.model.p_idx(AssetType::Cr, j, 1)?;
            for i in 0..=j {
                if self.model.model_type(AssetType::Cr, i)? != ModelType::Lgm1f {
                    continue;
                }
                let pi0 = self.model.p_idx(AssetType::Cr, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Cr, i, 1)?;
                set_sym(&mut res, pi0, pj0, crz_crz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi0, pj1, crz_cry_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj0, crz_cry_covariance(&self.model, j, i, t0, dt)?);
                set_sym(&mut res, pi1, pj1, cry_cry_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..n {
                let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
                set_sym(&mut res, pi, pj0, ir_crz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi, pj1, ir_cry_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..m {
                let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
                set_sym(&mut res, pi, pj0, fx_crz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi, pj1, fx_cry_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..d {
                let pi0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                set_sym(&mut res, pi0, pj0, infz_crz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj0, infy_crz_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi0, pj1, infz_cry_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj1, infy_cry_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR, FX, INF, CR, EQ - EQ
        for j in 0..e {
            let pj = self.model.p_idx(AssetType::Eq, j, 0)?;
            for i in 0..=j {
                let pi = self.model.p_idx(AssetType::Eq, i, 0)?;
                set_sym(&mut res, pi, pj, eq_eq_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..n {
                let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
                set_sym(&mut res, pi, pj, ir_eq_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..m {
                let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
                set_sym(&mut res, pi, pj, fx_eq_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..d {
                let pi0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                set_sym(&mut res, pi0, pj, infz_eq_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj, infy_eq_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..c {
                if self.model.model_type(AssetType::Cr, i)? != ModelType::Lgm1f {
                    continue;
                }
                let pi0 = self.model.p_idx(AssetType::Cr, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Cr, i, 1)?;
                set_sym(&mut res, pi0, pj, crz_eq_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj, cry_eq_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR, FX, INF, CR, EQ, COM - COM
        for j in 0..com {
            let pj = self.model.p_idx(AssetType::Com, j, 0)?;
            for i in 0..=j {
                let pi = self.model.p_idx(AssetType::Com, i, 0)?;
                set_sym(&mut res, pi, pj, com_com_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..n {
                let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
                set_sym(&mut res, pi, pj, ir_com_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..m {
                let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
                set_sym(&mut res, pi, pj, fx_com_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..d {
                let pi0 = self.model.p_idx(AssetType::Inf, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Inf, i, 1)?;
                set_sym(&mut res, pi0, pj, infz_com_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj, infy_com_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..c {
                if self.model.model_type(AssetType::Cr, i)? != ModelType::Lgm1f {
                    continue;
                }
                let pi0 = self.model.p_idx(AssetType::Cr, i, 0)?;
                let pi1 = self.model.p_idx(AssetType::Cr, i, 1)?;
                set_sym(&mut res, pi0, pj, crz_com_covariance(&self.model, i, j, t0, dt)?);
                set_sym(&mut res, pi1, pj, cry_com_covariance(&self.model, i, j, t0, dt)?);
            }
            for i in 0..e {
                let pi = self.model.p_idx(AssetType::Eq, i, 0)?;
                set_sym(&mut res, pi, pj, eq_com_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        // IR, FX, CrState - CrState
        for i in 0..n {
            let pi = self.model.p_idx(AssetType::Ir, i, 0)?;
            for j in 0..u {
                let pj = self.model.p_idx(AssetType::CrState, j, 0)?;
                set_sym(&mut res, pi, pj, ir_crstate_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        for i in 0..m {
            let pi = self.model.p_idx(AssetType::Fx, i, 0)?;
            for j in 0..u {
                let pj = self.model.p_idx(AssetType::CrState, j, 0)?;
                set_sym(&mut res, pi, pj, fx_crstate_covariance(&self.model, i, j, t0, dt)?);
            }
        }
        for i in 0..u {
            let pi = self.model.p_idx(AssetType::CrState, i, 0)?;
            for j in 0..=i {
                let pj = self.model.p_idx(AssetType::CrState, j, 0)?;
                set_sym(&mut res, pi, pj, crstate_crstate_covariance(&self.model, i, j, t0, dt)?);
            }
        }

        Ok(res)
    }

    fn exact_drift(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        let mut res = {
            let mut ec = self.exact_cache.lock().unwrap_or_else(PoisonError::into_inner);
            if ec.not_ready_m {
                let r = self.exact_drift_impl1(t0, dt)?;
                if ec.steps_m > 0 {
                    ec.cache_m.push(r.clone());
                    if ec.cache_m.len() == ec.steps_m {
                        ec.not_ready_m = false;
                    }
                }
                r
            } else {
                let r = ec.cache_m[ec.cursor_m].clone();
                ec.cursor_m += 1;
                if ec.cursor_m == ec.steps_m {
                    ec.cursor_m = 0;
                }
                r
            }
        };
        let res2 = self.exact_drift_impl2(t0, x0, dt)?;
        for i in 0..res.len() {
            res[i] += res2[i] - x0[i];
        }
        Ok(res)
    }

    fn exact_covariance(&self, t0: Time, dt: Time) -> Result<Matrix> {
        let mut ec = self.exact_cache.lock().unwrap_or_else(PoisonError::into_inner);
        if ec.not_ready_v {
            let res = self.exact_covariance_impl(t0, dt)?;
            if ec.steps_v > 0 {
                ec.cache_v.push(res.clone());
                if ec.cache_v.len() == ec.steps_v {
                    ec.not_ready_v = false;
                }
            }
            Ok(res)
        } else {
            let res = ec.cache_v[ec.cursor_v].clone();
            ec.cursor_v += 1;
            if ec.cursor_v == ec.steps_v {
                ec.cursor_v = 0;
            }
            Ok(res)
        }
    }

    fn exact_diffusion(&self, t0: Time, dt: Time) -> Result<Matrix> {
        let cached = {
            let mut ec = self.exact_cache.lock().unwrap_or_else(PoisonError::into_inner);
            if ec.not_ready_d {
                None
            } else {
                let res = ec.cache_d[ec.cursor_d].clone();
                ec.cursor_d += 1;
                if ec.cursor_d == ec.steps_d {
                    ec.cursor_d = 0;
                }
                Some(res)
            }
        };
        if let Some(res) = cached {
            return Ok(res);
        }
        let cov = self.exact_covariance(t0, dt)?;
        let salv = if self.model.salvaging_algorithm() == SalvagingAlgorithm::None {
            SalvagingAlgorithm::Spectral
        } else {
            self.model.salvaging_algorithm()
        };
        let res = pseudo_sqrt(&cov, salv)?;
        let mut ec = self.exact_cache.lock().unwrap_or_else(PoisonError::into_inner);
        if ec.steps_d > 0 {
            ec.cache_d.push(res.clone());
            if ec.cache_d.len() == ec.steps_d {
                ec.not_ready_d = false;
            }
        }
        Ok(res)
    }

    fn apply_fx_drift_adjustment(&self, state: &mut Array, i: Size, t0: Time, dt: Time) -> Result<()> {
        let hw = self.model.ir_hw(i)?;
        let m_ir = self.model.ir_model(i)?.m();
        let n_ir = self.model.ir_model(i)?.n();
        let p_fx = self.model.p_idx(AssetType::Fx, i - 1, 0)?;
        let fxm = self.model.fx_model(i - 1)?;
        let fx_state = Array::from_vec(state.as_slice()[p_fx..p_fx + fxm.n()].to_vec());
        let vol = fxm.volatility(t0, &fx_state)?;
        let sig = hw.sigma_x(t0);
        let p_ir = self.model.p_idx(AssetType::Ir, i, 0)?;
        for j in 0..n_ir {
            let mut dot = 0.0;
            for k in 0..m_ir {
                let rho_kj = self.model.correlation(AssetType::Ir, i, AssetType::Fx, i - 1, k, 0)?;
                dot += sig[(k, j)] * rho_kj;
            }
            state[p_ir + j] += dt * vol * dot;
        }
        Ok(())
    }

    fn evolve_hw(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(
            self.model.discretization() != CamDiscretization::Exact,
            "CrossAssetStateProcess::evolve: HW-based model does not support Exact discretization"
        );
        let n_ir = self.model.components(AssetType::Ir);
        let n_fx = self.model.components(AssetType::Fx);
        let n_com = self.model.components(AssetType::Com);
        ql_require!(
            n_ir + n_fx + n_com == self.model.parametrizations().len(),
            "CrossAssetStateProcess::evolve: HW-based model currently supports IR, FX, and COM components"
        );
        let dz = &self.sqrt_correlation * dw;
        let mut res = Array::new(self.model.dimension());
        let mut short_rates = Vec::with_capacity(n_ir);

        for i in 0..n_ir {
            let ir_m = self.model.ir_model(i)?;
            let proc = ir_m
                .state_process()
                .ok_or_else(|| {
                    rustingale_core::QlError::InvalidOperation(
                        "CrossAssetStateProcess::evolve: missing IR state process".into(),
                    )
                })?;
            let p0 = self.model.p_idx(AssetType::Ir, i, 0)?;
            let w0 = self.model.w_idx(AssetType::Ir, i, 0)?;
            let sv = ir_m.n() + ir_m.n_aux();
            let nf = ir_m.m() + ir_m.m_aux();
            let x_sub = Array::from_vec(x0.as_slice()[p0..p0 + sv].to_vec());
            let dw_sub = Array::from_vec(dz.as_slice()[w0..w0 + nf].to_vec());
            let evolved = proc.evolve(t0, &x_sub, dt, &dw_sub)?;
            for (off, &val) in evolved.as_slice().iter().enumerate() {
                res[p0 + off] = val;
            }
            let x_sr = Array::from_vec(x0.as_slice()[p0..p0 + ir_m.n()].to_vec());
            short_rates.push(ir_m.short_rate(t0, &x_sr, None)?);
        }

        for i in 1..n_ir {
            self.apply_fx_drift_adjustment(&mut res, i, t0, dt)?;
        }

        for i in 0..n_fx {
            let fxm = self.model.fx_model(i)?;
            let p0 = self.model.p_idx(AssetType::Fx, i, 0)?;
            let w0 = self.model.w_idx(AssetType::Fx, i, 0)?;
            let x_sub = Array::from_vec(x0.as_slice()[p0..p0 + fxm.n()].to_vec());
            let dw_sub = Array::from_vec(dz.as_slice()[w0..w0 + fxm.m()].to_vec());
            let evolved = fxm.marginal_step(t0, &x_sub, dt, &dw_sub, short_rates[0], short_rates[i + 1])?;
            for (off, &val) in evolved.as_slice().iter().enumerate() {
                res[p0 + off] = val;
            }
        }

        for i in 0..n_com {
            let cm = self.model.com_model(i)?;
            let proc = cm.state_process();
            let p0 = self.model.p_idx(AssetType::Com, i, 0)?;
            let w0 = self.model.w_idx(AssetType::Com, i, 0)?;
            let x_sub = Array::from_vec(x0.as_slice()[p0..p0 + cm.n()].to_vec());
            let dw_sub = Array::from_vec(dz.as_slice()[w0..w0 + cm.m()].to_vec());
            let evolved = proc.evolve(t0, &x_sub, dt, &dw_sub)?;
            for (off, &val) in evolved.as_slice().iter().enumerate() {
                res[p0 + off] = val;
            }
        }

        Ok(res)
    }
}

impl StochasticProcess for CrossAssetStateProcess {
    fn size(&self) -> Size {
        self.model.dimension()
    }

    fn factors(&self) -> Size {
        self.model.brownians() + self.model.aux_brownians()
    }

    fn initial_values(&self) -> Array {
        let mut res = Array::new(self.model.dimension());
        for i in 0..self.model.components(AssetType::Fx) {
            if let Ok(p0) = self.model.p_idx(AssetType::Fx, i, 0)
                && let Ok(fxm) = self.model.fx_model(i)
                && let Ok(spot) = fxm.fx_spot_today().value()
            {
                res[p0] = spot.ln();
            }
        }
        for i in 0..self.model.components(AssetType::Eq) {
            if let Ok(p0) = self.model.p_idx(AssetType::Eq, i, 0)
                && let Ok(eq) = self.model.eq_bs(i)
                && let Ok(spot) = eq.eq_spot_today().value()
            {
                res[p0] = spot.ln();
            }
        }
        for i in 0..self.model.components(AssetType::Cr) {
            if self.model.model_type(AssetType::Cr, i).ok() == Some(ModelType::Cirpp)
                && let Ok(cm) = self.model.cr_cirpp_model(i)
                && let Ok(p0) = self.model.p_idx(AssetType::Cr, i, 0)
                && let Ok(p1) = self.model.p_idx(AssetType::Cr, i, 1)
            {
                let r = cm.initial_values();
                res[p0] = r.as_slice()[0];
                res[p1] = r.as_slice()[1];
            }
        }
        for i in 0..self.model.components(AssetType::Inf) {
            if self.model.model_type(AssetType::Inf, i).ok() == Some(ModelType::Jy)
                && let Ok(jy) = self.model.inf_jy(i)
                && let Ok(p1) = self.model.p_idx(AssetType::Inf, i, 1)
                && let Ok(spot) = jy.index().fx_spot_today().value()
            {
                res[p1] = spot.ln();
            }
        }
        res
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }

    #[expect(clippy::too_many_lines, reason = "populates Euler drift vector across all 7 asset classes")]
    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        let mut res = {
            let mut euc = self.euler_cache.lock().unwrap_or_else(PoisonError::into_inner);
            if euc.not_ready_m {
                let mut r = Array::new(self.model.dimension());
                let n = self.model.components(AssetType::Ir);
                let n_eq = self.model.components(AssetType::Eq);
                let n_com = self.model.components(AssetType::Com);
                let n_inf = self.model.components(AssetType::Inf);
                let h0 = self.model.ir_lgm1f(0)?.h(t);
                let a0 = self.model.ir_lgm1f(0)?.alpha(t);
                for i in 0..n {
                    let hi = self.model.ir_lgm1f(i)?.h(t);
                    let ai = self.model.ir_lgm1f(i)?.alpha(t);
                    if i == 0 && self.model.measure() == IrMeasure::Ba {
                        let p0 = self.model.p_idx(AssetType::Ir, 0, 0)?;
                        let p1 = self.model.p_idx(AssetType::Ir, 0, 1)?;
                        r[p0] = -hi * ai * ai;
                        r[p1] = 0.0;
                    }
                    if i > 0 {
                        let p_fx = self.model.p_idx(AssetType::Fx, i - 1, 0)?;
                        let fxm = self.model.fx_model(i - 1)?;
                        let s_slice = Array::from_vec(x.as_slice()[p_fx..p_fx + fxm.n()].to_vec());
                        let sigmai = fxm.volatility(t, &s_slice)?;
                        let rzz_0i = self.model.correlation(AssetType::Ir, 0, AssetType::Ir, i, 0, 0)?;
                        let rzx_0i = self.model.correlation(AssetType::Ir, 0, AssetType::Fx, i - 1, 0, 0)?;
                        let rzx_ii = self.model.correlation(AssetType::Ir, i, AssetType::Fx, i - 1, 0, 0)?;

                        let p_ir = self.model.p_idx(AssetType::Ir, i, 0)?;
                        r[p_ir] = -hi * ai * ai + h0 * a0 * ai * rzz_0i - sigmai * ai * rzx_ii;

                        let fwd0 = self
                            .model
                            .ir_lgm1f(0)?
                            .term_structure()
                            .forward_rate_time(t, t, Compounding::Continuous, Frequency::Annual, true)?
                            .rate();
                        let fwdi = self
                            .model
                            .ir_lgm1f(i)?
                            .term_structure()
                            .forward_rate_time(t, t, Compounding::Continuous, Frequency::Annual, true)?
                            .rate();
                        r[p_fx] = h0 * a0 * sigmai * rzx_0i + fwd0 - fwdi - 0.5 * sigmai * sigmai;

                        if self.model.measure() == IrMeasure::Ba {
                            r[p_ir] -= h0 * a0 * ai * rzz_0i;
                            r[p_fx] -= h0 * a0 * sigmai * rzx_0i;
                        }
                    }
                }
                for k in 0..n_eq {
                    let eqk = self.model.eq_bs(k)?;
                    let i = self.model.ccy_index(eqk.currency())?;
                    let sigmask = eqk.sigma(t);
                    let sigmaxi = if i == 0 {
                        0.0
                    } else {
                        let p_fx = self.model.p_idx(AssetType::Fx, i - 1, 0)?;
                        let fxm = self.model.fx_model(i - 1)?;
                        let s_slice = Array::from_vec(x.as_slice()[p_fx..p_fx + fxm.n()].to_vec());
                        fxm.volatility(t, &s_slice)?
                    };
                    let rho_zs_0k = self.model.correlation(AssetType::Eq, k, AssetType::Ir, 0, 0, 0)?;
                    let rho_xs_ik = if i == 0 {
                        0.0
                    } else {
                        self.model.correlation(AssetType::Fx, i - 1, AssetType::Eq, k, 0, 0)?
                    };
                    let fr_i = eqk
                        .equity_ir_curve_today()
                        .forward_rate_time(t, t, Compounding::Continuous, Frequency::Annual, true)?
                        .rate();
                    let fq_k = eqk
                        .equity_div_yield_curve_today()
                        .forward_rate_time(t, t, Compounding::Continuous, Frequency::Annual, true)?
                        .rate();
                    let p_eq = self.model.p_idx(AssetType::Eq, k, 0)?;
                    r[p_eq] = fr_i - fq_k + rho_zs_0k * h0 * a0 * sigmask
                        - rho_xs_ik * sigmaxi * sigmask
                        - 0.5 * sigmask * sigmask;
                }
                for k in 0..n_com {
                    let cm = self.model.com_model(k)?;
                    let i = self.model.ccy_index(cm.currency())?;
                    let rho_zc_0k = self.model.correlation(AssetType::Ir, 0, AssetType::Com, k, 0, 0)?;
                    let rho_xc_ik = if i == 0 {
                        0.0
                    } else {
                        self.model.correlation(AssetType::Fx, i - 1, AssetType::Com, k, 0, 0)?
                    };
                    let sigmack = cm.parametrization().sigma(t);
                    let sigmaxi = if i == 0 {
                        0.0
                    } else {
                        let p_fx = self.model.p_idx(AssetType::Fx, i - 1, 0)?;
                        let fxm = self.model.fx_model(i - 1)?;
                        let s_slice = Array::from_vec(x.as_slice()[p_fx..p_fx + fxm.n()].to_vec());
                        fxm.volatility(t, &s_slice)?
                    };
                    let p_com = self.model.p_idx(AssetType::Com, k, 0)?;
                    r[p_com] = rho_zc_0k * h0 * a0 * sigmack - rho_xc_ik * sigmaxi * sigmack;
                }
                for j in 0..n_inf {
                    if self.model.model_type(AssetType::Inf, j)? != ModelType::Jy {
                        continue;
                    }
                    let jy = self.model.inf_jy(j)?;
                    let rr = jy.real_rate();
                    let i_j = self.model.ccy_index(jy.currency())?;
                    let hy_j = rr.h(t);
                    let hp_y_j = rr.h_prime(t);
                    let zeta_y_j = rr.zeta(t);
                    let alpha_y_j = rr.alpha(t);
                    let sigma_c_j = jy.index().sigma(t);

                    let ir_ij = self.model.ir_lgm1f(i_j)?;
                    let hi_j = ir_ij.h(t);
                    let hp_ij = ir_ij.h_prime(t);
                    let zeta_ij = ir_ij.zeta(t);

                    let rho_zy_0j = self.model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 0)?;
                    let rho_yc_ij = self.model.correlation(AssetType::Inf, j, AssetType::Inf, j, 0, 1)?;
                    let rho_zc_0j = self.model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 1)?;

                    let mut rr_drift = -alpha_y_j * alpha_y_j * hy_j
                        + rho_zy_0j * a0 * alpha_y_j * hy_j
                        - rho_yc_ij * alpha_y_j * sigma_c_j;
                    let sig_x_ij = if i_j > 0 {
                        let p_fx = self.model.p_idx(AssetType::Fx, i_j - 1, 0)?;
                        let fxm = self.model.fx_model(i_j - 1)?;
                        let s_slice = Array::from_vec(x.as_slice()[p_fx..p_fx + fxm.n()].to_vec());
                        let sx = fxm.volatility(t, &s_slice)?;
                        let rho_yx = self.model.correlation(AssetType::Inf, j, AssetType::Fx, i_j - 1, 0, 0)?;
                        rr_drift -= rho_yx * alpha_y_j * sx;
                        sx
                    } else {
                        0.0
                    };
                    let p0 = self.model.p_idx(AssetType::Inf, j, 0)?;
                    r[p0] = rr_drift;

                    let mut idx_drift = rho_zc_0j * a0 * sigma_c_j * h0
                        - 0.5 * sigma_c_j * sigma_c_j
                        + zeta_ij * hp_ij * hi_j
                        - zeta_y_j * hp_y_j * hy_j;

                    let ts = rr.term_structure().as_ref();
                    let inf_dc = ts.day_counter();
                    let grid_dc = self.grid_day_counter.as_ref().unwrap_or(inf_dc);
                    let lag_in_grid = grid_dc.year_fraction(ts.base_date(), ts.reference_date());
                    let lagged_obs_date = lower_date(t - lag_in_grid, ts.reference_date(), grid_dc)?;
                    let lagged_t = inf_dc.year_fraction(ts.reference_date(), lagged_obs_date);
                    let tau = inf_dc.year_fraction(ts.base_date(), lagged_obs_date);
                    let dt_fd = 0.0001;
                    let t1 = (lagged_t - 0.5 * dt_fd).max(0.0);
                    let t2 = t1 + dt_fd;
                    let z_t = ts.zero_rate_time(lagged_t, true)?;
                    let z_t1 = ts.zero_rate_time(t1, true)?;
                    let z_t2 = ts.zero_rate_time(t2, true)?;
                    idx_drift += (1.0 + z_t).ln() + (tau / (1.0 + z_t)) * ((z_t2 - z_t1) / dt_fd);

                    if i_j > 0 {
                        let rho_cx = self.model.correlation(AssetType::Inf, j, AssetType::Fx, i_j - 1, 1, 0)?;
                        idx_drift -= rho_cx * sigma_c_j * sig_x_ij;
                    }
                    let p1 = self.model.p_idx(AssetType::Inf, j, 1)?;
                    r[p1] = idx_drift;
                }

                if euc.steps_m > 0 {
                    euc.cache_m.push(r.clone());
                    if euc.cache_m.len() == euc.steps_m {
                        euc.not_ready_m = false;
                    }
                }
                r
            } else {
                let r = euc.cache_m[euc.cursor_m].clone();
                euc.cursor_m += 1;
                if euc.cursor_m == euc.steps_m {
                    euc.cursor_m = 0;
                }
                r
            }
        };

        let n = self.model.components(AssetType::Ir);
        let n_eq = self.model.components(AssetType::Eq);
        let n_com = self.model.components(AssetType::Com);
        let n_inf = self.model.components(AssetType::Inf);
        let h0 = self.model.ir_lgm1f(0)?.h(t);
        let hprime0 = self.model.ir_lgm1f(0)?.h_prime(t);
        let zeta0 = self.model.ir_lgm1f(0)?.zeta(t);
        let p_ir0 = self.model.p_idx(AssetType::Ir, 0, 0)?;
        let x0_val = x[p_ir0];
        for i in 1..n {
            let p_fx = self.model.p_idx(AssetType::Fx, i - 1, 0)?;
            let p_iri = self.model.p_idx(AssetType::Ir, i, 0)?;
            let hi = self.model.ir_lgm1f(i)?.h(t);
            let hprimei = self.model.ir_lgm1f(i)?.h_prime(t);
            let zetai = self.model.ir_lgm1f(i)?.zeta(t);
            res[p_fx] += x0_val * hprime0 + zeta0 * hprime0 * h0 - x[p_iri] * hprimei - zetai * hprimei * hi;
        }
        for k in 0..n_eq {
            let eqk = self.model.eq_bs(k)?;
            let i = self.model.ccy_index(eqk.currency())?;
            let hi = self.model.ir_lgm1f(i)?.h(t);
            let hprimei = self.model.ir_lgm1f(i)?.h_prime(t);
            let zetai = self.model.ir_lgm1f(i)?.zeta(t);
            let p_iri = self.model.p_idx(AssetType::Ir, i, 0)?;
            let p_eq = self.model.p_idx(AssetType::Eq, k, 0)?;
            res[p_eq] += x[p_iri] * hprimei + zetai * hprimei * hi;
        }
        for j in 0..n_inf {
            if self.model.model_type(AssetType::Inf, j)? == ModelType::Jy {
                let jy = self.model.inf_jy(j)?;
                let i_j = self.model.ccy_index(jy.currency())?;
                let hp_y_j = jy.real_rate().h_prime(t);
                let hp_ij = self.model.ir_lgm1f(i_j)?.h_prime(t);
                let p_ir = self.model.p_idx(AssetType::Ir, i_j, 0)?;
                let p0 = self.model.p_idx(AssetType::Inf, j, 0)?;
                let p1 = self.model.p_idx(AssetType::Inf, j, 1)?;
                res[p1] += x[p_ir] * hp_ij - x[p0] * hp_y_j;
            }
        }
        for k in 0..n_com {
            let cm = self.model.com_model(k)?;
            if !cm.parametrization().drift_free_state() {
                let kap = cm.parametrization().kappa_parameter();
                let p0 = self.model.p_idx(AssetType::Com, k, 0)?;
                res[p0] -= kap * x[p0];
            }
        }
        Ok(res)
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        let df = self.diffusion_on_correlated_brownians(t, x)?;
        Ok(&df * &self.sqrt_correlation)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        if self.model.discretization() == CamDiscretization::Exact {
            let dx = self.exact_drift(t0, x0, dt)?;
            self.apply(x0, &dx)
        } else {
            let disc = EulerDiscretization;
            let dx = Discretization::drift(&disc, self, t0, x0, dt)?;
            self.apply(x0, &dx)
        }
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        if self.model.discretization() == CamDiscretization::Exact {
            self.exact_diffusion(t0, dt)
        } else {
            let disc = EulerDiscretization;
            Discretization::diffusion(&disc, self, t0, x0, dt)
        }
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        if self.model.discretization() == CamDiscretization::Exact {
            self.exact_covariance(t0, dt)
        } else {
            let disc = EulerDiscretization;
            Discretization::covariance(&disc, self, t0, x0, dt)
        }
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        if self.model.model_type(AssetType::Ir, 0)? == ModelType::Hw {
            return self.evolve_hw(t0, x0, dt, dw);
        }
        ql_require!(
            self.model.model_type(AssetType::Ir, 0)? == ModelType::Lgm1f,
            "CrossAssetStateProcess requires LGM1F or HW IR model"
        );
        if self.model.discretization() == CamDiscretization::Exact {
            ql_require!(
                self.cirpp_count == 0,
                "CrossAssetStateProcess: only Euler discretization is supported for CIR++"
            );
            let exp = self.expectation(t0, x0, dt)?;
            let s = self.std_deviation(t0, x0, dt)?;
            let step = &s * dw;
            self.apply(&exp, &step)
        } else {
            let dz = &self.sqrt_correlation * dw;
            let df = self.diffusion_on_correlated_brownians(t0, x0)?;
            let exp = self.expectation(t0, x0, dt)?;
            let step = &(&df * &dz) * dt.sqrt();
            let mut res = self.apply(&exp, &step)?;
            if self.cirpp_count > 0 {
                for i in 0..self.model.components(AssetType::Cr) {
                    if self.model.model_type(AssetType::Cr, i)? != ModelType::Cirpp {
                        continue;
                    }
                    let cm = self.model.cr_cirpp_model(i)?;
                    let p0 = self.model.p_idx(AssetType::Cr, i, 0)?;
                    let p1 = self.model.p_idx(AssetType::Cr, i, 1)?;
                    let w0 = self.model.w_idx(AssetType::Cr, i, 0)?;
                    let next = cm.evolve(t0, &[x0[p0], x0[p1]], dt, dz[w0])?;
                    res[p0] = next[0];
                    res[p1] = next[1];
                }
            }
            Ok(res)
        }
    }
}
