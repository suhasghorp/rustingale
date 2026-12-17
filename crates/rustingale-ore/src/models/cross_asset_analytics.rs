//! Analytical drift and covariance integrals for `CrossAssetModel`
//! (`QuantExt::CrossAssetAnalytics`).

use crate::models::cross_asset_model::{AssetType, CrossAssetModel, ModelType};
use crate::models::inf_dk::{InfLgm1fParametrization, inflation_growth};
use crate::models::ir_model::IrMeasure;
use crate::models::parametrization::Parametrization;
use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_time::DayCounter;

/// Integrates `f` over `[a, b]` using the model's piecewise integrator.
#[inline]
pub fn integral<F>(model: &CrossAssetModel, a: Time, b: Time, f: F) -> Result<Real>
where
    F: Fn(Time) -> Real,
{
    if (b - a).abs() <= f64::EPSILON {
        return Ok(0.0);
    }
    model.integrator().integrate(&f, a, b)
}

/// State-independent part of IR expectation $\mathbb{E}_{t_0}[\Delta z_i]$ (`ir_expectation_1`).
pub fn ir_expectation_1(model: &CrossAssetModel, i: Size, t0: Time, dt: Time) -> Result<Real> {
    let t1 = t0 + dt;
    let mut res = 0.0;
    let lgmi = model.ir_lgm1f(i)?;
    if i == 0 {
        if model.measure() == IrMeasure::Ba {
            res -= integral(model, t0, t1, |t| {
                let a = lgmi.alpha(t);
                lgmi.h(t) * a * a
            })?;
        }
    } else {
        let lgm0 = model.ir_lgm1f(0)?;
        let fxi = model.fx_bs(i - 1)?;
        let rzx_ii = model.correlation(AssetType::Ir, i, AssetType::Fx, i - 1, 0, 0)?;
        let rzz_0i = model.correlation(AssetType::Ir, 0, AssetType::Ir, i, 0, 0)?;
        res -= integral(model, t0, t1, |t| {
            let ai = lgmi.alpha(t);
            let si = fxi.sigma(t);
            let mut val = lgmi.h(t) * ai * ai + ai * si * rzx_ii;
            if model.measure() != IrMeasure::Ba {
                val -= lgm0.h(t) * lgm0.alpha(t) * ai * rzz_0i;
            }
            val
        })?;
    }
    Ok(res)
}

/// State-dependent part of IR expectation (`ir_expectation_2`).
#[inline]
pub fn ir_expectation_2(zi_0: Real) -> Real {
    zi_0
}

/// State-independent part of FX log-spot expectation $\mathbb{E}_{t_0}[\Delta \ln x_i]$ (`fx_expectation_1`).
pub fn fx_expectation_1(model: &CrossAssetModel, i: Size, t0: Time, dt: Time) -> Result<Real> {
    let t1 = t0 + dt;
    let bam = model.measure() == IrMeasure::Ba;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;

    let h0_a = lgm0.h(t0);
    let hi_a = lgmi.h(t0);
    let h0_b = lgm0.h(t1);
    let hi_b = lgmi.h(t1);
    let zeta0_a = lgm0.zeta(t0);
    let zetai_a = lgmi.zeta(t0);
    let zeta0_b = lgm0.zeta(t1);
    let zetai_b = lgmi.zeta(t1);

    let df_for_1 = lgmi.term_structure().discount_time(t1, true)?;
    let df_for_0 = lgmi.term_structure().discount_time(t0, true)?;
    let df_dom_0 = lgm0.term_structure().discount_time(t0, true)?;
    let df_dom_1 = lgm0.term_structure().discount_time(t1, true)?;

    let mut res = ((df_for_1 / df_for_0) * (df_dom_0 / df_dom_1)).ln();
    res -= 0.5 * (fxi.variance(t1) - fxi.variance(t0));
    res += 0.5 * (h0_b * h0_b * zeta0_b - h0_a * h0_a * zeta0_a);
    res -= 0.5 * (hi_b * hi_b * zetai_b - hi_a * hi_a * zetai_a);

    let rzx_0i = model.correlation(AssetType::Ir, 0, AssetType::Fx, i, 0, 0)?;
    let rzz_0i1 = model.correlation(AssetType::Ir, 0, AssetType::Ir, i + 1, 0, 0)?;
    let rzx_i1i = model.correlation(AssetType::Ir, i + 1, AssetType::Fx, i, 0, 0)?;

    res += integral(model, t0, t1, |t| {
        let h0 = lgm0.h(t);
        let hi = lgmi.h(t);
        let a0 = lgm0.alpha(t);
        let ai = lgmi.alpha(t);
        let sx = fxi.sigma(t);

        let mut v = -0.5 * h0 * h0 * a0 * a0 + 0.5 * hi * hi * ai * ai;
        if !bam {
            v += h0 * a0 * sx * rzx_0i;
        }
        let gamma_i_inner = -hi * ai * ai
            + if bam { 0.0 } else { h0 * a0 * ai * rzz_0i1 }
            - ai * sx * rzx_i1i;
        v -= (hi_b - hi) * gamma_i_inner;
        if bam {
            v -= (h0_b - h0) * h0 * a0 * a0;
        }
        v
    })?;
    Ok(res)
}

/// State-dependent part of FX log-spot expectation (`fx_expectation_2`).
pub fn fx_expectation_2(
    model: &CrossAssetModel,
    i: Size,
    t0: Time,
    xi_0: Real,
    zi_0: Real,
    z0_0: Real,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    Ok(xi_0 + (lgm0.h(t1) - lgm0.h(t0)) * z0_0 - (lgmi.h(t1) - lgmi.h(t0)) * zi_0)
}

/// Exact-step IR-IR covariance $\mathrm{Cov}[\Delta z_i, \Delta z_j]$ (`ir_ir_covariance`).
pub fn ir_ir_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let rzz_ij = model.correlation(AssetType::Ir, i, AssetType::Ir, j, 0, 0)?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgmj = model.ir_lgm1f(j)?;
    integral(model, t0, t0 + dt, |t| lgmi.alpha(t) * lgmj.alpha(t) * rzz_ij)
}

/// Exact-step IR-FX covariance $\mathrm{Cov}[\Delta z_i, \Delta \ln x_j]$ (`ir_fx_covariance`).
pub fn ir_fx_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgmj1 = model.ir_lgm1f(j + 1)?;
    let fxj = model.fx_bs(j)?;
    let rzz_0i = model.correlation(AssetType::Ir, 0, AssetType::Ir, i, 0, 0)?;
    let rzz_j1i = model.correlation(AssetType::Ir, j + 1, AssetType::Ir, i, 0, 0)?;
    let rzx_ij = model.correlation(AssetType::Ir, i, AssetType::Fx, j, 0, 0)?;
    let h0 = lgm0.h(t1);
    let hj1 = lgmj1.h(t1);

    integral(model, t0, t1, |t| {
        let a0 = lgm0.alpha(t);
        let ai = lgmi.alpha(t);
        let aj1 = lgmj1.alpha(t);
        let h0t = lgm0.h(t);
        let hj1t = lgmj1.h(t);
        let sj = fxj.sigma(t);
        (h0 - h0t) * a0 * ai * rzz_0i - (hj1 - hj1t) * aj1 * ai * rzz_j1i + ai * sj * rzx_ij
    })
}

/// Exact-step FX-FX covariance $\mathrm{Cov}[\Delta \ln x_i, \Delta \ln x_j]$ (`fx_fx_covariance`).
pub fn fx_fx_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi1 = model.ir_lgm1f(i + 1)?;
    let lgmj1 = model.ir_lgm1f(j + 1)?;
    let fxi = model.fx_bs(i)?;
    let fxj = model.fx_bs(j)?;

    let rzz_0i1 = model.correlation(AssetType::Ir, 0, AssetType::Ir, i + 1, 0, 0)?;
    let rzz_0j1 = model.correlation(AssetType::Ir, 0, AssetType::Ir, j + 1, 0, 0)?;
    let rzz_i1j1 = model.correlation(AssetType::Ir, i + 1, AssetType::Ir, j + 1, 0, 0)?;
    let rzx_0i = model.correlation(AssetType::Ir, 0, AssetType::Fx, i, 0, 0)?;
    let rzx_0j = model.correlation(AssetType::Ir, 0, AssetType::Fx, j, 0, 0)?;
    let rzx_i1j = model.correlation(AssetType::Ir, i + 1, AssetType::Fx, j, 0, 0)?;
    let rzx_j1i = model.correlation(AssetType::Ir, j + 1, AssetType::Fx, i, 0, 0)?;
    let rxx_ij = model.correlation(AssetType::Fx, i, AssetType::Fx, j, 0, 0)?;

    let h0 = lgm0.h(t1);
    let hi1 = lgmi1.h(t1);
    let hj1 = lgmj1.h(t1);

    let base = h0 * h0 * (lgm0.zeta(t1) - lgm0.zeta(t0));
    let rest = integral(model, t0, t1, |t| {
        let a0 = lgm0.alpha(t);
        let ai1 = lgmi1.alpha(t);
        let aj1 = lgmj1.alpha(t);
        let h0t = lgm0.h(t);
        let hi1t = lgmi1.h(t);
        let hj1t = lgmj1.h(t);
        let si = fxi.sigma(t);
        let sj = fxj.sigma(t);
        let dh0 = h0 - h0t;
        let dhi = hi1 - hi1t;
        let dhj = hj1 - hj1t;

        (-2.0 * h0 * h0t + h0t * h0t) * a0 * a0
            - dh0 * dhj * a0 * aj1 * rzz_0j1
            - dh0 * dhi * a0 * ai1 * rzz_0i1
            + dh0 * a0 * sj * rzx_0j
            + dh0 * a0 * si * rzx_0i
            - dhi * ai1 * sj * rzx_i1j
            - dhj * aj1 * si * rzx_j1i
            + dhi * dhj * ai1 * aj1 * rzz_i1j1
            + si * sj * rxx_ij
    })?;
    Ok(base + rest)
}

/// Exact-step variance of auxiliary bank-account state (`aux_aux_covariance`).
pub fn aux_aux_covariance(model: &CrossAssetModel, t0: Time, dt: Time) -> Result<Real> {
    let lgm0 = model.ir_lgm1f(0)?;
    integral(model, t0, t0 + dt, |t| {
        let a0 = lgm0.alpha(t);
        let h0 = lgm0.h(t);
        a0 * a0 * h0 * h0
    })
}

/// Exact-step covariance between auxiliary bank-account state and IR factor `j` (`aux_ir_covariance`).
pub fn aux_ir_covariance(
    model: &CrossAssetModel,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmj = model.ir_lgm1f(j)?;
    let rzz_0j = model.correlation(AssetType::Ir, 0, AssetType::Ir, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| {
        lgm0.alpha(t) * lgm0.h(t) * lgmj.alpha(t) * rzz_0j
    })
}

/// Exact-step covariance between auxiliary bank-account state and FX factor `j` (`aux_fx_covariance`).
pub fn aux_fx_covariance(
    model: &CrossAssetModel,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmj1 = model.ir_lgm1f(j + 1)?;
    let fxj = model.fx_bs(j)?;
    let h0_b = lgm0.h(t1);
    let hj1_b = lgmj1.h(t1);
    let rzz_j10 = model.correlation(AssetType::Ir, j + 1, AssetType::Ir, 0, 0, 0)?;
    let rzx_0j = model.correlation(AssetType::Ir, 0, AssetType::Fx, j, 0, 0)?;

    integral(model, t0, t1, |t| {
        let a0 = lgm0.alpha(t);
        let h0 = lgm0.h(t);
        let aj1 = lgmj1.alpha(t);
        let hj1 = lgmj1.h(t);
        let sj = fxj.sigma(t);
        (h0_b - h0) * a0 * a0 * h0 - (hj1_b - hj1) * aj1 * a0 * h0 * rzz_j10
            + a0 * h0 * sj * rzx_0j
    })
}

fn inf_lgm(model: &CrossAssetModel, i: Size) -> Result<&InfLgm1fParametrization> {
    match model.model_type(AssetType::Inf, i)? {
        ModelType::Dk => Ok(model.inf_dk(i)?.dk_lgm_param()),
        ModelType::Jy => Ok(model.inf_jy(i)?.real_rate()),
        other => Err(QlError::InvalidArgument(format!(
            "expected INF[{i}] to be DK or JY, got {other:?}"
        ))),
    }
}

#[inline]
fn com_diffusion_integrand(model: &CrossAssetModel, k: Size, t_end: Time, u: Time) -> Result<Real> {
    let com = model.com_bs(k)?;
    if com.drift_free_state() {
        Ok(com.sigma(u))
    } else {
        Ok(com.sigma_parameter() * (-com.kappa_parameter() * (t_end - u)).exp())
    }
}

/// State-independent part of JY inflation drift `(z_real, ln I)` (`inf_jy_expectation_1`).
pub fn inf_jy_expectation_1(
    model: &CrossAssetModel,
    i: Size,
    t0: Time,
    dt: Time,
    grid_dc: Option<&DayCounter>,
) -> Result<(Real, Real)> {
    ql_require!(
        model.model_type(AssetType::Inf, i)? == ModelType::Jy,
        "inf_jy_expectation_1: INF[{i}] must be JY"
    );
    let t1 = t0 + dt;
    let jy = model.inf_jy(i)?;
    let rr = jy.real_rate();
    let idx_fx = jy.index();
    let lgm0 = model.ir_lgm1f(0)?;
    let i_i = model.ccy_index(jy.currency())?;

    let rzy_0i = model.correlation(AssetType::Ir, 0, AssetType::Inf, i, 0, 0)?;
    let ryy_01 = model.correlation(AssetType::Inf, i, AssetType::Inf, i, 0, 1)?;
    let rxy_i1 = if i_i > 0 {
        model.correlation(AssetType::Fx, i_i - 1, AssetType::Inf, i, 0, 0)?
    } else {
        0.0
    };

    let drift_rr = integral(model, t0, t1, |t| {
        let ay = rr.alpha(t);
        let hy = rr.h(t);
        let sy = idx_fx.sigma(t);
        let mut v = -hy * ay * ay + rzy_0i * lgm0.h(t) * lgm0.alpha(t) * ay - ryy_01 * ay * sy;
        if i_i > 0
            && let Ok(fxi) = model.fx_bs(i_i - 1)
        {
            v -= rxy_i1 * ay * fxi.sigma(t);
        }
        v
    })?;

    let zts = rr.term_structure().as_ref();
    let mut drift_idx = (inflation_growth(zts, t1, grid_dc)? / inflation_growth(zts, t0, grid_dc)?).ln();
    drift_idx -= 0.5 * (idx_fx.variance(t1) - idx_fx.variance(t0));

    let lgm_ii = model.ir_lgm1f(i_i)?;
    let hi_i_s = lgm_ii.h(t0);
    let hi_s = rr.h(t0);
    let hi_i_e = lgm_ii.h(t1);
    let hi_e = rr.h(t1);
    drift_idx += 0.5 * (hi_i_e * hi_i_e * lgm_ii.zeta(t1) - hi_i_s * hi_i_s * lgm_ii.zeta(t0));
    drift_idx -= 0.5 * (hi_e * hi_e * rr.zeta(t1) - hi_s * hi_s * rr.zeta(t0));

    let rzy_0i_1 = model.correlation(AssetType::Ir, 0, AssetType::Inf, i, 0, 1)?;
    let (rzz_0_ii, rzx_ii_i1, rxy_idx, rxy_0) = if i_i > 0 {
        (
            model.correlation(AssetType::Ir, 0, AssetType::Ir, i_i, 0, 0)?,
            model.correlation(AssetType::Ir, i_i, AssetType::Fx, i_i - 1, 0, 0)?,
            model.correlation(AssetType::Fx, i_i - 1, AssetType::Inf, i, 0, 1)?,
            model.correlation(AssetType::Fx, i_i - 1, AssetType::Inf, i, 0, 0)?,
        )
    } else {
        (0.0, 0.0, 0.0, 0.0)
    };

    drift_idx += integral(model, t0, t1, |t| {
        let hii = lgm_ii.h(t);
        let aii = lgm_ii.alpha(t);
        let hy = rr.h(t);
        let ay = rr.alpha(t);
        let sy = idx_fx.sigma(t);
        let h0 = lgm0.h(t);
        let a0 = lgm0.alpha(t);

        let mut v = -0.5 * hii * hii * aii * aii + 0.5 * hy * hy * ay * ay;
        v += rzy_0i_1 * h0 * a0 * sy;
        let inner_y = -hy * ay * ay + h0 * a0 * ay * rzy_0i - ryy_01 * ay * sy;
        v -= (hi_e - hy) * inner_y;

        if i_i > 0
            && let Ok(fxi) = model.fx_bs(i_i - 1)
        {
            let sxi = fxi.sigma(t);
            let inner_z = -hii * aii * aii + h0 * a0 * aii * rzz_0_ii - rzx_ii_i1 * aii * sxi;
            v += (hi_i_e - hii) * inner_z;
            v -= rxy_idx * sy * sxi;
            v += (hi_e - hy) * ay * sxi * rxy_0;
        }
        v
    })?;

    Ok((drift_rr, drift_idx))
}

/// State-dependent part of JY inflation drift (`inf_jy_expectation_2`).
pub fn inf_jy_expectation_2(
    model: &CrossAssetModel,
    i: Size,
    t0: Time,
    state_0: (Real, Real),
    zi_i_0: Real,
    dt: Time,
) -> Result<(Real, Real)> {
    ql_require!(
        model.model_type(AssetType::Inf, i)? == ModelType::Jy,
        "inf_jy_expectation_2: INF[{i}] must be JY"
    );
    let t1 = t0 + dt;
    let jy = model.inf_jy(i)?;
    let rr = jy.real_rate();
    let i_i = model.ccy_index(jy.currency())?;
    let lgm_ii = model.ir_lgm1f(i_i)?;
    let e_rr = state_0.0;
    let e_idx = state_0.1 + (lgm_ii.h(t1) - lgm_ii.h(t0)) * zi_i_0 - (rr.h(t1) - rr.h(t0)) * state_0.0;
    Ok((e_rr, e_idx))
}

/// State-independent part of equity log-spot expectation (`eq_expectation_1`).
pub fn eq_expectation_1(model: &CrossAssetModel, k: Size, t0: Time, dt: Time) -> Result<Real> {
    let t1 = t0 + dt;
    let eqk = model.eq_bs(k)?;
    let i = model.ccy_index(eqk.currency())?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgm0 = model.ir_lgm1f(0)?;

    let hi_a = lgmi.h(t0);
    let hi_b = lgmi.h(t1);
    let div_1 = eqk.equity_div_yield_curve_today().discount_time(t1, true)?;
    let div_0 = eqk.equity_div_yield_curve_today().discount_time(t0, true)?;
    let ir_0 = eqk.equity_ir_curve_today().discount_time(t0, true)?;
    let ir_1 = eqk.equity_ir_curve_today().discount_time(t1, true)?;

    let mut res = ((div_1 / div_0) * (ir_0 / ir_1)).ln();
    res -= 0.5 * (eqk.variance(t1) - eqk.variance(t0));
    res += 0.5 * (hi_b * hi_b * lgmi.zeta(t1) - hi_a * hi_a * lgmi.zeta(t0));

    let rzs_0k = model.correlation(AssetType::Ir, 0, AssetType::Eq, k, 0, 0)?;
    let (rxs_ik, rzx_ii, rzz_0i) = if i > 0 {
        (
            model.correlation(AssetType::Fx, i - 1, AssetType::Eq, k, 0, 0)?,
            model.correlation(AssetType::Ir, i, AssetType::Fx, i - 1, 0, 0)?,
            model.correlation(AssetType::Ir, 0, AssetType::Ir, i, 0, 0)?,
        )
    } else {
        (0.0, 0.0, 0.0)
    };

    res += integral(model, t0, t1, |t| {
        let hi = lgmi.h(t);
        let ai = lgmi.alpha(t);
        let h0 = lgm0.h(t);
        let a0 = lgm0.alpha(t);
        let sk = eqk.sigma(t);
        let mut v = -0.5 * hi * hi * ai * ai + rzs_0k * h0 * a0 * sk;
        if i > 0
            && let Ok(fxi) = model.fx_bs(i - 1)
        {
            let sxi = fxi.sigma(t);
            v -= rxs_ik * sxi * sk;
            let gamma = -hi * ai * ai - rzx_ii * sxi * ai + rzz_0i * ai * a0 * h0;
            v += (hi_b - hi) * gamma;
        }
        v
    })?;
    Ok(res)
}

/// State-dependent part of equity log-spot expectation (`eq_expectation_2`).
pub fn eq_expectation_2(
    model: &CrossAssetModel,
    k: Size,
    t0: Time,
    sk_0: Real,
    zi_0: Real,
    dt: Time,
) -> Result<Real> {
    let i = model.ccy_index(model.eq_bs(k)?.currency())?;
    let lgmi = model.ir_lgm1f(i)?;
    Ok(sk_0 + (lgmi.h(t0 + dt) - lgmi.h(t0)) * zi_0)
}

/// State-independent part of commodity expectation (`com_expectation_1`).
pub fn com_expectation_1(model: &CrossAssetModel, k: Size, t0: Time, dt: Time) -> Result<Real> {
    let t1 = t0 + dt;
    let i = model.ccy_index(model.com_model(k)?.currency())?;
    let lgm0 = model.ir_lgm1f(0)?;
    let rzc_0k = model.correlation(AssetType::Ir, 0, AssetType::Com, k, 0, 0)?;
    let rxc_ik = if i > 0 {
        model.correlation(AssetType::Fx, i - 1, AssetType::Com, k, 0, 0)?
    } else {
        0.0
    };
    integral(model, t0, t1, |t| {
        let cd = com_diffusion_integrand(model, k, t1, t).unwrap_or(0.0);
        let mut v = rzc_0k * lgm0.h(t) * lgm0.alpha(t) * cd;
        if i > 0
            && let Ok(fxi) = model.fx_bs(i - 1)
        {
            v -= rxc_ik * fxi.sigma(t) * cd;
        }
        v
    })
}

/// Exact-step INF_z - INF_z covariance (`infz_infz_covariance`).
pub fn infz_infz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let infi = inf_lgm(model, i)?;
    let infj = inf_lgm(model, j)?;
    let ryy = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| infi.alpha(t) * infj.alpha(t) * ryy)
}

/// Exact-step INF_z - INF_y covariance (`infz_infy_covariance`).
pub fn infz_infy_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let infi = inf_lgm(model, i)?;
    if model.model_type(AssetType::Inf, j)? == ModelType::Dk {
        let infj = inf_lgm(model, j)?;
        let ryy = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            ryy * infi.alpha(t) * infj.h(t) * infj.alpha(t)
        })
    } else {
        let jyj = model.inf_jy(j)?;
        let i_j = model.ccy_index(jyj.currency())?;
        let lgm_ij = model.ir_lgm1f(i_j)?;
        let hi_j = lgm_ij.h(t1);
        let hj = jyj.real_rate().h(t1);
        let rzy = model.correlation(AssetType::Ir, i_j, AssetType::Inf, i, 0, 0)?;
        let ryy00 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
        let ryy01 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 1)?;
        integral(model, t0, t1, |t| {
            let ai = infi.alpha(t);
            rzy * lgm_ij.alpha(t) * ai * (hi_j - lgm_ij.h(t))
                - ryy00 * ai * jyj.real_rate().alpha(t) * (hj - jyj.real_rate().h(t))
                + ryy01 * ai * jyj.index().sigma(t)
        })
    }
}

/// Exact-step INF_y - INF_y covariance (`infy_infy_covariance`).
pub fn infy_infy_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let mti = model.model_type(AssetType::Inf, i)?;
    let mtj = model.model_type(AssetType::Inf, j)?;
    match (mti, mtj) {
        (ModelType::Dk, ModelType::Dk) => {
            let infi = inf_lgm(model, i)?;
            let infj = inf_lgm(model, j)?;
            let ryy = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
            integral(model, t0, t1, |t| {
                ryy * infi.h(t) * infi.alpha(t) * infj.h(t) * infj.alpha(t)
            })
        }
        (ModelType::Jy, ModelType::Dk) => {
            let jyi = model.inf_jy(i)?;
            let dkj = inf_lgm(model, j)?;
            let i_i = model.ccy_index(jyi.currency())?;
            let lgm_ii = model.ir_lgm1f(i_i)?;
            let hi_i = lgm_ii.h(t1);
            let hi = jyi.real_rate().h(t1);
            let rzy = model.correlation(AssetType::Ir, i_i, AssetType::Inf, j, 0, 0)?;
            let ryy00 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
            let ryy10 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 1, 0)?;
            integral(model, t0, t1, |t| {
                let hj_aj = dkj.h(t) * dkj.alpha(t);
                hj_aj
                    * (rzy * lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t))
                        - ryy00 * jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t))
                        + ryy10 * jyi.index().sigma(t))
            })
        }
        (ModelType::Dk, ModelType::Jy) => infy_infy_covariance(model, j, i, t0, dt),
        (ModelType::Jy, ModelType::Jy) => {
            let jyi = model.inf_jy(i)?;
            let jyj = model.inf_jy(j)?;
            let i_i = model.ccy_index(jyi.currency())?;
            let i_j = model.ccy_index(jyj.currency())?;
            let lgm_ii = model.ir_lgm1f(i_i)?;
            let lgm_ij = model.ir_lgm1f(i_j)?;
            let hi_i = lgm_ii.h(t1);
            let hi_j = lgm_ij.h(t1);
            let hi = jyi.real_rate().h(t1);
            let hj = jyj.real_rate().h(t1);

            let rzz = model.correlation(AssetType::Ir, i_i, AssetType::Ir, i_j, 0, 0)?;
            let rzy_i_j0 = model.correlation(AssetType::Ir, i_i, AssetType::Inf, j, 0, 0)?;
            let rzy_i_j1 = model.correlation(AssetType::Ir, i_i, AssetType::Inf, j, 0, 1)?;
            let rzy_j_i0 = model.correlation(AssetType::Ir, i_j, AssetType::Inf, i, 0, 0)?;
            let rzy_j_i1 = model.correlation(AssetType::Ir, i_j, AssetType::Inf, i, 0, 1)?;
            let ryy00 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 0)?;
            let ryy01 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 0, 1)?;
            let ryy10 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 1, 0)?;
            let ryy11 = model.correlation(AssetType::Inf, i, AssetType::Inf, j, 1, 1)?;

            integral(model, t0, t1, |t| {
                let d_ii = lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t));
                let d_ij = lgm_ij.alpha(t) * (hi_j - lgm_ij.h(t));
                let d_yi = jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t));
                let d_yj = jyj.real_rate().alpha(t) * (hj - jyj.real_rate().h(t));
                let si = jyi.index().sigma(t);
                let sj = jyj.index().sigma(t);
                rzz * d_ii * d_ij
                    - rzy_i_j0 * d_ii * d_yj
                    + rzy_i_j1 * d_ii * sj
                    - rzy_j_i0 * d_yi * d_ij
                    + ryy00 * d_yi * d_yj
                    - ryy01 * d_yi * sj
                    + rzy_j_i1 * si * d_ij
                    - ryy10 * si * d_yj
                    + ryy11 * si * sj
            })
        }
        _ => Err(QlError::InvalidArgument(format!(
            "unsupported INF pair ({mti:?}, {mtj:?})"
        ))),
    }
}

/// Exact-step IR - INF_z covariance (`ir_infz_covariance`).
pub fn ir_infz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let lgmi = model.ir_lgm1f(i)?;
    let infj = inf_lgm(model, j)?;
    let rzy = model.correlation(AssetType::Ir, i, AssetType::Inf, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| rzy * lgmi.alpha(t) * infj.alpha(t))
}

/// Exact-step IR - INF_y covariance (`ir_infy_covariance`).
pub fn ir_infy_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgmi = model.ir_lgm1f(i)?;
    if model.model_type(AssetType::Inf, j)? == ModelType::Dk {
        let infj = inf_lgm(model, j)?;
        let rzy = model.correlation(AssetType::Ir, i, AssetType::Inf, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            rzy * lgmi.alpha(t) * infj.h(t) * infj.alpha(t)
        })
    } else {
        let jyj = model.inf_jy(j)?;
        let i_j = model.ccy_index(jyj.currency())?;
        let lgm_ij = model.ir_lgm1f(i_j)?;
        let hi_j = lgm_ij.h(t1);
        let hj = jyj.real_rate().h(t1);
        let rzz = model.correlation(AssetType::Ir, i, AssetType::Ir, i_j, 0, 0)?;
        let rzy0 = model.correlation(AssetType::Ir, i, AssetType::Inf, j, 0, 0)?;
        let rzy1 = model.correlation(AssetType::Ir, i, AssetType::Inf, j, 0, 1)?;
        integral(model, t0, t1, |t| {
            let ai = lgmi.alpha(t);
            rzz * ai * lgm_ij.alpha(t) * (hi_j - lgm_ij.h(t))
                - rzy0 * ai * jyj.real_rate().alpha(t) * (hj - jyj.real_rate().h(t))
                + rzy1 * ai * jyj.index().sigma(t)
        })
    }
}

/// Exact-step FX - INF_z covariance (`fx_infz_covariance`).
pub fn fx_infz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;
    let infj = inf_lgm(model, j)?;
    let h0 = lgm0.h(t1);
    let hi = lgmi.h(t1);
    let rzy_0j = model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 0)?;
    let rzy_ij = model.correlation(AssetType::Ir, i + 1, AssetType::Inf, j, 0, 0)?;
    let rxy_ij = model.correlation(AssetType::Fx, i, AssetType::Inf, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        let ay = infj.alpha(t);
        (rzy_0j * (h0 - lgm0.h(t)) * lgm0.alpha(t)
            - rzy_ij * (hi - lgmi.h(t)) * lgmi.alpha(t)
            + rxy_ij * fxi.sigma(t))
            * ay
    })
}

/// Exact-step FX - INF_y covariance (`fx_infy_covariance`).
pub fn fx_infy_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;
    let h0 = lgm0.h(t1);
    let hi = lgmi.h(t1);
    if model.model_type(AssetType::Inf, j)? == ModelType::Dk {
        let infj = inf_lgm(model, j)?;
        let rzy_0j = model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 0)?;
        let rzy_ij = model.correlation(AssetType::Ir, i + 1, AssetType::Inf, j, 0, 0)?;
        let rxy_ij = model.correlation(AssetType::Fx, i, AssetType::Inf, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            let hy_ay = infj.h(t) * infj.alpha(t);
            (rzy_0j * (h0 - lgm0.h(t)) * lgm0.alpha(t)
                - rzy_ij * (hi - lgmi.h(t)) * lgmi.alpha(t)
                + rxy_ij * fxi.sigma(t))
                * hy_ay
        })
    } else {
        let jyj = model.inf_jy(j)?;
        let i_j = model.ccy_index(jyj.currency())?;
        let lgm_ij = model.ir_lgm1f(i_j)?;
        let hi_j = lgm_ij.h(t1);
        let hj = jyj.real_rate().h(t1);
        let rzz_0 = model.correlation(AssetType::Ir, i_j, AssetType::Ir, 0, 0, 0)?;
        let rzz_1 = model.correlation(AssetType::Ir, i_j, AssetType::Ir, i + 1, 0, 0)?;
        let rzx = model.correlation(AssetType::Ir, i_j, AssetType::Fx, i, 0, 0)?;
        let rzy_00 = model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 0)?;
        let rzy_10 = model.correlation(AssetType::Ir, i + 1, AssetType::Inf, j, 0, 0)?;
        let rxy_0 = model.correlation(AssetType::Fx, i, AssetType::Inf, j, 0, 0)?;
        let rzy_01 = model.correlation(AssetType::Ir, 0, AssetType::Inf, j, 0, 1)?;
        let rzy_11 = model.correlation(AssetType::Ir, i + 1, AssetType::Inf, j, 0, 1)?;
        let rxy_1 = model.correlation(AssetType::Fx, i, AssetType::Inf, j, 0, 1)?;
        integral(model, t0, t1, |t| {
            let d0 = lgm0.alpha(t) * (h0 - lgm0.h(t));
            let d1 = lgmi.alpha(t) * (hi - lgmi.h(t));
            let sx = fxi.sigma(t);
            let dij = lgm_ij.alpha(t) * (hi_j - lgm_ij.h(t));
            let dy = jyj.real_rate().alpha(t) * (hj - jyj.real_rate().h(t));
            let sy = jyj.index().sigma(t);
            dij * (rzz_0 * d0 - rzz_1 * d1 + rzx * sx)
                - dy * (rzy_00 * d0 - rzy_10 * d1 + rxy_0 * sx)
                + sy * (rzy_01 * d0 - rzy_11 * d1 + rxy_1 * sx)
        })
    }
}

/// Exact-step CR_z - CR_z covariance (`crz_crz_covariance`).
pub fn crz_crz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let cri = model.cr_lgm1f(i)?;
    let crj = model.cr_lgm1f(j)?;
    let rll = model.correlation(AssetType::Cr, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| rll * cri.alpha(t) * crj.alpha(t))
}

/// Exact-step CR_z - CR_y covariance (`crz_cry_covariance`).
pub fn crz_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let cri = model.cr_lgm1f(i)?;
    let crj = model.cr_lgm1f(j)?;
    let rll = model.correlation(AssetType::Cr, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| {
        rll * cri.alpha(t) * crj.h(t) * crj.alpha(t)
    })
}

/// Exact-step CR_y - CR_y covariance (`cry_cry_covariance`).
pub fn cry_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let cri = model.cr_lgm1f(i)?;
    let crj = model.cr_lgm1f(j)?;
    let rll = model.correlation(AssetType::Cr, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| {
        rll * cri.h(t) * cri.alpha(t) * crj.h(t) * crj.alpha(t)
    })
}

/// Exact-step IR - CR_z covariance (`ir_crz_covariance`).
pub fn ir_crz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let lgmi = model.ir_lgm1f(i)?;
    let crj = model.cr_lgm1f(j)?;
    let rzl = model.correlation(AssetType::Ir, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| rzl * lgmi.alpha(t) * crj.alpha(t))
}

/// Exact-step IR - CR_y covariance (`ir_cry_covariance`).
pub fn ir_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let lgmi = model.ir_lgm1f(i)?;
    let crj = model.cr_lgm1f(j)?;
    let rzl = model.correlation(AssetType::Ir, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| {
        rzl * lgmi.alpha(t) * crj.h(t) * crj.alpha(t)
    })
}

/// Exact-step FX - CR_z covariance (`fx_crz_covariance`).
pub fn fx_crz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;
    let crj = model.cr_lgm1f(j)?;
    let h0 = lgm0.h(t1);
    let hi = lgmi.h(t1);
    let rzl_0 = model.correlation(AssetType::Ir, 0, AssetType::Cr, j, 0, 0)?;
    let rzl_i = model.correlation(AssetType::Ir, i + 1, AssetType::Cr, j, 0, 0)?;
    let rxl = model.correlation(AssetType::Fx, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        crj.alpha(t)
            * (rzl_0 * (h0 - lgm0.h(t)) * lgm0.alpha(t)
                - rzl_i * (hi - lgmi.h(t)) * lgmi.alpha(t)
                + rxl * fxi.sigma(t))
    })
}

/// Exact-step FX - CR_y covariance (`fx_cry_covariance`).
pub fn fx_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;
    let crj = model.cr_lgm1f(j)?;
    let h0 = lgm0.h(t1);
    let hi = lgmi.h(t1);
    let rzl_0 = model.correlation(AssetType::Ir, 0, AssetType::Cr, j, 0, 0)?;
    let rzl_i = model.correlation(AssetType::Ir, i + 1, AssetType::Cr, j, 0, 0)?;
    let rxl = model.correlation(AssetType::Fx, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        crj.h(t)
            * crj.alpha(t)
            * (rzl_0 * (h0 - lgm0.h(t)) * lgm0.alpha(t)
                - rzl_i * (hi - lgmi.h(t)) * lgmi.alpha(t)
                + rxl * fxi.sigma(t))
    })
}

/// Exact-step INF_z - CR_z covariance (`infz_crz_covariance`).
pub fn infz_crz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let infi = inf_lgm(model, i)?;
    let crj = model.cr_lgm1f(j)?;
    let ryl = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| ryl * infi.alpha(t) * crj.alpha(t))
}

/// Exact-step INF_z - CR_y covariance (`infz_cry_covariance`).
pub fn infz_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let infi = inf_lgm(model, i)?;
    let crj = model.cr_lgm1f(j)?;
    let ryl = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| {
        ryl * infi.alpha(t) * crj.h(t) * crj.alpha(t)
    })
}

/// Exact-step INF_y - CR_z covariance (`infy_crz_covariance`).
pub fn infy_crz_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let crj = model.cr_lgm1f(j)?;
    if model.model_type(AssetType::Inf, i)? == ModelType::Dk {
        let infi = inf_lgm(model, i)?;
        let ryl = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            ryl * infi.h(t) * infi.alpha(t) * crj.alpha(t)
        })
    } else {
        let jyi = model.inf_jy(i)?;
        let i_i = model.ccy_index(jyi.currency())?;
        let lgm_ii = model.ir_lgm1f(i_i)?;
        let hi_i = lgm_ii.h(t1);
        let hi = jyi.real_rate().h(t1);
        let rzl = model.correlation(AssetType::Ir, i_i, AssetType::Cr, j, 0, 0)?;
        let ryl0 = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
        let ryl1 = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 1, 0)?;
        integral(model, t0, t1, |t| {
            crj.alpha(t)
                * (rzl * lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t))
                    - ryl0 * jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t))
                    + ryl1 * jyi.index().sigma(t))
        })
    }
}

/// Exact-step INF_y - CR_y covariance (`infy_cry_covariance`).
pub fn infy_cry_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let crj = model.cr_lgm1f(j)?;
    if model.model_type(AssetType::Inf, i)? == ModelType::Dk {
        let infi = inf_lgm(model, i)?;
        let ryl = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            ryl * infi.h(t) * infi.alpha(t) * crj.h(t) * crj.alpha(t)
        })
    } else {
        let jyi = model.inf_jy(i)?;
        let i_i = model.ccy_index(jyi.currency())?;
        let lgm_ii = model.ir_lgm1f(i_i)?;
        let hi_i = lgm_ii.h(t1);
        let hi = jyi.real_rate().h(t1);
        let rzl = model.correlation(AssetType::Ir, i_i, AssetType::Cr, j, 0, 0)?;
        let ryl0 = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 0, 0)?;
        let ryl1 = model.correlation(AssetType::Inf, i, AssetType::Cr, j, 1, 0)?;
        integral(model, t0, t1, |t| {
            crj.h(t)
                * crj.alpha(t)
                * (rzl * lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t))
                    - ryl0 * jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t))
                    + ryl1 * jyi.index().sigma(t))
        })
    }
}

/// Exact-step IR - EQ covariance (`ir_eq_covariance`).
pub fn ir_eq_covariance(
    model: &CrossAssetModel,
    j: Size,
    k: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let eqk = model.eq_bs(k)?;
    let i = model.ccy_index(eqk.currency())?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgmj = model.ir_lgm1f(j)?;
    let hi_b = lgmi.h(t1);
    let rzz = model.correlation(AssetType::Ir, i, AssetType::Ir, j, 0, 0)?;
    let rzs = model.correlation(AssetType::Ir, j, AssetType::Eq, k, 0, 0)?;
    integral(model, t0, t1, |t| {
        let aj = lgmj.alpha(t);
        (hi_b - lgmi.h(t)) * rzz * lgmi.alpha(t) * aj + rzs * aj * eqk.sigma(t)
    })
}

/// Exact-step FX - EQ covariance (`fx_eq_covariance`).
pub fn fx_eq_covariance(
    model: &CrossAssetModel,
    j: Size,
    k: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let eqk = model.eq_bs(k)?;
    let i = model.ccy_index(eqk.currency())?;
    let j_lgm = j + 1;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgmj = model.ir_lgm1f(j_lgm)?;
    let fxj = model.fx_bs(j)?;
    let hi_b = lgmi.h(t1);
    let hj_b = lgmj.h(t1);
    let h0_b = lgm0.h(t1);

    let rzz_0i = model.correlation(AssetType::Ir, 0, AssetType::Ir, i, 0, 0)?;
    let rzz_ji = model.correlation(AssetType::Ir, j_lgm, AssetType::Ir, i, 0, 0)?;
    let rzx_ij = model.correlation(AssetType::Ir, i, AssetType::Fx, j, 0, 0)?;
    let rzs_0k = model.correlation(AssetType::Ir, 0, AssetType::Eq, k, 0, 0)?;
    let rzs_jk = model.correlation(AssetType::Ir, j_lgm, AssetType::Eq, k, 0, 0)?;
    let rxs_jk = model.correlation(AssetType::Fx, j, AssetType::Eq, k, 0, 0)?;

    integral(model, t0, t1, |t| {
        let d0 = lgm0.alpha(t) * (h0_b - lgm0.h(t));
        let di = lgmi.alpha(t) * (hi_b - lgmi.h(t));
        let dj = lgmj.alpha(t) * (hj_b - lgmj.h(t));
        let sx = fxj.sigma(t);
        let sk = eqk.sigma(t);
        rzz_0i * d0 * di - rzz_ji * dj * di + rzx_ij * sx * di + rzs_0k * d0 * sk - rzs_jk * dj * sk
            + rxs_jk * sx * sk
    })
}

/// Exact-step INF_z - EQ covariance (`infz_eq_covariance`).
pub fn infz_eq_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let infi = inf_lgm(model, i)?;
    let eqj = model.eq_bs(j)?;
    let k = model.ccy_index(eqj.currency())?;
    let lgmk = model.ir_lgm1f(k)?;
    let hk = lgmk.h(t1);
    let rzy = model.correlation(AssetType::Ir, k, AssetType::Inf, i, 0, 0)?;
    let rys = model.correlation(AssetType::Inf, i, AssetType::Eq, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        let ay = infi.alpha(t);
        rzy * (hk - lgmk.h(t)) * lgmk.alpha(t) * ay + rys * ay * eqj.sigma(t)
    })
}

/// Exact-step INF_y - EQ covariance (`infy_eq_covariance`).
pub fn infy_eq_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let eqj = model.eq_bs(j)?;
    let k = model.ccy_index(eqj.currency())?;
    let lgmk = model.ir_lgm1f(k)?;
    let hk = lgmk.h(t1);
    if model.model_type(AssetType::Inf, i)? == ModelType::Dk {
        let infi = inf_lgm(model, i)?;
        let rzy = model.correlation(AssetType::Ir, k, AssetType::Inf, i, 0, 0)?;
        let rys = model.correlation(AssetType::Inf, i, AssetType::Eq, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            let hy_ay = infi.h(t) * infi.alpha(t);
            rzy * (hk - lgmk.h(t)) * lgmk.alpha(t) * hy_ay + rys * hy_ay * eqj.sigma(t)
        })
    } else {
        let jyi = model.inf_jy(i)?;
        let i_i = model.ccy_index(jyi.currency())?;
        let lgm_ii = model.ir_lgm1f(i_i)?;
        let hi_i = lgm_ii.h(t1);
        let hi = jyi.real_rate().h(t1);
        let rzz = model.correlation(AssetType::Ir, i_i, AssetType::Ir, k, 0, 0)?;
        let rzs = model.correlation(AssetType::Ir, i_i, AssetType::Eq, j, 0, 0)?;
        let rzy = model.correlation(AssetType::Ir, k, AssetType::Inf, i, 0, 0)?;
        let rys0 = model.correlation(AssetType::Inf, i, AssetType::Eq, j, 0, 0)?;
        let rzy1 = model.correlation(AssetType::Ir, k, AssetType::Inf, i, 0, 1)?;
        let rys1 = model.correlation(AssetType::Inf, i, AssetType::Eq, j, 1, 0)?;
        integral(model, t0, t1, |t| {
            let dii = lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t));
            let dk = lgmk.alpha(t) * (hk - lgmk.h(t));
            let dy = jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t));
            let sy = jyi.index().sigma(t);
            let ss = eqj.sigma(t);
            rzz * dii * dk + rzs * dii * ss - rzy * dy * dk - rys0 * dy * ss + rzy1 * sy * dk
                + rys1 * sy * ss
        })
    }
}

/// Exact-step CR_z - EQ covariance (`crz_eq_covariance`).
pub fn crz_eq_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let cri = model.cr_lgm1f(i)?;
    let eqj = model.eq_bs(j)?;
    let k = model.ccy_index(eqj.currency())?;
    let lgmk = model.ir_lgm1f(k)?;
    let hk_b = lgmk.h(t1);
    let rzl = model.correlation(AssetType::Ir, k, AssetType::Cr, i, 0, 0)?;
    let rls = model.correlation(AssetType::Cr, i, AssetType::Eq, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        let al = cri.alpha(t);
        rzl * (hk_b - lgmk.h(t)) * lgmk.alpha(t) * al + rls * al * eqj.sigma(t)
    })
}

/// Exact-step CR_y - EQ covariance (`cry_eq_covariance`).
pub fn cry_eq_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let cri = model.cr_lgm1f(i)?;
    let eqj = model.eq_bs(j)?;
    let k = model.ccy_index(eqj.currency())?;
    let lgmk = model.ir_lgm1f(k)?;
    let hk_b = lgmk.h(t1);
    let rzl = model.correlation(AssetType::Ir, k, AssetType::Cr, i, 0, 0)?;
    let rls = model.correlation(AssetType::Cr, i, AssetType::Eq, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        let hl_al = cri.h(t) * cri.alpha(t);
        rzl * (hk_b - lgmk.h(t)) * lgmk.alpha(t) * hl_al + rls * hl_al * eqj.sigma(t)
    })
}

/// Exact-step EQ - EQ covariance (`eq_eq_covariance`).
pub fn eq_eq_covariance(
    model: &CrossAssetModel,
    k: Size,
    l: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let eqk = model.eq_bs(k)?;
    let eql = model.eq_bs(l)?;
    let i = model.ccy_index(eqk.currency())?;
    let j = model.ccy_index(eql.currency())?;
    let lgmi = model.ir_lgm1f(i)?;
    let lgmj = model.ir_lgm1f(j)?;
    let hi_b = lgmi.h(t1);
    let hj_b = lgmj.h(t1);

    let rss = model.correlation(AssetType::Eq, k, AssetType::Eq, l, 0, 0)?;
    let rzs_jk = model.correlation(AssetType::Ir, j, AssetType::Eq, k, 0, 0)?;
    let rzs_il = model.correlation(AssetType::Ir, i, AssetType::Eq, l, 0, 0)?;
    let rzz_ij = model.correlation(AssetType::Ir, i, AssetType::Ir, j, 0, 0)?;

    integral(model, t0, t1, |t| {
        let di = lgmi.alpha(t) * (hi_b - lgmi.h(t));
        let dj = lgmj.alpha(t) * (hj_b - lgmj.h(t));
        let sk = eqk.sigma(t);
        let sl = eql.sigma(t);
        rss * sk * sl + rzs_jk * dj * sk + rzs_il * di * sl + rzz_ij * di * dj
    })
}

/// Exact-step COM - COM covariance (`com_com_covariance`).
pub fn com_com_covariance(
    model: &CrossAssetModel,
    k: Size,
    l: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let rcc = model.correlation(AssetType::Com, k, AssetType::Com, l, 0, 0)?;
    integral(model, t0, t1, |t| {
        rcc * com_diffusion_integrand(model, k, t1, t).unwrap_or(0.0)
            * com_diffusion_integrand(model, l, t1, t).unwrap_or(0.0)
    })
}

/// Exact-step IR - COM covariance (`ir_com_covariance`).
pub fn ir_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgmi = model.ir_lgm1f(i)?;
    let rzc = model.correlation(AssetType::Ir, i, AssetType::Com, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        rzc * lgmi.alpha(t) * com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0)
    })
}

/// Exact-step FX - COM covariance (`fx_com_covariance`).
pub fn fx_com_covariance(
    model: &CrossAssetModel,
    j: Size,
    k: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmj1 = model.ir_lgm1f(j + 1)?;
    let fxj = model.fx_bs(j)?;
    let h0_b = lgm0.h(t1);
    let hj_b = lgmj1.h(t1);
    let rzc_0 = model.correlation(AssetType::Ir, 0, AssetType::Com, k, 0, 0)?;
    let rzc_j = model.correlation(AssetType::Ir, j + 1, AssetType::Com, k, 0, 0)?;
    let rxc = model.correlation(AssetType::Fx, j, AssetType::Com, k, 0, 0)?;
    integral(model, t0, t1, |t| {
        let cd = com_diffusion_integrand(model, k, t1, t).unwrap_or(0.0);
        cd * (rzc_0 * (h0_b - lgm0.h(t)) * lgm0.alpha(t)
            - rzc_j * (hj_b - lgmj1.h(t)) * lgmj1.alpha(t)
            + rxc * fxj.sigma(t))
    })
}

/// Exact-step INF_z - COM covariance (`infz_com_covariance`).
pub fn infz_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let infi = inf_lgm(model, i)?;
    let ryc = model.correlation(AssetType::Inf, i, AssetType::Com, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        ryc * infi.alpha(t) * com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0)
    })
}

/// Exact-step INF_y - COM covariance (`infy_com_covariance`).
pub fn infy_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    if model.model_type(AssetType::Inf, i)? == ModelType::Dk {
        let infi = inf_lgm(model, i)?;
        let ryc = model.correlation(AssetType::Inf, i, AssetType::Com, j, 0, 0)?;
        integral(model, t0, t1, |t| {
            ryc * infi.h(t) * infi.alpha(t) * com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0)
        })
    } else {
        let jyi = model.inf_jy(i)?;
        let i_i = model.ccy_index(jyi.currency())?;
        let lgm_ii = model.ir_lgm1f(i_i)?;
        let hi_i = lgm_ii.h(t1);
        let hi = jyi.real_rate().h(t1);
        let rzc = model.correlation(AssetType::Ir, i_i, AssetType::Com, j, 0, 0)?;
        let ryc0 = model.correlation(AssetType::Inf, i, AssetType::Com, j, 0, 0)?;
        let ryc1 = model.correlation(AssetType::Inf, i, AssetType::Com, j, 1, 0)?;
        integral(model, t0, t1, |t| {
            let cd = com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0);
            cd * (rzc * lgm_ii.alpha(t) * (hi_i - lgm_ii.h(t))
                - ryc0 * jyi.real_rate().alpha(t) * (hi - jyi.real_rate().h(t))
                + ryc1 * jyi.index().sigma(t))
        })
    }
}

/// Exact-step CR_z - COM covariance (`crz_com_covariance`).
pub fn crz_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let cri = model.cr_lgm1f(i)?;
    let rlc = model.correlation(AssetType::Cr, i, AssetType::Com, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        rlc * cri.alpha(t) * com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0)
    })
}

/// Exact-step CR_y - COM covariance (`cry_com_covariance`).
pub fn cry_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let cri = model.cr_lgm1f(i)?;
    let rlc = model.correlation(AssetType::Cr, i, AssetType::Com, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        rlc * cri.h(t) * cri.alpha(t) * com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0)
    })
}

/// Exact-step EQ - COM covariance (`eq_com_covariance`).
pub fn eq_com_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let eqi = model.eq_bs(i)?;
    let k = model.ccy_index(model.com_model(j)?.currency())?;
    let lgmk = model.ir_lgm1f(k)?;
    let hk = lgmk.h(t1);
    let rzc = model.correlation(AssetType::Ir, k, AssetType::Com, j, 0, 0)?;
    let rsc = model.correlation(AssetType::Eq, i, AssetType::Com, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        let cd = com_diffusion_integrand(model, j, t1, t).unwrap_or(0.0);
        (rzc * (hk - lgmk.h(t)) * lgmk.alpha(t) + rsc * eqi.sigma(t)) * cd
    })
}

/// Exact-step IR - CrState covariance (`ir_crstate_covariance`).
pub fn ir_crstate_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let lgmi = model.ir_lgm1f(i)?;
    let r = model.correlation(AssetType::Ir, i, AssetType::CrState, j, 0, 0)?;
    integral(model, t0, t0 + dt, |t| r * lgmi.alpha(t))
}

/// Exact-step FX - CrState covariance (`fx_crstate_covariance`).
pub fn fx_crstate_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let t1 = t0 + dt;
    let lgm0 = model.ir_lgm1f(0)?;
    let lgmi = model.ir_lgm1f(i + 1)?;
    let fxi = model.fx_bs(i)?;
    let h0 = lgm0.h(t1);
    let hi = lgmi.h(t1);
    let r0 = model.correlation(AssetType::Ir, 0, AssetType::CrState, j, 0, 0)?;
    let ri = model.correlation(AssetType::Ir, i + 1, AssetType::CrState, j, 0, 0)?;
    let rx = model.correlation(AssetType::Fx, i, AssetType::CrState, j, 0, 0)?;
    integral(model, t0, t1, |t| {
        r0 * (h0 - lgm0.h(t)) * lgm0.alpha(t)
            - ri * (hi - lgmi.h(t)) * lgmi.alpha(t)
            + rx * fxi.sigma(t)
    })
}

/// Exact-step CrState - CrState covariance (`crstate_crstate_covariance`).
pub fn crstate_crstate_covariance(
    model: &CrossAssetModel,
    i: Size,
    j: Size,
    t0: Time,
    dt: Time,
) -> Result<Real> {
    let r = model.correlation(AssetType::CrState, i, AssetType::CrState, j, 0, 0)?;
    integral(model, t0, t0 + dt, |_| r)
}
