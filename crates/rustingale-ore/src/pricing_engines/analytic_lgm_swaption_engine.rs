//! Analytic European swaption engine for LGM1F / CrossAssetModel
//! (`QuantExt::AnalyticLgmSwaptionEngine`).
//!
//! Takes an explicit `evaluation_date` (or derives it from `discount_curve.reference_date()`)
//! with zero reliance on global state.

use crate::models::cross_asset_model::{CrossAssetModel, SharedCrossAssetModel};
use crate::models::ir_lgm1f::IrLgm1fParametrization;
use rustingale_cashflows::CashFlow;
use rustingale_core::{OptionType, Real, Result, Size, Time, ql_require};
use rustingale_instruments::swaption::{SettlementType, Swaption};
use rustingale_instruments::{OptionResults, PricingEngine, SwapType};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::solvers1d::{Bisection, Brent, Solver1D};
use rustingale_models::shortrate::calibration_helpers::{
    SwapType as CalibSwapType, SwaptionArguments, SwaptionPricer,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

/// How floating-leg spreads and multi-curve basis are mapped onto the fixed leg
/// (`QuantExt::AnalyticLgmSwaptionEngine::FloatSpreadMapping`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FloatSpreadMapping {
    /// Map each floating spread to the next fixed coupon.
    NextCoupon,
    /// Map floating spreads pro-rata across adjacent fixed coupons.
    #[default]
    ProRata,
    /// Simple annuity-weighted spread correction.
    Simple,
}

#[derive(Debug, Clone, Default)]
struct SwaptionCache {
    s_corr: Vec<Real>,
    s_m1: Real,
    w: Real,
    d0: Real,
    dj: Vec<Real>,
    h0: Real,
    hj: Vec<Real>,
    zetaex: Option<Real>,
    u: Real,
    fixed_amounts: Vec<Real>,
    nominal: Real,
}

#[derive(Debug)]
enum LgmParamSource {
    Owned(Box<dyn IrLgm1fParametrization>),
    SharedCam {
        model: Arc<RwLock<CrossAssetModel>>,
        ccy: Size,
    },
}

/// Analytic European swaption engine under 1-factor LGM (`QuantExt::AnalyticLgmSwaptionEngine`).
///
/// Supports both `PricingEngine<Swaption>` and `SwaptionPricer` (for `SwaptionHelper` calibration).
pub struct AnalyticLgmSwaptionEngine {
    parametrization: LgmParamSource,
    discount_curve: Arc<dyn YieldTermStructure>,
    float_spread_mapping: FloatSpreadMapping,
    x0: Real,
    caching: bool,
    lgm_h_constant: bool,
    lgm_alpha_constant: bool,
    zeta_shift: Option<(Time, Real)>,
    cache: Mutex<SwaptionCache>,
}

impl std::fmt::Debug for AnalyticLgmSwaptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyticLgmSwaptionEngine")
            .field("float_spread_mapping", &self.float_spread_mapping)
            .field("x0", &self.x0)
            .field("caching", &self.caching)
            .finish_non_exhaustive()
    }
}

impl AnalyticLgmSwaptionEngine {
    /// Creates an engine directly from an [`IrLgm1fParametrization`].
    pub fn from_parametrization(
        parametrization: Box<dyn IrLgm1fParametrization>,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        float_spread_mapping: FloatSpreadMapping,
        x0: Real,
    ) -> Self {
        let curve = discount_curve.unwrap_or_else(|| Arc::clone(parametrization.term_structure()));
        Self {
            parametrization: LgmParamSource::Owned(parametrization),
            discount_curve: curve,
            float_spread_mapping,
            x0,
            caching: false,
            lgm_h_constant: false,
            lgm_alpha_constant: false,
            zeta_shift: None,
            cache: Mutex::new(SwaptionCache::default()),
        }
    }

    /// Creates an engine for currency index `ccy` inside a [`CrossAssetModel`] snapshot.
    pub fn from_cross_asset_model(
        model: &CrossAssetModel,
        ccy: Size,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        float_spread_mapping: FloatSpreadMapping,
        x0: Real,
    ) -> Result<Self> {
        let p = model.ir_lgm1f(ccy)?.clone_box();
        Ok(Self::from_parametrization(p, discount_curve, float_spread_mapping, x0))
    }

    /// Creates an engine observing live parameter updates on a [`SharedCrossAssetModel`].
    pub fn from_shared_model(
        model: &SharedCrossAssetModel,
        ccy: Size,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        float_spread_mapping: FloatSpreadMapping,
        x0: Real,
    ) -> Result<Self> {
        let curve = if let Some(c) = discount_curve {
            c
        } else {
            let guard = model.inner().read().unwrap_or_else(PoisonError::into_inner);
            Arc::clone(guard.ir_lgm1f(ccy)?.term_structure())
        };
        Ok(Self {
            parametrization: LgmParamSource::SharedCam {
                model: Arc::clone(model.inner()),
                ccy,
            },
            discount_curve: curve,
            float_spread_mapping,
            x0,
            caching: false,
            lgm_h_constant: false,
            lgm_alpha_constant: false,
            zeta_shift: None,
            cache: Mutex::new(SwaptionCache::default()),
        })
    }

    fn with_param<T>(&self, f: impl FnOnce(&dyn IrLgm1fParametrization) -> Result<T>) -> Result<T> {
        match &self.parametrization {
            LgmParamSource::Owned(p) => f(p.as_ref()),
            LgmParamSource::SharedCam { model, ccy } => {
                let guard = model.read().unwrap_or_else(PoisonError::into_inner);
                f(guard.ir_lgm1f(*ccy)?)
            }
        }
    }

    /// Updates the LGM parametrization (when using an owned parametrization).
    pub fn set_parametrization(&mut self, parametrization: Box<dyn IrLgm1fParametrization>) {
        self.parametrization = LgmParamSource::Owned(parametrization);
        self.clear_cache();
    }

    /// Enables caching of curve/H/alpha-independent intermediate values across calibration evaluations.
    pub fn enable_cache(&mut self, lgm_h_constant: bool, lgm_alpha_constant: bool) {
        self.caching = true;
        self.lgm_h_constant = lgm_h_constant;
        self.lgm_alpha_constant = lgm_alpha_constant;
        self.clear_cache();
    }

    /// Clears cached quantities.
    pub fn clear_cache(&self) {
        let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.s_corr.clear();
        guard.hj.clear();
        guard.zetaex = None;
    }

    /// Sets an additive shift on `zeta` up to `t1` (for sensitivity/vega bumps).
    pub fn set_zeta_shift(&mut self, t1: Time, shift: Real) -> Result<()> {
        ql_require!(
            !self.lgm_alpha_constant,
            "cannot set zeta shift when lgm_alpha_constant is true"
        );
        self.zeta_shift = Some((t1, shift));
        Ok(())
    }

    /// Resets any additive `zeta` shift.
    pub fn reset_zeta_shift(&mut self) {
        self.zeta_shift = None;
    }

    fn flat_amount(
        cf: &dyn CashFlow,
        curve: &dyn YieldTermStructure,
    ) -> Result<Real> {
        let cpn = cf
            .as_coupon()
            .ok_or_else(|| rustingale_core::QlError::InvalidArgument("flat_amount expects Coupon".into()))?;
        let d_start = curve.discount(cpn.accrual_start_date(), true)?;
        let d_end = curve.discount(cpn.accrual_end_date(), true)?;
        Ok(cpn.nominal() * (d_start / d_end - 1.0))
    }

    #[expect(clippy::too_many_arguments, clippy::too_many_lines, reason = "core analytic swaption calculation")]
    fn price_legs(
        &self,
        is_payer: bool,
        nominal: Real,
        fixed_schedule_dates: &[Date],
        float_schedule_dates: &[Date],
        fixed_leg: &[Arc<dyn CashFlow>],
        floating_leg: &[Arc<dyn CashFlow>],
        expiry: Date,
    ) -> Result<Real> {
        let reference = self.discount_curve.reference_date();
        let lgm_ref = self.with_param(|p| Ok(p.term_structure().reference_date()))?;
        ql_require!(
            reference >= lgm_ref,
            "curve reference date ({reference}) must not precede LGM reference date ({lgm_ref})"
        );
        let x0 = if reference == lgm_ref { 0.0 } else { self.x0 };

        if expiry <= reference {
            return Ok(0.0);
        }

        let j1 = fixed_schedule_dates.partition_point(|&d| d < expiry);
        ql_require!(j1 < fixed_leg.len(), "fixed leg periods are all before expiry");
        let k1 = float_schedule_dates.partition_point(|&d| d < expiry);
        ql_require!(k1 < floating_leg.len(), "floating leg periods are all before expiry");

        let n_fixed = fixed_leg.len() - j1;
        let mut cache = self.cache.lock().unwrap_or_else(PoisonError::into_inner);

        if !self.caching || cache.s_corr.is_empty() {
            let mut s_corr = vec![0.0; n_fixed];
            let mut s_m1 = 0.0;
            let ratio = ((floating_leg.len() as Real) / (fixed_leg.len() as Real) + 0.5) as Size;
            ql_require!(
                ratio >= 1,
                "floating leg frequency must be >= fixed leg frequency"
            );

            if self.float_spread_mapping == FloatSpreadMapping::Simple {
                let mut annuity = 0.0;
                for cf in &fixed_leg[j1..] {
                    let cpn = cf.as_coupon().ok_or_else(|| {
                        rustingale_core::QlError::InvalidArgument("expected fixed Coupon".into())
                    })?;
                    annuity += nominal
                        * cpn.accrual_period()
                        * self.discount_curve.discount(cf.date(), true)?;
                }
                let mut mismatch = 0.0;
                for cf in &floating_leg[k1..] {
                    let amt = cf.amount(reference)?;
                    let flat = Self::flat_amount(cf.as_ref(), self.discount_curve.as_ref())?;
                    mismatch += (amt - flat) * self.discount_curve.discount(cf.date(), true)?;
                }
                for (idx, cf) in fixed_leg[j1..].iter().enumerate() {
                    let cpn = cf.as_coupon().ok_or_else(|| {
                        rustingale_core::QlError::InvalidArgument("expected fixed Coupon".into())
                    })?;
                    s_corr[idx] = cpn.accrual_period() * nominal * mismatch / annuity;
                }
            }

            let mut k = k1;
            for j in j1..fixed_leg.len() {
                let mut sum1 = 0.0;
                let mut sum2 = 0.0;
                for rr in 0..ratio {
                    if k >= floating_leg.len() {
                        break;
                    }
                    let cf = &floating_leg[k];
                    let fc = cf.as_floating_coupon().ok_or_else(|| {
                        rustingale_core::QlError::InvalidArgument("expected FloatingRateCoupon".into())
                    })?;
                    let (lambda1, lambda2) = match self.float_spread_mapping {
                        FloatSpreadMapping::ProRata => {
                            let l2 = ((rr + 1) as Real) / (ratio as Real);
                            (1.0 - l2, l2)
                        }
                        FloatSpreadMapping::NextCoupon => (0.0, 1.0),
                        FloatSpreadMapping::Simple => (0.0, 0.0),
                    };
                    let df_pay = self.discount_curve.discount(cf.date(), true)?;
                    let correction = if let Ok(amt) = cf.amount(reference) {
                        let flat = Self::flat_amount(cf.as_ref(), self.discount_curve.as_ref())?;
                        (amt - flat) * df_pay
                    } else {
                        nominal * fc.spread() * fc.accrual_period() * df_pay
                    };
                    sum1 += lambda1 * correction;
                    sum2 += lambda2 * correction;
                    k += 1;
                }
                if j > j1 {
                    s_corr[j - j1 - 1] +=
                        sum1 / self.discount_curve.discount(fixed_leg[j - 1].date(), true)?;
                } else {
                    let fc0 = floating_leg[k1].as_floating_coupon().ok_or_else(|| {
                        rustingale_core::QlError::InvalidArgument("expected FloatingRateCoupon".into())
                    })?;
                    s_m1 += sum1 / self.discount_curve.discount(fc0.accrual_start_date(), true)?;
                }
                s_corr[j - j1] += sum2 / self.discount_curve.discount(fixed_leg[j].date(), true)?;
            }

            let opt_type = if is_payer {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let w = match opt_type {
                OptionType::Call => -1.0,
                OptionType::Put => 1.0,
            };
            let fc0 = floating_leg[k1].as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidArgument("expected FloatingRateCoupon".into())
            })?;
            let d0 = self.discount_curve.discount(fc0.accrual_start_date(), true)?;
            let mut dj = Vec::with_capacity(n_fixed);
            let mut fixed_amounts = Vec::with_capacity(n_fixed);
            for cf in &fixed_leg[j1..] {
                dj.push(self.discount_curve.discount(cf.date(), true)?);
                fixed_amounts.push(cf.amount(reference)?);
            }

            cache.s_corr = s_corr;
            cache.s_m1 = s_m1;
            cache.w = w;
            cache.d0 = d0;
            cache.dj = dj;
            cache.fixed_amounts = fixed_amounts;
            cache.nominal = nominal;
        }

        if !self.caching || !self.lgm_h_constant || cache.hj.is_empty() {
            let fc0 = floating_leg[k1].as_floating_coupon().ok_or_else(|| {
                rustingale_core::QlError::InvalidArgument("expected FloatingRateCoupon".into())
            })?;
            let fc0_start = fc0.accrual_start_date();
            let (u, h0, hj) = self.with_param(|p| {
                let u = if p.h_prime(0.0) > 0.0 { 1.0 } else { -1.0 };
                let lgm_ts = p.term_structure();
                let h0 = p.h(lgm_ts.time_from_reference(fc0_start));
                let mut hj = Vec::with_capacity(n_fixed);
                for cf in &fixed_leg[j1..] {
                    hj.push(p.h(lgm_ts.time_from_reference(cf.date())));
                }
                Ok((u, h0, hj))
            })?;
            cache.u = u;
            cache.h0 = h0;
            cache.hj = hj;
        }

        if !self.caching || !self.lgm_alpha_constant || cache.zetaex.is_none() {
            let shift_add = self.zeta_shift.map_or(0.0, |(t1, s)| s * t1);
            let zetaex = self.with_param(|p| {
                let lgm_ts = p.term_structure();
                Ok(p.zeta(lgm_ts.time_from_reference(expiry))
                    - p.zeta(lgm_ts.time_from_reference(reference))
                    + shift_add)
            })?;
            cache.zetaex = Some(zetaex);
        }

        let zetaex = cache.zetaex.unwrap_or(0.0);
        let h0 = cache.h0;
        let d0 = cache.d0;
        let s_m1 = cache.s_m1;
        let w = cache.w;
        let u = cache.u;

        let y_star_fn = |y: Real| -> Real {
            let mut sum = 0.0;
            for idx in 0..n_fixed {
                let dh = cache.hj[idx] - h0;
                sum += (cache.fixed_amounts[idx] - cache.s_corr[idx])
                    * cache.dj[idx]
                    * (-dh * y - 0.5 * dh * dh * zetaex).exp();
            }
            sum -= s_m1 * d0;
            let dh_last = cache.hj[n_fixed - 1] - h0;
            sum += cache.dj[n_fixed - 1]
                * nominal
                * (-dh_last * y - 0.5 * dh_last * dh_last * zetaex).exp();
            sum -= d0 * nominal;
            sum
        };

        let y_star = solve_y_star(&y_star_fn)?;

        let cnd = CumulativeNormalDistribution::standard();
        let sqrt_zetaex = zetaex.max(0.0).sqrt();
        let mut sum = 0.0;
        for idx in 0..n_fixed {
            let dh = cache.hj[idx] - h0;
            let arg = u * w * ((y_star + x0) + dh * zetaex) / sqrt_zetaex;
            sum += w
                * (cache.fixed_amounts[idx] - cache.s_corr[idx])
                * cache.dj[idx]
                * cnd.value(arg);
        }
        sum += -w * s_m1 * d0 * cnd.value(u * w * (y_star + x0) / sqrt_zetaex);
        let dh_last = cache.hj[n_fixed - 1] - h0;
        sum += w
            * (nominal
                * cache.dj[n_fixed - 1]
                * cnd.value(u * w * ((y_star + x0) + dh_last * zetaex) / sqrt_zetaex)
                - nominal * d0 * cnd.value(u * w * (y_star + x0) / sqrt_zetaex));

        if reference > lgm_ref {
            let (ht, zetat) = self.with_param(|p| {
                let t_ref = p.term_structure().time_from_reference(reference);
                Ok((p.h(t_ref), p.zeta(t_ref)))
            })?;
            sum *= (1.0 / self.discount_curve.discount(reference, true)?)
                * (ht * x0 + 0.5 * ht * ht * zetat).exp();
        }

        Ok(sum)
    }
}

fn solve_y_star<F: Fn(Real) -> Real>(f: &F) -> Result<Real> {
    let brent = Brent::default();
    if let Ok(r) = Solver1D::solve_with_step(&brent, f, 1.0e-6, 0.0, 0.01) {
        return Ok(r);
    }
    let bis = Bisection::default();
    if let Ok(start) = Solver1D::solve_with_step(&bis, f, 1.0e-2, -3.0, 3.0)
        && let Ok(r) = Solver1D::solve_with_step(&brent, f, 1.0e-6, start, 0.01)
    {
        return Ok(r);
    }
    let start2 = Solver1D::solve_with_step(&bis, f, 1.0e-2, -10.0, 10.0)?;
    Solver1D::solve_with_step(&brent, f, 1.0e-6, start2, 0.01)
}

impl PricingEngine<Swaption> for AnalyticLgmSwaptionEngine {
    type Results = OptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<OptionResults> {
        ql_require!(
            swaption.settlement_type() == SettlementType::Physical,
            "cash-settled swaptions are not supported by AnalyticLgmSwaptionEngine"
        );
        let underlying = swaption.underlying();
        let is_payer = underlying.swap_type() == SwapType::Payer;
        let nominal = underlying.nominal()?;
        let fixed_sched = underlying.fixed_schedule().dates();
        let float_sched = underlying.floating_schedule().dates();
        let fixed_leg = underlying.fixed_leg();
        let float_leg = underlying.floating_leg();
        let expiry = swaption.exercise().last_date()?;

        let val = self.price_legs(
            is_payer,
            nominal,
            fixed_sched,
            float_sched,
            fixed_leg,
            float_leg,
            expiry,
        )?;
        Ok(OptionResults {
            value: val,
            ..OptionResults::default()
        })
    }
}

impl SwaptionPricer for AnalyticLgmSwaptionEngine {
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        let is_payer = args.swap_type == CalibSwapType::Payer;
        let mut fixed_sched = args.fixed_reset_dates.clone();
        if let Some(&last) = args.fixed_pay_dates.last() {
            fixed_sched.push(last);
        }
        let mut float_sched = args.floating_reset_dates.clone();
        if let Some(&last) = args.floating_pay_dates.last() {
            float_sched.push(last);
        }
        self.price_legs(
            is_payer,
            args.nominal,
            &fixed_sched,
            &float_sched,
            &args.fixed_leg,
            &args.floating_leg,
            args.exercise_date,
        )
    }
}
