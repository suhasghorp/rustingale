//! Analytic cross-currency LGM FX option engine (`QuantExt::AnalyticCcLgmFxOptionEngine`).
//!
//! Uses explicit dates from the model's domestic/foreign term structures with zero global state.

use crate::models::cross_asset_model::{AssetType, CrossAssetModel, SharedCrossAssetModel};
use rustingale_core::{QL_EPSILON, Real, Result, Size, StrikedPayoff, Time, close_enough, ql_require};
use rustingale_engines::BlackCalculator;
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_time::ExerciseType;
use std::sync::{Arc, Mutex, PoisonError, RwLock};

#[derive(Debug, Default)]
struct FxIntegralCache {
    dirty: bool,
    cached_integrals: Real,
    cached_t0: Time,
    cached_t: Time,
}

/// Analytic European FX option engine under cross-currency LGM + Black-Scholes FX
/// (`QuantExt::AnalyticCcLgmFxOptionEngine`).
#[derive(Debug)]
pub struct AnalyticCcLgmFxOptionEngine {
    model: Arc<RwLock<CrossAssetModel>>,
    foreign_currency: Size,
    cache_enabled: bool,
    cache: Mutex<FxIntegralCache>,
    sigma_shift: Option<(Time, Time, Real)>,
}

impl AnalyticCcLgmFxOptionEngine {
    /// Creates an FX option engine for foreign currency index `foreign_currency`
    /// (`0` = first foreign currency, corresponding to IR component `1`).
    pub fn new(model: &Arc<CrossAssetModel>, foreign_currency: Size) -> Self {
        Self::from_shared(&SharedCrossAssetModel::from_model((**model).clone()), foreign_currency)
    }

    /// Creates an FX option engine observing live parameter updates on a [`SharedCrossAssetModel`].
    pub fn from_shared(model: &SharedCrossAssetModel, foreign_currency: Size) -> Self {
        Self {
            model: Arc::clone(model.inner()),
            foreign_currency,
            cache_enabled: false,
            cache: Mutex::new(FxIntegralCache {
                dirty: true,
                ..FxIntegralCache::default()
            }),
            sigma_shift: None,
        }
    }

    /// Updates the underlying [`CrossAssetModel`] and invalidates the IR integral cache if requested.
    pub fn set_model(&mut self, model: &Arc<CrossAssetModel>, invalidate_cache: bool) {
        self.model = Arc::new(RwLock::new((**model).clone()));
        if invalidate_cache {
            self.cache.lock().unwrap_or_else(PoisonError::into_inner).dirty = true;
        }
    }

    /// Enables or disables caching of the IR-only integrals between `t0` and `t`.
    pub fn set_cache(&mut self, enable: bool) {
        self.cache_enabled = enable;
        self.cache.lock().unwrap_or_else(PoisonError::into_inner).dirty = true;
    }

    /// Sets an additive volatility shift on `[t0, t1]` (for vega sensitivities).
    pub fn set_sigma_shift(&mut self, t0: Time, t1: Time, shift: Real) {
        self.sigma_shift = Some((t0, t1, shift));
    }

    /// Clears any additive volatility shift.
    pub fn reset_sigma_shift(&mut self) {
        self.sigma_shift = None;
    }

    /// Prices an FX option over `[t0, t]` given `payoff`, `domestic_discount`, and `fx_forward`.
    #[expect(clippy::too_many_lines, reason = "analytic cross-currency LGM FX option variance integral")]
    pub fn value(
        &self,
        t0: Time,
        t: Time,
        payoff: &StrikedPayoff,
        domestic_discount: Real,
        fx_forward: Real,
    ) -> Result<Real> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let lgm0 = model.ir_lgm1f(0)?;
        let lgmi1 = model.ir_lgm1f(self.foreign_currency + 1)?;
        let h0 = lgm0.h(t);
        let hi1 = lgmi1.h(t);

        let rzz_0i1 = model.correlation(
            AssetType::Ir,
            0,
            AssetType::Ir,
            self.foreign_currency + 1,
            0,
            0,
        )?;
        let rzx_0i = model.correlation(
            AssetType::Ir,
            0,
            AssetType::Fx,
            self.foreign_currency,
            0,
            0,
        )?;
        let rzx_i1i = model.correlation(
            AssetType::Ir,
            self.foreign_currency + 1,
            AssetType::Fx,
            self.foreign_currency,
            0,
            0,
        )?;

        let cached_ir = {
            let mut c = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
            if c.dirty
                || !self.cache_enabled
                || !(close_enough(c.cached_t0, t0) && close_enough(c.cached_t, t))
            {
                let ir_int = model.integrator().integrate(
                    &|s: Time| {
                        let a0 = lgm0.alpha(s);
                        let ai1 = lgmi1.alpha(s);
                        let h0t = lgm0.h(s);
                        let hi1t = lgmi1.h(s);
                        -2.0 * h0 * h0t * a0 * a0
                            + h0t * h0t * a0 * a0
                            - 2.0 * hi1 * hi1t * ai1 * ai1
                            + hi1t * hi1t * ai1 * ai1
                            - 2.0
                                * (h0 * hi1 * a0 * ai1 * rzz_0i1
                                    - h0 * hi1t * ai1 * a0 * rzz_0i1
                                    - hi1 * h0t * a0 * ai1 * rzz_0i1
                                    + h0t * hi1t * a0 * ai1 * rzz_0i1)
                    },
                    t0,
                    t,
                )?;
                let val = h0 * h0 * (lgm0.zeta(t) - lgm0.zeta(t0))
                    + hi1 * hi1 * (lgmi1.zeta(t) - lgmi1.zeta(t0))
                    + ir_int;
                c.cached_integrals = val;
                c.dirty = false;
                c.cached_t0 = t0;
                c.cached_t = t;
                val
            } else {
                c.cached_integrals
            }
        };

        let fxi = model.fx_bs(self.foreign_currency)?;
        let fx_ir_int = model.integrator().integrate(
            &|s: Time| {
                let a0 = lgm0.alpha(s);
                let ai1 = lgmi1.alpha(s);
                let mut si = fxi.sigma(s);
                if let Some((st0, st1, sh)) = self.sigma_shift
                    && s >= st0
                    && s <= st1
                {
                    si += sh;
                }
                let h0t = lgm0.h(s);
                let hi1t = lgmi1.h(s);
                2.0 * (h0 * a0 * si * rzx_0i - h0t * a0 * si * rzx_0i)
                    - 2.0 * (hi1 * ai1 * si * rzx_i1i - hi1t * ai1 * si * rzx_i1i)
            },
            t0,
            t,
        )?;

        let mut variance = cached_ir + (fxi.variance(t) - fxi.variance(t0)) + fx_ir_int;

        if let Some((st0, st1, sh)) = self.sigma_shift {
            let lb = t0.max(st0);
            let ub = t.min(st1);
            if lb + 42.0 * QL_EPSILON < ub {
                variance += model.integrator().integrate(
                    &|s: Time| 2.0 * fxi.sigma(s) * sh + sh * sh,
                    lb,
                    ub,
                )?;
            }
        }

        let calc = BlackCalculator::with_payoff(
            payoff,
            fx_forward,
            variance.max(0.0).sqrt(),
            domestic_discount,
        )?;
        Ok(calc.value())
    }
}

impl PricingEngine<VanillaOption> for AnalyticCcLgmFxOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "only European options are allowed in AnalyticCcLgmFxOptionEngine"
        );
        let expiry = option.exercise().last_date()?;
        let (t, domestic_discount, fx_forward) = {
            let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
            let t = model
                .ir_lgm1f(0)?
                .term_structure()
                .time_from_reference(expiry);
            if t <= 0.0 {
                return Ok(OptionResults {
                    value: 0.0,
                    ..OptionResults::default()
                });
            }
            let foreign_discount = model
                .ir_lgm1f(self.foreign_currency + 1)?
                .term_structure()
                .discount(expiry, true)?;
            let domestic_discount = model
                .ir_lgm1f(0)?
                .term_structure()
                .discount(expiry, true)?;
            let spot = model
                .fx_bs(self.foreign_currency)?
                .fx_spot_today()
                .value()?;
            (t, domestic_discount, spot * foreign_discount / domestic_discount)
        };
        let val = self.value(0.0, t, option.payoff(), domestic_discount, fx_forward)?;
        Ok(OptionResults {
            value: val,
            ..OptionResults::default()
        })
    }
}
