//! Analytic cross-asset LGM equity option engine
//! (`QuantExt::AnalyticXAssetLgmEquityOptionEngine`).

use crate::models::cross_asset_model::{AssetType, CrossAssetModel, SharedCrossAssetModel};
use rustingale_core::{Real, Result, Size, StrikedPayoff, Time, ql_require};
use rustingale_engines::BlackCalculator;
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_time::ExerciseType;
use std::sync::{Arc, PoisonError, RwLock};

/// Analytic European equity option engine under cross-asset LGM + Black-Scholes equity
/// (`QuantExt::AnalyticXAssetLgmEquityOptionEngine`).
#[derive(Debug)]
pub struct AnalyticXAssetLgmEquityOptionEngine {
    model: Arc<RwLock<CrossAssetModel>>,
    eq_idx: Size,
    ccy_idx: Size,
}

impl AnalyticXAssetLgmEquityOptionEngine {
    /// Creates an equity option engine for equity component `eq_idx` and IR currency index `ccy_idx`.
    pub fn new(model: &Arc<CrossAssetModel>, eq_idx: Size, ccy_idx: Size) -> Self {
        Self::from_shared(
            &SharedCrossAssetModel::from_model((**model).clone()),
            eq_idx,
            ccy_idx,
        )
    }

    /// Creates an equity option engine observing live parameter updates on a [`SharedCrossAssetModel`].
    pub fn from_shared(model: &SharedCrossAssetModel, eq_idx: Size, ccy_idx: Size) -> Self {
        Self {
            model: Arc::clone(model.inner()),
            eq_idx,
            ccy_idx,
        }
    }

    /// Prices a European equity option analytically over `[t0, t]` given `payoff`,
    /// `domestic_discount`, and `eq_forward`.
    pub fn value(
        &self,
        t0: Time,
        t: Time,
        payoff: &StrikedPayoff,
        domestic_discount: Real,
        eq_forward: Real,
    ) -> Result<Real> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let lgm_i = model.ir_lgm1f(self.ccy_idx)?;
        let eq_k = model.eq_bs(self.eq_idx)?;
        let hi_t = lgm_i.h(t);
        let rzs_ik = model.correlation(AssetType::Ir, self.ccy_idx, AssetType::Eq, self.eq_idx, 0, 0)?;

        let mut variance = (eq_k.variance(t) - eq_k.variance(t0))
            + hi_t * hi_t * (lgm_i.zeta(t) - lgm_i.zeta(t0));

        variance += model.integrator().integrate(
            &|s: Time| {
                let hi = lgm_i.h(s);
                let ai = lgm_i.alpha(s);
                let sk = eq_k.sigma(s);
                -2.0 * hi_t * hi * ai * ai
                    + hi * hi * ai * ai
                    + 2.0 * hi_t * rzs_ik * sk * ai
                    - 2.0 * hi * rzs_ik * sk * ai
            },
            t0,
            t,
        )?;

        let stdev = variance.max(0.0).sqrt();
        let calc = BlackCalculator::with_payoff(payoff, eq_forward, stdev, domestic_discount)?;
        Ok(calc.value())
    }
}

impl PricingEngine<VanillaOption> for AnalyticXAssetLgmEquityOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "only European options are allowed in AnalyticXAssetLgmEquityOptionEngine"
        );
        let expiry = option.exercise().last_date()?;
        let (t, cashflows_discount, eq_forward) = {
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
            let eq = model.eq_bs(self.eq_idx)?;
            let div_discount = eq.equity_div_yield_curve_today().discount(expiry, true)?;
            let eq_ir_discount = eq.equity_ir_curve_today().discount(expiry, true)?;
            let cashflows_discount = model
                .ir_lgm1f(self.ccy_idx)?
                .term_structure()
                .discount(expiry, true)?;
            let eq_forward = eq.eq_spot_today().value()? * div_discount / eq_ir_discount;
            (t, cashflows_discount, eq_forward)
        };
        let val = self.value(0.0, t, option.payoff(), cashflows_discount, eq_forward)?;
        Ok(OptionResults {
            value: val,
            ..OptionResults::default()
        })
    }
}
