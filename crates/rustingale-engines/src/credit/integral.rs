//! Integral CDS engine (`ql/pricingengines/credit/integralcdsengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::{Real, Result, ql_require};
use rustingale_instruments::{
    CreditDefaultSwap, CreditDefaultSwapResults, Instrument, PricingEngine,
};
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Period};

use super::{Legs, finish};

/// Prices a credit default swap by integrating the default payments over
/// each premium period in steps of a given length
/// (`QuantLib::IntegralCdsEngine`).
///
/// Past flows, the evaluation date and expiry are treated as by
/// [`MidPointCdsEngine`](super::MidPointCdsEngine).
#[derive(Clone)]
pub struct IntegralCdsEngine {
    integration_step: Period,
    probability: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    include_settlement_date_flows: Option<bool>,
}

impl std::fmt::Debug for IntegralCdsEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegralCdsEngine")
            .field("integration_step", &self.integration_step)
            .field("recovery_rate", &self.recovery_rate)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl IntegralCdsEngine {
    /// Engine integrating in steps of `step` on the default `probability`,
    /// `recovery_rate` and `discount_curve`, as of `evaluation_date`.
    pub const fn new(
        step: Period,
        probability: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            integration_step: step,
            probability,
            recovery_rate,
            discount_curve,
            evaluation_date,
            include_settlement_date_flows: None,
        }
    }

    /// Whether flows on the discount curve's reference date are included.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = Some(include);
        self
    }
}

impl PricingEngine<CreditDefaultSwap> for IntegralCdsEngine {
    type Results = CreditDefaultSwapResults;

    fn calculate(&self, swap: &CreditDefaultSwap) -> Result<CreditDefaultSwapResults> {
        ql_require!(self.integration_step.length() != 0, "null period set");
        if swap.is_expired(self.evaluation_date)? {
            return Ok(CreditDefaultSwapResults::expired());
        }
        let today = self.evaluation_date;
        let discount = self.discount_curve.as_ref();
        let probability = self.probability.as_ref();
        let settlement = discount.reference_date();
        let include = self.include_settlement_date_flows;

        let upfront_flow = swap.upfront_payment();
        let (mut upfront_pv01, mut upfront) = (0.0, 0.0);
        if !upfront_flow.has_occurred(settlement, include, None) {
            upfront_pv01 = discount.discount(upfront_flow.date(), false)?;
            upfront = upfront_pv01 * upfront_flow.amount(today)?;
        }

        let mut accrual_rebate = 0.0;
        if let Some(rebate) = swap.accrual_rebate()
            && !rebate.has_occurred(settlement, include, None)
        {
            accrual_rebate = discount.discount(rebate.date(), false)? * rebate.amount(today)?;
        }

        let (mut coupon_leg, mut default_leg) = (0.0, 0.0);
        for (i, coupon) in swap.coupons().iter().enumerate() {
            if coupon.has_occurred(settlement, include, None) {
                continue;
            }
            let payment_date = coupon.date();
            let start_date = if i == 0 {
                swap.protection_start_date()
            } else {
                coupon.accrual_start_date()
            };
            let end_date = coupon.accrual_end_date();
            let effective_start = if start_date <= today && today <= end_date {
                today
            } else {
                start_date
            };
            let amount = coupon.amount(today)?;

            // the premium on survival
            let survival = probability.survival_probability(payment_date, false)?;
            coupon_leg += survival * amount * discount.discount(payment_date, false)?;

            // the claim and possibly the accrual on default
            let step = self.integration_step;
            let mut d0 = effective_start;
            let mut d1 = (d0 + step).min(end_date);
            let mut p0 = probability.default_probability(d0, false)?;
            let end_discount = discount.discount(payment_date, false)?;
            loop {
                let b = if swap.pays_at_default_time() {
                    discount.discount(d1, false)?
                } else {
                    end_discount
                };
                let p1 = probability.default_probability(d1, false)?;
                let dp = p1 - p0;
                if swap.settles_accrual() {
                    coupon_leg += if swap.pays_at_default_time() {
                        coupon.accrued_amount(d1, today)? * b * dp
                    } else {
                        amount * b * dp
                    };
                }
                let claim = swap
                    .claim()
                    .amount(d1, swap.notional(), self.recovery_rate)?;
                default_leg += claim * b * dp;

                p0 = p1;
                d0 = d1;
                d1 = (d0 + step).min(end_date);
                if d0 >= end_date {
                    break;
                }
            }
        }

        Ok(finish(
            swap,
            Legs {
                default_leg,
                coupon_leg,
                upfront,
                accrual_rebate,
            },
            (upfront_pv01 > 0.0).then(|| upfront_pv01 * swap.notional()),
        ))
    }
}
