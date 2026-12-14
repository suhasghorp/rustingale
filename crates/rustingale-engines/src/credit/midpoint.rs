//! Mid-point CDS engine (`ql/pricingengines/credit/midpointcdsengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::{Real, Result};
use rustingale_instruments::{
    CreditDefaultSwap, CreditDefaultSwapResults, Instrument, PricingEngine,
};
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

use super::{Legs, finish};

/// Prices a credit default swap assuming defaults in the middle of each
/// premium period (`QuantLib::MidPointCdsEngine`).
///
/// Flows on or before the discount curve's reference date are past unless
/// [`with_include_settlement_date_flows`](Self::with_include_settlement_date_flows)
/// says otherwise; the evaluation date starts the protection of the period
/// it falls in. A swap whose coupons have all been paid is expired: its
/// results are all zero.
#[derive(Clone)]
pub struct MidPointCdsEngine {
    probability: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
}

impl std::fmt::Debug for MidPointCdsEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MidPointCdsEngine")
            .field("recovery_rate", &self.recovery_rate)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl MidPointCdsEngine {
    /// Engine on the default `probability`, `recovery_rate` and
    /// `discount_curve`, as of `evaluation_date`.
    pub const fn new(
        probability: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            probability,
            recovery_rate,
            discount_curve,
            evaluation_date,
            include_settlement_date_flows: None,
            include_todays_cash_flows: None,
        }
    }

    /// Whether flows on the discount curve's reference date are included.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = Some(include);
        self
    }

    /// Whether flows on the evaluation date are included, whatever
    /// [`Self::with_include_settlement_date_flows`] says (C++'s global
    /// `includeTodaysCashFlows` setting).
    #[must_use]
    pub const fn with_include_todays_cash_flows(mut self, include: bool) -> Self {
        self.include_todays_cash_flows = Some(include);
        self
    }
}

impl PricingEngine<CreditDefaultSwap> for MidPointCdsEngine {
    type Results = CreditDefaultSwapResults;

    fn calculate(&self, swap: &CreditDefaultSwap) -> Result<CreditDefaultSwapResults> {
        if swap.is_expired(self.evaluation_date)? {
            return Ok(CreditDefaultSwapResults::expired());
        }
        let today = self.evaluation_date;
        let discount = self.discount_curve.as_ref();
        let probability = self.probability.as_ref();
        let settlement = discount.reference_date();
        let include = self.include_settlement_date_flows;
        let todays = self.include_todays_cash_flows;

        // upfront
        let upfront_flow = swap.upfront_payment();
        let (mut upfront_pv01, mut upfront) = (0.0, 0.0);
        if !upfront_flow.has_occurred_on(settlement, today, include, todays) {
            upfront_pv01 = discount.discount(upfront_flow.date(), false)?;
            upfront = upfront_pv01 * upfront_flow.amount(today)?;
        }

        // accrual rebate
        let mut accrual_rebate = 0.0;
        if let Some(rebate) = swap.accrual_rebate()
            && !rebate.has_occurred_on(settlement, today, include, todays)
        {
            accrual_rebate = discount.discount(rebate.date(), false)? * rebate.amount(today)?;
        }

        let (mut coupon_leg, mut default_leg) = (0.0, 0.0);
        for (i, coupon) in swap.coupons().iter().enumerate() {
            if coupon.has_occurred_on(settlement, today, include, todays) {
                continue;
            }
            let payment_date = coupon.date();
            // the protection start is the only point where it might differ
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
            let default_date = effective_start + (end_date - effective_start) / 2;

            let survival = probability.survival_probability(payment_date, false)?;
            let default_probability =
                probability.default_probability_range(effective_start, end_date, false)?;
            let amount = coupon.amount(today)?;
            let payment_discount = discount.discount(payment_date, false)?;

            // the premium on survival...
            coupon_leg += survival * amount * payment_discount;
            // ...and the accrual on default
            if swap.settles_accrual() {
                if swap.pays_at_default_time() {
                    coupon_leg += default_probability
                        * coupon.accrued_amount(default_date, today)?
                        * discount.discount(default_date, false)?;
                } else {
                    coupon_leg += default_probability * amount * payment_discount;
                }
            }

            // the claim on default
            let claim = swap
                .claim()
                .amount(default_date, swap.notional(), self.recovery_rate)?;
            default_leg += if swap.pays_at_default_time() {
                default_probability * claim * discount.discount(default_date, false)?
            } else {
                default_probability * claim * payment_discount
            };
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
