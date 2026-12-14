//! ISDA standard CDS engine (`ql/pricingengines/credit/isdacdsengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::{Real, Result, ql_require};
use rustingale_instruments::{
    CreditDefaultSwap, CreditDefaultSwapResults, FaceValueClaim, Instrument, PricingEngine,
};
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

use super::{Legs, finish};

/// How the engine treats small forward-plus-hazard rates
/// (`IsdaCdsEngine::NumericalFix`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum NumericalFix {
    /// No fix: a tiny constant keeps the divisions finite.
    None,
    /// A Taylor expansion where the sum is below 1e-4, as in the ISDA code.
    #[default]
    Taylor,
}

/// The accrual on default (`IsdaCdsEngine::AccrualBias`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum AccrualBias {
    /// Half a day added to the accrual, as in the ISDA code.
    #[default]
    HalfDayBias,
    /// No bias.
    NoBias,
}

/// The rates within a coupon period (`IsdaCdsEngine::ForwardsInCouponPeriod`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ForwardsInCouponPeriod {
    /// Flat over the period, as in the ISDA code before 1.8.2.
    Flat,
    /// Piecewise between the curves' nodes.
    #[default]
    Piecewise,
}

/// Prices a credit default swap as the ISDA standard model does
/// (`QuantLib::IsdaCdsEngine`; "ISDA CDS Standard Model Proposed Numerical
/// Fix", Markit, 2013, and O. Brockhaus' and D. Lang's notes).
///
/// The curves must be on Actual/365 (Fixed), start on the evaluation date
/// and be flat in the forward rate and the hazard rate between their nodes
/// (see [`YieldTermStructure::flat_forward_nodes`] and
/// [`DefaultProbabilityTermStructure::flat_hazard_nodes`]); the swap must
/// pay the accrual and the face-value claim at default, and accrue on
/// Act/365 (Fixed) or Act/360. Defaults: Taylor, half-day bias, piecewise
/// forwards (C++'s defaults).
#[derive(Clone)]
pub struct IsdaCdsEngine {
    probability: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    include_settlement_date_flows: Option<bool>,
    include_todays_cash_flows: Option<bool>,
    numerical_fix: NumericalFix,
    accrual_bias: AccrualBias,
    forwards_in_coupon_period: ForwardsInCouponPeriod,
}

impl std::fmt::Debug for IsdaCdsEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IsdaCdsEngine")
            .field("recovery_rate", &self.recovery_rate)
            .field("evaluation_date", &self.evaluation_date)
            .field("numerical_fix", &self.numerical_fix)
            .field("accrual_bias", &self.accrual_bias)
            .field("forwards_in_coupon_period", &self.forwards_in_coupon_period)
            .finish_non_exhaustive()
    }
}

impl IsdaCdsEngine {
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
            numerical_fix: NumericalFix::Taylor,
            accrual_bias: AccrualBias::HalfDayBias,
            forwards_in_coupon_period: ForwardsInCouponPeriod::Piecewise,
        }
    }

    /// Whether flows on the reference date are included.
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

    /// The numerical fix.
    #[must_use]
    pub const fn with_numerical_fix(mut self, fix: NumericalFix) -> Self {
        self.numerical_fix = fix;
        self
    }

    /// The accrual bias.
    #[must_use]
    pub const fn with_accrual_bias(mut self, bias: AccrualBias) -> Self {
        self.accrual_bias = bias;
        self
    }

    /// The rates within coupon periods.
    #[must_use]
    pub const fn with_forwards_in_coupon_period(
        mut self,
        forwards: ForwardsInCouponPeriod,
    ) -> Self {
        self.forwards_in_coupon_period = forwards;
        self
    }

    /// The curves' nodes, merged (C++'s `set_union`).
    fn nodes(&self) -> Result<Vec<Date>> {
        let y_dates = self.discount_curve.flat_forward_nodes().ok_or_else(|| {
            rustingale_core::QlError::InvalidArgument(
                "Yield curve must be flat forward interpolated".into(),
            )
        })?;
        let c_dates = self.probability.flat_hazard_nodes().ok_or_else(|| {
            rustingale_core::QlError::InvalidArgument(
                "Credit curve must be flat forward interpolated".into(),
            )
        })?;
        let mut nodes: Vec<Date> = y_dates.into_iter().chain(c_dates).collect();
        nodes.sort_unstable();
        nodes.dedup();
        Ok(nodes)
    }
}

/// `a * (1 - x/2 + x^2/6 - x^3/24 + x^4/120)`, the protection leg's Taylor
/// expansion.
fn taylor_protection(fhphh: Real) -> Real {
    let q = fhphh * fhphh;
    1.0 - 0.5 * fhphh + 1.0 / 6.0 * q - 1.0 / 24.0 * q * fhphh + 1.0 / 120.0 * q * q
}

impl PricingEngine<CreditDefaultSwap> for IsdaCdsEngine {
    type Results = CreditDefaultSwapResults;

    #[expect(clippy::too_many_lines, reason = "C++'s calculate, step by step")]
    fn calculate(&self, swap: &CreditDefaultSwap) -> Result<CreditDefaultSwapResults> {
        let eval_date = self.evaluation_date;
        if swap.is_expired(eval_date)? {
            return Ok(CreditDefaultSwapResults::expired());
        }
        let discount = self.discount_curve.as_ref();
        let probability = self.probability.as_ref();
        let a365 = "Actual/365 (Fixed)";
        let (discount_dc, probability_dc) = (
            discount.day_counter().name(),
            probability.day_counter().name(),
        );
        ql_require!(
            discount_dc == a365,
            "yield term structure day counter ({discount_dc}) should be Act/365(Fixed)"
        );
        ql_require!(
            probability_dc == a365,
            "probability term structure day counter ({probability_dc}) should be Act/365(Fixed)"
        );
        ql_require!(
            discount.reference_date() == eval_date,
            "yield term structure reference date ({}) should be evaluation date ({eval_date})",
            discount.reference_date()
        );
        ql_require!(
            probability.reference_date() == eval_date,
            "probability term structure reference date ({}) should be evaluation date ({eval_date})",
            probability.reference_date()
        );
        ql_require!(
            swap.settles_accrual(),
            "ISDA engine not compatible with non accrual paying CDS"
        );
        ql_require!(
            swap.pays_at_default_time(),
            "ISDA engine not compatible with end period payment"
        );
        ql_require!(
            swap.claim().as_any().is::<FaceValueClaim>(),
            "ISDA engine not compatible with non face value claim"
        );

        let maturity = swap.maturity();
        let protection_start = swap.protection_start_date().max(eval_date + 1);
        let mut nodes = self.nodes()?;
        if nodes.is_empty() {
            nodes.push(maturity);
        }
        let taylor = self.numerical_fix == NumericalFix::Taylor;
        let n_fix = if taylor { 0.0 } else { 1e-50 };

        // the protection leg
        let mut protection = 0.0;
        let d0 = protection_start - 1;
        let mut p0 = discount.discount(d0, false)?;
        let mut q0 = probability.survival_probability(d0, false)?;
        for &node in nodes.iter().filter(|&&d| d > protection_start) {
            let d1 = node.min(maturity);
            let p1 = discount.discount(d1, false)?;
            let q1 = probability.survival_probability(d1, false)?;
            let fhat = p0.ln() - p1.ln();
            let hhat = q0.ln() - q1.ln();
            let fhphh = fhat + hhat;
            protection += if fhphh < 1e-4 && taylor {
                p0 * q0 * hhat * taylor_protection(fhphh)
            } else {
                hhat / (fhphh + n_fix) * (p0 * q0 - p1 * q1)
            };
            p0 = p1;
            q0 = q1;
            if node > maturity {
                break;
            }
        }
        // a face-value claim, whatever the default date (C++ passes none)
        let default_leg = protection
            * swap
                .claim()
                .amount(maturity, swap.notional(), self.recovery_rate)?;

        // the premium leg
        let include = self.include_settlement_date_flows;
        let (mut premium, mut default_accrual) = (0.0, 0.0);
        for coupon in swap.coupons() {
            let dc = coupon.day_counter().name();
            ql_require!(
                dc == a365 || dc == "Actual/360" || dc == "Actual/360 (inc)",
                "ISDA engine requires a coupon day counter Act/365Fixed or Act/360 ({dc})"
            );
            let payment = coupon.date();
            // the premium
            if !coupon.has_occurred(protection_start, include, None) {
                premium += coupon.amount(eval_date)?
                    * discount.discount(payment, false)?
                    * probability.survival_probability(payment - 1, false)?;
            }

            // the accrual on default
            if coupon.accrual_end_date() > protection_start {
                let start = coupon.accrual_start_date().max(protection_start) - 1;
                let end = payment - 1;
                let bias = if self.accrual_bias == AccrualBias::HalfDayBias {
                    1.0 / 730.0
                } else {
                    0.0
                };
                let t_start = discount.time_from_reference(coupon.accrual_start_date() - 1) - bias;
                let mut local_nodes = vec![start];
                if self.forwards_in_coupon_period == ForwardsInCouponPeriod::Piecewise {
                    local_nodes.extend(nodes.iter().copied().filter(|&d| d > start && d < end));
                }
                local_nodes.push(end);

                let mut accrual = 0.0;
                let mut t0 = discount.time_from_reference(local_nodes[0]);
                let mut p0 = discount.discount(local_nodes[0], false)?;
                let mut q0 = probability.survival_probability(local_nodes[0], false)?;
                for &node in &local_nodes[1..] {
                    let t1 = discount.time_from_reference(node);
                    let p1 = discount.discount(node, false)?;
                    let q1 = probability.survival_probability(node, false)?;
                    let fhat = p0.ln() - p1.ln();
                    let hhat = q0.ln() - q1.ln();
                    let fhphh = fhat + hhat;
                    accrual += if fhphh < 1e-4 && taylor {
                        let q = fhphh * fhphh;
                        hhat * p0
                            * q0
                            * ((t0 - t_start)
                                * (1.0 - 0.5 * fhphh + 1.0 / 6.0 * q - 1.0 / 24.0 * q * fhphh)
                                + (t1 - t0)
                                    * (0.5 - 1.0 / 3.0 * fhphh + 1.0 / 8.0 * q
                                        - 1.0 / 30.0 * q * fhphh))
                    } else {
                        (hhat / (fhphh + n_fix))
                            * ((t1 - t0) * ((p0 * q0 - p1 * q1) / (fhphh + n_fix) - p1 * q1)
                                + (t0 - t_start) * (p0 * q0 - p1 * q1))
                    };
                    t0 = t1;
                    p0 = p1;
                    q0 = q1;
                }
                default_accrual +=
                    accrual * swap.notional() * coupon.rate(eval_date)? * 365.0 / 360.0;
            }
        }
        let coupon_leg = premium + default_accrual;

        // the upfront
        let upfront_flow = swap.upfront_payment();
        let (mut upfront_pv01, mut upfront) = (0.0, 0.0);
        if !upfront_flow.has_occurred(eval_date, include, self.include_todays_cash_flows) {
            upfront_pv01 = discount.discount(upfront_flow.date(), false)?;
            let amount = upfront_flow.amount(eval_date)?;
            if amount != 0.0 {
                upfront = upfront_pv01 * amount;
            }
        }

        let mut accrual_rebate = 0.0;
        if let Some(rebate) = swap.accrual_rebate() {
            let amount = rebate.amount(eval_date)?;
            if amount != 0.0
                && !rebate.has_occurred(eval_date, include, self.include_todays_cash_flows)
            {
                accrual_rebate = discount.discount(rebate.date(), false)? * amount;
            }
        }

        let sensitivity = upfront_pv01 * swap.notional();
        Ok(finish(
            swap,
            Legs {
                default_leg,
                coupon_leg,
                upfront,
                accrual_rebate,
            },
            (sensitivity != 0.0).then_some(sensitivity),
        ))
    }
}
