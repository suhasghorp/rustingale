//! Integral engine for nth-to-default swaps
//! (`ql/experimental/credit/integralntdengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::{Result, ql_require};
use rustingale_instruments::{Instrument, PricingEngine};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Period, TimeUnit};

use super::basket::DefaultCountModel;
use super::nth_to_default::{NthToDefault, NthToDefaultResults};
use super::synthetic_cdo::side_sign;

/// Prices nth-to-default swaps by stepping through each premium period
/// (`QuantLib::IntegralNtdEngine`).
///
/// The protection and the accrued premium are paid at the end of the step in
/// which the swap is triggered. The last steps of a period are of one day, to
/// end with it.
#[derive(Clone)]
pub struct IntegralNtdEngine {
    step: Period,
    model: Arc<dyn DefaultCountModel>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for IntegralNtdEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegralNtdEngine")
            .field("step", &self.step)
            .field("model", &self.model)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl IntegralNtdEngine {
    /// Engine with the given integration `step`, default `model` and
    /// `discount_curve`, as of `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the step is not positive or the names do not all
    /// have the same recovery rate: the protection would depend on which name
    /// defaults. C++ uses the recovery of the first name for all.
    pub fn new(
        step: Period,
        model: Arc<dyn DefaultCountModel>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(step.length() > 0, "integration step must be positive");
        ql_require!(
            model
                .recoveries()
                .windows(2)
                .all(|r| (r[0] - r[1]).abs() < 1.0e-12),
            "the names must have the same recovery rate"
        );
        Ok(Self {
            step,
            model,
            discount_curve,
            evaluation_date,
        })
    }
}

impl PricingEngine<NthToDefault> for IntegralNtdEngine {
    type Results = NthToDefaultResults;

    /// Prices `swap`.
    ///
    /// Two deviations from C++: the upfront is on the swap's nominal, not on
    /// the notional of the basket; and it has been paid once the first
    /// accrual date is before the curve's reference date, where C++ fails
    /// until the first premium is paid.
    fn calculate(&self, swap: &NthToDefault) -> Result<NthToDefaultResults> {
        let today = self.evaluation_date;
        if swap.is_expired(today)? {
            return Ok(NthToDefaultResults {
                fair_premium: Some(0.0),
                ..NthToDefaultResults::default()
            });
        }
        let terms = swap.terms();
        let basket = swap.basket();
        let curve = self.discount_curve.as_ref();
        let reference = curve.reference_date();
        let recovery = self.model.recoveries()[0];
        let triggered = |date| self.model.probability_of_at_least(basket, terms.rank, date);
        let one_day = Period::new(1, TimeUnit::Days);

        let (mut premium, mut accrual, mut protection) = (0.0, 0.0, 0.0);
        for coupon in swap.premium_leg() {
            let payment_date = coupon.date();
            if payment_date <= reference {
                continue;
            }
            premium += coupon.amount(today)?
                * curve.discount(payment_date, false)?
                * (1.0 - triggered(payment_date)?);

            let end = coupon.accrual_end_date();
            let mut date = coupon.accrual_start_date().max(reference);
            let mut probability = triggered(date)?;
            let mut step = self.step;
            loop {
                let mut next = date + step;
                if next > end {
                    step = one_day;
                    next = date + step;
                }
                if next > end {
                    break;
                }
                date = next;
                let previous = std::mem::replace(&mut probability, triggered(date)?);
                let discounted = (probability - previous) * curve.discount(date, false)?;
                protection -= discounted * basket.claim().amount(date, terms.nominal, recovery)?;
                if terms.settles_premium_accrual {
                    accrual += discounted * coupon.accrued_amount(date, today)?;
                }
            }
        }
        let start = swap.premium_leg()[0].accrual_start_date();
        let upfront = if start >= reference {
            terms.nominal * terms.upfront_rate * curve.discount(start, false)?
        } else {
            0.0
        };

        let sign = side_sign(terms.side);
        Ok(NthToDefaultResults {
            value: sign * (premium + accrual + protection + upfront),
            premium_leg_npv: sign * premium,
            accrual_npv: sign * accrual,
            protection_leg_npv: sign * protection,
            upfront_npv: sign * upfront,
            fair_premium: (premium + accrual != 0.0)
                .then(|| -terms.premium_rate * protection / (premium + accrual)),
        })
    }
}
