//! Discounting swap engine (`ql/pricingengines/swap/discountingswapengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlows;
use rustingale_core::{QlError, Result, ql_require};
use rustingale_instruments::{Instrument, PricingEngine, Swap, SwapResults};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

/// Values each leg of a swap by discounting its cash flows on one curve
/// (`QuantLib::DiscountingSwapEngine`).
///
/// Coupons are forecast by their own indexes. The evaluation date stands in
/// for C++'s global `Settings::evaluationDate`: it decides which fixings are
/// past and whether the swap has expired. Flows on the settlement date are
/// excluded unless [`Self::with_include_settlement_date_flows`] says
/// otherwise (C++ `includeReferenceDateEvents` defaults to false).
#[derive(Clone)]
pub struct DiscountingSwapEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
    include_settlement_date_flows: bool,
    settlement_date: Option<Date>,
    npv_date: Option<Date>,
}

impl std::fmt::Debug for DiscountingSwapEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingSwapEngine")
            .field("reference_date", &self.discount_curve.reference_date())
            .field("evaluation_date", &self.evaluation_date)
            .field(
                "include_settlement_date_flows",
                &self.include_settlement_date_flows,
            )
            .field("settlement_date", &self.settlement_date)
            .field("npv_date", &self.npv_date)
            .finish()
    }
}

impl DiscountingSwapEngine {
    /// Engine discounting on `discount_curve` as of `evaluation_date`.
    pub fn new(discount_curve: Arc<dyn YieldTermStructure>, evaluation_date: Date) -> Self {
        Self {
            discount_curve,
            evaluation_date,
            include_settlement_date_flows: false,
            settlement_date: None,
            npv_date: None,
        }
    }

    /// Whether flows paid on the settlement date are valued.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    /// Settlement date; flows before it are not valued. Defaults to the
    /// curve's reference date.
    #[must_use]
    pub const fn with_settlement_date(mut self, settlement_date: Date) -> Self {
        self.settlement_date = Some(settlement_date);
        self
    }

    /// Date the value is discounted to. Defaults to the curve's reference
    /// date.
    #[must_use]
    pub const fn with_npv_date(mut self, npv_date: Date) -> Self {
        self.npv_date = Some(npv_date);
        self
    }

    /// The discount curve.
    pub const fn discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.discount_curve
    }

    /// The evaluation date.
    pub const fn evaluation_date(&self) -> Date {
        self.evaluation_date
    }

    fn value_swap(&self, swap: &Swap) -> Result<SwapResults> {
        let curve = self.discount_curve.as_ref();
        let ref_date = curve.reference_date();
        let settlement_date = match self.settlement_date {
            None => ref_date,
            Some(d) => {
                ql_require!(
                    d >= ref_date,
                    "settlement date ({d}) before discount curve reference date ({ref_date})"
                );
                d
            }
        };
        let valuation_date = match self.npv_date {
            None => ref_date,
            Some(d) => {
                ql_require!(
                    d >= ref_date,
                    "npv date ({d}) before discount curve reference date ({ref_date})"
                );
                d
            }
        };
        let discount_from_ref = |d: Date| -> Result<Option<f64>> {
            if d >= ref_date {
                Ok(Some(curve.discount(d, false)?))
            } else {
                Ok(None)
            }
        };

        let n = swap.number_of_legs();
        let mut results = SwapResults {
            valuation_date: Some(valuation_date),
            npv_date_discount: Some(curve.discount(valuation_date, false)?),
            leg_npv: Vec::with_capacity(n),
            leg_bps: Vec::with_capacity(n),
            start_discounts: Vec::with_capacity(n),
            end_discounts: Vec::with_capacity(n),
            ..SwapResults::default()
        };
        for (i, (leg, &sign)) in swap.legs().iter().zip(swap.payer_signs()).enumerate() {
            let leg_result = || -> Result<_> {
                let (npv, bps) = CashFlows::npvbps(
                    leg,
                    curve,
                    self.include_settlement_date_flows,
                    Some(settlement_date),
                    Some(valuation_date),
                    self.evaluation_date,
                )?;
                let start = CashFlows::start_date(leg)
                    .map(discount_from_ref)
                    .transpose()?;
                let end = CashFlows::maturity_date(leg)
                    .map(discount_from_ref)
                    .transpose()?;
                Ok((npv * sign, bps * sign, start.flatten(), end.flatten()))
            };
            let (npv, bps, start, end) = leg_result()
                .map_err(|e| QlError::InvalidOperation(format!("{} leg: {e}", ordinal(i + 1))))?;
            results.value += npv;
            results.leg_npv.push(npv);
            results.leg_bps.push(bps);
            results.start_discounts.push(start);
            results.end_discounts.push(end);
        }
        Ok(results)
    }
}

/// `1st`, `2nd`, `3rd`, `4th`, … (C++ `io::ordinal`).
pub(crate) fn ordinal(n: usize) -> String {
    let suffix = match (n % 10, n % 100) {
        (1, r) if r != 11 => "st",
        (2, r) if r != 12 => "nd",
        (3, r) if r != 13 => "rd",
        _ => "th",
    };
    format!("{n}{suffix}")
}

impl<I> PricingEngine<I> for DiscountingSwapEngine
where
    I: AsRef<Swap> + Instrument,
{
    type Results = SwapResults;

    fn calculate(&self, instrument: &I) -> Result<SwapResults> {
        let swap = instrument.as_ref();
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(SwapResults::expired(swap.number_of_legs()));
        }
        self.value_swap(swap)
    }
}

#[cfg(test)]
mod tests {
    use super::ordinal;

    #[test]
    fn ordinals() {
        let got: Vec<_> = [1, 2, 3, 4, 11, 12, 13, 21, 22, 23, 101, 111]
            .into_iter()
            .map(ordinal)
            .collect();
        assert_eq!(
            got,
            [
                "1st", "2nd", "3rd", "4th", "11th", "12th", "13th", "21st", "22nd", "23rd",
                "101st", "111th"
            ]
        );
    }
}
