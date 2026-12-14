//! Discounting bond engine (`ql/pricingengines/bond/discountingbondengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlows;
use rustingale_core::Result;
use rustingale_instruments::{Bond, BondResults, Instrument, PricingEngine};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

/// Prices a bond by discounting its cash flows on one curve
/// (`QuantLib::DiscountingBondEngine`).
///
/// Cash flows on the curve's reference date are excluded unless
/// [`Self::with_include_settlement_date_flows`] says otherwise (C++'s
/// default setting).
#[derive(Clone)]
pub struct DiscountingBondEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    include_settlement_date_flows: bool,
    evaluation_date: Date,
}

impl std::fmt::Debug for DiscountingBondEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingBondEngine")
            .field(
                "include_settlement_date_flows",
                &self.include_settlement_date_flows,
            )
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingBondEngine {
    /// Engine discounting on `discount_curve`, settling from
    /// `evaluation_date`.
    pub fn new(discount_curve: Arc<dyn YieldTermStructure>, evaluation_date: Date) -> Self {
        Self {
            discount_curve,
            include_settlement_date_flows: false,
            evaluation_date,
        }
    }

    /// Whether cash flows on the valuation date count.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    /// The discount curve.
    pub const fn discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.discount_curve
    }
}

impl<I> PricingEngine<I> for DiscountingBondEngine
where
    I: AsRef<Bond> + Instrument,
{
    type Results = BondResults;

    fn calculate(&self, instrument: &I) -> Result<BondResults> {
        let bond = instrument.as_ref();
        let curve = &*self.discount_curve;
        let valuation_date = curve.reference_date();
        // C++'s setupExpired
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(BondResults {
                value: 0.0,
                settlement_value: 0.0,
                valuation_date,
            });
        }
        let settlement_date = bond.settlement_date(self.evaluation_date)?;
        let include = self.include_settlement_date_flows;
        let value = CashFlows::npv(
            bond.cashflows(),
            curve,
            include,
            Some(valuation_date),
            Some(valuation_date),
            self.evaluation_date,
        )?;
        let settlement_value = if !include && valuation_date == settlement_date {
            value
        } else {
            CashFlows::npv(
                bond.cashflows(),
                curve,
                false,
                Some(settlement_date),
                Some(settlement_date),
                self.evaluation_date,
            )?
        };
        Ok(BondResults {
            value,
            settlement_value,
            valuation_date,
        })
    }
}
