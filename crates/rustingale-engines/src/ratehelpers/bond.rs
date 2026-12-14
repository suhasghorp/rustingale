//! Bond helpers (`ql/termstructures/yield/bondhelpers`).
//!
//! The helper itself is [`BondHelper`], in the term-structure crate, which
//! knows only cash flows. The functions here make one from a bond.

use std::sync::Arc;

use rustingale_core::{QlError, Quote, Result};
use rustingale_instruments::{
    Bond, BondPriceType, CPIBond, CPIBondTerms, FixedRateBond, FixedRateBondTerms,
};
use rustingale_termstructures::yields::{BondCashFlow, BondCashFlowSchedule, BondHelper};
use rustingale_time::Date;

/// The cash flows still to be paid when `bond` settles, traded on
/// `evaluation_date`.
///
/// A flow that a buyer doesn't get, because the bond trades without it, is
/// kept with an amount of zero: it still counts as the next payment date.
///
/// # Errors
/// Returns an error if the bond has no flow left, or if one cannot be
/// computed.
pub fn bond_schedule(bond: &Bond, evaluation_date: Date) -> Result<BondCashFlowSchedule> {
    let settlement = bond.settlement_date(evaluation_date)?;
    let maturity = bond
        .maturity_date()
        .ok_or_else(|| QlError::InvalidArgument("the bond has no cash flows".into()))?;
    let flows = bond
        .cashflows()
        .iter()
        .filter(|cf| !cf.has_occurred_on(settlement, evaluation_date, Some(false), None))
        .map(|cf| {
            let amount = if cf.trading_ex_coupon(settlement) {
                0.0
            } else {
                cf.amount(evaluation_date)?
            };
            Ok(cf.as_coupon().map_or_else(
                || BondCashFlow::new(cf.date(), amount),
                |coupon| {
                    BondCashFlow::with_ref_period(
                        cf.date(),
                        amount,
                        coupon.reference_period_start(),
                        coupon.reference_period_end(),
                    )
                },
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    BondCashFlowSchedule::new(
        settlement,
        maturity,
        bond.notional(settlement),
        bond.accrued_amount(Some(settlement), evaluation_date)?,
        flows,
    )
}

/// Helper for bootstrapping over the `price` of `bond`, clean or dirty,
/// traded on `evaluation_date` (`QuantLib::BondHelper`).
///
/// # Errors
/// See [`bond_schedule`].
#[doc(alias = "BondHelper")]
pub fn bond_helper(
    price: Arc<dyn Quote>,
    bond: &Bond,
    price_type: BondPriceType,
    evaluation_date: Date,
) -> Result<BondHelper> {
    BondHelper::new(price, bond_schedule(bond, evaluation_date)?, price_type)
}

/// Helper on a fixed-rate bond (`QuantLib::FixedRateBondHelper`).
///
/// # Errors
/// Returns an error if the bond cannot be built; see also [`bond_schedule`].
#[doc(alias = "FixedRateBondHelper")]
pub fn fixed_rate_bond_helper(
    price: Arc<dyn Quote>,
    terms: FixedRateBondTerms,
    price_type: BondPriceType,
    evaluation_date: Date,
) -> Result<BondHelper> {
    let bond = FixedRateBond::new(terms)?;
    bond_helper(price, bond.bond(), price_type, evaluation_date)
}

/// Helper on an inflation-linked bond (`QuantLib::CPIBondHelper`). The
/// inflation index forecasts on its own curve.
///
/// # Errors
/// Returns an error if the bond cannot be built; see also [`bond_schedule`].
#[doc(alias = "CPIBondHelper")]
pub fn cpi_bond_helper(
    price: Arc<dyn Quote>,
    terms: CPIBondTerms,
    price_type: BondPriceType,
    evaluation_date: Date,
) -> Result<BondHelper> {
    let bond = CPIBond::new(terms)?;
    bond_helper(price, bond.bond(), price_type, evaluation_date)
}
