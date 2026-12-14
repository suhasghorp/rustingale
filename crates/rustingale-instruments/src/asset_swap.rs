//! Asset swap (`ql/instruments/assetswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{IborLeg, Leg, OvernightLeg, SimpleCashFlow};
use rustingale_core::{QlError, Real, Result, Spread, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex};
use rustingale_time::{BusinessDayConvention, Date, DateGenerationRule, DayCounter, Schedule};

use crate::bonds::Bond;
use crate::instrument::Instrument;
use crate::swap::{Swap, SwapResults};

/// The floating index of an [`AssetSwap`]: Ibor coupons, or compounded
/// overnight coupons on an explicit schedule.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum AssetSwapIndex {
    /// An Ibor index.
    Ibor(Arc<IborIndex>),
    /// An overnight index; the floating schedule is required.
    Overnight(Arc<OvernightIndex>),
}

/// The terms of an [`AssetSwap`], with C++'s defaults.
#[derive(Clone)]
pub struct AssetSwapTerms {
    /// Whether the bond's flows are paid (and the floating leg received).
    pub pay_bond_coupon: bool,
    /// The bond.
    pub bond: Bond,
    /// The bond's (forward) clean price at the floating schedule's start.
    pub bond_clean_price: Real,
    /// The floating index.
    pub index: AssetSwapIndex,
    /// Spread over the floating rate.
    pub spread: Spread,
    /// Floating schedule; `None` builds one from the bond's settlement to
    /// its maturity on the index's tenor (required for overnight indexes).
    pub float_schedule: Option<Schedule>,
    /// Floating payment day counter; `None` takes the index's.
    pub floating_day_counter: Option<DayCounter>,
    /// Par (`true`) or market asset swap.
    pub par_swap: bool,
    /// Gearing of the floating rate (1).
    pub gearing: Real,
    /// The final bond-side payment in place of the redemption.
    pub non_par_repayment: Option<Real>,
    /// Deal maturity; `None` is the end of the floating schedule.
    pub deal_maturity: Option<Date>,
}

impl std::fmt::Debug for AssetSwapTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AssetSwapTerms")
            .field("pay_bond_coupon", &self.pay_bond_coupon)
            .field("bond_clean_price", &self.bond_clean_price)
            .field("spread", &self.spread)
            .field("par_swap", &self.par_swap)
            .field("gearing", &self.gearing)
            .field("non_par_repayment", &self.non_par_repayment)
            .field("deal_maturity", &self.deal_maturity)
            .finish_non_exhaustive()
    }
}

impl AssetSwapTerms {
    /// A par asset swap of `bond` at `bond_clean_price` against `index`
    /// plus `spread`, with C++'s defaults for the rest.
    pub const fn new(
        pay_bond_coupon: bool,
        bond: Bond,
        bond_clean_price: Real,
        index: AssetSwapIndex,
        spread: Spread,
    ) -> Self {
        Self {
            pay_bond_coupon,
            bond,
            bond_clean_price,
            index,
            spread,
            float_schedule: None,
            floating_day_counter: None,
            par_swap: true,
            gearing: 1.0,
            non_par_repayment: None,
            deal_maturity: None,
        }
    }
}

/// A swap of a bond's flows against a floating leg (`QuantLib::AssetSwap`).
///
/// In a par asset swap the bond is bought at par: an upfront payment
/// settles the difference with its dirty price and the floating notional
/// is the bond's. In a market asset swap the bond is bought at its dirty
/// price, which scales the floating notional. Fair values come from the
/// swap engine's [`SwapResults`].
#[derive(Debug, Clone)]
pub struct AssetSwap {
    swap: Swap,
    bond_clean_price: Real,
    non_par_repayment: Real,
    spread: Spread,
    par_swap: bool,
    upfront_date: Date,
    bond_notional: Real,
    upfront_accrued: Real,
}

impl AssetSwap {
    /// The asset swap with the given terms; the bond's settlement and
    /// accrued are taken at `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if an overnight index comes without a schedule, if
    /// the deal maturity is outside the floating schedule, if the bond has
    /// no cash flow, or if a leg cannot be built.
    pub fn new(terms: &AssetSwapTerms, evaluation_date: Date) -> Result<Self> {
        let bond = &terms.bond;
        let schedule = floating_schedule(terms, evaluation_date)?;
        let last = *schedule
            .dates()
            .last()
            .ok_or_else(|| QlError::InvalidArgument("empty floating schedule".into()))?;
        let first = schedule.start_date()?;
        let deal_maturity = terms.deal_maturity.unwrap_or(last);
        ql_require!(
            deal_maturity <= last,
            "deal maturity {deal_maturity} cannot be later than (adjusted) bond maturity {last}"
        );
        ql_require!(
            deal_maturity > first,
            "deal maturity {deal_maturity} must be later than swap start date {first}"
        );
        let final_date = schedule
            .calendar()
            .adjust(deal_maturity, PAYMENT_ADJUSTMENT);
        let schedule = schedule.until(final_date)?;

        // the clean price is the (forward) one at the floating start
        let upfront_date = schedule.start_date()?;
        let upfront_accrued = bond.accrued_amount(Some(upfront_date), evaluation_date)?;
        let dirty_price = terms.bond_clean_price + upfront_accrued;
        let bond_notional = bond.notional(upfront_date);
        // a market asset swap buys the bond at its full price, which
        // scales the floating notional
        let notional = if terms.par_swap {
            bond_notional
        } else {
            bond_notional * dirty_price / 100.0
        };

        let (bond_leg, non_par_repayment) = bond_leg(
            bond,
            terms.non_par_repayment,
            upfront_date,
            deal_maturity,
            final_date,
            evaluation_date,
        )?;
        let mut floating_leg = floating_leg(terms, schedule, notional)?;
        if terms.par_swap {
            let upfront = (dirty_price - 100.0) / 100.0 * notional;
            floating_leg.insert(0, Arc::new(SimpleCashFlow::new(upfront, upfront_date)?));
        }
        // the back payment of a par swap (it accounts for a non-par
        // redemption, if any), or the final notional exchange
        floating_leg.push(Arc::new(SimpleCashFlow::new(notional, final_date)?));

        let swap = Swap::from_legs(
            vec![bond_leg, floating_leg],
            &[terms.pay_bond_coupon, !terms.pay_bond_coupon],
        )?;
        Ok(Self {
            swap,
            bond_clean_price: terms.bond_clean_price,
            non_par_repayment,
            spread: terms.spread,
            par_swap: terms.par_swap,
            upfront_date,
            bond_notional,
            upfront_accrued,
        })
    }

    /// The two-leg swap: the bond leg, then the floating leg.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The bond leg.
    pub fn bond_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// Whether the bond's flows are paid.
    pub fn pay_bond_coupon(&self) -> bool {
        self.swap.payer_signs()[0] < 0.0
    }

    /// Par (`true`) or market asset swap.
    pub const fn par_swap(&self) -> bool {
        self.par_swap
    }

    /// The floating spread.
    pub const fn spread(&self) -> Spread {
        self.spread
    }

    /// The bond's clean price.
    pub const fn clean_price(&self) -> Real {
        self.bond_clean_price
    }

    /// The final bond-side payment, per 100 (100 for the redemption).
    pub const fn non_par_repayment(&self) -> Real {
        self.non_par_repayment
    }

    /// The floating start, where the upfront is paid.
    pub const fn upfront_date(&self) -> Date {
        self.upfront_date
    }

    /// The spread making the swap worth zero.
    ///
    /// # Errors
    /// Returns "fair spread not available" without the floating leg's BPS.
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        const BASIS_POINT: Real = 1.0e-4;
        let bps = results
            .leg_bps
            .get(1)
            .copied()
            .filter(|&bps| bps != 0.0)
            .ok_or_else(|| QlError::InvalidArgument("fair spread not available".into()))?;
        Ok(self.spread - results.value / bps * BASIS_POINT)
    }

    /// The floating leg's BPS.
    ///
    /// # Errors
    /// Returns an error if the results have no second leg.
    pub fn floating_leg_bps(&self, results: &SwapResults) -> Result<Real> {
        results.leg_bps(1)
    }

    /// The floating leg's NPV.
    ///
    /// # Errors
    /// Returns an error if the results have no second leg.
    pub fn floating_leg_npv(&self, results: &SwapResults) -> Result<Real> {
        results.leg_npv(1)
    }

    /// The clean price making the swap worth zero.
    ///
    /// # Errors
    /// Returns "fair clean price not available for seasoned deal" when the
    /// floating leg has started (or the swap has expired, where C++ gives
    /// NaN).
    pub fn fair_clean_price(&self, results: &SwapResults) -> Result<Real> {
        let start_discount = results
            .start_discounts
            .get(1)
            .copied()
            .flatten()
            .filter(|&discount| discount != 0.0)
            .ok_or_else(|| {
                QlError::InvalidArgument("fair clean price not available for seasoned deal".into())
            })?;
        if self.par_swap {
            let npv_date_discount = results.npv_date_discount.unwrap_or(1.0);
            Ok(self.bond_clean_price
                - self.swap.payer_signs()[1] * results.value * npv_date_discount
                    / start_discount
                    / (self.bond_notional / 100.0))
        } else {
            let dirty_price = self.bond_clean_price + self.upfront_accrued;
            let fair_dirty_price = -results.leg_npv(0)? / results.leg_npv(1)? * dirty_price;
            Ok(fair_dirty_price - self.upfront_accrued)
        }
    }

    /// The final bond-side payment making the swap worth zero.
    ///
    /// # Errors
    /// Returns "fair non par repayment not available for expired leg" when
    /// the floating leg has ended (or the swap has expired).
    pub fn fair_non_par_repayment(&self, results: &SwapResults) -> Result<Real> {
        let end_discount = results
            .end_discounts
            .get(1)
            .copied()
            .flatten()
            .filter(|&discount| discount != 0.0)
            .ok_or_else(|| {
                QlError::InvalidArgument(
                    "fair non par repayment not available for expired leg".into(),
                )
            })?;
        let npv_date_discount = results.npv_date_discount.unwrap_or(1.0);
        Ok(self.non_par_repayment
            - self.swap.payer_signs()[0] * results.value * npv_date_discount
                / end_discount
                / (self.bond_notional / 100.0))
    }
}

impl AsRef<Swap> for AssetSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for AssetSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}

/// The payment adjustment of the floating leg and the final flows.
const PAYMENT_ADJUSTMENT: BusinessDayConvention = BusinessDayConvention::Following;

/// The given floating schedule, or one from the bond's settlement to its
/// maturity on an Ibor index's tenor.
fn floating_schedule(terms: &AssetSwapTerms, evaluation_date: Date) -> Result<Schedule> {
    match (&terms.float_schedule, &terms.index) {
        (Some(schedule), _) => Ok(schedule.clone()),
        (None, AssetSwapIndex::Overnight(_)) => Err(QlError::InvalidArgument(
            "floating schedule is needed when using an overnight index".into(),
        )),
        (None, AssetSwapIndex::Ibor(index)) => {
            let maturity = terms
                .bond
                .maturity_date()
                .ok_or_else(|| QlError::InvalidArgument("bond with no maturity".into()))?;
            Schedule::new(
                terms.bond.settlement_date(evaluation_date)?,
                maturity,
                index.tenor(),
                index.fixing_calendar(),
                index.business_day_convention(),
                index.business_day_convention(),
                DateGenerationRule::Backward,
                false,
                None,
                None,
            )
        }
    }
}

/// The bond leg: the coupons after the upfront date up to the deal
/// maturity, the accrued of a coupon cut short, then the redemption or the
/// non-par repayment; with the repayment per 100.
fn bond_leg(
    bond: &Bond,
    non_par_repayment: Option<Real>,
    upfront_date: Date,
    deal_maturity: Date,
    final_date: Date,
    evaluation_date: Date,
) -> Result<(Leg, Real)> {
    let flows = bond.cashflows();
    ql_require!(!flows.is_empty(), "no cashflows from bond");
    let coupons_end = flows.len() - 1;
    let mut leg: Leg = Vec::new();
    let mut i = 0;
    while i < coupons_end && flows[i].date() <= deal_maturity {
        // a flow on the upfront date is discarded
        if !flows[i].has_occurred_on(upfront_date, evaluation_date, Some(false), None) {
            leg.push(Arc::clone(&flows[i]));
        }
        i += 1;
    }
    if i < coupons_end
        && let Some(coupon) = flows[i].as_coupon()
    {
        let accrued = coupon.accrued_amount(deal_maturity, evaluation_date)?;
        leg.push(Arc::new(SimpleCashFlow::new(accrued, final_date)?));
    }
    let (amount, repayment) = match non_par_repayment {
        Some(repayment) => (repayment, repayment),
        None => (flows[coupons_end].amount(evaluation_date)?, 100.0),
    };
    leg.push(Arc::new(SimpleCashFlow::new(amount, final_date)?));
    Ok((leg, repayment))
}

/// The floating coupons on `schedule`.
fn floating_leg(terms: &AssetSwapTerms, schedule: Schedule, notional: Real) -> Result<Leg> {
    match &terms.index {
        AssetSwapIndex::Overnight(index) => {
            let mut leg = OvernightLeg::new(schedule, Arc::clone(index))
                .with_notional(notional)
                .with_payment_adjustment(PAYMENT_ADJUSTMENT)
                .with_gearing(terms.gearing)
                .with_spread(terms.spread);
            if let Some(dc) = &terms.floating_day_counter {
                leg = leg.with_payment_day_counter(dc.clone());
            }
            leg.build(None)
        }
        AssetSwapIndex::Ibor(index) => {
            let mut leg = IborLeg::new(schedule, Arc::clone(index))
                .with_notional(notional)
                .with_payment_adjustment(PAYMENT_ADJUSTMENT)
                .with_gearing(terms.gearing)
                .with_spread(terms.spread);
            if let Some(dc) = &terms.floating_day_counter {
                leg = leg.with_payment_day_counter(dc.clone());
            }
            leg.build()
        }
    }
}
