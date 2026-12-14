//! Fixed-vs-Ibor swap built from its legs
//! (`ql/experimental/swaptions/irregularswap.{hpp,cpp}`).

use rustingale_cashflows::{CashFlow, FixedRateCoupon, FloatingRateCoupon, IborCoupon, Leg};
use rustingale_core::{QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_instruments::{Instrument, Swap, SwapResults, SwapType};
use rustingale_time::Date;

const BASIS_POINT: Real = 1.0e-4;

/// Swap of fixed-rate coupons against Ibor coupons, whose notionals, rates
/// and spreads may change from coupon to coupon (`QuantLib::IrregularSwap`).
///
/// Leg 0 is the fixed one and leg 1 the floating one.
#[derive(Debug, Clone)]
pub struct IrregularSwap {
    swap: Swap,
    swap_type: SwapType,
}

impl IrregularSwap {
    /// Swap of `fixed_leg` against `floating_leg`.
    ///
    /// C++ checks the coupons' types when pricing, where it crashes on the
    /// wrong ones.
    ///
    /// # Errors
    /// Returns an error if a leg is empty, or has a cash flow that is not a
    /// [`FixedRateCoupon`] or an [`IborCoupon`] respectively.
    pub fn new(swap_type: SwapType, fixed_leg: Leg, floating_leg: Leg) -> Result<Self> {
        ql_require!(
            !fixed_leg.is_empty() && !floating_leg.is_empty(),
            "empty leg given"
        );
        let payer = swap_type == SwapType::Payer;
        let swap = Self {
            swap: Swap::from_legs(vec![fixed_leg, floating_leg], &[payer, !payer])?,
            swap_type,
        };
        ql_require!(
            swap.fixed_coupons().count() == swap.fixed_leg().len(),
            "the fixed leg has a cash flow that is no fixed-rate coupon"
        );
        ql_require!(
            swap.floating_coupons().count() == swap.floating_leg().len(),
            "the floating leg has a cash flow that is no Ibor coupon"
        );
        Ok(swap)
    }

    /// Payer or receiver of the fixed leg.
    pub const fn swap_type(&self) -> SwapType {
        self.swap_type
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The coupons of the fixed leg.
    pub fn fixed_coupons(&self) -> impl Iterator<Item = &FixedRateCoupon> {
        coupons(self.fixed_leg())
    }

    /// The coupons of the floating leg.
    pub fn floating_coupons(&self) -> impl Iterator<Item = &IborCoupon> {
        coupons(self.floating_leg())
    }

    /// The fixed rate that, paid by all the coupons, would make the swap
    /// worth zero, given the `results` of pricing it.
    ///
    /// C++ has not written this yet and always returns 0.
    ///
    /// # Errors
    /// Returns an error if the results are not those of a swap still alive.
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        let annuity = results.leg_bps(0)? / BASIS_POINT;
        ql_require!(annuity != 0.0, "result not available");
        Ok(-results.leg_npv(1)? / annuity)
    }

    /// The spread that, paid by all the floating coupons, would make the swap
    /// worth zero, given the `results` of pricing it.
    ///
    /// C++ has not written this yet and always returns 0.
    ///
    /// # Errors
    /// Returns an error if the coupons do not all have the same spread now,
    /// or the results are not those of a swap still alive.
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        let mut spreads = self.floating_coupons().map(FloatingRateCoupon::spread);
        let spread = spreads
            .next()
            .ok_or_else(|| QlError::InvalidArgument("empty leg given".into()))?;
        ql_require!(
            spreads.all(|s| s.total_cmp(&spread).is_eq()),
            "the spread is not constant"
        );
        let annuity = results.leg_bps(1)? / BASIS_POINT;
        ql_require!(annuity != 0.0, "result not available");
        Ok(spread - results.value / annuity)
    }
}

/// The cash flows of `leg` that are coupons of type `C`.
fn coupons<C: CashFlow + 'static>(leg: &Leg) -> impl Iterator<Item = &C> {
    leg.iter()
        .filter_map(|cash_flow| cash_flow.as_any().downcast_ref())
}

impl AsRef<Swap> for IrregularSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for IrregularSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
