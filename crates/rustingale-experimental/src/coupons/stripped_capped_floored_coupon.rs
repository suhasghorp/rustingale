//! The options embedded in capped and floored coupons
//! (`ql/experimental/coupons/strippedcapflooredcoupon.{hpp,cpp}`).

use std::any::Any;
use std::sync::Arc;

use rustingale_cashflows::{
    CappedFlooredCmsCoupon, CappedFlooredCoupon, CappedFlooredIborCoupon, CashFlow, Coupon,
    FloatingRateCoupon, FloatingRateCouponPricer, Leg,
};
use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread};
use rustingale_indexes::InterestRateIndex;
use rustingale_time::{BusinessDayConvention, Date, DayCounter};

/// Coupon paying what the options of a capped or floored one pay
/// (`QuantLib::StrippedCappedFlooredCoupon`).
///
/// It pays a long cap or a long floor, or, if the coupon has both, the floor
/// less the cap, which is what the coupon adds to the one without them. In
/// C++ the cap or the floor is short, instead, if the gearing is negative.
#[derive(Debug, Clone)]
pub struct StrippedCappedFlooredCoupon {
    underlying: CappedFlooredCoupon,
}

impl StrippedCappedFlooredCoupon {
    /// The options of `underlying`.
    pub const fn new(underlying: CappedFlooredCoupon) -> Self {
        Self { underlying }
    }

    /// The capped or floored coupon.
    pub const fn underlying(&self) -> &CappedFlooredCoupon {
        &self.underlying
    }

    /// The cap on the coupon's rate.
    pub fn cap(&self) -> Option<Rate> {
        self.underlying.cap()
    }

    /// The floor on the coupon's rate.
    pub fn floor(&self) -> Option<Rate> {
        self.underlying.floor()
    }

    /// The strike of the call on the index.
    pub fn effective_cap(&self) -> Option<Rate> {
        self.underlying.effective_cap()
    }

    /// The strike of the put on the index.
    pub fn effective_floor(&self) -> Option<Rate> {
        self.underlying.effective_floor()
    }

    /// Whether the coupon has a cap (C++ `isCap`, which means the call on
    /// the index).
    pub fn is_cap(&self) -> bool {
        self.cap().is_some()
    }

    /// Whether the coupon has a floor (C++ `isFloor`, which means the put on
    /// the index).
    pub fn is_floor(&self) -> bool {
        self.floor().is_some()
    }

    /// Whether the coupon has both.
    pub fn is_collar(&self) -> bool {
        self.is_cap() && self.is_floor()
    }
}

impl CashFlow for StrippedCappedFlooredCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for StrippedCappedFlooredCoupon {
    fn nominal(&self) -> Real {
        self.underlying.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.underlying.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.underlying.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.underlying.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.underlying.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let coupon = self.underlying.underlying().as_ref();
        let pricer = coupon
            .pricer()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))?;
        let call = self
            .effective_cap()
            .map(|strike| pricer.caplet_rate(coupon, strike, eval_date))
            .transpose()?;
        let put = self
            .effective_floor()
            .map(|strike| pricer.floorlet_rate(coupon, strike, eval_date))
            .transpose()?;
        Ok(match (call, put) {
            (Some(call), Some(put)) => put - call,
            // the pricer multiplies by the gearing, whose sign says which of
            // the cap and the floor this is
            (Some(option), None) | (None, Some(option)) => option * coupon.gearing().signum(),
            (None, None) => 0.0,
        })
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for StrippedCappedFlooredCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.underlying.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.underlying.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.underlying.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.underlying.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.underlying.gearing()
    }

    fn spread(&self) -> Spread {
        self.underlying.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.underlying.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.underlying.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.underlying.convexity_adjustment(eval_date)
    }

    /// Sets the pricer of the underlying coupon, which is shared.
    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.underlying.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.underlying.pricer()
    }
}

/// Replaces the capped and floored coupons of `leg` with their options, and
/// keeps its other cash flows (`QuantLib::StrippedCappedFlooredCouponLeg`).
pub fn strip_capped_floored_leg(leg: &Leg) -> Leg {
    leg.iter()
        .map(|cash_flow| {
            let any = cash_flow.as_any();
            let coupon = any
                .downcast_ref::<CappedFlooredCoupon>()
                .or_else(|| {
                    any.downcast_ref::<CappedFlooredIborCoupon>()
                        .map(CappedFlooredIborCoupon::inner)
                })
                .or_else(|| {
                    any.downcast_ref::<CappedFlooredCmsCoupon>()
                        .map(CappedFlooredCmsCoupon::inner)
                });
            match coupon {
                Some(coupon) => Arc::new(StrippedCappedFlooredCoupon::new(coupon.clone())),
                None => Arc::clone(cash_flow),
            }
        })
        .collect()
}
