//! Capped and/or floored floating-rate coupons matching `ql/cashflows/capflooredcoupon.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use crate::cms_coupon::CmsCoupon;
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{FloatingRateCoupon, FloatingRateCouponPricer};
use crate::ibor_coupon::IborCoupon;
use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{IborIndex, InterestRateIndex, SwapIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter};
use std::any::Any;
use std::sync::Arc;

/// Capped, floored, or collared floating-rate coupon (`QuantLib::CappedFlooredCoupon`).
#[derive(Clone)]
pub struct CappedFlooredCoupon {
    underlying: Arc<dyn FloatingRateCoupon>,
    is_capped: bool,
    is_floored: bool,
    cap: Rate,
    floor: Rate,
}

impl std::fmt::Debug for CappedFlooredCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CappedFlooredCoupon")
            .field("payment_date", &self.underlying.date())
            .field("is_capped", &self.is_capped)
            .field("is_floored", &self.is_floored)
            .field("cap", &self.cap)
            .field("floor", &self.floor)
            .finish_non_exhaustive()
    }
}

impl CappedFlooredCoupon {
    /// Wraps `underlying` with optional `cap` and `floor` strikes.
    pub fn new(
        underlying: Arc<dyn FloatingRateCoupon>,
        cap: Option<Rate>,
        floor: Option<Rate>,
    ) -> Result<Self> {
        let mut is_capped = false;
        let mut is_floored = false;
        let mut eff_cap = 0.0;
        let mut eff_floor = 0.0;

        if underlying.gearing() > 0.0 {
            if let Some(c) = cap {
                is_capped = true;
                eff_cap = c;
            }
            if let Some(f) = floor {
                is_floored = true;
                eff_floor = f;
            }
        } else {
            if let Some(c) = cap {
                is_floored = true;
                eff_floor = c;
            }
            if let Some(f) = floor {
                is_capped = true;
                eff_cap = f;
            }
        }

        if is_capped
            && is_floored
            && let (Some(c), Some(f)) = (cap, floor)
        {
            ql_require!(c >= f, "cap level ({c}) less than floor level ({f})");
        }

        Ok(Self {
            underlying,
            is_capped,
            is_floored,
            cap: eff_cap,
            floor: eff_floor,
        })
    }

    /// Returns the underlying floating-rate coupon.
    #[inline]
    pub fn underlying(&self) -> &Arc<dyn FloatingRateCoupon> {
        &self.underlying
    }

    /// Returns `true` if capped (in effective coupon terms).
    #[inline]
    pub const fn is_capped(&self) -> bool {
        self.is_capped
    }

    /// Returns `true` if floored (in effective coupon terms).
    #[inline]
    pub const fn is_floored(&self) -> bool {
        self.is_floored
    }

    /// Returns the cap strike as quoted on the coupon, if present.
    pub fn cap(&self) -> Option<Rate> {
        if self.underlying.gearing() > 0.0 && self.is_capped {
            Some(self.cap)
        } else if self.underlying.gearing() < 0.0 && self.is_floored {
            Some(self.floor)
        } else {
            None
        }
    }

    /// Returns the floor strike as quoted on the coupon, if present.
    pub fn floor(&self) -> Option<Rate> {
        if self.underlying.gearing() > 0.0 && self.is_floored {
            Some(self.floor)
        } else if self.underlying.gearing() < 0.0 && self.is_capped {
            Some(self.cap)
        } else {
            None
        }
    }

    /// Returns the effective cap strike in terms of the underlying index rate.
    pub fn effective_cap(&self) -> Option<Rate> {
        if self.is_capped {
            Some((self.cap - self.underlying.spread()) / self.underlying.gearing())
        } else {
            None
        }
    }

    /// Returns the effective floor strike in terms of the underlying index rate.
    pub fn effective_floor(&self) -> Option<Rate> {
        if self.is_floored {
            Some((self.floor - self.underlying.spread()) / self.underlying.gearing())
        } else {
            None
        }
    }
}

impl CashFlow for CappedFlooredCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.underlying.ex_coupon_date()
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

impl Coupon for CappedFlooredCoupon {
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
        let pricer = self
            .underlying
            .pricer()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))?;
        let swaplet_rate = self.underlying.rate(eval_date)?;
        let floorlet_rate = if let Some(eff_floor) = self.effective_floor() {
            pricer.floorlet_rate(&*self.underlying, eff_floor, eval_date)?
        } else {
            0.0
        };
        let caplet_rate = if let Some(eff_cap) = self.effective_cap() {
            pricer.caplet_rate(&*self.underlying, eff_cap, eval_date)?
        } else {
            0.0
        };
        Ok(swaplet_rate + floorlet_rate - caplet_rate)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for CappedFlooredCoupon {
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

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.underlying.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.underlying.pricer()
    }
}

/// Capped and/or floored IBOR coupon (`QuantLib::CappedFlooredIborCoupon`).
#[derive(Debug)]
pub struct CappedFlooredIborCoupon(CappedFlooredCoupon);

impl CappedFlooredIborCoupon {
    /// Creates a `CappedFlooredIborCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        index: Arc<IborIndex>,
        gearing: Real,
        spread: Spread,
        cap: Option<Rate>,
        floor: Option<Rate>,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        let underlying = Arc::new(IborCoupon::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            index,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?);
        Ok(Self(CappedFlooredCoupon::new(underlying, cap, floor)?))
    }

    /// Borrows the inner [`CappedFlooredCoupon`].
    #[inline]
    pub const fn inner(&self) -> &CappedFlooredCoupon {
        &self.0
    }
}

impl std::ops::Deref for CappedFlooredIborCoupon {
    type Target = CappedFlooredCoupon;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl CashFlow for CappedFlooredIborCoupon {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.0.ex_coupon_date()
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

impl Coupon for CappedFlooredIborCoupon {
    fn nominal(&self) -> Real {
        self.0.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.0.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.0.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.0.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.0.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.0.rate(eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        self.0.accrued_amount(d, eval_date)
    }
}

impl FloatingRateCoupon for CappedFlooredIborCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.0.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.0.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.0.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.0.gearing()
    }

    fn spread(&self) -> Spread {
        self.0.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.0.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.0.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.0.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.0.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.0.pricer()
    }
}

/// Capped and/or floored CMS coupon (`QuantLib::CappedFlooredCmsCoupon`).
#[derive(Debug)]
pub struct CappedFlooredCmsCoupon(CappedFlooredCoupon);

impl CappedFlooredCmsCoupon {
    /// Creates a `CappedFlooredCmsCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        index: Arc<SwapIndex>,
        gearing: Real,
        spread: Spread,
        cap: Option<Rate>,
        floor: Option<Rate>,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        let underlying = Arc::new(CmsCoupon::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            index,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?);
        Ok(Self(CappedFlooredCoupon::new(underlying, cap, floor)?))
    }

    /// Borrows the inner [`CappedFlooredCoupon`].
    #[inline]
    pub const fn inner(&self) -> &CappedFlooredCoupon {
        &self.0
    }
}

impl std::ops::Deref for CappedFlooredCmsCoupon {
    type Target = CappedFlooredCoupon;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl CashFlow for CappedFlooredCmsCoupon {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.0.ex_coupon_date()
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

impl Coupon for CappedFlooredCmsCoupon {
    fn nominal(&self) -> Real {
        self.0.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.0.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.0.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.0.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.0.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.0.rate(eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        self.0.accrued_amount(d, eval_date)
    }
}

impl FloatingRateCoupon for CappedFlooredCmsCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.0.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.0.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.0.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.0.gearing()
    }

    fn spread(&self) -> Spread {
        self.0.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.0.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.0.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.0.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.0.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.0.pricer()
    }
}
