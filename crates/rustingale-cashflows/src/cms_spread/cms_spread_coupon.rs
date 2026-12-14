//! Coupon on the spread between two swap rates, matching
//! `ql/experimental/coupons/cmsspreadcoupon.{hpp,cpp}`.

use super::LognormalCmsSpreadPricer;
use crate::cashflow_vectors::build_floating_leg;
use crate::{
    CappedFlooredCoupon, CashFlow, Coupon, FloatingCoupon, FloatingRateCoupon,
    FloatingRateCouponPricer, Leg,
};
use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{Index, InterestRateIndex, SwapSpreadIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};
use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// Pricer of [`CmsSpreadCoupon`]s (`QuantLib::CmsSpreadCouponPricer`).
///
/// [`LognormalCmsSpreadPricer`] is the only one; a coupon accepts no other.
pub trait CmsSpreadCouponPricer: FloatingRateCouponPricer {
    /// Returns the correlation between the two swap rates.
    ///
    /// # Errors
    ///
    /// Returns an error if the quote has no value.
    fn correlation(&self) -> Result<Real>;
}

/// Coupon paying a CMS spread (`QuantLib::CmsSpreadCoupon`).
///
/// The C++ class `CappedFlooredCmsSpreadCoupon` has no counterpart; use
/// [`capped_floored`](Self::capped_floored).
#[derive(Debug)]
pub struct CmsSpreadCoupon {
    base: FloatingCoupon,
    index: Arc<SwapSpreadIndex>,
}

impl CmsSpreadCoupon {
    /// Creates a CMS-spread coupon.
    ///
    /// Without `fixing_days` or `day_counter` those of the index are used.
    ///
    /// # Errors
    ///
    /// Returns an error for a zero `gearing`.
    #[expect(
        clippy::too_many_arguments,
        reason = "same argument list as the other floating-rate coupons"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        index: Arc<SwapSpreadIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        let base = FloatingCoupon::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            Arc::clone(&index) as Arc<dyn InterestRateIndex>,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?;
        Ok(Self { base, index })
    }

    /// Returns the index of the coupon.
    #[must_use]
    pub const fn swap_spread_index(&self) -> &Arc<SwapSpreadIndex> {
        &self.index
    }

    /// Adds a cap and/or a floor (`QuantLib::CappedFlooredCmsSpreadCoupon`).
    ///
    /// # Errors
    ///
    /// Returns an error if the cap is below the floor.
    pub fn capped_floored(
        self,
        cap: Option<Rate>,
        floor: Option<Rate>,
    ) -> Result<CappedFlooredCoupon> {
        CappedFlooredCoupon::new(Arc::new(self), cap, floor)
    }
}

impl CashFlow for CmsSpreadCoupon {
    fn date(&self) -> Date {
        self.base.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.base.ex_coupon_date()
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

impl Coupon for CmsSpreadCoupon {
    fn nominal(&self) -> Real {
        self.base.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.base.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.base.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.base.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.base.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.base.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.base
            .pricer()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))?
            .swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for CmsSpreadCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        &*self.index
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.base.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.base.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.base.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.base.gearing()
    }

    fn spread(&self) -> Spread {
        self.base.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.base.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.base.fixing_convention()
    }

    /// Attaches a pricer, which must be a [`LognormalCmsSpreadPricer`].
    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        ql_require!(
            pricer
                .as_ref()
                .is_none_or(|p| p.as_any().is::<LognormalCmsSpreadPricer>()),
            "pricer not compatible with CMS spread coupon"
        );
        self.base.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.base.pricer()
    }
}

/// Builder of a sequence of CMS-spread coupons, possibly capped or floored
/// (`QuantLib::CmsSpreadLeg`).
///
/// Lists shorter than the schedule are extended with their last value.
#[derive(Clone)]
pub struct CmsSpreadLeg {
    schedule: Schedule,
    index: Arc<SwapSpreadIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    caps: Vec<Option<Rate>>,
    floors: Vec<Option<Rate>>,
    in_arrears: bool,
    zero_payments: bool,
}

impl fmt::Debug for CmsSpreadLeg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CmsSpreadLeg")
            .field("index", &self.index.name())
            .field("in_arrears", &self.in_arrears)
            .field("zero_payments", &self.zero_payments)
            .finish_non_exhaustive()
    }
}

impl CmsSpreadLeg {
    /// Starts a leg on `schedule`; a notional must be given before building.
    #[must_use]
    pub const fn new(schedule: Schedule, index: Arc<SwapSpreadIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            zero_payments: false,
        }
    }

    /// Sets the notionals, one per period.
    #[must_use]
    pub fn with_notionals(mut self, notionals: impl Into<Vec<Real>>) -> Self {
        self.notionals = notionals.into();
        self
    }

    /// Sets the day counter of the coupons; by default, that of the index.
    #[must_use]
    pub fn with_payment_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.payment_day_counter = Some(day_counter);
        self
    }

    /// Sets the convention adjusting the payment dates.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_adjustment = convention;
        self
    }

    /// Sets the fixing days, one per period; by default, those of the index.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: impl Into<Vec<Natural>>) -> Self {
        self.fixing_days = fixing_days.into().into_iter().map(Some).collect();
        self
    }

    /// Sets the gearings, one per period.
    #[must_use]
    pub fn with_gearings(mut self, gearings: impl Into<Vec<Real>>) -> Self {
        self.gearings = gearings.into();
        self
    }

    /// Sets the spreads, one per period.
    #[must_use]
    pub fn with_spreads(mut self, spreads: impl Into<Vec<Spread>>) -> Self {
        self.spreads = spreads.into();
        self
    }

    /// Sets the caps, one per period.
    #[must_use]
    pub fn with_caps(mut self, caps: impl Into<Vec<Rate>>) -> Self {
        self.caps = caps.into().into_iter().map(Some).collect();
        self
    }

    /// Sets the floors, one per period.
    #[must_use]
    pub fn with_floors(mut self, floors: impl Into<Vec<Rate>>) -> Self {
        self.floors = floors.into().into_iter().map(Some).collect();
        self
    }

    /// Sets whether the coupons fix at the end of their period.
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets whether all coupons are paid at the end of the leg.
    #[must_use]
    pub const fn with_zero_payments(mut self, flag: bool) -> Self {
        self.zero_payments = flag;
        self
    }

    /// Builds the leg; its coupons have no pricer yet.
    ///
    /// # Errors
    ///
    /// Returns an error if no notional was given, a list is longer than the
    /// number of periods, a cap is below its floor, or the in-arrears and
    /// zero-payment features are combined.
    pub fn build(self) -> Result<Leg> {
        let day_counter = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());
        let in_arrears = self.in_arrears;
        let make_coupon = |payment_date,
                           nominal,
                           start,
                           end,
                           fixing_days,
                           gearing,
                           spread,
                           ref_start,
                           ref_end,
                           ex_date| {
            CmsSpreadCoupon::new(
                payment_date,
                nominal,
                start,
                end,
                Some(fixing_days),
                Arc::clone(&self.index),
                gearing,
                spread,
                Some(ref_start),
                Some(ref_end),
                Some(day_counter.clone()),
                in_arrears,
                ex_date,
                BusinessDayConvention::Preceding,
            )
        };
        build_floating_leg(
            &self.schedule,
            &self.notionals,
            &day_counter,
            self.payment_adjustment,
            &self.fixing_days,
            self.index.fixing_days(),
            &self.gearings,
            &self.spreads,
            &self.caps,
            &self.floors,
            in_arrears,
            self.zero_payments,
            0,
            None,
            None,
            |pay, nominal, start, end, days, gearing, spread, ref_start, ref_end, ex| {
                let coupon = make_coupon(
                    pay, nominal, start, end, days, gearing, spread, ref_start, ref_end, ex,
                )?;
                Ok(Arc::new(coupon) as Arc<dyn CashFlow>)
            },
            |pay,
             nominal,
             start,
             end,
             days,
             gearing,
             spread,
             cap,
             floor,
             ref_start,
             ref_end,
             ex| {
                let coupon = make_coupon(
                    pay, nominal, start, end, days, gearing, spread, ref_start, ref_end, ex,
                )?;
                Ok(Arc::new(coupon.capped_floored(cap, floor)?) as Arc<dyn CashFlow>)
            },
        )
    }
}
