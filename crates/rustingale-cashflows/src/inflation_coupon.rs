//! Base inflation coupon trait and pricer interface
//! (C++ `ql/cashflows/inflationcoupon.hpp` and `ql/cashflows/inflationcouponpricer.hpp`).

use std::sync::{Arc, RwLock};

use rustingale_core::{Natural, Rate, Real, Result, ql_require};
use rustingale_indexes::InflationIndex;
use rustingale_time::{Date, DayCounter, Period};

use crate::cashflow::CashFlow;
use crate::coupon::{Coupon, CouponHeader};

/// Shared metadata for inflation coupons (C++ `InflationCoupon`).
pub struct InflationCouponHeader {
    pub(crate) coupon: CouponHeader,
    pub(crate) observation_lag: Period,
    pub(crate) day_counter: DayCounter,
    pub(crate) fixing_days: Natural,
    pub(crate) pricer: RwLock<Option<Arc<dyn InflationCouponPricer>>>,
}

impl std::fmt::Debug for InflationCouponHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InflationCouponHeader")
            .field("coupon", &self.coupon)
            .field("observation_lag", &self.observation_lag)
            .field("day_counter", &self.day_counter)
            .field("fixing_days", &self.fixing_days)
            .finish_non_exhaustive()
    }
}

impl InflationCouponHeader {
    /// Construct a new [`InflationCouponHeader`].
    #[expect(
        clippy::too_many_arguments,
        reason = "shared internal inflation coupon header constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Natural,
        observation_lag: Period,
        day_counter: DayCounter,
        ref_period_start: Date,
        ref_period_end: Date,
        ex_coupon_date: Option<Date>,
    ) -> Self {
        Self {
            coupon: CouponHeader::new(
                payment_date,
                nominal,
                start_date,
                end_date,
                Some(ref_period_start),
                Some(ref_period_end),
                ex_coupon_date,
            ),
            observation_lag,
            day_counter,
            fixing_days,
            pricer: RwLock::new(None),
        }
    }

    /// Compute the inflation fixing date as `ref_period_end - observation_lag`,
    /// adjusted using the index's calendar and `Preceding` convention.
    pub fn fixing_date_for(&self, index: &dyn InflationIndex) -> Result<Date> {
        let fixing_date = self
            .coupon
            .ref_period_end
            .checked_sub_period(self.observation_lag)?;
        Ok(index.fixing_calendar().adjust(
            fixing_date,
            rustingale_time::BusinessDayConvention::Preceding,
        ))
    }
}

/// Abstract inflation coupon trait (C++ `InflationCoupon`).
pub trait InflationCoupon: Coupon {
    /// Return the inflation observation lag.
    fn observation_lag(&self) -> Period;

    /// Return the fixing days.
    fn fixing_days(&self) -> Natural;

    /// Return the fixing date of the inflation index.
    fn fixing_date(&self) -> Result<Date>;

    /// Return the inflation index fixing for this coupon.
    fn index_fixing(&self, eval_date: Date) -> Result<Real>;

    /// Attach an [`InflationCouponPricer`] to this coupon.
    fn set_pricer(&self, pricer: Option<Arc<dyn InflationCouponPricer>>) -> Result<()>;

    /// Return the currently attached [`InflationCouponPricer`], if any.
    fn pricer(&self) -> Option<Arc<dyn InflationCouponPricer>>;

    /// Return a reference to the underlying [`InflationIndex`].
    fn inflation_index(&self) -> &dyn InflationIndex;

    /// Compute the swaplet (uncapped/unfloored) rate using the attached pricer.
    fn swaplet_rate(&self, eval_date: Date) -> Result<Rate>
    where
        Self: Sized,
    {
        let p = self.pricer().ok_or_else(|| {
            rustingale_core::QlError::MissingData("inflation coupon pricer not set".into())
        })?;
        p.swaplet_rate(self, eval_date)
    }

    /// Compute the caplet rate at `effective_cap`.
    fn caplet_rate(&self, effective_cap: Rate, eval_date: Date) -> Result<Rate>
    where
        Self: Sized,
    {
        let p = self.pricer().ok_or_else(|| {
            rustingale_core::QlError::MissingData("inflation coupon pricer not set".into())
        })?;
        p.caplet_rate(self, effective_cap, eval_date)
    }

    /// Compute the floorlet rate at `effective_floor`.
    fn floorlet_rate(&self, effective_floor: Rate, eval_date: Date) -> Result<Rate>
    where
        Self: Sized,
    {
        let p = self.pricer().ok_or_else(|| {
            rustingale_core::QlError::MissingData("inflation coupon pricer not set".into())
        })?;
        p.floorlet_rate(self, effective_floor, eval_date)
    }
}

/// Abstract pricer for [`InflationCoupon`] (C++ `InflationCouponPricer`).
pub trait InflationCouponPricer: Send + Sync {
    /// Return the swaplet price for `coupon`.
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real>;

    /// Return the swaplet rate for `coupon`.
    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate>;

    /// Return the caplet price for `coupon` at `effective_cap`.
    fn caplet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real>;

    /// Return the caplet rate for `coupon` at `effective_cap`.
    fn caplet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate>;

    /// Return the floorlet price for `coupon` at `effective_floor`.
    fn floorlet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real>;

    /// Return the floorlet rate for `coupon` at `effective_floor`.
    fn floorlet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate>;

    /// Check whether this pricer supports `coupon`.
    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        let _ = coupon;
        ql_require!(true, "unsupported inflation coupon");
        Ok(())
    }
}

/// Attach an [`InflationCouponPricer`] to every [`InflationCoupon`] in `leg`.
#[expect(
    clippy::needless_pass_by_value,
    reason = "ergonomic shared pricer handle matching C++ ext::shared_ptr"
)]
pub fn set_inflation_coupon_pricer(
    leg: &[Arc<dyn CashFlow>],
    pricer: Arc<dyn InflationCouponPricer>,
) -> Result<()> {
    for cf in leg {
        if let Some(ic) = cf.as_inflation_coupon() {
            ic.set_pricer(Some(Arc::clone(&pricer)))?;
        }
    }
    Ok(())
}
