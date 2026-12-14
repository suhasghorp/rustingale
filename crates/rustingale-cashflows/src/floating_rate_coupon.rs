//! Floating-rate coupon traits, concrete base coupon, and pricer attachment helpers
//! matching `ql/cashflows/floatingratecoupon.{hpp,cpp}` and `ql/cashflows/couponpricer.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use crate::coupon::{Coupon, CouponHeader};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::InterestRateIndex;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, TimeUnit};
use std::any::Any;
use std::sync::{Arc, RwLock};

/// Generic pricer trait for floating-rate coupons (`QuantLib::FloatingRateCouponPricer`).
pub trait FloatingRateCouponPricer: Send + Sync {
    /// Returns the discounted present value of a unit swaplet.
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real>;

    /// Returns the fair swaplet rate.
    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate>;

    /// Returns the discounted present value of a unit caplet at `effective_cap`.
    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real>;

    /// Returns the caplet rate contribution at `effective_cap`.
    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate>;

    /// Returns the discounted present value of a unit floorlet at `effective_floor`.
    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real>;

    /// Returns the floorlet rate contribution at `effective_floor`.
    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate>;

    /// Returns `&self` as `&dyn Any` for compatibility checks.
    fn as_any(&self) -> &dyn Any;
}

/// Base trait for variable index-based coupons (`QuantLib::FloatingRateCoupon`).
pub trait FloatingRateCoupon: Coupon {
    /// Returns the underlying interest-rate index.
    fn index(&self) -> &dyn InterestRateIndex;

    /// Returns the shared `Arc<dyn InterestRateIndex>`.
    fn index_arc(&self) -> Arc<dyn InterestRateIndex>;

    /// Returns the number of fixing days.
    fn fixing_days(&self) -> Natural;

    /// Returns the fixing date for this coupon.
    fn fixing_date(&self) -> Result<Date>;

    /// Returns the multiplicative gearing applied to the index fixing.
    fn gearing(&self) -> Real;

    /// Returns the additive spread over the geared fixing.
    fn spread(&self) -> Spread;

    /// Returns `true` if the coupon fixes in arrears.
    fn is_in_arrears(&self) -> bool;

    /// Returns the business-day convention used for fixing date calculation.
    fn fixing_convention(&self) -> BusinessDayConvention;

    /// Returns the underlying index fixing at [`Self::fixing_date`].
    fn index_fixing(&self, eval_date: Date) -> Result<Rate> {
        self.index().fixing(self.fixing_date()?, eval_date, false)
    }

    /// Returns the convexity-adjusted index fixing.
    fn adjusted_fixing(&self, eval_date: Date) -> Result<Rate> {
        Ok((self.rate(eval_date)? - self.spread()) / self.gearing())
    }

    /// Returns the convexity adjustment for this coupon.
    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        if self.gearing() == 0.0 {
            Ok(0.0)
        } else {
            Ok(self.adjusted_fixing(eval_date)? - self.index_fixing(eval_date)?)
        }
    }

    /// Returns the discounted coupon price under `discounting_curve`.
    fn price(&self, discounting_curve: &dyn YieldTermStructure, eval_date: Date) -> Result<Real> {
        Ok(self.amount(eval_date)? * discounting_curve.discount(self.date(), false)?)
    }

    /// Attaches or clears the [`FloatingRateCouponPricer`] on this coupon.
    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()>;

    /// Returns the currently attached [`FloatingRateCouponPricer`], if any.
    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>>;
}

/// Shared data for concrete floating-rate coupons.
pub(crate) struct FloatingCouponData {
    pub(crate) header: CouponHeader,
    pub(crate) index: Arc<dyn InterestRateIndex>,
    pub(crate) day_counter: DayCounter,
    pub(crate) fixing_days: Natural,
    pub(crate) gearing: Real,
    pub(crate) spread: Spread,
    pub(crate) is_in_arrears: bool,
    pub(crate) fixing_convention: BusinessDayConvention,
    pub(crate) pricer: RwLock<Option<Arc<dyn FloatingRateCouponPricer>>>,
}

impl FloatingCouponData {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub(crate) fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        index: Arc<dyn InterestRateIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        ql_require!(gearing != 0.0, "Null gearing not allowed");
        let dc = day_counter.unwrap_or_else(|| index.day_counter().clone());
        let f_days = fixing_days.unwrap_or_else(|| index.fixing_days());
        Ok(Self {
            header: CouponHeader::new(
                payment_date,
                nominal,
                start_date,
                end_date,
                ref_period_start,
                ref_period_end,
                ex_coupon_date,
            ),
            index,
            day_counter: dc,
            fixing_days: f_days,
            gearing,
            spread,
            is_in_arrears,
            fixing_convention,
            pricer: RwLock::new(None),
        })
    }

    pub(crate) fn fixing_date(&self) -> Result<Date> {
        let ref_date = if self.is_in_arrears {
            self.header.accrual_end_date
        } else {
            self.header.accrual_start_date
        };
        self.index.fixing_calendar().advance(
            ref_date,
            -(self.fixing_days as Integer),
            TimeUnit::Days,
            self.fixing_convention,
            false,
        )
    }

    pub(crate) fn get_pricer(&self) -> Result<Arc<dyn FloatingRateCouponPricer>> {
        self.pricer
            .read()
            .map_err(|_| QlError::InvalidOperation("poisoned pricer lock".into()))?
            .clone()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))
    }

    pub(crate) fn set_pricer(
        &self,
        pricer: Option<Arc<dyn FloatingRateCouponPricer>>,
    ) -> Result<()> {
        let mut guard = self
            .pricer
            .write()
            .map_err(|_| QlError::InvalidOperation("poisoned pricer lock".into()))?;
        *guard = pricer;
        Ok(())
    }

    pub(crate) fn pricer_opt(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.pricer.read().ok().and_then(|g| g.clone())
    }
}

/// Concrete generic floating-rate coupon (`QuantLib::FloatingRateCoupon` base instantiation).
pub struct FloatingCoupon {
    data: FloatingCouponData,
}

impl std::fmt::Debug for FloatingCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FloatingCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("index", &self.data.index.name())
            .finish_non_exhaustive()
    }
}

impl FloatingCoupon {
    /// Creates a `FloatingCoupon`.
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
        index: Arc<dyn InterestRateIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        Ok(Self {
            data: FloatingCouponData::new(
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
            )?,
        })
    }

    /// Builder helper to attach a [`FloatingRateCouponPricer`].
    pub fn with_pricer(self, pricer: Arc<dyn FloatingRateCouponPricer>) -> Result<Self> {
        self.set_pricer(Some(pricer))?;
        Ok(self)
    }
}

impl CashFlow for FloatingCoupon {
    fn date(&self) -> Date {
        self.data.header.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.data.header.ex_coupon_date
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

impl Coupon for FloatingCoupon {
    fn nominal(&self) -> Real {
        self.data.header.nominal
    }

    fn accrual_start_date(&self) -> Date {
        self.data.header.accrual_start_date
    }

    fn accrual_end_date(&self) -> Date {
        self.data.header.accrual_end_date
    }

    fn reference_period_start(&self) -> Date {
        self.data.header.ref_period_start
    }

    fn reference_period_end(&self) -> Date {
        self.data.header.ref_period_end
    }

    fn day_counter(&self) -> &DayCounter {
        &self.data.day_counter
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let p = self.data.get_pricer()?;
        p.swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.data.header.accrual_start_date || d > self.data.header.payment_date {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for FloatingCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        &*self.data.index
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.data.index.clone()
    }

    fn fixing_days(&self) -> Natural {
        self.data.fixing_days
    }

    fn fixing_date(&self) -> Result<Date> {
        self.data.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.data.gearing
    }

    fn spread(&self) -> Spread {
        self.data.spread
    }

    fn is_in_arrears(&self) -> bool {
        self.data.is_in_arrears
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.data.fixing_convention
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Attaches `pricer` to every floating-rate coupon in `leg` (`QuantLib::setCouponPricer`).
#[expect(
    clippy::needless_pass_by_value,
    reason = "ergonomic shared pricer handle matching C++ ext::shared_ptr"
)]
pub fn set_coupon_pricer(
    leg: &[Arc<dyn CashFlow>],
    pricer: Arc<dyn FloatingRateCouponPricer>,
) -> Result<()> {
    for cf in leg {
        if let Some(fc) = cf.as_floating_coupon() {
            fc.set_pricer(Some(pricer.clone()))?;
        }
    }
    Ok(())
}

/// Attaches positional `pricers` to coupons in `leg` (`QuantLib::setCouponPricers`).
pub fn set_coupon_pricers(
    leg: &[Arc<dyn CashFlow>],
    pricers: &[Arc<dyn FloatingRateCouponPricer>],
) -> Result<()> {
    ql_require!(!leg.is_empty(), "no cashflows");
    ql_require!(!pricers.is_empty(), "no pricers");
    ql_require!(
        leg.len() >= pricers.len(),
        "mismatch between leg size ({}) and number of pricers ({})",
        leg.len(),
        pricers.len()
    );
    for (i, cf) in leg.iter().enumerate() {
        let p = pricers.get(i).unwrap_or(&pricers[pricers.len() - 1]);
        if let Some(fc) = cf.as_floating_coupon() {
            fc.set_pricer(Some(p.clone()))?;
        }
    }
    Ok(())
}

/// Attaches the first compatible pricer from `pricers` to each floating-rate coupon in `leg`.
pub fn set_coupon_pricers_first_matching(
    leg: &[Arc<dyn CashFlow>],
    pricers: &[Arc<dyn FloatingRateCouponPricer>],
) {
    for cf in leg {
        if let Some(fc) = cf.as_floating_coupon() {
            for p in pricers {
                if fc.set_pricer(Some(p.clone())).is_ok() {
                    break;
                }
            }
        }
    }
}
