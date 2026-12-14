//! Base [`Coupon`] trait and shared header matching `ql/cashflows/coupon.{hpp,cpp}`.

use crate::cashflow::CashFlow;
use rustingale_core::{Rate, Real, Result, Time};
use rustingale_time::{Date, DayCounter, SerialNumber};

/// Base trait for coupons accruing over a period (`QuantLib::Coupon`).
pub trait Coupon: CashFlow {
    /// Returns the coupon notional.
    fn nominal(&self) -> Real;

    /// Returns the start date of the accrual period.
    fn accrual_start_date(&self) -> Date;

    /// Returns the end date of the accrual period.
    fn accrual_end_date(&self) -> Date;

    /// Returns the start date of the reference period.
    fn reference_period_start(&self) -> Date;

    /// Returns the end date of the reference period.
    fn reference_period_end(&self) -> Date;

    /// Returns the day-count convention for accrual calculations.
    fn day_counter(&self) -> &DayCounter;

    /// Returns the accrued coupon rate.
    fn rate(&self, eval_date: Date) -> Result<Rate>;

    /// Returns the accrued amount up to date `d`.
    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real>;

    /// Returns the accrual period (year fraction) using `day_counter`.
    fn accrual_period(&self) -> Time {
        self.day_counter().year_fraction_with_ref(
            self.accrual_start_date(),
            self.accrual_end_date(),
            Some(self.reference_period_start()),
            Some(self.reference_period_end()),
        )
    }

    /// Returns the accrual period length in days.
    fn accrual_days(&self) -> SerialNumber {
        self.day_counter()
            .day_count(self.accrual_start_date(), self.accrual_end_date())
    }

    /// Returns the accrued period as a year fraction at date `d`.
    fn accrued_period(&self, d: Date) -> Time {
        if d <= self.accrual_start_date() || d > self.date() {
            0.0
        } else if self.trading_ex_coupon(d) {
            -self.day_counter().year_fraction_with_ref(
                d,
                d.max(self.accrual_end_date()),
                Some(self.reference_period_start()),
                Some(self.reference_period_end()),
            )
        } else {
            self.day_counter().year_fraction_with_ref(
                self.accrual_start_date(),
                d.min(self.accrual_end_date()),
                Some(self.reference_period_start()),
                Some(self.reference_period_end()),
            )
        }
    }

    /// Returns the accrued days at date `d`.
    fn accrued_days(&self, d: Date) -> SerialNumber {
        if d <= self.accrual_start_date() || d > self.date() {
            0
        } else {
            self.day_counter()
                .day_count(self.accrual_start_date(), d.min(self.accrual_end_date()))
        }
    }
}

/// Shared coupon period/nominal metadata stored by concrete [`Coupon`] types.
#[derive(Debug, Clone)]
pub(crate) struct CouponHeader {
    pub(crate) payment_date: Date,
    pub(crate) nominal: Real,
    pub(crate) accrual_start_date: Date,
    pub(crate) accrual_end_date: Date,
    pub(crate) ref_period_start: Date,
    pub(crate) ref_period_end: Date,
    pub(crate) ex_coupon_date: Option<Date>,
}

impl CouponHeader {
    pub(crate) fn new(
        payment_date: Date,
        nominal: Real,
        accrual_start_date: Date,
        accrual_end_date: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        ex_coupon_date: Option<Date>,
    ) -> Self {
        Self {
            payment_date,
            nominal,
            accrual_start_date,
            accrual_end_date,
            ref_period_start: ref_period_start.unwrap_or(accrual_start_date),
            ref_period_end: ref_period_end.unwrap_or(accrual_end_date),
            ex_coupon_date,
        }
    }
}
