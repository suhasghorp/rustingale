//! Ex-coupon conventions shared by the bond classes.

use rustingale_time::{BusinessDayConvention, Calendar, Period};

/// The period before each payment during which a coupon trades ex
/// (C++'s `exCouponPeriod`, `exCouponCalendar`, `exCouponConvention` and
/// `exCouponEndOfMonth` arguments).
#[derive(Debug, Clone)]
pub struct ExCoupon {
    /// Length of the ex-coupon period.
    pub period: Period,
    /// Calendar the period is counted on; `None` is C++'s empty calendar
    /// (the schedule's for floating-rate legs, an error for fixed-rate
    /// ones).
    pub calendar: Option<Calendar>,
    /// Adjustment of the ex-coupon date (`Unadjusted`).
    pub convention: BusinessDayConvention,
    /// Whether the period follows month ends (`false`).
    pub end_of_month: bool,
}

impl ExCoupon {
    /// An ex-coupon period with C++'s defaults for the rest.
    pub const fn new(period: Period) -> Self {
        Self {
            period,
            calendar: None,
            convention: BusinessDayConvention::Unadjusted,
            end_of_month: false,
        }
    }

    /// Counted on `calendar`.
    #[must_use]
    pub fn with_calendar(mut self, calendar: Calendar) -> Self {
        self.calendar = Some(calendar);
        self
    }

    /// Adjusted by `convention`, following month ends if `end_of_month`.
    #[must_use]
    pub const fn with_convention(
        mut self,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        self.convention = convention;
        self.end_of_month = end_of_month;
        self
    }
}
