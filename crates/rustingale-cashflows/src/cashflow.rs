//! Base [`CashFlow`] trait and [`Leg`] type alias matching `ql/cashflow.{hpp,cpp}`.

use rustingale_core::{Real, Result};
use rustingale_time::Date;
use std::any::Any;
use std::sync::Arc;

/// Sequence of cash flows (`QuantLib::Leg`).
pub type Leg = Vec<Arc<dyn CashFlow>>;

/// Base trait for financial cash flows (`QuantLib::CashFlow`).
///
/// Unlike C++ QuantLib, methods that depend on evaluation date take `eval_date: Date`
/// explicitly rather than reading a global singleton.
pub trait CashFlow: Send + Sync {
    /// Returns the payment date of this cash flow.
    fn date(&self) -> Date;

    /// Returns the undiscounted cash flow amount paid on [`Self::date`].
    fn amount(&self, eval_date: Date) -> Result<Real>;

    /// Returns the ex-coupon date, if any (`None` by default).
    fn ex_coupon_date(&self) -> Option<Date> {
        None
    }

    /// Returns `true` if this cash flow has already occurred relative to `ref_date`.
    ///
    /// When `include_todays_cashflows` is `Some(flag)`, it overrides `include_ref_date`
    /// (default `false`). When checking against a `ref_date` that may differ from `eval_date`,
    /// prefer [`Self::has_occurred_on`].
    fn has_occurred(
        &self,
        ref_date: Date,
        include_ref_date: Option<bool>,
        include_todays_cashflows: Option<bool>,
    ) -> bool {
        let cf = self.date();
        if ref_date < cf {
            return false;
        }
        if cf < ref_date {
            return true;
        }
        let include = include_todays_cashflows
            .or(include_ref_date)
            .unwrap_or(false);
        !include
    }

    /// Returns `true` if this cash flow has occurred relative to `ref_date`, applying
    /// `include_todays_cashflows` only when `ref_date == eval_date`.
    fn has_occurred_on(
        &self,
        ref_date: Date,
        eval_date: Date,
        include_ref_date: Option<bool>,
        include_todays_cashflows: Option<bool>,
    ) -> bool {
        let override_today = if ref_date == eval_date {
            include_todays_cashflows
        } else {
            None
        };
        self.has_occurred(ref_date, include_ref_date, override_today)
    }

    /// Returns `true` if this cash flow is trading ex-coupon on `ref_date`.
    fn trading_ex_coupon(&self, ref_date: Date) -> bool {
        self.ex_coupon_date().is_some_and(|ecd| ecd <= ref_date)
    }

    /// Upcasts to [`crate::coupon::Coupon`] if this cash flow is a coupon.
    fn as_coupon(&self) -> Option<&dyn crate::coupon::Coupon> {
        None
    }

    /// Upcasts to [`crate::floating_rate_coupon::FloatingRateCoupon`] if this cash flow is a floating-rate coupon.
    fn as_floating_coupon(&self) -> Option<&dyn crate::floating_rate_coupon::FloatingRateCoupon> {
        None
    }

    /// Upcasts to [`crate::inflation_coupon::InflationCoupon`] if this cash flow is an inflation coupon.
    fn as_inflation_coupon(&self) -> Option<&dyn crate::inflation_coupon::InflationCoupon> {
        None
    }

    /// Upcasts to [`crate::equity_cashflow::EquityCashFlow`] if this cash flow is an equity cash flow.
    fn as_equity_cashflow(&self) -> Option<&crate::equity_cashflow::EquityCashFlow> {
        None
    }

    /// Returns `&self` as `&dyn Any` for concrete downcasting.
    fn as_any(&self) -> &dyn Any;
}

impl std::fmt::Debug for dyn CashFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CashFlow")
            .field("date", &self.date())
            .finish_non_exhaustive()
    }
}

/// Downcasts a `&dyn CashFlow` to a concrete cash flow type `T`.
pub fn downcast_cashflow<T: CashFlow + 'static>(cf: &dyn CashFlow) -> Option<&T> {
    cf.as_any().downcast_ref::<T>()
}
