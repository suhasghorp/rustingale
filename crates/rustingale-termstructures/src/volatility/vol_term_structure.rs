//! Base volatility term-structure trait matching `ql/termstructures/voltermstructure.hpp`
//! and `ql/termstructures/voltermstructure.cpp`.

use crate::termstructure::TermStructure;
use rustingale_core::{QlError, Rate, Result};
use rustingale_time::{BusinessDayConvention, Date, Period};

/// Re-export [`VolatilityType`] from `rustingale-math` so math and term structures share
/// a single canonical volatility convention enum.
pub use rustingale_math::interpolations::VolatilityType;

/// Base interface for volatility term structures (`QuantLib::VolatilityTermStructure`).
pub trait VolatilityTermStructure: TermStructure {
    /// Returns the business day convention used in tenor-to-date conversion.
    fn business_day_convention(&self) -> BusinessDayConvention;

    /// Returns the minimum strike for which the term structure can return vols.
    fn min_strike(&self) -> Rate;

    /// Returns the maximum strike for which the term structure can return vols.
    fn max_strike(&self) -> Rate;

    /// Converts an option tenor `p` into an option date using the structure's calendar
    /// and business day convention.
    fn option_date_from_tenor(&self, p: Period) -> Result<Date> {
        self.calendar().advance_period(
            self.reference_date(),
            p,
            self.business_day_convention(),
            false,
        )
    }

    /// Validates that `strike` lies within `[min_strike, max_strike]` unless extrapolated.
    fn check_strike(&self, strike: Rate, extrapolate: bool) -> Result<()> {
        let min_k = self.min_strike();
        let max_k = self.max_strike();
        if extrapolate || self.allows_extrapolation() || (strike >= min_k && strike <= max_k) {
            Ok(())
        } else {
            Err(QlError::OutOfRange(format!(
                "strike ({strike}) is outside the curve domain [{min_k}, {max_k}]"
            )))
        }
    }
}
