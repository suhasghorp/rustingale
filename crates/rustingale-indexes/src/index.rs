//! Base [`Index`] trait matching `ql/index.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use rustingale_core::{QlError, Real, Result};
use rustingale_time::{Calendar, Date, TimeSeries};

/// Purely abstract interface for financial market indexes (`QuantLib::Index`).
///
/// Unlike C++ QuantLib, indexes in Rustingale take `eval_date: Date` explicitly
/// and store historical fixings in an explicit [`FixingHistory`] instead of
/// reading global `Settings` or `IndexManager` singletons.
pub trait Index: Send + Sync {
    /// Returns the name of the index.
    fn name(&self) -> String;

    /// Returns the calendar defining valid fixing dates.
    fn fixing_calendar(&self) -> Calendar;

    /// Returns `true` if `fixing_date` is a valid fixing date.
    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool;

    /// Returns the [`FixingHistory`] associated with this index.
    fn fixing_history(&self) -> &FixingHistory;

    /// Returns whether a historical fixing was stored for `fixing_date`.
    fn has_historical_fixing(&self, fixing_date: Date) -> bool {
        self.fixing_history()
            .has_historical_fixing(&self.name(), fixing_date)
    }

    /// Returns the fixing at `fixing_date` given an explicit `eval_date`.
    ///
    /// The date passed as `fixing_date` must be the actual calendar date of the
    /// fixing; no settlement days must be applied.
    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real>;

    /// Returns a past fixing at `fixing_date`, or `Ok(None)` if none is stored.
    fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(QlError::InvalidArgument(format!(
                "{fixing_date} is not a valid fixing date"
            )));
        }
        Ok(self.fixing_history().past_fixing(&self.name(), fixing_date))
    }

    /// Returns the historical fixing [`TimeSeries<Real>`] for this index.
    fn time_series(&self) -> TimeSeries<Real> {
        self.fixing_history().history(&self.name())
    }

    /// Returns `true` if this index allows storing native fixings directly.
    fn allows_native_fixings(&self) -> bool {
        true
    }

    /// Stores a historical fixing at `fixing_date`.
    fn add_fixing(&self, fixing_date: Date, fixing: Real, force_overwrite: bool) -> Result<()> {
        check_native_fixings_allowed(self)?;
        self.fixing_history().add_fixing(
            &self.name(),
            fixing_date,
            fixing,
            |d| self.is_valid_fixing_date(d),
            force_overwrite,
        )
    }

    /// Stores historical fixings from a [`TimeSeries<Real>`].
    fn add_fixings_series(&self, series: &TimeSeries<Real>, force_overwrite: bool) -> Result<()> {
        check_native_fixings_allowed(self)?;
        self.fixing_history().add_fixings_series(
            &self.name(),
            series,
            |d| self.is_valid_fixing_date(d),
            force_overwrite,
        )
    }

    /// Stores historical fixings from parallel `dates` and `values` slices.
    fn add_fixings(&self, dates: &[Date], values: &[Real], force_overwrite: bool) -> Result<()> {
        check_native_fixings_allowed(self)?;
        self.fixing_history().add_fixings(
            &self.name(),
            dates,
            values,
            |d| self.is_valid_fixing_date(d),
            force_overwrite,
        )
    }

    /// Clears all stored historical fixings for this index.
    fn clear_fixings(&self) -> Result<()> {
        check_native_fixings_allowed(self)?;
        self.fixing_history().clear_history(&self.name());
        Ok(())
    }
}

pub(crate) fn check_native_fixings_allowed<T: Index + ?Sized>(index: &T) -> Result<()> {
    if !index.allows_native_fixings() {
        return Err(QlError::InvalidOperation(format!(
            "native fixings not allowed for {}; refer to underlying indices instead",
            index.name()
        )));
    }
    Ok(())
}
