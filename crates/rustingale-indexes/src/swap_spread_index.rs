//! Index on the spread between two swap rates, matching
//! `ql/experimental/coupons/swapspreadindex.{hpp,cpp}`.

use crate::{FixingHistory, Index, InterestRateIndex, SwapIndex};
use rustingale_core::{Natural, QlError, Rate, Real, Result, ql_require};
use rustingale_currencies::Currency;
use rustingale_time::{Calendar, Date, DayCounter, Period};
use std::sync::Arc;

/// Linear combination `g1 * S1 + g2 * S2` of two swap rates
/// (`QuantLib::SwapSpreadIndex`).
///
/// The index stores no fixings of its own: they come from the two swap
/// indexes. It has no maturity date either.
#[derive(Debug, Clone)]
pub struct SwapSpreadIndex {
    family_name: String,
    swap_index1: Arc<SwapIndex>,
    swap_index2: Arc<SwapIndex>,
    gearing1: Real,
    gearing2: Real,
}

impl SwapSpreadIndex {
    /// The spread `S1 - S2`, the default gearings of the C++ class.
    ///
    /// # Errors
    ///
    /// See [`with_gearings`](Self::with_gearings).
    pub fn new(
        family_name: impl Into<String>,
        swap_index1: Arc<SwapIndex>,
        swap_index2: Arc<SwapIndex>,
    ) -> Result<Self> {
        Self::with_gearings(family_name, swap_index1, swap_index2, 1.0, -1.0)
    }

    /// The combination `gearing1 * S1 + gearing2 * S2`.
    ///
    /// # Errors
    ///
    /// Returns an error unless both indexes have the same fixing days,
    /// fixing calendar, currency, day counter, and fixed-leg tenor and
    /// convention.
    pub fn with_gearings(
        family_name: impl Into<String>,
        swap_index1: Arc<SwapIndex>,
        swap_index2: Arc<SwapIndex>,
        gearing1: Real,
        gearing2: Real,
    ) -> Result<Self> {
        ql_require!(
            gearing1.is_finite() && gearing2.is_finite(),
            "gearings ({gearing1}, {gearing2}) must be finite"
        );
        let (i1, i2) = (&swap_index1, &swap_index2);
        ql_require!(
            i1.fixing_days() == i2.fixing_days(),
            "index1 fixing days ({}) must be equal to index2 fixing days ({})",
            i1.fixing_days(),
            i2.fixing_days()
        );
        ql_require!(
            i1.fixing_calendar() == i2.fixing_calendar(),
            "index1 fixing calendar ({}) must be equal to index2 fixing calendar ({})",
            i1.fixing_calendar().name(),
            i2.fixing_calendar().name()
        );
        ql_require!(
            i1.currency() == i2.currency(),
            "index1 currency ({}) must be equal to index2 currency ({})",
            i1.currency(),
            i2.currency()
        );
        ql_require!(
            i1.day_counter() == i2.day_counter(),
            "index1 day counter ({}) must be equal to index2 day counter ({})",
            i1.day_counter().name(),
            i2.day_counter().name()
        );
        ql_require!(
            i1.fixed_leg_tenor() == i2.fixed_leg_tenor(),
            "index1 fixed-leg tenor ({}) must be equal to index2 fixed-leg tenor ({})",
            i1.fixed_leg_tenor(),
            i2.fixed_leg_tenor()
        );
        ql_require!(
            i1.fixed_leg_convention() == i2.fixed_leg_convention(),
            "index1 fixed-leg convention ({:?}) must be equal to index2 fixed-leg convention ({:?})",
            i1.fixed_leg_convention(),
            i2.fixed_leg_convention()
        );
        Ok(Self {
            family_name: family_name.into(),
            swap_index1,
            swap_index2,
            gearing1,
            gearing2,
        })
    }

    /// Returns the first swap index.
    #[must_use]
    pub const fn swap_index1(&self) -> &Arc<SwapIndex> {
        &self.swap_index1
    }

    /// Returns the second swap index.
    #[must_use]
    pub const fn swap_index2(&self) -> &Arc<SwapIndex> {
        &self.swap_index2
    }

    /// Returns the weight of the first swap rate.
    #[must_use]
    pub const fn gearing1(&self) -> Real {
        self.gearing1
    }

    /// Returns the weight of the second swap rate.
    #[must_use]
    pub const fn gearing2(&self) -> Real {
        self.gearing2
    }

    /// The index for these two swap rates.
    #[must_use]
    pub fn combine(&self, rate1: Rate, rate2: Rate) -> Rate {
        self.gearing1 * rate1 + self.gearing2 * rate2
    }
}

impl Index for SwapSpreadIndex {
    fn name(&self) -> String {
        format!(
            "{}({:.4}) + {}({:.4})",
            self.swap_index1.name(),
            self.gearing1,
            self.swap_index2.name(),
            self.gearing2
        )
    }

    fn fixing_calendar(&self) -> Calendar {
        self.swap_index1.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.swap_index1.is_valid_fixing_date(fixing_date)
    }

    /// Returns the history of the first swap index.
    ///
    /// The spread itself is never stored there; see
    /// [`allows_native_fixings`](Index::allows_native_fixings).
    fn fixing_history(&self) -> &FixingHistory {
        self.swap_index1.fixing_history()
    }

    /// Combines the fixings of the two indexes.
    ///
    /// For today's date each index uses its stored fixing if there is one and
    /// a forecast otherwise, so one of the rates may be known and the other
    /// not.
    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        let rate1 = self
            .swap_index1
            .fixing(fixing_date, eval_date, forecast_todays_fixing)?;
        let rate2 = self
            .swap_index2
            .fixing(fixing_date, eval_date, forecast_todays_fixing)?;
        Ok(self.combine(rate1, rate2))
    }

    fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
        let rate1 = self.swap_index1.past_fixing(fixing_date)?;
        let rate2 = self.swap_index2.past_fixing(fixing_date)?;
        Ok(rate1.zip(rate2).map(|(r1, r2)| self.combine(r1, r2)))
    }

    fn has_historical_fixing(&self, fixing_date: Date) -> bool {
        self.swap_index1.has_historical_fixing(fixing_date)
            && self.swap_index2.has_historical_fixing(fixing_date)
    }

    fn allows_native_fixings(&self) -> bool {
        false
    }
}

impl InterestRateIndex for SwapSpreadIndex {
    fn family_name(&self) -> &str {
        &self.family_name
    }

    /// Returns the tenor of the first index; a spread has none of its own.
    fn tenor(&self) -> Period {
        self.swap_index1.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.swap_index1.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.swap_index1.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.swap_index1.day_counter()
    }

    /// Always an error: a spread between two swap rates has no maturity.
    fn maturity_date(&self, _value_date: Date) -> Result<Date> {
        Err(QlError::InvalidOperation(
            "SwapSpreadIndex does not provide a single maturity date".into(),
        ))
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        Ok(self.combine(
            self.swap_index1.forecast_fixing(fixing_date)?,
            self.swap_index2.forecast_fixing(fixing_date)?,
        ))
    }
}
