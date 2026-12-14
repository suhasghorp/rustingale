//! Deposit rate helper (`QuantLib::DepositRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, Quote, Real, Result};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};

/// Helper for bootstrapping over a deposit rate: the quote is the forecast
/// fixing of an Ibor-like index of the deposit's tenor.
#[derive(Clone)]
pub struct DepositRateHelper {
    quote: Arc<dyn Quote>,
    index: IborIndex,
    fixing_date: Date,
    earliest_date: Date,
    maturity_date: Date,
}

impl std::fmt::Debug for DepositRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DepositRateHelper")
            .field("fixing_date", &self.fixing_date)
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .finish_non_exhaustive()
    }
}

impl DepositRateHelper {
    /// A deposit of `tenor` with the given conventions, starting
    /// `fixing_days` business days after `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the dates cannot be computed.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        quote: Arc<dyn Quote>,
        tenor: Period,
        fixing_days: Natural,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: DayCounter,
        evaluation_date: Date,
    ) -> Result<Self> {
        let index = super::no_fix_index(
            tenor,
            fixing_days,
            calendar,
            convention,
            end_of_month,
            day_counter,
        );
        Self::from_index(quote, &index, evaluation_date)
    }

    /// A deposit with the conventions of `index`.
    ///
    /// # Errors
    /// Returns an error if the dates cannot be computed.
    pub fn from_index(
        quote: Arc<dyn Quote>,
        index: &IborIndex,
        evaluation_date: Date,
    ) -> Result<Self> {
        // fixing days count from the evaluation date even when it is a
        // holiday (QuantLib issue #753)
        let earliest_date = index.fixing_calendar().advance(
            evaluation_date,
            index.fixing_days().try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let fixing_date = index.fixing_date(earliest_date)?;
        Self::with_dates(quote, index, fixing_date, earliest_date)
    }

    /// A deposit with the conventions of `index` fixing on `fixing_date`.
    ///
    /// # Errors
    /// Returns an error if the dates cannot be computed.
    pub fn from_fixing_date(
        quote: Arc<dyn Quote>,
        fixing_date: Date,
        index: &IborIndex,
    ) -> Result<Self> {
        let earliest_date = index.value_date(fixing_date)?;
        Self::with_dates(quote, index, fixing_date, earliest_date)
    }

    fn with_dates(
        quote: Arc<dyn Quote>,
        index: &IborIndex,
        fixing_date: Date,
        earliest_date: Date,
    ) -> Result<Self> {
        Ok(Self {
            quote,
            maturity_date: index.maturity_date(earliest_date)?,
            index: index.clone(),
            fixing_date,
            earliest_date,
        })
    }

    /// The fixing date of the deposit rate.
    pub const fn fixing_date(&self) -> Date {
        self.fixing_date
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for DepositRateHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    /// The fixing forecast on `ts` (C++ forecasts even today's fixing).
    /// The index's value date for the fixing date is the earliest date
    /// either way the helper is built, so the forecast spans the deposit.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let (start, end) = (self.earliest_date, self.maturity_date);
        let span = self.index.day_counter().year_fraction(start, end);
        let d1 = ts.discount(start, false)?;
        let d2 = ts.discount(end, false)?;
        Ok((d1 / d2 - 1.0) / span)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    fn latest_relevant_date(&self) -> Date {
        self.maturity_date
    }

    fn pillar_date(&self) -> Date {
        self.maturity_date
    }
}
