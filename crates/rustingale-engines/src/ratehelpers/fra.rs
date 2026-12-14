//! Forward-rate-agreement rate helper (`QuantLib::FraRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Quote, Real, Result, Time, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Date, Imm, Period, TimeUnit};

/// When a [`FraRateHelper`]'s accrual starts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FraStart {
    /// This long after the spot date, for the index's tenor.
    Period(Period),
    /// From the `start`-th to the `end`-th IMM date after the spot date.
    Imm {
        /// IMM dates to the start.
        start: Natural,
        /// IMM dates to the end.
        end: Natural,
    },
    /// Between fixed dates.
    Dates {
        /// Start date.
        start: Date,
        /// End date.
        end: Date,
    },
}

/// The optional arguments of a [`FraRateHelper`], with C++'s defaults.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FraHelperOptions {
    /// Which date becomes the curve's pillar.
    pub pillar: PillarChoice,
    /// The pillar under [`PillarChoice::CustomDate`].
    pub custom_pillar_date: Option<Date>,
    /// Quote the index fixing (`true`) or the par rate over the accrual.
    pub use_indexed_coupon: bool,
}

impl Default for FraHelperOptions {
    fn default() -> Self {
        Self {
            pillar: PillarChoice::LastRelevantDate,
            custom_pillar_date: None,
            use_indexed_coupon: true,
        }
    }
}

/// Helper for bootstrapping over a FRA rate.
#[derive(Clone)]
pub struct FraRateHelper {
    quote: Arc<dyn Quote>,
    index: IborIndex,
    use_indexed_coupon: bool,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
    pillar_date: Date,
    fixing_date: Date,
    /// The accrual's year fraction, for the par rate.
    spanning_time: Time,
}

impl std::fmt::Debug for FraRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FraRateHelper")
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("pillar_date", &self.pillar_date)
            .field("use_indexed_coupon", &self.use_indexed_coupon)
            .finish_non_exhaustive()
    }
}

fn nth_imm_date(as_of: Date, n: Natural) -> Result<Date> {
    (0..n).try_fold(as_of, |imm, _| Imm::next_date(imm, true))
}

impl FraRateHelper {
    /// Helper quoting `quote` for a FRA on `index` starting as `start`
    /// says, traded on `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the dates cannot be computed, or if a custom
    /// pillar date is missing or outside the instrument's dates.
    pub fn new(
        quote: Arc<dyn Quote>,
        start: FraStart,
        index: &IborIndex,
        options: FraHelperOptions,
        evaluation_date: Date,
    ) -> Result<Self> {
        let calendar = index.fixing_calendar();
        let spot = || {
            calendar.advance(
                evaluation_date,
                index.fixing_days().try_into().unwrap_or(i32::MAX),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
        };
        let (earliest_date, maturity_date) = match start {
            FraStart::Period(to_start) => {
                let spot = spot()?;
                let advance = |period: Period| {
                    calendar.advance_period(
                        spot,
                        period,
                        index.business_day_convention(),
                        index.end_of_month(),
                    )
                };
                (advance(to_start)?, advance(to_start + index.tenor())?)
            }
            FraStart::Imm { start, end } => {
                let spot = spot()?;
                let adjust = |date: Date| calendar.adjust(date, BusinessDayConvention::Following);
                (
                    adjust(nth_imm_date(spot, start)?),
                    adjust(nth_imm_date(spot, end)?),
                )
            }
            FraStart::Dates { start, end } => (start, end),
        };
        let (latest_relevant_date, spanning_time) = if options.use_indexed_coupon {
            (index.maturity_date(earliest_date)?, 0.0)
        } else {
            (
                maturity_date,
                index
                    .day_counter()
                    .year_fraction(earliest_date, maturity_date),
            )
        };
        let pillar_date = super::pillar_date(
            options.pillar,
            options.custom_pillar_date,
            earliest_date,
            maturity_date,
            latest_relevant_date,
        )?;
        Ok(Self {
            quote,
            fixing_date: index.fixing_date(earliest_date)?,
            index: index.clone(),
            use_indexed_coupon: options.use_indexed_coupon,
            earliest_date,
            maturity_date,
            latest_relevant_date,
            pillar_date,
            spanning_time,
        })
    }

    /// Helper on a FRA from `months_to_start` to `months_to_end` months
    /// after the spot date with the given conventions ("no-fix" index).
    ///
    /// # Errors
    /// Returns an error unless `months_to_end > months_to_start`; see also
    /// [`Self::new`].
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn from_months(
        quote: Arc<dyn Quote>,
        months_to_start: Natural,
        months_to_end: Natural,
        fixing_days: Natural,
        calendar: rustingale_time::Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: rustingale_time::DayCounter,
        options: FraHelperOptions,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            months_to_end > months_to_start,
            "monthsToEnd ({months_to_end}) must be grater than monthsToStart ({months_to_start})"
        );
        let months = |n: Natural| -> Result<i32> {
            n.try_into()
                .map_err(|_| QlError::InvalidArgument(format!("too many months ({n})")))
        };
        let index = super::no_fix_index(
            Period::new(months(months_to_end - months_to_start)?, TimeUnit::Months),
            fixing_days,
            calendar,
            convention,
            end_of_month,
            day_counter,
        );
        Self::new(
            quote,
            FraStart::Period(Period::new(months(months_to_start)?, TimeUnit::Months)),
            &index,
            options,
            evaluation_date,
        )
    }

    /// The fixing date of the FRA's rate.
    pub const fn fixing_date(&self) -> Date {
        self.fixing_date
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for FraRateHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    /// The index fixing forecast on `ts` (even today's), or the par rate
    /// over the accrual.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let (start, end, span) = if self.use_indexed_coupon {
            let start = self.index.value_date(self.fixing_date)?;
            let end = self.index.maturity_date(start)?;
            (
                start,
                end,
                self.index.day_counter().year_fraction(start, end),
            )
        } else {
            (self.earliest_date, self.maturity_date, self.spanning_time)
        };
        Ok((ts.discount(start, false)? / ts.discount(end, false)? - 1.0) / span)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    fn latest_relevant_date(&self) -> Date {
        self.latest_relevant_date
    }

    fn pillar_date(&self) -> Date {
        self.pillar_date
    }

    fn latest_date(&self) -> Date {
        self.pillar_date
    }
}
