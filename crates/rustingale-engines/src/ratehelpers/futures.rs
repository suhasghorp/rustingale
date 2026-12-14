//! Ibor futures rate helper (`QuantLib::FuturesRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Quote, Real, Result, Time, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::FuturesType;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Asx, BusinessDayConvention, Calendar, Date, DayCounter, Imm, TimeUnit};

/// Helper for bootstrapping over the price of an Ibor future, quoted as 100
/// times one minus the futures rate.
///
/// The futures rate is the forward rate plus a convexity adjustment, such
/// as a [`FuturesConvAdjustmentQuote`](crate::quotes::FuturesConvAdjustmentQuote);
/// `None` is no adjustment.
#[derive(Clone)]
pub struct FuturesRateHelper {
    price: Arc<dyn Quote>,
    convexity_adjustment: Option<Arc<dyn Quote>>,
    earliest_date: Date,
    maturity_date: Date,
    year_fraction: Time,
}

impl std::fmt::Debug for FuturesRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FuturesRateHelper")
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("year_fraction", &self.year_fraction)
            .finish_non_exhaustive()
    }
}

/// Checks that a future of type `futures_type` can start on `date`.
fn check_date(date: Date, futures_type: FuturesType) -> Result<()> {
    match futures_type {
        FuturesType::Imm => ql_require!(
            Imm::is_imm_date(date, false),
            "{date} is not a valid IMM date"
        ),
        FuturesType::Asx => ql_require!(
            Asx::is_asx_date(date, false),
            "{date} is not a valid ASX date"
        ),
        FuturesType::Custom => {}
    }
    Ok(())
}

impl FuturesRateHelper {
    /// Helper on a rate from `ibor_start_date` over `length_in_months`.
    ///
    /// # Errors
    /// Returns an error if a future of type `futures_type` cannot start on
    /// `ibor_start_date`, or if the end date cannot be computed.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn from_length(
        price: Arc<dyn Quote>,
        ibor_start_date: Date,
        length_in_months: Natural,
        calendar: &Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        day_counter: &DayCounter,
        convexity_adjustment: Option<Arc<dyn Quote>>,
        futures_type: FuturesType,
    ) -> Result<Self> {
        let months = length_in_months.try_into().map_err(|_| {
            QlError::InvalidArgument(format!("too many months ({length_in_months})"))
        })?;
        let end = calendar.advance(
            ibor_start_date,
            months,
            TimeUnit::Months,
            convention,
            end_of_month,
        )?;
        Self::with_dates(
            price,
            ibor_start_date,
            end,
            day_counter,
            convexity_adjustment,
            futures_type,
        )
    }

    /// Helper on a rate from `ibor_start_date` to `ibor_end_date`; `None`
    /// ends it on the third monthly IMM or ASX date after the start.
    ///
    /// # Errors
    /// Returns an error if a future of type `futures_type` cannot start on
    /// `ibor_start_date`, if the end date is not after it, or if a custom
    /// future is given no end date.
    pub fn from_dates(
        price: Arc<dyn Quote>,
        ibor_start_date: Date,
        ibor_end_date: Option<Date>,
        day_counter: &DayCounter,
        convexity_adjustment: Option<Arc<dyn Quote>>,
        futures_type: FuturesType,
    ) -> Result<Self> {
        check_date(ibor_start_date, futures_type)?;
        let end = match (ibor_end_date, futures_type) {
            (Some(end), _) => end,
            (None, FuturesType::Imm) => {
                (0..3).try_fold(ibor_start_date, |date, _| Imm::next_date(date, false))?
            }
            (None, FuturesType::Asx) => {
                (0..3).try_fold(ibor_start_date, |date, _| Asx::next_date(date, false))?
            }
            (None, FuturesType::Custom) => {
                return Err(QlError::InvalidArgument(
                    "a custom future needs an end date".into(),
                ));
            }
        };
        Self::with_dates(
            price,
            ibor_start_date,
            end,
            day_counter,
            convexity_adjustment,
            futures_type,
        )
    }

    /// Helper on a rate of `index` from `ibor_start_date`.
    ///
    /// # Errors
    /// Returns an error if a future of type `futures_type` cannot start on
    /// `ibor_start_date`, or if the end date cannot be computed.
    pub fn from_index(
        price: Arc<dyn Quote>,
        ibor_start_date: Date,
        index: &IborIndex,
        convexity_adjustment: Option<Arc<dyn Quote>>,
        futures_type: FuturesType,
    ) -> Result<Self> {
        let end = index.fixing_calendar().advance_period(
            ibor_start_date,
            index.tenor(),
            index.business_day_convention(),
            false,
        )?;
        Self::with_dates(
            price,
            ibor_start_date,
            end,
            index.day_counter(),
            convexity_adjustment,
            futures_type,
        )
    }

    fn with_dates(
        price: Arc<dyn Quote>,
        start: Date,
        end: Date,
        day_counter: &DayCounter,
        convexity_adjustment: Option<Arc<dyn Quote>>,
        futures_type: FuturesType,
    ) -> Result<Self> {
        check_date(start, futures_type)?;
        ql_require!(
            end > start,
            "end date ({end}) must be greater than start date ({start})"
        );
        Ok(Self {
            price,
            convexity_adjustment,
            earliest_date: start,
            maturity_date: end,
            year_fraction: day_counter.year_fraction_with_ref(start, end, Some(start), Some(end)),
        })
    }

    /// The convexity adjustment: the futures rate minus the forward rate.
    ///
    /// # Errors
    /// Returns an error if its quote is invalid.
    pub fn convexity_adjustment(&self) -> Result<Real> {
        self.convexity_adjustment
            .as_ref()
            .map_or(Ok(0.0), Quote::value)
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for FuturesRateHelper {
    fn quote(&self) -> Result<Real> {
        self.price.value()
    }

    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let growth =
            ts.discount(self.earliest_date, false)? / ts.discount(self.maturity_date, false)?;
        let forward_rate = (growth - 1.0) / self.year_fraction;
        Ok(100.0 * (1.0 - (forward_rate + self.convexity_adjustment()?)))
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.maturity_date
    }
}
