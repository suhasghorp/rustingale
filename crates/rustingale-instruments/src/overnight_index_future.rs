//! Future on a compounded or averaged overnight rate
//! (`ql/instruments/overnightindexfuture.{hpp,cpp}`).

use std::cmp::Ordering;
use std::sync::Arc;

use rustingale_core::{Compounding, QlError, Quote, Rate, Real, Result};
use rustingale_indexes::{Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_time::{
    BusinessDayConvention, Date, Frequency, Month, Period, TimeUnit, Weekday, Year,
};

use crate::instrument::Instrument;

/// A future on the overnight rate compounded (or averaged) from its value
/// date to its maturity, quoted as `100 × (1 − rate − convexity adjustment)`
/// (`QuantLib::OvernightIndexFuture`).
///
/// C++ computes the price in the instrument itself; here
/// [`Self::npv`] takes the evaluation date, and the index's forwarding
/// curve and fixing history supply the rates.
#[derive(Clone)]
pub struct OvernightIndexFuture {
    overnight_index: Arc<OvernightIndex>,
    value_date: Date,
    maturity_date: Date,
    convexity_adjustment: Option<Arc<dyn Quote>>,
    averaging_method: RateAveragingType,
}

impl std::fmt::Debug for OvernightIndexFuture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OvernightIndexFuture")
            .field("index", &self.overnight_index.name())
            .field("value_date", &self.value_date)
            .field("maturity_date", &self.maturity_date)
            .field("averaging_method", &self.averaging_method)
            .finish_non_exhaustive()
    }
}

impl OvernightIndexFuture {
    /// A future on `overnight_index` compounded from `value_date` to
    /// `maturity_date`, without convexity adjustment.
    pub const fn new(
        overnight_index: Arc<OvernightIndex>,
        value_date: Date,
        maturity_date: Date,
    ) -> Self {
        Self {
            overnight_index,
            value_date,
            maturity_date,
            convexity_adjustment: None,
            averaging_method: RateAveragingType::Compound,
        }
    }

    /// A SOFR future on the reference period of `month` and `year`: the
    /// calendar month for a monthly contract, averaged, or the IMM period
    /// from the month's third Wednesday to the next quarter's for a
    /// quarterly one, compounded (C++ `SofrFutureRateHelper`'s dates).
    ///
    /// # Errors
    /// Returns "only monthly and quarterly SOFR futures accepted" for other
    /// frequencies.
    pub fn sofr(
        sofr: Arc<OvernightIndex>,
        month: Month,
        year: Year,
        frequency: Frequency,
    ) -> Result<Self> {
        let third_wednesday = |month, year| Date::nth_weekday(3, Weekday::Wednesday, month, year);
        let (value_date, maturity_date, averaging_method) = match frequency {
            Frequency::Monthly => {
                let start = Date::new(1, month, year)?;
                (start, start.end_of_month() + 1, RateAveragingType::Simple)
            }
            Frequency::Quarterly => {
                let start = third_wednesday(month, year)?;
                let next = start + Period::new(3, TimeUnit::Months);
                (
                    start,
                    third_wednesday(next.month(), next.year())?,
                    RateAveragingType::Compound,
                )
            }
            _ => {
                return Err(QlError::InvalidArgument(
                    "only monthly and quarterly SOFR futures accepted".into(),
                ));
            }
        };
        Ok(Self::new(sofr, value_date, maturity_date).with_averaging_method(averaging_method))
    }

    /// With a convexity adjustment, quoted as a rate.
    #[must_use]
    pub fn with_convexity_adjustment(mut self, adjustment: Arc<dyn Quote>) -> Self {
        self.convexity_adjustment = Some(adjustment);
        self
    }

    /// With the overnight rates compounded or averaged.
    #[must_use]
    pub const fn with_averaging_method(mut self, method: RateAveragingType) -> Self {
        self.averaging_method = method;
        self
    }

    /// The same future on `overnight_index`.
    #[must_use]
    pub fn with_overnight_index(mut self, overnight_index: Arc<OvernightIndex>) -> Self {
        self.overnight_index = overnight_index;
        self
    }

    /// The overnight index.
    pub const fn overnight_index(&self) -> &Arc<OvernightIndex> {
        &self.overnight_index
    }

    /// Start of the reference period.
    pub const fn value_date(&self) -> Date {
        self.value_date
    }

    /// End of the reference period.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    /// Compounded or averaged.
    pub const fn averaging_method(&self) -> RateAveragingType {
        self.averaging_method
    }

    /// The convexity adjustment, zero if none was given.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn convexity_adjustment(&self) -> Result<Real> {
        self.convexity_adjustment
            .as_ref()
            .map_or(Ok(0.0), Quote::value)
    }

    /// The price, `100 × (1 − rate − convexity adjustment)`.
    ///
    /// # Errors
    /// Returns an error if a past fixing is missing, if the index has no
    /// forwarding curve, or if the curve cannot be read.
    pub fn npv(&self, evaluation_date: Date) -> Result<Real> {
        let rate = self.convexity_adjustment()? + self.rate(evaluation_date)?;
        Ok(100.0 * (1.0 - rate))
    }

    /// The compounded or averaged rate over the reference period.
    ///
    /// # Errors
    /// See [`Self::npv`].
    pub fn rate(&self, evaluation_date: Date) -> Result<Rate> {
        match self.averaging_method {
            RateAveragingType::Simple => self.averaged_rate(evaluation_date),
            RateAveragingType::Compound => self.compounded_rate(evaluation_date),
            other => Err(QlError::InvalidArgument(format!(
                "unknown compounding convention ({other:?})"
            ))),
        }
    }

    fn past_fixing(&self, fixing_date: Date) -> Option<Real> {
        let index = &self.overnight_index;
        index
            .fixing_history()
            .past_fixing(&index.name(), fixing_date)
    }

    fn missing_fixing(&self, fixing_date: Date) -> QlError {
        QlError::InvalidOperation(format!(
            "missing rate on {fixing_date} for index {}",
            self.overnight_index.name()
        ))
    }

    fn forwarding_curve(
        &self,
    ) -> Result<&Arc<dyn rustingale_termstructures::yields::YieldTermStructure>> {
        self.overnight_index
            .forwarding_term_structure()
            .ok_or_else(|| {
                QlError::InvalidOperation(format!(
                    "null term structure set to this instance of {}",
                    self.overnight_index.name()
                ))
            })
    }

    fn averaged_rate(&self, today: Date) -> Result<Rate> {
        let index = &self.overnight_index;
        let calendar = index.fixing_calendar();
        let day_counter = index.day_counter();
        let mut sum = 0.0;
        let mut d1 = self.value_date;
        let mut fixing_date = calendar.adjust(d1, BusinessDayConvention::Preceding);
        while d1 < self.maturity_date {
            let d2 = calendar.advance(
                d1,
                1,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            let forward = || -> Result<Rate> {
                Ok(self
                    .forwarding_curve()?
                    .forward_rate(
                        fixing_date,
                        d2,
                        day_counter,
                        Compounding::Simple,
                        Frequency::Annual,
                        false,
                    )?
                    .rate())
            };
            let fixing = match fixing_date.cmp(&today) {
                Ordering::Less => self
                    .past_fixing(fixing_date)
                    .ok_or_else(|| self.missing_fixing(fixing_date))?,
                Ordering::Equal => match self.past_fixing(fixing_date) {
                    Some(fixing) => fixing,
                    None => forward()?,
                },
                Ordering::Greater => forward()?,
            };
            sum += fixing * day_counter.year_fraction(d1, d2.min(self.maturity_date));
            d1 = d2;
            fixing_date = d2;
        }
        Ok(sum / day_counter.year_fraction(self.value_date, self.maturity_date))
    }

    fn compounded_rate(&self, today: Date) -> Result<Rate> {
        let index = &self.overnight_index;
        let calendar = index.fixing_calendar();
        let day_counter = index.day_counter();
        let mut product = 1.0;
        let mut forward_discount_start = self.value_date;
        if today > self.value_date {
            let today = calendar.adjust(today, BusinessDayConvention::Following);
            forward_discount_start = today;
            let mut d1 = self.value_date;
            let mut fixing_date = calendar.adjust(d1, BusinessDayConvention::Preceding);
            while d1 < today {
                let rate = self
                    .past_fixing(fixing_date)
                    .ok_or_else(|| self.missing_fixing(fixing_date))?;
                let d2 = calendar.advance(
                    d1,
                    1,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                product *= 1.0 + rate * day_counter.year_fraction(d1, d2);
                d1 = d2;
                fixing_date = d2;
            }
            if today < self.maturity_date
                && let Some(rate) = self.past_fixing(today)
            {
                let tomorrow = calendar.advance(
                    today,
                    1,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                let accrual_end = tomorrow.min(self.maturity_date);
                product *= 1.0 + rate * day_counter.year_fraction(today, accrual_end);
                forward_discount_start = accrual_end;
            }
        }
        let curve = self.forwarding_curve()?;
        let forward_discount = curve.discount(self.maturity_date, false)?
            / curve.discount(forward_discount_start, false)?;
        product /= forward_discount;
        Ok((product - 1.0) / day_counter.year_fraction(self.value_date, self.maturity_date))
    }
}

impl Instrument for OvernightIndexFuture {
    /// Expired once the maturity date is reached (C++'s default for
    /// events on the evaluation date).
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date <= evaluation_date)
    }
}
