//! Statistics of the past changes of some rates
//! (`ql/models/marketmodels/historicalratesanalysis.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Rate, Result, ql_require};
use rustingale_indexes::InterestRateIndex;
use rustingale_math::statistics::SequenceStatistics;
use rustingale_time::{BusinessDayConvention, Calendar, Date, Period, TimeUnit};

/// The dates on which a history is sampled: the first business day after `start`, then
/// every `step`, up to `end`.
///
/// # Errors
/// Returns an error if `step` doesn't move forward.
pub fn sampling_dates(
    calendar: &Calendar,
    start: Date,
    end: Date,
    step: Period,
) -> Result<Vec<Date>> {
    let following = BusinessDayConvention::Following;
    let mut date = calendar.advance(start, 1, TimeUnit::Days, following, false)?;
    let mut dates = Vec::new();
    while date <= end {
        dates.push(date);
        let next = calendar.advance_period(date, step, following, false)?;
        ql_require!(next > date, "the step must be positive");
        date = next;
    }
    Ok(dates)
}

/// Statistics of relative changes between consecutive samples.
#[derive(Debug, Clone)]
pub struct RelativeChanges {
    statistics: SequenceStatistics,
    previous: Option<Vec<Rate>>,
}

impl RelativeChanges {
    /// No changes yet of `dimension` rates.
    pub fn new(dimension: usize) -> Self {
        Self {
            statistics: SequenceStatistics::new(dimension),
            previous: None,
        }
    }

    /// Adds the change from the last sample given, if any, to this one.
    ///
    /// # Errors
    /// Returns an error if the number of rates is not the dimension.
    pub fn add(&mut self, sample: Vec<Rate>) -> Result<()> {
        if let Some(previous) = &self.previous {
            let change: Vec<_> = sample
                .iter()
                .zip(previous)
                .map(|(new, old)| new / old - 1.0)
                .collect();
            self.statistics.add(&change)?;
        }
        self.previous = Some(sample);
        Ok(())
    }

    /// The statistics.
    pub fn into_statistics(self) -> SequenceStatistics {
        self.statistics
    }
}

/// Statistics of the relative changes of several indexes' fixings
/// (`QuantLib::HistoricalRatesAnalysis`).
#[derive(Debug, Clone)]
#[doc(alias = "historicalRatesAnalysis")]
pub struct HistoricalRatesAnalysis {
    statistics: SequenceStatistics,
    skipped_dates: Vec<(Date, QlError)>,
}

impl HistoricalRatesAnalysis {
    /// Samples the past fixings of `indexes` every `step`, from the first business day
    /// after `start_date` to `end_date`, on the calendar of the first index.
    ///
    /// A date on which an index has no fixing is skipped; the next change is then the one
    /// since the last date used.
    ///
    /// # Errors
    /// Returns an error if there are no indexes or `step` is not positive.
    pub fn new(
        start_date: Date,
        end_date: Date,
        step: Period,
        indexes: &[Arc<dyn InterestRateIndex>],
    ) -> Result<Self> {
        let Some(first) = indexes.first() else {
            return Err(QlError::InvalidArgument("no indexes given".into()));
        };
        let mut changes = RelativeChanges::new(indexes.len());
        let mut skipped_dates = Vec::new();
        for date in sampling_dates(&first.fixing_calendar(), start_date, end_date, step)? {
            let sample: Result<Vec<Rate>> = indexes
                .iter()
                .map(|index| past_fixing(index.as_ref(), date))
                .collect();
            match sample {
                Ok(sample) => changes.add(sample)?,
                Err(error) => skipped_dates.push((date, error)),
            }
        }
        Ok(Self {
            statistics: changes.into_statistics(),
            skipped_dates,
        })
    }

    /// Statistics of the relative changes, one dimension for each index.
    pub const fn statistics(&self) -> &SequenceStatistics {
        &self.statistics
    }

    /// The dates skipped, with the reason.
    pub fn skipped_dates(&self) -> &[(Date, QlError)] {
        &self.skipped_dates
    }
}

/// The fixing of `index` stored for `date`.
///
/// # Errors
/// Returns an error if there is none.
pub fn past_fixing(index: &dyn InterestRateIndex, date: Date) -> Result<Rate> {
    index.past_fixing(date)?.ok_or_else(|| {
        QlError::InvalidOperation(format!("Missing {} fixing for {date}", index.name()))
    })
}
