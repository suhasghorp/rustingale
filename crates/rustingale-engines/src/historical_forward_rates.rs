//! Statistics of the past changes of forward rates
//! (`ql/models/marketmodels/historicalforwardratesanalysis.hpp`).
//!
//! They are here rather than with the other market-model code because they bootstrap a
//! curve on deposits and swaps.

use std::sync::Arc;

use rustingale_core::{Compounding, QlError, Quote, Rate, Real, Result, SimpleQuote, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_math::interpolations::Interpolator;
use rustingale_math::statistics::SequenceStatistics;
use rustingale_models::marketmodels::historical_rates::{
    RelativeChanges, past_fixing, sampling_dates,
};
use rustingale_termstructures::bootstrap::{BootstrapHelper, IterativeBootstrap};
use rustingale_termstructures::yields::{
    PiecewiseYieldCurve, YieldBootstrapSolver, YieldBootstrapTrait, YieldTermStructure,
};
use rustingale_time::{Date, DayCounter, Frequency, Period};

use crate::ratehelpers::{DepositRateHelper, SwapRateHelper, SwapRateHelperTerms};

/// What a [`HistoricalForwardRatesAnalysis`] looks at.
#[derive(Clone)]
pub struct HistoricalForwardRatesTerms {
    /// The first sample is on the first business day after this one.
    pub start_date: Date,
    /// No sample is taken after this date.
    pub end_date: Date,
    /// Time between two samples.
    pub step: Period,
    /// Gives the forward rates' tenor and day counter, and the calendar of the samples.
    pub forward_index: Arc<dyn InterestRateIndex>,
    /// Time from each sample to the start of the first forward rate; the next ones start
    /// one tenor after another.
    pub initial_gap: Period,
    /// No forward rate starts later than this after the sample.
    pub horizon: Period,
    /// Indexes whose fixings are the curve's deposit rates.
    pub ibor_indexes: Vec<IborIndex>,
    /// Indexes whose fixings are the curve's swap rates.
    pub swap_indexes: Vec<SwapIndex>,
    /// Day counter of the curve.
    pub curve_day_counter: DayCounter,
    /// Accuracy of the bootstrap.
    pub curve_accuracy: Real,
}

impl std::fmt::Debug for HistoricalForwardRatesTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HistoricalForwardRatesTerms")
            .field("start_date", &self.start_date)
            .field("end_date", &self.end_date)
            .field("step", &self.step)
            .field("forward_index", &self.forward_index.name())
            .field("initial_gap", &self.initial_gap)
            .field("horizon", &self.horizon)
            .field("n_ibor_indexes", &self.ibor_indexes.len())
            .field("n_swap_indexes", &self.swap_indexes.len())
            .field("curve_day_counter", &self.curve_day_counter)
            .field("curve_accuracy", &self.curve_accuracy)
            .finish_non_exhaustive()
    }
}

impl HistoricalForwardRatesTerms {
    /// Start of each forward rate, as a time after the sample.
    fn fixing_periods(&self) -> Result<Vec<Period>> {
        let tenor = self.forward_index.tenor();
        let mut periods = Vec::new();
        let mut period = self.initial_gap;
        while period.try_cmp(&self.horizon)?.is_le() {
            periods.push(period);
            let next = period.checked_add(tenor)?;
            ql_require!(
                next.try_cmp(&period)?.is_gt(),
                "the index tenor must be positive"
            );
            period = next;
        }
        Ok(periods)
    }

    /// The fixings the curve is made of.
    fn quotes(&self, date: Date) -> Result<(Vec<Rate>, Vec<Rate>)> {
        let deposits = self.ibor_indexes.iter().map(|i| past_fixing(i, date));
        let swaps = self.swap_indexes.iter().map(|i| past_fixing(i, date));
        Ok((
            deposits.collect::<Result<_>>()?,
            swaps.collect::<Result<_>>()?,
        ))
    }

    /// The forward rates on the curve bootstrapped on the given quotes.
    fn forward_rates<I: Interpolator + Clone + 'static>(
        &self,
        date: Date,
        (deposits, swaps): &(Vec<Rate>, Vec<Rate>),
        fixing_periods: &[Period],
        curve_trait: YieldBootstrapTrait,
        interpolator: &I,
    ) -> Result<Vec<Rate>> {
        let quote = |rate: &Rate| -> Arc<dyn Quote> { Arc::new(SimpleQuote::new(*rate)) };
        let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
        for (index, rate) in self.ibor_indexes.iter().zip(deposits) {
            helpers.push(Arc::new(DepositRateHelper::new(
                quote(rate),
                index.tenor(),
                index.fixing_days(),
                index.fixing_calendar(),
                index.business_day_convention(),
                index.end_of_month(),
                index.day_counter().clone(),
                date,
            )?));
        }
        for (index, rate) in self.swap_indexes.iter().zip(swaps) {
            // The first floating rate of a swap fixes on the same day: use its fixing.
            let floating = self
                .ibor_indexes
                .iter()
                .find(|ibor| ibor.name() == index.ibor_index().name())
                .unwrap_or_else(|| index.ibor_index());
            helpers.push(Arc::new(SwapRateHelper::new(
                quote(rate),
                Arc::new(floating.clone()),
                SwapRateHelperTerms::from_swap_index(index)?,
                date,
            )?));
        }
        let curve = PiecewiseYieldCurve::from_reference_date(
            date,
            helpers,
            self.curve_day_counter.clone(),
            Vec::new(),
            Vec::new(),
            interpolator.clone(),
            curve_trait,
            YieldBootstrapSolver::Iterative(
                IterativeBootstrap::new().with_accuracy(self.curve_accuracy),
            ),
        )?;
        fixing_periods
            .iter()
            .map(|&period| {
                curve
                    .forward_rate_period(
                        date.checked_add_period(period)?,
                        self.forward_index.tenor(),
                        self.forward_index.day_counter(),
                        Compounding::Simple,
                        Frequency::Annual,
                        false,
                    )
                    .map(|rate| rate.rate())
            })
            .collect()
    }
}

/// Statistics of the relative changes of the forward rates at fixed times ahead, read off
/// curves bootstrapped on past fixings (`QuantLib::HistoricalForwardRatesAnalysis` and
/// `HistoricalForwardRatesAnalysisImpl`).
#[derive(Debug, Clone)]
#[doc(
    alias = "HistoricalForwardRatesAnalysisImpl",
    alias = "historicalForwardRatesAnalysis"
)]
pub struct HistoricalForwardRatesAnalysis {
    statistics: SequenceStatistics,
    fixing_periods: Vec<Period>,
    skipped_dates: Vec<(Date, QlError)>,
    failed_dates: Vec<(Date, QlError)>,
}

impl HistoricalForwardRatesAnalysis {
    /// Samples the forward rates on curves of the given trait and interpolation.
    ///
    /// A date on which a fixing is missing is skipped, and one whose curve or forward
    /// rates can't be found has failed; the next change is then the one since the last
    /// date used.
    ///
    /// # Errors
    /// Returns an error if the dates or periods can't be worked out.
    pub fn new<I: Interpolator + Clone + 'static>(
        terms: &HistoricalForwardRatesTerms,
        curve_trait: YieldBootstrapTrait,
        interpolator: &I,
    ) -> Result<Self> {
        let fixing_periods = terms.fixing_periods()?;
        let mut changes = RelativeChanges::new(fixing_periods.len());
        let mut skipped_dates = Vec::new();
        let mut failed_dates = Vec::new();
        for date in sampling_dates(
            &terms.forward_index.fixing_calendar(),
            terms.start_date,
            terms.end_date,
            terms.step,
        )? {
            let quotes = match terms.quotes(date) {
                Ok(quotes) => quotes,
                Err(error) => {
                    skipped_dates.push((date, error));
                    continue;
                }
            };
            match terms.forward_rates(date, &quotes, &fixing_periods, curve_trait, interpolator) {
                Ok(rates) => changes.add(rates)?,
                Err(error) => failed_dates.push((date, error)),
            }
        }
        Ok(Self {
            statistics: changes.into_statistics(),
            fixing_periods,
            skipped_dates,
            failed_dates,
        })
    }

    /// Statistics of the relative changes, one dimension for each forward rate.
    pub const fn statistics(&self) -> &SequenceStatistics {
        &self.statistics
    }

    /// Time from each sample to the start of each forward rate.
    pub fn fixing_periods(&self) -> &[Period] {
        &self.fixing_periods
    }

    /// The dates without all the fixings, with the reason.
    pub fn skipped_dates(&self) -> &[(Date, QlError)] {
        &self.skipped_dates
    }

    /// The dates whose forward rates couldn't be found, with the reason.
    pub fn failed_dates(&self) -> &[(Date, QlError)] {
        &self.failed_dates
    }
}
