//! Multiple-resets swap rate helper (`QuantLib::MultipleResetsSwapRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Quote, Real, Result, Size, Spread};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, RateAveragingType};
use rustingale_instruments::{MultipleResetsSwap, PricingEngine};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Frequency, Period};

use super::curve_snapshot;
use crate::swap::{DiscountingSwapEngine, MakeMultipleResetsSwap};

/// Helper for bootstrapping over the fair rate of a multiple-resets swap;
/// its pillar is the latest relevant date.
#[derive(Clone)]
pub struct MultipleResetsSwapRateHelper {
    quote: Arc<dyn Quote>,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    evaluation_date: Date,
    swap: MultipleResetsSwap,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
}

impl std::fmt::Debug for MultipleResetsSwapRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultipleResetsSwapRateHelper")
            .field("index", &self.swap.terms().ibor_index.name())
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("latest_relevant_date", &self.latest_relevant_date)
            .finish_non_exhaustive()
    }
}

impl MultipleResetsSwapRateHelper {
    /// Helper quoting the fixed rate `quote` of a `tenor` swap on
    /// `ibor_index` starting `settlement_days` after `evaluation_date`, with
    /// `resets_per_coupon` resets per floating coupon and C++'s defaults:
    /// discounting on the curve being bootstrapped, compounded resets, no
    /// spread, the fixed leg paying with the floating one on the index's day
    /// counter. See [`Self::with_conventions`] for the rest.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn new(
        settlement_days: Natural,
        tenor: Period,
        quote: Arc<dyn Quote>,
        ibor_index: Arc<IborIndex>,
        resets_per_coupon: Size,
        evaluation_date: Date,
    ) -> Result<Self> {
        let make =
            MakeMultipleResetsSwap::new(tenor, ibor_index, resets_per_coupon, evaluation_date)
                .with_settlement_days(settlement_days);
        Self::from_builder(quote, &make, None, evaluation_date)
    }

    /// Helper with every C++ argument.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn with_conventions(
        settlement_days: Natural,
        tenor: Period,
        quote: Arc<dyn Quote>,
        ibor_index: Arc<IborIndex>,
        resets_per_coupon: Size,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        averaging_method: RateAveragingType,
        spread: Spread,
        fixed_frequency: Option<Frequency>,
        fixed_day_count: Option<DayCounter>,
        fixed_convention: BusinessDayConvention,
        evaluation_date: Date,
    ) -> Result<Self> {
        let mut make =
            MakeMultipleResetsSwap::new(tenor, ibor_index, resets_per_coupon, evaluation_date)
                .with_settlement_days(settlement_days)
                .with_fixed_leg_convention(fixed_convention)
                .with_floating_leg_spread(spread)
                .with_averaging_method(averaging_method);
        if let Some(frequency) = fixed_frequency {
            make = make.with_fixed_leg_frequency(frequency);
        }
        if let Some(day_count) = fixed_day_count {
            make = make.with_fixed_leg_day_count(day_count);
        }
        Self::from_builder(quote, &make, discount_curve, evaluation_date)
    }

    fn from_builder(
        quote: Arc<dyn Quote>,
        make: &MakeMultipleResetsSwap,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let swap = make.clone().with_fixed_rate(0.0).build()?;
        let earliest_date = swap.start_date()?;
        let maturity_date = swap.maturity_date()?;
        let index = &swap.terms().ibor_index;
        let last_fixing_date = swap
            .floating_leg()
            .last()
            .and_then(|cf| cf.as_floating_coupon())
            .ok_or_else(|| QlError::InvalidOperation("multiple-resets coupon expected".into()))?
            .fixing_date()?;
        let last_fixing_end = index.maturity_date(index.value_date(last_fixing_date)?)?;
        let last_payment =
            |leg: &[Arc<dyn rustingale_cashflows::CashFlow>]| leg.last().map(|cf| cf.date());
        let latest_relevant_date = last_payment(swap.fixed_leg())
            .max(last_payment(swap.floating_leg()))
            .ok_or_else(|| QlError::InvalidOperation("empty swap legs".into()))?
            .max(last_fixing_end);
        Ok(Self {
            quote,
            discount_curve,
            evaluation_date,
            swap,
            earliest_date,
            maturity_date,
            latest_relevant_date,
        })
    }

    /// The helper's swap, struck at zero, with the index as given.
    pub const fn swap(&self) -> &MultipleResetsSwap {
        &self.swap
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for MultipleResetsSwapRateHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    /// The swap's fair rate with the index forecasting on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let curve = curve_snapshot(ts)?;
        let mut terms = self.swap.terms().clone();
        terms.ibor_index = Arc::new(
            terms
                .ibor_index
                .clone_with_forwarding(Some(Arc::clone(&curve))),
        );
        let swap = MultipleResetsSwap::new(terms)?;
        let discount = self.discount_curve.clone().unwrap_or(curve);
        let results =
            DiscountingSwapEngine::new(discount, self.evaluation_date).calculate(&swap)?;
        swap.fair_rate(&results)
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
        self.latest_relevant_date
    }

    fn latest_date(&self) -> Date {
        self.latest_relevant_date
    }
}
