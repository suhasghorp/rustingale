//! Quotes that need a model or an engine (`ql/quotes/forwardswapquote`,
//! `ql/quotes/futuresconvadjustmentquote`).

use std::sync::Arc;

use rustingale_core::{Quote, Rate, Real, Result};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::{PricingEngine, VanillaSwap};
use rustingale_models::HullWhite;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Imm, Period, TimeUnit};

use crate::ratehelpers::fair_rate_with_spread;
use crate::swap::{underlying_swap, underlying_swap_engine};

/// The difference between a futures rate and the forward rate, in the
/// Hull-White model (`QuantLib::FuturesConvAdjustmentQuote`).
#[derive(Clone)]
pub struct FuturesConvAdjustmentQuote {
    day_counter: DayCounter,
    futures_date: Date,
    index_maturity_date: Date,
    futures_quote: Arc<dyn Quote>,
    volatility: Arc<dyn Quote>,
    mean_reversion: Arc<dyn Quote>,
    evaluation_date: Date,
}

impl std::fmt::Debug for FuturesConvAdjustmentQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FuturesConvAdjustmentQuote")
            .field("futures_date", &self.futures_date)
            .field("index_maturity_date", &self.index_maturity_date)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl FuturesConvAdjustmentQuote {
    /// Adjustment for a future on `index` expiring on `futures_date`, priced
    /// at `futures_quote`, with the model's `volatility` and
    /// `mean_reversion`.
    ///
    /// # Errors
    /// Returns an error if the index's maturity cannot be computed.
    pub fn new(
        index: &IborIndex,
        futures_date: Date,
        futures_quote: Arc<dyn Quote>,
        volatility: Arc<dyn Quote>,
        mean_reversion: Arc<dyn Quote>,
        evaluation_date: Date,
    ) -> Result<Self> {
        Ok(Self {
            day_counter: index.day_counter().clone(),
            futures_date,
            index_maturity_date: index.maturity_date(futures_date)?,
            futures_quote,
            volatility,
            mean_reversion,
            evaluation_date,
        })
    }

    /// As [`Self::new`], with the future given by its IMM code, such as
    /// `H7`: the next one after `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the code is not valid; see also [`Self::new`].
    pub fn from_imm_code(
        index: &IborIndex,
        imm_code: &str,
        futures_quote: Arc<dyn Quote>,
        volatility: Arc<dyn Quote>,
        mean_reversion: Arc<dyn Quote>,
        evaluation_date: Date,
    ) -> Result<Self> {
        Self::new(
            index,
            Imm::date(imm_code, evaluation_date)?,
            futures_quote,
            volatility,
            mean_reversion,
            evaluation_date,
        )
    }

    /// The price of the future.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn futures_value(&self) -> Result<Real> {
        self.futures_quote.value()
    }

    /// The model's volatility.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn volatility(&self) -> Result<Real> {
        self.volatility.value()
    }

    /// The model's mean reversion.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn mean_reversion(&self) -> Result<Real> {
        self.mean_reversion.value()
    }

    /// The date of the future.
    pub const fn imm_date(&self) -> Date {
        self.futures_date
    }
}

impl Quote for FuturesConvAdjustmentQuote {
    fn value(&self) -> Result<Real> {
        let time = |date| self.day_counter.year_fraction(self.evaluation_date, date);
        HullWhite::convexity_bias(
            self.futures_quote.value()?,
            time(self.futures_date),
            time(self.index_maturity_date),
            self.volatility.value()?,
            self.mean_reversion.value()?,
        )
    }

    fn is_valid(&self) -> bool {
        self.futures_quote.is_valid()
            && self.volatility.is_valid()
            && self.mean_reversion.is_valid()
    }
}

/// The fair rate of a forward-starting swap (`QuantLib::ForwardSwapQuote`).
#[derive(Clone)]
pub struct ForwardSwapQuote {
    swap_index: Arc<SwapIndex>,
    spread: Option<Arc<dyn Quote>>,
    evaluation_date: Date,
    value_date: Date,
    start_date: Date,
    fixing_date: Date,
    swap: VanillaSwap,
}

impl std::fmt::Debug for ForwardSwapQuote {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardSwapQuote")
            .field("swap_index", &self.swap_index.name())
            .field("value_date", &self.value_date)
            .field("start_date", &self.start_date)
            .field("fixing_date", &self.fixing_date)
            .finish_non_exhaustive()
    }
}

impl ForwardSwapQuote {
    /// Quote of the swap of `swap_index` starting `forward_start` after the
    /// spot date of `evaluation_date`, with `spread` added to its floating
    /// leg.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn new(
        swap_index: Arc<SwapIndex>,
        spread: Option<Arc<dyn Quote>>,
        forward_start: Period,
        evaluation_date: Date,
    ) -> Result<Self> {
        let calendar = swap_index.fixing_calendar();
        let value_date = calendar.advance(
            evaluation_date,
            swap_index.fixing_days().try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let start_date = calendar.advance_period(
            value_date,
            forward_start,
            BusinessDayConvention::Following,
            false,
        )?;
        let fixing_date = swap_index.fixing_date(start_date)?;
        Ok(Self {
            swap: underlying_swap(&swap_index, fixing_date, evaluation_date)?,
            swap_index,
            spread,
            evaluation_date,
            value_date,
            start_date,
            fixing_date,
        })
    }

    /// The spot date.
    pub const fn value_date(&self) -> Date {
        self.value_date
    }

    /// The start date of the swap.
    pub const fn start_date(&self) -> Date {
        self.start_date
    }

    /// The fixing date of the swap rate.
    pub const fn fixing_date(&self) -> Date {
        self.fixing_date
    }

    fn fair_rate(&self, spread: Real) -> Result<Rate> {
        let results = underlying_swap_engine(&self.swap_index, self.evaluation_date)?
            .calculate(&self.swap)?;
        fair_rate_with_spread(&results, spread)
    }
}

impl Quote for ForwardSwapQuote {
    fn value(&self) -> Result<Real> {
        self.fair_rate(self.spread.as_ref().map_or(Ok(0.0), Quote::value)?)
    }

    /// Whether the swap can be priced and the spread, if any, is valid.
    fn is_valid(&self) -> bool {
        self.spread.as_ref().is_none_or(Quote::is_valid) && self.fair_rate(0.0).is_ok()
    }
}
