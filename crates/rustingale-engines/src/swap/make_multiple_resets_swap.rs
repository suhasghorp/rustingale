//! Builder of multiple-resets swaps
//! (`ql/instruments/makemultipleresetsswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Rate, Real, Result, Size, Spread, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, RateAveragingType};
use rustingale_instruments::{
    MultipleResetsSwap, MultipleResetsSwapTerms, PricingEngine, SwapResults, SwapType,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Frequency, Period, Schedule,
    TimeUnit,
};

use super::DiscountingSwapEngine;

/// A shared engine pricing multiple-resets swaps.
pub type MultipleResetsSwapEngine =
    Arc<dyn PricingEngine<MultipleResetsSwap, Results = SwapResults> + Send + Sync>;

/// Builds a [`MultipleResetsSwap`] of `tenor` whose floating coupons each
/// span `resets_per_coupon` resets of the index
/// (`QuantLib::MakeMultipleResetsSwap`).
///
/// The spot date is the index's fixing days (or the given settlement days)
/// after the evaluation date, adjusted first. Without an explicit fixed
/// rate the swap is struck at par, as priced by [`Self::pricing_engine`].
#[derive(Clone)]
pub struct MakeMultipleResetsSwap {
    tenor: Option<Period>,
    ibor_index: Arc<IborIndex>,
    resets_per_coupon: Size,
    evaluation_date: Date,
    fixed_rate: Option<Rate>,
    forward_start: Period,
    settlement_days: Option<Natural>,
    effective_date: Option<Date>,
    termination_date: Option<Date>,
    swap_type: SwapType,
    nominal: Real,
    fixed_frequency: Option<Frequency>,
    fixed_day_count: DayCounter,
    fixed_convention: BusinessDayConvention,
    spread: Spread,
    averaging_method: RateAveragingType,
    engine: Option<MultipleResetsSwapEngine>,
}

impl std::fmt::Debug for MakeMultipleResetsSwap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeMultipleResetsSwap")
            .field("tenor", &self.tenor)
            .field("index", &self.ibor_index.name())
            .field("resets_per_coupon", &self.resets_per_coupon)
            .field("evaluation_date", &self.evaluation_date)
            .field("fixed_rate", &self.fixed_rate)
            .finish_non_exhaustive()
    }
}

impl MakeMultipleResetsSwap {
    /// A `tenor` swap on `ibor_index` with `resets_per_coupon` resets per
    /// floating coupon, traded on `evaluation_date`.
    pub fn new(
        tenor: Period,
        ibor_index: Arc<IborIndex>,
        resets_per_coupon: Size,
        evaluation_date: Date,
    ) -> Self {
        Self {
            tenor: Some(tenor),
            fixed_day_count: ibor_index.day_counter().clone(),
            ibor_index,
            resets_per_coupon,
            evaluation_date,
            fixed_rate: None,
            forward_start: Period::new(0, TimeUnit::Days),
            settlement_days: None,
            effective_date: None,
            termination_date: None,
            swap_type: SwapType::Payer,
            nominal: 1.0,
            fixed_frequency: None,
            fixed_convention: BusinessDayConvention::ModifiedFollowing,
            spread: 0.0,
            averaging_method: RateAveragingType::Compound,
            engine: None,
        }
    }

    /// Receive (`true`) or pay (`false`) the fixed leg.
    #[must_use]
    pub const fn receive_fixed(mut self, flag: bool) -> Self {
        self.swap_type = if flag {
            SwapType::Receiver
        } else {
            SwapType::Payer
        };
        self
    }

    setter!(
        /// Payer or receiver.
        with_type, swap_type: SwapType
    );
    setter!(
        /// Notional of both legs.
        with_nominal, nominal: Real
    );
    setter!(
        /// The fixed rate; without it the swap is struck at par.
        with_fixed_rate, fixed_rate: Rate
    );
    setter!(
        /// Settlement days from the evaluation date to the spot date.
        with_settlement_days, settlement_days: Natural
    );
    setter!(
        /// Explicit start date.
        with_effective_date, effective_date: Date
    );
    setter!(
        /// Start the swap this long after the spot date.
        with_forward_start, forward_start: Period
    );

    /// Explicit end date; the tenor is then ignored.
    #[must_use]
    pub const fn with_termination_date(mut self, termination_date: Date) -> Self {
        self.termination_date = Some(termination_date);
        self.tenor = None;
        self
    }

    setter!(
        /// Fixed-leg frequency; defaults to the floating coupons'.
        with_fixed_leg_frequency, fixed_frequency: Frequency
    );
    setter!(
        /// Fixed-leg day counter; defaults to the index's.
        with_fixed_leg_day_count, fixed_day_count: DayCounter
    );
    setter!(
        /// Fixed-leg convention.
        with_fixed_leg_convention, fixed_convention: BusinessDayConvention
    );
    setter!(
        /// Spread over each reset rate.
        with_floating_leg_spread, spread: Spread
    );
    setter!(
        /// Compounded or averaged resets.
        with_averaging_method, averaging_method: RateAveragingType
    );

    /// Price with a [`DiscountingSwapEngine`] on `discount_curve`.
    #[must_use]
    pub fn with_discounting_term_structure(
        mut self,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        self.engine = Some(Arc::new(DiscountingSwapEngine::new(
            discount_curve,
            self.evaluation_date,
        )));
        self
    }

    setter!(
        /// The engine pricing the swap.
        with_pricing_engine, engine: MultipleResetsSwapEngine
    );

    /// The engine given, or a [`DiscountingSwapEngine`] on the index's
    /// forwarding curve.
    ///
    /// # Errors
    /// Returns an error if no engine was given and the index has no
    /// forwarding curve.
    pub fn pricing_engine(&self) -> Result<MultipleResetsSwapEngine> {
        if let Some(engine) = &self.engine {
            return Ok(Arc::clone(engine));
        }
        let curve = self.ibor_index.forwarding_term_structure().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                self.ibor_index.name()
            ))
        })?;
        Ok(Arc::new(DiscountingSwapEngine::new(
            Arc::clone(curve),
            self.evaluation_date,
        )))
    }

    /// The fixed and full reset schedules.
    ///
    /// # Errors
    /// Returns an error if both settlement days and an effective date were
    /// given, or if a schedule cannot be built.
    pub fn schedules(&self) -> Result<(Schedule, Schedule)> {
        ql_require!(
            self.effective_date.is_none() || self.settlement_days.is_none(),
            "withEffectiveDate and withSettlementDays are mutually exclusive"
        );
        let calendar = self.ibor_index.fixing_calendar();
        let convention = self.ibor_index.business_day_convention();
        let start_date = if let Some(d) = self.effective_date {
            d
        } else {
            let days = self
                .settlement_days
                .unwrap_or_else(|| self.ibor_index.fixing_days());
            let spot = calendar.advance(
                calendar.adjust(self.evaluation_date, BusinessDayConvention::Following),
                days.try_into().map_err(|_| {
                    QlError::InvalidArgument(format!("too many settlement days ({days})"))
                })?,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            let forward_convention = if self.forward_start.length() < 0 {
                BusinessDayConvention::Preceding
            } else {
                BusinessDayConvention::Following
            };
            calendar.advance_period(spot, self.forward_start, forward_convention, false)?
        };
        let end_date = match self.termination_date {
            Some(d) => d,
            None => start_date + self.tenor.unwrap_or_default(),
        };
        let reset_tenor = self.ibor_index.tenor();
        let fixed_frequency = if let Some(f) = self.fixed_frequency {
            f
        } else {
            // the floating coupons' frequency
            let resets = i32::try_from(self.resets_per_coupon)
                .map_err(|_| QlError::InvalidArgument("too many resets per coupon".into()))?;
            Period::new(resets * reset_tenor.length(), reset_tenor.units()).frequency()?
        };
        let fixed_schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(fixed_frequency)?,
            calendar.clone(),
            self.fixed_convention,
            self.fixed_convention,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;
        let full_reset_schedule = Schedule::new(
            start_date,
            end_date,
            reset_tenor,
            calendar,
            convention,
            convention,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;
        Ok((fixed_schedule, full_reset_schedule))
    }

    fn terms(
        &self,
        fixed_schedule: &Schedule,
        full_reset_schedule: &Schedule,
        fixed_rate: Rate,
    ) -> MultipleResetsSwapTerms {
        let mut terms = MultipleResetsSwapTerms::new(
            self.swap_type,
            self.nominal,
            fixed_schedule.clone(),
            fixed_rate,
            self.fixed_day_count.clone(),
            full_reset_schedule.clone(),
            Arc::clone(&self.ibor_index),
            self.resets_per_coupon,
        );
        terms.spread = self.spread;
        terms.averaging_method = self.averaging_method;
        terms
    }

    /// The swap.
    ///
    /// # Errors
    /// Returns an error if both settlement days and an effective date were
    /// given, if a schedule or leg cannot be built, or if the par rate cannot
    /// be computed.
    pub fn build(&self) -> Result<MultipleResetsSwap> {
        let (fixed_schedule, full_reset_schedule) = self.schedules()?;
        let fixed_rate = if let Some(rate) = self.fixed_rate {
            rate
        } else {
            // struck at par
            let par =
                MultipleResetsSwap::new(self.terms(&fixed_schedule, &full_reset_schedule, 0.0))?;
            let results = self.pricing_engine()?.calculate(&par)?;
            par.fair_rate(&results)?
        };
        MultipleResetsSwap::new(self.terms(&fixed_schedule, &full_reset_schedule, fixed_rate))
    }
}
