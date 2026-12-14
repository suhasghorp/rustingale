//! Builder of market-standard overnight-indexed swaps
//! (`ql/instruments/makeois.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_instruments::{
    OvernightIndexedSwap, OvernightIndexedSwapTerms, PricingEngine, SwapResults, SwapType,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, TimeUnit, allows_end_of_month,
};

use super::DiscountingSwapEngine;

/// A shared engine pricing overnight-indexed swaps.
pub type OvernightIndexedSwapEngine =
    Arc<dyn PricingEngine<OvernightIndexedSwap, Results = SwapResults> + Send + Sync>;

/// Builds an [`OvernightIndexedSwap`] with market conventions
/// (`QuantLib::MakeOIS`).
///
/// The evaluation date stands in for C++'s global one: the spot date is
/// derived from it. Without settlement days the spot lag is 0 for SONIA, 1
/// for CORRA and 2 otherwise (C++ checks the index type; here its family
/// name). Unless an end-of-month flag is set, both legs and the maturity
/// follow the month end when the start date is one. Without an explicit
/// fixed rate the swap is struck at par, as priced by
/// [`Self::pricing_engine`].
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent C++ MakeOIS builder flags"
)]
pub struct MakeOis {
    swap_tenor: Option<Period>,
    overnight_index: Arc<OvernightIndex>,
    evaluation_date: Date,
    fixed_rate: Option<Rate>,
    forward_start: Period,
    settlement_days: Option<Natural>,
    effective_date: Option<Date>,
    termination_date: Option<Date>,
    fixed_calendar: Calendar,
    overnight_calendar: Calendar,
    settlement_calendar: Option<Calendar>,
    fixed_payment_frequency: Frequency,
    overnight_payment_frequency: Frequency,
    payment_calendar: Option<Calendar>,
    payment_adjustment: BusinessDayConvention,
    payment_lag: Integer,
    fixed_convention: BusinessDayConvention,
    fixed_termination_date_convention: BusinessDayConvention,
    overnight_convention: BusinessDayConvention,
    overnight_termination_date_convention: BusinessDayConvention,
    fixed_rule: DateGenerationRule,
    overnight_rule: DateGenerationRule,
    fixed_end_of_month: bool,
    overnight_end_of_month: bool,
    is_default_eom: bool,
    maturity_end_of_month: Option<bool>,
    swap_type: SwapType,
    nominal: Real,
    overnight_spread: Spread,
    fixed_day_count: DayCounter,
    engine: Option<OvernightIndexedSwapEngine>,
    telescopic_value_dates: bool,
    averaging_method: RateAveragingType,
    lookback_days: Option<Natural>,
    lockout_days: Natural,
    apply_observation_shift: bool,
    rounding_precision: Option<Integer>,
}

impl std::fmt::Debug for MakeOis {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeOis")
            .field("swap_tenor", &self.swap_tenor)
            .field("index", &self.overnight_index.name())
            .field("evaluation_date", &self.evaluation_date)
            .field("fixed_rate", &self.fixed_rate)
            .field("effective_date", &self.effective_date)
            .field("termination_date", &self.termination_date)
            .field("swap_type", &self.swap_type)
            .field("nominal", &self.nominal)
            .finish_non_exhaustive()
    }
}

impl MakeOis {
    /// A `swap_tenor` swap on `overnight_index`, traded on `evaluation_date`.
    pub fn new(
        swap_tenor: Period,
        overnight_index: Arc<OvernightIndex>,
        evaluation_date: Date,
    ) -> Self {
        let calendar = overnight_index.fixing_calendar();
        Self {
            swap_tenor: Some(swap_tenor),
            evaluation_date,
            fixed_rate: None,
            forward_start: Period::new(0, TimeUnit::Days),
            settlement_days: None,
            effective_date: None,
            termination_date: None,
            fixed_calendar: calendar.clone(),
            overnight_calendar: calendar,
            settlement_calendar: None,
            fixed_payment_frequency: Frequency::Annual,
            overnight_payment_frequency: Frequency::Annual,
            payment_calendar: None,
            payment_adjustment: BusinessDayConvention::Following,
            payment_lag: 0,
            fixed_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_termination_date_convention: BusinessDayConvention::ModifiedFollowing,
            overnight_convention: BusinessDayConvention::ModifiedFollowing,
            overnight_termination_date_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_rule: DateGenerationRule::Backward,
            overnight_rule: DateGenerationRule::Backward,
            fixed_end_of_month: false,
            overnight_end_of_month: false,
            is_default_eom: true,
            maturity_end_of_month: None,
            swap_type: SwapType::Payer,
            nominal: 1.0,
            overnight_spread: 0.0,
            fixed_day_count: overnight_index.day_counter().clone(),
            engine: None,
            telescopic_value_dates: false,
            averaging_method: RateAveragingType::Compound,
            lookback_days: None,
            lockout_days: 0,
            apply_observation_shift: false,
            rounding_precision: None,
            overnight_index,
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
        /// Start the swap this long after the spot date.
        with_forward_start, forward_start: Period
    );
    setter!(
        /// Settlement days from the evaluation date to the spot date.
        with_settlement_days, settlement_days: Natural
    );
    setter!(
        /// Calendar counting the settlement days; defaults to the overnight
        /// calendar.
        with_settlement_calendar, settlement_calendar: Calendar
    );
    setter!(
        /// Explicit start date.
        with_effective_date, effective_date: Date
    );

    /// Explicit end date; the swap tenor is then ignored.
    #[must_use]
    pub const fn with_termination_date(mut self, termination_date: Date) -> Self {
        self.termination_date = Some(termination_date);
        self.swap_tenor = None;
        self
    }

    /// Payment frequency of both legs.
    #[must_use]
    pub const fn with_payment_frequency(mut self, frequency: Frequency) -> Self {
        self.fixed_payment_frequency = frequency;
        self.overnight_payment_frequency = frequency;
        self
    }

    setter!(
        /// Fixed-leg payment frequency.
        with_fixed_leg_payment_frequency, fixed_payment_frequency: Frequency
    );
    setter!(
        /// Overnight-leg payment frequency.
        with_overnight_leg_payment_frequency, overnight_payment_frequency: Frequency
    );
    setter!(
        /// Payment calendar of both legs; defaults to each schedule's.
        with_payment_calendar, payment_calendar: Calendar
    );
    setter!(
        /// Payment convention of both legs.
        with_payment_adjustment, payment_adjustment: BusinessDayConvention
    );
    setter!(
        /// Payment lag in business days.
        with_payment_lag, payment_lag: Integer
    );

    /// Date-generation rule of both legs.
    #[must_use]
    pub const fn with_rule(mut self, rule: DateGenerationRule) -> Self {
        self.fixed_rule = rule;
        self.overnight_rule = rule;
        self
    }

    setter!(
        /// Fixed-leg date-generation rule.
        with_fixed_leg_rule, fixed_rule: DateGenerationRule
    );
    setter!(
        /// Overnight-leg date-generation rule.
        with_overnight_leg_rule, overnight_rule: DateGenerationRule
    );

    /// Price with a [`DiscountingSwapEngine`] on `discount_curve`, excluding
    /// settlement-date flows.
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
        with_pricing_engine, engine: OvernightIndexedSwapEngine
    );
    setter!(
        /// Fixed-leg day counter; defaults to the index's.
        with_fixed_leg_day_count, fixed_day_count: DayCounter
    );

    /// Schedule calendar of both legs.
    #[must_use]
    pub fn with_calendar(mut self, calendar: Calendar) -> Self {
        self.fixed_calendar = calendar.clone();
        self.overnight_calendar = calendar;
        self
    }

    setter!(
        /// Fixed-leg calendar.
        with_fixed_leg_calendar, fixed_calendar: Calendar
    );
    setter!(
        /// Overnight-leg calendar.
        with_overnight_leg_calendar, overnight_calendar: Calendar
    );

    /// Schedule convention of both legs.
    #[must_use]
    pub const fn with_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.fixed_convention = convention;
        self.overnight_convention = convention;
        self
    }

    setter!(
        /// Fixed-leg convention.
        with_fixed_leg_convention, fixed_convention: BusinessDayConvention
    );
    setter!(
        /// Overnight-leg convention.
        with_overnight_leg_convention, overnight_convention: BusinessDayConvention
    );

    /// Termination-date convention of both legs.
    #[must_use]
    pub const fn with_termination_date_convention(
        mut self,
        convention: BusinessDayConvention,
    ) -> Self {
        self.fixed_termination_date_convention = convention;
        self.overnight_termination_date_convention = convention;
        self
    }

    setter!(
        /// Fixed-leg termination-date convention.
        with_fixed_leg_termination_date_convention,
        fixed_termination_date_convention: BusinessDayConvention
    );
    setter!(
        /// Overnight-leg termination-date convention.
        with_overnight_leg_termination_date_convention,
        overnight_termination_date_convention: BusinessDayConvention
    );

    /// End-of-month flag of both legs (turns off the month-end default).
    #[must_use]
    pub const fn with_end_of_month(mut self, flag: bool) -> Self {
        self.fixed_end_of_month = flag;
        self.overnight_end_of_month = flag;
        self.is_default_eom = false;
        self
    }

    /// Fixed-leg end-of-month flag (turns off the month-end default).
    #[must_use]
    pub const fn with_fixed_leg_end_of_month(mut self, flag: bool) -> Self {
        self.fixed_end_of_month = flag;
        self.is_default_eom = false;
        self
    }

    /// Overnight-leg end-of-month flag (turns off the month-end default).
    #[must_use]
    pub const fn with_overnight_leg_end_of_month(mut self, flag: bool) -> Self {
        self.overnight_end_of_month = flag;
        self.is_default_eom = false;
        self
    }

    /// Whether a swap starting at month end matures at month end (turns off
    /// the month-end default; otherwise follows the overnight-leg flag).
    #[must_use]
    pub const fn with_maturity_end_of_month(mut self, flag: bool) -> Self {
        self.maturity_end_of_month = Some(flag);
        self.is_default_eom = false;
        self
    }

    setter!(
        /// Spread over the overnight rate.
        with_overnight_leg_spread, overnight_spread: Spread
    );
    setter!(
        /// Telescopic value dates on the overnight coupons.
        with_telescopic_value_dates, telescopic_value_dates: bool
    );
    setter!(
        /// Compounded or arithmetic averaging.
        with_averaging_method, averaging_method: RateAveragingType
    );
    setter!(
        /// Lookback days.
        with_lookback_days, lookback_days: Natural
    );
    setter!(
        /// Lockout days.
        with_lockout_days, lockout_days: Natural
    );
    setter!(
        /// Shift the observation period by the lookback.
        with_observation_shift, apply_observation_shift: bool
    );
    setter!(
        /// Decimal places the compounded rate is rounded to.
        with_rounding_precision, rounding_precision: Option<Integer>
    );

    /// The engine the swap is priced with: the one given, or a
    /// [`DiscountingSwapEngine`] on the index's forwarding curve.
    ///
    /// # Errors
    /// Returns an error if no engine was given and the index has no
    /// forwarding curve.
    pub fn pricing_engine(&self) -> Result<OvernightIndexedSwapEngine> {
        if let Some(engine) = &self.engine {
            return Ok(Arc::clone(engine));
        }
        let curve = self
            .overnight_index
            .forwarding_term_structure()
            .ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    self.overnight_index.name()
                ))
            })?;
        Ok(Arc::new(DiscountingSwapEngine::new(
            Arc::clone(curve),
            self.evaluation_date,
        )))
    }

    fn start_date(&self) -> Result<Date> {
        if let Some(d) = self.effective_date {
            return Ok(d);
        }
        let settlement_days =
            self.settlement_days
                .unwrap_or_else(|| match self.overnight_index.family_name() {
                    "Sonia" => 0,
                    "CORRA" => 1,
                    _ => 2,
                });
        // settlement days count from the actual evaluation date, even when
        // it is not a business day
        let spot_date = self
            .settlement_calendar
            .as_ref()
            .unwrap_or(&self.overnight_calendar)
            .advance(
                self.evaluation_date,
                settlement_days.try_into().map_err(|_| {
                    QlError::InvalidArgument(format!(
                        "too many settlement days ({settlement_days})"
                    ))
                })?,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
        let start = spot_date + self.forward_start;
        let convention = if self.forward_start.length() < 0 {
            BusinessDayConvention::Preceding
        } else {
            BusinessDayConvention::Following
        };
        Ok(self.overnight_calendar.adjust(start, convention))
    }

    /// `(frequency, rule)` of a leg: a `Once` frequency or `Zero` rule makes
    /// both.
    fn leg_frequency_and_rule(
        frequency: Frequency,
        rule: DateGenerationRule,
    ) -> (Frequency, DateGenerationRule) {
        if frequency == Frequency::Once || rule == DateGenerationRule::Zero {
            (Frequency::Once, DateGenerationRule::Zero)
        } else {
            (frequency, rule)
        }
    }

    fn terms(
        &self,
        fixed_schedule: &Schedule,
        overnight_schedule: &Schedule,
        fixed_rate: Rate,
    ) -> OvernightIndexedSwapTerms {
        OvernightIndexedSwapTerms {
            swap_type: self.swap_type,
            fixed_nominals: vec![self.nominal],
            fixed_schedule: fixed_schedule.clone(),
            fixed_rate,
            fixed_day_count: self.fixed_day_count.clone(),
            overnight_nominals: vec![self.nominal],
            overnight_schedule: overnight_schedule.clone(),
            overnight_index: Arc::clone(&self.overnight_index),
            spread: self.overnight_spread,
            payment_lag: self.payment_lag,
            payment_adjustment: self.payment_adjustment,
            payment_calendar: self.payment_calendar.clone(),
            telescopic_value_dates: self.telescopic_value_dates,
            averaging_method: self.averaging_method,
            lookback_days: self.lookback_days,
            lockout_days: self.lockout_days,
            apply_observation_shift: self.apply_observation_shift,
            rounding_precision: self.rounding_precision,
            evaluation_date: Some(self.evaluation_date),
        }
    }

    /// The fixed and overnight schedules.
    ///
    /// # Errors
    /// Returns an error if both settlement days and an effective date were
    /// given, or if a schedule cannot be built.
    pub fn schedules(&self) -> Result<(Schedule, Schedule)> {
        ql_require!(
            self.effective_date.is_none() || self.settlement_days.is_none(),
            "cannot set both an explicit effective date and settlement days; use one or the other"
        );
        let start_date = self.start_date()?;
        let (fixed_end_of_month, overnight_end_of_month, maturity_end_of_month) =
            if self.is_default_eom {
                let eom = self.overnight_calendar.is_end_of_month(start_date);
                (eom, eom, eom)
            } else {
                (
                    self.fixed_end_of_month,
                    self.overnight_end_of_month,
                    self.maturity_end_of_month
                        .unwrap_or(self.overnight_end_of_month),
                )
            };
        let end_date = if let Some(d) = self.termination_date {
            d
        } else {
            let tenor = self.swap_tenor.unwrap_or_default();
            let end = start_date + tenor;
            if maturity_end_of_month
                && allows_end_of_month(tenor)
                && self.overnight_calendar.is_end_of_month(start_date)
            {
                self.overnight_calendar.end_of_month(end)
            } else {
                end
            }
        };
        let (fixed_frequency, fixed_rule) =
            Self::leg_frequency_and_rule(self.fixed_payment_frequency, self.fixed_rule);
        let (overnight_frequency, overnight_rule) =
            Self::leg_frequency_and_rule(self.overnight_payment_frequency, self.overnight_rule);
        let fixed_schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(fixed_frequency)?,
            self.fixed_calendar.clone(),
            self.fixed_convention,
            self.fixed_termination_date_convention,
            fixed_rule,
            fixed_end_of_month,
            None,
            None,
        )?;
        let overnight_schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(overnight_frequency)?,
            self.overnight_calendar.clone(),
            self.overnight_convention,
            self.overnight_termination_date_convention,
            overnight_rule,
            overnight_end_of_month,
            None,
            None,
        )?;
        Ok((fixed_schedule, overnight_schedule))
    }

    /// The swap.
    ///
    /// # Errors
    /// Returns an error if both settlement days and an effective date were
    /// given, if a schedule or leg cannot be built, or if the par rate cannot
    /// be computed.
    pub fn build(&self) -> Result<OvernightIndexedSwap> {
        let (fixed_schedule, overnight_schedule) = self.schedules()?;
        let fixed_rate = if let Some(rate) = self.fixed_rate {
            rate
        } else {
            // struck at par
            let par =
                OvernightIndexedSwap::new(self.terms(&fixed_schedule, &overnight_schedule, 0.0))?;
            let results = self.pricing_engine()?.calculate(&par)?;
            par.fair_rate(&results)?
        };
        OvernightIndexedSwap::new(self.terms(&fixed_schedule, &overnight_schedule, fixed_rate))
    }
}
