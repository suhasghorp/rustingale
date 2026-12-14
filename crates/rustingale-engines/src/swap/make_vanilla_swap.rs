//! Builder of market-standard vanilla swaps (`ql/instruments/makevanillaswap.{hpp,cpp}`).
//!
//! It lives with the engines because, when no fixed rate is given, the swap is
//! struck at the fair rate an engine computes.

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{PricingEngine, SwapResults, SwapType, VanillaSwap, VanillaSwapTerms};
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
    TimeUnit, allows_end_of_month,
};

use super::DiscountingSwapEngine;

/// A shared engine pricing vanilla swaps.
pub type VanillaSwapEngine =
    Arc<dyn PricingEngine<VanillaSwap, Results = SwapResults> + Send + Sync>;

/// Builds a [`VanillaSwap`] with market conventions taken from its index and
/// currency (`QuantLib::MakeVanillaSwap`).
///
/// The evaluation date stands in for C++'s global one: the spot date is
/// derived from it. Without an explicit fixed rate the swap is struck at par,
/// as priced by [`Self::pricing_engine`].
#[derive(Clone)]
pub struct MakeVanillaSwap {
    swap_tenor: Option<Period>,
    ibor_index: Arc<IborIndex>,
    evaluation_date: Date,
    fixed_rate: Option<Rate>,
    forward_start: Period,
    settlement_days: Option<Natural>,
    effective_date: Option<Date>,
    termination_date: Option<Date>,
    fixed_calendar: Calendar,
    float_calendar: Calendar,
    settlement_calendar: Option<Calendar>,
    swap_type: SwapType,
    nominal: Real,
    fixed_tenor: Option<Period>,
    float_tenor: Period,
    fixed_convention: BusinessDayConvention,
    fixed_termination_date_convention: BusinessDayConvention,
    float_convention: BusinessDayConvention,
    float_termination_date_convention: BusinessDayConvention,
    fixed_rule: DateGenerationRule,
    float_rule: DateGenerationRule,
    fixed_end_of_month: bool,
    float_end_of_month: bool,
    maturity_end_of_month: Option<bool>,
    fixed_first_date: Option<Date>,
    fixed_next_to_last_date: Option<Date>,
    float_first_date: Option<Date>,
    float_next_to_last_date: Option<Date>,
    float_spread: Spread,
    fixed_day_count: Option<DayCounter>,
    float_day_count: DayCounter,
    use_indexed_coupons: Option<bool>,
    payment_convention: Option<BusinessDayConvention>,
    engine: Option<VanillaSwapEngine>,
}

impl std::fmt::Debug for MakeVanillaSwap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeVanillaSwap")
            .field("swap_tenor", &self.swap_tenor)
            .field("index", &self.ibor_index.name())
            .field("evaluation_date", &self.evaluation_date)
            .field("fixed_rate", &self.fixed_rate)
            .field("effective_date", &self.effective_date)
            .field("termination_date", &self.termination_date)
            .field("swap_type", &self.swap_type)
            .field("nominal", &self.nominal)
            .finish_non_exhaustive()
    }
}

impl MakeVanillaSwap {
    /// A `swap_tenor` swap on `ibor_index`, traded on `evaluation_date`.
    pub fn new(swap_tenor: Period, ibor_index: Arc<IborIndex>, evaluation_date: Date) -> Self {
        let calendar = ibor_index.fixing_calendar();
        let convention = ibor_index.business_day_convention();
        Self {
            swap_tenor: Some(swap_tenor),
            evaluation_date,
            fixed_rate: None,
            forward_start: Period::new(0, TimeUnit::Days),
            settlement_days: None,
            effective_date: None,
            termination_date: None,
            fixed_calendar: calendar.clone(),
            float_calendar: calendar,
            settlement_calendar: None,
            swap_type: SwapType::Payer,
            nominal: 1.0,
            fixed_tenor: None,
            float_tenor: ibor_index.tenor(),
            fixed_convention: BusinessDayConvention::ModifiedFollowing,
            fixed_termination_date_convention: BusinessDayConvention::ModifiedFollowing,
            float_convention: convention,
            float_termination_date_convention: convention,
            fixed_rule: DateGenerationRule::Backward,
            float_rule: DateGenerationRule::Backward,
            fixed_end_of_month: false,
            float_end_of_month: false,
            maturity_end_of_month: None,
            fixed_first_date: None,
            fixed_next_to_last_date: None,
            float_first_date: None,
            float_next_to_last_date: None,
            float_spread: 0.0,
            fixed_day_count: None,
            float_day_count: ibor_index.day_counter().clone(),
            use_indexed_coupons: None,
            payment_convention: None,
            engine: None,
            ibor_index,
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
        /// Settlement days from the evaluation date to the spot date,
        /// instead of the index's value date.
        with_settlement_days, settlement_days: Natural
    );
    setter!(
        /// Calendar counting the settlement days; defaults to the floating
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

    /// Date-generation rule for both legs.
    #[must_use]
    pub const fn with_rule(mut self, rule: DateGenerationRule) -> Self {
        self.fixed_rule = rule;
        self.float_rule = rule;
        self
    }

    setter!(
        /// Payment convention of both legs.
        with_payment_convention, payment_convention: BusinessDayConvention
    );

    /// Price with a [`DiscountingSwapEngine`] on `discount_curve`, excluding
    /// settlement-date flows.
    #[must_use]
    pub fn with_discounting_term_structure(
        mut self,
        discount_curve: Arc<dyn rustingale_termstructures::YieldTermStructure>,
    ) -> Self {
        self.engine = Some(Arc::new(DiscountingSwapEngine::new(
            discount_curve,
            self.evaluation_date,
        )));
        self
    }

    setter!(
        /// The engine pricing the swap.
        with_pricing_engine, engine: VanillaSwapEngine
    );
    setter!(
        /// Fixed-leg tenor; defaults by currency.
        with_fixed_leg_tenor, fixed_tenor: Period
    );
    setter!(
        /// Fixed-leg calendar.
        with_fixed_leg_calendar, fixed_calendar: Calendar
    );
    setter!(
        /// Fixed-leg convention.
        with_fixed_leg_convention, fixed_convention: BusinessDayConvention
    );
    setter!(
        /// Fixed-leg termination-date convention.
        with_fixed_leg_termination_date_convention,
        fixed_termination_date_convention: BusinessDayConvention
    );
    setter!(
        /// Fixed-leg date-generation rule.
        with_fixed_leg_rule, fixed_rule: DateGenerationRule
    );
    setter!(
        /// Fixed-leg end-of-month flag.
        with_fixed_leg_end_of_month, fixed_end_of_month: bool
    );
    setter!(
        /// Fixed-leg first date.
        with_fixed_leg_first_date, fixed_first_date: Date
    );
    setter!(
        /// Fixed-leg next-to-last date.
        with_fixed_leg_next_to_last_date, fixed_next_to_last_date: Date
    );
    setter!(
        /// Fixed-leg day counter; defaults by currency.
        with_fixed_leg_day_count, fixed_day_count: DayCounter
    );
    setter!(
        /// Floating-leg tenor; defaults to the index tenor.
        with_floating_leg_tenor, float_tenor: Period
    );
    setter!(
        /// Floating-leg calendar.
        with_floating_leg_calendar, float_calendar: Calendar
    );
    setter!(
        /// Floating-leg convention.
        with_floating_leg_convention, float_convention: BusinessDayConvention
    );
    setter!(
        /// Floating-leg termination-date convention.
        with_floating_leg_termination_date_convention,
        float_termination_date_convention: BusinessDayConvention
    );
    setter!(
        /// Floating-leg date-generation rule.
        with_floating_leg_rule, float_rule: DateGenerationRule
    );
    setter!(
        /// Floating-leg end-of-month flag.
        with_floating_leg_end_of_month, float_end_of_month: bool
    );
    setter!(
        /// Whether a swap starting at month end matures at month end;
        /// defaults to the floating-leg flag.
        with_maturity_end_of_month, maturity_end_of_month: bool
    );
    setter!(
        /// Floating-leg first date.
        with_floating_leg_first_date, float_first_date: Date
    );
    setter!(
        /// Floating-leg next-to-last date.
        with_floating_leg_next_to_last_date, float_next_to_last_date: Date
    );
    setter!(
        /// Floating-leg day counter.
        with_floating_leg_day_count, float_day_count: DayCounter
    );
    setter!(
        /// Floating-leg spread.
        with_floating_leg_spread, float_spread: Spread
    );
    setter!(
        /// Indexed (`Some(true)`) or par (`Some(false)`) floating coupons.
        with_indexed_coupons, use_indexed_coupons: Option<bool>
    );

    /// Par (`true`) or indexed (`false`) floating coupons.
    #[must_use]
    pub const fn with_at_par_coupons(mut self, flag: bool) -> Self {
        self.use_indexed_coupons = Some(!flag);
        self
    }

    /// The engine the swap is priced with: the one given, or a
    /// [`DiscountingSwapEngine`] on the index's forwarding curve.
    ///
    /// # Errors
    /// Returns an error if no engine was given and the index has no
    /// forwarding curve.
    pub fn pricing_engine(&self) -> Result<VanillaSwapEngine> {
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

    fn start_date(&self) -> Result<Date> {
        if let Some(d) = self.effective_date {
            return Ok(d);
        }
        let ref_date = self.evaluation_date;
        let spot_date = match self.settlement_days {
            // the spot date is the index's: adjust on its fixing calendar,
            // consistently with the value date's own advance
            None => {
                let adjusted = self
                    .ibor_index
                    .fixing_calendar()
                    .adjust(ref_date, BusinessDayConvention::Following);
                self.ibor_index.value_date(adjusted)?
            }
            // settlement days count from the actual evaluation date, even
            // when it is not a business day
            Some(days) => self
                .settlement_calendar
                .as_ref()
                .unwrap_or(&self.float_calendar)
                .advance(
                    ref_date,
                    days.try_into().map_err(|_| {
                        QlError::InvalidArgument(format!("too many settlement days ({days})"))
                    })?,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?,
        };
        let start = spot_date + self.forward_start;
        Ok(match self.forward_start.length() {
            l if l < 0 => self
                .float_calendar
                .adjust(start, BusinessDayConvention::Preceding),
            l if l > 0 => self
                .float_calendar
                .adjust(start, BusinessDayConvention::Following),
            _ => start,
        })
    }

    fn end_date(&self, start_date: Date) -> Date {
        if let Some(d) = self.termination_date {
            return d;
        }
        let tenor = self.swap_tenor.unwrap_or_default();
        let end = start_date + tenor;
        let maturity_end_of_month = self
            .maturity_end_of_month
            .unwrap_or(self.float_end_of_month);
        if maturity_end_of_month
            && allows_end_of_month(tenor)
            && self.float_calendar.is_end_of_month(start_date)
        {
            self.float_calendar.end_of_month(end)
        } else {
            end
        }
    }

    fn fixed_tenor(&self, currency: &str, start_date: Date, end_date: Date) -> Result<Period> {
        if let Some(t) = self.fixed_tenor {
            return Ok(t);
        }
        // with the tenor cleared by an explicit termination date, the
        // currency defaults look at the actual length
        let tenor = match self.swap_tenor {
            Some(t) => t,
            None if end_date > start_date => {
                // approximate months = days * 12/365, rounded (182 = 365/2)
                let months = (12 * (end_date - start_date) + 182) / 365;
                Period::new(months, TimeUnit::Months)
            }
            None => Period::default(),
        };
        let one_year = Period::new(1, TimeUnit::Years);
        let four_years = Period::new(4, TimeUnit::Years);
        Ok(match currency {
            "EUR" | "USD" | "CHF" | "SEK" => one_year,
            "GBP" if tenor <= one_year => one_year,
            "GBP" | "JPY" => Period::new(6, TimeUnit::Months),
            "AUD" if tenor >= four_years => Period::new(6, TimeUnit::Months),
            "HKD" | "AUD" => Period::new(3, TimeUnit::Months),
            _ => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown fixed leg default tenor for {currency}"
                )));
            }
        })
    }

    fn fixed_day_count(&self, currency: &str) -> Result<DayCounter> {
        if let Some(dc) = &self.fixed_day_count {
            return Ok(dc.clone());
        }
        Ok(match currency {
            "USD" => DayCounter::new(Actual360::new()),
            "EUR" | "CHF" | "SEK" => {
                DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis))
            }
            "GBP" | "JPY" | "AUD" | "HKD" | "THB" => DayCounter::new(Actual365Fixed::new()),
            _ => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown fixed leg day counter for {currency}"
                )));
            }
        })
    }

    /// The swap.
    ///
    /// # Errors
    /// Returns an error if both settlement days and an effective date were
    /// given, if the currency has no default the swap needs, if a schedule or
    /// leg cannot be built, or if the par rate cannot be computed.
    pub fn build(&self) -> Result<VanillaSwap> {
        ql_require!(
            self.effective_date.is_none() || self.settlement_days.is_none(),
            "cannot set both an explicit effective date and settlement days; use one or the other"
        );
        let start_date = self.start_date()?;
        let end_date = self.end_date(start_date);
        // needed only where a default is taken from it
        let currency = self.ibor_index.currency().code().unwrap_or_default();

        let fixed_schedule = Schedule::new(
            start_date,
            end_date,
            self.fixed_tenor(currency, start_date, end_date)?,
            self.fixed_calendar.clone(),
            self.fixed_convention,
            self.fixed_termination_date_convention,
            self.fixed_rule,
            self.fixed_end_of_month,
            self.fixed_first_date,
            self.fixed_next_to_last_date,
        )?;
        let floating_schedule = Schedule::new(
            start_date,
            end_date,
            self.float_tenor,
            self.float_calendar.clone(),
            self.float_convention,
            self.float_termination_date_convention,
            self.float_rule,
            self.float_end_of_month,
            self.float_first_date,
            self.float_next_to_last_date,
        )?;
        let fixed_day_count = self.fixed_day_count(currency)?;
        let terms = |nominal, fixed_rate| VanillaSwapTerms {
            swap_type: self.swap_type,
            nominal,
            fixed_schedule: fixed_schedule.clone(),
            fixed_rate,
            fixed_day_count: fixed_day_count.clone(),
            floating_schedule: floating_schedule.clone(),
            ibor_index: Arc::clone(&self.ibor_index),
            spread: self.float_spread,
            floating_day_count: self.float_day_count.clone(),
            payment_convention: self.payment_convention,
            use_indexed_coupons: self.use_indexed_coupons,
        };

        let fixed_rate = if let Some(rate) = self.fixed_rate {
            rate
        } else {
            // struck at par
            let par = VanillaSwap::new(terms(100.0, 0.0))?;
            let results = self.pricing_engine()?.calculate(&par)?;
            par.fair_rate(&results)?
        };
        VanillaSwap::new(terms(self.nominal, fixed_rate))
    }
}
