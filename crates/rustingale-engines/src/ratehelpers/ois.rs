//! Overnight-indexed-swap rate helper (`QuantLib::OISRateHelper`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FloatingRateCouponPricer, set_coupon_pricer};
use rustingale_core::{Integer, Natural, QlError, Quote, Real, Result};
use rustingale_indexes::{Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_instruments::{OvernightIndexedSwap, PricingEngine};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    TimeUnit,
};

use super::curve_snapshot;
use crate::swap::{DiscountingSwapEngine, MakeOis};

/// How the helper's swap is dated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum OisSchedule {
    /// A `tenor` swap from the spot date (`settlement_days` after the
    /// evaluation date; `None` takes `MakeOis`'s default for the index),
    /// moved on by `forward_start`.
    Tenor {
        /// Settlement days to the spot date.
        settlement_days: Option<Natural>,
        /// Swap tenor.
        tenor: Period,
        /// Forward start after the spot date.
        forward_start: Period,
    },
    /// A swap between fixed dates.
    Dates {
        /// Start date.
        start: Date,
        /// End date.
        end: Date,
    },
}

/// The terms of an [`OisRateHelper`] (the arguments of C++
/// `OISRateHelper`'s constructors, with their defaults).
#[derive(Clone)]
pub struct OisRateHelperTerms {
    /// How the swap is dated.
    pub schedule: OisSchedule,
    /// Exogenous discounting curve; `None` discounts on the curve being
    /// bootstrapped.
    pub discount_curve: Option<Arc<dyn YieldTermStructure>>,
    /// Telescopic value dates on the overnight coupons.
    pub telescopic_value_dates: bool,
    /// Payment lag in business days.
    pub payment_lag: Integer,
    /// Payment convention.
    pub payment_convention: BusinessDayConvention,
    /// Payment frequency of both legs.
    pub payment_frequency: Frequency,
    /// Payment calendar; `None` takes each schedule's.
    pub payment_calendar: Option<Calendar>,
    /// Spread over the overnight rate; `None` is no spread.
    pub overnight_spread: Option<Arc<dyn Quote>>,
    /// Which date becomes the curve's pillar.
    pub pillar: PillarChoice,
    /// The pillar under [`PillarChoice::CustomDate`].
    pub custom_pillar_date: Option<Date>,
    /// Compounded or arithmetic averaging.
    pub averaging_method: RateAveragingType,
    /// End-of-month rolling; `None` takes `MakeOis`'s default.
    pub end_of_month: Option<bool>,
    /// Fixed-leg payment frequency, overriding `payment_frequency`.
    pub fixed_payment_frequency: Option<Frequency>,
    /// Fixed-leg calendar; `None` takes the index's.
    pub fixed_calendar: Option<Calendar>,
    /// Lookback days; `None` takes the index's fixing days.
    pub lookback_days: Option<Natural>,
    /// Lockout days.
    pub lockout_days: Natural,
    /// Shift the observation period by the lookback.
    pub apply_observation_shift: bool,
    /// Date-generation rule of both legs.
    pub rule: DateGenerationRule,
    /// Overnight-leg calendar; `None` takes the index's.
    pub overnight_calendar: Option<Calendar>,
    /// Schedule and termination-date convention of both legs.
    pub convention: BusinessDayConvention,
    /// Fixed-leg day counter; `None` takes the index's.
    pub fixed_day_count: Option<DayCounter>,
    /// Pricer of the overnight coupons; `None` keeps the leg's default.
    pub pricer: Option<Arc<dyn FloatingRateCouponPricer>>,
}

impl std::fmt::Debug for OisRateHelperTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OisRateHelperTerms")
            .field("schedule", &self.schedule)
            .field("has_discount_curve", &self.discount_curve.is_some())
            .field("telescopic_value_dates", &self.telescopic_value_dates)
            .field("payment_lag", &self.payment_lag)
            .field("payment_convention", &self.payment_convention)
            .field("payment_frequency", &self.payment_frequency)
            .field("payment_calendar", &self.payment_calendar)
            .field("has_overnight_spread", &self.overnight_spread.is_some())
            .field("pillar", &self.pillar)
            .field("custom_pillar_date", &self.custom_pillar_date)
            .field("averaging_method", &self.averaging_method)
            .field("end_of_month", &self.end_of_month)
            .field("fixed_payment_frequency", &self.fixed_payment_frequency)
            .field("fixed_calendar", &self.fixed_calendar)
            .field("lookback_days", &self.lookback_days)
            .field("lockout_days", &self.lockout_days)
            .field("apply_observation_shift", &self.apply_observation_shift)
            .field("rule", &self.rule)
            .field("overnight_calendar", &self.overnight_calendar)
            .field("convention", &self.convention)
            .field("fixed_day_count", &self.fixed_day_count)
            .field("has_pricer", &self.pricer.is_some())
            .finish_non_exhaustive()
    }
}

impl OisRateHelperTerms {
    /// A `tenor` swap from the spot date, with C++'s defaults.
    pub fn tenor(settlement_days: Option<Natural>, tenor: Period) -> Self {
        Self::with_schedule(OisSchedule::Tenor {
            settlement_days,
            tenor,
            forward_start: Period::new(0, TimeUnit::Days),
        })
    }

    /// A swap from `start` to `end`, with C++'s defaults.
    pub fn dates(start: Date, end: Date) -> Self {
        Self::with_schedule(OisSchedule::Dates { start, end })
    }

    fn with_schedule(schedule: OisSchedule) -> Self {
        Self {
            schedule,
            discount_curve: None,
            telescopic_value_dates: false,
            payment_lag: 0,
            payment_convention: BusinessDayConvention::Following,
            payment_frequency: Frequency::Annual,
            payment_calendar: None,
            overnight_spread: None,
            pillar: PillarChoice::LastRelevantDate,
            custom_pillar_date: None,
            averaging_method: RateAveragingType::Compound,
            end_of_month: None,
            fixed_payment_frequency: None,
            fixed_calendar: None,
            lookback_days: None,
            lockout_days: 0,
            apply_observation_shift: false,
            rule: DateGenerationRule::Backward,
            overnight_calendar: None,
            convention: BusinessDayConvention::ModifiedFollowing,
            fixed_day_count: None,
            pricer: None,
        }
    }
}

/// Helper for bootstrapping over the fair rate of an overnight-indexed
/// swap.
#[derive(Clone)]
pub struct OisRateHelper {
    quote: Arc<dyn Quote>,
    terms: OisRateHelperTerms,
    evaluation_date: Date,
    swap: OvernightIndexedSwap,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
    pillar_date: Date,
}

impl std::fmt::Debug for OisRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OisRateHelper")
            .field("index", &self.swap.overnight_index().name())
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("latest_relevant_date", &self.latest_relevant_date)
            .field("pillar_date", &self.pillar_date)
            .finish_non_exhaustive()
    }
}

impl OisRateHelper {
    /// Helper quoting the fixed rate `quote` of a swap on `overnight_index`
    /// with the given terms, traded on `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built, or if a custom pillar
    /// date is missing or outside the swap's dates.
    pub fn new(
        quote: Arc<dyn Quote>,
        overnight_index: Arc<OvernightIndex>,
        terms: OisRateHelperTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        let swap = Self::make_ois(&terms, overnight_index, evaluation_date).build()?;
        if let Some(pricer) = &terms.pricer {
            set_coupon_pricer(swap.overnight_leg(), Arc::clone(pricer))?;
        }
        let earliest_date = swap.start_date()?;
        let maturity_date = swap.maturity_date()?;
        let last_date = |leg: &[Arc<dyn CashFlow>]| leg.last().map(|cf| cf.date());
        let last_payment_date = last_date(swap.overnight_leg())
            .max(last_date(swap.fixed_leg()))
            .ok_or_else(|| QlError::InvalidOperation("empty swap legs".into()))?;
        let index = swap.overnight_index();
        let last_fixing_date = swap
            .overnight_leg()
            .last()
            .and_then(|cf| cf.as_floating_coupon())
            .ok_or_else(|| QlError::InvalidOperation("no overnight coupon".into()))?
            .fixing_date()?;
        let fixing_end_date = index.maturity_date(index.value_date(last_fixing_date)?)?;
        let latest_relevant_date = maturity_date.max(last_payment_date).max(fixing_end_date);
        let pillar_date = super::pillar_date(
            terms.pillar,
            terms.custom_pillar_date,
            earliest_date,
            maturity_date,
            latest_relevant_date,
        )?;
        Ok(Self {
            quote,
            terms,
            evaluation_date,
            swap,
            earliest_date,
            maturity_date,
            latest_relevant_date,
            pillar_date,
        })
    }

    /// The `MakeOis` building the helper's swap, struck at zero.
    fn make_ois(
        terms: &OisRateHelperTerms,
        index: Arc<OvernightIndex>,
        evaluation_date: Date,
    ) -> MakeOis {
        let (tenor, forward_start) = match terms.schedule {
            OisSchedule::Tenor {
                tenor,
                forward_start,
                ..
            } => (tenor, forward_start),
            OisSchedule::Dates { .. } => (Period::default(), Period::new(0, TimeUnit::Days)),
        };
        let mut make = MakeOis::new(tenor, index, evaluation_date)
            .with_fixed_rate(0.0)
            .with_forward_start(forward_start)
            .with_telescopic_value_dates(terms.telescopic_value_dates)
            .with_payment_lag(terms.payment_lag)
            .with_payment_adjustment(terms.payment_convention)
            .with_payment_frequency(terms.payment_frequency)
            .with_averaging_method(terms.averaging_method)
            .with_lockout_days(terms.lockout_days)
            .with_rule(terms.rule)
            .with_convention(terms.convention)
            .with_termination_date_convention(terms.convention)
            .with_observation_shift(terms.apply_observation_shift);
        match terms.schedule {
            OisSchedule::Tenor {
                settlement_days: Some(days),
                ..
            } => make = make.with_settlement_days(days),
            OisSchedule::Tenor { .. } => {}
            OisSchedule::Dates { start, end } => {
                make = make.with_effective_date(start).with_termination_date(end);
            }
        }
        if let Some(calendar) = &terms.payment_calendar {
            make = make.with_payment_calendar(calendar.clone());
        }
        if let Some(days) = terms.lookback_days {
            make = make.with_lookback_days(days);
        }
        if let Some(eom) = terms.end_of_month {
            make = make.with_end_of_month(eom);
        }
        if let Some(frequency) = terms.fixed_payment_frequency {
            make = make.with_fixed_leg_payment_frequency(frequency);
        }
        if let Some(calendar) = &terms.fixed_calendar {
            make = make.with_fixed_leg_calendar(calendar.clone());
        }
        if let Some(day_count) = &terms.fixed_day_count {
            make = make.with_fixed_leg_day_count(day_count.clone());
        }
        if let Some(calendar) = &terms.overnight_calendar {
            make = make.with_overnight_leg_calendar(calendar.clone());
        }
        make
    }

    /// The helper's swap, struck at zero, with the index as given.
    pub const fn swap(&self) -> &OvernightIndexedSwap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &OisRateHelperTerms {
        &self.terms
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for OisRateHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    /// The fixed rate making the swap, plus the quoted spread, worth zero
    /// on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let curve = curve_snapshot(ts)?;
        let mut terms = self.swap.terms().clone();
        terms.overnight_index = Arc::new(
            self.swap
                .overnight_index()
                .clone_with_forwarding(Some(Arc::clone(&curve))),
        );
        let swap = OvernightIndexedSwap::new(terms)?;
        if let Some(pricer) = &self.terms.pricer {
            set_coupon_pricer(swap.overnight_leg(), Arc::clone(pricer))?;
        }
        let discount = self.terms.discount_curve.clone().unwrap_or(curve);
        let results =
            DiscountingSwapEngine::new(discount, self.evaluation_date).calculate(&swap)?;
        let spread = match &self.terms.overnight_spread {
            Some(quote) => quote.value()?,
            None => 0.0,
        };
        super::fair_rate_with_spread(&results, spread)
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
        self.latest_relevant_date
    }
}
