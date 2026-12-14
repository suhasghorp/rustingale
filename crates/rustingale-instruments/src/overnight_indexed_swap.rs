//! Overnight-indexed swap (`ql/instruments/overnightindexedswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Leg, OvernightLeg};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Schedule};

use crate::instrument::Instrument;
use crate::swap::{FixedVsFloatingSwap, FixedVsFloatingTerms, Swap, SwapResults, SwapType};

/// The terms of an [`OvernightIndexedSwap`] (the arguments of C++
/// `OvernightIndexedSwap`'s constructors, with its defaults).
#[derive(Debug, Clone)]
pub struct OvernightIndexedSwapTerms {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// Fixed-leg notionals, one per coupon (the last one repeats).
    pub fixed_nominals: Vec<Real>,
    /// Fixed-leg schedule.
    pub fixed_schedule: Schedule,
    /// Fixed rate.
    pub fixed_rate: Rate,
    /// Fixed-leg day counter.
    pub fixed_day_count: DayCounter,
    /// Overnight-leg notionals.
    pub overnight_nominals: Vec<Real>,
    /// Overnight-leg schedule.
    pub overnight_schedule: Schedule,
    /// The overnight index.
    pub overnight_index: Arc<OvernightIndex>,
    /// Spread over the overnight rate.
    pub spread: Spread,
    /// Payment lag in business days, both legs.
    pub payment_lag: Integer,
    /// Payment convention, both legs.
    pub payment_adjustment: BusinessDayConvention,
    /// Payment calendar; `None` takes each schedule's calendar.
    pub payment_calendar: Option<Calendar>,
    /// Whether the overnight coupons use telescopic value dates.
    pub telescopic_value_dates: bool,
    /// Compounded or arithmetic averaging of the overnight rates.
    pub averaging_method: RateAveragingType,
    /// Lookback days; `None` takes the index's fixing days.
    pub lookback_days: Option<Natural>,
    /// Lockout days.
    pub lockout_days: Natural,
    /// Whether the observation period is shifted by the lookback.
    pub apply_observation_shift: bool,
    /// Decimal places the compounded rate is rounded to.
    pub rounding_precision: Option<Integer>,
    /// Evaluation date the telescopic value dates are built against.
    pub evaluation_date: Option<Date>,
}

impl OvernightIndexedSwapTerms {
    /// The terms of a swap of `nominal` exchanging `fixed_rate` for the
    /// compounded `overnight_index` on one `schedule`, with C++'s defaults:
    /// no spread or payment lag, `Following` payments, compounded rates.
    pub fn new(
        swap_type: SwapType,
        nominal: Real,
        schedule: Schedule,
        fixed_rate: Rate,
        fixed_day_count: DayCounter,
        overnight_index: Arc<OvernightIndex>,
    ) -> Self {
        Self {
            swap_type,
            fixed_nominals: vec![nominal],
            fixed_schedule: schedule.clone(),
            fixed_rate,
            fixed_day_count,
            overnight_nominals: vec![nominal],
            overnight_schedule: schedule,
            overnight_index,
            spread: 0.0,
            payment_lag: 0,
            payment_adjustment: BusinessDayConvention::Following,
            payment_calendar: None,
            telescopic_value_dates: false,
            averaging_method: RateAveragingType::Compound,
            lookback_days: None,
            lockout_days: 0,
            apply_observation_shift: false,
            rounding_precision: None,
            evaluation_date: None,
        }
    }
}

/// A swap exchanging a fixed rate for a compounded or averaged overnight rate
/// (`QuantLib::OvernightIndexedSwap`).
#[derive(Debug, Clone)]
pub struct OvernightIndexedSwap {
    base: FixedVsFloatingSwap,
    terms: OvernightIndexedSwapTerms,
}

impl OvernightIndexedSwap {
    /// Swap with the given terms.
    ///
    /// # Errors
    /// Returns an error if the rounding precision is not between 0 and 16, if
    /// telescopic value dates are asked for without an evaluation date, or if
    /// a leg cannot be built.
    pub fn new(terms: OvernightIndexedSwapTerms) -> Result<Self> {
        let payment_calendar = terms
            .payment_calendar
            .clone()
            .unwrap_or_else(|| terms.overnight_schedule.calendar().clone());
        let mut leg = OvernightLeg::new(
            terms.overnight_schedule.clone(),
            Arc::clone(&terms.overnight_index),
        )
        .with_notionals(terms.overnight_nominals.clone())
        .with_spread(terms.spread)
        .with_telescopic_value_dates(terms.telescopic_value_dates)
        .with_payment_lag(terms.payment_lag)
        .with_payment_adjustment(terms.payment_adjustment)
        .with_payment_calendar(payment_calendar)
        .with_averaging_method(terms.averaging_method)
        .with_lockout_days(terms.lockout_days)
        .with_observation_shift(terms.apply_observation_shift);
        if let Some(days) = terms.lookback_days {
            leg = leg.with_lookback_days(days);
        }
        if let Some(precision) = terms.rounding_precision {
            ql_require!(
                (0..=16).contains(&precision),
                "rounding precision ({precision}) must be between 0 and 16"
            );
            leg = leg.with_rounding_precision(precision);
        }
        let overnight_leg = leg.build(terms.evaluation_date)?;

        let base = FixedVsFloatingSwap::new(
            FixedVsFloatingTerms {
                swap_type: terms.swap_type,
                fixed_nominals: terms.fixed_nominals.clone(),
                fixed_schedule: terms.fixed_schedule.clone(),
                fixed_rate: terms.fixed_rate,
                fixed_day_count: terms.fixed_day_count.clone(),
                floating_nominals: terms.overnight_nominals.clone(),
                floating_schedule: terms.overnight_schedule.clone(),
                spread: terms.spread,
                floating_day_count: terms.overnight_index.day_counter().clone(),
                payment_convention: Some(terms.payment_adjustment),
                payment_lag: terms.payment_lag,
                payment_calendar: terms.payment_calendar.clone(),
            },
            overnight_leg,
        )?;
        Ok(Self { base, terms })
    }

    /// The terms.
    pub const fn terms(&self) -> &OvernightIndexedSwapTerms {
        &self.terms
    }

    /// The same swap with its overnight index forecasting on `forwarding`,
    /// every other term kept.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn with_forwarding(&self, forwarding: Arc<dyn YieldTermStructure>) -> Result<Self> {
        let mut terms = self.terms.clone();
        terms.overnight_index = Arc::new(
            terms
                .overnight_index
                .clone_with_forwarding(Some(forwarding)),
        );
        Self::new(terms)
    }

    /// The fixed-vs-floating part: schedules, legs, fair rate and spread.
    pub const fn fixed_vs_floating(&self) -> &FixedVsFloatingSwap {
        &self.base
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        self.base.swap()
    }

    /// Payer or receiver.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The notional, if the same and constant on both legs.
    ///
    /// # Errors
    /// Returns an error if the notional varies.
    pub fn nominal(&self) -> Result<Real> {
        self.base.nominal()
    }

    /// The notionals, if the same on both legs.
    ///
    /// # Errors
    /// Returns an error if the legs' notionals differ.
    pub fn nominals(&self) -> Result<&[Real]> {
        self.base.nominals()
    }

    /// The fixed-leg notionals.
    pub fn fixed_nominals(&self) -> &[Real] {
        &self.terms.fixed_nominals
    }

    /// The overnight-leg notionals.
    pub fn overnight_nominals(&self) -> &[Real] {
        &self.terms.overnight_nominals
    }

    /// The more frequent of the two legs' payment frequencies.
    ///
    /// # Errors
    /// Returns an error if a schedule has no tenor.
    pub fn payment_frequency(&self) -> Result<Frequency> {
        let frequency = |schedule: &Schedule| -> Result<Frequency> {
            schedule
                .tenor()
                .ok_or_else(|| QlError::InvalidArgument("schedule has no tenor".into()))?
                .frequency()
        };
        let (fixed, overnight) = (
            frequency(&self.terms.fixed_schedule)?,
            frequency(&self.terms.overnight_schedule)?,
        );
        Ok(if fixed.as_i32() >= overnight.as_i32() {
            fixed
        } else {
            overnight
        })
    }

    /// The overnight index.
    pub const fn overnight_index(&self) -> &Arc<OvernightIndex> {
        &self.terms.overnight_index
    }

    /// The fixed-leg schedule.
    pub const fn fixed_schedule(&self) -> &Schedule {
        &self.terms.fixed_schedule
    }

    /// The overnight-leg schedule.
    pub const fn overnight_schedule(&self) -> &Schedule {
        &self.terms.overnight_schedule
    }

    /// The fixed rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.terms.fixed_rate
    }

    /// The overnight spread.
    pub const fn spread(&self) -> Spread {
        self.terms.spread
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        self.base.fixed_leg()
    }

    /// The overnight leg.
    pub fn overnight_leg(&self) -> &Leg {
        self.base.floating_leg()
    }

    /// The earliest start date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn start_date(&self) -> Result<Date> {
        self.base.start_date()
    }

    /// The latest maturity date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn maturity_date(&self) -> Result<Date> {
        self.base.maturity_date()
    }

    /// The fixed rate making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// See [`FixedVsFloatingSwap::fair_rate`].
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        self.base.fair_rate(results)
    }

    /// The overnight spread making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// See [`FixedVsFloatingSwap::fair_spread`].
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        self.base.fair_spread(results)
    }
}

impl AsRef<Swap> for OvernightIndexedSwap {
    fn as_ref(&self) -> &Swap {
        self.base.swap()
    }
}

impl Instrument for OvernightIndexedSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.base.is_expired(evaluation_date)
    }
}
