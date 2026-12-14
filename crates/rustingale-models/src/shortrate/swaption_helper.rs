//! European swaptions quoted by their volatility, to calibrate models to
//! (`ql/models/shortrate/calibrationhelpers/swaptionhelper.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, FixedRateLeg, IborLeg, Leg, OvernightLeg};
use rustingale_core::{
    Compounding, Natural, OptionType, QlError, Quote, Rate, Real, Result, Size, Time, Volatility,
    ql_require,
};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, DayCounterImpl,
    Frequency, Period, Schedule, TimeUnit,
};

use super::calibration_helpers::{SwapType, SwaptionArguments, SwaptionPricer};
use crate::calibration::model::{BlackCalibrationHelper, CalibrationErrorType, CalibrationHelper};

/// When the swaption of a [`SwaptionHelper`] is exercised.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SwaptionExpiry {
    /// This long after the curve's reference date, on the index's calendar.
    In(Period),
    /// On this date.
    On(Date),
}

impl From<Period> for SwaptionExpiry {
    fn from(maturity: Period) -> Self {
        Self::In(maturity)
    }
}

impl From<Date> for SwaptionExpiry {
    fn from(exercise_date: Date) -> Self {
        Self::On(exercise_date)
    }
}

/// When the swap of a [`SwaptionHelper`] ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SwapEnd {
    /// This long after it starts, on the index's calendar.
    After(Period),
    /// On this date.
    On(Date),
}

impl From<Period> for SwapEnd {
    fn from(length: Period) -> Self {
        Self::After(length)
    }
}

impl From<Date> for SwapEnd {
    fn from(end_date: Date) -> Self {
        Self::On(end_date)
    }
}

/// The floating index of a [`SwaptionHelper`].
#[derive(Debug, Clone)]
pub enum SwaptionHelperIndex {
    /// An Ibor index: coupons over its tenor.
    Ibor(Arc<IborIndex>),
    /// An overnight index, compounded or averaged: coupons over the fixed
    /// leg's tenor. (C++ makes them over the index's tenor, so daily, which
    /// is worth the same.)
    Overnight(Arc<OvernightIndex>, RateAveragingType),
}

impl From<Arc<IborIndex>> for SwaptionHelperIndex {
    fn from(index: Arc<IborIndex>) -> Self {
        Self::Ibor(index)
    }
}

impl From<Arc<OvernightIndex>> for SwaptionHelperIndex {
    fn from(index: Arc<OvernightIndex>) -> Self {
        Self::Overnight(index, RateAveragingType::Compound)
    }
}

impl SwaptionHelperIndex {
    fn calendar(&self) -> Calendar {
        match self {
            Self::Ibor(index) => index.fixing_calendar(),
            Self::Overnight(index, _) => index.fixing_calendar(),
        }
    }

    fn convention(&self) -> BusinessDayConvention {
        match self {
            Self::Ibor(index) => index.business_day_convention(),
            Self::Overnight(index, _) => index.business_day_convention(),
        }
    }

    fn value_date(&self, fixing_date: Date) -> Result<Date> {
        match self {
            Self::Ibor(index) => index.value_date(fixing_date),
            Self::Overnight(index, _) => index.value_date(fixing_date),
        }
    }
}

/// What a [`SwaptionHelper`] is made of: the arguments of C++'s three
/// constructors.
#[derive(Debug, Clone)]
pub struct SwaptionHelperTerms {
    /// The exercise.
    pub expiry: SwaptionExpiry,
    /// The end of the swap.
    pub end: SwapEnd,
    /// The floating index.
    pub index: SwaptionHelperIndex,
    /// The fixed coupons' tenor.
    pub fixed_leg_tenor: Period,
    /// The fixed leg's day counter.
    pub fixed_leg_day_counter: DayCounter,
    /// The floating leg's day counter, for an Ibor index.
    pub floating_leg_day_counter: DayCounter,
    /// How the calibration error is measured.
    pub error_type: CalibrationErrorType,
    /// The strike; `None` is at the money.
    pub strike: Option<Rate>,
    /// The nominal.
    pub nominal: Real,
    /// The kind of volatility quoted.
    pub volatility_type: VolatilityType,
    /// The shift of a shifted log-normal volatility.
    pub shift: Real,
    /// Business days from the exercise to the start of the swap; `None`
    /// takes the index's. (C++ takes the index's in either case.)
    pub settlement_days: Option<Natural>,
}

impl SwaptionHelperTerms {
    /// An at-the-money swaption of nominal 1 with a log-normal volatility
    /// and the relative price error, as C++ has by default.
    pub fn new(
        expiry: impl Into<SwaptionExpiry>,
        end: impl Into<SwapEnd>,
        index: impl Into<SwaptionHelperIndex>,
        fixed_leg_tenor: Period,
        fixed_leg_day_counter: DayCounter,
        floating_leg_day_counter: DayCounter,
    ) -> Self {
        Self {
            expiry: expiry.into(),
            end: end.into(),
            index: index.into(),
            fixed_leg_tenor,
            fixed_leg_day_counter,
            floating_leg_day_counter,
            error_type: CalibrationErrorType::RelativePriceError,
            strike: None,
            nominal: 1.0,
            volatility_type: VolatilityType::ShiftedLognormal,
            shift: 0.0,
            settlement_days: None,
        }
    }

    fn schedule(&self, start: Date, end: Date, tenor: Period) -> Result<Schedule> {
        let convention = self.index.convention();
        Schedule::new(
            start,
            end,
            tenor,
            self.index.calendar(),
            convention,
            convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
    }

    fn fixed_leg(&self, schedule: &Schedule, rate: Rate) -> Result<Leg> {
        FixedRateLeg::new(schedule.clone())
            .with_notional(self.nominal)
            .with_coupon_rate(
                rate,
                self.fixed_leg_day_counter.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(self.payment_convention())
            .build()
    }

    /// Overnight swaps pay on the following business day, Ibor ones on the
    /// index's convention.
    fn payment_convention(&self) -> BusinessDayConvention {
        match self.index {
            SwaptionHelperIndex::Ibor(_) => self.index.convention(),
            SwaptionHelperIndex::Overnight(..) => BusinessDayConvention::Following,
        }
    }

    fn floating_leg(&self, start: Date, end: Date, evaluation_date: Date) -> Result<Leg> {
        match &self.index {
            SwaptionHelperIndex::Ibor(index) => {
                IborLeg::new(self.schedule(start, end, index.tenor())?, Arc::clone(index))
                    .with_notional(self.nominal)
                    .with_payment_day_counter(self.floating_leg_day_counter.clone())
                    .with_payment_adjustment(self.payment_convention())
                    .build()
            }
            SwaptionHelperIndex::Overnight(index, averaging_method) => OvernightLeg::new(
                self.schedule(start, end, self.fixed_leg_tenor)?,
                Arc::clone(index),
            )
            .with_notional(self.nominal)
            .with_payment_adjustment(self.payment_convention())
            .with_telescopic_value_dates(true)
            .with_averaging_method(*averaging_method)
            .build(Some(evaluation_date)),
        }
    }
}

/// Swaption calibration helper (`QuantLib::SwaptionHelper`) implementing [`CalibrationHelper`].
#[derive(Clone)]
pub struct SwaptionHelper {
    base: BlackCalibrationHelper,
    args: SwaptionArguments,
    fixed_schedule: Schedule,
    fair_rate: Rate,
    exercise_rate: Rate,
    annuity: Real,
    exercise_time_365: Time,
    reference_date: Date,
    day_counter: DayCounter,
    pricer: Option<Arc<dyn SwaptionPricer>>,
}

impl std::fmt::Debug for SwaptionHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwaptionHelper")
            .field("exercise_rate", &self.exercise_rate)
            .field("fair_rate", &self.fair_rate)
            .field("annuity", &self.annuity)
            .field("exercise_time_365", &self.exercise_time_365)
            .finish_non_exhaustive()
    }
}

impl SwaptionHelper {
    /// Creates a `SwaptionHelper` from the option's `maturity` (a period or
    /// an exercise date), the swap's `length` (a period or an end date),
    /// market `volatility` quote, `index`, fixed-leg tenor and day counters,
    /// and discounting `term_structure`.
    ///
    /// # Errors
    /// See [`Self::from_terms`].
    #[expect(
        clippy::needless_pass_by_value,
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::SwaptionHelper's constructors"
    )]
    pub fn new(
        maturity: impl Into<SwaptionExpiry>,
        length: impl Into<SwapEnd>,
        volatility: Arc<dyn Quote>,
        index: impl Into<SwaptionHelperIndex>,
        fixed_leg_tenor: Period,
        fixed_leg_day_counter: DayCounter,
        floating_leg_day_counter: DayCounter,
        term_structure: Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
        strike: Option<Real>,
        nominal: Real,
        volatility_type: VolatilityType,
        shift: Real,
        eval_date: Date,
    ) -> Result<Self> {
        let terms = SwaptionHelperTerms {
            error_type,
            strike,
            nominal,
            volatility_type,
            shift,
            ..SwaptionHelperTerms::new(
                maturity,
                length,
                index,
                fixed_leg_tenor,
                fixed_leg_day_counter,
                floating_leg_day_counter,
            )
        };
        Self::from_terms(&terms, volatility, &term_structure, eval_date)
    }

    /// The helper with the given terms. Its swap receives the fixed rate,
    /// unless the strike is above the fair rate: the option is out of the
    /// money or at it.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built or valued on
    /// `term_structure`.
    pub fn from_terms(
        terms: &SwaptionHelperTerms,
        volatility: Arc<dyn Quote>,
        term_structure: &Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let base = BlackCalibrationHelper::new(
            volatility,
            terms.error_type,
            terms.volatility_type,
            terms.shift,
        );
        let calendar = terms.index.calendar();
        let convention = terms.index.convention();
        let reference_date = term_structure.reference_date();

        let exercise_date = match terms.expiry {
            SwaptionExpiry::In(maturity) => {
                calendar.advance_period(reference_date, maturity, convention, false)?
            }
            SwaptionExpiry::On(date) => date,
        };
        let start_date = match terms.settlement_days {
            None => terms
                .index
                .value_date(calendar.adjust(exercise_date, BusinessDayConvention::Following))?,
            Some(days) => {
                let days = days.try_into().map_err(|_| {
                    QlError::InvalidArgument(format!("too many settlement days ({days})"))
                })?;
                calendar.advance(exercise_date, days, TimeUnit::Days, convention, false)?
            }
        };
        let end_date = match terms.end {
            SwapEnd::After(length) => {
                calendar.advance_period(start_date, length, convention, false)?
            }
            SwapEnd::On(date) => date,
        };

        let fixed_schedule = terms.schedule(start_date, end_date, terms.fixed_leg_tenor)?;
        let floating_leg = terms.floating_leg(start_date, end_date, evaluation_date)?;
        let npv_and_bps = |leg: &Leg| {
            CashFlows::npvbps(
                leg,
                term_structure.as_ref(),
                false,
                None,
                None,
                evaluation_date,
            )
        };
        let (floating_npv, _) = npv_and_bps(&floating_leg)?;
        let (_, fixed_bps) = npv_and_bps(&terms.fixed_leg(&fixed_schedule, 0.0)?)?;
        ql_require!(
            fixed_bps.abs() > 0.0,
            "zero fixed-leg BPS in SwaptionHelper"
        );
        let annuity = fixed_bps.abs() / 1.0e-4;
        let fair_rate = floating_npv / (fixed_bps / 1.0e-4);
        let exercise_rate = terms.strike.unwrap_or(fair_rate);
        let swap_type = if exercise_rate <= fair_rate {
            SwapType::Receiver
        } else {
            SwapType::Payer
        };
        let args = SwaptionArguments::from_legs(
            swap_type,
            terms.nominal,
            0.0,
            &terms.fixed_leg(&fixed_schedule, exercise_rate)?,
            &floating_leg,
            exercise_date,
            evaluation_date,
        )?;

        Ok(Self {
            base,
            args,
            fixed_schedule,
            fair_rate,
            exercise_rate,
            annuity,
            exercise_time_365: Actual365Fixed::default().year_fraction(
                evaluation_date,
                exercise_date,
                None,
                None,
            ),
            reference_date,
            day_counter: term_structure.day_counter().clone(),
            pricer: None,
        })
    }

    /// Attaches a [`SwaptionPricer`] (e.g.,
    /// [`JamshidianSwaptionPricer`](super::JamshidianSwaptionPricer)) to this
    /// helper.
    pub fn set_pricer(&mut self, pricer: Arc<dyn SwaptionPricer>) {
        self.pricer = Some(pricer);
    }

    /// Returns a builder-updated `SwaptionHelper` with `pricer` attached.
    #[must_use]
    pub fn with_pricer(mut self, pricer: Arc<dyn SwaptionPricer>) -> Self {
        self.pricer = Some(pricer);
        self
    }

    /// Returns the underlying [`SwaptionArguments`]: the swap's type, nominal
    /// and legs, and the exercise date.
    #[must_use]
    pub const fn arguments(&self) -> &SwaptionArguments {
        &self.args
    }

    /// The swap's fixed schedule.
    #[must_use]
    pub const fn fixed_schedule(&self) -> &Schedule {
        &self.fixed_schedule
    }

    /// The volatility quoted.
    pub fn volatility(&self) -> &Arc<dyn Quote> {
        self.base.volatility()
    }

    /// Returns the par swap rate.
    #[must_use]
    pub const fn fair_rate(&self) -> Rate {
        self.fair_rate
    }

    /// Returns the swaption exercise rate.
    #[must_use]
    pub const fn exercise_rate(&self) -> Rate {
        self.exercise_rate
    }
}

impl CalibrationHelper for SwaptionHelper {
    fn calibration_error(&mut self) -> Result<Real> {
        self.base
            .calibration_error(|| self.model_value(), |vol| self.black_price(vol))
    }

    fn model_value(&self) -> Result<Real> {
        let pricer = self
            .pricer
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("no pricer set on SwaptionHelper".into()))?;
        pricer.npv(&self.args)
    }

    fn market_value(&self) -> Real {
        self.base
            .ensure_market_value(|vol| self.black_price(vol))
            .unwrap_or(Real::NAN)
    }

    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        self.base.implied_volatility(
            target_value,
            accuracy,
            max_evaluations,
            min_vol,
            max_vol,
            |vol| self.black_price(vol),
        )
    }

    fn black_price(&self, volatility: Volatility) -> Result<Real> {
        let opt_type = match self.args.swap_type {
            SwapType::Payer => OptionType::Call,
            SwapType::Receiver => OptionType::Put,
        };
        self.base.option_price(
            opt_type,
            self.exercise_rate,
            self.fair_rate,
            volatility,
            self.exercise_time_365,
            self.annuity,
        )
    }

    /// The times a tree needs to price the swaption: those of its exercise,
    /// and of its coupons once the dates within a week of the exercise are
    /// moved onto it.
    fn add_times_to(&self, times: &mut Vec<Time>) {
        let Ok(snapped) = self.args.snapped(&[self.args.exercise_date]) else {
            return;
        };
        for d in snapped.dates().chain([self.args.exercise_date]) {
            if d >= self.reference_date {
                times.push(self.day_counter.year_fraction(self.reference_date, d));
            }
        }
    }
}
