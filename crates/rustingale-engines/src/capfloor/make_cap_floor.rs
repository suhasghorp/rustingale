//! Builders of market-standard caps and floors
//! (`ql/instruments/make{capfloor,yoyinflationcapfloor}.{hpp,cpp}`).
//!
//! They live with the engines because the swap builder they use does.

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, Leg, YoYInflationLeg};
use rustingale_core::{Natural, QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::{CpiInterpolationType, IborIndex, YoYInflationIndex};
use rustingale_instruments::{CapFloor, CapFloorType, YoYInflationCapFloor};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
    TimeUnit,
};

use crate::swap::MakeVanillaSwap;

/// The strike of a cap or floor being built.
#[derive(Clone)]
enum Strike {
    At(Rate),
    /// At the money on this discount curve.
    AtTheMoney(Arc<dyn YieldTermStructure>),
}

impl std::fmt::Debug for Strike {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::At(rate) => write!(f, "At({rate})"),
            Self::AtTheMoney(_) => f.write_str("AtTheMoney"),
        }
    }
}

impl Strike {
    fn rate(&self, leg: &Leg, evaluation_date: Date) -> Result<Rate> {
        match self {
            Self::At(rate) => Ok(*rate),
            Self::AtTheMoney(curve) => CashFlows::atm_rate(
                leg,
                curve.as_ref(),
                false,
                Some(curve.reference_date()),
                None,
                evaluation_date,
                None,
            ),
        }
    }
}

fn no_strike() -> QlError {
    QlError::InvalidArgument("neither a strike nor a curve to find it on was given".into())
}

/// Drops the first coupon if asked to, and all but the last if asked to.
fn trimmed(mut leg: Leg, first_excluded: bool, as_optionlet: bool) -> Leg {
    if first_excluded && !leg.is_empty() {
        leg.remove(0);
    }
    if as_optionlet && leg.len() > 1 {
        leg.drain(..leg.len() - 1);
    }
    leg
}

/// Defines by-value builder setters passing on to the swap builder's.
macro_rules! swap_setter {
    ($(#[$doc:meta])* $name:ident, $inner:ident, $ty:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: $ty) -> Self {
            self.swap = self.swap.$inner(value);
            self
        }
    };
}

/// Builds a [`CapFloor`] on the floating leg of a market-standard swap
/// (`QuantLib::MakeCapFloor`).
///
/// Unless it starts forward, the first optionlet, whose rate is about to
/// fix, is left out. A strike, or a curve to find the at-the-money one on,
/// is needed; C++ takes that curve from a Black or Bachelier engine given to
/// the builder.
#[derive(Clone)]
pub struct MakeCapFloor {
    cap_floor_type: CapFloorType,
    swap: MakeVanillaSwap,
    strike: Option<Strike>,
    first_caplet_excluded: bool,
    as_optionlet: bool,
    evaluation_date: Date,
}

impl std::fmt::Debug for MakeCapFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeCapFloor")
            .field("cap_floor_type", &self.cap_floor_type)
            .field("strike", &self.strike)
            .field("first_caplet_excluded", &self.first_caplet_excluded)
            .field("as_optionlet", &self.as_optionlet)
            .finish_non_exhaustive()
    }
}

impl MakeCapFloor {
    /// A cap, floor or collar of length `tenor` on `ibor_index`, starting
    /// spot.
    pub fn new(
        cap_floor_type: CapFloorType,
        tenor: Period,
        ibor_index: Arc<IborIndex>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            cap_floor_type,
            // only the floating leg is used: these are there so that the
            // fixed one needs no default for its currency
            swap: MakeVanillaSwap::new(tenor, ibor_index, evaluation_date)
                .with_fixed_rate(0.0)
                .with_fixed_leg_tenor(Period::new(1, TimeUnit::Years))
                .with_fixed_leg_day_count(DayCounter::new(Actual365Fixed::new())),
            strike: None,
            first_caplet_excluded: true,
            as_optionlet: false,
            evaluation_date,
        }
    }

    /// The strike. A collar gets it as both the cap's and the floor's.
    #[must_use]
    pub fn with_strike(mut self, strike: Rate) -> Self {
        self.strike = Some(Strike::At(strike));
        self
    }

    /// Strikes at the money on `discount_curve`.
    #[must_use]
    pub fn with_atm_strike(mut self, discount_curve: Arc<dyn YieldTermStructure>) -> Self {
        self.strike = Some(Strike::AtTheMoney(discount_curve));
        self
    }

    /// Starts this long after the spot date; the first optionlet is then
    /// kept, unless the delay is zero days.
    #[must_use]
    pub fn with_forward_start(mut self, forward_start: Period) -> Self {
        self.first_caplet_excluded = forward_start.length() == 0;
        self.swap = self.swap.with_forward_start(forward_start);
        self
    }

    /// Starts on `effective_date`, with or without the first optionlet.
    #[must_use]
    pub fn with_effective_date(
        mut self,
        effective_date: Date,
        first_caplet_excluded: bool,
    ) -> Self {
        self.first_caplet_excluded = first_caplet_excluded;
        self.swap = self.swap.with_effective_date(effective_date);
        self
    }

    /// Only the last optionlet.
    #[must_use]
    pub const fn as_optionlet(mut self, flag: bool) -> Self {
        self.as_optionlet = flag;
        self
    }

    swap_setter!(
        /// The nominal (one).
        with_nominal,
        with_nominal,
        Real
    );
    swap_setter!(
        /// The tenor of each optionlet; defaults to the index's.
        with_tenor,
        with_floating_leg_tenor,
        Period
    );
    swap_setter!(
        /// The calendar; defaults to the index's.
        with_calendar,
        with_floating_leg_calendar,
        Calendar
    );
    swap_setter!(
        /// The business-day convention; defaults to the index's.
        with_convention,
        with_floating_leg_convention,
        BusinessDayConvention
    );
    swap_setter!(
        /// The convention for the last date; defaults to the index's.
        with_termination_date_convention,
        with_floating_leg_termination_date_convention,
        BusinessDayConvention
    );
    swap_setter!(
        /// How dates are generated (backward).
        with_rule,
        with_floating_leg_rule,
        DateGenerationRule
    );
    swap_setter!(
        /// Whether dates stay at month end (no).
        with_end_of_month,
        with_floating_leg_end_of_month,
        bool
    );
    swap_setter!(
        /// The end of an irregular first period.
        with_first_date,
        with_floating_leg_first_date,
        Date
    );
    swap_setter!(
        /// The start of an irregular last period.
        with_next_to_last_date,
        with_floating_leg_next_to_last_date,
        Date
    );
    swap_setter!(
        /// The day counter; defaults to the index's.
        with_day_count,
        with_floating_leg_day_count,
        DayCounter
    );

    /// The cap or floor.
    ///
    /// # Errors
    /// Returns an error if no strike nor curve was given, or if the leg or
    /// the at-the-money rate cannot be computed.
    pub fn build(&self) -> Result<CapFloor> {
        let strike = self.strike.as_ref().ok_or_else(no_strike)?;
        let leg = trimmed(
            self.swap.build()?.floating_leg().clone(),
            self.first_caplet_excluded,
            self.as_optionlet,
        );
        let strikes = vec![strike.rate(&leg, self.evaluation_date)?];
        CapFloor::new(self.cap_floor_type, leg, strikes.clone(), strikes)
    }
}

/// Builds a [`YoYInflationCapFloor`] on a yearly leg
/// (`QuantLib::MakeYoYInflationCapFloor`).
///
/// The evaluation date stands in for C++'s global one. A strike, or a curve
/// to find the at-the-money one on, is needed.
#[derive(Clone)]
pub struct MakeYoYInflationCapFloor {
    cap_floor_type: CapFloorType,
    index: Arc<YoYInflationIndex>,
    years: Natural,
    calendar: Calendar,
    observation_lag: Period,
    interpolation: CpiInterpolationType,
    evaluation_date: Date,
    strike: Option<Strike>,
    first_caplet_excluded: bool,
    as_optionlet: bool,
    effective_date: Option<Date>,
    forward_start: Period,
    day_counter: DayCounter,
    payment_convention: BusinessDayConvention,
    fixing_days: Natural,
    nominal: Real,
}

impl std::fmt::Debug for MakeYoYInflationCapFloor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeYoYInflationCapFloor")
            .field("cap_floor_type", &self.cap_floor_type)
            .field("years", &self.years)
            .field("strike", &self.strike)
            .field("first_caplet_excluded", &self.first_caplet_excluded)
            .field("as_optionlet", &self.as_optionlet)
            .finish_non_exhaustive()
    }
}

impl MakeYoYInflationCapFloor {
    /// A cap, floor or collar of `years` years on `index`, starting on the
    /// evaluation date: 30/360 on a nominal of a million, paid modified
    /// following.
    pub fn new(
        cap_floor_type: CapFloorType,
        index: Arc<YoYInflationIndex>,
        years: Natural,
        calendar: Calendar,
        observation_lag: Period,
        interpolation: CpiInterpolationType,
        evaluation_date: Date,
    ) -> Self {
        Self {
            cap_floor_type,
            index,
            years,
            calendar,
            observation_lag,
            interpolation,
            evaluation_date,
            strike: None,
            first_caplet_excluded: false,
            as_optionlet: false,
            effective_date: None,
            forward_start: Period::new(0, TimeUnit::Days),
            day_counter: DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            fixing_days: 0,
            nominal: 1_000_000.0,
        }
    }

    /// The nominal.
    #[must_use]
    pub const fn with_nominal(mut self, nominal: Real) -> Self {
        self.nominal = nominal;
        self
    }

    /// The start date, instead of one derived from the evaluation date.
    #[must_use]
    pub const fn with_effective_date(mut self, effective_date: Date) -> Self {
        self.effective_date = Some(effective_date);
        self
    }

    /// Leaves the first optionlet out. C++ declares this and does not
    /// define it.
    #[must_use]
    pub const fn with_first_caplet_excluded(mut self) -> Self {
        self.first_caplet_excluded = true;
        self
    }

    /// The day counter of the payments.
    #[must_use]
    pub fn with_payment_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.day_counter = day_counter;
        self
    }

    /// The business-day convention of the payments.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_convention = convention;
        self
    }

    /// Business days from the evaluation date to the spot date. As in C++,
    /// they don't move the fixings.
    #[must_use]
    pub const fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = fixing_days;
        self
    }

    /// Only the last optionlet.
    #[must_use]
    pub const fn as_optionlet(mut self, flag: bool) -> Self {
        self.as_optionlet = flag;
        self
    }

    /// The strike. A collar gets it as both the cap's and the floor's.
    #[must_use]
    pub fn with_strike(mut self, strike: Rate) -> Self {
        self.strike = Some(Strike::At(strike));
        self
    }

    /// Strikes at the money on `nominal_curve`.
    #[must_use]
    pub fn with_atm_strike(mut self, nominal_curve: Arc<dyn YieldTermStructure>) -> Self {
        self.strike = Some(Strike::AtTheMoney(nominal_curve));
        self
    }

    /// Starts this long after the spot date.
    #[must_use]
    pub const fn with_forward_start(mut self, forward_start: Period) -> Self {
        self.forward_start = forward_start;
        self
    }

    /// The cap or floor.
    ///
    /// # Errors
    /// Returns an error if no strike nor curve was given, or if the leg or
    /// the at-the-money rate cannot be computed.
    pub fn build(&self) -> Result<YoYInflationCapFloor> {
        let strike = self.strike.as_ref().ok_or_else(no_strike)?;
        ql_require!(self.years > 0, "the cap or floor must last a year at least");
        let days = |n: Natural| {
            i32::try_from(n).map_err(|_| QlError::InvalidArgument(format!("{n} is too many")))
        };
        let start = match self.effective_date {
            Some(date) => date,
            None => {
                self.calendar.advance(
                    self.evaluation_date,
                    days(self.fixing_days)?,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )? + self.forward_start
            }
        };
        let end = self.calendar.advance(
            start,
            days(self.years)?,
            TimeUnit::Years,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let schedule = Schedule::new(
            start,
            end,
            Period::new(1, TimeUnit::Years),
            self.calendar.clone(),
            BusinessDayConvention::Unadjusted,
            BusinessDayConvention::Unadjusted,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )?;
        let leg = YoYInflationLeg::new(
            schedule,
            self.calendar.clone(),
            Arc::clone(&self.index),
            self.observation_lag,
            self.interpolation,
        )
        .with_payment_adjustment(self.payment_convention)
        .with_payment_day_counter(self.day_counter.clone())
        .with_notional(self.nominal)
        .build()?;
        let leg = trimmed(leg, self.first_caplet_excluded, self.as_optionlet);
        let strikes = vec![strike.rate(&leg, self.evaluation_date)?];
        YoYInflationCapFloor::new(self.cap_floor_type, leg, strikes.clone(), strikes)
    }
}
