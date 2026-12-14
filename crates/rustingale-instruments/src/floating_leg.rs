//! An Ibor or overnight floating leg, as the C++ instruments build one when
//! their Ibor index may be an overnight index.

use std::sync::Arc;

use rustingale_cashflows::{IborLeg, Leg, OvernightLeg, StubIndexSelection};
use rustingale_core::{Integer, Natural, Real, Result, Spread};
use rustingale_indexes::{IborIndex, OvernightIndex, RateAveragingType};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Schedule};

/// How an overnight floating leg observes its rates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OvernightConventions {
    /// Whether the coupons use telescopic value dates.
    pub telescopic_value_dates: bool,
    /// Compounded or arithmetic averaging.
    pub averaging_method: RateAveragingType,
    /// Lookback days; `None` takes the index's fixing days.
    pub lookback_days: Option<Natural>,
    /// Lockout days.
    pub lockout_days: Natural,
    /// Whether the observation period is shifted by the lookback.
    pub apply_observation_shift: bool,
    /// Whether the spread is compounded daily.
    pub compound_spread_daily: bool,
    /// Evaluation date the telescopic value dates are built against.
    pub evaluation_date: Option<Date>,
}

impl Default for OvernightConventions {
    /// C++'s defaults: compounded, no lookback override, lockout, shift or
    /// daily spread compounding.
    fn default() -> Self {
        Self {
            telescopic_value_dates: false,
            averaging_method: RateAveragingType::Compound,
            lookback_days: None,
            lockout_days: 0,
            apply_observation_shift: false,
            compound_spread_daily: false,
            evaluation_date: None,
        }
    }
}

/// The index of a floating leg. C++ takes an Ibor index and builds an
/// overnight leg when it is an overnight index.
#[derive(Debug, Clone)]
pub enum FloatingLegIndex {
    /// An Ibor index: an Ibor leg.
    Ibor(Arc<IborIndex>),
    /// An overnight index: compounded or averaged overnight coupons.
    Overnight(Arc<OvernightIndex>, OvernightConventions),
}

/// What a floating leg is built with besides its schedule and index; the
/// options left `None` keep the leg builders' defaults.
#[derive(Debug, Clone)]
pub struct FloatingLegSpec {
    /// Nominals, the last one repeated.
    pub nominals: Vec<Real>,
    /// Gearings; empty is one.
    pub gearings: Vec<Real>,
    /// Spreads; empty is zero.
    pub spreads: Vec<Spread>,
    /// Accrual day counter; `None` takes the index's.
    pub payment_day_counter: Option<DayCounter>,
    /// Payment convention.
    pub payment_convention: Option<BusinessDayConvention>,
    /// Coupon payment lag in days.
    pub payment_lag: Integer,
    /// Payment calendar; `None` takes the schedule's.
    pub payment_calendar: Option<Calendar>,
    /// Overrides the indexed/par default; Ibor legs only.
    pub use_indexed_coupons: Option<bool>,
    /// Index selection for irregular coupons; Ibor legs only.
    pub stub_index_selection: Option<StubIndexSelection>,
}

impl FloatingLegSpec {
    /// Nominals, gearings and spreads, with every other option at its
    /// default.
    pub const fn new(nominals: Vec<Real>, gearings: Vec<Real>, spreads: Vec<Spread>) -> Self {
        Self {
            nominals,
            gearings,
            spreads,
            payment_day_counter: None,
            payment_convention: None,
            payment_lag: 0,
            payment_calendar: None,
            use_indexed_coupons: None,
            stub_index_selection: None,
        }
    }
}

impl FloatingLegIndex {
    /// The Ibor or overnight coupons on `schedule`.
    ///
    /// # Errors
    /// Returns an error if the leg cannot be built.
    pub fn leg(&self, schedule: &Schedule, spec: FloatingLegSpec) -> Result<Leg> {
        match self {
            Self::Overnight(index, conventions) => {
                let mut leg = OvernightLeg::new(schedule.clone(), Arc::clone(index))
                    .with_notionals(spec.nominals)
                    .with_payment_lag(spec.payment_lag)
                    .with_spreads(spec.spreads)
                    .with_gearings(spec.gearings)
                    .with_telescopic_value_dates(conventions.telescopic_value_dates)
                    .with_averaging_method(conventions.averaging_method)
                    .with_lockout_days(conventions.lockout_days)
                    .with_observation_shift(conventions.apply_observation_shift)
                    .compounding_spread_daily(conventions.compound_spread_daily);
                if let Some(dc) = spec.payment_day_counter {
                    leg = leg.with_payment_day_counter(dc);
                }
                if let Some(convention) = spec.payment_convention {
                    leg = leg.with_payment_adjustment(convention);
                }
                if let Some(calendar) = spec.payment_calendar {
                    leg = leg.with_payment_calendar(calendar);
                }
                if let Some(days) = conventions.lookback_days {
                    leg = leg.with_lookback_days(days);
                }
                leg.build(conventions.evaluation_date)
            }
            Self::Ibor(index) => {
                let mut leg = IborLeg::new(schedule.clone(), Arc::clone(index))
                    .with_notionals(spec.nominals)
                    .with_payment_lag(spec.payment_lag)
                    .with_spreads(spec.spreads)
                    .with_gearings(spec.gearings)
                    .with_indexed_coupons(spec.use_indexed_coupons);
                if let Some(dc) = spec.payment_day_counter {
                    leg = leg.with_payment_day_counter(dc);
                }
                if let Some(convention) = spec.payment_convention {
                    leg = leg.with_payment_adjustment(convention);
                }
                if let Some(calendar) = spec.payment_calendar {
                    leg = leg.with_payment_calendar(calendar);
                }
                if let Some(selection) = spec.stub_index_selection {
                    leg = leg.with_stub_index_selection(selection);
                }
                leg.build()
            }
        }
    }
}
