//! A swaption builder with market conventions
//! (`ql/instruments/makeswaption.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::{Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::{
    PricingEngine, SettlementMethod, SettlementType, SwapType, Swaption, VanillaSwap,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Exercise, Period};

use crate::{DiscountingSwapEngine, MakeVanillaSwap};

/// When the option expires: after a tenor or on a fixing date.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Expiry {
    Tenor(Period),
    FixingDate(Date),
}

/// Builds a European [`Swaption`] on the swap a [`SwapIndex`] fixes on
/// (`QuantLib::MakeSwaption`).
///
/// Unlike C++, the builder sets no pricing engine: price the result with
/// an engine of choice. Overnight-indexed swap indexes are not supported
/// yet.
#[derive(Debug, Clone)]
#[must_use]
pub struct MakeSwaption {
    swap_index: Arc<SwapIndex>,
    evaluation_date: Date,
    expiry: Expiry,
    strike: Option<Rate>,
    settlement_type: SettlementType,
    settlement_method: SettlementMethod,
    option_convention: BusinessDayConvention,
    exercise_date: Option<Date>,
    exercise_calendar: Option<Calendar>,
    underlying_type: SwapType,
    nominal: Real,
    use_indexed_coupons: Option<bool>,
}

macro_rules! setter {
    ($(#[$doc:meta])* $name:ident, $field:ident: $ty:ty) => {
        $(#[$doc])*
        pub fn $name(mut self, value: $ty) -> Self {
            self.$field = value.into();
            self
        }
    };
}

impl MakeSwaption {
    fn with_expiry(
        swap_index: Arc<SwapIndex>,
        expiry: Expiry,
        strike: Option<Rate>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            swap_index,
            evaluation_date,
            expiry,
            strike,
            settlement_type: SettlementType::Physical,
            settlement_method: SettlementMethod::PhysicalOtc,
            option_convention: BusinessDayConvention::ModifiedFollowing,
            exercise_date: None,
            exercise_calendar: None,
            underlying_type: SwapType::Payer,
            nominal: 1.0,
            use_indexed_coupons: None,
        }
    }

    /// A swaption expiring `option_tenor` after the evaluation date at
    /// `strike`, or at the money without one.
    pub fn new(
        swap_index: Arc<SwapIndex>,
        option_tenor: Period,
        strike: Option<Rate>,
        evaluation_date: Date,
    ) -> Self {
        Self::with_expiry(
            swap_index,
            Expiry::Tenor(option_tenor),
            strike,
            evaluation_date,
        )
    }

    /// A swaption on the swap fixing on `fixing_date`.
    pub fn from_fixing_date(
        swap_index: Arc<SwapIndex>,
        fixing_date: Date,
        strike: Option<Rate>,
        evaluation_date: Date,
    ) -> Self {
        Self::with_expiry(
            swap_index,
            Expiry::FixingDate(fixing_date),
            strike,
            evaluation_date,
        )
    }

    setter!(
        /// The underlying's nominal (1).
        with_nominal, nominal: Real
    );
    setter!(
        /// The settlement type (physical).
        with_settlement_type, settlement_type: SettlementType
    );
    setter!(
        /// The settlement method (physical OTC).
        with_settlement_method, settlement_method: SettlementMethod
    );
    setter!(
        /// The convention rolling the option tenor (modified following).
        with_option_convention, option_convention: BusinessDayConvention
    );
    setter!(
        /// An exercise date before the fixing date.
        with_exercise_date, exercise_date: Date
    );
    setter!(
        /// The calendar the option tenor is rolled on (the index's fixing
        /// calendar).
        with_exercise_calendar, exercise_calendar: Calendar
    );
    setter!(
        /// Payer (the default) or receiver underlying.
        with_underlying_type, underlying_type: SwapType
    );
    setter!(
        /// Indexed (`Some(true)`) or par (`Some(false)`) floating coupons.
        with_indexed_coupons, use_indexed_coupons: Option<bool>
    );

    /// Par (`true`) or indexed (`false`) floating coupons.
    pub const fn with_at_par_coupons(mut self, flag: bool) -> Self {
        self.use_indexed_coupons = Some(!flag);
        self
    }

    /// The fixing date of the underlying.
    ///
    /// # Errors
    /// Returns an error if the date cannot be rolled.
    pub fn fixing_date(&self) -> Result<Date> {
        match self.expiry {
            Expiry::FixingDate(date) => Ok(date),
            Expiry::Tenor(tenor) => {
                let calendar = self
                    .exercise_calendar
                    .clone()
                    .unwrap_or_else(|| self.swap_index.fixing_calendar());
                let reference =
                    calendar.adjust(self.evaluation_date, BusinessDayConvention::Following);
                calendar.advance_period(reference, tenor, self.option_convention, false)
            }
        }
    }

    fn underlying(&self, fixing_date: Date, fixed_rate: Rate) -> Result<VanillaSwap> {
        let index = &self.swap_index;
        let convention = index.fixed_leg_convention();
        MakeVanillaSwap::new(
            index.tenor(),
            Arc::new(index.ibor_index().clone()),
            self.evaluation_date,
        )
        .with_fixed_rate(fixed_rate)
        .with_effective_date(index.value_date(fixing_date)?)
        .with_fixed_leg_calendar(index.fixing_calendar())
        .with_fixed_leg_day_count(index.day_counter().clone())
        .with_fixed_leg_tenor(index.fixed_leg_tenor())
        .with_fixed_leg_convention(convention)
        .with_fixed_leg_termination_date_convention(convention)
        .with_type(self.underlying_type)
        .with_nominal(self.nominal)
        .with_indexed_coupons(self.use_indexed_coupons)
        .build()
    }

    /// The fair rate of the underlying fixing on `fixing_date`, on the
    /// index's discount curve if exogenous, else its forwarding curve.
    fn atm_strike(&self, fixing_date: Date) -> Result<Rate> {
        let index = &self.swap_index;
        let forwarding = index.forwarding_term_structure().ok_or_else(|| {
            QlError::InvalidArgument(format!(
                "null term structure set to this instance of {}",
                index.name()
            ))
        })?;
        let curve = if index.exogenous_discount() {
            index.discounting_term_structure().unwrap_or(forwarding)
        } else {
            forwarding
        };
        let swap = self.underlying(fixing_date, 0.0)?;
        let results = DiscountingSwapEngine::new(Arc::clone(curve), self.evaluation_date)
            .with_include_settlement_date_flows(false)
            .calculate(&swap)?;
        swap.fair_rate(&results)
    }

    /// The swaption.
    ///
    /// # Errors
    /// Returns an error if the exercise date is after the fixing date, if
    /// an at-the-money strike has no forwarding curve, or if the swap
    /// cannot be built.
    pub fn build(&self) -> Result<Swaption> {
        let fixing_date = self.fixing_date()?;
        let exercise_date = match self.exercise_date {
            None => fixing_date,
            Some(date) => {
                ql_require!(
                    date <= fixing_date,
                    "exercise date ({date}) must be less than or equal to fixing date \
                     ({fixing_date})"
                );
                date
            }
        };
        let strike = self
            .strike
            .map_or_else(|| self.atm_strike(fixing_date), Ok)?;
        Swaption::new(
            &self.underlying(fixing_date, strike)?,
            Exercise::european(exercise_date),
            self.settlement_type,
            self.settlement_method,
        )
    }
}
