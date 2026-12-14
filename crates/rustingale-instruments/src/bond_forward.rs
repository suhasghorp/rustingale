//! Forward contract on a bond (`ql/instruments/bondforward.{hpp,cpp}` and
//! the `Forward` base in `ql/instruments/forward.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Natural, Position, Real, Result, ql_require};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, InterestRate, TimeUnit,
};

use crate::bonds::{Bond, BondResults};
use crate::instrument::Instrument;

/// The values of a [`BondForward`] (C++'s `performCalculations`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BondForwardResults {
    /// The bond's dirty price (`spotValue`).
    pub spot_value: Real,
    /// The discounted coupons paid between settlement and delivery
    /// (`spotIncome`).
    pub spot_income: Real,
    /// The dirty forward price (`forwardValue`).
    pub forward_value: Real,
    /// The contract's value: the payoff on the forward value, discounted
    /// from delivery (`NPV`).
    pub value: Real,
}

/// A forward contract on a bond, delivered on its maturity date
/// (`QuantLib::BondForward`).
///
/// As in C++, the spot value is the bond's dirty price (per 100 of
/// notional) while the income is in currency units; the two agree only for
/// a notional of 100 or when no coupon falls before delivery.
#[derive(Clone)]
pub struct BondForward {
    value_date: Date,
    maturity_date: Date,
    position: Position,
    strike: Real,
    settlement_days: Natural,
    day_counter: DayCounter,
    calendar: Calendar,
    bond: Bond,
    discount_curve: Arc<dyn YieldTermStructure>,
    income_discount_curve: Arc<dyn YieldTermStructure>,
}

impl std::fmt::Debug for BondForward {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BondForward")
            .field("value_date", &self.value_date)
            .field("maturity_date", &self.maturity_date)
            .field("position", &self.position)
            .field("strike", &self.strike)
            .field("settlement_days", &self.settlement_days)
            .finish_non_exhaustive()
    }
}

impl BondForward {
    /// Forward on `bond` agreed at `value_date` for delivery on
    /// `maturity_date` (adjusted with `convention` on `calendar`), at
    /// `strike`.
    ///
    /// # Errors
    /// Returns "negative strike given" for a negative strike.
    #[expect(clippy::too_many_arguments, reason = "C++'s constructor")]
    pub fn new(
        value_date: Date,
        maturity_date: Date,
        position: Position,
        strike: Real,
        settlement_days: Natural,
        day_counter: DayCounter,
        calendar: Calendar,
        convention: BusinessDayConvention,
        bond: Bond,
        discount_curve: Arc<dyn YieldTermStructure>,
        income_discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        ql_require!(strike >= 0.0, "negative strike given");
        let maturity_date = calendar.adjust(maturity_date, convention);
        Ok(Self {
            value_date,
            maturity_date,
            position,
            strike,
            settlement_days,
            day_counter,
            calendar,
            bond,
            discount_curve,
            income_discount_curve,
        })
    }

    /// The (adjusted) delivery date.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    /// The underlying bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// The day counter of the implied yield.
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    /// The settlement date: `settlement_days` business days after the
    /// evaluation date, never before the value date.
    ///
    /// # Errors
    /// Returns an error if the calendar cannot advance the date.
    pub fn settlement_date(&self, evaluation_date: Date) -> Result<Date> {
        let advanced = self.calendar.advance(
            evaluation_date,
            i32::try_from(self.settlement_days).unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        Ok(advanced.max(self.value_date))
    }

    /// The coupons paid after settlement and up to delivery, discounted on
    /// the income curve (`spotIncome`).
    ///
    /// # Errors
    /// Returns an error if a coupon amount or a discount factor fails.
    pub fn spot_income(&self, evaluation_date: Date) -> Result<Real> {
        let settlement = self.settlement_date(evaluation_date)?;
        let mut income = 0.0;
        for cf in self.bond.cashflows() {
            if cf.has_occurred_on(settlement, evaluation_date, Some(false), None) {
                continue;
            }
            if !cf.has_occurred_on(self.maturity_date, evaluation_date, Some(false), None) {
                break;
            }
            income += cf.amount(evaluation_date)?
                * self.income_discount_curve.discount(cf.date(), false)?;
        }
        Ok(income)
    }

    /// The forward's values, given the bond's engine `bond_results`.
    ///
    /// # Errors
    /// Returns an error if the bond's price, its income or a discount
    /// factor fails.
    pub fn calculate(
        &self,
        bond_results: &BondResults,
        evaluation_date: Date,
    ) -> Result<BondForwardResults> {
        let spot_value = self.bond.dirty_price(bond_results, evaluation_date)?;
        let spot_income = self.spot_income(evaluation_date)?;
        let discount = self.discount_curve.discount(self.maturity_date, false)?;
        let forward_value = (spot_value - spot_income) / discount;
        let payoff = match self.position {
            Position::Long => forward_value - self.strike,
            Position::Short => self.strike - forward_value,
        };
        Ok(BondForwardResults {
            spot_value,
            spot_income,
            forward_value,
            value: payoff * discount,
        })
    }

    /// The clean forward price: the dirty forward price less the bond's
    /// accrued at delivery.
    ///
    /// # Errors
    /// Returns an error if the accrued amount fails.
    pub fn clean_forward_price(
        &self,
        results: &BondForwardResults,
        evaluation_date: Date,
    ) -> Result<Real> {
        Ok(results.forward_value
            - self
                .bond
                .accrued_amount(Some(self.maturity_date), evaluation_date)?)
    }

    /// The yield earning `forward_value` from `underlying_spot_value`
    /// (less the income) between `settlement_date` and delivery
    /// (`impliedYield`).
    ///
    /// # Errors
    /// Returns an error if the income fails or the compound factor is not
    /// positive.
    pub fn implied_yield(
        &self,
        underlying_spot_value: Real,
        forward_value: Real,
        settlement_date: Date,
        compounding: Compounding,
        day_counter: &DayCounter,
        evaluation_date: Date,
    ) -> Result<InterestRate> {
        let t = day_counter.year_fraction(settlement_date, self.maturity_date);
        let factor = forward_value / (underlying_spot_value - self.spot_income(evaluation_date)?);
        InterestRate::implied_rate(
            factor,
            day_counter.clone(),
            compounding,
            Frequency::Annual,
            t,
        )
    }
}

impl Instrument for BondForward {
    /// Expired once delivery is on or before the settlement date.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date <= self.settlement_date(evaluation_date)?)
    }
}
