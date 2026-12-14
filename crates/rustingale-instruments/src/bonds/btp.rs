//! Italian government bonds: BTPs, CCTs on Euribor, and the basket of the
//! Rendistato index (`ql/instruments/bonds/btp.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Quote, Rate, Real, Result, Rounding, Size, Spread, ql_require};
use rustingale_indexes::{IborIndex, InterestRateIndex};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{Actual360, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, TimeUnit,
};

use super::bond::{Bond, BondPrice};
use super::bond_functions::YieldSolverOptions;
use super::fixed_rate_bond::{FixedRateBond, FixedRateBondTerms};
use super::floating_rate_bond::{FloatingRateBond, FloatingRateBondTerms};
use crate::instrument::Instrument;

/// Both bonds accrue per 100 of nominal to five decimals.
const ACCRUED_ROUNDING: Rounding = Rounding::closest(5);

/// Six-month coupons back from `maturity_date`, unadjusted.
fn semiannual_schedule(start_date: Date, maturity_date: Date) -> Result<Schedule> {
    Schedule::new(
        start_date,
        maturity_date,
        Period::new(6, TimeUnit::Months),
        Calendar::new(NullCalendar::new()),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        true,
        None,
        None,
    )
}

/// A start for a running bond whose own is not known: a whole number of
/// years before its maturity and not after `evaluation_date`, so that the
/// coupons still to be paid are right. It is what C++ takes when no start
/// date is given.
///
/// # Errors
/// Returns an error if the bond has matured.
pub fn placeholder_start_date(maturity_date: Date, evaluation_date: Date) -> Result<Date> {
    ql_require!(
        evaluation_date < maturity_date,
        "the bond matured on {maturity_date}, before {evaluation_date}"
    );
    let years = (maturity_date - evaluation_date) / 366 + 1;
    maturity_date.checked_sub_period(Period::new(years, TimeUnit::Years))
}

/// A Certificato di Credito del Tesoro on 6-month Euribor
/// (`QuantLib::CCTEU`): a floating-rate note paying a spread.
#[derive(Debug, Clone)]
pub struct Ccteu {
    bond: Bond,
}

impl Ccteu {
    /// The note of nominal 100 paying `euribor_6m` plus `spread`.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(
        maturity_date: Date,
        spread: Spread,
        euribor_6m: Arc<IborIndex>,
        start_date: Date,
        issue_date: Option<Date>,
    ) -> Result<Self> {
        let fixing_days = euribor_6m.fixing_days();
        let bond = FloatingRateBond::new(FloatingRateBondTerms {
            fixing_days: Some(fixing_days),
            spreads: vec![spread],
            issue_date,
            ..FloatingRateBondTerms::new(
                2,
                100.0,
                semiannual_schedule(start_date, maturity_date)?,
                euribor_6m,
                DayCounter::new(Actual360::new()),
            )
        })?;
        Ok(Self {
            bond: bond.bond().clone().with_accrued_rounding(ACCRUED_ROUNDING),
        })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Bond> for Ccteu {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for Ccteu {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}

/// A Buono del Tesoro Poliennale (`QuantLib::BTP`): a fixed-rate bond
/// paying twice a year.
#[derive(Debug, Clone)]
pub struct Btp {
    bond: Bond,
}

impl Btp {
    /// The bond of nominal 100 paying `fixed_rate`.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(
        maturity_date: Date,
        fixed_rate: Rate,
        start_date: Date,
        issue_date: Option<Date>,
    ) -> Result<Self> {
        Self::with_redemption(maturity_date, fixed_rate, 100.0, start_date, issue_date)
    }

    /// The bond redeeming at `redemption` percent, as the one maturing in
    /// May 2037 does at 99.999.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn with_redemption(
        maturity_date: Date,
        fixed_rate: Rate,
        redemption: Real,
        start_date: Date,
        issue_date: Option<Date>,
    ) -> Result<Self> {
        let bond = FixedRateBond::new(FixedRateBondTerms {
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            redemption,
            issue_date,
            payment_calendar: Some(Calendar::new(Target::new())),
            ..FixedRateBondTerms::new(
                2,
                100.0,
                semiannual_schedule(start_date, maturity_date)?,
                vec![fixed_rate],
                Self::day_counter(),
            )
        })?;
        Ok(Self {
            bond: bond.bond().clone().with_accrued_rounding(ACCRUED_ROUNDING),
        })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// The day counter of the coupons and of the yield: Actual/Actual
    /// (ISMA).
    pub fn day_counter() -> DayCounter {
        DayCounter::new(ActualActual::new(ActualActualConvention::ISMA))
    }

    /// The yield at `clean_price`, compounded annually on Actual/Actual
    /// (ISMA). C++ looks for it to within 1e-8 by default, unlike
    /// [`YieldSolverOptions`].
    ///
    /// # Errors
    /// Returns an error if the solver fails.
    pub fn yield_rate(
        &self,
        clean_price: Real,
        settlement: Date,
        evaluation_date: Date,
        options: YieldSolverOptions,
    ) -> Result<Rate> {
        self.bond.yield_from_price(
            BondPrice::clean(clean_price),
            &Self::day_counter(),
            Compounding::Compounded,
            Frequency::Annual,
            settlement,
            evaluation_date,
            options,
        )
    }
}

impl AsRef<Bond> for Btp {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for Btp {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}

/// One of the bonds of a [`RendistatoBasket`].
#[derive(Clone)]
pub struct RendistatoBond {
    /// The bond.
    pub btp: Arc<Btp>,
    /// The amount outstanding.
    pub outstanding: Real,
    /// The clean price.
    pub clean_price: Arc<dyn Quote>,
}

impl std::fmt::Debug for RendistatoBond {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RendistatoBond")
            .field("btp", &self.btp)
            .field("outstanding", &self.outstanding)
            .finish_non_exhaustive()
    }
}

/// The BTPs the Rendistato index averages the yield of
/// (`QuantLib::RendistatoBasket`).
#[derive(Debug, Clone)]
pub struct RendistatoBasket {
    bonds: Vec<RendistatoBond>,
    outstanding: Real,
}

impl RendistatoBasket {
    /// The basket of `bonds`.
    ///
    /// # Errors
    /// Returns an error if there are no bonds, if one has a negative
    /// outstanding amount, or if none has a positive one.
    pub fn new(bonds: Vec<RendistatoBond>) -> Result<Self> {
        ql_require!(!bonds.is_empty(), "empty Rendistato basket");
        for (i, bond) in bonds.iter().enumerate() {
            ql_require!(
                bond.outstanding >= 0.0,
                "negative outstanding for bond {}, maturity {:?}",
                i + 1,
                bond.btp.bond().maturity_date()
            );
        }
        let outstanding = bonds.iter().map(|bond| bond.outstanding).sum();
        ql_require!(outstanding > 0.0, "no bond of the basket is outstanding");
        Ok(Self { bonds, outstanding })
    }

    /// The number of bonds.
    pub fn size(&self) -> Size {
        self.bonds.len()
    }

    /// The bonds, with their outstanding amounts and clean prices.
    pub fn bonds(&self) -> &[RendistatoBond] {
        &self.bonds
    }

    /// The total amount outstanding.
    pub const fn outstanding(&self) -> Real {
        self.outstanding
    }

    /// Each bond's share of the amount outstanding.
    pub fn weights(&self) -> impl Iterator<Item = Real> + '_ {
        self.bonds
            .iter()
            .map(|bond| bond.outstanding / self.outstanding)
    }
}
