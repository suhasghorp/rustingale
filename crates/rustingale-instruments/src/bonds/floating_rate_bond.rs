//! Floating-rate bond (`ql/instruments/bonds/floatingratebond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::IborLeg;
use rustingale_core::{Natural, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::IborIndex;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};

use super::bond::Bond;
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// The terms of a [`FloatingRateBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct FloatingRateBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// Face amount.
    pub face_amount: Real,
    /// Coupon schedule.
    pub schedule: Schedule,
    /// The index.
    pub ibor_index: Arc<IborIndex>,
    /// Day counter of the coupon payments.
    pub payment_day_counter: DayCounter,
    /// Payment adjustment (`Following`).
    pub payment_convention: BusinessDayConvention,
    /// Fixing days; `None` takes the index's.
    pub fixing_days: Option<Natural>,
    /// Gearings (one of 1).
    pub gearings: Vec<Real>,
    /// Spreads (one of 0).
    pub spreads: Vec<Spread>,
    /// Caps (none).
    pub caps: Vec<Rate>,
    /// Floors (none).
    pub floors: Vec<Rate>,
    /// Whether coupons fix in arrears.
    pub in_arrears: bool,
    /// Redemption, percent of face (100).
    pub redemption: Real,
    /// Issue date.
    pub issue_date: Option<Date>,
    /// Ex-coupon period.
    pub ex_coupon: Option<ExCoupon>,
    /// Fixing-date adjustment (`Preceding`).
    pub fixing_convention: BusinessDayConvention,
}

impl FloatingRateBondTerms {
    /// The terms with C++'s defaults for the rest.
    pub fn new(
        settlement_days: Natural,
        face_amount: Real,
        schedule: Schedule,
        ibor_index: Arc<IborIndex>,
        payment_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            face_amount,
            schedule,
            ibor_index,
            payment_day_counter,
            payment_convention: BusinessDayConvention::Following,
            fixing_days: None,
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            redemption: 100.0,
            issue_date: None,
            ex_coupon: None,
            fixing_convention: BusinessDayConvention::Preceding,
        }
    }
}

/// A bond paying IBOR coupons (`QuantLib::FloatingRateBond`).
///
/// Capped or floored coupons need a pricer, set on
/// [`Bond::cashflows`] as in C++.
#[derive(Debug, Clone)]
pub struct FloatingRateBond {
    bond: Bond,
}

impl FloatingRateBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(terms: FloatingRateBondTerms) -> Result<Self> {
        let calendar = terms.schedule.calendar().clone();
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = IborLeg::new(terms.schedule, terms.ibor_index)
            .with_notionals(vec![terms.face_amount])
            .with_payment_day_counter(terms.payment_day_counter)
            .with_payment_adjustment(terms.payment_convention)
            .with_fixing_days_opt(terms.fixing_days)
            .with_gearings(terms.gearings)
            .with_spreads(terms.spreads)
            .with_caps(terms.caps)
            .with_floors(terms.floors)
            .in_arrears(terms.in_arrears)
            .with_fixing_convention(terms.fixing_convention);
        if let Some(ex) = terms.ex_coupon {
            let ex_calendar = ex.calendar.unwrap_or_else(|| calendar.clone());
            leg = leg.with_ex_coupon_period(ex.period, ex_calendar, ex.convention, ex.end_of_month);
        }
        let bond = Bond::from_coupons(
            terms.settlement_days,
            calendar,
            terms.issue_date,
            maturity_date,
            leg.build()?,
            &[terms.redemption],
        )?;
        ql_require!(
            bond.redemptions().len() == 1,
            "multiple redemptions created"
        );
        Ok(Self { bond })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Bond> for FloatingRateBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for FloatingRateBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
