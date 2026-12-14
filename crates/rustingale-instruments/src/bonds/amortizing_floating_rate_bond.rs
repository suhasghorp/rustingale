//! Amortizing floating-rate bond
//! (`ql/instruments/bonds/amortizingfloatingratebond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::IborLeg;
use rustingale_core::{Integer, Natural, Rate, Real, Result, Spread};
use rustingale_indexes::IborIndex;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};

use super::bond::Bond;
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// The terms of a [`AmortizingFloatingRateBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct AmortizingFloatingRateBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// The notional of each coupon period (the last one repeats).
    pub notionals: Vec<Real>,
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
    /// Redemption of each notional change, percent (one of 100).
    pub redemptions: Vec<Real>,
    /// Issue date.
    pub issue_date: Option<Date>,
    /// Ex-coupon period.
    pub ex_coupon: Option<ExCoupon>,
    /// Payment lag in business days.
    pub payment_lag: Integer,
}

impl AmortizingFloatingRateBondTerms {
    /// The terms with C++'s defaults for the rest.
    pub fn new(
        settlement_days: Natural,
        notionals: Vec<Real>,
        schedule: Schedule,
        ibor_index: Arc<IborIndex>,
        payment_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            notionals,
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
            redemptions: vec![100.0],
            issue_date: None,
            ex_coupon: None,
            payment_lag: 0,
        }
    }
}

/// A bond paying IBOR coupons on a notional that changes from one coupon to
/// the next, repaying (or drawing) the difference
/// (`QuantLib::AmortizingFloatingRateBond`).
///
/// Capped or floored coupons need a pricer, set on
/// [`Bond::cashflows`] as in C++.
#[derive(Debug, Clone)]
pub struct AmortizingFloatingRateBond {
    bond: Bond,
}

impl AmortizingFloatingRateBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(terms: AmortizingFloatingRateBondTerms) -> Result<Self> {
        let calendar = terms.schedule.calendar().clone();
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = IborLeg::new(terms.schedule, terms.ibor_index)
            .with_notionals(terms.notionals)
            .with_payment_day_counter(terms.payment_day_counter)
            .with_payment_adjustment(terms.payment_convention)
            .with_fixing_days_opt(terms.fixing_days)
            .with_gearings(terms.gearings)
            .with_spreads(terms.spreads)
            .with_caps(terms.caps)
            .with_floors(terms.floors)
            .in_arrears(terms.in_arrears)
            .with_payment_lag(terms.payment_lag);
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
            &terms.redemptions,
        )?;
        Ok(Self { bond })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Bond> for AmortizingFloatingRateBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for AmortizingFloatingRateBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
