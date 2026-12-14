//! Fixed-rate bond (`ql/instruments/bonds/fixedratebond.{hpp,cpp}`).

use rustingale_cashflows::FixedRateLeg;
use rustingale_core::{Compounding, Natural, QlError, Rate, Real, Result, ql_require};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Schedule};

use super::bond::Bond;
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// The terms of a [`FixedRateBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct FixedRateBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// Face amount.
    pub face_amount: Real,
    /// Coupon schedule.
    pub schedule: Schedule,
    /// Coupon rates, one per period (the last one repeats).
    pub coupons: Vec<Rate>,
    /// Accrual day counter.
    pub accrual_day_counter: DayCounter,
    /// Payment adjustment (`Following`).
    pub payment_convention: BusinessDayConvention,
    /// Redemption, percent of face (100).
    pub redemption: Real,
    /// Issue date.
    pub issue_date: Option<Date>,
    /// Payment calendar; `None` takes the schedule's.
    pub payment_calendar: Option<Calendar>,
    /// Ex-coupon period.
    pub ex_coupon: Option<ExCoupon>,
    /// Day counter of the first period, if different.
    pub first_period_day_counter: Option<DayCounter>,
}

impl FixedRateBondTerms {
    /// The terms with C++'s defaults for the rest.
    pub fn new(
        settlement_days: Natural,
        face_amount: Real,
        schedule: Schedule,
        coupons: Vec<Rate>,
        accrual_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            face_amount,
            schedule,
            coupons,
            accrual_day_counter,
            payment_convention: BusinessDayConvention::Following,
            redemption: 100.0,
            issue_date: None,
            payment_calendar: None,
            ex_coupon: None,
            first_period_day_counter: None,
        }
    }
}

/// A bond paying fixed coupons (`QuantLib::FixedRateBond`).
#[derive(Debug, Clone)]
pub struct FixedRateBond {
    bond: Bond,
    frequency: Frequency,
    day_counter: DayCounter,
    first_period_day_counter: Option<DayCounter>,
}

impl FixedRateBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(terms: FixedRateBondTerms) -> Result<Self> {
        let calendar = terms
            .payment_calendar
            .unwrap_or_else(|| terms.schedule.calendar().clone());
        let frequency = match terms.schedule.tenor() {
            Some(tenor) => tenor.frequency()?,
            None => Frequency::NoFrequency,
        };
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = FixedRateLeg::new(terms.schedule)
            .with_notionals(vec![terms.face_amount])
            .with_coupon_rates(
                &terms.coupons,
                terms.accrual_day_counter.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_calendar(calendar.clone())
            .with_payment_adjustment(terms.payment_convention);
        if let Some(dc) = &terms.first_period_day_counter {
            leg = leg.with_first_period_day_counter(dc.clone());
        }
        if let Some(ex) = terms.ex_coupon {
            let ex_calendar = ex
                .calendar
                .ok_or_else(|| QlError::InvalidArgument("no ex-coupon calendar given".into()))?;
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
        Ok(Self {
            bond,
            frequency,
            day_counter: terms.accrual_day_counter,
            first_period_day_counter: terms.first_period_day_counter,
        })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// The coupon frequency.
    pub const fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// The accrual day counter.
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    /// The first period's day counter, if different.
    pub const fn first_period_day_counter(&self) -> Option<&DayCounter> {
        self.first_period_day_counter.as_ref()
    }
}

impl AsRef<Bond> for FixedRateBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for FixedRateBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
