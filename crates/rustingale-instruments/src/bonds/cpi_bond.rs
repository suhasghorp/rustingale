//! CPI bond (`ql/instruments/bonds/cpibond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CPILeg;
use rustingale_core::{Natural, QlError, Rate, Real, Result};
use rustingale_indexes::{CpiInterpolationType, ZeroInflationIndex};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, Schedule,
};

use super::bond::Bond;
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// The terms of a [`CPIBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct CPIBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// Face amount.
    pub face_amount: Real,
    /// The base CPI the coupons and redemption grow from; `None` takes
    /// the index's fixing at each period's lagged start (C++'s null).
    pub base_cpi: Option<Real>,
    /// Observation lag.
    pub observation_lag: Period,
    /// The CPI index.
    pub cpi_index: Arc<ZeroInflationIndex>,
    /// How the index is observed.
    pub observation_interpolation: CpiInterpolationType,
    /// Coupon schedule.
    pub schedule: Schedule,
    /// Real coupon rates, one per period (the last one repeats).
    pub coupons: Vec<Rate>,
    /// Accrual day counter.
    pub accrual_day_counter: DayCounter,
    /// Payment adjustment (`ModifiedFollowing`).
    pub payment_convention: BusinessDayConvention,
    /// Issue date.
    pub issue_date: Option<Date>,
    /// Payment calendar; `None` takes the schedule's.
    pub payment_calendar: Option<Calendar>,
    /// Ex-coupon period.
    pub ex_coupon: Option<ExCoupon>,
}

impl CPIBondTerms {
    /// The terms with C++'s defaults for the rest.
    #[expect(clippy::too_many_arguments, reason = "C++'s required arguments")]
    pub fn new(
        settlement_days: Natural,
        face_amount: Real,
        base_cpi: Option<Real>,
        observation_lag: Period,
        cpi_index: Arc<ZeroInflationIndex>,
        observation_interpolation: CpiInterpolationType,
        schedule: Schedule,
        coupons: Vec<Rate>,
        accrual_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            face_amount,
            base_cpi,
            observation_lag,
            cpi_index,
            observation_interpolation,
            schedule,
            coupons,
            accrual_day_counter,
            payment_convention: BusinessDayConvention::ModifiedFollowing,
            issue_date: None,
            payment_calendar: None,
            ex_coupon: None,
        }
    }
}

/// A bond paying real coupons on a notional growing with a CPI index, and
/// the grown notional at maturity (`QuantLib::CPIBond`).
///
/// The coupons and the final flow pay the full inflated notional (C++'s
/// non-deprecated constructor, `growthOnly` false).
#[derive(Debug, Clone)]
pub struct CPIBond {
    bond: Bond,
    frequency: Frequency,
    day_counter: DayCounter,
    base_cpi: Option<Real>,
    observation_lag: Period,
    cpi_index: Arc<ZeroInflationIndex>,
    observation_interpolation: CpiInterpolationType,
}

impl CPIBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the leg cannot be built.
    pub fn new(terms: CPIBondTerms) -> Result<Self> {
        let calendar = terms
            .payment_calendar
            .unwrap_or_else(|| terms.schedule.calendar().clone());
        let frequency = match terms.schedule.tenor() {
            Some(tenor) => tenor.frequency()?,
            None => Frequency::NoFrequency,
        };
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = CPILeg::new(
            terms.schedule,
            Arc::clone(&terms.cpi_index),
            terms.base_cpi,
            terms.observation_lag,
        )
        .with_notional(terms.face_amount)
        .with_fixed_rates(terms.coupons)
        .with_payment_day_counter(terms.accrual_day_counter.clone())
        .with_payment_adjustment(terms.payment_convention)
        .with_payment_calendar(calendar.clone())
        .with_observation_interpolation(terms.observation_interpolation)
        .with_subtract_inflation_nominal(false);
        if let Some(ex) = terms.ex_coupon {
            let ex_calendar = ex
                .calendar
                .ok_or_else(|| QlError::InvalidArgument("no ex-coupon calendar given".into()))?;
            leg = leg.with_ex_coupon_period(ex.period, ex_calendar, ex.convention, ex.end_of_month);
        }
        let bond = Bond::with_final_redemption(
            terms.settlement_days,
            calendar,
            terms.issue_date,
            maturity_date,
            leg.build()?,
        )?;
        Ok(Self {
            bond,
            frequency,
            day_counter: terms.accrual_day_counter,
            base_cpi: terms.base_cpi,
            observation_lag: terms.observation_lag,
            cpi_index: terms.cpi_index,
            observation_interpolation: terms.observation_interpolation,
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

    /// Whether only the inflation growth is paid: always `false`.
    pub const fn growth_only(&self) -> bool {
        false
    }

    /// The base CPI, if given.
    pub const fn base_cpi(&self) -> Option<Real> {
        self.base_cpi
    }

    /// The observation lag.
    pub const fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    /// The CPI index.
    pub const fn cpi_index(&self) -> &Arc<ZeroInflationIndex> {
        &self.cpi_index
    }

    /// How the index is observed.
    pub const fn observation_interpolation(&self) -> CpiInterpolationType {
        self.observation_interpolation
    }
}

impl AsRef<Bond> for CPIBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for CPIBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
