//! Amortizing fixed-rate bond
//! (`ql/instruments/bonds/amortizingfixedratebond.{hpp,cpp}`).

use rustingale_cashflows::FixedRateLeg;
use rustingale_core::{Compounding, Integer, Natural, QlError, Rate, Real, Result};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, TimeUnit,
};

use super::bond::Bond;
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// The terms of an [`AmortizingFixedRateBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct AmortizingFixedRateBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// The notional of each coupon period (the last one repeats).
    pub notionals: Vec<Real>,
    /// Coupon schedule; it must have a tenor.
    pub schedule: Schedule,
    /// Coupon rates (the last one repeats).
    pub coupons: Vec<Rate>,
    /// Accrual day counter.
    pub accrual_day_counter: DayCounter,
    /// Payment adjustment (`Following`).
    pub payment_convention: BusinessDayConvention,
    /// Issue date.
    pub issue_date: Option<Date>,
    /// Ex-coupon period.
    pub ex_coupon: Option<ExCoupon>,
    /// Redemption of each notional change, percent (one of 100).
    pub redemptions: Vec<Real>,
    /// Payment lag in business days.
    pub payment_lag: Integer,
}

impl AmortizingFixedRateBondTerms {
    /// The terms with C++'s defaults for the rest.
    pub fn new(
        settlement_days: Natural,
        notionals: Vec<Real>,
        schedule: Schedule,
        coupons: Vec<Rate>,
        accrual_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            notionals,
            schedule,
            coupons,
            accrual_day_counter,
            payment_convention: BusinessDayConvention::Following,
            issue_date: None,
            ex_coupon: None,
            redemptions: vec![100.0],
            payment_lag: 0,
        }
    }
}

/// A fixed-rate bond whose notional changes from one coupon to the next,
/// repaying (or drawing) the difference (`QuantLib::AmortizingFixedRateBond`).
#[derive(Debug, Clone)]
pub struct AmortizingFixedRateBond {
    bond: Bond,
    frequency: Frequency,
    day_counter: DayCounter,
}

impl AmortizingFixedRateBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the schedule has no tenor or the coupons cannot
    /// be built.
    pub fn new(terms: AmortizingFixedRateBondTerms) -> Result<Self> {
        let frequency = terms
            .schedule
            .tenor()
            .ok_or_else(|| QlError::InvalidArgument("full interface (tenor) not available".into()))?
            .frequency()?;
        let calendar = terms.schedule.calendar().clone();
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = FixedRateLeg::new(terms.schedule)
            .with_notionals(terms.notionals)
            .with_coupon_rates(
                &terms.coupons,
                terms.accrual_day_counter.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(terms.payment_convention)
            .with_payment_lag(terms.payment_lag);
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
            &terms.redemptions,
        )?;
        Ok(Self {
            bond,
            frequency,
            day_counter: terms.accrual_day_counter,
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
}

impl AsRef<Bond> for AmortizingFixedRateBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for AmortizingFixedRateBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}

/// The unadjusted backward schedule of a sinking bond starting on
/// `start_date` (`sinkingSchedule`).
///
/// # Errors
/// Returns an error if the schedule cannot be built.
pub fn sinking_schedule(
    start_date: Date,
    bond_length: Period,
    frequency: Frequency,
    payment_calendar: Calendar,
) -> Result<Schedule> {
    Schedule::new(
        start_date,
        start_date + bond_length,
        Period::from_frequency(frequency)?,
        payment_calendar,
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
}

/// The fewest and most days `period` can span.
fn days_min_max(period: Period) -> Result<(Integer, Integer)> {
    let n = period.length();
    match period.units() {
        TimeUnit::Days => Ok((n, n)),
        TimeUnit::Weeks => Ok((7 * n, 7 * n)),
        TimeUnit::Months => Ok((28 * n, 31 * n)),
        TimeUnit::Years => Ok((365 * n, 366 * n)),
        other => Err(QlError::InvalidArgument(format!(
            "unknown time unit ({other:?})"
        ))),
    }
}

/// How many `sub_period`s make up `super_period`, if a whole number.
fn sub_periods(sub_period: Period, super_period: Period) -> Option<Integer> {
    let (super_min, super_max) = days_min_max(super_period).ok()?;
    let (sub_min, sub_max) = days_min_max(sub_period).ok()?;
    let low = (f64::from(super_min) / f64::from(sub_max)).floor();
    let high = (f64::from(super_max) / f64::from(sub_min)).ceil();
    #[expect(clippy::cast_possible_truncation, reason = "ratios of day counts")]
    let (low, high) = (low as Integer, high as Integer);
    (low..=high).find(|&i| sub_period * i == super_period)
}

/// The notionals of a bond repaid by equal payments of coupon and
/// principal, like a mortgage (`sinkingNotionals`).
///
/// # Errors
/// Returns "Bond frequency is incompatible with the maturity tenor" unless
/// whole periods of `sinking_frequency` make up `bond_length`.
pub fn sinking_notionals(
    bond_length: Period,
    sinking_frequency: Frequency,
    coupon_rate: Rate,
    initial_notional: Real,
) -> Result<Vec<Real>> {
    let periods = sub_periods(Period::from_frequency(sinking_frequency)?, bond_length);
    let Some(periods) = periods.filter(|&n| n > 0) else {
        return Err(QlError::InvalidArgument(
            "Bond frequency is incompatible with the maturity tenor".into(),
        ));
    };
    let n = f64::from(periods);
    let coupon = coupon_rate / f64::from(sinking_frequency.as_i32());
    let total_value = (1.0 + coupon).powi(periods);
    let mut notionals = Vec::with_capacity(usize::try_from(periods).unwrap_or(0) + 1);
    notionals.push(initial_notional);
    let mut compounded_interest = 1.0;
    for i in 0..periods - 1 {
        compounded_interest *= 1.0 + coupon;
        let current = if coupon < 1.0e-12 {
            initial_notional * (1.0 - (f64::from(i) + 1.0) / n)
        } else {
            initial_notional
                * (compounded_interest - (compounded_interest - 1.0) / (1.0 - 1.0 / total_value))
        };
        notionals.push(current);
    }
    notionals.push(0.0);
    Ok(notionals)
}
