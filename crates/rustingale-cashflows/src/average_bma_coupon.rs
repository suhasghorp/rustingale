//! Average BMA/SIFMA coupons and leg builder matching
//! `ql/cashflows/averagebmacoupon.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{schedule_ref_dates, vec_get};
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer,
};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{BMAIndex, Index, InterestRateIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule, TimeUnit};
use std::any::Any;
use std::sync::Arc;

const BMA_CUTOFF_DAYS: Integer = 0;

fn adjust_to_previous_valid_fixing_date(mut d: Date, index: &BMAIndex) -> Date {
    while !index.is_valid_fixing_date(d) && d > Date::min_date() {
        let Ok(prev) = d.checked_add_days(-1) else {
            break;
        };
        d = prev;
    }
    d
}

/// Coupon paying a day-weighted average of weekly BMA/SIFMA fixings
/// (`QuantLib::AverageBMACoupon`).
pub struct AverageBMACoupon {
    data: FloatingCouponData,
    bma_index: Arc<BMAIndex>,
    fixing_schedule: Schedule,
}

/// Idiomatic alias for [`AverageBMACoupon`].
pub type AverageBmaCoupon = AverageBMACoupon;

impl std::fmt::Debug for AverageBMACoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AverageBMACoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("n_fixings", &self.fixing_schedule.len())
            .finish_non_exhaustive()
    }
}

impl AverageBMACoupon {
    /// Creates an `AverageBMACoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        index: Arc<BMAIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
    ) -> Result<Self> {
        let index_trait: Arc<dyn InterestRateIndex> = index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            Some(index.fixing_days()),
            index_trait,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            false,
            None,
            BusinessDayConvention::Preceding,
        )?;
        let cal = index.fixing_calendar();
        let fixing_days = (index.fixing_days() as Integer) + BMA_CUTOFF_DAYS;
        let mut fixing_start = cal.advance(
            start_date,
            -fixing_days,
            TimeUnit::Days,
            BusinessDayConvention::Preceding,
            false,
        )?;
        fixing_start = adjust_to_previous_valid_fixing_date(fixing_start, &index);
        while index.value_date(fixing_start)? > start_date && fixing_start > Date::min_date() {
            fixing_start =
                adjust_to_previous_valid_fixing_date(fixing_start.checked_add_days(-1)?, &index);
        }
        let fixing_schedule = index.fixing_schedule(fixing_start, end_date)?;
        data.set_pricer(Some(Arc::new(AverageBMACouponPricer)))?;
        Ok(Self {
            data,
            bma_index: index,
            fixing_schedule,
        })
    }

    /// Returns the fixing dates of the BMA rates to be averaged.
    #[inline]
    pub fn fixing_dates(&self) -> &[Date] {
        self.fixing_schedule.dates()
    }

    /// Returns the BMA fixings to be averaged.
    pub fn index_fixings(&self, eval_date: Date) -> Result<Vec<Rate>> {
        let dates = self.fixing_schedule.dates();
        let mut fixings = Vec::with_capacity(dates.len());
        for &d in dates {
            fixings.push(self.bma_index.fixing(d, eval_date, false)?);
        }
        Ok(fixings)
    }

    /// Returns the underlying [`BMAIndex`].
    #[inline]
    pub fn bma_index(&self) -> &Arc<BMAIndex> {
        &self.bma_index
    }
}

impl CashFlow for AverageBMACoupon {
    fn date(&self) -> Date {
        self.data.header.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.data.header.ex_coupon_date
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for AverageBMACoupon {
    fn nominal(&self) -> Real {
        self.data.header.nominal
    }

    fn accrual_start_date(&self) -> Date {
        self.data.header.accrual_start_date
    }

    fn accrual_end_date(&self) -> Date {
        self.data.header.accrual_end_date
    }

    fn reference_period_start(&self) -> Date {
        self.data.header.ref_period_start
    }

    fn reference_period_end(&self) -> Date {
        self.data.header.ref_period_end
    }

    fn day_counter(&self) -> &DayCounter {
        &self.data.day_counter
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let p = self.data.get_pricer()?;
        p.swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.data.header.accrual_start_date || d > self.data.header.payment_date {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for AverageBMACoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        &*self.data.index
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.data.index.clone()
    }

    fn fixing_days(&self) -> Natural {
        self.data.fixing_days
    }

    fn fixing_date(&self) -> Result<Date> {
        Err(QlError::InvalidOperation(
            "no single fixing date for average-BMA coupon".into(),
        ))
    }

    fn gearing(&self) -> Real {
        self.data.gearing
    }

    fn spread(&self) -> Spread {
        self.data.spread
    }

    fn is_in_arrears(&self) -> bool {
        false
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.data.fixing_convention
    }

    fn index_fixing(&self, _eval_date: Date) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "no single fixing for average-BMA coupon".into(),
        ))
    }

    fn convexity_adjustment(&self, _eval_date: Date) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "not defined for average-BMA coupon".into(),
        ))
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            ql_require!(
                p.as_any().is::<AverageBMACouponPricer>(),
                "pricer not compatible with average-BMA coupon"
            );
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Pricer for [`AverageBMACoupon`] (`AverageBMACouponPricer`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AverageBMACouponPricer;

impl FloatingRateCouponPricer for AverageBMACouponPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation("not available".into()))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let bma = coupon
            .as_any()
            .downcast_ref::<AverageBMACoupon>()
            .ok_or_else(|| QlError::InvalidArgument("wrong coupon type".into()))?;
        let fixing_dates = bma.fixing_dates();
        let index = bma.bma_index();
        let cutoff_days = 0;
        let start_date = bma.accrual_start_date().checked_add_days(-cutoff_days)?;
        let end_date = bma.accrual_end_date().checked_add_days(-cutoff_days)?;
        let mut d1 = start_date;

        ql_require!(!fixing_dates.is_empty(), "fixing date list empty");
        ql_require!(
            index.value_date(fixing_dates[0])? <= start_date,
            "first fixing date valid after period start"
        );
        ql_require!(
            index.value_date(fixing_dates[fixing_dates.len() - 1])? >= end_date,
            "last fixing date valid before period end"
        );

        let mut avg_bma = 0.0;
        let mut days = 0;
        for i in 0..(fixing_dates.len() - 1) {
            let value_date = index.value_date(fixing_dates[i])?;
            let next_value_date = index.value_date(fixing_dates[i + 1])?;
            if fixing_dates[i] >= end_date || value_date >= end_date {
                break;
            }
            if fixing_dates[i + 1] < start_date || next_value_date <= start_date {
                continue;
            }
            let d2 = next_value_date.min(end_date);
            avg_bma += index.fixing(fixing_dates[i], eval_date, false)? * Real::from(d2 - d1);
            days += d2 - d1;
            d1 = d2;
        }
        avg_bma /= Real::from(end_date - start_date);
        ql_require!(
            days == end_date - start_date,
            "averaging days {days} differ from interest days {}",
            end_date - start_date
        );
        Ok(bma.gearing() * avg_bma + bma.spread())
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation("not available".into()))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation("not available".into()))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation("not available".into()))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation("not available".into()))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builder for a sequence of [`AverageBMACoupon`]s (`QuantLib::AverageBMALeg`).
#[derive(Clone)]
pub struct AverageBMALeg {
    schedule: Schedule,
    index: Arc<BMAIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
}

/// Idiomatic alias for [`AverageBMALeg`].
pub type AverageBmaLeg = AverageBMALeg;

impl std::fmt::Debug for AverageBMALeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AverageBMALeg")
            .field("index", &self.index.name())
            .finish_non_exhaustive()
    }
}

impl AverageBMALeg {
    /// Creates an `AverageBMALeg` builder.
    pub fn new(schedule: Schedule, index: Arc<BMAIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            gearings: Vec::new(),
            spreads: Vec::new(),
        }
    }

    /// Sets a uniform notional.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-period notionals.
    #[must_use]
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Sets the payment day counter.
    #[must_use]
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = Some(dc);
        self
    }

    /// Sets the payment adjustment convention.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, conv: BusinessDayConvention) -> Self {
        self.payment_adjustment = conv;
        self
    }

    /// Sets a uniform gearing.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Sets per-period gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Sets a uniform spread.
    #[must_use]
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread];
        self
    }

    /// Sets per-period spreads.
    #[must_use]
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// Builds the average-BMA [`Leg`].
    pub fn build(self) -> Result<Leg> {
        ql_require!(!self.notionals.is_empty(), "no notional given");
        ql_require!(self.schedule.len() >= 2, "schedule has fewer than 2 dates");
        let n = self.schedule.len() - 1;
        let calendar = self.schedule.calendar();
        let mut leg: Leg = Vec::with_capacity(n);
        for i in 0..n {
            let start = self.schedule.date(i)?;
            let end = self.schedule.date(i + 1)?;
            let payment_date = calendar.adjust(end, self.payment_adjustment);
            let (ref_start, ref_end) = schedule_ref_dates(&self.schedule, i, n, start, end)?;
            let nom = vec_get(
                &self.notionals,
                i,
                *self
                    .notionals
                    .last()
                    .ok_or_else(|| QlError::MissingData("no notional given".into()))?,
            );
            let cpn = AverageBMACoupon::new(
                payment_date,
                nom,
                start,
                end,
                self.index.clone(),
                vec_get(&self.gearings, i, 1.0),
                vec_get(&self.spreads, i, 0.0),
                Some(ref_start),
                Some(ref_end),
                self.payment_day_counter.clone(),
            )?;
            leg.push(Arc::new(cpn));
        }
        Ok(leg)
    }
}
