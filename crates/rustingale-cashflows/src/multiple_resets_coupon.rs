//! Multiple-reset coupons, pricers, and leg builder matching
//! `ql/cashflows/multipleresetscoupon.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::vec_get;
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer, set_coupon_pricer,
};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result, Spread, Time, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, RateAveragingType};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, Schedule, TimeUnit,
};
use std::any::Any;
use std::sync::Arc;

/// Coupon paying a rate calculated by compounding or averaging multiple IBOR fixings
/// during its accrual period (`QuantLib::MultipleResetsCoupon`).
pub struct MultipleResetsCoupon {
    data: FloatingCouponData,
    ibor_index: Arc<IborIndex>,
    value_dates: Vec<Date>,
    fixing_dates: Vec<Date>,
    dt: Vec<Time>,
    rate_spread: Spread,
}

impl std::fmt::Debug for MultipleResetsCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultipleResetsCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("n_resets", &self.fixing_dates.len())
            .field("rate_spread", &self.rate_spread)
            .finish_non_exhaustive()
    }
}

impl MultipleResetsCoupon {
    /// Creates a `MultipleResetsCoupon` from `reset_schedule` and `index`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        reset_schedule: &Schedule,
        fixing_days: Option<Natural>,
        index: Arc<IborIndex>,
        gearing: Real,
        coupon_spread: Rate,
        rate_spread: Rate,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        ex_coupon_date: Option<Date>,
    ) -> Result<Self> {
        let start = reset_schedule.start_date()?;
        let end = reset_schedule.end_date()?;
        let index_trait: Arc<dyn InterestRateIndex> = index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start,
            end,
            fixing_days,
            index_trait,
            gearing,
            coupon_spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            false,
            ex_coupon_date,
            BusinessDayConvention::Preceding,
        )?;
        let value_dates = reset_schedule.dates().to_vec();
        ql_require!(
            value_dates.len() >= 2,
            "reset schedule must have at least 2 dates"
        );
        let n = value_dates.len() - 1;
        let f_days = data.fixing_days;
        let fixing_cal = index.fixing_calendar();
        let fixing_dates = if f_days == 0 {
            value_dates[..n].to_vec()
        } else {
            let mut f_dates = Vec::with_capacity(n);
            for &vd in &value_dates[..n] {
                f_dates.push(fixing_cal.advance(
                    vd,
                    -(f_days as Integer),
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?);
            }
            f_dates
        };

        let idx_dc = index.day_counter();
        let mut dt = Vec::with_capacity(n);
        for i in 0..n {
            dt.push(idx_dc.year_fraction(value_dates[i], value_dates[i + 1]));
        }

        Ok(Self {
            data,
            ibor_index: index,
            value_dates,
            fixing_dates,
            dt,
            rate_spread,
        })
    }

    /// Builder helper to attach a [`FloatingRateCouponPricer`].
    pub fn with_pricer(self, pricer: Arc<dyn FloatingRateCouponPricer>) -> Result<Self> {
        self.set_pricer(Some(pricer))?;
        Ok(self)
    }

    /// Returns the fixing dates for all sub-periods.
    #[inline]
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }

    /// Returns the sub-period accrual year fractions.
    #[inline]
    pub fn dt(&self) -> &[Time] {
        &self.dt
    }

    /// Returns the reset value dates.
    #[inline]
    pub fn value_dates(&self) -> &[Date] {
        &self.value_dates
    }

    /// Returns the spread added to each individual sub-period fixing.
    #[inline]
    pub const fn rate_spread(&self) -> Spread {
        self.rate_spread
    }

    /// Returns the underlying [`IborIndex`].
    #[inline]
    pub fn ibor_index(&self) -> &Arc<IborIndex> {
        &self.ibor_index
    }
}

impl CashFlow for MultipleResetsCoupon {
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

impl Coupon for MultipleResetsCoupon {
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

impl FloatingRateCoupon for MultipleResetsCoupon {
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
        self.fixing_dates
            .last()
            .copied()
            .ok_or_else(|| QlError::InvalidOperation("empty fixing dates".into()))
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

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            ql_require!(
                p.as_any().is::<AveragingMultipleResetsPricer>()
                    || p.as_any().is::<CompoundingMultipleResetsPricer>(),
                "pricer not compatible with multiple-resets coupon"
            );
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

fn collect_sub_period_fixings(
    coupon: &dyn FloatingRateCoupon,
    eval_date: Date,
) -> Result<(&MultipleResetsCoupon, Vec<Real>)> {
    let mr = coupon
        .as_any()
        .downcast_ref::<MultipleResetsCoupon>()
        .ok_or_else(|| QlError::InvalidArgument("sub-periods coupon required".into()))?;
    ql_require!(mr.accrual_period() != 0.0, "null accrual period");
    let idx = mr.ibor_index();
    let mut fixings = Vec::with_capacity(mr.fixing_dates().len());
    for &fd in mr.fixing_dates() {
        fixings.push(idx.fixing(fd, eval_date, false)? + mr.rate_spread());
    }
    Ok((mr, fixings))
}

/// Pricer for arithmetically averaged [`MultipleResetsCoupon`]s
/// (`QuantLib::AveragingMultipleResetsPricer`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AveragingMultipleResetsPricer;

impl AveragingMultipleResetsPricer {
    /// Creates an `AveragingMultipleResetsPricer`.
    pub const fn new() -> Self {
        Self
    }

    /// Wraps this pricer in an `Arc<dyn FloatingRateCouponPricer>`.
    pub fn into_arc(self) -> Arc<dyn FloatingRateCouponPricer> {
        Arc::new(self)
    }
}

impl FloatingRateCouponPricer for AveragingMultipleResetsPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::swapletPrice not implemented".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let (mr, fixings) = collect_sub_period_fixings(coupon, eval_date)?;
        let aggregate: Real = fixings
            .iter()
            .zip(mr.dt().iter())
            .map(|(&f, &dt)| f * dt)
            .sum();
        let rate = aggregate / mr.accrual_period();
        Ok(mr.gearing() * rate + mr.spread())
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::capletPrice not implemented".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::capletRate not implemented".into(),
        ))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::floorletPrice not implemented".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::floorletRate not implemented".into(),
        ))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Pricer for compounded [`MultipleResetsCoupon`]s
/// (`QuantLib::CompoundingMultipleResetsPricer`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CompoundingMultipleResetsPricer;

impl CompoundingMultipleResetsPricer {
    /// Creates a `CompoundingMultipleResetsPricer`.
    pub const fn new() -> Self {
        Self
    }

    /// Wraps this pricer in an `Arc<dyn FloatingRateCouponPricer>`.
    pub fn into_arc(self) -> Arc<dyn FloatingRateCouponPricer> {
        Arc::new(self)
    }
}

impl FloatingRateCouponPricer for CompoundingMultipleResetsPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::swapletPrice not implemented".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let (mr, fixings) = collect_sub_period_fixings(coupon, eval_date)?;
        let mut compound = 1.0;
        for (&f, &dt) in fixings.iter().zip(mr.dt().iter()) {
            compound *= 1.0 + f * dt;
        }
        let rate = (compound - 1.0) / mr.accrual_period();
        Ok(mr.gearing() * rate + mr.spread())
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::capletPrice not implemented".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::capletRate not implemented".into(),
        ))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::floorletPrice not implemented".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "MultipleResetsPricer::floorletRate not implemented".into(),
        ))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builder for a sequence of [`MultipleResetsCoupon`]s (`QuantLib::MultipleResetsLeg`).
#[derive(Clone)]
pub struct MultipleResetsLeg {
    schedule: Schedule,
    index: Arc<IborIndex>,
    resets_per_coupon: usize,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_calendar: Calendar,
    payment_adjustment: BusinessDayConvention,
    payment_lag: Integer,
    fixing_days: Vec<Natural>,
    gearings: Vec<Real>,
    coupon_spreads: Vec<Spread>,
    rate_spreads: Vec<Spread>,
    averaging_method: RateAveragingType,
    ex_coupon: Option<(Period, Calendar, BusinessDayConvention, bool)>,
}

impl std::fmt::Debug for MultipleResetsLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultipleResetsLeg")
            .field("index", &self.index.name())
            .field("resets_per_coupon", &self.resets_per_coupon)
            .field("averaging_method", &self.averaging_method)
            .finish_non_exhaustive()
    }
}

impl MultipleResetsLeg {
    /// Creates a `MultipleResetsLeg` builder.
    pub fn new(
        full_reset_schedule: Schedule,
        index: Arc<IborIndex>,
        resets_per_coupon: usize,
    ) -> Result<Self> {
        ql_require!(!full_reset_schedule.is_empty(), "empty schedule provided");
        ql_require!(resets_per_coupon > 0, "resets_per_coupon must be positive");
        ql_require!(
            (full_reset_schedule.len() - 1) % resets_per_coupon == 0,
            "number of resets per coupon does not divide exactly number of periods in schedule"
        );
        let payment_calendar = full_reset_schedule.calendar().clone();
        Ok(Self {
            schedule: full_reset_schedule,
            index,
            resets_per_coupon,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_calendar,
            payment_adjustment: BusinessDayConvention::Following,
            payment_lag: 0,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            coupon_spreads: Vec::new(),
            rate_spreads: Vec::new(),
            averaging_method: RateAveragingType::Compound,
            ex_coupon: None,
        })
    }

    /// Sets a uniform notional.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-coupon notionals.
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

    /// Sets the payment calendar.
    #[must_use]
    pub fn with_payment_calendar(mut self, cal: Calendar) -> Self {
        self.payment_calendar = cal;
        self
    }

    /// Sets the payment lag in business days.
    #[must_use]
    pub const fn with_payment_lag(mut self, lag: Integer) -> Self {
        self.payment_lag = lag;
        self
    }

    /// Sets uniform fixing days.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![fixing_days];
        self
    }

    /// Sets per-coupon fixing days.
    #[must_use]
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days;
        self
    }

    /// Sets a uniform gearing.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Sets per-coupon gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Sets a uniform coupon spread.
    #[must_use]
    pub fn with_coupon_spread(mut self, spread: Spread) -> Self {
        self.coupon_spreads = vec![spread];
        self
    }

    /// Sets per-coupon coupon spreads.
    #[must_use]
    pub fn with_coupon_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.coupon_spreads = spreads;
        self
    }

    /// Sets a uniform sub-period rate spread.
    #[must_use]
    pub fn with_rate_spread(mut self, spread: Spread) -> Self {
        self.rate_spreads = vec![spread];
        self
    }

    /// Sets per-coupon sub-period rate spreads.
    #[must_use]
    pub fn with_rate_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.rate_spreads = spreads;
        self
    }

    /// Sets the averaging method (`Compound` or `Simple`).
    #[must_use]
    pub const fn with_averaging_method(mut self, method: RateAveragingType) -> Self {
        self.averaging_method = method;
        self
    }

    /// Sets the ex-coupon period, calendar, convention, and end-of-month flag.
    #[must_use]
    pub fn with_ex_coupon_period(
        mut self,
        period: Period,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        self.ex_coupon = Some((period, calendar, convention, end_of_month));
        self
    }

    /// Builds the multiple-resets [`Leg`].
    pub fn build(self) -> Result<Leg> {
        let n = (self.schedule.len() - 1) / self.resets_per_coupon;
        ql_require!(!self.notionals.is_empty(), "no notional given");
        ql_require!(
            self.notionals.len() <= n,
            "too many nominals ({}), only {n} required",
            self.notionals.len()
        );
        ql_require!(
            self.gearings.len() <= n,
            "too many gearings ({}), only {n} required",
            self.gearings.len()
        );
        ql_require!(
            self.coupon_spreads.len() <= n,
            "too many coupon spreads ({}), only {n} required",
            self.coupon_spreads.len()
        );
        ql_require!(
            self.rate_spreads.len() <= n,
            "too many rate spreads ({}), only {n} required",
            self.rate_spreads.len()
        );
        ql_require!(
            self.fixing_days.len() <= n,
            "too many fixing days ({}), only {n} required",
            self.fixing_days.len()
        );

        let _calendar = self.schedule.calendar();
        let mut leg: Leg = Vec::with_capacity(n);
        for i in 0..n {
            let start = self.schedule.date(i * self.resets_per_coupon)?;
            let end = self.schedule.date((i + 1) * self.resets_per_coupon)?;
            let sub_schedule = self.schedule.after(start)?.until(end)?;
            let payment_date = self.payment_calendar.advance(
                end,
                self.payment_lag,
                TimeUnit::Days,
                self.payment_adjustment,
                false,
            )?;
            let ex_coupon_date = match &self.ex_coupon {
                Some((period, ex_cal, ex_conv, ex_eom)) if period.length() != 0 => {
                    let neg = Period::new(-period.length(), period.units());
                    Some(ex_cal.advance_period(payment_date, neg, *ex_conv, *ex_eom)?)
                }
                _ => None,
            };
            let nom = vec_get(
                &self.notionals,
                i,
                *self
                    .notionals
                    .last()
                    .ok_or_else(|| QlError::MissingData("no notional given".into()))?,
            );
            let gearing = vec_get(&self.gearings, i, 1.0);
            let cpn = MultipleResetsCoupon::new(
                payment_date,
                nom,
                &sub_schedule,
                Some(vec_get(&self.fixing_days, i, self.index.fixing_days())),
                self.index.clone(),
                gearing,
                vec_get(&self.coupon_spreads, i, 0.0),
                vec_get(&self.rate_spreads, i, 0.0),
                Some(start),
                Some(end),
                self.payment_day_counter.clone(),
                ex_coupon_date,
            )?;
            leg.push(Arc::new(cpn));
        }

        let pricer: Arc<dyn FloatingRateCouponPricer> = match self.averaging_method {
            RateAveragingType::Simple => AveragingMultipleResetsPricer::new().into_arc(),
            RateAveragingType::Compound => CompoundingMultipleResetsPricer::new().into_arc(),
            _ => {
                return Err(QlError::InvalidOperation(
                    "unsupported rate averaging method".into(),
                ));
            }
        };
        set_coupon_pricer(&leg, pricer)?;
        Ok(leg)
    }
}
