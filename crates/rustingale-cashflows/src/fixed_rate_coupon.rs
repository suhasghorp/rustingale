//! Fixed-rate coupon and leg builder matching `ql/cashflows/fixedratecoupon.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::coupon::{Coupon, CouponHeader};
use rustingale_core::{Compounding, Integer, QlError, Rate, Real, Result, ql_require};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, InterestRate, Period, Schedule,
    TimeUnit,
};
use std::any::Any;
use std::sync::Arc;

/// Coupon paying a fixed interest rate (`QuantLib::FixedRateCoupon`).
#[derive(Debug, Clone)]
pub struct FixedRateCoupon {
    header: CouponHeader,
    rate: InterestRate,
}

impl FixedRateCoupon {
    /// Creates a `FixedRateCoupon` with a simple annual rate and `day_counter`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        rate: Rate,
        day_counter: DayCounter,
        accrual_start_date: Date,
        accrual_end_date: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        ex_coupon_date: Option<Date>,
    ) -> Result<Self> {
        let ir = InterestRate::new(rate, day_counter, Compounding::Simple, Frequency::Annual)?;
        Ok(Self::from_interest_rate(
            payment_date,
            nominal,
            ir,
            accrual_start_date,
            accrual_end_date,
            ref_period_start,
            ref_period_end,
            ex_coupon_date,
        ))
    }

    /// Creates a `FixedRateCoupon` from a pre-constructed [`InterestRate`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn from_interest_rate(
        payment_date: Date,
        nominal: Real,
        interest_rate: InterestRate,
        accrual_start_date: Date,
        accrual_end_date: Date,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        ex_coupon_date: Option<Date>,
    ) -> Self {
        Self {
            header: CouponHeader::new(
                payment_date,
                nominal,
                accrual_start_date,
                accrual_end_date,
                ref_period_start,
                ref_period_end,
                ex_coupon_date,
            ),
            rate: interest_rate,
        }
    }

    /// Returns the underlying [`InterestRate`].
    #[inline]
    pub const fn interest_rate(&self) -> &InterestRate {
        &self.rate
    }
}

impl CashFlow for FixedRateCoupon {
    fn date(&self) -> Date {
        self.header.payment_date
    }

    fn amount(&self, _eval_date: Date) -> Result<Real> {
        let cf = self.rate.compound_factor_dates(
            self.header.accrual_start_date,
            self.header.accrual_end_date,
            Some(self.header.ref_period_start),
            Some(self.header.ref_period_end),
        )?;
        Ok(self.header.nominal * (cf - 1.0))
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.header.ex_coupon_date
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for FixedRateCoupon {
    fn nominal(&self) -> Real {
        self.header.nominal
    }

    fn accrual_start_date(&self) -> Date {
        self.header.accrual_start_date
    }

    fn accrual_end_date(&self) -> Date {
        self.header.accrual_end_date
    }

    fn reference_period_start(&self) -> Date {
        self.header.ref_period_start
    }

    fn reference_period_end(&self) -> Date {
        self.header.ref_period_end
    }

    fn day_counter(&self) -> &DayCounter {
        self.rate.day_counter()
    }

    fn rate(&self, _eval_date: Date) -> Result<Rate> {
        Ok(self.rate.rate())
    }

    fn accrued_amount(&self, d: Date, _eval_date: Date) -> Result<Real> {
        if d <= self.header.accrual_start_date || d > self.header.payment_date {
            Ok(0.0)
        } else if self.trading_ex_coupon(d) {
            let cf = self.rate.compound_factor_dates(
                d,
                d.max(self.header.accrual_end_date),
                Some(self.header.ref_period_start),
                Some(self.header.ref_period_end),
            )?;
            Ok(-self.header.nominal * (cf - 1.0))
        } else {
            let cf = self.rate.compound_factor_dates(
                self.header.accrual_start_date,
                d.min(self.header.accrual_end_date),
                Some(self.header.ref_period_start),
                Some(self.header.ref_period_end),
            )?;
            Ok(self.header.nominal * (cf - 1.0))
        }
    }
}

/// Builder for a sequence of [`FixedRateCoupon`]s (`QuantLib::FixedRateLeg`).
#[derive(Debug, Clone)]
pub struct FixedRateLeg {
    schedule: Schedule,
    notionals: Vec<Real>,
    coupon_rates: Vec<InterestRate>,
    first_period_dc: Option<DayCounter>,
    last_period_dc: Option<DayCounter>,
    payment_calendar: Calendar,
    payment_adjustment: BusinessDayConvention,
    payment_lag: Integer,
    ex_coupon: Option<(Period, Calendar, BusinessDayConvention, bool)>,
}

impl FixedRateLeg {
    /// Creates a new `FixedRateLeg` builder from `schedule`.
    pub fn new(schedule: Schedule) -> Self {
        let payment_calendar = schedule.calendar().clone();
        Self {
            schedule,
            notionals: Vec::new(),
            coupon_rates: Vec::new(),
            first_period_dc: None,
            last_period_dc: None,
            payment_calendar,
            payment_adjustment: BusinessDayConvention::Following,
            payment_lag: 0,
            ex_coupon: None,
        }
    }

    /// Sets a uniform notional for all coupons.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-period notionals (last value repeats if shorter than the schedule).
    #[must_use]
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Sets a uniform simple coupon rate for all coupons.
    pub fn with_coupon_rate(
        self,
        rate: Rate,
        payment_dc: DayCounter,
        comp: Compounding,
        freq: Frequency,
    ) -> Result<Self> {
        let ir = InterestRate::new(rate, payment_dc, comp, freq)?;
        Ok(self.with_interest_rate(ir))
    }

    /// Sets per-period coupon rates with a shared day counter, compounding, and frequency.
    #[expect(
        clippy::needless_pass_by_value,
        reason = "DayCounter is a cheap Arc handle; matches C++ value ergonomics"
    )]
    pub fn with_coupon_rates(
        mut self,
        rates: &[Rate],
        payment_dc: DayCounter,
        comp: Compounding,
        freq: Frequency,
    ) -> Result<Self> {
        let mut irs = Vec::with_capacity(rates.len());
        for &r in rates {
            irs.push(InterestRate::new(r, payment_dc.clone(), comp, freq)?);
        }
        self.coupon_rates = irs;
        Ok(self)
    }

    /// Sets a uniform [`InterestRate`] for all coupons.
    #[must_use]
    pub fn with_interest_rate(mut self, rate: InterestRate) -> Self {
        self.coupon_rates = vec![rate];
        self
    }

    /// Sets per-period [`InterestRate`]s.
    #[must_use]
    pub fn with_interest_rates(mut self, rates: Vec<InterestRate>) -> Self {
        self.coupon_rates = rates;
        self
    }

    /// Sets the payment date adjustment convention (default: `Following`).
    #[must_use]
    pub const fn with_payment_adjustment(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_adjustment = convention;
        self
    }

    /// Overrides the day counter for the first coupon period.
    #[must_use]
    pub fn with_first_period_day_counter(mut self, dc: DayCounter) -> Self {
        self.first_period_dc = Some(dc);
        self
    }

    /// Overrides the day counter for the last coupon period.
    #[must_use]
    pub fn with_last_period_day_counter(mut self, dc: DayCounter) -> Self {
        self.last_period_dc = Some(dc);
        self
    }

    /// Sets the payment calendar (default: `schedule.calendar()`).
    #[must_use]
    pub fn with_payment_calendar(mut self, calendar: Calendar) -> Self {
        self.payment_calendar = calendar;
        self
    }

    /// Sets the payment lag in business days (default: `0`).
    #[must_use]
    pub const fn with_payment_lag(mut self, lag: Integer) -> Self {
        self.payment_lag = lag;
        self
    }

    /// Sets the ex-coupon period, calendar, business-day convention, and end-of-month flag.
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

    /// Builds the fixed-rate [`Leg`].
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib FixedRateLeg::operator Leg"
    )]
    pub fn build(self) -> Result<Leg> {
        ql_require!(!self.coupon_rates.is_empty(), "no coupon rates given");
        ql_require!(!self.notionals.is_empty(), "no notional given");
        ql_require!(self.schedule.len() >= 2, "schedule has fewer than 2 dates");

        let n = self.schedule.len() - 1;
        let mut leg: Leg = Vec::with_capacity(n);

        let compute_ex_coupon = |payment_date: Date| -> Result<Option<Date>> {
            match &self.ex_coupon {
                Some((period, cal, conv, eom)) if period.length() != 0 => {
                    let neg = Period::new(-period.length(), period.units());
                    Ok(Some(cal.advance_period(payment_date, neg, *conv, *eom)?))
                }
                _ => Ok(None),
            }
        };

        // First period (might be short or long)
        let mut start = self.schedule.date(0)?;
        let mut end = self.schedule.date(1)?;
        let payment_date = self.payment_calendar.advance(
            end,
            self.payment_lag,
            TimeUnit::Days,
            self.payment_adjustment,
            false,
        )?;
        let ex_coupon_date = compute_ex_coupon(payment_date)?;
        let rate = &self.coupon_rates[0];
        let nominal = self.notionals[0];

        let ref_start = if let Some(tenor) = self.schedule.tenor()
            && self.schedule.has_is_regular()
            && !self.schedule.is_regular_period(1)?
        {
            let neg_tenor = Period::new(-tenor.length(), tenor.units());
            self.schedule.calendar().advance_period(
                end,
                neg_tenor,
                self.schedule.business_day_convention(),
                self.schedule.end_of_month().unwrap_or(false),
            )?
        } else {
            start
        };

        let first_dc = self
            .first_period_dc
            .clone()
            .unwrap_or_else(|| rate.day_counter().clone());
        let first_ir =
            InterestRate::new(rate.rate(), first_dc, rate.compounding(), rate.frequency())?;
        leg.push(Arc::new(FixedRateCoupon::from_interest_rate(
            payment_date,
            nominal,
            first_ir,
            start,
            end,
            Some(ref_start),
            Some(end),
            ex_coupon_date,
        )));

        // Regular middle periods
        for i in 2..n {
            start = end;
            end = self.schedule.date(i)?;
            let pay_date = self.payment_calendar.advance(
                end,
                self.payment_lag,
                TimeUnit::Days,
                self.payment_adjustment,
                false,
            )?;
            let ex_date = compute_ex_coupon(pay_date)?;
            let r = self
                .coupon_rates
                .get(i - 1)
                .unwrap_or_else(|| self.coupon_rates.last().unwrap_or(rate));
            let nom = self
                .notionals
                .get(i - 1)
                .copied()
                .unwrap_or_else(|| self.notionals.last().copied().unwrap_or(nominal));
            leg.push(Arc::new(FixedRateCoupon::from_interest_rate(
                pay_date,
                nom,
                r.clone(),
                start,
                end,
                Some(start),
                Some(end),
                ex_date,
            )));
        }

        // Last period (when schedule has > 2 dates)
        if self.schedule.len() > 2 {
            let num_dates = self.schedule.len();
            start = end;
            end = self.schedule.date(num_dates - 1)?;
            let pay_date = self.payment_calendar.advance(
                end,
                self.payment_lag,
                TimeUnit::Days,
                self.payment_adjustment,
                false,
            )?;
            let ex_date = compute_ex_coupon(pay_date)?;
            let r = self
                .coupon_rates
                .get(num_dates - 2)
                .or_else(|| self.coupon_rates.last())
                .ok_or_else(|| QlError::MissingData("no coupon rates given".into()))?;
            let nom = self
                .notionals
                .get(num_dates - 2)
                .copied()
                .or_else(|| self.notionals.last().copied())
                .ok_or_else(|| QlError::MissingData("no notional given".into()))?;
            let last_dc = self
                .last_period_dc
                .clone()
                .unwrap_or_else(|| r.day_counter().clone());
            let last_ir = InterestRate::new(r.rate(), last_dc, r.compounding(), r.frequency())?;
            let is_reg =
                self.schedule.has_is_regular() && self.schedule.is_regular_period(num_dates - 1)?;
            let ref_end = if is_reg || self.schedule.tenor().is_none() {
                end
            } else if let Some(tenor) = self.schedule.tenor() {
                self.schedule.calendar().advance_period(
                    start,
                    tenor,
                    self.schedule.business_day_convention(),
                    self.schedule.end_of_month().unwrap_or(false),
                )?
            } else {
                end
            };
            leg.push(Arc::new(FixedRateCoupon::from_interest_rate(
                pay_date,
                nom,
                last_ir,
                start,
                end,
                Some(start),
                Some(ref_end),
                ex_date,
            )));
        }

        Ok(leg)
    }
}
