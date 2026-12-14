//! Overnight indexed coupons, capped/floored overnight coupons, leg builder, and
//! compounding / arithmetic-averaging / Black overnight pricers matching
//! `ql/cashflows/overnightindexedcoupon.{hpp,cpp}`,
//! `ql/cashflows/overnightindexedcouponpricer.{hpp,cpp}`, and
//! `ql/cashflows/blackovernightindexedcouponpricer.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{effective_fixed_rate, schedule_ref_dates, vec_get, vec_get_opt};
use crate::coupon::Coupon;
use crate::fixed_rate_coupon::FixedRateCoupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer,
};
use rustingale_core::{
    Integer, Natural, OptionType, QlError, Rate, Real, Result, Rounding, Spread, Time,
    close_enough, ql_require,
};
use rustingale_indexes::{Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_termstructures::{
    OptionletVolatilityStructure, VolatilityType, bachelier_black_formula, black_formula,
};
use rustingale_time::calendars::WeekendsOnly;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, Schedule, TimeUnit,
};
use std::any::Any;
use std::sync::{Arc, RwLock};

/// Extended pricer trait for overnight-indexed coupons (`QuantLib::OvernightIndexedCouponPricer`).
pub trait OvernightIndexedCouponPricer: FloatingRateCouponPricer {
    /// Computes the average or compounded rate accrued up to `date`.
    fn average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate>;

    /// Computes the caplet rate and optional effective caplet volatility.
    fn caplet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)>;

    /// Computes the floorlet rate and optional effective floorlet volatility.
    fn floorlet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)>;
}

/// Coupon paying the compounded or arithmetically averaged overnight rate
/// (`QuantLib::OvernightIndexedCoupon`).
pub struct OvernightIndexedCoupon {
    data: FloatingCouponData,
    overnight_index: Arc<OvernightIndex>,
    value_dates: Vec<Date>,
    interest_dates: Vec<Date>,
    fixing_dates: Vec<Date>,
    dt: Vec<Time>,
    averaging_method: RateAveragingType,
    lockout_days: Natural,
    apply_observation_shift: bool,
    compound_spread_daily: bool,
    rate_computation_start_date: Option<Date>,
    rate_computation_end_date: Option<Date>,
    rounding_precision: Option<Integer>,
}

impl std::fmt::Debug for OvernightIndexedCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OvernightIndexedCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("averaging_method", &self.averaging_method)
            .field("n_fixings", &self.fixing_dates.len())
            .finish_non_exhaustive()
    }
}

impl OvernightIndexedCoupon {
    /// Creates an `OvernightIndexedCoupon` and attaches the default pricer for `averaging_method`.
    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        overnight_index: Arc<OvernightIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        telescopic_value_dates: bool,
        telescopic_eval_date: Option<Date>,
        averaging_method: RateAveragingType,
        lookback_days: Option<Natural>,
        lockout_days: Natural,
        apply_observation_shift: bool,
        compound_spread_daily: bool,
        rate_computation_start_date: Option<Date>,
        rate_computation_end_date: Option<Date>,
        ex_coupon_date: Option<Date>,
        rounding_precision: Option<Integer>,
    ) -> Result<Self> {
        ql_require!(start_date < end_date, "startDate must be less than endDate");
        ql_require!(
            payment_date >= end_date,
            "Payment date cannot be earlier than accrual end date"
        );

        let index_trait: Arc<dyn InterestRateIndex> = overnight_index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            lookback_days,
            index_trait,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            false,
            ex_coupon_date,
            BusinessDayConvention::Preceding,
        )?;
        let fixing_days = data.fixing_days;

        let can_telescopic = fixing_days == overnight_index.fixing_days()
            || (apply_observation_shift && overnight_index.fixing_days() == 0);
        ql_require!(
            can_telescopic || !telescopic_value_dates,
            "Telescopic formula cannot be applied for a coupon with lookback."
        );

        let rate_calc_start = rate_computation_start_date.unwrap_or(start_date);
        let rate_calc_end = rate_computation_end_date.unwrap_or(end_date);
        let fixing_cal = overnight_index.fixing_calendar();

        let tmp_end_date = if telescopic_value_dates {
            let eval_d = telescopic_eval_date.ok_or_else(|| {
                QlError::InvalidArgument(
                    "telescopic_eval_date required when telescopic_value_dates is true".into(),
                )
            })?;
            let adv = fixing_cal.advance(
                rate_calc_start.max(eval_d),
                7,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            adv.min(rate_calc_end)
        } else {
            rate_calc_end
        };

        let mut value_dates = fixing_cal.business_day_list(
            fixing_cal.adjust(rate_calc_start, BusinessDayConvention::Preceding),
            fixing_cal.adjust(tmp_end_date, BusinessDayConvention::Following),
        );

        if telescopic_value_dates {
            let end_adj = fixing_cal.adjust(rate_calc_end, BusinessDayConvention::Following);
            let tmp_lockout = fixing_cal.advance(
                rate_calc_end,
                -(i32::try_from(lockout_days.max(1)).unwrap_or(1)),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            let last_vd = *value_dates
                .last()
                .ok_or_else(|| QlError::InvalidOperation("degenerate schedule".into()))?;
            let mut next_vd = if tmp_lockout > last_vd {
                tmp_lockout
            } else {
                fixing_cal.advance(
                    last_vd,
                    1,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?
            };
            while next_vd <= end_adj {
                value_dates.push(next_vd);
                next_vd = fixing_cal.advance(
                    next_vd,
                    1,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
            }
        }

        ql_require!(value_dates.len() >= 2, "degenerate schedule");
        let n = value_dates.len() - 1;

        let mut interest_dates = value_dates.clone();
        interest_dates[0] = rate_calc_start;
        interest_dates[n] = rate_calc_end;

        let mut fixing_dates = if fixing_days == overnight_index.fixing_days() && fixing_days == 0 {
            value_dates[..n].to_vec()
        } else {
            let mut f_dates = vec![Date::min_date(); n];
            for i in 0..=n {
                let tmp = fixing_cal.advance(
                    value_dates[i],
                    -(fixing_days as Integer),
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                if i < n {
                    f_dates[i] = tmp;
                }
                if fixing_days != overnight_index.fixing_days() {
                    value_dates[i] = overnight_index.value_date(tmp)?;
                }
            }
            f_dates
        };

        if lockout_days != 0 {
            let lockout = lockout_days as usize;
            ql_require!(
                lockout > 0 && lockout < n,
                "Lockout period cannot be negative or exceed the number of fixing days."
            );
            let lockout_date = fixing_dates[n - 1 - lockout];
            for item in fixing_dates.iter_mut().skip(n - lockout) {
                *item = lockout_date;
            }
        }

        let dc = overnight_index.day_counter();
        let accrual_dates = if apply_observation_shift && fixing_days > 0 {
            &value_dates
        } else {
            &interest_dates
        };
        let mut dt = Vec::with_capacity(n);
        for i in 0..n {
            dt.push(dc.year_fraction(accrual_dates[i], accrual_dates[i + 1]));
        }

        match averaging_method {
            RateAveragingType::Simple => {
                ql_require!(
                    fixing_days == overnight_index.fixing_days()
                        && !apply_observation_shift
                        && lockout_days == 0,
                    "Cannot price an overnight coupon with simple averaging with lookback or lockout."
                );
            }
            RateAveragingType::Compound => {}
            _ => {
                return Err(QlError::InvalidOperation(
                    "unsupported rate averaging method".into(),
                ));
            }
        }

        let default_pricer: Arc<dyn FloatingRateCouponPricer> = match averaging_method {
            RateAveragingType::Simple => Arc::new(
                ArithmeticAveragedOvernightIndexedCouponPricer::new(telescopic_value_dates),
            ),
            RateAveragingType::Compound => {
                Arc::new(CompoundingOvernightIndexedCouponPricer::new(None, false))
            }
            _ => {
                return Err(QlError::InvalidOperation(
                    "unsupported rate averaging method".into(),
                ));
            }
        };
        data.set_pricer(Some(default_pricer))?;

        Ok(Self {
            data,
            overnight_index,
            value_dates,
            interest_dates,
            fixing_dates,
            dt,
            averaging_method,
            lockout_days,
            apply_observation_shift,
            compound_spread_daily,
            rate_computation_start_date,
            rate_computation_end_date,
            rounding_precision,
        })
    }

    /// Returns the underlying [`OvernightIndex`].
    #[inline]
    pub fn overnight_index(&self) -> &Arc<OvernightIndex> {
        &self.overnight_index
    }

    /// Returns the fixing dates for the overnight rates to be compounded/averaged.
    #[inline]
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }

    /// Returns the daily accrual year fractions.
    #[inline]
    pub fn dt(&self) -> &[Time] {
        &self.dt
    }

    /// Returns the value dates.
    #[inline]
    pub fn value_dates(&self) -> &[Date] {
        &self.value_dates
    }

    /// Returns the interest dates.
    #[inline]
    pub fn interest_dates(&self) -> &[Date] {
        &self.interest_dates
    }

    /// Returns all overnight index fixings for [`Self::fixing_dates`].
    pub fn index_fixings(&self, eval_date: Date) -> Result<Vec<Rate>> {
        let mut fixings = Vec::with_capacity(self.fixing_dates.len());
        for &fd in &self.fixing_dates {
            fixings.push(self.overnight_index.fixing(fd, eval_date, false)?);
        }
        Ok(fixings)
    }

    /// Returns the rate-averaging method (`Compound` or `Simple`).
    #[inline]
    pub const fn averaging_method(&self) -> RateAveragingType {
        self.averaging_method
    }

    /// Returns the number of lockout days.
    #[inline]
    pub const fn lockout_days(&self) -> Natural {
        self.lockout_days
    }

    /// Returns `true` if observation shift is applied.
    #[inline]
    pub const fn apply_observation_shift(&self) -> bool {
        self.apply_observation_shift
    }

    /// Returns `true` if spread is compounded daily.
    #[inline]
    pub const fn compound_spread_daily(&self) -> bool {
        self.compound_spread_daily
    }

    /// Returns the optional rate computation start date override.
    #[inline]
    pub const fn rate_computation_start_date(&self) -> Option<Date> {
        self.rate_computation_start_date
    }

    /// Returns the optional rate computation end date override.
    #[inline]
    pub const fn rate_computation_end_date(&self) -> Option<Date> {
        self.rate_computation_end_date
    }

    /// Returns `true` if the telescopic valuation optimization is valid.
    pub fn can_apply_telescopic_formula(&self) -> bool {
        self.data.fixing_days == self.overnight_index.fixing_days()
            || (self.apply_observation_shift && self.overnight_index.fixing_days() == 0)
    }

    /// Returns the effective spread such that `amount = nominal * tau * (gearing * effectiveIndexFixing + effectiveSpread)`.
    pub fn effective_spread(&self, eval_date: Date) -> Result<Real> {
        if !self.compound_spread_daily || self.averaging_method == RateAveragingType::Simple {
            return Ok(self.spread());
        }
        let pricer = self.data.get_pricer()?;
        if let Some(p) = pricer
            .as_any()
            .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
        {
            return p.effective_spread(self, eval_date);
        }
        if let Some(p) = pricer
            .as_any()
            .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
        {
            return p.base().effective_spread(self, eval_date);
        }
        Err(QlError::InvalidArgument(
            "OvernightIndexedCoupon::effective_spread(): expected CompoundingOvernightIndexedCouponPricer".into(),
        ))
    }

    /// Returns the effective index fixing.
    pub fn effective_index_fixing(&self, eval_date: Date) -> Result<Real> {
        if self.averaging_method == RateAveragingType::Simple {
            return Err(QlError::InvalidOperation(
                "Average OIS Coupon does not have an effectiveIndexFixing".into(),
            ));
        }
        let pricer = self.data.get_pricer()?;
        if let Some(p) = pricer
            .as_any()
            .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
        {
            return p.effective_index_fixing(self, eval_date);
        }
        if let Some(p) = pricer
            .as_any()
            .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
        {
            return p.base().effective_index_fixing(self, eval_date);
        }
        Err(QlError::InvalidArgument(
            "OvernightIndexedCoupon::effective_index_fixing(): expected CompoundingOvernightIndexedCouponPricer".into(),
        ))
    }

    fn average_rate(&self, d: Date, eval_date: Date) -> Result<Rate> {
        let p = self.data.get_pricer()?;
        if let Some(cp) = p
            .as_any()
            .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
        {
            return cp.average_rate(self, d, eval_date);
        }
        if let Some(ap) = p
            .as_any()
            .downcast_ref::<ArithmeticAveragedOvernightIndexedCouponPricer>()
        {
            return ap.average_rate(self, d, eval_date);
        }
        if let Some(bp) = p
            .as_any()
            .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
        {
            return bp.average_rate(self, d, eval_date);
        }
        if let Some(ba) = p
            .as_any()
            .downcast_ref::<BlackAveragingOvernightIndexedCouponPricer>()
        {
            return ba.average_rate(self, d, eval_date);
        }
        p.swaplet_rate(self, eval_date)
    }
}

impl CashFlow for OvernightIndexedCoupon {
    fn date(&self) -> Date {
        self.data.header.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        let mut r = self.rate(eval_date)?;
        if let Some(prec) = self.rounding_precision {
            r = Rounding::closest(prec).round(r);
        }
        Ok(r * self.accrual_period() * self.nominal())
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

impl Coupon for OvernightIndexedCoupon {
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
        } else if self.trading_ex_coupon(d) {
            Ok(self.nominal() * self.average_rate(d, eval_date)? * self.accrued_period(d))
        } else {
            Ok(self.nominal()
                * self.average_rate(d.min(self.data.header.accrual_end_date), eval_date)?
                * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for OvernightIndexedCoupon {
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
            match self.averaging_method {
                RateAveragingType::Compound => {
                    ql_require!(
                        p.as_any().is::<CompoundingOvernightIndexedCouponPricer>()
                            || p.as_any()
                                .is::<BlackCompoundingOvernightIndexedCouponPricer>(),
                        "pricer not compatible with overnight indexed coupon"
                    );
                }
                RateAveragingType::Simple => {
                    ql_require!(
                        p.as_any()
                            .is::<ArithmeticAveragedOvernightIndexedCouponPricer>()
                            || p.as_any()
                                .is::<BlackAveragingOvernightIndexedCouponPricer>(),
                        "pricer not compatible with arithmetic averaged overnight indexed coupon"
                    );
                }
                _ => {
                    return Err(QlError::InvalidOperation(
                        "unsupported rate averaging method".into(),
                    ));
                }
            }
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Capped/floored overnight indexed coupon (`QuantLib::CappedFlooredOvernightIndexedCoupon`).
pub struct CappedFlooredOvernightIndexedCoupon {
    underlying: Arc<OvernightIndexedCoupon>,
    cap: Option<Real>,
    floor: Option<Real>,
    naked_option: bool,
    daily_cap_floor: bool,
    pricer: RwLock<Option<Arc<dyn FloatingRateCouponPricer>>>,
}

impl std::fmt::Debug for CappedFlooredOvernightIndexedCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CappedFlooredOvernightIndexedCoupon")
            .field("payment_date", &self.underlying.date())
            .field("cap", &self.cap)
            .field("floor", &self.floor)
            .field("naked_option", &self.naked_option)
            .field("daily_cap_floor", &self.daily_cap_floor)
            .finish_non_exhaustive()
    }
}

impl CappedFlooredOvernightIndexedCoupon {
    /// Creates a `CappedFlooredOvernightIndexedCoupon`.
    pub fn new(
        underlying: Arc<OvernightIndexedCoupon>,
        cap: Option<Real>,
        floor: Option<Real>,
        naked_option: bool,
        daily_cap_floor: bool,
    ) -> Result<Self> {
        ql_require!(
            !underlying.compound_spread_daily() || close_enough(underlying.gearing(), 1.0),
            "CappedFlooredOvernightIndexedCoupon: if include spread = true, only a gearing 1.0 is allowed - scale the notional in this case instead."
        );

        let (eff_cap, eff_floor) = if !daily_cap_floor && underlying.gearing() <= 0.0 {
            (floor, cap)
        } else {
            (cap, floor)
        };
        if let (Some(c), Some(f)) = (eff_cap, eff_floor) {
            ql_require!(c >= f, "cap level ({c}) less than floor level ({f})");
        }
        Ok(Self {
            underlying,
            cap: eff_cap,
            floor: eff_floor,
            naked_option,
            daily_cap_floor,
            pricer: RwLock::new(None),
        })
    }

    /// Returns the underlying [`OvernightIndexedCoupon`].
    #[inline]
    pub fn underlying(&self) -> &Arc<OvernightIndexedCoupon> {
        &self.underlying
    }

    /// Returns `true` if capped.
    #[inline]
    pub const fn is_capped(&self) -> bool {
        self.cap.is_some()
    }

    /// Returns `true` if floored.
    #[inline]
    pub const fn is_floored(&self) -> bool {
        self.floor.is_some()
    }

    /// Returns `true` if `naked_option` is active.
    #[inline]
    pub const fn naked_option(&self) -> bool {
        self.naked_option
    }

    /// Returns `true` if daily cap/floor applies.
    #[inline]
    pub const fn daily_cap_floor(&self) -> bool {
        self.daily_cap_floor
    }

    /// Returns `true` if spread is compounded daily.
    #[inline]
    pub fn compound_spread_daily(&self) -> bool {
        self.underlying.compound_spread_daily()
    }

    /// Returns the averaging method of the underlying coupon.
    #[inline]
    pub fn averaging_method(&self) -> RateAveragingType {
        self.underlying.averaging_method()
    }

    /// Returns the quoted cap strike, if any.
    pub fn cap(&self) -> Option<Rate> {
        if self.underlying.gearing() > 0.0 {
            self.cap
        } else {
            self.floor
        }
    }

    /// Returns the quoted floor strike, if any.
    pub fn floor(&self) -> Option<Rate> {
        if self.underlying.gearing() > 0.0 {
            self.floor
        } else {
            self.cap
        }
    }

    /// Returns the effective cap strike in terms of the index rate.
    pub fn effective_cap(&self, eval_date: Date) -> Result<Option<Rate>> {
        let Some(c) = self.cap else {
            return Ok(None);
        };
        if self.daily_cap_floor {
            if self.underlying.compound_spread_daily() {
                Ok(Some(c - self.underlying.spread()))
            } else {
                Ok(Some(c))
            }
        } else if self.underlying.compound_spread_daily() {
            Ok(Some(
                c / self.underlying.gearing() - self.underlying.effective_spread(eval_date)?,
            ))
        } else {
            Ok(Some(
                (c - self.underlying.effective_spread(eval_date)?) / self.underlying.gearing(),
            ))
        }
    }

    /// Returns the effective floor strike in terms of the index rate.
    pub fn effective_floor(&self, eval_date: Date) -> Result<Option<Rate>> {
        let Some(f) = self.floor else {
            return Ok(None);
        };
        if self.daily_cap_floor {
            if self.underlying.compound_spread_daily() {
                Ok(Some(f - self.underlying.spread()))
            } else {
                Ok(Some(f))
            }
        } else if self.underlying.compound_spread_daily() {
            Ok(Some(f - self.underlying.effective_spread(eval_date)?))
        } else {
            Ok(Some(
                (f - self.underlying.effective_spread(eval_date)?) / self.underlying.gearing(),
            ))
        }
    }

    fn evaluate_components(&self, eval_date: Date) -> Result<(Rate, Option<Real>, Option<Real>)> {
        let _ = self
            .underlying
            .pricer()
            .ok_or_else(|| QlError::MissingData("underlying coupon pricer not set".into()))?;
        let swaplet_rate = if self.naked_option {
            0.0
        } else {
            self.underlying.rate(eval_date)?
        };
        let pricer = self
            .pricer
            .read()
            .map_err(|_| QlError::InvalidOperation("poisoned pricer lock".into()))?
            .clone()
            .ok_or_else(|| {
                QlError::MissingData(
                    "coupon pricer not set on CappedFlooredOvernightIndexedCoupon".into(),
                )
            })?;

        let on_pricer: &dyn OvernightIndexedCouponPricer = if let Some(p) =
            pricer
                .as_any()
                .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
        {
            p
        } else if let Some(p) = pricer
            .as_any()
            .downcast_ref::<BlackAveragingOvernightIndexedCouponPricer>()
        {
            p
        } else if let Some(p) = pricer
            .as_any()
            .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
        {
            p
        } else if let Some(p) = pricer
            .as_any()
            .downcast_ref::<ArithmeticAveragedOvernightIndexedCouponPricer>()
        {
            p
        } else {
            return Err(QlError::InvalidArgument(
                "coupon pricer not an instance of OvernightIndexedCouponPricer".into(),
            ));
        };

        let mut eff_floor_vol = None;
        let floorlet_rate = if let Some(eff_f) = self.effective_floor(eval_date)? {
            let (r, vol) = on_pricer.floorlet_rate_with_daily(
                &*self.underlying,
                eff_f,
                self.daily_cap_floor,
                eval_date,
            )?;
            eff_floor_vol = vol;
            r
        } else {
            0.0
        };

        let mut eff_cap_vol = None;
        let caplet_rate = if let Some(eff_c) = self.effective_cap(eval_date)? {
            let (r, vol) = on_pricer.caplet_rate_with_daily(
                &*self.underlying,
                eff_c,
                self.daily_cap_floor,
                eval_date,
            )?;
            eff_cap_vol = vol;
            let sign = if self.naked_option && self.floor.is_none() {
                -1.0
            } else {
                1.0
            };
            sign * r
        } else {
            0.0
        };

        Ok((
            swaplet_rate + floorlet_rate - caplet_rate,
            eff_cap_vol,
            eff_floor_vol,
        ))
    }

    /// Returns the effective caplet volatility used in pricing, if applicable.
    pub fn effective_caplet_volatility(&self, eval_date: Date) -> Result<Option<Real>> {
        Ok(self.evaluate_components(eval_date)?.1)
    }

    /// Returns the effective floorlet volatility used in pricing, if applicable.
    pub fn effective_floorlet_volatility(&self, eval_date: Date) -> Result<Option<Real>> {
        Ok(self.evaluate_components(eval_date)?.2)
    }
}

impl CashFlow for CappedFlooredOvernightIndexedCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.underlying.ex_coupon_date()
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

impl Coupon for CappedFlooredOvernightIndexedCoupon {
    fn nominal(&self) -> Real {
        self.underlying.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.underlying.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.underlying.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.underlying.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.underlying.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        Ok(self.evaluate_components(eval_date)?.0)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for CappedFlooredOvernightIndexedCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.underlying.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.underlying.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.underlying.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.underlying.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.underlying.gearing()
    }

    fn spread(&self) -> Spread {
        self.underlying.spread()
    }

    fn is_in_arrears(&self) -> bool {
        false
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.underlying.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.underlying.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            let is_on = p.as_any().is::<CompoundingOvernightIndexedCouponPricer>()
                || p.as_any()
                    .is::<ArithmeticAveragedOvernightIndexedCouponPricer>()
                || p.as_any()
                    .is::<BlackCompoundingOvernightIndexedCouponPricer>()
                || p.as_any()
                    .is::<BlackAveragingOvernightIndexedCouponPricer>();
            ql_require!(
                is_on,
                "The pricer is required to be an instance of OvernightIndexedCouponPricer"
            );
        }
        {
            let mut guard = self
                .pricer
                .write()
                .map_err(|_| QlError::InvalidOperation("poisoned pricer lock".into()))?;
            (*guard).clone_from(&pricer);
        }
        self.underlying.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.pricer.read().ok().and_then(|g| g.clone())
    }
}

fn determine_number_of_fixings(interest_dates: &[Date], date: Date) -> usize {
    if interest_dates.len() <= 1 {
        return 0;
    }
    interest_dates[..interest_dates.len() - 1].partition_point(|&d| d < date)
}

fn extract_overnight_coupon(coupon: &dyn FloatingRateCoupon) -> Result<&OvernightIndexedCoupon> {
    if let Some(cf) = coupon
        .as_any()
        .downcast_ref::<CappedFlooredOvernightIndexedCoupon>()
    {
        return Ok(cf.underlying());
    }
    if let Some(on) = coupon.as_any().downcast_ref::<OvernightIndexedCoupon>() {
        return Ok(on);
    }
    Err(QlError::InvalidArgument(
        "OvernightIndexedCouponPricer: unsupported coupon type".into(),
    ))
}

/// Pricer for compounded overnight-indexed coupons
/// (`QuantLib::CompoundingOvernightIndexedCouponPricer`).
#[derive(Clone, Default)]
pub struct CompoundingOvernightIndexedCouponPricer {
    caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
    effective_volatility_input: bool,
}

impl std::fmt::Debug for CompoundingOvernightIndexedCouponPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompoundingOvernightIndexedCouponPricer")
            .field("has_vol", &self.caplet_vol.is_some())
            .field(
                "effective_volatility_input",
                &self.effective_volatility_input,
            )
            .finish()
    }
}

impl CompoundingOvernightIndexedCouponPricer {
    /// Creates a `CompoundingOvernightIndexedCouponPricer`.
    pub fn new(
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        effective_volatility_input: bool,
    ) -> Self {
        Self {
            caplet_vol,
            effective_volatility_input,
        }
    }

    /// Returns the attached optionlet volatility structure, if any.
    #[inline]
    pub fn caplet_volatility(&self) -> Option<&Arc<dyn OptionletVolatilityStructure>> {
        self.caplet_vol.as_ref()
    }

    /// Returns `true` if volatility input is treated as effective volatility.
    #[inline]
    pub const fn effective_volatility_input(&self) -> bool {
        self.effective_volatility_input
    }

    /// Computes `(swaplet_rate, effective_spread, effective_index_fixing)` up to `date`.
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib CompoundingOvernightIndexedCouponPricer::compute"
    )]
    pub fn compute(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<(Rate, Spread, Rate)> {
        let index = coupon.overnight_index();
        let fixing_dates = coupon.fixing_dates();
        let value_dates = coupon.value_dates();
        let interest_dates = coupon.interest_dates();
        let dt = coupon.dt();
        let apply_obs_shift = coupon.apply_observation_shift() && coupon.fixing_days() > 0;
        let dc = index.day_counter();
        let coupon_spread = coupon.spread();
        let compound_spread_daily = coupon.compound_spread_daily();

        let n = determine_number_of_fixings(interest_dates, date);
        let growth_factor = |fixing: Real, idx: usize| -> (Real, Real) {
            let span = if apply_obs_shift || date >= interest_dates[idx + 1] {
                dt[idx]
            } else {
                dc.year_fraction(interest_dates[idx], date)
            };
            let gf = 1.0 + fixing * span;
            let gf_spread = if compound_spread_daily {
                gf + coupon_spread * span
            } else {
                gf
            };
            (gf, gf_spread)
        };

        let mut i = 0;
        let mut compound_factor = 1.0;
        let mut compound_factor_without_spread = 1.0;

        while i < n && fixing_dates[i] < eval_date {
            let fixing = index.past_fixing(fixing_dates[i])?.ok_or_else(|| {
                QlError::MissingData(format!(
                    "Missing {} fixing for {}",
                    index.name(),
                    fixing_dates[i]
                ))
            })?;
            let (gf, gf_spread) = growth_factor(fixing, i);
            compound_factor_without_spread *= gf;
            compound_factor *= gf_spread;
            i += 1;
        }

        if i < n
            && fixing_dates[i] == eval_date
            && let Ok(Some(fixing)) = index.past_fixing(fixing_dates[i])
        {
            let (gf, gf_spread) = growth_factor(fixing, i);
            compound_factor_without_spread *= gf;
            compound_factor *= gf_spread;
            i += 1;
        }

        if i < n {
            let curve = index.forwarding_term_structure().ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    index.name()
                ))
            })?;
            let max_supported = if curve.allows_extrapolation() {
                Date::max_date()
            } else {
                curve.max_date()
            };
            ql_require!(
                curve.reference_date() <= value_dates[i]
                    && (curve.allows_extrapolation() || value_dates[n] <= curve.max_date()),
                "coupon requires a range [{}, {}] wider than is supported by the term structure for instance of {} [{}, {}]",
                value_dates[i],
                value_dates[n],
                index.name(),
                curve.reference_date(),
                max_supported
            );

            if coupon.can_apply_telescopic_formula() {
                let telescopic_start_idx =
                    if i == 0 && !apply_obs_shift && value_dates[0] < interest_dates[0] {
                        1
                    } else {
                        i
                    };
                let end_date_idx = n.min(value_dates.len() - 1 - coupon.lockout_days() as usize);
                let telescopic_end_idx = end_date_idx
                    - usize::from(!(apply_obs_shift || value_dates[end_date_idx] <= date));
                if telescopic_start_idx < telescopic_end_idx {
                    while i < telescopic_start_idx {
                        let f = index.fixing(fixing_dates[i], eval_date, false)?;
                        let (gf, gf_spread) = growth_factor(f, i);
                        compound_factor_without_spread *= gf;
                        compound_factor *= gf_spread;
                        i += 1;
                    }
                    let start_discount =
                        curve.discount(value_dates[telescopic_start_idx], false)?;
                    let end_discount = curve.discount(value_dates[telescopic_end_idx], false)?;
                    compound_factor *= start_discount / end_discount;
                    compound_factor_without_spread *= start_discount / end_discount;
                    i = telescopic_end_idx;
                }
            }

            while i < n {
                let f = index.fixing(fixing_dates[i], eval_date, false)?;
                let (gf, gf_spread) = growth_factor(f, i);
                compound_factor_without_spread *= gf;
                compound_factor *= gf_spread;
                i += 1;
            }
        }

        let (rate_accrual_start, rate_accrual_end) = if apply_obs_shift {
            (value_dates[0], value_dates[n])
        } else {
            (interest_dates[0], date.min(interest_dates[n]))
        };
        let tau = dc.year_fraction(rate_accrual_start, rate_accrual_end);
        let rate = (compound_factor - 1.0) / tau;
        let mut swaplet_rate = coupon.gearing() * rate;
        let effective_spread;
        let effective_index_fixing;
        if compound_spread_daily {
            effective_spread = rate - (compound_factor_without_spread - 1.0) / tau;
            effective_index_fixing = rate - effective_spread;
        } else {
            swaplet_rate += coupon_spread;
            effective_spread = coupon_spread;
            effective_index_fixing = rate;
        }
        Ok((swaplet_rate, effective_spread, effective_index_fixing))
    }

    /// Returns the effective spread for `coupon`.
    pub fn effective_spread(
        &self,
        coupon: &OvernightIndexedCoupon,
        eval_date: Date,
    ) -> Result<Spread> {
        Ok(self
            .compute(coupon, coupon.accrual_end_date(), eval_date)?
            .1)
    }

    /// Returns the effective index fixing for `coupon`.
    pub fn effective_index_fixing(
        &self,
        coupon: &OvernightIndexedCoupon,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self
            .compute(coupon, coupon.accrual_end_date(), eval_date)?
            .2)
    }
}

impl FloatingRateCouponPricer for CompoundingOvernightIndexedCouponPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "swapletPrice not available".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let on = extract_overnight_coupon(coupon)?;
        Ok(self.compute(on, on.accrual_end_date(), eval_date)?.0)
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "capletPrice not available".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation("capletRate not available".into()))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "floorletPrice not available".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "floorletRate not available".into(),
        ))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl OvernightIndexedCouponPricer for CompoundingOvernightIndexedCouponPricer {
    fn average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self.compute(coupon, date, eval_date)?.0)
    }

    fn caplet_rate_with_daily(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _daily_cap_floor: bool,
        _eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        Err(QlError::InvalidOperation(
            "CompoundingOvernightIndexedCouponPricer::capletRate(Rate, bool) not implemented"
                .into(),
        ))
    }

    fn floorlet_rate_with_daily(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _daily_cap_floor: bool,
        _eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        Err(QlError::InvalidOperation(
            "CompoundingOvernightIndexedCouponPricer::floorletRate(Rate, bool) not implemented"
                .into(),
        ))
    }
}

/// Pricer for arithmetically averaged overnight-indexed coupons
/// (`QuantLib::ArithmeticAveragedOvernightIndexedCouponPricer`).
#[derive(Clone)]
pub struct ArithmeticAveragedOvernightIndexedCouponPricer {
    by_approx: bool,
    mrs: Real,
    vol: Real,
    caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
    effective_volatility_input: bool,
}

impl std::fmt::Debug for ArithmeticAveragedOvernightIndexedCouponPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ArithmeticAveragedOvernightIndexedCouponPricer")
            .field("by_approx", &self.by_approx)
            .field("mrs", &self.mrs)
            .field("vol", &self.vol)
            .finish_non_exhaustive()
    }
}

impl ArithmeticAveragedOvernightIndexedCouponPricer {
    /// Creates a simplified pricer without convexity adjustment.
    pub fn new(by_approx: bool) -> Self {
        Self::with_params(0.03, 0.0, by_approx, None, false)
    }

    /// Creates an `ArithmeticAveragedOvernightIndexedCouponPricer` with full Hull-White
    /// convexity parameters.
    pub fn with_params(
        mean_reversion: Real,
        volatility: Real,
        by_approx: bool,
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        effective_volatility_input: bool,
    ) -> Self {
        Self {
            by_approx,
            mrs: mean_reversion,
            vol: volatility,
            caplet_vol,
            effective_volatility_input,
        }
    }

    /// Returns the attached optionlet volatility structure, if any.
    #[inline]
    pub fn caplet_volatility(&self) -> Option<&Arc<dyn OptionletVolatilityStructure>> {
        self.caplet_vol.as_ref()
    }

    /// Returns `true` if volatility input is treated as effective volatility.
    #[inline]
    pub const fn effective_volatility_input(&self) -> bool {
        self.effective_volatility_input
    }

    fn conv_adj1(&self, ts: Time, te: Time) -> Real {
        self.vol * self.vol / (4.0 * self.mrs.powi(3))
            * (1.0 - (-2.0 * self.mrs * ts).exp())
            * (1.0 - (-self.mrs * (te - ts)).exp()).powi(2)
    }

    fn conv_adj2(&self, ts: Time, te: Time) -> Real {
        self.vol * self.vol / (2.0 * self.mrs.powi(2))
            * ((te - ts)
                - (1.0 - (-self.mrs * (te - ts)).exp()).powi(2) / self.mrs
                - (1.0 - (-2.0 * self.mrs * (te - ts)).exp()) / (2.0 * self.mrs))
    }

    /// Computes the average rate accrued up to `date`.
    pub fn compute_average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        let index = coupon.overnight_index();
        let fixing_dates = coupon.fixing_dates();
        let interest_dates = coupon.interest_dates();
        let dt = coupon.dt();
        let n = determine_number_of_fixings(interest_dates, date);
        let mut accumulated_rate = 0.0;
        let mut i = 0;

        while i < n && fixing_dates[i] < eval_date {
            let past = index.past_fixing(fixing_dates[i])?.ok_or_else(|| {
                QlError::MissingData(format!(
                    "Missing {} fixing for {}",
                    index.name(),
                    fixing_dates[i]
                ))
            })?;
            let span = if date >= interest_dates[i + 1] {
                dt[i]
            } else {
                index.day_counter().year_fraction(interest_dates[i], date)
            };
            accumulated_rate += past * span;
            i += 1;
        }

        if i < n
            && fixing_dates[i] == eval_date
            && let Ok(Some(past)) = index.past_fixing(fixing_dates[i])
        {
            let span = if date >= interest_dates[i + 1] {
                dt[i]
            } else {
                index.day_counter().year_fraction(interest_dates[i], date)
            };
            accumulated_rate += past * span;
            i += 1;
        }

        if self.by_approx && i < n {
            let curve = index.forwarding_term_structure().ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    index.name()
                ))
            })?;
            let dates = coupon.value_dates();
            let start_discount = curve.discount(dates[i], false)?;
            let end_discount = curve.discount(dates[n], false)?;
            let ts = curve.time_from_reference(dates[i]);
            let te = curve.time_from_reference(dates[n]);
            accumulated_rate += (start_discount / end_discount).ln()
                - self.conv_adj1(ts, te)
                - self.conv_adj2(ts, te);
        } else if i < n {
            let curve = index.forwarding_term_structure().ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    index.name()
                ))
            })?;
            let dates = coupon.value_dates();
            let te = curve.time_from_reference(dates[n]);
            while i < n {
                let forecast = index.fixing(fixing_dates[i], eval_date, false)?;
                let ti1 = curve.time_from_reference(dates[i]);
                let ti2 = curve.time_from_reference(dates[i + 1]);
                let conv_adj = (0.5 * self.vol.powi(2) / self.mrs.powi(3)
                    * ((2.0 * self.mrs * ti1).exp() - 1.0)
                    * ((-self.mrs * ti2).exp() - (-self.mrs * te).exp())
                    * ((-self.mrs * ti2).exp() - (-self.mrs * ti1).exp()))
                .exp();
                accumulated_rate += conv_adj * (1.0 + forecast * dt[i]) - 1.0;
                i += 1;
            }
        }

        let rate = accumulated_rate / coupon.accrued_period(date);
        Ok(coupon.gearing() * rate + coupon.spread())
    }
}

impl FloatingRateCouponPricer for ArithmeticAveragedOvernightIndexedCouponPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "swapletPrice not available".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let on = extract_overnight_coupon(coupon)?;
        self.compute_average_rate(on, on.accrual_end_date(), eval_date)
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "capletPrice not available".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation("capletRate not available".into()))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "floorletPrice not available".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "floorletRate not available".into(),
        ))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl OvernightIndexedCouponPricer for ArithmeticAveragedOvernightIndexedCouponPricer {
    fn average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        self.compute_average_rate(coupon, date, eval_date)
    }

    fn caplet_rate_with_daily(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _daily_cap_floor: bool,
        _eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        Err(QlError::InvalidOperation(
            "ArithmeticAveragedOvernightIndexedCouponPricer::capletRate(Rate, bool) not implemented"
                .into(),
        ))
    }

    fn floorlet_rate_with_daily(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _daily_cap_floor: bool,
        _eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        Err(QlError::InvalidOperation(
            "ArithmeticAveragedOvernightIndexedCouponPricer::floorletRate(Rate, bool) not implemented"
                .into(),
        ))
    }
}

#[inline]
fn capped_floored_daily_rate(r: Real, option_type: OptionType, k: Real) -> Real {
    match option_type {
        OptionType::Call => r.min(k),
        OptionType::Put => r.max(k),
    }
}

fn compute_overnight_global_stddev(
    vol: &dyn OptionletVolatilityStructure,
    fixing_dates: &[Date],
    eff_strike: Real,
    effective_volatility_input: bool,
) -> Result<(Real, Real)> {
    let last_date = *fixing_dates
        .last()
        .ok_or_else(|| QlError::InvalidOperation("empty fixing dates".into()))?;
    let effective_time = vol.time_from_reference(last_date);
    let std_dev = if effective_volatility_input {
        vol.volatility(last_date, eff_strike, false)? * effective_time.sqrt()
    } else {
        let fixing_start_time = vol.time_from_reference(fixing_dates[0]);
        let fixing_end_time = effective_time;
        let query_date = fixing_dates[0].max(vol.reference_date().checked_add_days(1)?);
        let sigma = vol.volatility(query_date, eff_strike, false)?;
        let mut big_t = fixing_start_time.max(0.0);
        if !close_enough(fixing_end_time, big_t) {
            big_t += (fixing_end_time - big_t).powi(3)
                / (fixing_end_time - fixing_start_time).powi(2)
                / 3.0;
        }
        sigma * big_t.sqrt()
    };
    Ok((std_dev, std_dev / effective_time.sqrt()))
}

fn eval_black_optionlet(
    vol: &dyn OptionletVolatilityStructure,
    option_type: OptionType,
    eff_strike: Real,
    forward: Real,
    std_dev: Real,
) -> Result<Real> {
    let shift = vol.displacement();
    match vol.volatility_type() {
        VolatilityType::ShiftedLognormal => {
            black_formula(option_type, eff_strike, forward, std_dev, 1.0, shift)
        }
        VolatilityType::Normal => {
            bachelier_black_formula(option_type, eff_strike, forward, std_dev, 1.0)
        }
        other => Err(QlError::InvalidOperation(format!(
            "unsupported volatility type: {other}"
        ))),
    }
}

/// Black pricer for capped/floored compounded overnight coupons
/// (`QuantLib::BlackCompoundingOvernightIndexedCouponPricer`).
#[derive(Debug, Clone)]
pub struct BlackCompoundingOvernightIndexedCouponPricer {
    base: CompoundingOvernightIndexedCouponPricer,
}

impl BlackCompoundingOvernightIndexedCouponPricer {
    /// Creates a `BlackCompoundingOvernightIndexedCouponPricer`.
    pub fn new(
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        effective_volatility_input: bool,
    ) -> Self {
        Self {
            base: CompoundingOvernightIndexedCouponPricer::new(
                caplet_vol,
                effective_volatility_input,
            ),
        }
    }

    /// Borrows the underlying [`CompoundingOvernightIndexedCouponPricer`].
    #[inline]
    pub const fn base(&self) -> &CompoundingOvernightIndexedCouponPricer {
        &self.base
    }

    fn optionlet_rate_global(
        &self,
        coupon: &OvernightIndexedCoupon,
        option_type: OptionType,
        eff_strike: Real,
        eval_date: Date,
    ) -> Result<(Real, Option<Real>)> {
        let (_, _, eff_idx_fixing) =
            self.base
                .compute(coupon, coupon.accrual_end_date(), eval_date)?;
        let last_fixing = coupon.fixing_date()?;
        if last_fixing <= eval_date {
            let (a, b) = match option_type {
                OptionType::Call => (eff_idx_fixing, eff_strike),
                OptionType::Put => (eff_strike, eff_idx_fixing),
            };
            Ok((coupon.gearing() * (a - b).max(0.0), None))
        } else {
            let vol = self.base.caplet_volatility().ok_or_else(|| {
                QlError::MissingData(
                    "BlackCompoundingOvernightIndexedCouponPricer: missing optionlet volatility"
                        .into(),
                )
            })?;
            let (std_dev, eff_vol) = compute_overnight_global_stddev(
                &**vol,
                coupon.fixing_dates(),
                eff_strike,
                self.base.effective_volatility_input(),
            )?;
            let val =
                eval_black_optionlet(&**vol, option_type, eff_strike, eff_idx_fixing, std_dev)?;
            Ok((coupon.gearing() * val, Some(eff_vol)))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib BlackCompoundingOvernightIndexedCouponPricer::optionletRateLocal"
    )]
    fn optionlet_rate_local(
        &self,
        coupon: &OvernightIndexedCoupon,
        option_type: OptionType,
        eff_strike: Real,
        eval_date: Date,
    ) -> Result<(Real, Option<Real>)> {
        ql_require!(
            !self.base.effective_volatility_input(),
            "BlackCompoundingOvernightIndexedCouponPricer::optionletRateLocal() does not support effective volatility input."
        );
        let abs_strike = if coupon.compound_spread_daily() {
            eff_strike + coupon.spread()
        } else {
            eff_strike
        };
        let index = coupon.overnight_index();
        let fixing_dates = coupon.fixing_dates();
        let dt = coupon.dt();
        let n = dt.len();
        let lockout = coupon.lockout_days() as usize;
        ql_require!(
            lockout < n,
            "rate cutoff ({lockout}) must be less than number of fixings in period ({n})"
        );
        let n_cutoff = n - lockout;
        let mut compound_factor = 1.0;
        let mut compound_factor_raw = 1.0;
        let mut i = 0;

        while i < n && fixing_dates[i.min(n_cutoff)] < eval_date {
            let fd = fixing_dates[i.min(n_cutoff)];
            let mut past = index.past_fixing(fd)?.ok_or_else(|| {
                QlError::MissingData(format!("Missing {} fixing for {fd}", index.name()))
            })?;
            if coupon.compound_spread_daily() {
                past += coupon.spread();
            }
            compound_factor *=
                1.0 + capped_floored_daily_rate(past, option_type, abs_strike) * dt[i];
            compound_factor_raw *= 1.0 + past * dt[i];
            i += 1;
        }

        if i < n
            && fixing_dates[i.min(n_cutoff)] == eval_date
            && let Ok(Some(mut past)) = index.past_fixing(eval_date)
        {
            if coupon.compound_spread_daily() {
                past += coupon.spread();
            }
            compound_factor *=
                1.0 + capped_floored_daily_rate(past, option_type, abs_strike) * dt[i];
            compound_factor_raw *= 1.0 + past * dt[i];
            i += 1;
        }

        let dates = coupon.value_dates();
        let mut eff_vol = None;
        if i < n {
            let curve = index.forwarding_term_structure().ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    index.name()
                ))
            })?;
            let vol = self.base.caplet_volatility().ok_or_else(|| {
                QlError::MissingData(
                    "BlackCompoundingOvernightIndexedCouponPricer: missing optionlet volatility"
                        .into(),
                )
            })?;
            let start_discount = curve.discount(dates[i], false)?;
            let mut end_discount = curve.discount(dates[n_cutoff.max(i)], false)?;
            if n_cutoff < n {
                let d_cutoff = curve.discount(dates[n_cutoff].checked_add_days(1)?, false)?
                    / curve.discount(dates[n_cutoff], false)?;
                end_discount *= d_cutoff.powi(dates[n] - dates[n_cutoff]);
            }
            let tau = coupon.day_counter().year_fraction(dates[i], dates[n]);
            let mut avg_rate = -(end_discount / start_discount).ln() / tau;
            let mid_point = f64::midpoint(
                vol.time_from_reference(dates[i]),
                vol.time_from_reference(dates[n_cutoff]),
            );
            let std_dev = vol.volatility_time(mid_point, eff_strike, false)? * mid_point.sqrt();
            let cf_val = eval_black_optionlet(&**vol, option_type, eff_strike, avg_rate, std_dev)?;
            let effective_time = vol.time_from_reference(fixing_dates[fixing_dates.len() - 1]);
            eff_vol = Some(std_dev / effective_time.sqrt());

            if coupon.compound_spread_daily() {
                avg_rate += coupon.spread();
            }
            let avg_rate_raw = avg_rate;
            avg_rate += match option_type {
                OptionType::Call => -cf_val,
                OptionType::Put => cf_val,
            };
            let days_rem = dates[n] - dates[i];
            let daily_tau =
                coupon.day_counter().year_fraction(dates[i], dates[n]) / Real::from(days_rem);
            compound_factor *= (1.0 + daily_tau * avg_rate).powi(days_rem);
            compound_factor_raw *= (1.0 + daily_tau * avg_rate_raw).powi(days_rem);
        }

        let tau = if coupon.lockout_days() == 0 {
            coupon.accrual_period()
        } else {
            coupon.day_counter().year_fraction(dates[0], dates[n])
        };
        let mut rate = (compound_factor - 1.0) / tau * coupon.gearing();
        let mut raw_rate = (compound_factor_raw - 1.0) / tau * coupon.gearing();
        if !coupon.compound_spread_daily() {
            rate += coupon.spread();
            raw_rate += coupon.spread();
        }
        let sign = if option_type == OptionType::Call {
            -1.0
        } else {
            1.0
        };
        Ok((sign * (rate - raw_rate), eff_vol))
    }
}

impl FloatingRateCouponPricer for BlackCompoundingOvernightIndexedCouponPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackCompoundingOvernightIndexedCouponPricer::swapletPrice() not provided".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        self.base.swaplet_rate(coupon, eval_date)
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackCompoundingOvernightIndexedCouponPricer::capletPrice() not provided".into(),
        ))
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self
            .caplet_rate_with_daily(coupon, effective_cap, false, eval_date)?
            .0)
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackCompoundingOvernightIndexedCouponPricer::floorletPrice() not provided".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self
            .floorlet_rate_with_daily(coupon, effective_floor, false, eval_date)?
            .0)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl OvernightIndexedCouponPricer for BlackCompoundingOvernightIndexedCouponPricer {
    fn average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        self.base.average_rate(coupon, date, eval_date)
    }

    fn caplet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        let on = extract_overnight_coupon(coupon)?;
        if daily_cap_floor {
            self.optionlet_rate_local(on, OptionType::Call, effective_cap, eval_date)
        } else {
            self.optionlet_rate_global(on, OptionType::Call, effective_cap, eval_date)
        }
    }

    fn floorlet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        let on = extract_overnight_coupon(coupon)?;
        if daily_cap_floor {
            self.optionlet_rate_local(on, OptionType::Put, effective_floor, eval_date)
        } else {
            self.optionlet_rate_global(on, OptionType::Put, effective_floor, eval_date)
        }
    }
}

/// Black pricer for capped/floored arithmetically averaged overnight coupons
/// (`QuantLib::BlackAveragingOvernightIndexedCouponPricer`).
#[derive(Debug, Clone)]
pub struct BlackAveragingOvernightIndexedCouponPricer {
    base: ArithmeticAveragedOvernightIndexedCouponPricer,
}

impl BlackAveragingOvernightIndexedCouponPricer {
    /// Creates a `BlackAveragingOvernightIndexedCouponPricer`.
    pub fn new(
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        effective_volatility_input: bool,
    ) -> Self {
        Self {
            base: ArithmeticAveragedOvernightIndexedCouponPricer::with_params(
                0.03,
                0.0,
                false,
                caplet_vol,
                effective_volatility_input,
            ),
        }
    }

    /// Borrows the underlying [`ArithmeticAveragedOvernightIndexedCouponPricer`].
    #[inline]
    pub const fn base(&self) -> &ArithmeticAveragedOvernightIndexedCouponPricer {
        &self.base
    }

    fn optionlet_rate_global(
        &self,
        coupon: &OvernightIndexedCoupon,
        option_type: OptionType,
        eff_strike: Real,
        eval_date: Date,
    ) -> Result<(Real, Option<Real>)> {
        ql_require!(
            coupon.averaging_method() != RateAveragingType::Compound,
            "Averaging method required to be simple for BlackAveragingOvernightIndexedCouponPricer"
        );
        let swaplet_rate =
            self.base
                .compute_average_rate(coupon, coupon.accrual_end_date(), eval_date)?;
        let forward_rate = (swaplet_rate - coupon.spread()) / coupon.gearing();
        let last_fixing = coupon.fixing_date()?;
        if last_fixing <= eval_date {
            let (a, b) = match option_type {
                OptionType::Call => (forward_rate, eff_strike),
                OptionType::Put => (eff_strike, forward_rate),
            };
            Ok((coupon.gearing() * (a - b).max(0.0), None))
        } else {
            let vol = self.base.caplet_volatility().ok_or_else(|| {
                QlError::MissingData(
                    "BlackAveragingOvernightIndexedCouponPricer: missing optionlet volatility"
                        .into(),
                )
            })?;
            let (std_dev, eff_vol) = compute_overnight_global_stddev(
                &**vol,
                coupon.fixing_dates(),
                eff_strike,
                self.base.effective_volatility_input(),
            )?;
            let val = eval_black_optionlet(&**vol, option_type, eff_strike, forward_rate, std_dev)?;
            Ok((coupon.gearing() * val, Some(eff_vol)))
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib BlackAveragingOvernightIndexedCouponPricer::optionletRateLocal"
    )]
    fn optionlet_rate_local(
        &self,
        coupon: &OvernightIndexedCoupon,
        option_type: OptionType,
        eff_strike: Real,
        eval_date: Date,
    ) -> Result<(Real, Option<Real>)> {
        ql_require!(
            !self.base.effective_volatility_input(),
            "BlackAveragingOvernightIndexedCouponPricer::optionletRateLocal() does not support effective volatility input."
        );
        let abs_strike = if coupon.compound_spread_daily() {
            eff_strike + coupon.spread()
        } else {
            eff_strike
        };
        let index = coupon.overnight_index();
        let fixing_dates = coupon.fixing_dates();
        let dt = coupon.dt();
        let n = dt.len();
        let lockout = coupon.lockout_days() as usize;
        ql_require!(
            lockout < n,
            "rate cutoff ({lockout}) must be less than number of fixings in period ({n})"
        );
        let n_cutoff = n - lockout;
        let mut accumulated_rate = 0.0;
        let mut accumulated_rate_raw = 0.0;
        let mut i = 0;

        while i < n && fixing_dates[i.min(n_cutoff)] < eval_date {
            let fd = fixing_dates[i.min(n_cutoff)];
            let mut past = index.past_fixing(fd)?.ok_or_else(|| {
                QlError::MissingData(format!("Missing {} fixing for {fd}", index.name()))
            })?;
            if coupon.compound_spread_daily() {
                past += coupon.spread();
            }
            accumulated_rate += capped_floored_daily_rate(past, option_type, abs_strike) * dt[i];
            accumulated_rate_raw += past * dt[i];
            i += 1;
        }

        if i < n
            && fixing_dates[i.min(n_cutoff)] == eval_date
            && let Ok(Some(mut past)) = index.past_fixing(eval_date)
        {
            if coupon.compound_spread_daily() {
                past += coupon.spread();
            }
            accumulated_rate += capped_floored_daily_rate(past, option_type, abs_strike) * dt[i];
            accumulated_rate_raw += past * dt[i];
            i += 1;
        }

        let dates = coupon.value_dates();
        let mut eff_vol = None;
        if i < n {
            let curve = index.forwarding_term_structure().ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    index.name()
                ))
            })?;
            let vol = self.base.caplet_volatility().ok_or_else(|| {
                QlError::MissingData(
                    "BlackAveragingOvernightIndexedCouponPricer: missing optionlet volatility"
                        .into(),
                )
            })?;
            let start_discount = curve.discount(dates[i], false)?;
            let mut end_discount = curve.discount(dates[n_cutoff.max(i)], false)?;
            if n_cutoff < n {
                let d_cutoff = curve.discount(dates[n_cutoff].checked_add_days(1)?, false)?
                    / curve.discount(dates[n_cutoff], false)?;
                end_discount *= d_cutoff.powi(dates[n] - dates[n_cutoff]);
            }
            let tau = coupon.day_counter().year_fraction(dates[i], dates[n]);
            let mut avg_rate = -(end_discount / start_discount).ln() / tau;
            let mid_point = f64::midpoint(
                vol.time_from_reference(dates[i]),
                vol.time_from_reference(dates[n_cutoff]),
            );
            let std_dev = vol.volatility_time(mid_point, eff_strike, false)? * mid_point.sqrt();
            let cf_val = eval_black_optionlet(&**vol, option_type, eff_strike, avg_rate, std_dev)?;
            let effective_time = vol.time_from_reference(fixing_dates[fixing_dates.len() - 1]);
            eff_vol = Some(std_dev / effective_time.sqrt());

            if coupon.compound_spread_daily() {
                avg_rate += coupon.spread();
            }
            let avg_rate_raw = avg_rate;
            avg_rate += match option_type {
                OptionType::Call => -cf_val,
                OptionType::Put => cf_val,
            };
            let days_rem = Real::from(dates[n] - dates[i]);
            let daily_tau = coupon.day_counter().year_fraction(dates[i], dates[n]) / days_rem;
            accumulated_rate += daily_tau * avg_rate * days_rem;
            accumulated_rate_raw += daily_tau * avg_rate_raw * days_rem;
        }

        let tau = if coupon.fixing_days() == 0 {
            coupon.accrual_period()
        } else {
            coupon.day_counter().year_fraction(dates[0], dates[n])
        };
        let mut rate = accumulated_rate / tau * coupon.gearing();
        let mut raw_rate = accumulated_rate_raw / tau * coupon.gearing();
        if !coupon.compound_spread_daily() {
            rate += coupon.spread();
            raw_rate += coupon.spread();
        }
        let sign = if option_type == OptionType::Call {
            -1.0
        } else {
            1.0
        };
        Ok((sign * (rate - raw_rate), eff_vol))
    }
}

impl FloatingRateCouponPricer for BlackAveragingOvernightIndexedCouponPricer {
    fn swaplet_price(&self, _coupon: &dyn FloatingRateCoupon, _eval_date: Date) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackAveragingOvernightIndexedCouponPricer::swapletPrice() not provided".into(),
        ))
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        self.base.swaplet_rate(coupon, eval_date)
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackAveragingOvernightIndexedCouponPricer::capletPrice() not provided".into(),
        ))
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self
            .caplet_rate_with_daily(coupon, effective_cap, false, eval_date)?
            .0)
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "BlackAveragingOvernightIndexedCouponPricer::floorletPrice() not provided".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        Ok(self
            .floorlet_rate_with_daily(coupon, effective_floor, false, eval_date)?
            .0)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl OvernightIndexedCouponPricer for BlackAveragingOvernightIndexedCouponPricer {
    fn average_rate(
        &self,
        coupon: &OvernightIndexedCoupon,
        date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        self.base.average_rate(coupon, date, eval_date)
    }

    fn caplet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        let on = extract_overnight_coupon(coupon)?;
        if daily_cap_floor {
            self.optionlet_rate_local(on, OptionType::Call, effective_cap, eval_date)
        } else {
            self.optionlet_rate_global(on, OptionType::Call, effective_cap, eval_date)
        }
    }

    fn floorlet_rate_with_daily(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        daily_cap_floor: bool,
        eval_date: Date,
    ) -> Result<(Rate, Option<Real>)> {
        let on = extract_overnight_coupon(coupon)?;
        if daily_cap_floor {
            self.optionlet_rate_local(on, OptionType::Put, effective_floor, eval_date)
        } else {
            self.optionlet_rate_global(on, OptionType::Put, effective_floor, eval_date)
        }
    }
}

/// Builder for a sequence of overnight-indexed coupons (`QuantLib::OvernightLeg`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ OvernightLeg builder flags"
)]
pub struct OvernightLeg {
    schedule: Schedule,
    overnight_index: Arc<OvernightIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_calendar: Option<Calendar>,
    payment_adjustment: BusinessDayConvention,
    payment_lag: Integer,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    telescopic_value_dates: bool,
    averaging_method: RateAveragingType,
    lookback_days: Option<Natural>,
    lockout_days: Natural,
    apply_observation_shift: bool,
    compound_spread_daily: bool,
    rounding_precision: Option<Integer>,
    caps: Vec<Option<Rate>>,
    floors: Vec<Option<Rate>>,
    naked_option: bool,
    daily_cap_floor: bool,
    in_arrears: bool,
    last_recent_period: Option<Period>,
    last_recent_period_calendar: Option<Calendar>,
    payment_dates: Vec<Date>,
    coupon_pricer: Option<Arc<dyn OvernightIndexedCouponPricer>>,
}

impl std::fmt::Debug for OvernightLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OvernightLeg")
            .field("index", &self.overnight_index.name())
            .field("averaging_method", &self.averaging_method)
            .field("in_arrears", &self.in_arrears)
            .finish_non_exhaustive()
    }
}

impl OvernightLeg {
    /// Creates an `OvernightLeg` builder.
    pub fn new(schedule: Schedule, overnight_index: Arc<OvernightIndex>) -> Self {
        let payment_calendar = Some(schedule.calendar().clone());
        Self {
            schedule,
            overnight_index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_calendar,
            payment_adjustment: BusinessDayConvention::Following,
            payment_lag: 0,
            gearings: Vec::new(),
            spreads: Vec::new(),
            telescopic_value_dates: false,
            averaging_method: RateAveragingType::Compound,
            lookback_days: None,
            lockout_days: 0,
            apply_observation_shift: false,
            compound_spread_daily: false,
            rounding_precision: None,
            caps: Vec::new(),
            floors: Vec::new(),
            naked_option: false,
            daily_cap_floor: false,
            in_arrears: true,
            last_recent_period: None,
            last_recent_period_calendar: None,
            payment_dates: Vec::new(),
            coupon_pricer: None,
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

    /// Sets the payment calendar.
    #[must_use]
    pub fn with_payment_calendar(mut self, cal: Calendar) -> Self {
        self.payment_calendar = Some(cal);
        self
    }

    /// Sets the payment lag in business days.
    #[must_use]
    pub const fn with_payment_lag(mut self, lag: Integer) -> Self {
        self.payment_lag = lag;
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

    /// Enables or disables telescopic value dates optimization.
    #[must_use]
    pub const fn with_telescopic_value_dates(mut self, flag: bool) -> Self {
        self.telescopic_value_dates = flag;
        self
    }

    /// Sets the rate-averaging convention (`Compound` or `Simple`).
    #[must_use]
    pub const fn with_averaging_method(mut self, method: RateAveragingType) -> Self {
        self.averaging_method = method;
        self
    }

    /// Sets the lookback days.
    #[must_use]
    pub const fn with_lookback_days(mut self, lookback_days: Natural) -> Self {
        self.lookback_days = Some(lookback_days);
        self
    }

    /// Sets the lockout days.
    #[must_use]
    pub const fn with_lockout_days(mut self, lockout_days: Natural) -> Self {
        self.lockout_days = lockout_days;
        self
    }

    /// Enables or disables observation shift.
    #[must_use]
    pub const fn with_observation_shift(mut self, flag: bool) -> Self {
        self.apply_observation_shift = flag;
        self
    }

    /// Sets whether the spread is compounded daily.
    #[must_use]
    pub const fn compounding_spread_daily(mut self, flag: bool) -> Self {
        self.compound_spread_daily = flag;
        self
    }

    /// Sets the decimal rounding precision for coupon rates.
    #[must_use]
    pub const fn with_rounding_precision(mut self, precision: Integer) -> Self {
        self.rounding_precision = Some(precision);
        self
    }

    /// Sets a uniform cap rate.
    #[must_use]
    pub fn with_cap(mut self, cap: Rate) -> Self {
        self.caps = vec![Some(cap)];
        self
    }

    /// Sets per-period cap rates.
    #[must_use]
    pub fn with_caps(mut self, caps: Vec<Rate>) -> Self {
        self.caps = caps.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform floor rate.
    #[must_use]
    pub fn with_floor(mut self, floor: Rate) -> Self {
        self.floors = vec![Some(floor)];
        self
    }

    /// Sets per-period floor rates.
    #[must_use]
    pub fn with_floors(mut self, floors: Vec<Rate>) -> Self {
        self.floors = floors.into_iter().map(Some).collect();
        self
    }

    /// Sets whether the embedded option is naked (excluding the underlying floating rate).
    #[must_use]
    pub const fn with_naked_option(mut self, flag: bool) -> Self {
        self.naked_option = flag;
        self
    }

    /// Sets whether caps/floors are applied daily vs. to the period rate.
    #[must_use]
    pub const fn with_daily_cap_floor(mut self, flag: bool) -> Self {
        self.daily_cap_floor = flag;
        self
    }

    /// Sets whether coupons fix in arrears (default: `true`).
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets an explicit lookback period for the last recent period.
    #[must_use]
    pub const fn with_last_recent_period(mut self, period: Option<Period>) -> Self {
        self.last_recent_period = period;
        self
    }

    /// Sets the calendar for `last_recent_period`.
    #[must_use]
    pub fn with_last_recent_period_calendar(mut self, cal: Calendar) -> Self {
        self.last_recent_period_calendar = Some(cal);
        self
    }

    /// Sets explicit payment dates matching the number of schedule periods.
    #[must_use]
    pub fn with_payment_dates(mut self, dates: Vec<Date>) -> Self {
        self.payment_dates = dates;
        self
    }

    /// Attaches an explicit [`OvernightIndexedCouponPricer`].
    #[must_use]
    pub fn with_coupon_pricer(mut self, pricer: Arc<dyn OvernightIndexedCouponPricer>) -> Self {
        self.coupon_pricer = Some(pricer);
        self
    }

    /// Builds the overnight [`Leg`]. `telescopic_eval_date` is required only when
    /// `with_telescopic_value_dates(true)` is set.
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib OvernightLeg::operator Leg"
    )]
    pub fn build(self, telescopic_eval_date: Option<Date>) -> Result<Leg> {
        ql_require!(!self.notionals.is_empty(), "no notional given");
        ql_require!(self.schedule.len() >= 2, "schedule has fewer than 2 dates");

        if let Some(ref p) = self.coupon_pricer {
            match self.averaging_method {
                RateAveragingType::Compound => {
                    ql_require!(
                        p.as_any().is::<CompoundingOvernightIndexedCouponPricer>()
                            || p.as_any()
                                .is::<BlackCompoundingOvernightIndexedCouponPricer>(),
                        "Wrong coupon pricer provided, provide a CompoundingOvernightIndexedCouponPricer"
                    );
                }
                RateAveragingType::Simple => {
                    ql_require!(
                        p.as_any()
                            .is::<ArithmeticAveragedOvernightIndexedCouponPricer>()
                            || p.as_any()
                                .is::<BlackAveragingOvernightIndexedCouponPricer>(),
                        "Wrong coupon pricer provided, provide a ArithmeticAveragedOvernightIndexedCouponPricer"
                    );
                }
                _ => {
                    return Err(QlError::InvalidOperation(
                        "unsupported rate averaging method".into(),
                    ));
                }
            }
        }

        let calendar = self.schedule.calendar().clone();
        let payment_calendar = self.payment_calendar.unwrap_or_else(|| calendar.clone());
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.overnight_index.day_counter().clone());

        let n = self.schedule.len() - 1;
        if !self.payment_dates.is_empty() {
            ql_require!(
                self.payment_dates.len() == n,
                "Expected the number of explicit payment dates ({}) to equal the number of calculation periods ({n})",
                self.payment_dates.len()
            );
        }

        let mut leg: Leg = Vec::with_capacity(n);
        let lr_cal = self
            .last_recent_period_calendar
            .unwrap_or_else(|| calendar.clone());

        for i in 0..n {
            let start = self.schedule.date(i)?;
            let end = self.schedule.date(i + 1)?;
            let payment_date = if self.payment_dates.is_empty() {
                payment_calendar.advance(
                    end,
                    self.payment_lag,
                    TimeUnit::Days,
                    self.payment_adjustment,
                    false,
                )?
            } else {
                self.payment_dates[i]
            };
            let (ref_start, ref_end) = schedule_ref_dates(&self.schedule, i, n, start, end)?;

            let (mut rate_comp_start, rate_comp_end) = if self.in_arrears {
                (start, end)
            } else if i > 0 {
                (self.schedule.date(i - 1)?, self.schedule.date(i)?)
            } else {
                let comp_end = start;
                let comp_start = if let Some(tenor) = self.schedule.tenor()
                    && tenor.length() != 0
                {
                    let neg = Period::new(-tenor.length(), tenor.units());
                    calendar.advance_period(start, neg, BusinessDayConvention::Preceding, false)?
                } else {
                    let days = end - start;
                    calendar.advance(
                        start,
                        -days,
                        TimeUnit::Days,
                        BusinessDayConvention::Preceding,
                        false,
                    )?
                };
                (comp_start, comp_end)
            };

            if let Some(lrp) = self.last_recent_period {
                let neg = Period::new(-lrp.length(), lrp.units());
                rate_comp_start = lr_cal.advance_period(
                    rate_comp_end,
                    neg,
                    BusinessDayConvention::Following,
                    false,
                )?;
            }

            let gearing = vec_get(&self.gearings, i, 1.0);
            let nominal = vec_get(&self.notionals, i, 1.0);
            if close_enough(gearing, 0.0) {
                let eff_rate = effective_fixed_rate(&self.spreads, &self.caps, &self.floors, i);
                leg.push(Arc::new(FixedRateCoupon::new(
                    payment_date,
                    nominal,
                    eff_rate,
                    pay_dc.clone(),
                    start,
                    end,
                    Some(ref_start),
                    Some(ref_end),
                    None,
                )?) as Arc<dyn CashFlow>);
            } else {
                let spread = vec_get(&self.spreads, i, 0.0);
                let cpn = Arc::new(OvernightIndexedCoupon::new(
                    payment_date,
                    nominal,
                    start,
                    end,
                    self.overnight_index.clone(),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.telescopic_value_dates,
                    telescopic_eval_date,
                    self.averaging_method,
                    self.lookback_days,
                    self.lockout_days,
                    self.apply_observation_shift,
                    self.compound_spread_daily,
                    Some(rate_comp_start),
                    Some(rate_comp_end),
                    None,
                    self.rounding_precision,
                )?);
                if let Some(ref p) = self.coupon_pricer {
                    let pricer_arc: Arc<dyn FloatingRateCouponPricer> = if let Some(bc) = p
                        .as_any()
                        .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
                    {
                        Arc::new(bc.clone())
                    } else if let Some(ba) = p
                        .as_any()
                        .downcast_ref::<BlackAveragingOvernightIndexedCouponPricer>()
                    {
                        Arc::new(ba.clone())
                    } else if let Some(c) = p
                        .as_any()
                        .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
                    {
                        Arc::new(c.clone())
                    } else if let Some(a) = p
                        .as_any()
                        .downcast_ref::<ArithmeticAveragedOvernightIndexedCouponPricer>()
                    {
                        Arc::new(a.clone())
                    } else {
                        return Err(QlError::InvalidArgument(
                            "unsupported OvernightIndexedCouponPricer".into(),
                        ));
                    };
                    cpn.set_pricer(Some(pricer_arc))?;
                }
                let cap = vec_get_opt(&self.caps, i);
                let floor = vec_get_opt(&self.floors, i);
                if cap.is_none() && floor.is_none() {
                    leg.push(cpn);
                } else {
                    let cf_cpn = CappedFlooredOvernightIndexedCoupon::new(
                        cpn,
                        cap,
                        floor,
                        self.naked_option,
                        self.daily_cap_floor,
                    )?;
                    if let Some(ref p) = self.coupon_pricer {
                        let pricer_arc: Arc<dyn FloatingRateCouponPricer> = if let Some(bc) = p
                            .as_any()
                            .downcast_ref::<BlackCompoundingOvernightIndexedCouponPricer>()
                        {
                            Arc::new(bc.clone())
                        } else if let Some(ba) =
                            p.as_any()
                                .downcast_ref::<BlackAveragingOvernightIndexedCouponPricer>()
                        {
                            Arc::new(ba.clone())
                        } else if let Some(c) = p
                            .as_any()
                            .downcast_ref::<CompoundingOvernightIndexedCouponPricer>()
                        {
                            Arc::new(c.clone())
                        } else if let Some(a) =
                            p.as_any()
                                .downcast_ref::<ArithmeticAveragedOvernightIndexedCouponPricer>()
                        {
                            Arc::new(a.clone())
                        } else {
                            return Err(QlError::InvalidArgument(
                                "unsupported OvernightIndexedCouponPricer".into(),
                            ));
                        };
                        cf_cpn.set_pricer(Some(pricer_arc))?;
                    }
                    leg.push(Arc::new(cf_cpn));
                }
            }
        }
        let _ = WeekendsOnly::new();
        Ok(leg)
    }
}
