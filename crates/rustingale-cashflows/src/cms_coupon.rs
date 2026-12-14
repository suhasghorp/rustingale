//! CMS coupons, `CmsLeg`, swaption volatility interface, Hagan conundrum pricers,
//! and Linear TSR pricer matching `ql/cashflows/cmscoupon.{hpp,cpp}`,
//! `ql/cashflows/conundrumpricer.{hpp,cpp}`, and `ql/cashflows/lineartsrpricer.{hpp,cpp}`.

use crate::cap_floored_coupon::CappedFlooredCmsCoupon;
use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::build_floating_leg;
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer,
};
use rustingale_core::{
    Natural, OptionType, QL_MAX_REAL, QlError, Quote, Rate, Real, Result, Spread, Time, ql_require,
};
use rustingale_indexes::{Index, InterestRateIndex, SwapIndex};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{GaussKronrodAdaptive, GaussKronrodNonAdaptive, Integrator};
use rustingale_math::solvers1d::{Brent, Newton};
use rustingale_termstructures::{
    SmileSection, VolatilityType, YieldTermStructure, bachelier_black_formula, black_formula,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
};
use std::any::Any;
use std::fmt;
use std::sync::Arc;

/// Swaption volatility surface interface required by CMS pricers
/// (`QuantLib::SwaptionVolatilityStructure`), from
/// `rustingale_termstructures`.
pub use rustingale_termstructures::SwaptionVolatilityStructure;

/// Coupon paying a constant-maturity swap (CMS) index (`QuantLib::CmsCoupon`).
pub struct CmsCoupon {
    data: FloatingCouponData,
    swap_index: Arc<SwapIndex>,
}

impl fmt::Debug for CmsCoupon {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CmsCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("index", &self.swap_index.name())
            .finish_non_exhaustive()
    }
}

impl CmsCoupon {
    /// Creates a `CmsCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        swap_index: Arc<SwapIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        let index_trait: Arc<dyn InterestRateIndex> = swap_index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            index_trait,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?;
        Ok(Self { data, swap_index })
    }

    /// Builder helper to attach a [`FloatingRateCouponPricer`].
    pub fn with_pricer(self, pricer: Arc<dyn FloatingRateCouponPricer>) -> Result<Self> {
        self.set_pricer(Some(pricer))?;
        Ok(self)
    }

    /// Returns the underlying [`SwapIndex`].
    #[inline]
    pub fn swap_index(&self) -> &Arc<SwapIndex> {
        &self.swap_index
    }
}

impl CashFlow for CmsCoupon {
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

impl Coupon for CmsCoupon {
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

impl FloatingRateCoupon for CmsCoupon {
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
        self.data.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.data.gearing
    }

    fn spread(&self) -> Spread {
        self.data.spread
    }

    fn is_in_arrears(&self) -> bool {
        self.data.is_in_arrears
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.data.fixing_convention
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            let is_cms = p.as_any().is::<AnalyticHaganPricer>()
                || p.as_any().is::<NumericHaganPricer>()
                || p.as_any().is::<LinearTsrPricer>();
            ql_require!(is_cms, "pricer not compatible with CMS coupon");
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Builder for a sequence of [`CmsCoupon`] or [`CappedFlooredCmsCoupon`]s (`QuantLib::CmsLeg`).
#[derive(Clone)]
pub struct CmsLeg {
    schedule: Schedule,
    swap_index: Arc<SwapIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    caps: Vec<Option<Rate>>,
    floors: Vec<Option<Rate>>,
    in_arrears: bool,
    zero_payments: bool,
    fixing_convention: BusinessDayConvention,
    ex_coupon: Option<(Period, Calendar, BusinessDayConvention, bool)>,
}

impl fmt::Debug for CmsLeg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("CmsLeg")
            .field("index", &self.swap_index.name())
            .field("in_arrears", &self.in_arrears)
            .field("zero_payments", &self.zero_payments)
            .finish_non_exhaustive()
    }
}

impl CmsLeg {
    /// Creates a `CmsLeg` builder.
    pub fn new(schedule: Schedule, swap_index: Arc<SwapIndex>) -> Self {
        Self {
            schedule,
            swap_index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            zero_payments: false,
            fixing_convention: BusinessDayConvention::Preceding,
            ex_coupon: None,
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

    /// Sets uniform fixing days.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![Some(fixing_days)];
        self
    }

    /// Sets per-period fixing days.
    #[must_use]
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days.into_iter().map(Some).collect();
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

    /// Sets whether coupons fix in arrears.
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets whether all coupons pay on the final maturity date.
    #[must_use]
    pub const fn with_zero_payments(mut self, flag: bool) -> Self {
        self.zero_payments = flag;
        self
    }

    /// Sets the fixing convention.
    #[must_use]
    pub const fn with_fixing_convention(mut self, conv: BusinessDayConvention) -> Self {
        self.fixing_convention = conv;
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

    /// Builds the CMS [`Leg`].
    pub fn build(self) -> Result<Leg> {
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.swap_index.day_counter().clone());
        build_floating_leg(
            &self.schedule,
            &self.notionals,
            &pay_dc,
            self.payment_adjustment,
            &self.fixing_days,
            self.swap_index.fixing_days(),
            &self.gearings,
            &self.spreads,
            &self.caps,
            &self.floors,
            self.in_arrears,
            self.zero_payments,
            0,
            None,
            self.ex_coupon.as_ref(),
            |pay_date, nom, start, end, f_days, gearing, spread, ref_start, ref_end, ex_date| {
                let cpn = CmsCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.swap_index.clone(),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    ex_date,
                    self.fixing_convention,
                )?;
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
            |pay_date,
             nom,
             start,
             end,
             f_days,
             gearing,
             spread,
             cap,
             floor,
             ref_start,
             ref_end,
             ex_date| {
                let cpn = CappedFlooredCmsCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.swap_index.clone(),
                    gearing,
                    spread,
                    cap,
                    floor,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    ex_date,
                    self.fixing_convention,
                )?;
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
        )
    }
}

/// Base pricer trait for CMS coupons (`QuantLib::CmsCouponPricer`).
pub trait CmsCouponPricer: FloatingRateCouponPricer {
    /// Returns the attached swaption volatility structure.
    fn swaption_volatility(&self) -> &Arc<dyn SwaptionVolatilityStructure>;

    /// The same pricer on another swaption volatility structure (C++
    /// `setSwaptionVolatility`).
    fn with_swaption_volatility(
        &self,
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    ) -> Arc<dyn CmsCouponPricer>;

    /// The same pricer with another mean reversion, if it is a
    /// [`MeanRevertingPricer`] (C++ `setMeanReversion`); `None` otherwise.
    fn with_mean_reversion(
        &self,
        _mean_reversion: Arc<dyn Quote>,
    ) -> Option<Arc<dyn CmsCouponPricer>> {
        None
    }
}

/// Interface for CMS pricers parameterized by a mean-reversion parameter
/// (`QuantLib::MeanRevertingPricer`).
pub trait MeanRevertingPricer: Send + Sync {
    /// Returns the current mean-reversion value.
    fn mean_reversion(&self) -> Result<Real>;
}

/// Yield-curve shift model for Hagan CMS replication (`QuantLib::GFunctionFactory::YieldCurveModel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum YieldCurveModel {
    /// Standard Hagan yield-curve model.
    Standard,
    /// Exact yield-curve model using the swap's exact accrual schedule.
    ExactYield,
    /// Parallel yield-curve shifts.
    ParallelShifts,
    /// Non-parallel exponential yield-curve shifts controlled by mean reversion.
    NonParallelShifts,
}

impl fmt::Display for YieldCurveModel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Standard => f.write_str("Standard"),
            Self::ExactYield => f.write_str("ExactYield"),
            Self::ParallelShifts => f.write_str("ParallelShifts"),
            Self::NonParallelShifts => f.write_str("NonParallelShifts"),
        }
    }
}

struct UnderlyingSwapInfo {
    rate_curve: Arc<dyn YieldTermStructure>,
    fixed_schedule: Schedule,
    accruals: Vec<Time>,
    payment_dates: Vec<Date>,
    /// The forward swap rate; forecast only for a fixing after the
    /// evaluation date, as C++'s `initialize`.
    swap_rate: Option<Rate>,
    annuity: Real,
}

impl UnderlyingSwapInfo {
    fn swap_rate(&self) -> Result<Rate> {
        self.swap_rate.ok_or_else(|| {
            QlError::InvalidArgument("no forward swap rate for a past fixing".into())
        })
    }
}

fn build_underlying_swap_info(
    swap_index: &SwapIndex,
    fixing_date: Date,
    eval_date: Date,
) -> Result<UnderlyingSwapInfo> {
    let fwd_ts = swap_index
        .forwarding_term_structure()
        .ok_or_else(|| QlError::MissingData("null forwarding curve on SwapIndex".into()))?
        .clone();
    let rate_curve = if swap_index.exogenous_discount() {
        swap_index
            .discounting_term_structure()
            .ok_or_else(|| QlError::MissingData("null discounting curve on SwapIndex".into()))?
            .clone()
    } else {
        fwd_ts
    };

    let start_date = swap_index.value_date(fixing_date)?;
    let end_date = start_date.checked_add_period(swap_index.tenor())?;
    let fixed_schedule = Schedule::new(
        start_date,
        end_date,
        swap_index.fixed_leg_tenor(),
        swap_index.fixing_calendar(),
        swap_index.fixed_leg_convention(),
        swap_index.fixed_leg_convention(),
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;

    let pay_conv = swap_index.ibor_index().business_day_convention();
    let dc = swap_index.day_counter();
    let cal = fixed_schedule.calendar();
    let dates = fixed_schedule.dates();
    let mut accruals = Vec::with_capacity(dates.len().saturating_sub(1));
    let mut payment_dates = Vec::with_capacity(dates.len().saturating_sub(1));
    let mut annuity = 0.0;
    for w in dates.windows(2) {
        let (d1, d2) = (w[0], w[1]);
        let pay_date = cal.adjust(d2, pay_conv);
        let yf = dc.year_fraction(d1, d2);
        accruals.push(yf);
        payment_dates.push(pay_date);
        if pay_date > rate_curve.reference_date() {
            annuity += yf * rate_curve.discount(pay_date, false)?;
        }
    }
    let swap_rate = if fixing_date > eval_date {
        Some(swap_index.forecast_fixing(fixing_date)?)
    } else {
        None
    };
    Ok(UnderlyingSwapInfo {
        rate_curve,
        fixed_schedule,
        accruals,
        payment_dates,
        swap_rate,
        annuity,
    })
}

enum GFunction {
    Standard {
        q: Real,
        delta: Real,
        swap_length: Real,
    },
    ExactYield {
        delta: Real,
        accruals: Vec<Time>,
    },
    WithShifts {
        #[expect(dead_code, reason = "retained for QuantLib Hagan GFunction mirror")]
        swap_start_time: Time,
        shaped_payment_time: Time,
        shaped_swap_payment_times: Vec<Time>,
        accruals: Vec<Time>,
        swap_payment_discounts: Vec<Real>,
        discount_at_start: Real,
        discount_ratio: Real,
    },
}

impl GFunction {
    fn new(
        model: YieldCurveModel,
        coupon: &CmsCoupon,
        swap_info: &UnderlyingSwapInfo,
        mean_reversion: Real,
    ) -> Result<Self> {
        let swap_index = coupon.swap_index();
        let dc = swap_index.day_counter();
        let ref_date = swap_info.rate_curve.reference_date();
        let start_date = swap_info.fixed_schedule.start_date()?;
        let first_pay = swap_info.fixed_schedule.date(1)?;
        let start_time = dc.year_fraction(ref_date, start_date);
        let first_pay_time = dc.year_fraction(ref_date, first_pay);
        let payment_time = dc.year_fraction(ref_date, coupon.date());
        let first_accrual = first_pay_time - start_time;
        ql_require!(
            first_accrual > 0.0,
            "non-positive first coupon accrual ({first_accrual}) in GFunction"
        );
        let delta = (payment_time - start_time) / first_accrual;

        match model {
            YieldCurveModel::Standard => {
                let q = Real::from(swap_index.fixed_leg_tenor().frequency()?.as_i32());
                ql_require!(q > 0.0, "positive fixed-leg frequency required in GFunction");
                let tenor = swap_index.tenor();
                let len = Real::from(tenor.length());
                let swap_length = match tenor.units() {
                    rustingale_time::TimeUnit::Months => len / 12.0,
                    rustingale_time::TimeUnit::Weeks => len / 52.0,
                    rustingale_time::TimeUnit::Days => len / 365.0,
                    // `Years` and any non-exhaustive fallback.
                    _ => len,
                };
                Ok(Self::Standard {
                    q,
                    delta,
                    swap_length,
                })
            }
            YieldCurveModel::ExactYield => Ok(Self::ExactYield {
                delta,
                accruals: swap_info.accruals.clone(),
            }),
            YieldCurveModel::ParallelShifts | YieldCurveModel::NonParallelShifts => {
                let mr = if model == YieldCurveModel::ParallelShifts {
                    0.0
                } else {
                    mean_reversion
                };
                let shape_of_shift = |s: Time| -> Time {
                    let x = s - start_time;
                    if mr > 0.0 {
                        (1.0 - (-mr * x).exp()) / mr
                    } else {
                        x
                    }
                };
                let discount_at_start = swap_info.rate_curve.discount(start_date, false)?;
                let shaped_payment_time = shape_of_shift(payment_time);
                let mut shaped_swap_payment_times =
                    Vec::with_capacity(swap_info.payment_dates.len());
                let mut swap_payment_discounts = Vec::with_capacity(swap_info.payment_dates.len());
                for &pd in &swap_info.payment_dates {
                    let t = dc.year_fraction(ref_date, pd);
                    shaped_swap_payment_times.push(shape_of_shift(t));
                    swap_payment_discounts.push(swap_info.rate_curve.discount(pd, false)?);
                }
                let discount_ratio = swap_payment_discounts
                    .last()
                    .copied()
                    .unwrap_or(discount_at_start)
                    / discount_at_start;
                Ok(Self::WithShifts {
                    swap_start_time: start_time,
                    shaped_payment_time,
                    shaped_swap_payment_times,
                    accruals: swap_info.accruals.clone(),
                    swap_payment_discounts,
                    discount_at_start,
                    discount_ratio,
                })
            }
        }
    }

    fn value(&self, x: Real) -> Result<Real> {
        match self {
            Self::Standard {
                q,
                delta,
                swap_length,
            } => {
                let n = swap_length * q;
                Ok(x / (1.0 + x / q).powf(*delta) * 1.0 / (1.0 - 1.0 / (1.0 + x / q).powf(n)))
            }
            Self::ExactYield { delta, accruals } => {
                let mut product = 1.0;
                for &a in accruals {
                    product *= 1.0 / (1.0 + a * x);
                }
                Ok(x * (1.0 + accruals[0] * x).powf(-delta) * (1.0 / (1.0 - product)))
            }
            Self::WithShifts { .. } => {
                let cal_shift = self.calibrate_shift(x)?;
                Ok(x * self.function_z(cal_shift))
            }
        }
    }

    fn first_derivative(&self, x: Real) -> Result<Real> {
        match self {
            Self::Standard {
                q,
                delta,
                swap_length,
            } => {
                let n = swap_length * q;
                let a = 1.0 + x / q;
                let aa = a - delta / q * x;
                let an = a.powf(n);
                let b = a.powf(n - delta - 1.0) / (an - 1.0);
                let sec_num = n * x * a.powf(n - 1.0);
                let sec_den = q * a.powf(*delta) * (an - 1.0) * (an - 1.0);
                Ok(aa * b - sec_num / sec_den)
            }
            Self::ExactYield { delta, accruals } => {
                let mut c = -1.0;
                let mut der_c = 0.0;
                let mut b0 = 0.0;
                for (idx, &a) in accruals.iter().enumerate() {
                    let temp = 1.0 / (1.0 + a * x);
                    if idx == 0 {
                        b0 = temp;
                    }
                    c *= temp;
                    der_c += a * temp;
                }
                c += 1.0;
                c = 1.0 / c;
                der_c *= c - c * c;
                Ok(-delta * accruals[0] * b0.powf(delta + 1.0) * x * c
                    + b0.powf(*delta) * c
                    + b0.powf(*delta) * x * der_c)
            }
            Self::WithShifts { .. } => {
                let cal_shift = self.calibrate_shift(x)?;
                Ok(self.function_z(cal_shift)
                    + x * self.der_z_der_x(cal_shift)? / self.der_rs_der_x(cal_shift)?)
            }
        }
    }

    fn second_derivative(&self, x: Real) -> Result<Real> {
        match self {
            Self::Standard {
                q,
                delta,
                swap_length,
            } => {
                let n = swap_length * q;
                let a = 1.0 + x / q;
                let aa = a - delta / q * x;
                let a1 = (1.0 - delta) / q;
                let an = a.powf(n);
                let b = a.powf(n - delta - 1.0) / (an - 1.0);
                let num = (1.0 + delta - n) * a.powf(n - delta - 2.0)
                    - (1.0 + delta) * a.powf(2.0 * n - delta - 2.0);
                let den = (an - 1.0) * (an - 1.0);
                let b1 = (1.0 / q) * num / den;
                let c = x / a.powf(*delta);
                let c1 =
                    (a.powf(*delta) - delta / q * x * a.powf(delta - 1.0)) / a.powf(2.0 * delta);
                let d = a.powf(n - 1.0) / ((an - 1.0) * (an - 1.0));
                let d1 = ((n - 1.0) * a.powf(n - 2.0) * (an - 1.0)
                    - 2.0 * n * a.powf(2.0 * (n - 1.0)))
                    / (q * (an - 1.0).powi(3));
                Ok(a1 * b + aa * b1 - n / q * (c1 * d + c * d1))
            }
            Self::ExactYield { delta, accruals } => {
                let mut c = -1.0;
                let mut sum = 0.0;
                let mut sum_sq = 0.0;
                let mut b0 = 0.0;
                for (idx, &a) in accruals.iter().enumerate() {
                    let temp = 1.0 / (1.0 + a * x);
                    if idx == 0 {
                        b0 = temp;
                    }
                    c *= temp;
                    sum += a * temp;
                    sum_sq += (a * temp).powi(2);
                }
                c += 1.0;
                c = 1.0 / c;
                let der_c = sum * (c - c * c);
                Ok(
                    (-delta * accruals[0] * b0.powf(delta + 1.0) * c + b0.powf(*delta) * der_c)
                        * (-delta * accruals[0] * b0 * x + 1.0 + x * (1.0 - c) * sum)
                        + b0.powf(*delta)
                            * c
                            * (delta * (accruals[0] * b0).powi(2) * x
                                - delta * accruals[0] * b0
                                - x * der_c * sum
                                + (1.0 - c) * sum
                                - x * (1.0 - c) * sum_sq),
                )
            }
            Self::WithShifts { .. } => {
                let cal_shift = self.calibrate_shift(x)?;
                let dz = self.der_z_der_x(cal_shift)?;
                let d2z = self.der2_z_der_x2(cal_shift)?;
                let dr = self.der_rs_der_x(cal_shift)?;
                let d2r = self.der2_rs_der_x2(cal_shift)?;
                Ok(2.0 * dz / dr + x * d2z / dr.powi(2) - x * dz * d2r / dr.powi(3))
            }
        }
    }

    fn function_z(&self, x: Real) -> Real {
        let Self::WithShifts {
            shaped_payment_time,
            shaped_swap_payment_times,
            discount_ratio,
            ..
        } = self
        else {
            return 0.0;
        };
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        (-shaped_payment_time * x).exp() / (1.0 - discount_ratio * (-t_last * x).exp())
    }

    fn der_rs_der_x(&self, x: Real) -> Result<Real> {
        let Self::WithShifts {
            shaped_swap_payment_times,
            accruals,
            swap_payment_discounts,
            discount_at_start,
            ..
        } = self
        else {
            return Ok(0.0);
        };
        let mut sqrt_den = 0.0;
        let mut der_sqrt_den = 0.0;
        for ((&a, &df), &t) in accruals
            .iter()
            .zip(swap_payment_discounts.iter())
            .zip(shaped_swap_payment_times.iter())
        {
            let term = a * df * (-t * x).exp();
            sqrt_den += term;
            der_sqrt_den -= t * term;
        }
        let den = sqrt_den * sqrt_den;
        ql_require!(
            den != 0.0,
            "GFunctionWithShifts::derRs_derX: denominator == 0"
        );
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        let df_last = swap_payment_discounts.last().copied().unwrap_or(0.0);
        let num = t_last * df_last * (-t_last * x).exp() * sqrt_den
            - (discount_at_start - df_last * (-t_last * x).exp()) * der_sqrt_den;
        Ok(num / den)
    }

    fn der2_rs_der_x2(&self, x: Real) -> Result<Real> {
        let Self::WithShifts {
            shaped_swap_payment_times,
            accruals,
            swap_payment_discounts,
            discount_at_start,
            ..
        } = self
        else {
            return Ok(0.0);
        };
        let mut den_r = 0.0;
        let mut der_den_r = 0.0;
        let mut der2_den_r = 0.0;
        for ((&a, &df), &t) in accruals
            .iter()
            .zip(swap_payment_discounts.iter())
            .zip(shaped_swap_payment_times.iter())
        {
            let term = a * df * (-t * x).exp();
            den_r += term;
            der_den_r -= t * term;
            der2_den_r += t * t * term;
        }
        let den = den_r.powi(4);
        ql_require!(
            den != 0.0,
            "GFunctionWithShifts::der2Rs_derX2: denominator == 0"
        );
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        let df_last = swap_payment_discounts.last().copied().unwrap_or(0.0);
        let exp_last = (-t_last * x).exp();
        let num_der_r = t_last * df_last * exp_last * den_r
            - (discount_at_start - df_last * exp_last) * der_den_r;
        let den_der_r = den_r.powi(2);
        let der_num_der_r = -t_last * t_last * df_last * exp_last * den_r
            + t_last * df_last * exp_last * der_den_r
            - (t_last * df_last * exp_last) * der_den_r
            - (discount_at_start - df_last * exp_last) * der2_den_r;
        let der_den_der_r = 2.0 * den_r * der_den_r;
        Ok((der_num_der_r * den_der_r - num_der_r * der_den_der_r) / den)
    }

    fn der_z_der_x(&self, x: Real) -> Result<Real> {
        let Self::WithShifts {
            shaped_payment_time,
            shaped_swap_payment_times,
            discount_ratio,
            ..
        } = self
        else {
            return Ok(0.0);
        };
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        let sqrt_den = 1.0 - discount_ratio * (-t_last * x).exp();
        let den = sqrt_den * sqrt_den;
        ql_require!(
            den != 0.0,
            "GFunctionWithShifts::derZ_derX: denominator == 0"
        );
        let exp_p = (-shaped_payment_time * x).exp();
        let num = -shaped_payment_time * exp_p * sqrt_den - t_last * exp_p * (1.0 - sqrt_den);
        Ok(num / den)
    }

    fn der2_z_der_x2(&self, x: Real) -> Result<Real> {
        let Self::WithShifts {
            shaped_payment_time,
            shaped_swap_payment_times,
            discount_ratio,
            ..
        } = self
        else {
            return Ok(0.0);
        };
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        let exp_last = (-t_last * x).exp();
        let exp_p = (-shaped_payment_time * x).exp();
        let den_z = 1.0 - discount_ratio * exp_last;
        let der_den_z = t_last * discount_ratio * exp_last;
        let den = den_z.powi(4);
        ql_require!(
            den != 0.0,
            "GFunctionWithShifts::der2Z_derX2: denominator == 0"
        );
        let num_der_z = -shaped_payment_time * exp_p * den_z - t_last * exp_p * (1.0 - den_z);
        let den_der_z = den_z.powi(2);
        let der_num_der_z = -shaped_payment_time
            * exp_p
            * (-shaped_payment_time
                + (shaped_payment_time * discount_ratio - t_last * discount_ratio) * exp_last)
            - t_last
                * exp_p
                * (shaped_payment_time * discount_ratio - t_last * discount_ratio)
                * exp_last;
        let der_den_der_z = 2.0 * den_z * der_den_z;
        Ok((der_num_der_z * den_der_z - num_der_z * der_den_der_z) / den)
    }

    fn calibrate_shift(&self, rs: Real) -> Result<Real> {
        let Self::WithShifts {
            shaped_swap_payment_times,
            accruals,
            swap_payment_discounts,
            discount_at_start,
            ..
        } = self
        else {
            return Ok(0.0);
        };
        let mut n = 0.0;
        let mut d = 0.0;
        for ((&a, &df), &t) in accruals
            .iter()
            .zip(swap_payment_discounts.iter())
            .zip(shaped_swap_payment_times.iter())
        {
            n += a * df;
            d += a * df * t;
        }
        n *= rs;
        d *= rs;
        let a_last = accruals.last().copied().unwrap_or(0.0);
        let df_last = swap_payment_discounts.last().copied().unwrap_or(0.0);
        let t_last = shaped_swap_payment_times.last().copied().unwrap_or(0.0);
        n += a_last * df_last - discount_at_start;
        d += a_last * df_last * t_last;
        let initial_guess = n / d;
        let lower = -20.0;
        let upper = 20.0;
        let guess = initial_guess.clamp(lower * 0.99, upper * 0.99);

        let f = |x: Real| -> Real {
            let mut res = 0.0;
            for ((&a, &df), &t) in accruals
                .iter()
                .zip(swap_payment_discounts.iter())
                .zip(shaped_swap_payment_times.iter())
            {
                res += a * df * (-t * x).exp();
            }
            res *= rs;
            res += df_last * (-t_last * x).exp() - discount_at_start;
            res
        };
        let df = |x: Real| -> Real {
            let mut deriv = 0.0;
            for ((&a, &df), &t) in accruals
                .iter()
                .zip(swap_payment_discounts.iter())
                .zip(shaped_swap_payment_times.iter())
            {
                deriv -= t * a * df * (-t * x).exp();
            }
            deriv *= rs;
            deriv -= t_last * df_last * (-t_last * x).exp();
            deriv
        };

        let mut solver = Newton::new();
        solver.set_max_evaluations(1000);
        let _ = 0; // keep scope clean
        solver.solve_with_bracket((f, df), 1.0e-14, guess, lower, upper)
    }
}

fn market_option_price(
    vol_struct: &dyn SwaptionVolatilityStructure,
    smile: &dyn SmileSection,
    forward_value: Rate,
    strike: Rate,
    option_type: OptionType,
    deflator: Real,
) -> Result<Real> {
    let variance = smile.variance(strike)?;
    match vol_struct.volatility_type() {
        VolatilityType::ShiftedLognormal => Ok(deflator
            * black_formula(
                option_type,
                strike,
                forward_value,
                variance.sqrt(),
                1.0,
                0.0,
            )?),
        VolatilityType::Normal => Ok(deflator
            * bachelier_black_formula(option_type, strike, forward_value, variance.sqrt(), 1.0)?),
        other => Err(QlError::InvalidOperation(format!(
            "unsupported volatility type: {other}"
        ))),
    }
}

/// Analytic Hagan CMS-coupon pricer (`QuantLib::AnalyticHaganPricer`).
#[derive(Clone)]
pub struct AnalyticHaganPricer {
    swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    model_of_yield_curve: YieldCurveModel,
    mean_reversion: Arc<dyn Quote>,
}

impl fmt::Debug for AnalyticHaganPricer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("AnalyticHaganPricer")
            .field("model", &self.model_of_yield_curve)
            .finish_non_exhaustive()
    }
}

impl AnalyticHaganPricer {
    /// Creates an `AnalyticHaganPricer`.
    pub fn new(
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
        model_of_yield_curve: YieldCurveModel,
        mean_reversion: Arc<dyn Quote>,
    ) -> Self {
        Self {
            swaption_vol,
            model_of_yield_curve,
            mean_reversion,
        }
    }

    fn optionlet_price_impl(
        &self,
        coupon: &CmsCoupon,
        swap_info: &UnderlyingSwapInfo,
        option_type: OptionType,
        strike: Real,
    ) -> Result<Real> {
        let fixing_date = coupon.fixing_date()?;
        let swap_tenor = coupon.swap_index().tenor();
        let discount = if coupon.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(coupon.date(), false)?
        } else {
            1.0
        };
        let variance = self.swaption_vol.black_variance(
            fixing_date,
            swap_tenor,
            swap_info.swap_rate()?,
            false,
        )?;
        let g = GFunction::new(
            self.model_of_yield_curve,
            coupon,
            swap_info,
            self.mean_reversion.value()?,
        )?;
        let dg = g.first_derivative(swap_info.swap_rate()?)?;
        let smile = self
            .swaption_vol
            .smile_section(fixing_date, swap_tenor, false)?;
        let ck = market_option_price(
            &*self.swaption_vol,
            &*smile,
            swap_info.swap_rate()?,
            strike,
            option_type,
            swap_info.annuity,
        )?;
        let mut price = (discount / swap_info.annuity) * ck;
        let cnd = CumulativeNormalDistribution::standard();
        let sign = option_type.sign();
        if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
            let sqrt_var = variance.sqrt();
            let ln_rk = (swap_info.swap_rate()? / strike).ln();
            let d32 = (ln_rk + 1.5 * variance) / sqrt_var;
            let d12 = (ln_rk + 0.5 * variance) / sqrt_var;
            let dm12 = (ln_rk - 0.5 * variance) / sqrt_var;
            price += sign
                * dg
                * swap_info.annuity
                * swap_info.swap_rate()?
                * (swap_info.swap_rate()? * variance.exp() * cnd.value(sign * d32)
                    - (swap_info.swap_rate()? + strike) * cnd.value(sign * d12)
                    + strike * cnd.value(sign * dm12));
        } else {
            let d = (swap_info.swap_rate()? - strike) / variance.sqrt();
            price += sign * dg * swap_info.annuity * variance * cnd.value(sign * d);
        }
        Ok(price * coupon.accrual_period())
    }
}

impl FloatingRateCouponPricer for AnalyticHaganPricer {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = cms.swap_index().fixing(fixing_date, eval_date, false)?;
            Ok((cms.gearing() * rs + cms.spread()) * (cms.accrual_period() * discount))
        } else {
            let swap_tenor = cms.swap_index().tenor();
            let variance = self.swaption_vol.black_variance(
                fixing_date,
                swap_tenor,
                swap_info.swap_rate()?,
                false,
            )?;
            let g = GFunction::new(
                self.model_of_yield_curve,
                cms,
                &swap_info,
                self.mean_reversion.value()?,
            )?;
            let dg = g.first_derivative(swap_info.swap_rate()?)?;
            let mut price = discount * swap_info.swap_rate()?;
            if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                price += dg
                    * swap_info.annuity
                    * swap_info.swap_rate()?
                    * swap_info.swap_rate()?
                    * (variance.exp() - 1.0);
            } else {
                price += dg * swap_info.annuity * variance;
            }
            Ok((cms.gearing() * price + cms.spread() * discount) * cms.accrual_period())
        }
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(self.swaplet_price(coupon, eval_date)? / (cms.accrual_period() * discount))
    }

    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs =
                (cms.swap_index().fixing(fixing_date, eval_date, false)? - effective_cap).max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * discount)
        } else {
            let p = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                if effective_cap < 2.0 {
                    let strike = effective_cap.max(1.0e-10);
                    self.optionlet_price_impl(cms, &swap_info, OptionType::Call, strike)?
                } else {
                    0.0
                }
            } else {
                self.optionlet_price_impl(cms, &swap_info, OptionType::Call, effective_cap)?
            };
            Ok(cms.gearing() * p)
        }
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(
            self.caplet_price(coupon, effective_cap, eval_date)?
                / (cms.accrual_period() * discount),
        )
    }

    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = (effective_floor - cms.swap_index().fixing(fixing_date, eval_date, false)?)
                .max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * discount)
        } else {
            let p = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                if effective_floor > 0.0 {
                    let strike = effective_floor.max(1.0e-10);
                    self.optionlet_price_impl(cms, &swap_info, OptionType::Put, strike)?
                } else {
                    0.0
                }
            } else {
                self.optionlet_price_impl(cms, &swap_info, OptionType::Put, effective_floor)?
            };
            Ok(cms.gearing() * p)
        }
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(self.floorlet_price(coupon, effective_floor, eval_date)?
            / (cms.accrual_period() * discount))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl CmsCouponPricer for AnalyticHaganPricer {
    fn swaption_volatility(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
        &self.swaption_vol
    }

    fn with_swaption_volatility(
        &self,
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    ) -> Arc<dyn CmsCouponPricer> {
        Arc::new(Self {
            swaption_vol,
            ..self.clone()
        })
    }

    fn with_mean_reversion(
        &self,
        mean_reversion: Arc<dyn Quote>,
    ) -> Option<Arc<dyn CmsCouponPricer>> {
        Some(Arc::new(Self {
            mean_reversion,
            ..self.clone()
        }))
    }
}

impl MeanRevertingPricer for AnalyticHaganPricer {
    fn mean_reversion(&self) -> Result<Real> {
        self.mean_reversion.value()
    }
}

/// Numeric Hagan CMS-coupon pricer (`QuantLib::NumericHaganPricer`).
#[derive(Clone)]
pub struct NumericHaganPricer {
    swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    model_of_yield_curve: YieldCurveModel,
    mean_reversion: Arc<dyn Quote>,
    lower_limit: Rate,
    #[expect(
        dead_code,
        reason = "upper integration bound retained for API symmetry"
    )]
    upper_limit: Rate,
    precision: Real,
    hard_upper_limit: Real,
}

impl fmt::Debug for NumericHaganPricer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NumericHaganPricer")
            .field("model", &self.model_of_yield_curve)
            .field("precision", &self.precision)
            .finish_non_exhaustive()
    }
}

impl NumericHaganPricer {
    /// Creates a `NumericHaganPricer`.
    pub fn new(
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
        model_of_yield_curve: YieldCurveModel,
        mean_reversion: Arc<dyn Quote>,
        lower_limit: Rate,
        upper_limit: Rate,
        precision: Real,
        hard_upper_limit: Option<Real>,
    ) -> Self {
        Self {
            swaption_vol,
            model_of_yield_curve,
            mean_reversion,
            lower_limit,
            upper_limit,
            precision,
            hard_upper_limit: hard_upper_limit.unwrap_or(QL_MAX_REAL),
        }
    }

    fn optionlet_price_impl(
        &self,
        coupon: &CmsCoupon,
        swap_info: &UnderlyingSwapInfo,
        option_type: OptionType,
        strike: Real,
    ) -> Result<Real> {
        let fixing_date = coupon.fixing_date()?;
        let swap_tenor = coupon.swap_index().tenor();
        let discount = if coupon.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(coupon.date(), false)?
        } else {
            1.0
        };
        let smile = self
            .swaption_vol
            .smile_section(fixing_date, swap_tenor, false)?;
        let g = GFunction::new(
            self.model_of_yield_curve,
            coupon,
            swap_info,
            self.mean_reversion.value()?,
        )?;
        let swap_rate = swap_info.swap_rate()?;
        let gr = g.value(swap_rate)?;
        let integrand = |x: Real| -> Real {
            let opt = market_option_price(
                &*self.swaption_vol,
                &*smile,
                swap_rate,
                x,
                option_type,
                swap_info.annuity,
            )
            .unwrap_or(0.0);
            let g1 = g.first_derivative(x).unwrap_or(0.0);
            let g2 = g.second_derivative(x).unwrap_or(0.0);
            opt * (2.0 * g1 / gr + (x - strike) * g2 / gr)
        };

        let variance = self.swaption_vol.black_variance(
            fixing_date,
            swap_tenor,
            swap_info.swap_rate()?,
            false,
        )?;
        let required_std_devs = 8.0;
        let (a, b) = if option_type == OptionType::Call {
            let upper = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                swap_info.swap_rate()? * (required_std_devs * variance.sqrt()).exp()
            } else {
                swap_info.swap_rate()? + required_std_devs * variance.sqrt()
            };
            (strike, upper)
        } else {
            let lower = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                self.lower_limit
            } else {
                swap_info.swap_rate()? - required_std_devs * variance.sqrt()
            };
            (strike.min(lower), strike)
        };

        let integral_val = if a >= b {
            0.0
        } else if a > 0.0 {
            let mut ub = 2.0 * a;
            while integrand(ub) > self.precision && ub < self.hard_upper_limit {
                ub *= 2.0;
            }
            if b > a {
                ub = ub.min(b);
            }
            ub = a.max(ub.min(self.hard_upper_limit));
            let gk = GaussKronrodNonAdaptive::new(self.precision, 100_000, 1.0)?;
            if ub > 2.0 * a {
                let width = ub - a;
                let vc = |t: Real| -> Real {
                    let temp = width * t * t;
                    integrand(a + t * temp) * 3.0 * temp
                };
                gk.integrate(&vc, 0.0, 1.0)?
            } else {
                gk.integrate(&integrand, a, ub)?
            }
        } else {
            let ub = a.max(b.min(self.hard_upper_limit));
            if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                GaussKronrodAdaptive::new(self.precision, 100_000)?.integrate(&integrand, a, ub)?
            } else {
                GaussKronrodNonAdaptive::new(self.precision, 100_000, 1.0)?
                    .integrate(&integrand, a, ub)?
            }
        };

        let df_dk = g.value(strike)? / gr - 1.0;
        let swaption_price = market_option_price(
            &*self.swaption_vol,
            &*smile,
            swap_info.swap_rate()?,
            strike,
            option_type,
            swap_info.annuity,
        )?;
        Ok(coupon.accrual_period()
            * (discount / swap_info.annuity)
            * ((1.0 + df_dk) * swaption_price + option_type.sign() * integral_val))
    }
}

impl FloatingRateCouponPricer for NumericHaganPricer {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = cms.swap_index().fixing(fixing_date, eval_date, false)?;
            Ok((cms.gearing() * rs + cms.spread()) * (cms.accrual_period() * discount))
        } else {
            let atm_cap = self.optionlet_price_impl(
                cms,
                &swap_info,
                OptionType::Call,
                swap_info.swap_rate()?,
            )?;
            let atm_floor = self.optionlet_price_impl(
                cms,
                &swap_info,
                OptionType::Put,
                swap_info.swap_rate()?,
            )?;
            Ok(cms.gearing()
                * (cms.accrual_period() * discount * swap_info.swap_rate()? + atm_cap - atm_floor)
                + cms.spread() * cms.accrual_period() * discount)
        }
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(self.swaplet_price(coupon, eval_date)? / (cms.accrual_period() * discount))
    }

    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs =
                (cms.swap_index().fixing(fixing_date, eval_date, false)? - effective_cap).max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * discount)
        } else {
            let p = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                if effective_cap < 2.0 {
                    self.optionlet_price_impl(
                        cms,
                        &swap_info,
                        OptionType::Call,
                        effective_cap.max(1.0e-10),
                    )?
                } else {
                    0.0
                }
            } else {
                self.optionlet_price_impl(cms, &swap_info, OptionType::Call, effective_cap)?
            };
            Ok(cms.gearing() * p)
        }
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(
            self.caplet_price(coupon, effective_cap, eval_date)?
                / (cms.accrual_period() * discount),
        )
    }

    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = (effective_floor - cms.swap_index().fixing(fixing_date, eval_date, false)?)
                .max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * discount)
        } else {
            let p = if self.swaption_vol.volatility_type() == VolatilityType::ShiftedLognormal {
                if effective_floor > 0.0 {
                    self.optionlet_price_impl(
                        cms,
                        &swap_info,
                        OptionType::Put,
                        effective_floor.max(1.0e-10),
                    )?
                } else {
                    0.0
                }
            } else {
                self.optionlet_price_impl(cms, &swap_info, OptionType::Put, effective_floor)?
            };
            Ok(cms.gearing() * p)
        }
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let swap_info =
            build_underlying_swap_info(cms.swap_index(), cms.fixing_date()?, eval_date)?;
        let discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        Ok(self.floorlet_price(coupon, effective_floor, eval_date)?
            / (cms.accrual_period() * discount))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl CmsCouponPricer for NumericHaganPricer {
    fn swaption_volatility(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
        &self.swaption_vol
    }

    fn with_swaption_volatility(
        &self,
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    ) -> Arc<dyn CmsCouponPricer> {
        Arc::new(Self {
            swaption_vol,
            ..self.clone()
        })
    }

    fn with_mean_reversion(
        &self,
        mean_reversion: Arc<dyn Quote>,
    ) -> Option<Arc<dyn CmsCouponPricer>> {
        Some(Arc::new(Self {
            mean_reversion,
            ..self.clone()
        }))
    }
}

impl MeanRevertingPricer for NumericHaganPricer {
    fn mean_reversion(&self) -> Result<Real> {
        self.mean_reversion.value()
    }
}

/// Integration bound strategy for [`LinearTsrPricer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum LinearTsrStrategy {
    /// Fixed lower/upper rate bounds.
    #[default]
    RateBound,
    /// Bounds determined by swaption vega ratio relative to ATM.
    VegaRatio,
    /// Bounds determined by undeflated swaption price threshold.
    PriceThreshold,
    /// Bounds determined by Black-Scholes standard deviations.
    BSStdDevs,
}

/// Configuration for [`LinearTsrPricer`] (`QuantLib::LinearTsrPricer::Settings`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct LinearTsrSettings {
    /// Bound selection strategy.
    pub strategy: LinearTsrStrategy,
    /// Target vega ratio (default `0.01`).
    pub vega_ratio: Real,
    /// Target price threshold (default `1.0e-8`).
    pub price_threshold: Real,
    /// Number of standard deviations (default `3.0`).
    pub std_devs: Real,
    /// Lower rate bound (default `0.0001`).
    pub lower_rate_bound: Real,
    /// Upper rate bound (default `2.0`).
    pub upper_rate_bound: Real,
    /// Whether bounds are defaults.
    pub default_bounds: bool,
}

impl Default for LinearTsrSettings {
    fn default() -> Self {
        Self {
            strategy: LinearTsrStrategy::RateBound,
            vega_ratio: 0.01,
            price_threshold: 1.0e-8,
            std_devs: 3.0,
            lower_rate_bound: 0.0001,
            upper_rate_bound: 2.0,
            default_bounds: true,
        }
    }
}

struct AtmSmileWrapper {
    inner: Arc<dyn SmileSection>,
    atm: Real,
}

impl SmileSection for AtmSmileWrapper {
    fn min_strike(&self) -> Rate {
        self.inner.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.inner.max_strike()
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.atm)
    }

    fn exercise_date(&self) -> Option<Date> {
        self.inner.exercise_date()
    }

    fn reference_date(&self) -> Option<Date> {
        self.inner.reference_date()
    }

    fn exercise_time(&self) -> Time {
        self.inner.exercise_time()
    }

    fn day_counter(&self) -> &DayCounter {
        self.inner.day_counter()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.inner.volatility_type()
    }

    fn shift(&self) -> Rate {
        self.inner.shift()
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Real> {
        self.inner.volatility_impl(strike)
    }
}

/// Linear Terminal Swap Rate (TSR) CMS-coupon pricer (`QuantLib::LinearTsrPricer`).
#[derive(Clone)]
pub struct LinearTsrPricer {
    swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    mean_reversion: Arc<dyn Quote>,
    coupon_discount_curve: Option<Arc<dyn YieldTermStructure>>,
    settings: LinearTsrSettings,
    integrator: Arc<dyn Integrator + Send + Sync>,
}

impl fmt::Debug for LinearTsrPricer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("LinearTsrPricer")
            .field("settings", &self.settings)
            .finish_non_exhaustive()
    }
}

impl LinearTsrPricer {
    /// Creates a `LinearTsrPricer`.
    pub fn new(
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
        mean_reversion: Arc<dyn Quote>,
        coupon_discount_curve: Option<Arc<dyn YieldTermStructure>>,
        settings: LinearTsrSettings,
        integrator: Option<Arc<dyn Integrator + Send + Sync>>,
    ) -> Result<Self> {
        let integ: Arc<dyn Integrator + Send + Sync> = match integrator {
            Some(i) => i,
            None => Arc::new(GaussKronrodNonAdaptive::new(1.0e-10, 5000, 1.0e-10)?),
        };
        Ok(Self {
            swaption_vol,
            mean_reversion,
            coupon_discount_curve,
            settings,
            integrator: integ,
        })
    }

    fn gsr_g(&self, fixing_date: Date, d: Date, mr: Real) -> Time {
        let yf = self
            .swaption_vol
            .day_counter()
            .year_fraction(fixing_date, d);
        if mr.abs() < 1.0e-4 {
            yf
        } else {
            (1.0 - (-mr * yf).exp()) / mr
        }
    }

    fn prepare_context(
        &self,
        cms: &CmsCoupon,
        eval_date: Date,
    ) -> Result<(UnderlyingSwapInfo, Real, Real, Real, Real, Real)> {
        let fixing_date = cms.fixing_date()?;
        let swap_info = build_underlying_swap_info(cms.swap_index(), fixing_date, eval_date)?;
        let coupon_curve_discount = if let Some(ref cdc) = self.coupon_discount_curve {
            if cms.date() > cdc.reference_date() {
                cdc.discount(cms.date(), false)?
            } else {
                1.0
            }
        } else {
            1.0
        };
        let disc_payment_discount = if cms.date() > swap_info.rate_curve.reference_date() {
            swap_info.rate_curve.discount(cms.date(), false)?
        } else {
            1.0
        };
        let coupon_discount_ratio = coupon_curve_discount / disc_payment_discount;
        if fixing_date <= eval_date {
            // the rate is known, so there is no linear model to set up
            return Ok((
                swap_info,
                disc_payment_discount,
                coupon_discount_ratio,
                0.0,
                0.0,
                coupon_discount_ratio,
            ));
        }
        let mr = self.mean_reversion.value()?;
        let mut gx = 0.0;
        let mut gy = 0.0;
        for (&yf, &pd) in swap_info
            .accruals
            .iter()
            .zip(swap_info.payment_dates.iter())
        {
            let pv = yf * swap_info.rate_curve.discount(pd, false)?;
            gx += pv * self.gsr_g(fixing_date, pd, mr);
            gy += pv;
        }
        let gamma = gx / gy;
        let lastd = *swap_info
            .payment_dates
            .last()
            .ok_or_else(|| QlError::InvalidOperation("empty swap schedule".into()))?;
        let disc_pay = swap_info.rate_curve.discount(cms.date(), false)?;
        let disc_last = swap_info.rate_curve.discount(lastd, false)?;
        let g_pay = self.gsr_g(fixing_date, cms.date(), mr);
        let g_last = self.gsr_g(fixing_date, lastd, mr);
        let a =
            disc_pay * (gamma - g_pay) / (disc_last * g_last + swap_info.swap_rate()? * gy * gamma);
        let b = disc_pay / gy - a * swap_info.swap_rate()?;
        let _ = eval_date;
        Ok((
            swap_info,
            disc_payment_discount,
            coupon_discount_ratio,
            a,
            b,
            coupon_discount_ratio,
        ))
    }

    #[expect(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        reason = "mirrors QuantLib LinearTsrPricer::optionletPrice"
    )]
    fn optionlet_price_impl(
        &self,
        cms: &CmsCoupon,
        swap_info: &UnderlyingSwapInfo,
        coupon_discount_ratio: Real,
        a: Real,
        b: Real,
        option_type: OptionType,
        strike: Real,
    ) -> Result<Real> {
        let fixing_date = cms.fixing_date()?;
        let swap_tenor = cms.swap_index().tenor();
        let section_tmp = self
            .swaption_vol
            .smile_section(fixing_date, swap_tenor, false)?;
        let mut adj_lower = self.settings.lower_rate_bound;
        let mut adj_upper = self.settings.upper_rate_bound;
        if section_tmp.volatility_type() == VolatilityType::Normal {
            if self.settings.default_bounds {
                adj_lower = adj_lower.min(-adj_upper);
            }
        } else {
            adj_lower -= section_tmp.shift();
            adj_upper -= section_tmp.shift();
        }
        let smile: Arc<dyn SmileSection> = if section_tmp.atm_level().is_none() {
            Arc::new(AtmSmileWrapper {
                inner: section_tmp,
                atm: swap_info.swap_rate()?,
            })
        } else {
            section_tmp
        };

        if (option_type == OptionType::Call && strike >= adj_upper)
            || (option_type == OptionType::Put && strike <= adj_lower)
        {
            return Ok(0.0);
        }

        let (mut lower, mut upper) = (strike, strike);
        match self.settings.strategy {
            LinearTsrStrategy::RateBound => match option_type {
                OptionType::Call => upper = adj_upper,
                OptionType::Put => lower = adj_lower,
            },
            LinearTsrStrategy::VegaRatio => {
                let target_vega =
                    smile.vega(swap_info.swap_rate()?, 1.0)? * self.settings.vega_ratio;
                let (lo, hi, min_b, max_b, mut k) = if option_type == OptionType::Call {
                    let bnd = smile.max_strike().min(adj_upper);
                    (swap_info.swap_rate()?, bnd, strike, bnd, bnd)
                } else {
                    let bnd = smile.min_strike().max(adj_lower);
                    (bnd, swap_info.swap_rate()?, bnd, strike, bnd)
                };
                let solver = Brent::new();
                if let Ok(sol) = solver.solve_with_bracket(
                    |s| smile.vega(s, 1.0).unwrap_or(0.0) - target_vega,
                    1.0e-5,
                    f64::midpoint(lo, hi),
                    lo,
                    hi,
                ) {
                    k = sol;
                }
                let bound = k.clamp(min_b, max_b);
                match option_type {
                    OptionType::Call => upper = bound.min(adj_upper),
                    OptionType::Put => lower = bound.max(adj_lower),
                }
            }
            LinearTsrStrategy::PriceThreshold => {
                let (lo, hi, min_b, max_b, mut k) = if option_type == OptionType::Call {
                    let bnd = smile.max_strike().min(adj_upper);
                    (swap_info.swap_rate()?, bnd, strike, bnd, bnd)
                } else {
                    let bnd = smile.min_strike().max(adj_lower);
                    (bnd, swap_info.swap_rate()?, bnd, strike, bnd)
                };
                let solver = Brent::new();
                if let Ok(sol) = solver.solve_with_bracket(
                    |s| {
                        smile.option_price(s, option_type, 1.0).unwrap_or(0.0)
                            - self.settings.price_threshold
                    },
                    1.0e-5,
                    swap_info.swap_rate()?,
                    lo,
                    hi,
                ) {
                    k = sol;
                }
                let bound = k.clamp(min_b, max_b);
                match option_type {
                    OptionType::Call => upper = bound.min(adj_upper),
                    OptionType::Put => lower = bound.max(adj_lower),
                }
            }
            LinearTsrStrategy::BSStdDevs => {
                let atm = smile.atm_level().unwrap_or(swap_info.swap_rate()?);
                let atm_vol = smile.volatility(atm)?;
                let shift = smile.shift();
                let t_exp = smile.exercise_time();
                let (lower_tmp, upper_tmp) = if smile.volatility_type()
                    == VolatilityType::ShiftedLognormal
                {
                    (
                        (atm + shift)
                            * (-self.settings.std_devs * atm_vol - 0.5 * atm_vol * atm_vol * t_exp)
                                .exp()
                            - shift,
                        (atm + shift)
                            * (self.settings.std_devs * atm_vol - 0.5 * atm_vol * atm_vol * t_exp)
                                .exp()
                            - shift,
                    )
                } else {
                    let tmp = self.settings.std_devs * atm_vol * t_exp.sqrt();
                    (atm - tmp, atm + tmp)
                };
                upper = (upper_tmp - shift).min(adj_upper);
                lower = (lower_tmp - shift).max(adj_lower);
            }
        }

        let swap_rate = swap_info.swap_rate()?;
        let integrand = |k: Real| -> Real {
            let opt_t = if k < swap_rate {
                OptionType::Put
            } else {
                OptionType::Call
            };
            2.0 * a * smile.option_price(k, opt_t, 1.0).unwrap_or(0.0)
        };

        let mut result = 0.0;
        if upper > lower {
            let tmp_bound = upper.min(swap_info.swap_rate()?);
            if tmp_bound > lower {
                result += self.integrator.integrate(&integrand, lower, tmp_bound)?;
            }
            let tmp_bound2 = lower.max(swap_info.swap_rate()?);
            if upper > tmp_bound2 {
                result += self.integrator.integrate(&integrand, tmp_bound2, upper)?;
            }
            result *= option_type.sign();
        }

        let s1 = (option_type.sign() * (swap_info.swap_rate()? - strike)).max(0.0)
            * (a * swap_info.swap_rate()? + b);
        let opt_t_k = if strike < swap_info.swap_rate()? {
            OptionType::Put
        } else {
            OptionType::Call
        };
        let s2 = (a * strike + b) * smile.option_price(strike, opt_t_k, 1.0)?;
        result += s1 + s2;

        Ok(swap_info.annuity * result * coupon_discount_ratio * cms.accrual_period())
    }
}

impl FloatingRateCouponPricer for LinearTsrPricer {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (swap_info, disc_pay, ratio, a, b, _) = self.prepare_context(cms, eval_date)?;
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = cms.swap_index().fixing(fixing_date, eval_date, false)?;
            Ok((cms.gearing() * rs + cms.spread()) * (cms.accrual_period() * disc_pay * ratio))
        } else {
            let atm_cap = self.optionlet_price_impl(
                cms,
                &swap_info,
                ratio,
                a,
                b,
                OptionType::Call,
                swap_info.swap_rate()?,
            )?;
            let atm_floor = self.optionlet_price_impl(
                cms,
                &swap_info,
                ratio,
                a,
                b,
                OptionType::Put,
                swap_info.swap_rate()?,
            )?;
            let spread_leg_val = cms.spread() * cms.accrual_period() * disc_pay * ratio;
            Ok(cms.gearing()
                * (cms.accrual_period() * disc_pay * swap_info.swap_rate()? * ratio + atm_cap
                    - atm_floor)
                + spread_leg_val)
        }
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (_, disc_pay, ratio, _, _, _) = self.prepare_context(cms, eval_date)?;
        Ok(self.swaplet_price(coupon, eval_date)? / (cms.accrual_period() * disc_pay * ratio))
    }

    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (swap_info, disc_pay, ratio, a, b, _) = self.prepare_context(cms, eval_date)?;
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs =
                (cms.swap_index().fixing(fixing_date, eval_date, false)? - effective_cap).max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * disc_pay * ratio)
        } else {
            let p = self.optionlet_price_impl(
                cms,
                &swap_info,
                ratio,
                a,
                b,
                OptionType::Call,
                effective_cap,
            )?;
            Ok(cms.gearing() * p)
        }
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (_, disc_pay, ratio, _, _, _) = self.prepare_context(cms, eval_date)?;
        Ok(self.caplet_price(coupon, effective_cap, eval_date)?
            / (cms.accrual_period() * disc_pay * ratio))
    }

    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (swap_info, disc_pay, ratio, a, b, _) = self.prepare_context(cms, eval_date)?;
        let fixing_date = cms.fixing_date()?;
        if fixing_date <= eval_date {
            let rs = (effective_floor - cms.swap_index().fixing(fixing_date, eval_date, false)?)
                .max(0.0);
            Ok(cms.gearing() * rs * cms.accrual_period() * disc_pay * ratio)
        } else {
            let p = self.optionlet_price_impl(
                cms,
                &swap_info,
                ratio,
                a,
                b,
                OptionType::Put,
                effective_floor,
            )?;
            Ok(cms.gearing() * p)
        }
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let cms = coupon
            .as_any()
            .downcast_ref::<CmsCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CMS coupon needed".into()))?;
        let (_, disc_pay, ratio, _, _, _) = self.prepare_context(cms, eval_date)?;
        Ok(self.floorlet_price(coupon, effective_floor, eval_date)?
            / (cms.accrual_period() * disc_pay * ratio))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl CmsCouponPricer for LinearTsrPricer {
    fn swaption_volatility(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
        &self.swaption_vol
    }

    fn with_swaption_volatility(
        &self,
        swaption_vol: Arc<dyn SwaptionVolatilityStructure>,
    ) -> Arc<dyn CmsCouponPricer> {
        Arc::new(Self {
            swaption_vol,
            ..self.clone()
        })
    }

    fn with_mean_reversion(
        &self,
        mean_reversion: Arc<dyn Quote>,
    ) -> Option<Arc<dyn CmsCouponPricer>> {
        Some(Arc::new(Self {
            mean_reversion,
            ..self.clone()
        }))
    }
}

impl MeanRevertingPricer for LinearTsrPricer {
    fn mean_reversion(&self) -> Result<Real> {
        self.mean_reversion.value()
    }
}
