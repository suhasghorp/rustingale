//! Range-accrual floating-rate coupons, BGM pricer, and leg builder matching
//! `ql/cashflows/rangeaccrual.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{schedule_ref_dates, vec_get};
use crate::coupon::Coupon;
use crate::fixed_rate_coupon::FixedRateCoupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer,
};
use rustingale_core::{
    Integer, Natural, OptionType, QlError, Rate, Real, Result, Spread, Time, ql_require,
};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_termstructures::{SmileSection, YieldTermStructure, black_formula};
use rustingale_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, Period, Schedule, TimeUnit,
};
use std::any::Any;
use std::sync::Arc;

/// Range-accrual floating-rate coupon (`QuantLib::RangeAccrualFloatersCoupon`).
pub struct RangeAccrualFloatersCoupon {
    data: FloatingCouponData,
    ibor_index: Arc<IborIndex>,
    start_time: Time,
    end_time: Time,
    observation_schedule: Schedule,
    observation_dates: Vec<Date>,
    observation_times: Vec<Time>,
    observations_no: usize,
    lower_trigger: Real,
    upper_trigger: Real,
}

impl std::fmt::Debug for RangeAccrualFloatersCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeAccrualFloatersCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("lower_trigger", &self.lower_trigger)
            .field("upper_trigger", &self.upper_trigger)
            .field("observations_no", &self.observations_no)
            .finish_non_exhaustive()
    }
}

impl RangeAccrualFloatersCoupon {
    /// Creates a `RangeAccrualFloatersCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        index: Arc<IborIndex>,
        start_date: Date,
        end_date: Date,
        fixing_days: Natural,
        day_counter: DayCounter,
        gearing: Real,
        spread: Rate,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        observation_schedule: Schedule,
        lower_trigger: Real,
        upper_trigger: Real,
    ) -> Result<Self> {
        ql_require!(lower_trigger < upper_trigger, "lowerTrigger_>=upperTrigger");
        ql_require!(
            observation_schedule.start_date()? == start_date,
            "incompatible start date"
        );
        ql_require!(
            observation_schedule.end_date()? == end_date,
            "incompatible end date"
        );

        let all_dates = observation_schedule.dates();
        let observation_dates = if all_dates.len() > 2 {
            all_dates[1..all_dates.len() - 1].to_vec()
        } else {
            Vec::new()
        };
        let observations_no = observation_dates.len();

        let rate_curve = index
            .forwarding_term_structure()
            .ok_or_else(|| QlError::MissingData("null forwarding curve on IborIndex".into()))?;
        let reference_date = rate_curve.reference_date();
        let start_time = day_counter.year_fraction(reference_date, start_date);
        let end_time = day_counter.year_fraction(reference_date, end_date);
        let observation_times = observation_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();

        let index_trait: Arc<dyn InterestRateIndex> = index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            Some(fixing_days),
            index_trait,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            Some(day_counter),
            false,
            None,
            BusinessDayConvention::Preceding,
        )?;

        Ok(Self {
            data,
            ibor_index: index,
            start_time,
            end_time,
            observation_schedule,
            observation_dates,
            observation_times,
            observations_no,
            lower_trigger,
            upper_trigger,
        })
    }

    /// Returns the coupon start time from the forwarding curve's reference date.
    #[inline]
    pub const fn start_time(&self) -> Time {
        self.start_time
    }

    /// Returns the coupon end time from the forwarding curve's reference date.
    #[inline]
    pub const fn end_time(&self) -> Time {
        self.end_time
    }

    /// Returns the lower accrual trigger.
    #[inline]
    pub const fn lower_trigger(&self) -> Real {
        self.lower_trigger
    }

    /// Returns the upper accrual trigger.
    #[inline]
    pub const fn upper_trigger(&self) -> Real {
        self.upper_trigger
    }

    /// Returns the number of interior observation dates.
    #[inline]
    pub const fn observations_no(&self) -> usize {
        self.observations_no
    }

    /// Returns the interior observation dates.
    #[inline]
    pub fn observation_dates(&self) -> &[Date] {
        &self.observation_dates
    }

    /// Returns the interior observation times.
    #[inline]
    pub fn observation_times(&self) -> &[Time] {
        &self.observation_times
    }

    /// Returns the full observation schedule.
    #[inline]
    pub const fn observation_schedule(&self) -> &Schedule {
        &self.observation_schedule
    }

    /// Returns the underlying [`IborIndex`].
    #[inline]
    pub fn ibor_index(&self) -> &Arc<IborIndex> {
        &self.ibor_index
    }

    /// Returns the discounted value without optionality.
    pub fn price_without_optionality(
        &self,
        discounting_curve: &dyn YieldTermStructure,
        eval_date: Date,
    ) -> Result<Real> {
        Ok(self.accrual_period()
            * (self.gearing() * self.index_fixing(eval_date)? + self.spread())
            * self.nominal()
            * discounting_curve.discount(self.date(), false)?)
    }
}

impl CashFlow for RangeAccrualFloatersCoupon {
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

impl Coupon for RangeAccrualFloatersCoupon {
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

impl FloatingRateCoupon for RangeAccrualFloatersCoupon {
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
        false
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.data.fixing_convention
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            ql_require!(
                p.as_any().is::<RangeAccrualPricerByBgm>(),
                "pricer not compatible with range-accrual coupon"
            );
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Range-accrual BGM pricer (`QuantLib::RangeAccrualPricerByBgm`).
#[derive(Clone)]
pub struct RangeAccrualPricerByBgm {
    correlation: Real,
    smiles_on_expiry: Arc<dyn SmileSection>,
    smiles_on_payment: Arc<dyn SmileSection>,
    with_smile: bool,
    by_call_spread: bool,
    eps: Real,
}

impl std::fmt::Debug for RangeAccrualPricerByBgm {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeAccrualPricerByBgm")
            .field("correlation", &self.correlation)
            .field("with_smile", &self.with_smile)
            .field("by_call_spread", &self.by_call_spread)
            .finish_non_exhaustive()
    }
}

struct RangeAccrualContext<'a> {
    coupon: &'a RangeAccrualFloatersCoupon,
    accrual_factor: Time,
    discount: Real,
    initial_values: Vec<Real>,
}

impl RangeAccrualPricerByBgm {
    /// Creates a `RangeAccrualPricerByBgm`.
    pub fn new(
        correlation: Real,
        smiles_on_expiry: Arc<dyn SmileSection>,
        smiles_on_payment: Arc<dyn SmileSection>,
        with_smile: bool,
        by_call_spread: bool,
    ) -> Self {
        Self {
            correlation,
            smiles_on_expiry,
            smiles_on_payment,
            with_smile,
            by_call_spread,
            eps: 1.0e-8,
        }
    }

    #[expect(clippy::unused_self, reason = "helper scoped to pricer")]
    fn build_context<'a>(
        &self,
        coupon: &'a RangeAccrualFloatersCoupon,
        eval_date: Date,
    ) -> Result<RangeAccrualContext<'a>> {
        let index = coupon.ibor_index();
        let rate_curve = index
            .forwarding_term_structure()
            .ok_or_else(|| QlError::MissingData("null forwarding curve on IborIndex".into()))?;
        let discount = rate_curve.discount(coupon.date(), false)?;
        let accrual_factor = coupon.accrual_period();
        let obs_dates = coupon.observation_schedule().dates();
        ql_require!(
            obs_dates.len() == coupon.observations_no() + 2,
            "incompatible size of initialValues vector"
        );
        let cal = index.fixing_calendar();
        let mut initial_values = Vec::with_capacity(obs_dates.len());
        for &d in obs_dates {
            let f_date = cal.advance(
                d,
                -(coupon.fixing_days() as Integer),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            initial_values.push(index.fixing(f_date, eval_date, false)?);
        }
        Ok(RangeAccrualContext {
            coupon,
            accrual_factor,
            discount,
            initial_values,
        })
    }

    #[expect(clippy::unused_self, reason = "helper scoped to pricer")]
    fn lambda(
        &self,
        ctx: &RangeAccrualContext<'_>,
        u: Real,
        lambda_s: Real,
        lambda_t: Real,
    ) -> Real {
        let p = (u - ctx.coupon.start_time()) / ctx.accrual_factor;
        let q = (ctx.coupon.end_time() - u) / ctx.accrual_factor;
        if ctx.coupon.start_time() > 0.0 {
            q * lambda_s + p * lambda_t
        } else {
            lambda_t
        }
    }

    #[expect(clippy::unused_self, reason = "helper scoped to pricer")]
    fn lambdas_over_period(
        &self,
        ctx: &RangeAccrualContext<'_>,
        u: Real,
        lambda_s: Real,
        lambda_t: Real,
    ) -> (Real, Real) {
        let p = (u - ctx.coupon.start_time()) / ctx.accrual_factor;
        let q = (ctx.coupon.end_time() - u) / ctx.accrual_factor;
        (q * lambda_s + p * lambda_t, lambda_t)
    }

    fn drifts_over_period(
        &self,
        ctx: &RangeAccrualContext<'_>,
        u: Real,
        lambda_s: Real,
        lambda_t: Real,
    ) -> (Real, Real) {
        let af = ctx.accrual_factor;
        let p = (u - ctx.coupon.start_time()) / af;
        let q = (ctx.coupon.end_time() - u) / af;
        let l0t = *ctx.initial_values.last().unwrap_or(&0.0);
        let lam = self.lambda(ctx, u, lambda_s, lambda_t);
        let drift_before = p * af * l0t / (1.0 + l0t * af)
            * (p * lambda_t * lambda_t + q * lambda_s * lambda_t * self.correlation)
            + q * lambda_s * lambda_s
            + p * lambda_s * lambda_t * self.correlation
            - 0.5 * lam * lam;
        let drift_after = (p * af * l0t / (1.0 + l0t * af) - 0.5) * lambda_t * lambda_t;
        (drift_before, drift_after)
    }

    fn digital_price_without_smile(
        &self,
        ctx: &RangeAccrualContext<'_>,
        strike: Real,
        initial_value: Real,
        expiry: Real,
        deflator: Real,
    ) -> Result<Real> {
        let lambda_s = self.smiles_on_expiry.volatility(strike)?;
        let lambda_t = self.smiles_on_payment.volatility(strike)?;
        let (l0, l1) = self.lambdas_over_period(ctx, expiry, lambda_s, lambda_t);
        let st = ctx.coupon.start_time();
        let variance = st * l0 * l0 + (expiry - st) * l1 * l1;

        let lambda_s_atm = self.smiles_on_expiry.volatility(initial_value)?;
        let lambda_t_atm = self.smiles_on_payment.volatility(initial_value)?;
        let (m0, m1) = self.drifts_over_period(ctx, expiry, lambda_s_atm, lambda_t_atm);
        let adjustment = st * m0 + (expiry - st) * m1;

        let d2 = ((initial_value / strike).ln() + adjustment - 0.5 * variance) / variance.sqrt();
        let result = deflator * CumulativeNormalDistribution::standard().value(d2);
        ql_require!(
            result > 0.0,
            "RangeAccrualPricerByBgm::digitalPriceWithoutSmile: result <= 0"
        );
        ql_require!(
            result / deflator <= 1.0,
            "RangeAccrualPricerByBgm::digitalPriceWithoutSmile: result/deflator > 1"
        );
        Ok(result)
    }

    fn smile_correction(
        &self,
        ctx: &RangeAccrualContext<'_>,
        strike: Real,
        forward: Real,
        expiry: Real,
        deflator: Real,
    ) -> Result<Real> {
        let prev_k = strike - self.eps / 2.0;
        let next_k = strike + self.eps / 2.0;
        let der_smile_s = (self.smiles_on_expiry.volatility(next_k)?
            - self.smiles_on_expiry.volatility(prev_k)?)
            / self.eps;
        let der_smile_t = (self.smiles_on_payment.volatility(next_k)?
            - self.smiles_on_payment.volatility(prev_k)?)
            / self.eps;
        let st = ctx.coupon.start_time();
        let der_lam_s = if st > 0.0 {
            (ctx.coupon.end_time() - expiry) / ctx.accrual_factor
        } else {
            0.0
        };
        let der_lam_t = if st > 0.0 {
            (expiry - st) / ctx.accrual_factor
        } else {
            0.0
        };
        let der_lam_dk = der_lam_s * der_smile_s + der_lam_t * der_smile_t;

        let lambda_s = self.smiles_on_expiry.volatility(strike)?;
        let lambda_t = self.smiles_on_payment.volatility(strike)?;
        let (l0, l1) = self.lambdas_over_period(ctx, expiry, lambda_s, lambda_t);
        let lambda_s_atm = self.smiles_on_expiry.volatility(forward)?;
        let lambda_t_atm = self.smiles_on_payment.volatility(forward)?;
        let (m0, m1) = self.drifts_over_period(ctx, expiry, lambda_s_atm, lambda_t_atm);

        let t0 = st.max(0.0);
        let t1 = (expiry - st).min(expiry);
        let variance = t0 * l0 * l0 + t1 * l1 * l1;
        let fwd_adj = (t0 * m0 + t1 * m1).exp();
        let fwd_adjusted = forward * fwd_adj;
        let d1 = ((fwd_adjusted / strike).ln() + 0.5 * variance) / variance.sqrt();
        let sqrt_t_exp = (t0 * l0 + t1 * l1) / variance.sqrt();
        let psi = NormalDistribution::standard();
        let result = -fwd_adjusted * psi.value(d1) * sqrt_t_exp * der_lam_dk * deflator;
        ql_require!(
            (result / deflator).abs() <= 1.0 + self.eps.powf(0.2),
            "RangeAccrualPricerByBgm::smileCorrection: abs(result/deflator) > 1"
        );
        Ok(result)
    }

    fn digital_price_with_smile(
        &self,
        ctx: &RangeAccrualContext<'_>,
        strike: Real,
        initial_value: Real,
        expiry: Real,
        deflator: Real,
    ) -> Result<Real> {
        let result = if self.by_call_spread {
            let st = ctx.coupon.start_time();
            let t0 = st.max(0.0);
            let t1 = (expiry - st).min(expiry);
            let lambda_s_atm = self.smiles_on_expiry.volatility(initial_value)?;
            let lambda_t_atm = self.smiles_on_payment.volatility(initial_value)?;
            let (m0, m1) = self.drifts_over_period(ctx, expiry, lambda_s_atm, lambda_t_atm);
            let adj = (t0 * m0 + t1 * m1).exp();
            let prev_k = strike - self.eps / 2.0;
            let (pl0, pl1) = self.lambdas_over_period(
                ctx,
                expiry,
                self.smiles_on_expiry.volatility(prev_k)?,
                self.smiles_on_payment.volatility(prev_k)?,
            );
            let prev_var = t0 * pl0 * pl0 + t1 * pl1 * pl1;
            let next_k = strike + self.eps / 2.0;
            let (nl0, nl1) = self.lambdas_over_period(
                ctx,
                expiry,
                self.smiles_on_expiry.volatility(next_k)?,
                self.smiles_on_payment.volatility(next_k)?,
            );
            let next_var = t0 * nl0 * nl0 + t1 * nl1 * nl1;
            let fwd = initial_value * adj;
            let next_call = black_formula(
                OptionType::Call,
                next_k,
                fwd,
                next_var.sqrt(),
                deflator,
                0.0,
            )?;
            let prev_call = black_formula(
                OptionType::Call,
                prev_k,
                fwd,
                prev_var.sqrt(),
                deflator,
                0.0,
            )?;
            ql_require!(
                next_call < prev_call,
                "RangeAccrualPricerByBgm::callSpreadPrice: nextCall > previousCall"
            );
            (prev_call - next_call) / (next_k - prev_k)
        } else {
            self.digital_price_without_smile(ctx, strike, initial_value, expiry, deflator)?
                + self.smile_correction(ctx, strike, initial_value, expiry, deflator)?
        };
        ql_require!(
            result > -self.eps.sqrt(),
            "RangeAccrualPricerByBgm::digitalPriceWithSmile: result < 0"
        );
        ql_require!(
            result / deflator <= 1.0 + self.eps.powf(0.2),
            "RangeAccrualPricerByBgm::digitalPriceWithSmile: result/deflator > 1"
        );
        Ok(result)
    }

    fn digital_price(
        &self,
        ctx: &RangeAccrualContext<'_>,
        strike: Real,
        initial_value: Real,
        expiry: Real,
        deflator: Real,
    ) -> Result<Real> {
        if strike > self.eps / 2.0 {
            if self.with_smile {
                self.digital_price_with_smile(ctx, strike, initial_value, expiry, deflator)
            } else {
                self.digital_price_without_smile(ctx, strike, initial_value, expiry, deflator)
            }
        } else {
            Ok(deflator)
        }
    }

    fn digital_range_price(
        &self,
        ctx: &RangeAccrualContext<'_>,
        lower_trigger: Real,
        upper_trigger: Real,
        initial_value: Real,
        expiry: Real,
        deflator: Real,
    ) -> Result<Real> {
        let lower_price =
            self.digital_price(ctx, lower_trigger, initial_value, expiry, deflator)?;
        let upper_price =
            self.digital_price(ctx, upper_trigger, initial_value, expiry, deflator)?;
        let result = lower_price - upper_price;
        ql_require!(
            result >= 0.0,
            "RangeAccrualPricerByBgm::digitalRangePrice: upperPrice > lowerPrice"
        );
        Ok(result)
    }
}

impl FloatingRateCouponPricer for RangeAccrualPricerByBgm {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        let ra = coupon
            .as_any()
            .downcast_ref::<RangeAccrualFloatersCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("range-accrual coupon required".into()))?;
        let ctx = self.build_context(ra, eval_date)?;
        let deflator = ctx.discount * ctx.initial_values[0];
        let mut result = 0.0;
        let obs_no = ra.observations_no();
        ql_require!(
            obs_no > 0,
            "no interior observations in RangeAccrualFloatersCoupon"
        );
        for i in 0..obs_no {
            result += self.digital_range_price(
                &ctx,
                ra.lower_trigger(),
                ra.upper_trigger(),
                ctx.initial_values[i + 1],
                ra.observation_times()[i],
                deflator,
            )?;
        }
        let spread_leg_val = ra.spread() * ctx.accrual_factor * ctx.discount;
        Ok(
            ra.gearing() * (result * ctx.accrual_factor / Real::from(obs_no as u32))
                + spread_leg_val,
        )
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let ra = coupon
            .as_any()
            .downcast_ref::<RangeAccrualFloatersCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("range-accrual coupon required".into()))?;
        let index = ra.ibor_index();
        let rate_curve = index
            .forwarding_term_structure()
            .ok_or_else(|| QlError::MissingData("null forwarding curve on IborIndex".into()))?;
        let discount = rate_curve.discount(ra.date(), false)?;
        Ok(self.swaplet_price(coupon, eval_date)? / (ra.accrual_period() * discount))
    }

    fn caplet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "RangeAccrualPricer::capletPrice not implemented".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "RangeAccrualPricer::capletRate not implemented".into(),
        ))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "RangeAccrualPricer::floorletPrice not implemented".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn FloatingRateCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "RangeAccrualPricer::floorletRate not implemented".into(),
        ))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builder for a sequence of [`RangeAccrualFloatersCoupon`]s (`QuantLib::RangeAccrualLeg`).
#[derive(Clone)]
pub struct RangeAccrualLeg {
    schedule: Schedule,
    index: Arc<IborIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Natural>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    lower_triggers: Vec<Rate>,
    upper_triggers: Vec<Rate>,
    observation_tenor: Option<Period>,
    observation_convention: BusinessDayConvention,
}

impl std::fmt::Debug for RangeAccrualLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RangeAccrualLeg")
            .field("index", &self.index.name())
            .finish_non_exhaustive()
    }
}

impl RangeAccrualLeg {
    /// Creates a `RangeAccrualLeg` builder.
    pub fn new(schedule: Schedule, index: Arc<IborIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            lower_triggers: Vec::new(),
            upper_triggers: Vec::new(),
            observation_tenor: None,
            observation_convention: BusinessDayConvention::ModifiedFollowing,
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
        self.fixing_days = vec![fixing_days];
        self
    }

    /// Sets per-period fixing days.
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

    /// Sets a uniform lower trigger.
    #[must_use]
    pub fn with_lower_trigger(mut self, trigger: Rate) -> Self {
        self.lower_triggers = vec![trigger];
        self
    }

    /// Sets per-period lower triggers.
    #[must_use]
    pub fn with_lower_triggers(mut self, triggers: Vec<Rate>) -> Self {
        self.lower_triggers = triggers;
        self
    }

    /// Sets a uniform upper trigger.
    #[must_use]
    pub fn with_upper_trigger(mut self, trigger: Rate) -> Self {
        self.upper_triggers = vec![trigger];
        self
    }

    /// Sets per-period upper triggers.
    #[must_use]
    pub fn with_upper_triggers(mut self, triggers: Vec<Rate>) -> Self {
        self.upper_triggers = triggers;
        self
    }

    /// Sets the observation tenor.
    #[must_use]
    pub const fn with_observation_tenor(mut self, tenor: Period) -> Self {
        self.observation_tenor = Some(tenor);
        self
    }

    /// Sets the observation business-day convention.
    #[must_use]
    pub const fn with_observation_convention(mut self, conv: BusinessDayConvention) -> Self {
        self.observation_convention = conv;
        self
    }

    /// Builds the range-accrual [`Leg`].
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib RangeAccrualLeg::operator Leg"
    )]
    pub fn build(self) -> Result<Leg> {
        ql_require!(!self.notionals.is_empty(), "no notional given");
        ql_require!(self.schedule.len() >= 2, "schedule has fewer than 2 dates");
        let n = self.schedule.len() - 1;
        ql_require!(
            self.notionals.len() <= n,
            "too many nominals ({}), only {n} required",
            self.notionals.len()
        );
        ql_require!(
            self.fixing_days.len() <= n,
            "too many fixingDays ({}), only {n} required",
            self.fixing_days.len()
        );
        ql_require!(
            self.gearings.len() <= n,
            "too many gearings ({}), only {n} required",
            self.gearings.len()
        );
        ql_require!(
            self.spreads.len() <= n,
            "too many spreads ({}), only {n} required",
            self.spreads.len()
        );
        ql_require!(
            self.lower_triggers.len() <= n,
            "too many lowerTriggers ({}), only {n} required",
            self.lower_triggers.len()
        );
        ql_require!(
            self.upper_triggers.len() <= n,
            "too many upperTriggers ({}), only {n} required",
            self.upper_triggers.len()
        );
        let obs_tenor = self
            .observation_tenor
            .ok_or_else(|| QlError::MissingData("observation tenor not set".into()))?;
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());

        let calendar = self.schedule.calendar();
        let mut leg: Leg = Vec::with_capacity(n);
        for i in 0..n {
            let start = self.schedule.date(i)?;
            let end = self.schedule.date(i + 1)?;
            let payment_date = calendar.adjust(end, self.payment_adjustment);
            let (ref_start, ref_end) = schedule_ref_dates(&self.schedule, i, n, start, end)?;
            let gearing = vec_get(&self.gearings, i, 1.0);
            let nominal = vec_get(&self.notionals, i, self.notionals[0]);
            if gearing == 0.0 {
                leg.push(Arc::new(FixedRateCoupon::new(
                    payment_date,
                    nominal,
                    vec_get(&self.spreads, i, 0.0),
                    pay_dc.clone(),
                    start,
                    end,
                    Some(ref_start),
                    Some(ref_end),
                    None,
                )?) as Arc<dyn CashFlow>);
            } else {
                let obs_schedule = Schedule::new(
                    start,
                    end,
                    obs_tenor,
                    calendar.clone(),
                    self.observation_convention,
                    self.observation_convention,
                    DateGenerationRule::Forward,
                    false,
                    None,
                    None,
                )?;
                let lower = *self
                    .lower_triggers
                    .get(i)
                    .or_else(|| self.lower_triggers.last())
                    .ok_or_else(|| QlError::MissingData("lower trigger not set".into()))?;
                let upper = *self
                    .upper_triggers
                    .get(i)
                    .or_else(|| self.upper_triggers.last())
                    .ok_or_else(|| QlError::MissingData("upper trigger not set".into()))?;
                let cpn = RangeAccrualFloatersCoupon::new(
                    payment_date,
                    nominal,
                    self.index.clone(),
                    start,
                    end,
                    vec_get(&self.fixing_days, i, 2),
                    pay_dc.clone(),
                    gearing,
                    vec_get(&self.spreads, i, 0.0),
                    Some(ref_start),
                    Some(ref_end),
                    obs_schedule,
                    lower,
                    upper,
                )?;
                leg.push(Arc::new(cpn));
            }
        }
        Ok(leg)
    }
}
