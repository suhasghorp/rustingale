//! Short-rate calibration helpers (`CapHelper`; `SwaptionHelper` has its own module), Jamshidian swaption
//! decomposition pricer, analytic cap/floor pricer, and `DiscretizedSwap` matching
//! `ql/models/shortrate/calibrationhelpers/{swaptionhelper,caphelper}.{hpp,cpp}`,
//! `ql/pricingengines/swaption/jamshidianswaptionengine.cpp`, and
//! `ql/pricingengines/swap/discretizedswap.cpp`.

use crate::calibration::model::{
    AffineModel, BlackCalibrationHelper, CalibrationErrorType, CalibrationHelper,
    TermStructureConsistentModel,
};
use crate::shortrate::one_factor::OneFactorAffineModel;
use rustingale_cashflows::{CashFlows, FixedRateLeg, IborLeg, Leg};
use rustingale_core::{
    Compounding, OptionType, QlError, Rate, Real, Result, Size, Spread, Time, Volatility,
    ql_require,
};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_math::Array;
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::{
    AssetState, DiscretizedAsset, DiscretizedDiscountBond, Lattice,
};
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Date, DateGenerationRule, DayCounter, DayCounterImpl, Frequency,
    MakeSchedule, Period, TimeGrid,
};
use std::sync::{Arc, PoisonError, RwLock};

/// Swap payer/receiver orientation (`QuantLib::Swap::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SwapType {
    /// Fixed-rate payer, floating-rate receiver.
    Payer,
    /// Fixed-rate receiver, floating-rate payer.
    Receiver,
}

/// Coupon timing adjustment on a lattice (`QuantLib::DiscretizedSwap::CouponAdjustment`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CouponAdjustment {
    /// Adjust at `pre_adjust_values_impl` (default in QuantLib).
    Pre,
    /// Adjust at `post_adjust_values_impl` (used when reset time is in the past).
    Post,
}

/// Vanilla swap / European swaption argument bundle for tree and calibration pricing.
#[derive(Debug, Clone)]
pub struct SwaptionArguments {
    /// Payer or Receiver orientation.
    pub swap_type: SwapType,
    /// Constant notional.
    pub nominal: Real,
    /// Swap spread on the floating leg.
    pub spread: Spread,
    /// Fixed-leg coupon reset dates.
    pub fixed_reset_dates: Vec<Date>,
    /// Fixed-leg coupon payment dates.
    pub fixed_pay_dates: Vec<Date>,
    /// Fixed-leg coupon cash-flow amounts.
    pub fixed_coupons: Vec<Real>,
    /// Floating-leg coupon reset dates.
    pub floating_reset_dates: Vec<Date>,
    /// Floating-leg coupon payment dates.
    pub floating_pay_dates: Vec<Date>,
    /// Floating-leg accrual periods.
    pub floating_accrual_times: Vec<Time>,
    /// Floating-leg spreads.
    pub floating_spreads: Vec<Spread>,
    /// Floating-leg coupon amounts (needed when a reset date is in the past).
    pub floating_coupons: Vec<Option<Real>>,
    /// European exercise date.
    pub exercise_date: Date,
    /// The fixed leg the arguments come from.
    pub fixed_leg: Leg,
    /// The floating leg the arguments come from. Its coupons tell a pricer
    /// which index, and which forwarding curve, to project.
    pub floating_leg: Leg,
}

impl SwaptionArguments {
    /// Builds [`SwaptionArguments`] from fixed and floating [`Leg`]s and European `exercise_date`.
    pub fn from_legs(
        swap_type: SwapType,
        nominal: Real,
        spread: Spread,
        fixed_leg: &Leg,
        floating_leg: &Leg,
        exercise_date: Date,
        eval_date: Date,
    ) -> Result<Self> {
        let mut fixed_reset_dates = Vec::with_capacity(fixed_leg.len());
        let mut fixed_pay_dates = Vec::with_capacity(fixed_leg.len());
        let mut fixed_coupons = Vec::with_capacity(fixed_leg.len());
        for cf in fixed_leg {
            let c = cf
                .as_coupon()
                .ok_or_else(|| QlError::InvalidArgument("expected fixed coupon".into()))?;
            fixed_reset_dates.push(c.accrual_start_date());
            fixed_pay_dates.push(cf.date());
            fixed_coupons.push(cf.amount(eval_date)?);
        }

        let mut floating_reset_dates = Vec::with_capacity(floating_leg.len());
        let mut floating_pay_dates = Vec::with_capacity(floating_leg.len());
        let mut floating_accrual_times = Vec::with_capacity(floating_leg.len());
        let mut floating_spreads = Vec::with_capacity(floating_leg.len());
        let mut floating_coupons = Vec::with_capacity(floating_leg.len());
        for cf in floating_leg {
            let fc = cf
                .as_floating_coupon()
                .ok_or_else(|| QlError::InvalidArgument("expected floating coupon".into()))?;
            floating_reset_dates.push(fc.accrual_start_date());
            floating_pay_dates.push(cf.date());
            floating_accrual_times.push(fc.accrual_period());
            floating_spreads.push(fc.spread());
            floating_coupons.push(cf.amount(eval_date).ok());
        }

        Ok(Self {
            swap_type,
            nominal,
            spread,
            fixed_reset_dates,
            fixed_pay_dates,
            fixed_coupons,
            floating_reset_dates,
            floating_pay_dates,
            floating_accrual_times,
            floating_spreads,
            floating_coupons,
            exercise_date,
            fixed_leg: fixed_leg.clone(),
            floating_leg: floating_leg.clone(),
        })
    }

    /// The dates of the fixed and of the floating schedule: each coupon's
    /// accrual start, and the last one's accrual end.
    ///
    /// # Errors
    /// Returns an error if a leg is empty or has a flow that is not a coupon.
    pub fn schedule_dates(&self) -> Result<(Vec<Date>, Vec<Date>)> {
        fn dates(leg: &Leg) -> Result<Vec<Date>> {
            let mut dates = Vec::with_capacity(leg.len() + 1);
            let mut end = None;
            for cf in leg {
                let coupon = cf.as_coupon().ok_or_else(|| {
                    QlError::InvalidArgument("the swap has a flow that is not a coupon".into())
                })?;
                dates.push(coupon.accrual_start_date());
                end = Some(coupon.accrual_end_date());
            }
            dates.push(
                end.ok_or_else(|| QlError::InvalidArgument("no coupons in the swap".into()))?,
            );
            Ok(dates)
        }
        Ok((dates(&self.fixed_leg)?, dates(&self.floating_leg)?))
    }
}

/// Where a pricer takes its dates and day counter from: a model fitted to a
/// curve has its own, and the others are given one.
enum ModelCurve<M> {
    Own(fn(&M) -> &Arc<dyn YieldTermStructure>),
    Given(Arc<dyn YieldTermStructure>),
}

impl<M> ModelCurve<M> {
    fn get<'a>(&'a self, model: &'a M) -> &'a Arc<dyn YieldTermStructure> {
        match self {
            Self::Own(curve) => curve(model),
            Self::Given(curve) => curve,
        }
    }
}

impl<M> Clone for ModelCurve<M> {
    fn clone(&self) -> Self {
        match self {
            Self::Own(curve) => Self::Own(*curve),
            Self::Given(curve) => Self::Given(Arc::clone(curve)),
        }
    }
}

/// Abstract swaption model pricer used by [`SwaptionHelper`](super::SwaptionHelper) (`QuantLib::PricingEngine` adapter).
pub trait SwaptionPricer: Send + Sync {
    /// Computes the model NPV of a European swaption described by `args`.
    fn npv(&self, args: &SwaptionArguments) -> Result<Real>;
}

/// Analytic Jamshidian swaption pricer for one-factor affine models
/// (`QuantLib::JamshidianSwaptionEngine`).
pub struct JamshidianSwaptionPricer<M> {
    model: Arc<RwLock<M>>,
    curve: ModelCurve<M>,
}

impl<M> Clone for JamshidianSwaptionPricer<M> {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            curve: self.curve.clone(),
        }
    }
}

impl<M> std::fmt::Debug for JamshidianSwaptionPricer<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JamshidianSwaptionPricer")
            .finish_non_exhaustive()
    }
}

impl<M> JamshidianSwaptionPricer<M> {
    /// A pricer on `model`, which is fitted to a curve.
    pub fn new(model: Arc<RwLock<M>>) -> Self
    where
        M: TermStructureConsistentModel,
    {
        Self {
            model,
            curve: ModelCurve::Own(M::term_structure),
        }
    }

    /// A pricer on a model without a curve of its own, such as Vasicek's,
    /// counting times from `term_structure`'s reference date on its day
    /// counter. The model gives the discounts.
    pub const fn with_term_structure(
        model: Arc<RwLock<M>>,
        term_structure: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            model,
            curve: ModelCurve::Given(term_structure),
        }
    }
}

impl<M> SwaptionPricer for JamshidianSwaptionPricer<M>
where
    M: OneFactorAffineModel + 'static,
{
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        ql_require!(
            args.spread == 0.0,
            "non zero spread ({}) not allowed in JamshidianSwaptionPricer",
            args.spread
        );
        ql_require!(
            !args.fixed_coupons.is_empty() && !args.fixed_reset_dates.is_empty(),
            "empty fixed leg in JamshidianSwaptionPricer"
        );

        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let ts = self.curve.get(&guard);
        let reference_date = ts.reference_date();
        let day_counter = ts.day_counter();

        let mut amounts = args.fixed_coupons.clone();
        if let Some(last) = amounts.last_mut() {
            *last += args.nominal;
        }

        let maturity = day_counter.year_fraction(reference_date, args.exercise_date);
        let value_time = day_counter.year_fraction(reference_date, args.fixed_reset_dates[0]);
        let fixed_pay_times: Vec<Time> = args
            .fixed_pay_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();

        let value_discount0 = guard.discount_bond_rate(maturity, value_time, 0.0)?;
        let value_discount1 = guard.discount_bond_rate(maturity, value_time, 1.0)?;
        let mut discount_ratios = Vec::with_capacity(fixed_pay_times.len());
        let mut rate_coefficients = Vec::with_capacity(fixed_pay_times.len());
        for &t_pay in &fixed_pay_times {
            let discount0 = guard.discount_bond_rate(maturity, t_pay, 0.0)?;
            let discount1 = guard.discount_bond_rate(maturity, t_pay, 1.0)?;
            let ratio = discount0 / value_discount0;
            let coeff = ((discount1 / value_discount1) / ratio).ln();
            discount_ratios.push(ratio);
            rate_coefficients.push(coeff);
        }

        let mut solver = Brent::new();
        let min_strike = -10.0;
        let max_strike = 10.0;
        solver.set_max_evaluations(10_000);
        solver.set_lower_bound(min_strike);
        solver.set_upper_bound(max_strike);

        let r_star = solver.solve_with_bracket(
            |x| {
                let mut val = args.nominal;
                for ((&amt, &c_i), &d_i) in amounts
                    .iter()
                    .zip(discount_ratios.iter())
                    .zip(rate_coefficients.iter())
                {
                    val -= amt * c_i * (d_i * x).exp();
                }
                val
            },
            1e-8,
            0.05,
            min_strike,
            max_strike,
        )?;

        let w = match args.swap_type {
            SwapType::Payer => OptionType::Put,
            SwapType::Receiver => OptionType::Call,
        };

        let mut value = 0.0;
        for i in 0..amounts.len() {
            let strike = discount_ratios[i] * (rate_coefficients[i] * r_star).exp();
            let dbo_value = guard.discount_bond_option_with_start(
                w,
                strike,
                maturity,
                value_time,
                fixed_pay_times[i],
            )?;
            value += amounts[i] * dbo_value;
        }
        Ok(value)
    }
}

/// Argument bundle for an interest-rate cap (`QuantLib::CapFloor::arguments`).
#[derive(Debug, Clone)]
pub struct CapArguments {
    /// Caplet start dates.
    pub start_dates: Vec<Date>,
    /// Caplet fixing dates.
    pub fixing_dates: Vec<Date>,
    /// Caplet payment dates.
    pub end_dates: Vec<Date>,
    /// Caplet accrual times.
    pub accrual_times: Vec<Time>,
    /// Caplet notionals.
    pub nominals: Vec<Real>,
    /// Strikes: of a cap, or of a floor when a floor is priced.
    pub cap_rates: Vec<Rate>,
    /// Forward rates for each caplet.
    pub forwards: Vec<Rate>,
    /// Each caplet's index. A pricer projecting rates takes the forwarding
    /// curve from it, and the model's own curve when there is none.
    pub indexes: Vec<Option<Arc<IborIndex>>>,
}

/// Abstract cap pricer trait used by [`CapHelper`].
pub trait CapPricer: Send + Sync {
    /// The value of the caplets (`Call`) or floorlets (`Put`) described by
    /// `args`.
    ///
    /// # Errors
    /// Returns an error if the model cannot price an optionlet.
    fn price(&self, option_type: OptionType, args: &CapArguments) -> Result<Real>;

    /// Computes the model NPV of a cap described by `args`.
    ///
    /// # Errors
    /// See [`Self::price`].
    fn npv(&self, args: &CapArguments) -> Result<Real> {
        self.price(OptionType::Call, args)
    }
}

/// Analytic cap/floor pricer for [`AffineModel`] + [`TermStructureConsistentModel`]
/// (`QuantLib::AnalyticCapFloorEngine`).
pub struct AnalyticCapFloorPricer<M> {
    model: Arc<RwLock<M>>,
    curve: ModelCurve<M>,
}

impl<M> Clone for AnalyticCapFloorPricer<M> {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            curve: self.curve.clone(),
        }
    }
}

impl<M> std::fmt::Debug for AnalyticCapFloorPricer<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyticCapFloorPricer")
            .finish_non_exhaustive()
    }
}

impl<M> AnalyticCapFloorPricer<M> {
    /// A pricer on `model`, which is fitted to a curve.
    pub fn new(model: Arc<RwLock<M>>) -> Self
    where
        M: TermStructureConsistentModel,
    {
        Self {
            model,
            curve: ModelCurve::Own(M::term_structure),
        }
    }

    /// A pricer on a model without a curve of its own, such as Vasicek's,
    /// counting times from `term_structure`'s reference date on its day
    /// counter. The model gives the discounts.
    pub const fn with_term_structure(
        model: Arc<RwLock<M>>,
        term_structure: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            model,
            curve: ModelCurve::Given(term_structure),
        }
    }
}

impl<M> CapPricer for AnalyticCapFloorPricer<M>
where
    M: AffineModel + 'static,
{
    fn price(&self, option_type: OptionType, args: &CapArguments) -> Result<Real> {
        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let ts = self.curve.get(&guard);
        let ref_date = ts.reference_date();
        let dc = ts.day_counter();
        // a caplet is a put on a bond, a floorlet a call
        let bond_option = match option_type {
            OptionType::Call => OptionType::Put,
            OptionType::Put => OptionType::Call,
        };
        let mut value = 0.0;
        for i in 0..args.start_dates.len() {
            let payment_time = dc.year_fraction(ref_date, args.end_dates[i]);
            if payment_time <= 0.0 {
                continue;
            }
            let fixing_time = dc.year_fraction(ref_date, args.fixing_dates[i]);
            let (strike, tenor) = (args.cap_rates[i], args.accrual_times[i]);
            value += if fixing_time <= 0.0 {
                let intrinsic = (option_type.sign() * (args.forwards[i] - strike)).max(0.0);
                guard.discount(payment_time)? * args.nominals[i] * tenor * intrinsic
            } else {
                let start_time = dc.year_fraction(ref_date, args.start_dates[i]);
                let growth = 1.0 + strike * tenor;
                args.nominals[i]
                    * growth
                    * guard.discount_bond_option(
                        bond_option,
                        1.0 / growth,
                        start_time,
                        payment_time,
                    )?
            };
        }
        Ok(value)
    }
}

/// Cap calibration helper (`QuantLib::CapHelper`) implementing [`CalibrationHelper`].
#[derive(Clone)]
pub struct CapHelper {
    base: BlackCalibrationHelper,
    args: CapArguments,
    term_structure: Arc<dyn YieldTermStructure>,
    eval_date: Date,
    pricer: Option<Arc<dyn CapPricer>>,
}

impl std::fmt::Debug for CapHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CapHelper")
            .field("caplets", &self.args.start_dates.len())
            .finish_non_exhaustive()
    }
}

impl CapHelper {
    /// Creates an ATM `CapHelper` matching `QuantLib::CapHelper`.
    #[expect(
        clippy::needless_pass_by_value,
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::CapHelper constructor"
    )]
    pub fn new(
        length: Period,
        volatility: Arc<dyn rustingale_core::Quote>,
        index: Arc<IborIndex>,
        fixed_leg_frequency: Frequency,
        fixed_leg_day_counter: DayCounter,
        include_first_swaplet: bool,
        term_structure: Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
        volatility_type: VolatilityType,
        shift: Real,
        eval_date: Date,
    ) -> Result<Self> {
        let base = BlackCalibrationHelper::new(volatility, error_type, volatility_type, shift);
        let ref_date = term_structure.reference_date();
        let index_tenor = index.tenor();
        let start_date = if include_first_swaplet {
            ref_date
        } else {
            ref_date + index_tenor
        };
        let maturity = ref_date + length;
        let cal = index.fixing_calendar();
        let bdc = index.business_day_convention();

        let float_schedule = MakeSchedule::new()
            .from(start_date)
            .to(maturity)
            .with_tenor(index_tenor)
            .with_calendar(cal.clone())
            .with_convention(bdc)
            .with_termination_date_convention(bdc)
            .with_rule(DateGenerationRule::Forward)
            .end_of_month(false)
            .build()?;
        let float_leg = IborLeg::new(float_schedule, Arc::clone(&index))
            .with_notional(1.0)
            .with_payment_adjustment(bdc)
            .with_fixing_days(0)
            .build()?;

        let fixed_schedule = MakeSchedule::new()
            .from(start_date)
            .to(maturity)
            .with_tenor(Period::from_frequency(fixed_leg_frequency)?)
            .with_calendar(cal)
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(DateGenerationRule::Forward)
            .end_of_month(false)
            .build()?;
        let fixed_rate = 0.04;
        let fixed_leg = FixedRateLeg::new(fixed_schedule)
            .with_notional(1.0)
            .with_coupon_rate(
                fixed_rate,
                fixed_leg_day_counter,
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(bdc)
            .build()?;

        let float_npv = CashFlows::npv(
            &float_leg,
            term_structure.as_ref(),
            false,
            None,
            None,
            eval_date,
        )?;
        let (fixed_npv, fixed_bps) = CashFlows::npvbps(
            &fixed_leg,
            term_structure.as_ref(),
            false,
            None,
            None,
            eval_date,
        )?;
        let swap_npv = float_npv - fixed_npv;
        let fair_rate = fixed_rate + swap_npv / (fixed_bps / 1.0e-4);

        let mut start_dates = Vec::with_capacity(float_leg.len());
        let mut fixing_dates = Vec::with_capacity(float_leg.len());
        let mut end_dates = Vec::with_capacity(float_leg.len());
        let mut accrual_times = Vec::with_capacity(float_leg.len());
        let mut nominals = Vec::with_capacity(float_leg.len());
        let mut forwards = Vec::with_capacity(float_leg.len());
        for cf in &float_leg {
            let fc = cf
                .as_floating_coupon()
                .ok_or_else(|| QlError::InvalidArgument("expected floating coupon".into()))?;
            start_dates.push(fc.accrual_start_date());
            fixing_dates.push(fc.fixing_date()?);
            end_dates.push(cf.date());
            accrual_times.push(fc.accrual_period());
            nominals.push(fc.nominal());
            forwards.push(fc.rate(eval_date)?);
        }

        let cap_rates = vec![fair_rate; start_dates.len()];
        Ok(Self {
            base,
            args: CapArguments {
                start_dates,
                fixing_dates,
                end_dates,
                accrual_times,
                nominals,
                cap_rates,
                indexes: vec![Some(Arc::clone(&index)); forwards.len()],
                forwards,
            },
            term_structure,
            eval_date,
            pricer: None,
        })
    }

    /// Attaches a [`CapPricer`] to this helper.
    pub fn set_pricer(&mut self, pricer: Arc<dyn CapPricer>) {
        self.pricer = Some(pricer);
    }

    /// Builder-style pricer setter.
    #[must_use]
    pub fn with_pricer(mut self, pricer: Arc<dyn CapPricer>) -> Self {
        self.pricer = Some(pricer);
        self
    }
}

impl CalibrationHelper for CapHelper {
    fn calibration_error(&mut self) -> Result<Real> {
        self.base
            .calibration_error(|| self.model_value(), |vol| self.black_price(vol))
    }

    fn model_value(&self) -> Result<Real> {
        let pricer = self
            .pricer
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("no pricer set on CapHelper".into()))?;
        pricer.npv(&self.args)
    }

    fn market_value(&self) -> Real {
        self.base
            .ensure_market_value(|vol| self.black_price(vol))
            .unwrap_or(Real::NAN)
    }

    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        self.base.implied_volatility(
            target_value,
            accuracy,
            max_evaluations,
            min_vol,
            max_vol,
            |vol| self.black_price(vol),
        )
    }

    fn black_price(&self, volatility: Volatility) -> Result<Real> {
        let settlement = self.term_structure.reference_date();
        let dc = Actual365Fixed::default();
        let mut total = 0.0;
        for i in 0..self.args.start_dates.len() {
            let pay_date = self.args.end_dates[i];
            if pay_date > settlement {
                let d = self.term_structure.discount(pay_date, false)?;
                let discounted_accrual = d * self.args.nominals[i] * self.args.accrual_times[i];
                let fixing_date = self.args.fixing_dates[i];
                let maturity = if fixing_date > self.eval_date {
                    dc.year_fraction(self.eval_date, fixing_date, None, None)
                } else {
                    0.0
                };
                total += self.base.option_price(
                    OptionType::Call,
                    self.args.cap_rates[i],
                    self.args.forwards[i],
                    volatility,
                    maturity,
                    discounted_accrual,
                )?;
            }
        }
        Ok(total)
    }
}

/// Discretized vanilla swap for lattice rollback (`QuantLib::DiscretizedSwap`).
#[derive(Clone)]
pub struct DiscretizedSwap {
    state: AssetState,
    lattice: Arc<dyn Lattice>,
    swap_type: SwapType,
    nominal: Real,
    fixed_coupons: Vec<Real>,
    floating_accrual_times: Vec<Time>,
    floating_spreads: Vec<Spread>,
    floating_coupons: Vec<Option<Real>>,
    fixed_reset_times: Vec<Time>,
    fixed_pay_times: Vec<Time>,
    floating_reset_times: Vec<Time>,
    floating_pay_times: Vec<Time>,
    fixed_reset_in_past: Vec<bool>,
    floating_reset_in_past: Vec<bool>,
    fixed_adjustments: Vec<CouponAdjustment>,
    floating_adjustments: Vec<CouponAdjustment>,
}

impl std::fmt::Debug for DiscretizedSwap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscretizedSwap")
            .field("time", &self.state.time)
            .field("swap_type", &self.swap_type)
            .field("nominal", &self.nominal)
            .finish_non_exhaustive()
    }
}

fn is_reset_time_in_past(reset_time: Time, pay_time: Time, include_todays_cashflows: bool) -> bool {
    (reset_time < 0.0) && ((pay_time > 0.0) || (include_todays_cashflows && (pay_time == 0.0)))
}

impl DiscretizedSwap {
    /// Creates a `DiscretizedSwap` for `args` on `lattice`, using `reference_date` and `day_counter`.
    pub fn new(
        args: &SwaptionArguments,
        reference_date: Date,
        day_counter: &DayCounter,
        lattice: Arc<dyn Lattice>,
        include_todays_cashflows: bool,
    ) -> Self {
        Self::build(
            args,
            reference_date,
            day_counter,
            lattice,
            include_todays_cashflows,
            vec![CouponAdjustment::Pre; args.fixed_pay_dates.len()],
            vec![CouponAdjustment::Pre; args.floating_pay_dates.len()],
        )
    }

    /// A `DiscretizedSwap` adding each coupon before (`Pre`) or after
    /// (`Post`) an exercise on its reset time; coupons reset in the past
    /// are always added after.
    ///
    /// # Errors
    /// Returns an error if an adjustment list does not have one entry per
    /// coupon.
    pub fn with_adjustments(
        args: &SwaptionArguments,
        reference_date: Date,
        day_counter: &DayCounter,
        lattice: Arc<dyn Lattice>,
        include_todays_cashflows: bool,
        fixed_adjustments: Vec<CouponAdjustment>,
        floating_adjustments: Vec<CouponAdjustment>,
    ) -> Result<Self> {
        ql_require!(
            fixed_adjustments.len() == args.fixed_pay_dates.len(),
            "The fixed coupon adjustments must have the same size as the number of fixed coupons."
        );
        ql_require!(
            floating_adjustments.len() == args.floating_pay_dates.len(),
            "The floating coupon adjustments must have the same size as the number of floating \
             coupons."
        );
        Ok(Self::build(
            args,
            reference_date,
            day_counter,
            lattice,
            include_todays_cashflows,
            fixed_adjustments,
            floating_adjustments,
        ))
    }

    fn build(
        args: &SwaptionArguments,
        reference_date: Date,
        day_counter: &DayCounter,
        lattice: Arc<dyn Lattice>,
        include_todays_cashflows: bool,
        mut fixed_adjustments: Vec<CouponAdjustment>,
        mut floating_adjustments: Vec<CouponAdjustment>,
    ) -> Self {
        let mut fixed_reset_times = Vec::with_capacity(args.fixed_reset_dates.len());
        let mut fixed_pay_times = Vec::with_capacity(args.fixed_pay_dates.len());
        let mut fixed_reset_in_past = Vec::with_capacity(args.fixed_reset_dates.len());
        for i in 0..args.fixed_reset_dates.len() {
            let reset_t = day_counter.year_fraction(reference_date, args.fixed_reset_dates[i]);
            let pay_t = day_counter.year_fraction(reference_date, args.fixed_pay_dates[i]);
            let in_past = is_reset_time_in_past(reset_t, pay_t, include_todays_cashflows);
            fixed_reset_times.push(reset_t);
            fixed_pay_times.push(pay_t);
            fixed_reset_in_past.push(in_past);
            if in_past {
                fixed_adjustments[i] = CouponAdjustment::Post;
            }
        }

        let mut floating_reset_times = Vec::with_capacity(args.floating_reset_dates.len());
        let mut floating_pay_times = Vec::with_capacity(args.floating_pay_dates.len());
        let mut floating_reset_in_past = Vec::with_capacity(args.floating_reset_dates.len());
        for i in 0..args.floating_reset_dates.len() {
            let reset_t = day_counter.year_fraction(reference_date, args.floating_reset_dates[i]);
            let pay_t = day_counter.year_fraction(reference_date, args.floating_pay_dates[i]);
            let in_past = is_reset_time_in_past(reset_t, pay_t, include_todays_cashflows);
            floating_reset_times.push(reset_t);
            floating_pay_times.push(pay_t);
            floating_reset_in_past.push(in_past);
            if in_past {
                floating_adjustments[i] = CouponAdjustment::Post;
            }
        }

        Self {
            state: AssetState::default(),
            lattice,
            swap_type: args.swap_type,
            nominal: args.nominal,
            fixed_coupons: args.fixed_coupons.clone(),
            floating_accrual_times: args.floating_accrual_times.clone(),
            floating_spreads: args.floating_spreads.clone(),
            floating_coupons: args.floating_coupons.clone(),
            fixed_reset_times,
            fixed_pay_times,
            floating_reset_times,
            floating_pay_times,
            fixed_reset_in_past,
            floating_reset_in_past,
            fixed_adjustments,
            floating_adjustments,
        }
    }

    fn is_on_time(&self, t: Time) -> Result<bool> {
        let grid = self.lattice.time_grid();
        let idx = grid.index(t)?;
        Ok(rustingale_core::close_enough(grid[idx], self.state.time))
    }

    fn add_fixed_coupon(&mut self, i: Size) -> Result<()> {
        let mut bond = DiscretizedDiscountBond::default();
        self.lattice
            .initialize(&mut bond, self.fixed_pay_times[i])?;
        self.lattice.rollback(&mut bond, self.state.time)?;
        let fixed_coupon = self.fixed_coupons[i];
        let payer = self.swap_type == SwapType::Payer;
        for (v, &b) in self.state.values.iter_mut().zip(bond.state().values.iter()) {
            let coupon = fixed_coupon * b;
            if payer {
                *v -= coupon;
            } else {
                *v += coupon;
            }
        }
        Ok(())
    }

    fn add_floating_coupon(&mut self, i: Size) -> Result<()> {
        let mut bond = DiscretizedDiscountBond::default();
        self.lattice
            .initialize(&mut bond, self.floating_pay_times[i])?;
        self.lattice.rollback(&mut bond, self.state.time)?;
        let accrued_spread =
            self.nominal * self.floating_accrual_times[i] * self.floating_spreads[i];
        let payer = self.swap_type == SwapType::Payer;
        for (v, &b) in self.state.values.iter_mut().zip(bond.state().values.iter()) {
            let coupon = self.nominal * (1.0 - b) + accrued_spread * b;
            if payer {
                *v += coupon;
            } else {
                *v -= coupon;
            }
        }
        Ok(())
    }
}

impl DiscretizedAsset for DiscretizedSwap {
    fn state(&self) -> &AssetState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }

    fn reset(&mut self, size: Size) -> Result<()> {
        self.state.values = Array::new(size);
        self.adjust_values()
    }

    fn mandatory_times(&self) -> Vec<Time> {
        let mut times = Vec::new();
        for &t in self
            .fixed_reset_times
            .iter()
            .chain(self.fixed_pay_times.iter())
            .chain(self.floating_reset_times.iter())
            .chain(self.floating_pay_times.iter())
        {
            if t >= 0.0 {
                times.push(t);
            }
        }
        times
    }

    fn pre_adjust_values_impl(&mut self) -> Result<()> {
        for i in 0..self.floating_reset_times.len() {
            let t = self.floating_reset_times[i];
            if self.floating_adjustments[i] == CouponAdjustment::Pre
                && t >= 0.0
                && self.is_on_time(t)?
            {
                self.add_floating_coupon(i)?;
            }
        }
        for i in 0..self.fixed_reset_times.len() {
            let t = self.fixed_reset_times[i];
            if self.fixed_adjustments[i] == CouponAdjustment::Pre
                && t >= 0.0
                && self.is_on_time(t)?
            {
                self.add_fixed_coupon(i)?;
            }
        }
        Ok(())
    }

    fn post_adjust_values_impl(&mut self) -> Result<()> {
        for i in 0..self.floating_reset_times.len() {
            let t = self.floating_reset_times[i];
            if self.floating_adjustments[i] == CouponAdjustment::Post
                && t >= 0.0
                && self.is_on_time(t)?
            {
                self.add_floating_coupon(i)?;
            }
        }
        for i in 0..self.fixed_reset_times.len() {
            let t = self.fixed_reset_times[i];
            if self.fixed_adjustments[i] == CouponAdjustment::Post
                && t >= 0.0
                && self.is_on_time(t)?
            {
                self.add_fixed_coupon(i)?;
            }
        }

        let payer = self.swap_type == SwapType::Payer;
        for i in 0..self.fixed_pay_times.len() {
            let t = self.fixed_pay_times[i];
            if self.fixed_reset_in_past[i] && t >= 0.0 && self.is_on_time(t)? {
                let c = self.fixed_coupons[i];
                for v in &mut self.state.values {
                    if payer {
                        *v -= c;
                    } else {
                        *v += c;
                    }
                }
            }
        }

        for i in 0..self.floating_pay_times.len() {
            let t = self.floating_pay_times[i];
            if self.floating_reset_in_past[i] && t >= 0.0 && self.is_on_time(t)? {
                let c = self.floating_coupons[i].ok_or_else(|| {
                    QlError::MissingData("current floating coupon not given".into())
                })?;
                for v in &mut self.state.values {
                    if payer {
                        *v += c;
                    } else {
                        *v -= c;
                    }
                }
            }
        }
        Ok(())
    }
}

/// Helper to price a vanilla swap on a [`ShortRateModel`](crate::calibration::ShortRateModel) lattice (`QuantLib::TreeVanillaSwapEngine`).
pub fn price_swap_on_tree(
    model: &dyn crate::calibration::model::ShortRateModel,
    args: &SwaptionArguments,
    reference_date: Date,
    day_counter: &DayCounter,
    time_steps: Size,
    include_todays_cashflows: bool,
) -> Result<Real> {
    let mut dummy_times = Vec::new();
    for &d in args
        .fixed_reset_dates
        .iter()
        .chain(args.fixed_pay_dates.iter())
        .chain(args.floating_reset_dates.iter())
        .chain(args.floating_pay_dates.iter())
    {
        let t = day_counter.year_fraction(reference_date, d);
        if t >= 0.0 {
            dummy_times.push(t);
        }
    }
    let grid = TimeGrid::from_mandatory_times_with_steps(dummy_times, time_steps)?;
    let lattice = model.tree(&grid)?;
    let mut swap = DiscretizedSwap::new(
        args,
        reference_date,
        day_counter,
        lattice.clone(),
        include_todays_cashflows,
    );
    let total_times = swap.mandatory_times();
    let max_time = total_times.into_iter().fold(0.0_f64, Real::max);
    lattice.initialize(&mut swap, max_time)?;
    lattice.rollback(&mut swap, 0.0)?;
    lattice.present_value(&swap)
}
