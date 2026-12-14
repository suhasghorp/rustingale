//! Hagan's replication of irregular swaptions with standard ones
//! (`ql/experimental/swaptions/haganirregularswaptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{
    BlackIborCouponPricer, CashFlow, CashFlows, Coupon, FixedRateCoupon, FloatingRateCoupon,
    IborCoupon, Leg,
};
use rustingale_core::{QlError, Rate, Real, Result, Size, Spread, Time, Volatility, ql_require};
use rustingale_engines::{BachelierSwaptionEngine, DiscountingSwapEngine, MakeVanillaSwap};
use rustingale_indexes::IborIndex;
use rustingale_instruments::{
    Instrument, OptionResults, PricingEngine, SwapType, Swaption, VanillaSwap, implied_volatility,
};
use rustingale_math::matrix_utilities::Svd;
use rustingale_math::solvers1d::Bisection;
use rustingale_math::{Array, Matrix};
use rustingale_termstructures::volatility::SwaptionVolatilityStructure;
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    Date, DateGenerationRule, DayCounter, Exercise, ExerciseType, Period, TimeUnit,
};

use super::{IrregularSwap, IrregularSwaption};

/// What one basis point is multiplied by to give one.
const BASIS_POINTS: Real = 10_000.0;

/// Prices European swaptions on irregular swaps
/// (`QuantLib::HaganIrregularSwaptionEngine`).
///
/// The swap is replicated by a basket of standard swaps ending at each fixed
/// payment, whose rates are all moved by the same amount to match its value.
/// The swaption is then worth the swaptions on them, priced with the normal
/// volatilities of the surface. Spreads are first turned into an equivalent
/// change of the fixed rates.
///
/// References: P.S. Hagan, "Methodology for Callable Swaps and Bermudan
/// 'Exercise into Swaptions'"; P.J. Hunt and J.E. Kennedy, "Implied interest
/// rate pricing models", Finance and Stochastics 2, 275-293 (1998).
#[derive(Clone)]
pub struct HaganIrregularSwaptionEngine {
    volatility: Arc<dyn SwaptionVolatilityStructure>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for HaganIrregularSwaptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HaganIrregularSwaptionEngine")
            .field("reference_date", &self.discount_curve.reference_date())
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl HaganIrregularSwaptionEngine {
    /// Engine with the normal volatilities of `volatility`, discounting on
    /// `discount_curve`.
    ///
    /// # Errors
    /// Returns an error if the volatilities are not normal (checked by C++
    /// when pricing).
    pub fn new(
        volatility: Arc<dyn SwaptionVolatilityStructure>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            volatility.volatility_type() == VolatilityType::Normal,
            "only normal volatility implemented"
        );
        Ok(Self {
            volatility,
            discount_curve,
            evaluation_date,
        })
    }
}

impl PricingEngine<IrregularSwaption> for HaganIrregularSwaptionEngine {
    type Results = OptionResults;

    fn calculate(&self, swaption: &IrregularSwaption) -> Result<OptionResults> {
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(OptionResults::expired());
        }
        let components = hedged_components(swaption, &self.discount_curve, self.evaluation_date)?;
        let engine = BachelierSwaptionEngine::with_surface(
            Arc::clone(&self.discount_curve),
            Arc::clone(&self.volatility),
            self.evaluation_date,
        );
        Ok(OptionResults::from_value(price(&components, &engine)?))
    }
}

/// The constant normal volatility (on Actual/365 Fixed) at which the
/// [`HaganIrregularSwaptionEngine`] values `swaption` at `value`, to
/// `accuracy` (C++ `IrregularSwaption::impliedVolatility`).
///
/// C++ asks an engine for standard swaptions, which cannot price this one,
/// and always fails.
///
/// # Errors
/// Returns an error if the swaption has expired or is not European, or no
/// volatility up to 1 gives the value.
pub fn irregular_swaption_implied_volatility(
    swaption: &IrregularSwaption,
    value: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    accuracy: Real,
    evaluation_date: Date,
) -> Result<Volatility> {
    ql_require!(!swaption.is_expired(evaluation_date)?, "instrument expired");
    let components = hedged_components(swaption, discount_curve, evaluation_date)?;
    let day_counter = DayCounter::new(Actual365Fixed::new());
    implied_volatility(value, accuracy, 100, 1.0e-7, 1.0, |volatility| {
        price(
            &components,
            &BachelierSwaptionEngine::new(
                Arc::clone(discount_curve),
                volatility,
                day_counter.clone(),
                evaluation_date,
            ),
        )
    })
}

/// The weighted standard swaptions that replicate `swaption`.
fn hedged_components(
    swaption: &IrregularSwaption,
    discount_curve: &Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
) -> Result<Vec<(Real, Swaption)>> {
    let exercise: &Exercise = swaption.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::European,
        "swaption must be European"
    );
    let swap = without_spread(
        swaption.underlying_swap(),
        discount_curve.as_ref(),
        evaluation_date,
    )?;
    let basket = IrregularSwapBasket::new(&swap, Arc::clone(discount_curve), evaluation_date)?;
    let shift = basket.matching_shift()?;
    basket
        .weights(shift)
        .iter()
        .enumerate()
        .map(|(i, &weight)| {
            Ok((
                weight,
                Swaption::physical(basket.component(i, shift)?, exercise.clone()),
            ))
        })
        .collect()
}

/// The value of the weighted `components` (C++ `HKPrice`).
fn price(components: &[(Real, Swaption)], engine: &BachelierSwaptionEngine) -> Result<Real> {
    components
        .iter()
        .map(|(weight, swaption)| Ok(weight * engine.calculate(swaption)?.value))
        .sum()
}

/// The annuity of `leg`: the value of its coupons at a rate of one.
fn annuity(leg: &Leg, discount_curve: &dyn YieldTermStructure, date: Date) -> Result<Real> {
    Ok(BASIS_POINTS * CashFlows::bps(leg, discount_curve, true, Some(date), None, date)?)
}

fn npv(leg: &Leg, discount_curve: &dyn YieldTermStructure, date: Date) -> Result<Real> {
    CashFlows::npv(leg, discount_curve, true, Some(date), None, date)
}

/// `coupon` with another notional, gearing and spread, and no volatility.
fn ibor_coupon(
    coupon: &IborCoupon,
    nominal: Real,
    gearing: Real,
    spread: Spread,
) -> Result<Arc<dyn CashFlow>> {
    let new = IborCoupon::new(
        coupon.date(),
        nominal,
        coupon.accrual_start_date(),
        coupon.accrual_end_date(),
        Some(coupon.fixing_days()),
        Arc::clone(coupon.ibor_index()),
        gearing,
        spread,
        Some(coupon.reference_period_start()),
        Some(coupon.reference_period_end()),
        Some(coupon.day_counter().clone()),
        coupon.is_in_arrears(),
        None,
        coupon.fixing_convention(),
    )?;
    Ok(Arc::new(if coupon.is_in_arrears() {
        new
    } else {
        new.with_pricer(BlackIborCouponPricer::default().into_arc())?
    }))
}

/// `coupon` with another notional and rate.
fn fixed_coupon(coupon: &FixedRateCoupon, nominal: Real, rate: Rate) -> Result<Arc<dyn CashFlow>> {
    Ok(Arc::new(FixedRateCoupon::new(
        coupon.date(),
        nominal,
        rate,
        coupon.day_counter().clone(),
        coupon.accrual_start_date(),
        coupon.accrual_end_date(),
        Some(coupon.reference_period_start()),
        Some(coupon.reference_period_end()),
        None,
    )?))
}

/// A swap of the same value with no spread and the fixed rates lowered
/// instead.
fn without_spread(
    swap: &IrregularSwap,
    discount_curve: &dyn YieldTermStructure,
    date: Date,
) -> Result<IrregularSwap> {
    let floating_leg: Leg = swap
        .floating_coupons()
        .map(|coupon| ibor_coupon(coupon, coupon.nominal(), coupon.gearing(), 0.0))
        .collect::<Result<_>>()?;
    let spread_value =
        npv(swap.floating_leg(), discount_curve, date)? - npv(&floating_leg, discount_curve, date)?;
    let adjustment = spread_value / annuity(swap.fixed_leg(), discount_curve, date)?;
    let fixed_leg: Leg = swap
        .fixed_coupons()
        .map(|coupon| {
            let rate = coupon.interest_rate().rate() - adjustment;
            fixed_coupon(coupon, coupon.nominal(), rate)
        })
        .collect::<Result<_>>()?;
    IrregularSwap::new(swap.swap_type(), fixed_leg, floating_leg)
}

/// One of the standard swaps of a basket, from the irregular swap's start to
/// one of its fixed payments.
#[derive(Debug, Clone, Copy)]
struct Component {
    end: Date,
    fair_rate: Rate,
    annuity: Real,
}

/// One coupon of the irregular fixed leg.
#[derive(Debug, Clone, Copy)]
struct FixedPeriod {
    nominal: Real,
    rate: Rate,
    accrual: Time,
}

/// The basket of standard swaps that replicates an irregular swap (C++
/// `HaganIrregularSwaptionEngine::Basket`).
///
/// The swaps start with the irregular one, end at each of its fixed payments
/// and pay their fair rates plus a common shift (C++ `lambda`, which the
/// basket remembers; here it is given each time).
#[derive(Clone)]
pub struct IrregularSwapBasket {
    swap_type: SwapType,
    start: Date,
    value: Real,
    periods: Vec<FixedPeriod>,
    components: Vec<Component>,
    index: Arc<IborIndex>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for IrregularSwapBasket {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IrregularSwapBasket")
            .field("swap_type", &self.swap_type)
            .field("start", &self.start)
            .field("value", &self.value)
            .field("periods", &self.periods)
            .field("components", &self.components)
            .finish_non_exhaustive()
    }
}

impl IrregularSwapBasket {
    /// Basket for `swap`, whose spreads count in the fair rates.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be priced.
    pub fn new(
        swap: &IrregularSwap,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let curve = discount_curve.as_ref();
        let value = DiscountingSwapEngine::new(Arc::clone(&discount_curve), evaluation_date)
            .calculate(swap)?
            .value;

        let mut fixed_leg = Leg::new();
        let mut periods = Vec::new();
        let mut components = Vec::new();
        for coupon in swap.fixed_coupons() {
            let end = coupon.date();
            let rate = coupon.interest_rate().rate();
            fixed_leg.push(fixed_coupon(coupon, 1.0, rate)?);
            let annuity = annuity(&fixed_leg, curve, evaluation_date)?;
            let floating_leg: Leg = swap
                .floating_coupons()
                .filter(|coupon| coupon.date() <= end)
                .map(|coupon| ibor_coupon(coupon, 1.0, 1.0, coupon.spread()))
                .collect::<Result<_>>()?;
            components.push(Component {
                end,
                fair_rate: npv(&floating_leg, curve, evaluation_date)? / annuity,
                annuity,
            });
            periods.push(FixedPeriod {
                nominal: coupon.nominal(),
                rate,
                accrual: coupon.accrual_period(),
            });
        }
        let index = swap
            .floating_coupons()
            .next()
            .map(|coupon| Arc::clone(coupon.ibor_index()))
            .ok_or_else(|| QlError::InvalidArgument("empty leg given".into()))?;
        Ok(Self {
            swap_type: swap.swap_type(),
            start: swap.swap().start_date()?,
            value,
            periods,
            components,
            index,
            discount_curve,
            evaluation_date,
        })
    }

    /// The notionals of the standard swaps that replicate the fixed payments
    /// and changes of notional, with their rates moved by `shift`.
    pub fn weights(&self, shift: Rate) -> Array {
        let n = self.periods.len();
        let mut payments = Matrix::zeros(n, n);
        let mut target = Array::new(n);
        for (r, period) in self.periods.iter().enumerate() {
            for (c, component) in self.components.iter().enumerate().skip(r) {
                payments[(r, c)] = (component.fair_rate + shift) * period.accrual;
            }
            payments[(r, r)] += 1.0;
            let next_nominal = self.periods.get(r + 1).map_or(0.0, |next| next.nominal);
            target[r] =
                period.nominal * period.rate * period.accrual + (period.nominal - next_nominal);
        }
        Svd::new(&payments).solve_for(&target)
    }

    /// The value of the basket less that of the irregular swap, with the
    /// rates moved by `shift` (C++ `Basket::operator()`).
    pub fn excess_value(&self, shift: Rate) -> Real {
        let sign = match self.swap_type {
            SwapType::Payer => -1.0,
            SwapType::Receiver => 1.0,
        };
        let basket: Real = self
            .weights(shift)
            .iter()
            .zip(&self.components)
            .map(|(weight, component)| sign * shift * weight * component.annuity)
            .sum();
        basket - self.value
    }

    /// The shift, between -50% and 50%, for which the basket is worth the
    /// irregular swap.
    ///
    /// # Errors
    /// Returns an error if there is none.
    pub fn matching_shift(&self) -> Result<Rate> {
        let mut solver = Bisection::new();
        solver.set_max_evaluations(10_000);
        solver.solve_with_bracket(|shift| self.excess_value(shift), 1.0e-8, 0.01, -0.5, 0.5)
    }

    /// Standard swap number `i`, with the index's market conventions and the
    /// rate that gives it the value of its fair rate moved by `shift`.
    ///
    /// # Errors
    /// Returns an error if there is no such swap or it cannot be built.
    pub fn component(&self, i: Size, shift: Rate) -> Result<VanillaSwap> {
        let component = self
            .components
            .get(i)
            .ok_or_else(|| QlError::InvalidArgument(format!("no component number {i}")))?;
        let builder = MakeVanillaSwap::new(
            Period::new(1, TimeUnit::Years),
            Arc::clone(&self.index),
            self.evaluation_date,
        )
        .with_type(self.swap_type)
        .with_effective_date(self.start)
        .with_termination_date(component.end)
        .with_rule(DateGenerationRule::Backward)
        .with_discounting_term_structure(Arc::clone(&self.discount_curve));
        let standard = builder.build()?;
        let annuity = annuity(
            standard.fixed_leg(),
            self.discount_curve.as_ref(),
            self.evaluation_date,
        )?;
        let rate = (component.fair_rate + shift) * component.annuity / annuity;
        builder.with_fixed_rate(rate).build()
    }
}
