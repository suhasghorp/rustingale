//! The European swaptions to calibrate a model to, for the pricing of an
//! exotic swaption
//! (`ql/pricingengines/swaption/basketgeneratingengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Rate, Real, Result, SimpleQuote, Time, ql_require};
use rustingale_indexes::{IborIndex, InterestRateIndex, SwapIndex};
use rustingale_instruments::{SwapType, SwaptionExercise, SwaptionOn};
use rustingale_math::Array;
use rustingale_math::optimization::{
    CostFunction, EndCriteria, EndCriteriaType, LevenbergMarquardt, NoConstraint,
    OptimizationMethod, Problem,
};
use rustingale_models::{
    Gaussian1dDiscounting, Gaussian1dModel, SwapEnd, SwaptionExpiry, SwaptionHelper,
    SwaptionHelperTerms,
};
use rustingale_termstructures::{SwaptionVolatilityStructure, YieldTermStructure};
use rustingale_time::{Date, Period, TimeUnit};

use crate::swap::underlying_swap;

/// Which European swaptions stand for the exercise dates of an exotic one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum CalibrationBasketType {
    /// At the money, ending with the underlying.
    Naive,
    /// With the maturity, strike and nominal that give the value of the
    /// underlying on the date and its first two derivatives in the model's
    /// state.
    #[default]
    MaturityStrikeByDeltaGamma,
}

/// An engine that can choose the European swaptions its model should be
/// calibrated to (`QuantLib::BasketGeneratingEngine`).
///
/// The market prices of the swaptions are on the curves of the index given,
/// so the engine used in the calibration must use them too; they should be
/// the curves the volatilities were quoted with, and the discount curve
/// should be this engine's.
pub trait BasketGeneratingEngine<S> {
    /// One helper for each exercise date of `swaption` still to come, on
    /// the conventions and curves of `standard_swap_base`.
    ///
    /// The strikes found for
    /// [`CalibrationBasketType::MaturityStrikeByDeltaGamma`] are at least
    /// 0.1 basis points (less the shift of the volatility).
    ///
    /// # Errors
    /// Returns an error if the index lacks a curve, if there is no
    /// volatility, or if no swaption matches the underlying.
    fn calibration_basket(
        &self,
        swaption: &SwaptionOn<S>,
        standard_swap_base: &Arc<SwapIndex>,
        swaption_volatility: &dyn SwaptionVolatilityStructure,
        basket_type: CalibrationBasketType,
    ) -> Result<Vec<SwaptionHelper>>;
}

/// The nominal, the years to maturity and the rate of a swap.
pub(super) type SwapGuess = [Real; 3];

/// The underlying of an exotic swaption, valued on a model.
pub(super) trait ExoticUnderlying {
    /// The value on `expiry`, in the state `y`, of what is exercised into.
    fn value(&self, expiry: Date, y: Real) -> Result<Real>;

    fn swap_type(&self) -> SwapType;

    /// The last payment date.
    fn last_date(&self) -> Result<Date>;

    /// A standard swap like what is exercised into on `expiry`.
    fn initial_guess(&self, expiry: Date) -> Result<SwapGuess>;
}

/// What the baskets of an engine are made on.
pub(super) struct BasketGenerator<'a, M> {
    pub model: &'a M,
    pub discounting: &'a Gaussian1dDiscounting,
    pub evaluation_date: Date,
    pub swap_base: &'a SwapIndex,
    pub volatility: &'a dyn SwaptionVolatilityStructure,
}

impl<M: Gaussian1dModel> BasketGenerator<'_, M> {
    /// The curve the market discounts with.
    fn market_curve(&self) -> Result<&Arc<dyn YieldTermStructure>> {
        let index = self.swap_base;
        let forwarding = index.forwarding_term_structure().ok_or_else(|| {
            QlError::MissingData("standard swap base forwarding term structure not set".into())
        })?;
        if !index.exogenous_discount() {
            return Ok(forwarding);
        }
        index.discounting_term_structure().ok_or_else(|| {
            QlError::MissingData("standard swap base discounting term structure not set".into())
        })
    }

    pub fn basket(
        &self,
        underlying: &impl ExoticUnderlying,
        exercise: &SwaptionExercise,
        basket_type: CalibrationBasketType,
    ) -> Result<Vec<SwaptionHelper>> {
        let curve = self.market_curve()?;
        exercise
            .exercise()
            .dates()
            .iter()
            .enumerate()
            .filter(|&(_, &expiry)| expiry > self.evaluation_date)
            .map(|(i, &expiry)| match basket_type {
                CalibrationBasketType::Naive => {
                    self.at_the_money(curve, expiry, underlying.last_date()?)
                }
                CalibrationBasketType::MaturityStrikeByDeltaGamma => {
                    self.matching(curve, underlying, expiry, exercise.rebate(i)?)
                }
            })
            .collect()
    }

    fn helper(
        &self,
        curve: &Arc<dyn YieldTermStructure>,
        expiry: Date,
        end: SwapEnd,
        volatility: Real,
        shift: Real,
        strike_and_nominal: Option<(Rate, Real)>,
    ) -> Result<SwaptionHelper> {
        let index = self.swap_base;
        let ibor_index: Arc<IborIndex> = Arc::new(index.ibor_index().clone());
        let floating_day_counter = ibor_index.day_counter().clone();
        let mut terms = SwaptionHelperTerms::new(
            SwaptionExpiry::On(expiry),
            end,
            ibor_index,
            index.fixed_leg_tenor(),
            index.day_counter().clone(),
            floating_day_counter,
        );
        terms.volatility_type = self.volatility.volatility_type();
        terms.shift = shift;
        if let Some((strike, nominal)) = strike_and_nominal {
            terms.strike = Some(strike);
            terms.nominal = nominal;
        }
        SwaptionHelper::from_terms(
            &terms,
            Arc::new(SimpleQuote::new(volatility)),
            curve,
            self.evaluation_date,
        )
    }

    /// The at-the-money swaption expiring and ending with the exotic one.
    fn at_the_money(
        &self,
        curve: &Arc<dyn YieldTermStructure>,
        expiry: Date,
        last_date: Date,
    ) -> Result<SwaptionHelper> {
        let years = self
            .volatility
            .day_counter()
            .year_fraction(self.swap_base.value_date(expiry)?, last_date);
        let tenor = months((years * 12.0).round());
        let section = self.volatility.smile_section(expiry, tenor, true)?;
        // any strike will do on a smile that does not know where the money is
        let volatility = section.volatility(section.atm_level().unwrap_or(0.03))?;
        self.helper(
            curve,
            expiry,
            SwapEnd::On(last_date),
            volatility,
            section.shift(),
            None,
        )
    }

    /// The swaption whose underlying is worth what the exotic one's is,
    /// around the centre of the model's state.
    fn matching(
        &self,
        curve: &Arc<dyn YieldTermStructure>,
        underlying: &impl ExoticUnderlying,
        expiry: Date,
        rebate: Option<(Real, Date)>,
    ) -> Result<SwaptionHelper> {
        let target = Greeks::of(|y| {
            let mut value = underlying.value(expiry, y)?;
            if let Some((amount, pay_date)) = rebate {
                value += amount * self.discounting.zerobond(self.model, pay_date, expiry, y)?;
            }
            Ok(value)
        })?;
        ql_require!(
            target.value != 0.0 || target.delta != 0.0 || target.gamma != 0.0,
            "(npv,delta,gamma) must have a positive norm"
        );
        // leave room for the dates of the swaps tried
        let max_maturity = self
            .volatility
            .day_counter()
            .year_fraction(expiry, Date::max_date().checked_add_days(-365)?);
        let cost = MatchCost {
            generator: self,
            swap_type: underlying.swap_type(),
            target,
            expiry,
            max_maturity,
        };
        let initial = Array::from(underlying.initial_guess(expiry)?.to_vec());
        let mut problem = Problem::new(&cost, &NoConstraint, initial);
        let end_criteria = EndCriteria::new(1000, Some(200), 1e-8, 1e-8, Some(1e-8))?;
        let outcome = LevenbergMarquardt::default().minimize(&mut problem, &end_criteria)?;
        ql_require!(
            !matches!(
                outcome,
                EndCriteriaType::None | EndCriteriaType::Unknown | EndCriteriaType::MaxIterations
            ),
            "optimizer returns error ({outcome})"
        );
        let solution = problem.current_value();

        let tenor = months((solution[1].abs() * 12.0).round().max(1.0));
        let section = self.volatility.smile_section(expiry, tenor, true)?;
        let shift = section.shift();
        let strike = solution[2].max(0.00001 - shift);
        // C++ floors the nominal before taking its absolute value, and so
        // gives a negative one, that of an opposite swap, as nearly zero
        let nominal = solution[0].abs().max(0.000_001);
        self.helper(
            curve,
            expiry,
            SwapEnd::After(tenor),
            section.volatility(strike)?,
            shift,
            Some((strike, nominal)),
        )
    }
}

#[expect(
    clippy::cast_possible_truncation,
    reason = "the dates of the swap would overflow first"
)]
fn months(number: Real) -> Period {
    Period::new(number as i32, TimeUnit::Months)
}

/// A value in the model's central state, and its derivatives.
#[derive(Debug, Clone, Copy)]
struct Greeks {
    value: Real,
    delta: Real,
    gamma: Real,
}

impl Greeks {
    fn of(value: impl Fn(Real) -> Result<Real>) -> Result<Self> {
        // the rounding errors leave the second derivative four or five digits;
        // a larger step sees the breaks of the splines that some engines
        // value the underlying with
        const H: Real = 0.0001;
        let (down, mid, up) = (value(-H)?, value(0.0)?, value(H)?);
        Ok(Self {
            value: mid,
            delta: (up - down) / (2.0 * H),
            gamma: (up - 2.0 * mid + down) / (H * H),
        })
    }
}

/// How far a standard swap is from the [`Greeks`] wanted.
struct MatchCost<'a, M> {
    generator: &'a BasketGenerator<'a, M>,
    swap_type: SwapType,
    target: Greeks,
    expiry: Date,
    max_maturity: Time,
}

/// The dates and accrual times of a standard swap.
struct SwapFlows {
    fixed: Vec<(Date, Time)>,
    floating: Vec<(Date, Date, Time)>,
}

impl<M: Gaussian1dModel> MatchCost<'_, M> {
    fn swap_flows(&self, months: i32) -> Result<SwapFlows> {
        let index = self
            .generator
            .swap_base
            .clone_with_tenor(Period::new(months, TimeUnit::Months));
        let swap = underlying_swap(&index, self.expiry, self.generator.evaluation_date)?;
        let fixed = swap
            .fixed_leg()
            .iter()
            .filter_map(|cf| cf.as_coupon())
            .map(|coupon| (coupon.date(), coupon.accrual_period()))
            .collect();
        let floating = swap
            .floating_leg()
            .iter()
            .filter_map(|cf| cf.as_floating_coupon())
            .map(|coupon| {
                Ok((
                    coupon.fixing_date()?,
                    coupon.date(),
                    coupon.accrual_period(),
                ))
            })
            .collect::<Result<_>>()?;
        Ok(SwapFlows { fixed, floating })
    }

    /// The value of paying `fixed_rate` in the swap.
    fn value(&self, flows: &SwapFlows, fixed_rate: Rate, y: Real) -> Result<Real> {
        let generator = self.generator;
        let curve = generator.swap_base.discounting_term_structure();
        let ibor_index = generator.swap_base.ibor_index();
        let expiry = Some(self.expiry);
        let discount = |date| generator.model.zerobond_date(date, expiry, y, curve);
        let mut value = 0.0;
        for &(pay_date, accrual_time) in &flows.fixed {
            value -= fixed_rate * accrual_time * discount(pay_date)?;
        }
        for &(fixing_date, pay_date, accrual_time) in &flows.floating {
            value += generator
                .model
                .forward_rate(fixing_date, expiry, y, ibor_index)?
                * accrual_time
                * discount(pay_date)?;
        }
        Ok(value)
    }
}

impl<M: Gaussian1dModel> CostFunction for MatchCost<'_, M> {
    fn values(&self, x: &Array) -> Result<Array> {
        let (signed_nominal, fixed_rate) = (x[0], x[2]);
        let nominal = match self.swap_type {
            SwapType::Payer => signed_nominal,
            SwapType::Receiver => -signed_nominal,
        };
        // between two whole numbers of months, a mix of the two swaps
        let exact = 12.0 * x[1].abs().min(self.max_maturity);
        let (whole, upper_weight) = if exact < 1.0 {
            (1.0, 0.0)
        } else {
            (exact.floor(), exact.fract())
        };
        #[expect(clippy::cast_possible_truncation, reason = "limited by max_maturity")]
        let whole = whole as i32;
        let (lower, upper) = (self.swap_flows(whole)?, self.swap_flows(whole + 1)?);
        let swap = Greeks::of(|y| {
            let mix = (1.0 - upper_weight) * self.value(&lower, fixed_rate, y)?
                + upper_weight * self.value(&upper, fixed_rate, y)?;
            Ok(nominal * mix)
        })?;
        let target = &self.target;
        Ok(Array::from(vec![
            (swap.value - target.value) / target.delta,
            (swap.delta - target.delta) / target.delta,
            (swap.gamma - target.gamma) / target.gamma,
        ]))
    }
}
