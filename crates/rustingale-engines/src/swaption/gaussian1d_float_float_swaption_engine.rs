//! Swaptions on two floating legs on a Gaussian one-factor model
//! (`ql/pricingengines/swaption/gaussian1dfloatfloatswaptionengine.{hpp,cpp}`).

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::SwapIndex;
use rustingale_instruments::{
    FloatFloatFlow, FloatFloatFlowKind, FloatFloatSwap, FloatFloatSwaption,
    FloatFloatSwaptionResults, FloatingIndex, Instrument, PricingEngine, SettlementMethod,
    SwapType, SwaptionExercise,
};
use rustingale_models::{
    ExerciseProbabilities, ExerciseProbabilityKind, Gaussian1dDiscounting, Gaussian1dModel,
    Gaussian1dRollback, SwaptionHelper,
};
use rustingale_termstructures::SwaptionVolatilityStructure;
use rustingale_time::{Date, ExerciseType};

use super::basket_generation::{
    BasketGeneratingEngine, BasketGenerator, CalibrationBasketType, ExoticUnderlying, SwapGuess,
};
use super::gaussian1d_exotic_settings::Gaussian1dExoticSettings;

/// Prices European and Bermudan [`FloatFloatSwaption`]s by integration over
/// the state of a Gaussian one-factor model
/// (`QuantLib::Gaussian1dFloatFloatSwaptionEngine`).
///
/// A date exercises into the coupons that fix on or after it, and the
/// redemptions paid with them. The underlying's value is given too: that of
/// the coupons fixing after today, or today too if
/// [today's exercise is included](Self::with_todays_exercise).
#[derive(Debug)]
pub struct Gaussian1dFloatFloatSwaptionEngine<M> {
    model: Arc<RwLock<M>>,
    settings: Gaussian1dExoticSettings,
    include_todays_exercise: bool,
    evaluation_date: Date,
}

impl<M: Gaussian1dModel> Gaussian1dFloatFloatSwaptionEngine<M> {
    /// Engine on `model`, with the fixings known as of `evaluation_date`.
    pub const fn new(
        model: Arc<RwLock<M>>,
        settings: Gaussian1dExoticSettings,
        evaluation_date: Date,
    ) -> Self {
        Self {
            model,
            settings,
            include_todays_exercise: false,
            evaluation_date,
        }
    }

    /// Whether the option may still be exercised today (no).
    #[must_use]
    pub const fn with_todays_exercise(mut self, include: bool) -> Self {
        self.include_todays_exercise = include;
        self
    }
}

/// The swap and the option on it, valued on a date in a state of the model.
struct ConditionalSwap<'a, M> {
    model: &'a M,
    settings: &'a Gaussian1dExoticSettings,
    discounting: &'a Gaussian1dDiscounting,
    swap: &'a FloatFloatSwap,
    flows: [Vec<FloatFloatFlow>; 2],
    exercise: &'a SwaptionExercise,
}

/// What to find besides the underlying's value.
#[derive(Clone, Copy, PartialEq)]
enum OptionPart {
    Nothing,
    Value(Option<ExerciseProbabilityKind>),
}

impl<'a, M: Gaussian1dModel> ConditionalSwap<'a, M> {
    fn new(
        model: &'a M,
        settings: &'a Gaussian1dExoticSettings,
        discounting: &'a Gaussian1dDiscounting,
        swaption: &'a FloatFloatSwaption,
    ) -> Result<Self> {
        let swap = swaption.underlying();
        Ok(Self {
            model,
            settings,
            discounting,
            swap,
            flows: swap.flows()?,
            exercise: swaption.exercise(),
        })
    }

    const fn sign(&self) -> Real {
        match self.swap.swap_type() {
            SwapType::Payer => 1.0,
            SwapType::Receiver => -1.0,
        }
    }

    /// The fixing of `index` on `date`, the model being in the state `y`.
    fn fixing(&self, index: &FloatingIndex, date: Date, y: Real) -> Result<Rate> {
        let swap_rate = |index: &SwapIndex| self.model.swap_rate(date, Some(date), y, index, false);
        match index {
            FloatingIndex::Ibor(index) => self.model.forward_rate(date, Some(date), y, index),
            FloatingIndex::Cms(index) => swap_rate(index),
            FloatingIndex::CmsSpread(index) => Ok(index.combine(
                swap_rate(index.swap_index1())?,
                swap_rate(index.swap_index2())?,
            )),
        }
    }

    /// The value on `date` of the flows of leg `leg` fixing then.
    fn fixing_flows(&self, leg: usize, date: Date, y: Real) -> Result<Real> {
        let terms = [self.swap.leg1_terms(), self.swap.leg2_terms()];
        let mut value = 0.0;
        for flow in self.flows[leg].iter().filter(|f| f.fixing_date == date) {
            let amount = match flow.kind {
                FloatFloatFlowKind::Redemption(amount) => amount,
                FloatFloatFlowKind::Coupon {
                    nominal,
                    accrual_time,
                    gearing,
                    spread,
                    cap,
                    floor,
                } => {
                    let fixing = self.fixing(terms[leg].index(), date, y)?;
                    let mut rate = spread + gearing * fixing;
                    if let Some(cap) = cap {
                        rate = rate.min(cap);
                    }
                    if let Some(floor) = floor {
                        rate = rate.max(floor);
                    }
                    rate * nominal * accrual_time
                }
            };
            value += amount
                * self
                    .discounting
                    .zerobond(self.model, flow.pay_date, date, y)?;
        }
        Ok(value)
    }

    /// The values on `expiry`, in the state `y`, of the option and of the
    /// coupons fixing after it, or on it too if `include_expiry`.
    ///
    /// The dates to roll back to are those of the fixings and exercises;
    /// the Ibor rates could do without theirs, but it is simpler so.
    fn values(
        &self,
        expiry: Date,
        y: Real,
        include_expiry: bool,
        option: OptionPart,
    ) -> Result<FloatFloatSwaptionResults> {
        let (model, discounting) = (self.model, self.discounting);
        let curve = discounting.curve.as_ref();
        let time = |date| model.term_structure().time_from_reference(date).max(0.0);
        let counts = |date: Date| date > expiry || (include_expiry && date == expiry);

        let exercise_dates = self.exercise.exercise().dates();
        let first_exercise = exercise_dates.partition_point(|&d| !counts(d));
        let mut events: Vec<Date> = exercise_dates
            .iter()
            .copied()
            .chain(self.flows.iter().flatten().map(|flow| flow.fixing_date))
            .filter(|&date| counts(date))
            .collect();
        events.sort_unstable();
        events.dedup();

        let option_type = match self.swap.swap_type() {
            SwapType::Payer => OptionType::Call,
            SwapType::Receiver => OptionType::Put,
        };
        let rollback = Gaussian1dRollback::new(model, self.settings.integration, option_type)?;
        let mut probabilities = match option {
            OptionPart::Value(Some(kind)) => Some(ExerciseProbabilities::new(
                kind,
                exercise_dates.len() - first_exercise,
            )),
            _ => None,
        };
        let centre = [y];
        // the values divided by the numeraire, and the date they are on
        let (mut underlying, mut options) = (vec![0.0], vec![0.0]);
        let mut from = None;
        // the expiry comes last whether something happens on it or not
        if events.first() != Some(&expiry) {
            events.insert(0, expiry);
        }
        for &event in events.iter().rev() {
            let to = time(event);
            let states = if event > expiry {
                rollback.states()
            } else {
                &centre
            };
            if let Some(from) = from {
                underlying = rollback.roll_spreaded(&underlying, from, to, states, discounting)?;
                options = rollback.roll_spreaded(&options, from, to, states, discounting)?;
            } else {
                underlying = vec![0.0; states.len()];
                options = vec![0.0; states.len()];
            }
            if let Some(p) = &mut probabilities {
                let factor = from.map_or(1.0, |from| discounting.spread_factor(from - to));
                p.roll(&rollback, from, to, states, factor)?;
            }
            from = Some(to);
            if !counts(event) {
                continue;
            }
            let exercise = exercise_dates
                .iter()
                .position(|&d| d == event)
                .filter(|_| option != OptionPart::Nothing);
            let rebate = exercise.map_or(Ok(None), |i| self.exercise.rebate(i))?;
            for (k, &y) in states.iter().enumerate() {
                let numeraire = model.numeraire(to, y, curve)?;
                underlying[k] +=
                    (self.fixing_flows(1, event, y)? - self.fixing_flows(0, event, y)?) / numeraire;
                let Some(exercise) = exercise else { continue };
                let mut exercised = self.sign() * underlying[k];
                if let Some((amount, pay_date)) = rebate {
                    // C++ values the rebate in the central state, whatever
                    // the state, and on the model's curve
                    exercised +=
                        amount * discounting.zerobond(model, pay_date, event, y)? / numeraire;
                }
                if let Some(p) = &mut probabilities {
                    let unit = model.zerobond(to, 0.0, 0.0, curve)? * numeraire;
                    p.record(
                        exercise - first_exercise,
                        k,
                        exercised >= options[k],
                        1.0 / unit,
                    );
                }
                options[k] = options[k].max(exercised);
            }
        }
        let numeraire = model.numeraire(time(expiry), y, curve)?;
        Ok(FloatFloatSwaptionResults {
            value: options[0] * numeraire,
            underlying_value: self.sign() * underlying[0] * numeraire,
            exercise_probabilities: probabilities.map_or_else(Vec::new, |p| p.finish(numeraire)),
        })
    }
}

impl<M: Gaussian1dModel> ExoticUnderlying for ConditionalSwap<'_, M> {
    fn value(&self, expiry: Date, y: Real) -> Result<Real> {
        self.values(expiry, y, true, OptionPart::Nothing)
            .map(|results| results.underlying_value)
    }

    fn swap_type(&self) -> SwapType {
        self.swap.swap_type()
    }

    fn last_date(&self) -> Result<Date> {
        self.flows
            .iter()
            .filter_map(|flows| flows.last())
            .map(|flow| flow.pay_date)
            .max()
            .ok_or_else(|| QlError::InvalidArgument("no flows".into()))
    }

    /// The average nominal of leg 1, its periods weighted by the nominals,
    /// and a rate of 3%.
    fn initial_guess(&self, expiry: Date) -> Result<SwapGuess> {
        let (mut nominals, mut weighted_time, mut flows) = (0.0, 0.0, 0.0);
        for flow in self.flows[0].iter().filter(|f| f.reset_date >= expiry) {
            if let FloatFloatFlowKind::Coupon {
                nominal,
                accrual_time,
                ..
            } = flow.kind
            {
                nominals += nominal;
                weighted_time += nominal * accrual_time;
                flows += 1.0;
            }
        }
        ql_require!(
            nominals > 0.0,
            "sum of nominals on the first leg must be positive ({nominals})"
        );
        let average = nominals / flows;
        Ok([average, weighted_time / average, 0.03])
    }
}

impl<M: Gaussian1dModel + 'static> PricingEngine<FloatFloatSwaption>
    for Gaussian1dFloatFloatSwaptionEngine<M>
{
    type Results = FloatFloatSwaptionResults;

    fn calculate(&self, swaption: &FloatFloatSwaption) -> Result<FloatFloatSwaptionResults> {
        ql_require!(
            swaption.settlement_method() != SettlementMethod::ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with \
             Gaussian1dFloatFloatSwaptionEngine"
        );
        ql_require!(
            swaption.exercise().exercise().exercise_type() != ExerciseType::American,
            "American exercise is not supported"
        );
        let model = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        let today = model.term_structure().reference_date();
        if swaption.is_expired(today.max(self.evaluation_date))? {
            return Ok(FloatFloatSwaptionResults::default());
        }
        let discounting = self.settings.discounting()?;
        ConditionalSwap::new(&*model, &self.settings, &discounting, swaption)?.values(
            today,
            0.0,
            self.include_todays_exercise,
            OptionPart::Value(self.settings.probabilities),
        )
    }
}

impl<M: Gaussian1dModel> BasketGeneratingEngine<FloatFloatSwap>
    for Gaussian1dFloatFloatSwaptionEngine<M>
{
    fn calibration_basket(
        &self,
        swaption: &FloatFloatSwaption,
        standard_swap_base: &Arc<SwapIndex>,
        swaption_volatility: &dyn SwaptionVolatilityStructure,
        basket_type: CalibrationBasketType,
    ) -> Result<Vec<SwaptionHelper>> {
        let model = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        let discounting = self.settings.discounting()?;
        let swap = ConditionalSwap::new(&*model, &self.settings, &discounting, swaption)?;
        BasketGenerator {
            model: &*model,
            discounting: &discounting,
            evaluation_date: self.evaluation_date,
            swap_base: standard_swap_base,
            volatility: swaption_volatility,
        }
        .basket(&swap, swaption.exercise(), basket_type)
    }
}
