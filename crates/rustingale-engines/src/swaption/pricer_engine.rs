//! Swaption engines on a model's pricer
//! (`ql/pricingengines/swaption/{jamshidian,g2,gaussian1d,gaussian1djamshidian}swaptionengine`).

use rustingale_core::{Result, ql_require};
use rustingale_instruments::{
    Instrument, PricingEngine, SettlementMethod, SwapType, Swaption, SwaptionResults,
};
use rustingale_models::{
    G2SwaptionPricer, Gaussian1dJamshidianSwaptionPricer, Gaussian1dModel,
    Gaussian1dSwaptionPricer, JamshidianSwaptionPricer, SwaptionArguments, SwaptionPricer,
};
use rustingale_time::{Date, ExerciseType};

/// The model-side payer or receiver.
pub(super) const fn model_swap_type(swap_type: SwapType) -> rustingale_models::SwapType {
    match swap_type {
        SwapType::Payer => rustingale_models::SwapType::Payer,
        SwapType::Receiver => rustingale_models::SwapType::Receiver,
    }
}

/// A swaption as a model's pricer takes it, with its last exercise date.
pub(super) fn swaption_arguments(
    swaption: &Swaption,
    evaluation_date: Date,
) -> Result<SwaptionArguments> {
    let swap = swaption.underlying();
    SwaptionArguments::from_legs(
        model_swap_type(swap.swap_type()),
        swap.nominal()?,
        swap.spread(),
        swap.fixed_leg(),
        swap.floating_leg(),
        swaption.exercise().last_date()?,
        evaluation_date,
    )
}

pub(super) fn reject_par_yield_curve(swaption: &Swaption) -> Result<()> {
    ql_require!(
        swaption.settlement_method() != SettlementMethod::ParYieldCurve,
        "cash settled (ParYieldCurve) swaptions are not priced on a short-rate model"
    );
    Ok(())
}

/// Prices European swaptions with a short-rate model's pricer `P`. Only the
/// value is provided. A cash settlement on the par yield curve is refused.
///
/// The aliases below are QuantLib's engines; each is built from its pricer:
/// `JamshidianSwaptionEngine::new(JamshidianSwaptionPricer::new(model), today)`.
#[derive(Debug, Clone)]
pub struct SwaptionPricerEngine<P> {
    pricer: P,
    evaluation_date: Date,
}

impl<P: SwaptionPricer> SwaptionPricerEngine<P> {
    /// Engine on `pricer`, with the fixings known as of `evaluation_date`.
    pub const fn new(pricer: P, evaluation_date: Date) -> Self {
        Self {
            pricer,
            evaluation_date,
        }
    }

    /// The pricer.
    pub const fn pricer(&self) -> &P {
        &self.pricer
    }
}

impl<P: SwaptionPricer> PricingEngine<Swaption> for SwaptionPricerEngine<P> {
    type Results = SwaptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<SwaptionResults> {
        reject_par_yield_curve(swaption)?;
        ql_require!(
            swaption.exercise().exercise_type() == ExerciseType::European,
            "not a European option"
        );
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(SwaptionResults::default());
        }
        Ok(SwaptionResults {
            value: self
                .pricer
                .npv(&swaption_arguments(swaption, self.evaluation_date)?)?,
            ..SwaptionResults::default()
        })
    }
}

/// Jamshidian's decomposition on a one-factor affine model
/// (`QuantLib::JamshidianSwaptionEngine`). The swap must have no spread.
pub type JamshidianSwaptionEngine<M> = SwaptionPricerEngine<JamshidianSwaptionPricer<M>>;

/// Jamshidian's decomposition on a Gaussian one-factor model
/// (`QuantLib::Gaussian1dJamshidianSwaptionEngine`). The swap must have no
/// spread.
pub type Gaussian1dJamshidianSwaptionEngine<M> =
    SwaptionPricerEngine<Gaussian1dJamshidianSwaptionPricer<M>>;

/// The G2++ model's semi-analytic formula (`QuantLib::G2SwaptionEngine`),
/// which takes the swap to start on the exercise date. C++ refuses all cash
/// settlements.
pub type G2SwaptionEngine = SwaptionPricerEngine<G2SwaptionPricer>;

/// Prices European and Bermudan swaptions by integration over the state of a
/// Gaussian one-factor model (`QuantLib::Gaussian1dSwaptionEngine`).
///
/// The numerical settings, the discount curve and the exercise
/// probabilities, if wanted, are the pricer's.
#[derive(Debug)]
pub struct Gaussian1dSwaptionEngine<M> {
    pricer: Gaussian1dSwaptionPricer<M>,
    evaluation_date: Date,
}

impl<M: Gaussian1dModel + 'static> Gaussian1dSwaptionEngine<M> {
    /// Engine on `pricer`, with the fixings known as of `evaluation_date`.
    pub const fn new(pricer: Gaussian1dSwaptionPricer<M>, evaluation_date: Date) -> Self {
        Self {
            pricer,
            evaluation_date,
        }
    }

    /// The pricer.
    pub const fn pricer(&self) -> &Gaussian1dSwaptionPricer<M> {
        &self.pricer
    }
}

impl<M: Gaussian1dModel + 'static> PricingEngine<Swaption> for Gaussian1dSwaptionEngine<M> {
    type Results = SwaptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<SwaptionResults> {
        reject_par_yield_curve(swaption)?;
        let exercise = swaption.exercise();
        ql_require!(
            exercise.exercise_type() != ExerciseType::American,
            "American exercise is not supported"
        );
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(SwaptionResults::default());
        }
        let (value, exercise_probabilities) = self.pricer.price_swaption(
            &swaption_arguments(swaption, self.evaluation_date)?,
            exercise.dates(),
        )?;
        Ok(SwaptionResults {
            value,
            exercise_probabilities,
            ..SwaptionResults::default()
        })
    }
}
