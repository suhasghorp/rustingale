//! Black engine for options on credit default swaps
//! (`ql/experimental/credit/blackcdsoptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Real, Result, Size, Volatility, ql_require};
use rustingale_engines::MidPointCdsEngine;
use rustingale_instruments::{
    CreditDefaultSwap, CreditDefaultSwapResults, Instrument, PricingEngine, ProtectionSide,
};
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

use super::cds_option::{CdsOption, CdsOptionResults};

/// An engine for the underlying swap.
type SwapEngine =
    dyn PricingEngine<CreditDefaultSwap, Results = CreditDefaultSwapResults> + Send + Sync;

/// Prices options on credit default swaps with Black's formula on the fair
/// spread, with the risky annuity as discount
/// (`QuantLib::BlackCdsOptionEngine`).
///
/// C++ reads the forward and the annuity from the underlying, priced with
/// its own engine. Here this engine prices the underlying, with a
/// [`MidPointCdsEngine`] on the same curves unless
/// [`with_swap_engine`](Self::with_swap_engine) gives another.
#[derive(Clone)]
pub struct BlackCdsOptionEngine {
    probability: Arc<dyn DefaultProbabilityTermStructure>,
    recovery_rate: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    volatility: Volatility,
    evaluation_date: Date,
    swap_engine: Arc<SwapEngine>,
}

impl std::fmt::Debug for BlackCdsOptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackCdsOptionEngine")
            .field("recovery_rate", &self.recovery_rate)
            .field("volatility", &self.volatility)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BlackCdsOptionEngine {
    /// Engine on the default `probability`, `recovery_rate` and
    /// `discount_curve`, with the `volatility` of the fair spread, as of
    /// `evaluation_date`.
    pub fn new(
        probability: Arc<dyn DefaultProbabilityTermStructure>,
        recovery_rate: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        evaluation_date: Date,
    ) -> Self {
        let swap_engine = Arc::new(MidPointCdsEngine::new(
            Arc::clone(&probability),
            recovery_rate,
            Arc::clone(&discount_curve),
            evaluation_date,
        ));
        Self {
            probability,
            recovery_rate,
            discount_curve,
            volatility,
            evaluation_date,
            swap_engine,
        }
    }

    /// Prices the underlying with `engine`.
    #[must_use]
    pub fn with_swap_engine(mut self, engine: Arc<SwapEngine>) -> Self {
        self.swap_engine = engine;
        self
    }

    /// What does not depend on the volatility.
    fn terms(&self, option: &CdsOption) -> Result<BlackTerms> {
        let swap = option.underlying();
        let priced = self.swap_engine.calculate(swap)?;
        let forward = priced.fair_spread()?;
        let strike = swap.running_spread();
        ql_require!(strike != 0.0, "the underlying has no running spread");
        let exercise_date = option.exercise().last_date()?;
        let curve = self.discount_curve.as_ref();
        let payer = swap.side() == ProtectionSide::Buyer;
        // a payer that does not knock out is paid the protection up front
        let front_end_protection = if payer && !option.knocks_out() {
            swap.notional()
                * (1.0 - self.recovery_rate)
                * self.probability.default_probability(exercise_date, false)?
                * curve.discount(exercise_date, false)?
        } else {
            0.0
        };
        Ok(BlackTerms {
            option_type: if payer {
                OptionType::Call
            } else {
                OptionType::Put
            },
            strike,
            forward,
            annuity: (priced.coupon_leg_npv / strike).abs(),
            time: curve
                .day_counter()
                .year_fraction(curve.reference_date(), exercise_date),
            front_end_protection,
        })
    }
}

/// The arguments of Black's formula but the volatility, and the protection
/// up to the exercise.
struct BlackTerms {
    option_type: OptionType,
    strike: Real,
    forward: Real,
    annuity: Real,
    time: Real,
    front_end_protection: Real,
}

impl BlackTerms {
    fn value(&self, volatility: Volatility) -> Result<Real> {
        Ok(black_formula(
            self.option_type,
            self.strike,
            self.forward,
            volatility * self.time.sqrt(),
            self.annuity,
            0.0,
        )? + self.front_end_protection)
    }
}

impl PricingEngine<CdsOption> for BlackCdsOptionEngine {
    type Results = CdsOptionResults;

    fn calculate(&self, option: &CdsOption) -> Result<CdsOptionResults> {
        if option.is_expired(self.evaluation_date)? {
            return Ok(CdsOptionResults::default());
        }
        let terms = self.terms(option)?;
        Ok(CdsOptionResults {
            value: terms.value(self.volatility)?,
            risky_annuity: terms.annuity,
            atm_rate: terms.forward,
        })
    }
}

/// The solver settings of [`cds_option_implied_volatility`], with C++'s
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CdsOptionImpliedVolatility {
    /// The first guess (0.1).
    pub guess: Volatility,
    /// The accuracy on the volatility (1e-4).
    pub accuracy: Real,
    /// The most evaluations (100).
    pub max_evaluations: Size,
    /// The lowest volatility (1e-7).
    pub min_vol: Volatility,
    /// The highest volatility (4).
    pub max_vol: Volatility,
}

impl Default for CdsOptionImpliedVolatility {
    fn default() -> Self {
        Self {
            guess: 0.10,
            accuracy: 1.0e-4,
            max_evaluations: 100,
            min_vol: 1.0e-7,
            max_vol: 4.0,
        }
    }
}

/// The volatility at which `engine` gives `option` the value `price`,
/// whatever the engine's own volatility (`CdsOption::impliedVolatility`).
///
/// # Errors
/// Returns "instrument expired", or an error if the underlying cannot be
/// priced or the solver does not bracket or converge.
pub fn cds_option_implied_volatility(
    option: &CdsOption,
    price: Real,
    engine: &BlackCdsOptionEngine,
    settings: CdsOptionImpliedVolatility,
) -> Result<Volatility> {
    ql_require!(
        !option.is_expired(engine.evaluation_date)?,
        "instrument expired"
    );
    let terms = engine.terms(option)?;
    Brent::new()
        .with_max_evaluations(settings.max_evaluations)
        .solve_with_bracket(
            |vol| terms.value(vol).map_or(Real::NAN, |value| value - price),
            settings.accuracy,
            settings.guess,
            settings.min_vol,
            settings.max_vol,
        )
}
