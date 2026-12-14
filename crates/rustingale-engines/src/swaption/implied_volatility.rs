//! The implied volatility of a swaption (`Swaption::impliedVolatility`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Volatility, ql_require};
use rustingale_instruments::{Instrument, Swaption, SwaptionPriceType};
use rustingale_math::solvers1d::NewtonSafe;
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, ExerciseType};

use super::{BachelierSwaptionEngine, BlackSwaptionEngine};

/// The solver settings of [`swaption_implied_volatility`], with C++'s
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SwaptionImpliedVolatility {
    /// The first guess.
    pub guess: Volatility,
    /// The accuracy on the volatility (1e-4).
    pub accuracy: Real,
    /// The most evaluations (100).
    pub max_evaluations: Size,
    /// The lowest volatility (1e-7).
    pub min_vol: Volatility,
    /// The highest volatility (4).
    pub max_vol: Volatility,
    /// Shifted lognormal (Black) or normal (Bachelier).
    pub vol_type: VolatilityType,
    /// The Black displacement (0).
    pub displacement: Real,
    /// Whether the target price is spot or forward (spot).
    pub price_type: SwaptionPriceType,
}

impl SwaptionImpliedVolatility {
    /// Settings from `guess` with C++'s defaults.
    pub const fn new(guess: Volatility) -> Self {
        Self {
            guess,
            accuracy: 1.0e-4,
            max_evaluations: 100,
            min_vol: 1.0e-7,
            max_vol: 4.0,
            vol_type: VolatilityType::ShiftedLognormal,
            displacement: 0.0,
            price_type: SwaptionPriceType::Spot,
        }
    }
}

/// The constant volatility (on Actual/365 Fixed) at which `swaption` is
/// worth `price` on `discount_curve`, by Newton steps on its vega within
/// the bracket. A forward price is discounted from the exercise date.
///
/// # Errors
/// Returns "instrument expired", "not a European option", or an error if
/// the solver does not bracket or converge.
pub fn swaption_implied_volatility(
    swaption: &Swaption,
    price: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    settings: SwaptionImpliedVolatility,
    evaluation_date: Date,
) -> Result<Volatility> {
    ql_require!(!swaption.is_expired(evaluation_date)?, "instrument expired");
    let exercise = swaption.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::European,
        "not a European option"
    );
    let target = match settings.price_type {
        SwaptionPriceType::Spot => price,
        SwaptionPriceType::Forward => price * discount_curve.discount(exercise.date(0)?, false)?,
    };
    // the underlying's forward and annuity do not depend on the vol
    let dc = DayCounter::new(Actual365Fixed::new());
    let curve = || Arc::clone(discount_curve);
    let black = |vol| {
        BlackSwaptionEngine::new(
            curve(),
            vol,
            dc.clone(),
            settings.displacement,
            evaluation_date,
        )
    };
    let bachelier = |vol| BachelierSwaptionEngine::new(curve(), vol, dc.clone(), evaluation_date);
    let underlying = match settings.vol_type {
        VolatilityType::ShiftedLognormal => black(settings.guess).underlying(swaption)?,
        VolatilityType::Normal => bachelier(settings.guess).underlying(swaption)?,
        other => {
            return Err(QlError::InvalidArgument(format!(
                "unknown VolatilityType ({other:?})"
            )));
        }
    };
    let value_and_vega = |vol: Volatility| -> Result<(Real, Real)> {
        let results = if settings.vol_type == VolatilityType::Normal {
            bachelier(vol).price(&underlying)?
        } else {
            black(vol).price(&underlying)?
        };
        Ok((results.value - target, results.vega))
    };
    let mut solver = NewtonSafe::new();
    solver.set_max_evaluations(settings.max_evaluations);
    solver.solve_fn_with_bracket(
        |x| value_and_vega(x).map_or(f64::NAN, |(f, _)| f),
        |x| value_and_vega(x).map_or(f64::NAN, |(_, vega)| vega),
        settings.accuracy,
        settings.guess,
        settings.min_vol,
        settings.max_vol,
    )
}
