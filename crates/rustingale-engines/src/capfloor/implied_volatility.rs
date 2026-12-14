//! The implied volatility of a cap or floor (`CapFloor::impliedVolatility`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Volatility, ql_require};
use rustingale_instruments::{CapFloor, Instrument, PricingEngine};
use rustingale_math::solvers1d::NewtonSafe;
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::volatility::VolatilityType;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};

use super::{BachelierCapFloorEngine, BlackCapFloorEngine};

/// The solver settings of [`cap_floor_implied_volatility`], with C++'s
/// defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CapFloorImpliedVolatility {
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
}

impl CapFloorImpliedVolatility {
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
        }
    }
}

/// The constant volatility (on Actual/365 Fixed) at which `cap_floor` is
/// worth `target_value` on `discount_curve`, by Newton steps on its vega
/// within the bracket.
///
/// # Errors
/// Returns "instrument expired" for an expired cap or floor, or an error
/// if the solver does not bracket or converge.
pub fn cap_floor_implied_volatility(
    cap_floor: &CapFloor,
    target_value: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    settings: CapFloorImpliedVolatility,
    evaluation_date: Date,
) -> Result<Volatility> {
    ql_require!(
        !cap_floor.is_expired(evaluation_date)?,
        "instrument expired"
    );
    let value_and_vega = |vol: Volatility| -> Result<(Real, Real)> {
        let dc = DayCounter::new(Actual365Fixed::new());
        let results = match settings.vol_type {
            VolatilityType::ShiftedLognormal => BlackCapFloorEngine::new(
                Arc::clone(discount_curve),
                vol,
                dc,
                settings.displacement,
                evaluation_date,
            )
            .calculate(cap_floor)?,
            VolatilityType::Normal => {
                BachelierCapFloorEngine::new(Arc::clone(discount_curve), vol, dc, evaluation_date)
                    .calculate(cap_floor)?
            }
            other => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown VolatilityType ({other:?})"
                )));
            }
        };
        Ok((results.value - target_value, results.vega))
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
