//! What the least-squares Monte Carlo engines share
//! (`ql/pricingengines/mclongstaffschwartzengine.hpp`).

use rustingale_core::{BigNatural, DiscountFactor, Result, Size, Time, ql_require};
use rustingale_methods::montecarlo::PolynomialType;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, Exercise, ExerciseType, TimeGrid};

use crate::mc_simulation::McTimeSteps;

/// Calibration paths when none are asked for (C++
/// `MCLongstaffSchwartzEngine`'s default).
pub(crate) const DEFAULT_CALIBRATION_SAMPLES: Size = 2048;

/// The calibration seed QuantLib 1.44 uses whatever the pricing seed.
/// `MCLongstaffSchwartzEngine` means to use the pricing seed plus
/// 1768237423 (0 staying 0), but it tests its `Null<Size>()` default
/// against `Null<Real>()`, which never match, so the default itself,
/// `Null<Size>()` (the largest `int`), is the seed.
pub(crate) const CALIBRATION_SEED: BigNatural = 2_147_483_647;

/// Checks that the American engines regress on this family.
pub(crate) fn check_polynomial_type(polynomial_type: PolynomialType) -> Result<()> {
    ql_require!(
        matches!(
            polynomial_type,
            PolynomialType::Monomial
                | PolynomialType::Laguerre
                | PolynomialType::Hermite
                | PolynomialType::Hyperbolic
                | PolynomialType::Chebyshev2nd
        ),
        "insufficient polynomial type"
    );
    Ok(())
}

/// The simulation's grid through the exercise times: the last date for
/// American exercise, every future date for Bermudan (C++
/// `MCLongstaffSchwartzEngine::timeGrid`).
pub(crate) fn early_exercise_grid(
    exercise: &Exercise,
    time_steps: McTimeSteps,
    time: impl Fn(Date) -> Result<Time>,
) -> Result<TimeGrid> {
    let mut times: Vec<Time> = Vec::new();
    if exercise.exercise_type() == ExerciseType::American {
        times.push(time(exercise.last_date()?)?);
    } else {
        for &date in exercise.dates() {
            let t = time(date)?;
            if t > 0.0 {
                times.push(t);
            }
        }
    }
    time_steps.grid_through(times)
}

/// The discount factor over each step of `grid`.
pub(crate) fn step_discounts(
    risk_free_rate: &dyn YieldTermStructure,
    grid: &TimeGrid,
) -> Result<Vec<DiscountFactor>> {
    let mut discounts = Vec::with_capacity(grid.len() - 1);
    let mut previous = risk_free_rate.discount_time(grid[0], false)?;
    for i in 1..grid.len() {
        let next = risk_free_rate.discount_time(grid[i], false)?;
        discounts.push(next / previous);
        previous = next;
    }
    Ok(discounts)
}
