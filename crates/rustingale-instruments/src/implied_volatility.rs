//! Implied volatility by root finding
//! (`ql/instruments/impliedvolatility.{hpp,cpp}`, `ImpliedVolatilityHelper::calculate`).

use rustingale_core::{QlError, Real, Result, Size, Volatility};
use rustingale_math::solvers1d::Brent;

/// The volatility in `[min_vol, max_vol]` at which `price(vol)` equals
/// `target_value`, found with Brent's method from the midpoint guess.
///
/// `price` prices the instrument at a given flat volatility, typically by building
/// an engine on a market whose Black vol is that constant. C++ instead mutates a
/// shared `SimpleQuote` that a cloned process observes.
///
/// C++ defaults: `min_vol = 1e-7`, `max_vol = 4.0`.
///
/// # Errors
/// Returns an error if the root is not bracketed, the solver does not converge in
/// `max_evaluations`, or `price` fails.
pub fn implied_volatility<F>(
    target_value: Real,
    accuracy: Real,
    max_evaluations: Size,
    min_vol: Volatility,
    max_vol: Volatility,
    mut price: F,
) -> Result<Volatility>
where
    F: FnMut(Volatility) -> Result<Real>,
{
    let mut failure: Option<QlError> = None;
    let mut solver = Brent::new();
    solver.set_max_evaluations(max_evaluations);
    let guess = Real::midpoint(min_vol, max_vol);
    let result = solver.solve_with_bracket(
        |vol| match price(vol) {
            Ok(value) => value - target_value,
            Err(e) => {
                failure.get_or_insert(e);
                Real::NAN
            }
        },
        accuracy,
        guess,
        min_vol,
        max_vol,
    );
    match failure {
        Some(e) => Err(e),
        None => result,
    }
}
