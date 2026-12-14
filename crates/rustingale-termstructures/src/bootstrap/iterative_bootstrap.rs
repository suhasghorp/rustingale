//! Universal iterative piecewise term-structure bootstrapper matching
//! `ql/termstructures/iterativebootstrap.hpp`.

use crate::bootstrap::helper::{BootstrapHelper, sort_helpers_by_pillar};
use crate::bootstrap::traits::{BootstrapTraits, BootstrappableCurve};
use rustingale_core::{QlError, Real, Result, Size, ql_require};
use rustingale_math::solvers1d::{Brent, FiniteDifferenceNewtonSafe};
use rustingale_time::Date;
use std::cell::Cell;

/// Formats a 1-based index as an English ordinal (`1st`, `2nd`, `3rd`, `4th`, ...).
pub(crate) fn format_ordinal(n: usize) -> String {
    let mod100 = n % 100;
    let suffix = if (11..=13).contains(&mod100) {
        "th"
    } else {
        match n % 10 {
            1 => "st",
            2 => "nd",
            3 => "rd",
            _ => "th",
        }
    };
    format!("{n}{suffix}")
}

/// Searches `[x_min, x_max]` in `steps` uniform increments for the value minimizing
/// `|error(x)|`, matching `QuantLib::detail::dontThrowFallback`.
fn dont_throw_fallback<F>(mut error: F, mut x_min: Real, x_max: Real, steps: usize) -> Result<Real>
where
    F: FnMut(Real) -> Real,
{
    ql_require!(
        x_min < x_max,
        "expected x_min ({x_min}) to be less than x_max ({x_max})"
    );
    ql_require!(steps > 0, "dont_throw_steps must be positive");

    let mut result = x_min;
    let mut min_error = error(x_min).abs();
    if min_error.is_nan() {
        min_error = Real::INFINITY;
    }

    let step_size = (x_max - x_min) / (steps as Real);
    for _ in 0..steps {
        x_min += step_size;
        let abs_error = error(x_min).abs();
        if abs_error < min_error {
            result = x_min;
            min_error = abs_error;
        }
    }

    Ok(result)
}

/// Universal piecewise term-structure bootstrapper (`QuantLib::IterativeBootstrap`).
///
/// Bootstraps pillar values sequentially from earliest to latest maturity, iterating
/// to global self-consistency when the interpolator is global or when a helper's
/// `latest_relevant_date` exceeds its `pillar_date`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct IterativeBootstrap {
    accuracy: Option<Real>,
    min_value: Option<Real>,
    max_value: Option<Real>,
    max_attempts: Size,
    max_factor: Real,
    min_factor: Real,
    dont_throw: bool,
    dont_throw_steps: Size,
    max_evaluations: Size,
}

impl Default for IterativeBootstrap {
    fn default() -> Self {
        Self {
            accuracy: None,
            min_value: None,
            max_value: None,
            max_attempts: 1,
            max_factor: 2.0,
            min_factor: 2.0,
            dont_throw: false,
            dont_throw_steps: 10,
            max_evaluations: rustingale_math::solvers1d::MAX_FUNCTION_EVALUATIONS,
        }
    }
}

impl IterativeBootstrap {
    /// Creates an `IterativeBootstrap` with default configuration.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an `IterativeBootstrap` with all parameters specified.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_params(
        accuracy: Option<Real>,
        min_value: Option<Real>,
        max_value: Option<Real>,
        max_attempts: Size,
        max_factor: Real,
        min_factor: Real,
        dont_throw: bool,
        dont_throw_steps: Size,
        max_evaluations: Size,
    ) -> Result<Self> {
        ql_require!(
            max_factor >= 1.0,
            "expected max_factor >= 1.0, got {max_factor}"
        );
        ql_require!(
            min_factor >= 1.0,
            "expected min_factor >= 1.0, got {min_factor}"
        );
        ql_require!(max_attempts >= 1, "expected max_attempts >= 1");
        Ok(Self {
            accuracy,
            min_value,
            max_value,
            max_attempts,
            max_factor,
            min_factor,
            dont_throw,
            dont_throw_steps,
            max_evaluations,
        })
    }

    /// Sets the bootstrap convergence accuracy override.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = Some(accuracy);
        self
    }

    /// Sets an explicit initial lower bound override for root bracketing.
    #[must_use]
    pub const fn with_min_value(mut self, min_value: Real) -> Self {
        self.min_value = Some(min_value);
        self
    }

    /// Sets an explicit initial upper bound override for root bracketing.
    #[must_use]
    pub const fn with_max_value(mut self, max_value: Real) -> Self {
        self.max_value = Some(max_value);
        self
    }

    /// Sets the maximum number of bracketing attempts per pillar.
    #[must_use]
    pub const fn with_max_attempts(mut self, max_attempts: Size) -> Self {
        self.max_attempts = max_attempts;
        self
    }

    /// Sets the factor used to widen the upper bound on retry (`>= 1.0`).
    #[must_use]
    pub const fn with_max_factor(mut self, max_factor: Real) -> Self {
        self.max_factor = max_factor;
        self
    }

    /// Sets the factor used to widen/shrink the lower bound on retry (`>= 1.0`).
    #[must_use]
    pub const fn with_min_factor(mut self, min_factor: Real) -> Self {
        self.min_factor = min_factor;
        self
    }

    /// Enables or disables fallback mode when a pillar root cannot be bracketed or solved.
    #[must_use]
    pub const fn with_dont_throw(mut self, dont_throw: bool) -> Self {
        self.dont_throw = dont_throw;
        self
    }

    /// Sets the grid step count for `dont_throw` fallback search.
    #[must_use]
    pub const fn with_dont_throw_steps(mut self, steps: Size) -> Self {
        self.dont_throw_steps = steps;
        self
    }

    /// Sets the maximum solver function evaluations per pillar.
    #[must_use]
    pub const fn with_max_evaluations(mut self, max_evaluations: Size) -> Self {
        self.max_evaluations = max_evaluations;
        self
    }

    /// Bootstraps `curve` against `helpers` using `traits`.
    ///
    /// Sorts `helpers` by pillar date, skips expired helpers, builds the curve grid,
    /// and solves for each pillar iteratively.
    pub fn bootstrap<C, T, H>(&self, curve: &mut C, traits: &T, helpers: &mut [H]) -> Result<()>
    where
        C: BootstrappableCurve + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
        H: BootstrapHelper<C::Target>,
    {
        self.bootstrap_with_initial(curve, traits, helpers, false)
    }

    /// Bootstraps `curve`, optionally reusing existing nodal values on `curve` as an
    /// initial guess (`valid_curve_guess`). If solving with `valid_curve_guess == true`
    /// fails, automatically retries from scratch with `valid_curve_guess == false`.
    #[expect(
        clippy::too_many_lines,
        reason = "faithful port of QuantLib IterativeBootstrap::calculate"
    )]
    pub fn bootstrap_with_initial<C, T, H>(
        &self,
        curve: &mut C,
        traits: &T,
        helpers: &mut [H],
        valid_curve_guess: bool,
    ) -> Result<()>
    where
        C: BootstrappableCurve + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
        H: BootstrapHelper<C::Target>,
    {
        ql_require!(
            self.max_factor >= 1.0,
            "expected max_factor >= 1.0, got {}",
            self.max_factor
        );
        ql_require!(
            self.min_factor >= 1.0,
            "expected min_factor >= 1.0, got {}",
            self.min_factor
        );
        let n = helpers.len();
        ql_require!(n > 0, "no bootstrap helpers given");

        sort_helpers_by_pillar(helpers);

        let first_date = traits.initial_date(curve);
        ql_require!(
            helpers[n - 1].pillar_date() > first_date,
            "all instruments expired"
        );

        let mut first_alive_helper = 0usize;
        while helpers[first_alive_helper].pillar_date() <= first_date {
            first_alive_helper += 1;
        }
        let alive = n - first_alive_helper;
        let nodes = alive + 1;
        let required_points = curve.interpolator_required_points();
        ql_require!(
            nodes >= required_points,
            "not enough alive instruments: {alive} provided, {} required",
            required_points.saturating_sub(1)
        );

        let mut dates: Vec<Date> = Vec::with_capacity(nodes);
        let mut times = Vec::with_capacity(nodes);
        dates.push(first_date);
        times.push(curve.time_from_reference(first_date));

        let mut max_date = first_date;
        let mut loop_required = curve.interpolator_is_global();

        for (offset, helper) in helpers[first_alive_helper..].iter().enumerate() {
            let pillar = helper.pillar_date();
            let prev_pillar = dates[dates.len() - 1];
            ql_require!(
                prev_pillar != pillar,
                "more than one instrument with pillar {pillar}"
            );

            let latest_relevant = helper.latest_relevant_date();
            ql_require!(
                latest_relevant > max_date,
                "{} instrument (pillar: {pillar}) has latest_relevant_date ({latest_relevant}) before or equal to previous instrument's latest_relevant_date ({max_date})",
                format_ordinal(first_alive_helper + offset + 1)
            );
            max_date = pillar.max(latest_relevant);
            if pillar < latest_relevant {
                loop_required = true;
            }

            dates.push(pillar);
            times.push(curve.time_from_reference(pillar));
        }

        // Validate all alive helper quotes eagerly before mutating the curve grid.
        for (offset, helper) in helpers[first_alive_helper..].iter().enumerate() {
            if !helper.is_valid_quote() {
                return Err(QlError::InvalidQuote(format!(
                    "{} instrument (maturity: {}, pillar: {}) has an invalid quote",
                    format_ordinal(first_alive_helper + offset + 1),
                    helper.maturity_date(),
                    helper.pillar_date()
                )));
            }
        }

        let reuse_data = valid_curve_guess && curve.data().len() == nodes;
        let initial_data = if reuse_data {
            curve.data().to_vec()
        } else {
            vec![traits.initial_value(curve); nodes]
        };

        curve.set_grid(dates, times, initial_data);
        curve.set_max_date(max_date);
        if reuse_data {
            curve.setup_prefix_interpolation(nodes, false)?;
            curve.update_interpolation()?;
        }

        let accuracy = self.accuracy.unwrap_or_else(|| curve.accuracy());
        let max_iterations = traits.max_iterations().saturating_sub(1);

        let mut first_solver = Brent::new();
        first_solver.set_max_evaluations(self.max_evaluations);
        let mut solver = FiniteDifferenceNewtonSafe::new();
        solver.set_max_evaluations(self.max_evaluations);

        let mut valid_data = reuse_data;
        let mut previous_data = Vec::new();

        for iteration in 0usize.. {
            if loop_required && valid_data {
                previous_data = curve.data().to_vec();
            }

            let mut min_values = vec![None; nodes];
            let mut max_values = vec![None; nodes];
            let mut attempts = vec![1usize; nodes];

            let mut i = 1usize;
            while i <= alive {
                let j = first_alive_helper + i - 1;
                let (mut min, mut max) =
                    if let (Some(mn), Some(mx)) = (min_values[i], max_values[i]) {
                        let new_min = if mn < 0.0 {
                            mn * self.min_factor
                        } else {
                            mn / self.min_factor
                        };
                        let new_max = if mx > 0.0 {
                            mx * self.max_factor
                        } else {
                            mx / self.max_factor
                        };
                        (new_min, new_max)
                    } else {
                        let mn = self.min_value.unwrap_or_else(|| {
                            traits.min_value_after(i, curve, valid_data, first_alive_helper)
                        });
                        let mx = self.max_value.unwrap_or_else(|| {
                            traits.max_value_after(i, curve, valid_data, first_alive_helper)
                        });
                        (mn, mx)
                    };
                min_values[i] = Some(min);
                max_values[i] = Some(max);

                if min >= max {
                    let span = (min.abs() + max.abs()).max(1.0) * 0.1;
                    min -= span;
                    max += span;
                    min_values[i] = Some(min);
                    max_values[i] = Some(max);
                }

                let mut guess = traits.guess(i, curve, valid_data, first_alive_helper)?;
                if guess >= max {
                    guess = max - (max - min) / 5.0;
                } else if guess <= min {
                    guess = min + (max - min) / 5.0;
                }

                if !valid_data && curve.setup_prefix_interpolation(i + 1, false).is_err() {
                    if !curve.interpolator_is_global() {
                        curve.setup_prefix_interpolation(i + 1, false)?;
                    }
                    curve.setup_prefix_interpolation(i + 1, true)?;
                }

                let helper = &helpers[j];
                let solve_result = {
                    let curve_cell = std::cell::RefCell::new(&mut *curve);
                    let last_err: Cell<Option<QlError>> = Cell::new(None);
                    let eval_fn = |g: Real| -> Real {
                        let mut c = curve_cell.borrow_mut();
                        traits.update_guess(c.data_mut(), g, i);
                        if let Err(e) = c.update_interpolation() {
                            last_err.set(Some(e));
                            return Real::NAN;
                        }
                        match helper.quote_error(c.as_target()) {
                            Ok(err_val) => {
                                last_err.set(None);
                                err_val
                            }
                            Err(e) => {
                                last_err.set(Some(e));
                                Real::NAN
                            }
                        }
                    };
                    let res = if valid_data {
                        solver.solve_with_bracket(eval_fn, accuracy, guess, min, max)
                    } else {
                        first_solver.solve_with_bracket(eval_fn, accuracy, guess, min, max)
                    };
                    (res, last_err.into_inner())
                };

                match solve_result {
                    (Ok(root), None) => {
                        // Ensure curve is left exactly at `root`
                        traits.update_guess(curve.data_mut(), root, i);
                        curve.update_interpolation()?;
                        i += 1;
                    }
                    (solve_res, inner_err) => {
                        if reuse_data {
                            // Previous curve state was a bad guess; retry from scratch.
                            return self.bootstrap_with_initial(curve, traits, helpers, false);
                        }
                        if attempts[i] < self.max_attempts {
                            attempts[i] += 1;
                            continue;
                        }
                        if self.dont_throw {
                            let curve_cell = std::cell::RefCell::new(&mut *curve);
                            let fallback_val = dont_throw_fallback(
                                |g: Real| -> Real {
                                    let mut c = curve_cell.borrow_mut();
                                    traits.update_guess(c.data_mut(), g, i);
                                    if c.update_interpolation().is_err() {
                                        return Real::INFINITY;
                                    }
                                    helper.quote_error(c.as_target()).unwrap_or(Real::INFINITY)
                                },
                                min,
                                max,
                                self.dont_throw_steps,
                            )?;
                            traits.update_guess(curve.data_mut(), fallback_val, i);
                            curve.update_interpolation()?;
                            i += 1;
                        } else {
                            let reason = match (inner_err, solve_res) {
                                (Some(e), _) | (_, Err(e)) => e.to_string(),
                                (None, Ok(_)) => "unknown solver error".to_string(),
                            };
                            return Err(QlError::NotConverged(format!(
                                "{} iteration: failed at {} alive instrument, pillar {}, maturity {}, reference date {}: {reason}",
                                format_ordinal(iteration + 1),
                                format_ordinal(i),
                                helper.pillar_date(),
                                helper.maturity_date(),
                                curve.dates()[0]
                            )));
                        }
                    }
                }
            }

            if !loop_required {
                break;
            }

            let mut change = 0.0_f64;
            if valid_data {
                for (&cur, &prev) in curve.data()[1..=alive]
                    .iter()
                    .zip(previous_data[1..=alive].iter())
                {
                    change = change.max((cur - prev).abs());
                }
                if change <= accuracy {
                    break;
                }
            }

            if iteration == max_iterations {
                if self.dont_throw {
                    break;
                }
                return Err(QlError::NotConverged(format!(
                    "convergence not reached after {iteration} iterations; last improvement {change}, required accuracy {accuracy}"
                )));
            }

            valid_data = true;
        }

        Ok(())
    }
}
