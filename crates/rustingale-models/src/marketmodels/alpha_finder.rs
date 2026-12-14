//! Alpha-form volatility deformations and the solver that fits them to a caplet
//! (`ql/models/marketmodels/models/alphaform.hpp`, `alphaformconcrete.{hpp,cpp}` and
//! `alphafinder.{hpp,cpp}`).

use std::f64::consts::FRAC_PI_2;
use std::fmt;

use rustingale_core::{Real, Size, Time, Volatility};
use rustingale_math::functions::Quadratic;

/// A one-parameter family of per-step volatility multipliers $g_\alpha(i)$
/// (`QuantLib::AlphaForm`).
///
/// The C++ class stores `alpha` and is mutated with `setAlpha`; here `alpha` is an
/// argument, so a form is an immutable function.
pub trait AlphaForm: Send + Sync + fmt::Debug {
    /// Multiplier $g_\alpha(i)$ for step `i`.
    fn value(&self, alpha: Real, i: Size) -> Real;
}

/// $g_\alpha(i) = 1 / (1 + \alpha t_i)$ (`QuantLib::AlphaFormInverseLinear`).
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaFormInverseLinear {
    times: Vec<Time>,
}

impl AlphaFormInverseLinear {
    /// Form over the step times `times`.
    pub fn new(times: Vec<Time>) -> Self {
        Self { times }
    }
}

impl AlphaForm for AlphaFormInverseLinear {
    fn value(&self, alpha: Real, i: Size) -> Real {
        1.0 / (1.0 + alpha * self.times[i])
    }
}

/// $g_\alpha(i) = \sqrt{1 + \alpha t_i (\arctan(\alpha t_i) - \pi/2)}$
/// (`QuantLib::AlphaFormLinearHyperbolic`).
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaFormLinearHyperbolic {
    times: Vec<Time>,
}

impl AlphaFormLinearHyperbolic {
    /// Form over the step times `times`.
    pub fn new(times: Vec<Time>) -> Self {
        Self { times }
    }
}

impl AlphaForm for AlphaFormLinearHyperbolic {
    fn value(&self, alpha: Real, i: Size) -> Real {
        let at = alpha * self.times[i];
        (at * (at.atan() - FRAC_PI_2) + 1.0).sqrt()
    }
}

/// One caplet-fitting problem for [`AlphaFinder`].
///
/// The caplet on forward `step_index` is a combination $w_0 S_1 + w_1 S_2$ of two
/// swap rates. Rate one's volatilities are fixed; rate two's homogeneous
/// volatilities are deformed to $a\,g_\alpha(k)\,\sigma_k$ for steps
/// `k ≤ step_index`, and its last step absorbs whatever variance keeps its total
/// unchanged.
#[derive(Debug, Clone, Copy)]
pub struct AlphaProblem<'a> {
    /// Index of the caplet being fitted.
    pub step_index: Size,
    /// Per-step volatilities of rate one.
    pub rate_one_vols: &'a [Volatility],
    /// Per-step homogeneous volatilities of rate two (at least `step_index + 2`).
    pub rate_two_homogeneous_vols: &'a [Volatility],
    /// Per-step correlations between the two rates.
    pub correlations: &'a [Real],
    /// Weight of rate one.
    pub w0: Real,
    /// Weight of rate two.
    pub w1: Real,
    /// Caplet variance to reproduce.
    pub target_variance: Real,
}

/// Search controls for [`AlphaFinder`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AlphaSearch {
    /// Starting alpha.
    pub alpha0: Real,
    /// Largest alpha allowed.
    pub alpha_max: Real,
    /// Smallest alpha allowed.
    pub alpha_min: Real,
    /// Number of grid steps used to look for a feasible alpha.
    pub steps: Size,
    /// Width at which bisection and minimisation stop.
    pub tolerance: Real,
}

/// A fitted deformation of rate two.
#[derive(Debug, Clone, PartialEq)]
pub struct AlphaSolution {
    /// The alpha found.
    pub alpha: Real,
    /// Overall multiplier $a$ of the deformed steps.
    pub a: Real,
    /// Multiplier $b$ of rate two's last step.
    pub b: Real,
    /// Rate two's new volatilities for steps `0..=step_index + 1`.
    pub rate_two_vols: Vec<Volatility>,
}

/// Finds an alpha for which a deformation of rate two reproduces the caplet
/// variance (`QuantLib::AlphaFinder`).
///
/// With $q(\alpha)$ the quadratic in $a$ of the caplet variance, a solution exists
/// where the minimum of $q$ is below the target.
#[derive(Debug, Clone, Copy)]
pub struct AlphaFinder<'f> {
    form: &'f dyn AlphaForm,
}

impl<'f> AlphaFinder<'f> {
    /// Solver deforming volatilities with `form`.
    pub fn new(form: &'f dyn AlphaForm) -> Self {
        Self { form }
    }

    /// Finds an alpha near `search.alpha0` whose deformation reproduces the caplet
    /// (`AlphaFinder::solve`); `None` if no alpha in range works.
    ///
    /// Deviations from C++: the downward search stops at the first feasible alpha
    /// (C++ tests the upper bound's value there and so always takes every step), and
    /// a solution leaving rate two's last step with negative variance is a failure
    /// (C++ ignores that and returns stale volatilities).
    pub fn solve(&self, problem: &AlphaProblem<'_>, search: &AlphaSearch) -> Option<AlphaSolution> {
        let ctx = Context::new(self.form, problem);
        let target = problem.target_variance;
        let steps = search.steps as Real;
        let alpha0 = search.alpha0;

        if ctx.value_at_turning_point(alpha0) <= target {
            return ctx.final_part(alpha0);
        }

        let mut bottom_alpha = search.alpha_min;
        let mut bottom_value = ctx.value_at_turning_point(bottom_alpha);
        let mut top_alpha = search.alpha_max;
        let mut top_value = ctx.value_at_turning_point(top_alpha);
        let mut bilimit = alpha0;

        if bottom_value > target && top_value > target {
            let mut i = 1;
            while i < search.steps && top_value > target {
                top_alpha = alpha0 + (search.alpha_max - alpha0) * i as Real / steps;
                top_value = ctx.value_at_turning_point(top_alpha);
                i += 1;
            }
            if top_value <= target {
                bilimit = alpha0 + (top_alpha - alpha0) * (i as Real - 2.0) / steps;
            }
        }
        if bottom_value > target && top_value > target {
            let mut i = 1;
            while i < search.steps && bottom_value > target {
                bottom_alpha = alpha0 + (search.alpha_min - alpha0) * i as Real / steps;
                bottom_value = ctx.value_at_turning_point(bottom_alpha);
                i += 1;
            }
            if bottom_value <= target {
                bilimit = alpha0 + (bottom_alpha - alpha0) * (i as Real - 2.0) / steps;
            }
        }
        if bottom_value > target && top_value > target {
            return None;
        }

        let alpha = if bottom_value <= target {
            // root of an increasing function
            bisection(target, bottom_alpha, bilimit, search.tolerance, |a| {
                ctx.value_at_turning_point(a)
            })
        } else {
            // root of a decreasing function
            bisection(-target, bilimit, top_alpha, search.tolerance, |a| {
                -ctx.value_at_turning_point(a)
            })
        };
        ctx.final_part(alpha)
    }

    /// Among the feasible alphas in range, finds the one whose deformation stays
    /// closest to rate two's homogeneous volatilities
    /// (`AlphaFinder::solveWithMaxHomogeneity`); `None` if none is feasible.
    ///
    /// Deviation from C++: the golden-section minimisation checks feasibility at
    /// the trial alpha (C++ passes it the objective's value instead).
    pub fn solve_with_max_homogeneity(
        &self,
        problem: &AlphaProblem<'_>,
        search: &AlphaSearch,
    ) -> Option<AlphaSolution> {
        let ctx = Context::new(self.form, problem);
        let ok = |a: Real| ctx.solution_exists(a);
        let tol = search.tolerance;
        let (alpha0, alpha_min, alpha_max) = (search.alpha0, search.alpha_min, search.alpha_max);

        let (alpha1, alpha2);
        let alpha0_ok = ok(alpha0);
        let alpha_max_ok = ok(alpha_max);
        let alpha_min_ok = ok(alpha_min);
        if alpha0_ok || alpha_max_ok || alpha_min_ok {
            alpha1 = if alpha_min_ok {
                alpha_min
            } else if alpha0_ok {
                find_lowest_ok(alpha_min, alpha0, tol, ok)
            } else {
                find_lowest_ok(alpha0, alpha_max, tol, ok)
            };
            alpha2 = if alpha_max_ok {
                alpha_max
            } else {
                find_highest_ok(alpha1, alpha_max, tol, ok)
            };
        } else {
            let step = (alpha_max - alpha0) / search.steps as Real;
            let feasible = (0..search.steps).find_map(|j| {
                let up = alpha0 + j as Real * step;
                if ok(up) {
                    return Some((up, true));
                }
                let down = alpha0 - j as Real * step;
                ok(down).then_some((down, false))
            });
            match feasible? {
                (up, true) => {
                    alpha1 = up;
                    alpha2 = find_highest_ok(alpha1, alpha_max, tol, ok);
                }
                (down, false) => {
                    alpha2 = down;
                    alpha1 = find_lowest_ok(alpha_min, alpha2, tol, ok);
                }
            }
        }

        let alpha = golden_section_minimum(alpha1, alpha2, tol, |a| ctx.homogeneity_failure(a), ok);
        ctx.final_part(alpha)
    }
}

/// Quantities of one problem that do not depend on alpha.
struct Context<'a> {
    form: &'a dyn AlphaForm,
    problem: &'a AlphaProblem<'a>,
    /// Rate two's total variance up to `step_index + 1`.
    total_var: Real,
    /// $w_0^2 \sum_{k \le i} \sigma_{1,k}^2$.
    constant_part: Real,
}

impl<'a> Context<'a> {
    fn new(form: &'a dyn AlphaForm, problem: &'a AlphaProblem<'a>) -> Self {
        let i = problem.step_index;
        let total_var = problem.rate_two_homogeneous_vols[..=i + 1]
            .iter()
            .map(|v| v * v)
            .sum();
        let constant_part = problem.w0
            * problem.w0
            * problem.rate_one_vols[..=i]
                .iter()
                .map(|v| v * v)
                .sum::<Real>();
        Self {
            form,
            problem,
            total_var,
            constant_part,
        }
    }

    fn deformed_vol(&self, alpha: Real, k: Size) -> Volatility {
        self.problem.rate_two_homogeneous_vols[k] * self.form.value(alpha, k)
    }

    fn linear_part(&self, alpha: Real) -> Real {
        let p = self.problem;
        let cov: Real = (0..=p.step_index)
            .map(|k| self.deformed_vol(alpha, k) * p.rate_one_vols[k] * p.correlations[k])
            .sum();
        2.0 * p.w0 * p.w1 * cov
    }

    fn quadratic_part(&self, alpha: Real) -> Real {
        let p = self.problem;
        let var: Real = (0..=p.step_index)
            .map(|k| self.deformed_vol(alpha, k).powi(2))
            .sum();
        p.w1 * p.w1 * var
    }

    fn value_at_turning_point(&self, alpha: Real) -> Real {
        Quadratic::new(
            self.quadratic_part(alpha),
            self.linear_part(alpha),
            self.constant_part,
        )
        .value_at_turning_point()
    }

    /// Solves for $a$ at `alpha` and gives rate two's last step the remaining
    /// variance; `None` if none remains.
    fn final_part(&self, alpha: Real) -> Option<AlphaSolution> {
        let p = self.problem;
        let i = p.step_index;
        let q = Quadratic::new(
            self.quadratic_part(alpha),
            self.linear_part(alpha),
            self.constant_part - p.target_variance,
        );
        let (_, a, _) = q.roots();
        let mut rate_two_vols: Vec<Volatility> =
            (0..=i).map(|k| self.deformed_vol(alpha, k) * a).collect();
        let var_so_far: Real = rate_two_vols.iter().map(|v| v * v).sum();
        let var_to_find = self.total_var - var_so_far;
        if var_to_find < 0.0 {
            return None;
        }
        let required_sd = var_to_find.sqrt();
        // C++ divides by the form at `i`, not `i + 1`.
        let b = required_sd / (p.rate_two_homogeneous_vols[i + 1] * self.form.value(alpha, i));
        rate_two_vols.push(required_sd);
        Some(AlphaSolution {
            alpha,
            a,
            b,
            rate_two_vols,
        })
    }

    fn solution_exists(&self, alpha: Real) -> bool {
        self.value_at_turning_point(alpha) < self.problem.target_variance
            && self.final_part(alpha).is_some()
    }

    fn homogeneity_failure(&self, alpha: Real) -> Real {
        // C++ scores whatever its scratch vector holds when no solution exists;
        // infeasible alphas never win here.
        self.final_part(alpha).map_or(Real::INFINITY, |s| {
            s.rate_two_vols
                .iter()
                .zip(self.problem.rate_two_homogeneous_vols)
                .map(|(v, h)| (v - h).powi(2))
                .sum()
        })
    }
}

/// Bisects for `value(x) = target` on an increasing `value` (C++ `Bisection`).
fn bisection(
    target: Real,
    mut low: Real,
    mut high: Real,
    tolerance: Real,
    value: impl Fn(Real) -> Real,
) -> Real {
    loop {
        let x = Real::midpoint(low, high);
        let y = value(x);
        if y < target {
            low = x;
        } else if y > target {
            high = x;
        }
        if (high - low).abs() <= tolerance {
            return Real::midpoint(low, high);
        }
    }
}

/// Highest point of `[low, high]` where `ok` holds, given it holds at `low`
/// (C++ `FindHighestOK`).
fn find_highest_ok(
    mut low: Real,
    mut high: Real,
    tolerance: Real,
    ok: impl Fn(Real) -> bool,
) -> Real {
    loop {
        let x = Real::midpoint(low, high);
        if ok(x) {
            low = x;
        } else {
            high = x;
        }
        if (high - low).abs() <= tolerance {
            return Real::midpoint(low, high);
        }
    }
}

/// Lowest point of `[low, high]` where `ok` holds, given it holds at `high`
/// (C++ `FindLowestOK`).
fn find_lowest_ok(
    mut low: Real,
    mut high: Real,
    tolerance: Real,
    ok: impl Fn(Real) -> bool,
) -> Real {
    loop {
        let x = Real::midpoint(low, high);
        if ok(x) {
            high = x;
        } else {
            low = x;
        }
        if (high - low).abs() <= tolerance {
            return Real::midpoint(low, high);
        }
    }
}

/// Golden-section search for the minimum of `value` on `[low, high]`, stopping at
/// the current point when a trial point is infeasible (C++ `Minimize`).
fn golden_section_minimum(
    mut low: Real,
    mut high: Real,
    tolerance: Real,
    value: impl Fn(Real) -> Real,
    feasible: impl Fn(Real) -> bool,
) -> Real {
    let w = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut left_value = value(low);
    let mut right_value = value(high);
    let mut x = w * low + (1.0 - w) * high;
    let mut mid_value = value(x);
    let fallback = |x: Real, low: Real, high: Real, left: Real, right: Real| {
        if feasible(x) {
            x
        } else if left < right {
            low
        } else {
            high
        }
    };

    while high - low > tolerance {
        let left_bigger = x - low > high - x;
        let trial = if left_bigger {
            w * low + (1.0 - w) * x
        } else {
            w * x + (1.0 - w) * high
        };
        if !feasible(trial) {
            return fallback(x, low, high, left_value, right_value);
        }
        let trial_value = value(trial);
        match (left_bigger, trial_value < mid_value) {
            (true, true) => {
                high = x;
                right_value = mid_value;
                x = trial;
                mid_value = trial_value;
            }
            (true, false) => {
                low = trial;
                left_value = trial_value;
            }
            (false, true) => {
                low = x;
                left_value = mid_value;
                x = trial;
                mid_value = trial_value;
            }
            (false, false) => {
                high = trial;
                right_value = trial_value;
            }
        }
    }
    x
}
