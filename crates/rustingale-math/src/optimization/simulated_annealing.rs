//! Simulated Annealing optimizer matching `ql/math/optimization/simulatedannealing.hpp`.

use crate::array::{Array, norm2};
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use crate::randomnumbers::{MersenneTwisterUniformRng, UniformRng};
use rustingale_core::{QL_MAX_REAL, Real, Result, Size};

/// Cooling schedule for [`SimulatedAnnealing`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Scheme {
    /// Reduce temperature by a factor of $(1 - \epsilon)$ after `m` moves.
    ConstantFactor,
    /// Budget a total of `K` moves: $T(k) = T_0 (1 - k/K)^\alpha$.
    ConstantBudget,
}

/// Simplex-based Simulated Annealing optimizer (`QuantLib::SimulatedAnnealing`).
///
/// Implements Numerical Recipes in C (2nd ed.), Chapter 10.9, with the exit criterion
/// based on simplex size in `x` (following GSL / `Simplex`).
#[derive(Debug, Clone)]
pub struct SimulatedAnnealing<RNG = MersenneTwisterUniformRng> {
    scheme: Scheme,
    lambda: Real,
    t0: Real,
    epsilon: Real,
    alpha: Real,
    k: Size,
    m: Size,
    rng: RNG,
}

impl<RNG: UniformRng + Send + Sync> SimulatedAnnealing<RNG> {
    /// Creates a `SimulatedAnnealing` optimizer using the [`Scheme::ConstantFactor`] schedule.
    ///
    /// Reduces temperature `T` by a factor of `(1 - epsilon)` after `m` moves.
    pub fn new_constant_factor(lambda: Real, t0: Real, epsilon: Real, m: Size, rng: RNG) -> Self {
        Self {
            scheme: Scheme::ConstantFactor,
            lambda,
            t0,
            epsilon,
            alpha: 0.0,
            k: 0,
            m,
            rng,
        }
    }

    /// Creates a `SimulatedAnnealing` optimizer using the [`Scheme::ConstantBudget`] schedule.
    ///
    /// Budgets a total of `k` moves with temperature $T_0 (1 - \text{iter}/k)^\alpha$.
    pub fn new_constant_budget(lambda: Real, t0: Real, k: Size, alpha: Real, rng: RNG) -> Self {
        Self {
            scheme: Scheme::ConstantBudget,
            lambda,
            t0,
            epsilon: 0.0,
            alpha,
            k,
            m: 0,
            rng,
        }
    }

    fn simplex_size(vertices: &[Array]) -> Real {
        let dim = vertices[0].len();
        let mut center = Array::new(dim);
        for v in vertices {
            center += v;
        }
        center *= 1.0 / (vertices.len() as Real);
        let mut result = 0.0;
        for v in vertices {
            let temp = v - &center;
            result += norm2(&temp);
        }
        result / (vertices.len() as Real)
    }

    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    fn amotsa(
        &mut self,
        problem: &mut Problem<'_>,
        fac: Real,
        n: Size,
        ihi: Size,
        tt: Real,
        vertices: &mut [Array],
        values: &mut Array,
        sum: &mut Array,
        yhi: &mut Real,
        yb: &mut Real,
        pb: &mut Array,
    ) -> Real {
        let fac1 = (1.0 - fac) / (n as Real);
        let fac2 = fac1 - fac;
        let mut ptry = Array::new(n);
        for j in 0..n {
            ptry[j] = sum[j] * fac1 - vertices[ihi][j] * fac2;
        }

        let mut ytry = if problem.constraint().test(&ptry) {
            problem.value(&ptry).unwrap_or(QL_MAX_REAL)
        } else {
            QL_MAX_REAL
        };
        if ytry.is_nan() {
            ytry = QL_MAX_REAL;
        }

        if ytry <= *yb {
            *yb = ytry;
            *pb = ptry.clone();
        }

        let yflu = ytry - tt * self.rng.next().value.ln();
        if yflu < *yhi {
            values[ihi] = ytry;
            *yhi = yflu;
            for j in 0..n {
                sum[j] += ptry[j] - vertices[ihi][j];
                vertices[ihi][j] = ptry[j];
            }
        }
        yflu
    }
}

impl<RNG: UniformRng + Send + Sync> OptimizationMethod for SimulatedAnnealing<RNG> {
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let mut stationary_state_iterations: Size = 0;
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let x = problem.current_value().clone();
        let mut iteration: Size = 0;
        let n = x.len();

        let mut vertices = vec![x; n + 1];
        for i in 0..n {
            let mut direction = Array::new(n);
            direction[i] = 1.0;
            problem
                .constraint()
                .update(&mut vertices[i + 1], &direction, self.lambda)?;
        }

        let mut values = Array::new(n + 1);
        for i in 0..=n {
            values[i] = if problem.constraint().test(&vertices[i]) {
                problem.value(&vertices[i]).unwrap_or(QL_MAX_REAL)
            } else {
                QL_MAX_REAL
            };
            if values[i].is_nan() {
                values[i] = QL_MAX_REAL;
            }
        }

        let mut temp = self.t0;
        let mut yb = QL_MAX_REAL;
        let mut pb = Array::new(n);

        loop {
            let iteration_t = iteration;
            loop {
                let mut sum = Array::new(n);
                for v in &vertices {
                    sum += v;
                }
                let tt = -temp;
                let mut ilo = 0;
                let mut ihi = 1;
                let mut ynhi = values[0] + tt * self.rng.next().value.ln();
                let mut ylo = ynhi;
                let mut yhi = values[1] + tt * self.rng.next().value.ln();
                if ylo > yhi {
                    ihi = 0;
                    ilo = 1;
                    ynhi = yhi;
                    yhi = ylo;
                    ylo = ynhi;
                }
                for i in 2..=n {
                    let yt = values[i] + tt * self.rng.next().value.ln();
                    if yt <= ylo {
                        ilo = i;
                        ylo = yt;
                    }
                    if yt > yhi {
                        ynhi = yhi;
                        ihi = i;
                        yhi = yt;
                    } else if yt > ynhi {
                        ynhi = yt;
                    }
                }

                if end_criteria.check_stationary_point(
                    Self::simplex_size(&vertices),
                    0.0,
                    &mut stationary_state_iterations,
                    &mut ec_type,
                ) || end_criteria.check_max_iterations(iteration, &mut ec_type)
                {
                    problem.set_current_value(pb);
                    problem.set_function_value(yb);
                    return Ok(ec_type);
                }

                iteration += 2;
                let mut ytry = self.amotsa(
                    problem,
                    -1.0,
                    n,
                    ihi,
                    tt,
                    &mut vertices,
                    &mut values,
                    &mut sum,
                    &mut yhi,
                    &mut yb,
                    &mut pb,
                );
                if ytry <= ylo {
                    self.amotsa(
                        problem,
                        2.0,
                        n,
                        ihi,
                        tt,
                        &mut vertices,
                        &mut values,
                        &mut sum,
                        &mut yhi,
                        &mut yb,
                        &mut pb,
                    );
                } else if ytry >= ynhi {
                    let ysave = yhi;
                    ytry = self.amotsa(
                        problem,
                        0.5,
                        n,
                        ihi,
                        tt,
                        &mut vertices,
                        &mut values,
                        &mut sum,
                        &mut yhi,
                        &mut yb,
                        &mut pb,
                    );
                    if ytry >= ysave {
                        for i in 0..=n {
                            if i != ilo {
                                for j in 0..n {
                                    sum[j] = f64::midpoint(vertices[i][j], vertices[ilo][j]);
                                    vertices[i][j] = sum[j];
                                }
                                values[i] = problem.value(&sum).unwrap_or(QL_MAX_REAL);
                            }
                        }
                        iteration += n;
                    }
                } else {
                    iteration += 1;
                }

                let target = iteration_t
                    + match self.scheme {
                        Scheme::ConstantFactor => self.m,
                        Scheme::ConstantBudget => 1,
                    };
                if iteration >= target {
                    break;
                }
            }

            match self.scheme {
                Scheme::ConstantFactor => {
                    temp *= 1.0 - self.epsilon;
                }
                Scheme::ConstantBudget => {
                    if iteration <= self.k {
                        temp = self.t0
                            * (1.0 - (iteration as Real) / (self.k as Real)).powf(self.alpha);
                    } else {
                        temp = 0.0;
                    }
                }
            }
        }
    }
}
