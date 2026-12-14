//! Nelder-Mead downhill simplex optimizer matching `ql/math/optimization/simplex.{hpp,cpp}`.

use crate::array::Array;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};

/// Nelder-Mead downhill simplex optimizer (`QuantLib::Simplex`).
#[derive(Debug, Clone)]
pub struct Simplex {
    lambda: Real,
    vertices: Vec<Array>,
    values: Array,
    sum: Array,
}

impl Simplex {
    /// Creates a `Simplex` optimizer with characteristic length scale `lambda`.
    pub fn new(lambda: Real) -> Self {
        Self {
            lambda,
            vertices: Vec::new(),
            values: Array::default(),
            sum: Array::default(),
        }
    }

    /// Characteristic length scale $\lambda$.
    pub const fn lambda(&self) -> Real {
        self.lambda
    }

    fn compute_simplex_size(vertices: &[Array], center: &mut Array) -> Real {
        center.as_mut_slice().fill(0.0);
        for v in vertices {
            *center += v;
        }
        *center *= 1.0 / (vertices.len() as Real);
        let mut result = 0.0;
        for v in vertices {
            let sq: Real = v
                .iter()
                .zip(center.iter())
                .map(|(&vi, &ci)| {
                    let d = vi - ci;
                    d * d
                })
                .sum();
            result += sq.sqrt();
        }
        result / (vertices.len() as Real)
    }

    fn extrapolate(
        &mut self,
        problem: &mut Problem<'_>,
        i_highest: Size,
        factor: &mut Real,
        p_try: &mut Array,
    ) -> Result<Real> {
        let dimensions = (self.values.len() - 1) as Real;
        loop {
            let factor1 = (1.0 - *factor) / dimensions;
            let factor2 = factor1 - *factor;
            for ((dst, &s), &vh) in p_try
                .iter_mut()
                .zip(self.sum.iter())
                .zip(self.vertices[i_highest].iter())
            {
                *dst = s * factor1 - vh * factor2;
            }
            *factor *= 0.5;
            if problem.constraint().test(p_try) || factor.abs() <= QL_EPSILON {
                break;
            }
        }
        if factor.abs() <= QL_EPSILON {
            return Ok(self.values[i_highest]);
        }
        *factor *= 2.0;
        let v_try = problem.value(p_try)?;
        if v_try < self.values[i_highest] {
            self.values[i_highest] = v_try;
            for ((s, &pt), &vh) in self
                .sum
                .iter_mut()
                .zip(p_try.iter())
                .zip(self.vertices[i_highest].iter())
            {
                *s += pt - vh;
            }
            self.vertices[i_highest]
                .as_mut_slice()
                .copy_from_slice(p_try.as_slice());
        }
        Ok(v_try)
    }
}

impl OptimizationMethod for Simplex {
    #[expect(clippy::too_many_lines, reason = "Nelder-Mead optimization loop")]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let xtol = end_criteria.root_epsilon();
        let mut max_stationary_state_iterations = end_criteria.max_stationary_state_iterations();
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let mut x = problem.current_value().clone();
        let n = x.len();
        ql_require!(n > 0, "Simplex requires at least one variable");
        ql_require!(
            problem.constraint().test(&x),
            "Initial guess is not in the feasible region."
        );

        let mut iteration_number: Size = 0;
        self.vertices = vec![x.clone(); n + 1];
        let mut direction = Array::new(n);
        for i in 0..n {
            direction.as_mut_slice().fill(0.0);
            direction[i] = 1.0;
            problem
                .constraint()
                .update(&mut self.vertices[i + 1], &direction, self.lambda)?;
        }

        self.values = Array::new(n + 1);
        for i in 0..=n {
            self.values[i] = problem.value(&self.vertices[i])?;
        }

        self.sum = Array::new(n);
        let mut center_buf = Array::new(n);
        let mut p_try_buf = Array::new(n);

        loop {
            self.sum.as_mut_slice().fill(0.0);
            for i in 0..=n {
                self.sum += &self.vertices[i];
            }

            let mut i_lowest = 0;
            let (mut i_highest, mut i_next_highest) = if self.values[0] < self.values[1] {
                (1, 0)
            } else {
                (0, 1)
            };

            for i in 1..=n {
                if self.values[i] > self.values[i_highest] {
                    i_next_highest = i_highest;
                    i_highest = i;
                } else if self.values[i] > self.values[i_next_highest] && i != i_highest {
                    i_next_highest = i;
                }
                if self.values[i] < self.values[i_lowest] {
                    i_lowest = i;
                }
            }

            let simplex_size = Self::compute_simplex_size(&self.vertices, &mut center_buf);
            iteration_number += 1;
            if simplex_size < xtol
                || end_criteria.check_max_iterations(iteration_number, &mut ec_type)
            {
                end_criteria.check_stationary_point(
                    0.0,
                    0.0,
                    &mut max_stationary_state_iterations,
                    &mut ec_type,
                );
                end_criteria.check_max_iterations(iteration_number, &mut ec_type);
                x = self.vertices[i_lowest].clone();
                let low = self.values[i_lowest];
                problem.set_function_value(low);
                problem.set_current_value(x);
                return Ok(ec_type);
            }

            let mut factor = -1.0;
            let mut v_try = self.extrapolate(problem, i_highest, &mut factor, &mut p_try_buf)?;
            if v_try <= self.values[i_lowest] && (factor - (-1.0)).abs() < Real::EPSILON {
                factor = 2.0;
                self.extrapolate(problem, i_highest, &mut factor, &mut p_try_buf)?;
            } else if factor.abs() > QL_EPSILON && v_try >= self.values[i_next_highest] {
                let v_save = self.values[i_highest];
                factor = 0.5;
                v_try = self.extrapolate(problem, i_highest, &mut factor, &mut p_try_buf)?;
                if v_try >= v_save && factor.abs() > QL_EPSILON {
                    for i in 0..=n {
                        if i != i_lowest {
                            let (left, right) = if i < i_lowest {
                                let (a, b) = self.vertices.split_at_mut(i_lowest);
                                (&mut a[i], &b[0])
                            } else {
                                let (a, b) = self.vertices.split_at_mut(i);
                                (&mut b[0], &a[i_lowest])
                            };
                            for (vi, &v_low) in left.iter_mut().zip(right.iter()) {
                                *vi = f64::midpoint(*vi, v_low);
                            }
                            self.values[i] = problem.value(&self.vertices[i])?;
                        }
                    }
                }
            }

            if factor.abs() <= QL_EPSILON {
                x = self.vertices[i_lowest].clone();
                let low = self.values[i_lowest];
                problem.set_function_value(low);
                problem.set_current_value(x);
                return Ok(EndCriteriaType::StationaryFunctionValue);
            }
        }
    }
}
