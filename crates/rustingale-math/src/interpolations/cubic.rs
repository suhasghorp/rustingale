//! Cubic 1-D interpolation matching `ql/math/interpolations/cubicinterpolation.hpp`.

use crate::array::Array;
use crate::interpolations::interpolation::{
    GridData, Interpolation, InterpolationImpl, Interpolator, impl_interpolation1d_boilerplate,
};
use crate::matrix::{Matrix, inverse, transpose};
use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, Size, close, ql_require};

/// First-derivative approximation scheme for [`CubicInterpolation`]
/// (`QuantLib::CubicInterpolation::DerivativeApprox`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DerivativeApprox {
    /// Non-local $C^2$ cubic spline solving a tridiagonal system.
    Spline,
    /// Overshooting minimization 1st derivative.
    SplineOM1,
    /// Overshooting minimization 2nd derivative.
    SplineOM2,
    /// Fourth-order local approximation (currently unimplemented in QuantLib 1.44).
    FourthOrder,
    /// Local parabolic approximation.
    Parabolic,
    /// Local Fritsch-Butland monotonic approximation.
    FritschButland,
    /// Local Akima approximation (requires at least 4 points).
    Akima,
    /// Local Kruger monotonic approximation.
    Kruger,
    /// Local weighted harmonic mean approximation.
    Harmonic,
}

/// Boundary condition at the left or right endpoint for [`CubicInterpolation`]
/// (`QuantLib::CubicInterpolation::BoundaryCondition`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BoundaryCondition {
    /// Make the second(-last) point an inactive knot.
    NotAKnot,
    /// Match the given value of the first derivative at the endpoint.
    FirstDerivative,
    /// Match the given value of the second derivative at the endpoint.
    SecondDerivative,
    /// Match first and second derivatives periodically (currently unimplemented in QuantLib 1.44).
    Periodic,
    /// Match endpoint slope to the derivative of the cubic through the 4 end points.
    Lagrange,
}

/// Lightweight tridiagonal system solver matching `QuantLib::TridiagonalOperator::solveFor`.
#[derive(Debug, Clone, PartialEq)]
struct TridiagonalSolver {
    n: Size,
    lower: Vec<Real>,
    diag: Vec<Real>,
    upper: Vec<Real>,
}

impl TridiagonalSolver {
    fn new(n: Size) -> Self {
        Self {
            n,
            lower: vec![0.0; n.saturating_sub(1)],
            diag: vec![0.0; n],
            upper: vec![0.0; n.saturating_sub(1)],
        }
    }

    #[inline]
    fn set_first_row(&mut self, val_b: Real, val_c: Real) {
        self.diag[0] = val_b;
        self.upper[0] = val_c;
    }

    #[inline]
    fn set_mid_row(&mut self, i: Size, val_a: Real, val_b: Real, val_c: Real) {
        self.lower[i - 1] = val_a;
        self.diag[i] = val_b;
        self.upper[i] = val_c;
    }

    #[inline]
    fn set_last_row(&mut self, val_a: Real, val_b: Real) {
        self.lower[self.n - 2] = val_a;
        self.diag[self.n - 1] = val_b;
    }

    fn solve_in_place(&self, rhs_and_result: &mut [Real]) -> Result<()> {
        ql_require!(self.n >= 2, "tridiagonal system requires at least 2 rows");
        ql_require!(
            rhs_and_result.len() == self.n,
            "rhs vector size ({}) != system size ({})",
            rhs_and_result.len(),
            self.n
        );
        let mut temp = vec![0.0; self.n];
        let mut bet = self.diag[0];
        ql_require!(
            !close(bet, 0.0),
            "diagonal's first element ({bet}) cannot be close to zero"
        );
        rhs_and_result[0] /= bet;
        for j in 1..self.n {
            temp[j] = self.upper[j - 1] / bet;
            bet = self.diag[j] - self.lower[j - 1] * temp[j];
            ql_require!(!close(bet, 0.0), "division by zero in tridiagonal solver");
            rhs_and_result[j] =
                (rhs_and_result[j] - self.lower[j - 1] * rhs_and_result[j - 1]) / bet;
        }
        for j in (1..=self.n - 2).rev() {
            rhs_and_result[j] -= temp[j + 1] * rhs_and_result[j + 1];
        }
        rhs_and_result[0] -= temp[1] * rhs_and_result[1];
        Ok(())
    }
}

#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
fn cubic_interpolating_polynomial_derivative(
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    u: Real,
    v: Real,
    w: Real,
    z: Real,
    x: Real,
) -> Real {
    (-((((a - c) * (b - c) * (c - x) * z - (a - d) * (b - d) * (d - x) * w) * (a - x + b - x)
        + ((a - c) * (b - c) * z - (a - d) * (b - d) * w) * (a - x) * (b - x))
        * (a - b)
        + ((a - c) * (a - d) * v - (b - c) * (b - d) * u) * (c - d) * (c - x) * (d - x)
        + ((a - c) * (a - d) * (a - x) * v - (b - c) * (b - d) * (b - x) * u)
            * (c - x + d - x)
            * (c - d)))
        / ((a - b) * (a - c) * (a - d) * (b - c) * (b - d) * (c - d))
}

fn solve_spline_om(dx: &[Real], y_vals: &[Real], is_om1: bool) -> Result<Vec<Real>> {
    let n = y_vals.len();
    let mut t_mat = Matrix::zeros(n - 2, n);
    let mut s_mat = Matrix::zeros(n - 2, n);
    for i in 0..n - 2 {
        t_mat[(i, i)] = dx[i] / 6.0;
        t_mat[(i, i + 1)] = (dx[i] + dx[i + 1]) / 3.0;
        t_mat[(i, i + 2)] = dx[i + 1] / 6.0;

        s_mat[(i, i)] = 1.0 / dx[i];
        s_mat[(i, i + 1)] = -(1.0 / dx[i + 1] + 1.0 / dx[i]);
        s_mat[(i, i + 2)] = 1.0 / dx[i + 1];
    }

    let mut up = Matrix::zeros(n, 2);
    up[(0, 0)] = 1.0;
    up[(n - 1, 1)] = 1.0;

    let mut us = Matrix::zeros(n, n - 2);
    for i in 0..n - 2 {
        us[(i + 1, i)] = 1.0;
    }

    let z_mat = &us * &inverse(&(&t_mat * &us))?;
    let i_mat = Matrix::identity(n);
    let v_mat = &(&i_mat - &(&z_mat * &t_mat)) * &up;
    let w_mat = &z_mat * &s_mat;

    let mut q_mat = Matrix::zeros(n, n);
    let scale = 1.0 / ((n - 1) as Real);
    let weight_fn = |d: Real| -> Real { if is_om1 { d * d * d } else { d } };
    let off_factor = if is_om1 { 7.0 / 8.0 } else { 0.5 };

    q_mat[(0, 0)] = scale * weight_fn(dx[0]);
    q_mat[(0, 1)] = off_factor * scale * weight_fn(dx[0]);
    for i in 1..n - 1 {
        q_mat[(i, i - 1)] = off_factor * scale * weight_fn(dx[i - 1]);
        q_mat[(i, i)] = scale * weight_fn(dx[i]) + scale * weight_fn(dx[i - 1]);
        q_mat[(i, i + 1)] = off_factor * scale * weight_fn(dx[i]);
    }
    q_mat[(n - 1, n - 2)] = off_factor * scale * weight_fn(dx[n - 2]);
    q_mat[(n - 1, n - 1)] = scale * weight_fn(dx[n - 2]);

    let vt = transpose(&v_mat);
    let vt_q_v_inv = inverse(&(&(&vt * &q_mat) * &v_mat))?;
    let j_mat = &(&i_mat - &(&(&(&v_mat * &vt_q_v_inv) * &vt) * &q_mat)) * &w_mat;

    let y_arr = Array::from_slice(y_vals);
    let d_arr = &j_mat * &y_arr;

    let mut tmp = vec![0.0; n];
    for i in 0..n - 1 {
        tmp[i] = (y_arr[i + 1] - y_arr[i]) / dx[i] - (2.0 * d_arr[i] + d_arr[i + 1]) * dx[i] / 6.0;
    }
    tmp[n - 1] =
        tmp[n - 2] + d_arr[n - 2] * dx[n - 2] + (d_arr[n - 1] - d_arr[n - 2]) * dx[n - 2] / 2.0;
    Ok(tmp)
}

/// Cubic interpolation implementation.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CubicInterpolationImpl {
    grid: GridData,
    n: Size,
    da: DerivativeApprox,
    monotonic: bool,
    left_type: BoundaryCondition,
    right_type: BoundaryCondition,
    pub(crate) left_value: Real,
    pub(crate) right_value: Real,
    primitive_const: Vec<Real>,
    a: Vec<Real>,
    b: Vec<Real>,
    c: Vec<Real>,
    monotonicity_adjustments: Vec<bool>,
}

impl CubicInterpolationImpl {
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        da: DerivativeApprox,
        monotonic: bool,
        left_type: BoundaryCondition,
        left_value: Real,
        right_type: BoundaryCondition,
        right_value: Real,
    ) -> Result<Self> {
        let grid = GridData::new(x, y, Cubic::REQUIRED_POINTS)?;
        let n = grid.len();
        if left_type == BoundaryCondition::Lagrange || right_type == BoundaryCondition::Lagrange {
            ql_require!(
                n >= 4,
                "Lagrange boundary condition requires at least 4 points ({n} are given)"
            );
        }
        if da == DerivativeApprox::Akima {
            ql_require!(
                n >= 4,
                "Akima approximation requires at least 4 points ({n} are given)"
            );
        }
        Ok(Self {
            grid,
            n,
            da,
            monotonic,
            left_type,
            right_type,
            left_value,
            right_value,
            primitive_const: vec![0.0; n - 1],
            a: vec![0.0; n - 1],
            b: vec![0.0; n - 1],
            c: vec![0.0; n - 1],
            monotonicity_adjustments: vec![false; n],
        })
    }

    fn compute_spline_derivatives(&self, dx: &[Real], s: &[Real], tmp: &mut [Real]) -> Result<()> {
        let n = self.n;
        let mut l = TridiagonalSolver::new(n);

        for i in 1..n - 1 {
            l.set_mid_row(i, dx[i], 2.0 * (dx[i] + dx[i - 1]), dx[i - 1]);
            tmp[i] = 3.0 * (dx[i] * s[i - 1] + dx[i - 1] * s[i]);
        }

        let xb = &self.grid.x;
        let yb = &self.grid.y;

        match self.left_type {
            BoundaryCondition::NotAKnot => {
                l.set_first_row(dx[1] * (dx[1] + dx[0]), (dx[0] + dx[1]) * (dx[0] + dx[1]));
                tmp[0] = s[0] * dx[1] * (2.0 * dx[1] + 3.0 * dx[0]) + s[1] * dx[0] * dx[0];
            }
            BoundaryCondition::FirstDerivative => {
                l.set_first_row(1.0, 0.0);
                tmp[0] = self.left_value;
            }
            BoundaryCondition::SecondDerivative => {
                l.set_first_row(2.0, 1.0);
                tmp[0] = 3.0 * s[0] - self.left_value * dx[0] / 2.0;
            }
            BoundaryCondition::Periodic => {
                return Err(QlError::InvalidOperation(
                    "Periodic end condition is not implemented yet".to_string(),
                ));
            }
            BoundaryCondition::Lagrange => {
                l.set_first_row(1.0, 0.0);
                tmp[0] = cubic_interpolating_polynomial_derivative(
                    xb[0], xb[1], xb[2], xb[3], yb[0], yb[1], yb[2], yb[3], xb[0],
                );
            }
        }

        match self.right_type {
            BoundaryCondition::NotAKnot => {
                l.set_last_row(
                    -(dx[n - 2] + dx[n - 3]) * (dx[n - 2] + dx[n - 3]),
                    -dx[n - 3] * (dx[n - 3] + dx[n - 2]),
                );
                tmp[n - 1] = -s[n - 3] * dx[n - 2] * dx[n - 2]
                    - s[n - 2] * dx[n - 3] * (3.0 * dx[n - 2] + 2.0 * dx[n - 3]);
            }
            BoundaryCondition::FirstDerivative => {
                l.set_last_row(0.0, 1.0);
                tmp[n - 1] = self.right_value;
            }
            BoundaryCondition::SecondDerivative => {
                l.set_last_row(1.0, 2.0);
                tmp[n - 1] = 3.0 * s[n - 2] + self.right_value * dx[n - 2] / 2.0;
            }
            BoundaryCondition::Periodic => {
                return Err(QlError::InvalidOperation(
                    "Periodic end condition is not implemented yet".to_string(),
                ));
            }
            BoundaryCondition::Lagrange => {
                l.set_last_row(0.0, 1.0);
                tmp[n - 1] = cubic_interpolating_polynomial_derivative(
                    xb[n - 4],
                    xb[n - 3],
                    xb[n - 2],
                    xb[n - 1],
                    yb[n - 4],
                    yb[n - 3],
                    yb[n - 2],
                    yb[n - 1],
                    xb[n - 1],
                );
            }
        }

        l.solve_in_place(tmp)
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn compute_local_derivatives(&self, dx: &[Real], s: &[Real], tmp: &mut [Real]) -> Result<()> {
        let n = self.n;
        if n == 2 {
            tmp[0] = s[0];
            tmp[1] = s[0];
            return Ok(());
        }

        match self.da {
            DerivativeApprox::FourthOrder => {
                return Err(QlError::InvalidOperation(
                    "FourthOrder not implemented yet".to_string(),
                ));
            }
            DerivativeApprox::Parabolic => {
                for i in 1..n - 1 {
                    tmp[i] = (dx[i - 1] * s[i] + dx[i] * s[i - 1]) / (dx[i] + dx[i - 1]);
                }
                tmp[0] = ((2.0 * dx[0] + dx[1]) * s[0] - dx[0] * s[1]) / (dx[0] + dx[1]);
                tmp[n - 1] = ((2.0 * dx[n - 2] + dx[n - 3]) * s[n - 2] - dx[n - 2] * s[n - 3])
                    / (dx[n - 2] + dx[n - 3]);
            }
            DerivativeApprox::FritschButland => {
                for i in 1..n - 1 {
                    let s_min = s[i - 1].min(s[i]);
                    let s_max = s[i - 1].max(s[i]);
                    if s_max + 2.0 * s_min == 0.0 {
                        if s_min * s_max < 0.0 {
                            tmp[i] = QL_MIN_REAL;
                        } else if s_min * s_max == 0.0 {
                            tmp[i] = 0.0;
                        } else {
                            tmp[i] = QL_MAX_REAL;
                        }
                    } else {
                        tmp[i] = 3.0 * s_min * s_max / (s_max + 2.0 * s_min);
                    }
                }
                tmp[0] = ((2.0 * dx[0] + dx[1]) * s[0] - dx[0] * s[1]) / (dx[0] + dx[1]);
                tmp[n - 1] = ((2.0 * dx[n - 2] + dx[n - 3]) * s[n - 2] - dx[n - 2] * s[n - 3])
                    / (dx[n - 2] + dx[n - 3]);
            }
            DerivativeApprox::Akima => {
                tmp[0] = ((s[1] - s[0]).abs() * 2.0 * s[0] * s[1]
                    + (2.0 * s[0] * s[1] - 4.0 * s[0] * s[0] * s[1]).abs() * s[0])
                    / ((s[1] - s[0]).abs() + (2.0 * s[0] * s[1] - 4.0 * s[0] * s[0] * s[1]).abs());
                tmp[1] = ((s[2] - s[1]).abs() * s[0] + (s[0] - 2.0 * s[0] * s[1]).abs() * s[1])
                    / ((s[2] - s[1]).abs() + (s[0] - 2.0 * s[0] * s[1]).abs());
                for i in 2..n - 2 {
                    if (s[i - 2] == s[i - 1]) && (s[i] != s[i + 1]) {
                        tmp[i] = s[i - 1];
                    } else if ((s[i - 2] != s[i - 1]) && (s[i] == s[i + 1])) || (s[i] == s[i - 1]) {
                        tmp[i] = s[i];
                    } else if (s[i - 2] == s[i - 1]) && (s[i - 1] != s[i]) && (s[i] == s[i + 1]) {
                        tmp[i] = f64::midpoint(s[i - 1], s[i]);
                    } else {
                        tmp[i] = ((s[i + 1] - s[i]).abs() * s[i - 1]
                            + (s[i - 1] - s[i - 2]).abs() * s[i])
                            / ((s[i + 1] - s[i]).abs() + (s[i - 1] - s[i - 2]).abs());
                    }
                }
                tmp[n - 2] = ((2.0 * s[n - 2] * s[n - 3] - s[n - 2]).abs() * s[n - 3]
                    + (s[n - 3] - s[n - 4]).abs() * s[n - 2])
                    / ((2.0 * s[n - 2] * s[n - 3] - s[n - 2]).abs() + (s[n - 3] - s[n - 4]).abs());
                tmp[n - 1] = ((4.0 * s[n - 2] * s[n - 2] * s[n - 3] - 2.0 * s[n - 2] * s[n - 3])
                    .abs()
                    * s[n - 2]
                    + (s[n - 2] - s[n - 3]).abs() * 2.0 * s[n - 2] * s[n - 3])
                    / ((4.0 * s[n - 2] * s[n - 2] * s[n - 3] - 2.0 * s[n - 2] * s[n - 3]).abs()
                        + (s[n - 2] - s[n - 3]).abs());
            }
            DerivativeApprox::Kruger => {
                for i in 1..n - 1 {
                    if s[i - 1] * s[i] < 0.0 {
                        tmp[i] = 0.0;
                    } else {
                        tmp[i] = 2.0 / (1.0 / s[i - 1] + 1.0 / s[i]);
                    }
                }
                tmp[0] = (3.0 * s[0] - tmp[1]) / 2.0;
                tmp[n - 1] = (3.0 * s[n - 2] - tmp[n - 2]) / 2.0;
            }
            DerivativeApprox::Harmonic => {
                for i in 1..n - 1 {
                    let w1 = 2.0 * dx[i] + dx[i - 1];
                    let w2 = dx[i] + 2.0 * dx[i - 1];
                    if s[i - 1] * s[i] <= 0.0 {
                        tmp[i] = 0.0;
                    } else {
                        tmp[i] = (w1 + w2) / (w1 / s[i - 1] + w2 / s[i]);
                    }
                }
                tmp[0] = ((2.0 * dx[0] + dx[1]) * s[0] - dx[0] * s[1]) / (dx[1] + dx[0]);
                if tmp[0] * s[0] < 0.0 {
                    tmp[0] = 0.0;
                } else if s[0] * s[1] < 0.0 && tmp[0].abs() > (3.0 * s[0]).abs() {
                    tmp[0] = 3.0 * s[0];
                }
                tmp[n - 1] = ((2.0 * dx[n - 2] + dx[n - 3]) * s[n - 2] - dx[n - 2] * s[n - 3])
                    / (dx[n - 3] + dx[n - 2]);
                if tmp[n - 1] * s[n - 2] < 0.0 {
                    tmp[n - 1] = 0.0;
                } else if s[n - 2] * s[n - 3] < 0.0 && tmp[n - 1].abs() > (3.0 * s[n - 2]).abs() {
                    tmp[n - 1] = 3.0 * s[n - 2];
                }
            }
            DerivativeApprox::Spline
            | DerivativeApprox::SplineOM1
            | DerivativeApprox::SplineOM2 => unreachable!(),
        }
        Ok(())
    }

    #[expect(
        clippy::float_cmp,
        reason = "exact sentinel or endpoint float comparison"
    )]
    fn apply_hyman_filter(&mut self, dx: &[Real], s: &[Real], tmp: &mut [Real]) {
        let n = self.n;
        self.monotonicity_adjustments.fill(false);
        if !self.monotonic {
            return;
        }
        for i in 0..n {
            if i == 0 {
                let correction = if tmp[0] * s[0] > 0.0 {
                    (tmp[0] / tmp[0].abs()) * tmp[0].abs().min((3.0 * s[0]).abs())
                } else {
                    0.0
                };
                if correction != tmp[0] {
                    tmp[0] = correction;
                    self.monotonicity_adjustments[0] = true;
                }
            } else if i == n - 1 {
                let correction = if tmp[i] * s[n - 2] > 0.0 {
                    (tmp[i] / tmp[i].abs()) * tmp[i].abs().min((3.0 * s[n - 2]).abs())
                } else {
                    0.0
                };
                if correction != tmp[i] {
                    tmp[i] = correction;
                    self.monotonicity_adjustments[i] = true;
                }
            } else {
                let pm = (s[i - 1] * dx[i] + s[i] * dx[i - 1]) / (dx[i - 1] + dx[i]);
                let mut m_bound = 3.0 * s[i - 1].abs().min(s[i].abs()).min(pm.abs());
                if i > 1 && (s[i - 1] - s[i - 2]) * (s[i] - s[i - 1]) > 0.0 {
                    let pd = (s[i - 1] * (2.0 * dx[i - 1] + dx[i - 2]) - s[i - 2] * dx[i - 1])
                        / (dx[i - 2] + dx[i - 1]);
                    if pm * pd > 0.0 && pm * (s[i - 1] - s[i - 2]) > 0.0 {
                        m_bound = m_bound.max(1.5 * pm.abs().min(pd.abs()));
                    }
                }
                if i < n - 2 && (s[i] - s[i - 1]) * (s[i + 1] - s[i]) > 0.0 {
                    let pu =
                        (s[i] * (2.0 * dx[i] + dx[i + 1]) - s[i + 1] * dx[i]) / (dx[i] + dx[i + 1]);
                    if pm * pu > 0.0 && -pm * (s[i] - s[i - 1]) > 0.0 {
                        m_bound = m_bound.max(1.5 * pm.abs().min(pu.abs()));
                    }
                }
                let correction = if tmp[i] * pm > 0.0 {
                    (tmp[i] / tmp[i].abs()) * tmp[i].abs().min(m_bound)
                } else {
                    0.0
                };
                if correction != tmp[i] {
                    tmp[i] = correction;
                    self.monotonicity_adjustments[i] = true;
                }
            }
        }
    }
}

impl InterpolationImpl for CubicInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        let n = self.n;
        let mut dx = vec![0.0; n - 1];
        let mut s = vec![0.0; n - 1];
        for i in 0..n - 1 {
            dx[i] = self.grid.x[i + 1] - self.grid.x[i];
            s[i] = (self.grid.y[i + 1] - self.grid.y[i]) / dx[i];
        }

        let mut tmp = vec![0.0; n];
        match self.da {
            DerivativeApprox::Spline => self.compute_spline_derivatives(&dx, &s, &mut tmp)?,
            DerivativeApprox::SplineOM1 => {
                tmp = solve_spline_om(&dx, &self.grid.y, true)?;
            }
            DerivativeApprox::SplineOM2 => {
                tmp = solve_spline_om(&dx, &self.grid.y, false)?;
            }
            _ => self.compute_local_derivatives(&dx, &s, &mut tmp)?,
        }

        self.apply_hyman_filter(&dx, &s, &mut tmp);

        for i in 0..n - 1 {
            self.a[i] = tmp[i];
            self.b[i] = (3.0 * s[i] - tmp[i + 1] - 2.0 * tmp[i]) / dx[i];
            self.c[i] = (tmp[i + 1] + tmp[i] - 2.0 * s[i]) / (dx[i] * dx[i]);
        }

        self.primitive_const[0] = 0.0;
        for i in 1..n - 1 {
            self.primitive_const[i] = self.primitive_const[i - 1]
                + dx[i - 1]
                    * (self.grid.y[i - 1]
                        + dx[i - 1]
                            * (self.a[i - 1] / 2.0
                                + dx[i - 1]
                                    * (self.b[i - 1] / 3.0 + dx[i - 1] * self.c[i - 1] / 4.0)));
        }
        Ok(())
    }

    fn x_min(&self) -> Real {
        self.grid.x_min()
    }

    fn x_max(&self) -> Real {
        self.grid.x_max()
    }

    fn x_values(&self) -> &[Real] {
        &self.grid.x
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.grid.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        let j = self.grid.locate(x);
        let dx = x - self.grid.x[j];
        Ok(self.grid.y[j] + dx * (self.a[j] + dx * (self.b[j] + dx * self.c[j])))
    }

    fn primitive(&self, x: Real) -> Result<Real> {
        let j = self.grid.locate(x);
        let dx = x - self.grid.x[j];
        Ok(self.primitive_const[j]
            + dx * (self.grid.y[j]
                + dx * (self.a[j] / 2.0 + dx * (self.b[j] / 3.0 + dx * self.c[j] / 4.0))))
    }

    fn derivative(&self, x: Real) -> Result<Real> {
        let j = self.grid.locate(x);
        let dx = x - self.grid.x[j];
        Ok(self.a[j] + (2.0 * self.b[j] + 3.0 * self.c[j] * dx) * dx)
    }

    fn second_derivative(&self, x: Real) -> Result<Real> {
        let j = self.grid.locate(x);
        let dx = x - self.grid.x[j];
        Ok(2.0 * self.b[j] + 6.0 * self.c[j] * dx)
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Cubic interpolation between discrete points (`QuantLib::CubicInterpolation`).
#[derive(Debug, Clone, PartialEq)]
pub struct CubicInterpolation {
    pub(crate) impl_: CubicInterpolationImpl,
    pub(crate) extrapolate: bool,
}

impl CubicInterpolation {
    /// Creates and initializes a `CubicInterpolation`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        x: Vec<Real>,
        y: Vec<Real>,
        da: DerivativeApprox,
        monotonic: bool,
        left_cond: BoundaryCondition,
        left_condition_value: Real,
        right_cond: BoundaryCondition,
        right_condition_value: Real,
    ) -> Result<Self> {
        Self::with_update(
            x,
            y,
            da,
            monotonic,
            left_cond,
            left_condition_value,
            right_cond,
            right_condition_value,
            true,
        )
    }

    /// Creates a `CubicInterpolation`, optionally deferring `update()`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_update(
        x: Vec<Real>,
        y: Vec<Real>,
        da: DerivativeApprox,
        monotonic: bool,
        left_cond: BoundaryCondition,
        left_condition_value: Real,
        right_cond: BoundaryCondition,
        right_condition_value: Real,
        update: bool,
    ) -> Result<Self> {
        let mut impl_ = CubicInterpolationImpl::new(
            x,
            y,
            da,
            monotonic,
            left_cond,
            left_condition_value,
            right_cond,
            right_condition_value,
        )?;
        if update {
            impl_.update()?;
        }
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Returns the primitive constant offsets at each knot.
    pub fn primitive_constants(&self) -> &[Real] {
        &self.impl_.primitive_const
    }

    /// Returns the linear polynomial coefficients `a[i]`.
    pub fn a_coefficients(&self) -> &[Real] {
        &self.impl_.a
    }

    /// Returns the quadratic polynomial coefficients `b[i]`.
    pub fn b_coefficients(&self) -> &[Real] {
        &self.impl_.b
    }

    /// Returns the cubic polynomial coefficients `c[i]`.
    pub fn c_coefficients(&self) -> &[Real] {
        &self.impl_.c
    }

    /// Returns which knots were adjusted by the Hyman monotonicity filter.
    pub fn monotonicity_adjustments(&self) -> &[bool] {
        &self.impl_.monotonicity_adjustments
    }

    /// Updates the left boundary condition value (call [`update`](Self::update) afterwards).
    pub fn update_left_condition_value(&mut self, value: Real) {
        self.impl_.left_value = value;
    }

    /// Updates the right boundary condition value (call [`update`](Self::update) afterwards).
    pub fn update_right_condition_value(&mut self, value: Real) {
        self.impl_.right_value = value;
    }
}

impl_interpolation1d_boilerplate!(CubicInterpolation, CubicInterpolationImpl);

/// Natural cubic spline convenience constructor (`QuantLib::CubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicNaturalSpline;

impl CubicNaturalSpline {
    /// Creates a natural cubic spline (`Spline`, non-monotonic, 2nd derivative = 0 at both ends).
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Monotonic natural cubic spline convenience constructor (`QuantLib::MonotonicCubicNaturalSpline`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicCubicNaturalSpline;

impl MonotonicCubicNaturalSpline {
    /// Creates a Hyman-filtered natural cubic spline.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Overshooting-minimization 1st-derivative cubic spline (`QuantLib::CubicSplineOvershootingMinimization1`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicSplineOvershootingMinimization1;

impl CubicSplineOvershootingMinimization1 {
    /// Creates a `SplineOM1` cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::SplineOM1,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Overshooting-minimization 2nd-derivative cubic spline (`QuantLib::CubicSplineOvershootingMinimization2`).
#[derive(Debug, Clone, Copy, Default)]
pub struct CubicSplineOvershootingMinimization2;

impl CubicSplineOvershootingMinimization2 {
    /// Creates a `SplineOM2` cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::SplineOM2,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Akima cubic interpolation convenience constructor (`QuantLib::AkimaCubicInterpolation`).
#[derive(Debug, Clone, Copy, Default)]
pub struct AkimaCubicInterpolation;

impl AkimaCubicInterpolation {
    /// Creates an Akima cubic interpolation (requires at least 4 points).
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Akima,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Kruger cubic interpolation convenience constructor (`QuantLib::KrugerCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct KrugerCubic;

impl KrugerCubic {
    /// Creates a Kruger cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Kruger,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Harmonic cubic interpolation convenience constructor (`QuantLib::HarmonicCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct HarmonicCubic;

impl HarmonicCubic {
    /// Creates a Harmonic cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Harmonic,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Fritsch-Butland cubic interpolation convenience constructor (`QuantLib::FritschButlandCubic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct FritschButlandCubic;

impl FritschButlandCubic {
    /// Creates a Fritsch-Butland monotonic cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::FritschButland,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Parabolic cubic interpolation convenience constructor (`QuantLib::Parabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct Parabolic;

impl Parabolic {
    /// Creates a non-monotonic parabolic cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Parabolic,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Monotonic parabolic cubic interpolation convenience constructor (`QuantLib::MonotonicParabolic`).
#[derive(Debug, Clone, Copy, Default)]
pub struct MonotonicParabolic;

impl MonotonicParabolic {
    /// Creates a Hyman-filtered parabolic cubic interpolation.
    #[expect(
        clippy::new_ret_no_self,
        reason = "QuantLib factory helper returning polymorphic wrapper"
    )]
    pub fn new(x: Vec<Real>, y: Vec<Real>) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Parabolic,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

/// Cubic interpolation factory and traits (`QuantLib::Cubic`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Cubic {
    da: DerivativeApprox,
    monotonic: bool,
    left_type: BoundaryCondition,
    right_type: BoundaryCondition,
    left_value: Real,
    right_value: Real,
}

impl Default for Cubic {
    fn default() -> Self {
        Self::new(
            DerivativeApprox::Kruger,
            false,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )
    }
}

impl Cubic {
    /// Whether this scheme is global (`true`).
    pub const GLOBAL: bool = true;
    /// Minimum number of points required (`2`).
    pub const REQUIRED_POINTS: Size = 2;

    /// Creates a `Cubic` interpolation factory.
    pub const fn new(
        da: DerivativeApprox,
        monotonic: bool,
        left_condition: BoundaryCondition,
        left_condition_value: Real,
        right_condition: BoundaryCondition,
        right_condition_value: Real,
    ) -> Self {
        Self {
            da,
            monotonic,
            left_type: left_condition,
            right_type: right_condition,
            left_value: left_condition_value,
            right_value: right_condition_value,
        }
    }
}

impl Interpolator for Cubic {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(CubicInterpolation::new(
            x,
            y,
            self.da,
            self.monotonic,
            self.left_type,
            self.left_value,
            self.right_type,
            self.right_value,
        )?
        .into_interpolation())
    }

    fn interpolate_without_update(&self, x: Vec<Real>, y: Vec<Real>) -> Result<Interpolation> {
        Ok(CubicInterpolation::with_update(
            x,
            y,
            self.da,
            self.monotonic,
            self.left_type,
            self.left_value,
            self.right_type,
            self.right_value,
            false,
        )?
        .into_interpolation())
    }

    fn is_global(&self) -> bool {
        Self::GLOBAL
    }

    fn required_points(&self) -> Size {
        Self::REQUIRED_POINTS
    }
}
