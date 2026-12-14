//! Laplace interpolation of missing values matching
//! `ql/experimental/math/laplaceinterpolation.{hpp,cpp}`.

use crate::array::Array;
use crate::matrix::Matrix;
use crate::matrix_utilities::{BiCGStab, SparseMatrix, prod};
use rustingale_core::{Real, Result, Size, ql_require};

/// Minimal N-D grid layout matching `FdmLinearOpLayout` for Laplace interpolation.
#[derive(Debug, Clone, PartialEq, Eq)]
struct GridLayout {
    dim: Vec<Size>,
    spacing: Vec<Size>,
    size: Size,
}

impl GridLayout {
    fn new(dim: Vec<Size>) -> Self {
        let mut spacing = vec![1; dim.len()];
        for i in 1..dim.len() {
            spacing[i] = spacing[i - 1] * dim[i - 1];
        }
        let size = spacing.last().copied().unwrap_or(1) * dim.last().copied().unwrap_or(0);
        Self { dim, spacing, size }
    }

    #[inline]
    fn index(&self, coords: &[Size]) -> Size {
        coords.iter().zip(&self.spacing).map(|(&c, &s)| c * s).sum()
    }
}

/// Reconstruction of missing values using Laplace interpolation
/// (`QuantLib::LaplaceInterpolation`).
///
/// Supports arbitrary dimension $n \ge 1$ and non-equidistant grids.
/// For $n = 1$ the method is identical to linear interpolation with flat extrapolation.
#[derive(Debug, Clone, PartialEq)]
pub struct LaplaceInterpolation {
    x_len: Size,
    coordinate_included: Vec<bool>,
    number_of_coordinates_included: Size,
    layout: Option<GridLayout>,
    interpolated_values: Array,
    zero_dim_value: Real,
}

impl LaplaceInterpolation {
    /// Default relative BiCGSTAB tolerance (`1e-6`).
    pub const DEFAULT_REL_TOL: Real = 1.0e-6;
    /// Default maximum iteration multiplier (`10`).
    pub const DEFAULT_MAX_ITER_MULTIPLIER: Size = 10;

    /// Constructs and solves a `LaplaceInterpolation` where missing values in `y` are
    /// represented as `None`.
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    #[expect(
        clippy::needless_pass_by_value,
        reason = "matches QuantLib API signature"
    )]
    pub fn new<F>(y: F, x: Vec<Vec<Real>>, rel_tol: Real, max_iter_multiplier: Size) -> Result<Self>
    where
        F: Fn(&[Size]) -> Option<Real>,
    {
        let mut dim = Vec::new();
        let mut coordinate_included = Vec::with_capacity(x.len());
        let mut active_grids: Vec<&[Real]> = Vec::new();

        for grid in &x {
            let inc = grid.len() > 1;
            coordinate_included.push(inc);
            if inc {
                dim.push(grid.len());
                active_grids.push(grid.as_slice());
            }
        }

        let number_of_coordinates_included = dim.len();
        if number_of_coordinates_included == 0 {
            let zero_coords = vec![0; x.len()];
            let zero_dim_value = y(&zero_coords).unwrap_or(0.0);
            return Ok(Self {
                x_len: x.len(),
                coordinate_included,
                number_of_coordinates_included,
                layout: None,
                interpolated_values: Array::default(),
                zero_dim_value,
            });
        }

        let layout = GridLayout::new(dim.clone());
        let n = layout.size;

        // Build the sum of SecondDerivativeOp across active dimensions directly as a SparseMatrix.
        let mut g = SparseMatrix::new(n, n);
        let mut rhs = Array::new(n);
        let mut guess = Array::new(n);
        let mut guess_tmp = 0.0;

        let mut coord = vec![0; number_of_coordinates_included];
        let mut corner_h = vec![0.0; number_of_coordinates_included];
        let mut corner_neighbour = vec![0; number_of_coordinates_included];

        for count in 0..n {
            let val = if number_of_coordinates_included == x.len() {
                y(&coord)
            } else {
                let full = Self::expand_coordinates(&coordinate_included, &coord);
                y(&full)
            };

            if let Some(v) = val {
                g.set(count, count, 1.0);
                rhs[count] = v;
                guess_tmp = v;
                guess[count] = v;
            } else {
                let mut is_corner = true;
                for d in 0..number_of_coordinates_included {
                    if coord[d] == 0 {
                        corner_h[d] = active_grids[d][1] - active_grids[d][0];
                        corner_neighbour[d] = 1;
                    } else if coord[d] == dim[d] - 1 {
                        let m = dim[d];
                        corner_h[d] = active_grids[d][m - 1] - active_grids[d][m - 2];
                        corner_neighbour[d] = m - 2;
                    } else {
                        is_corner = false;
                        break;
                    }
                }

                if is_corner {
                    let sum_corner_h: Real = corner_h.iter().sum();
                    for j in 0..number_of_coordinates_included {
                        let mut coord_j = coord.clone();
                        coord_j[j] = corner_neighbour[j];
                        let weight = if number_of_coordinates_included == 1 {
                            1.0
                        } else {
                            let w: Real = corner_h
                                .iter()
                                .enumerate()
                                .filter(|&(i, _)| i != j)
                                .map(|(_, &h)| h)
                                .sum();
                            w / sum_corner_h
                        };
                        let col = layout.index(&coord_j);
                        let existing = g.get(count, col);
                        g.set(count, col, existing - weight);
                    }
                    g.set(count, count, 1.0);
                } else {
                    let mut diag_sum = 0.0;
                    for d in 0..number_of_coordinates_included {
                        let co = coord[d];
                        if co != 0 && co != dim[d] - 1 {
                            let hm = active_grids[d][co] - active_grids[d][co - 1];
                            let hp = active_grids[d][co + 1] - active_grids[d][co];
                            let zetam1 = hm * (hm + hp);
                            let zeta0 = hm * hp;
                            let zetap1 = hp * (hm + hp);
                            let step = layout.spacing[d];
                            g.set(count, count - step, 2.0 / zetam1);
                            g.set(count, count + step, 2.0 / zetap1);
                            diag_sum += -2.0 / zeta0;
                        }
                    }
                    if diag_sum != 0.0 {
                        g.set(count, count, diag_sum);
                    }
                }
                rhs[count] = 0.0;
                guess[count] = guess_tmp;
            }

            // Advance coordinate in FDM layout order (coord[0] fastest).
            for d in 0..number_of_coordinates_included {
                coord[d] += 1;
                if coord[d] == dim[d] {
                    coord[d] = 0;
                } else {
                    break;
                }
            }
        }

        let mat_vec = |v: &Array| prod(&g, v).expect("Laplace sparse matrix dimension match");
        let max_iter = max_iter_multiplier * n;
        let res = if let Ok(r) = BiCGStab::new(mat_vec, max_iter, rel_tol).solve(&rhs, Some(&guess))
        {
            r.x
        } else {
            // Jacobi (diagonal) preconditioning stabilizes ill-conditioned non-equidistant
            // grids where unpreconditioned BiCGSTAB suffers shadow-residual breakdown.
            let inv_diag: Vec<Real> = (0..n)
                .map(|i| {
                    let d = g.get(i, i);
                    if d == 0.0 { 1.0 } else { 1.0 / d }
                })
                .collect();
            let precond = |v: &Array| -> Array {
                let mut out = Array::new(v.len());
                for i in 0..v.len() {
                    out[i] = v[i] * inv_diag[i];
                }
                out
            };
            BiCGStab::with_preconditioner(mat_vec, max_iter, rel_tol, precond)
                .solve(&rhs, Some(&guess))?
                .x
        };

        Ok(Self {
            x_len: x.len(),
            coordinate_included,
            number_of_coordinates_included,
            layout: Some(layout),
            interpolated_values: res,
            zero_dim_value: 0.0,
        })
    }

    /// Convenience constructor with default `rel_tol = 1e-6` and `max_iter_multiplier = 10`.
    pub fn with_defaults<F>(y: F, x: Vec<Vec<Real>>) -> Result<Self>
    where
        F: Fn(&[Size]) -> Option<Real>,
    {
        Self::new(
            y,
            x,
            Self::DEFAULT_REL_TOL,
            Self::DEFAULT_MAX_ITER_MULTIPLIER,
        )
    }

    fn expand_coordinates(coordinate_included: &[bool], projected: &[Size]) -> Vec<Size> {
        let mut full = vec![0; coordinate_included.len()];
        let mut count = 0;
        for (i, &inc) in coordinate_included.iter().enumerate() {
            if inc {
                full[i] = projected[count];
                count += 1;
            }
        }
        full
    }

    fn projected_coordinates(&self, coordinates: &[Size]) -> Vec<Size> {
        coordinates
            .iter()
            .zip(&self.coordinate_included)
            .filter_map(|(&c, &inc)| inc.then_some(c))
            .collect()
    }

    /// Evaluates the interpolated value at grid `coordinates`.
    pub fn value(&self, coordinates: &[Size]) -> Result<Real> {
        ql_require!(
            coordinates.len() == self.x_len,
            "LaplaceInterpolation::value(): expected {} coordinates, got {}",
            self.x_len,
            coordinates.len()
        );
        if self.number_of_coordinates_included == 0 {
            return Ok(self.zero_dim_value);
        }
        let layout = self
            .layout
            .as_ref()
            .expect("layout present when included coordinates > 0");
        let idx = if self.number_of_coordinates_included == self.x_len {
            layout.index(coordinates)
        } else {
            let proj = self.projected_coordinates(coordinates);
            layout.index(&proj)
        };
        Ok(self.interpolated_values[idx])
    }
}

/// Convenience function that Laplace-interpolates `NaN` values in a given [`Matrix`]
/// (`QuantLib::laplaceInterpolation`).
///
/// If `x` or `y` is empty, an equidistant grid `[0.0, 1.0, ...]` is assumed.
pub fn laplace_interpolation(
    a: &mut Matrix,
    x: &[Real],
    y: &[Real],
    rel_tol: Real,
    max_iter_multiplier: Size,
) -> Result<()> {
    let y_grid = if y.is_empty() {
        (0..a.rows()).map(|i| i as Real).collect()
    } else {
        y.to_vec()
    };
    let x_grid = if x.is_empty() {
        (0..a.columns()).map(|j| j as Real).collect()
    } else {
        x.to_vec()
    };

    let interp = LaplaceInterpolation::new(
        |coords| {
            let v = a[(coords[0], coords[1])];
            if v.is_nan() { None } else { Some(v) }
        },
        vec![y_grid, x_grid],
        rel_tol,
        max_iter_multiplier,
    )?;

    for i in 0..a.rows() {
        for j in 0..a.columns() {
            if a[(i, j)].is_nan() {
                a[(i, j)] = interp.value(&[i, j])?;
            }
        }
    }
    Ok(())
}

/// Convenience wrapper for [`laplace_interpolation`] using default `rel_tol = 1e-6` and
/// `max_iter_multiplier = 10`.
pub fn laplace_interpolation_default(a: &mut Matrix, x: &[Real], y: &[Real]) -> Result<()> {
    laplace_interpolation(
        a,
        x,
        y,
        LaplaceInterpolation::DEFAULT_REL_TOL,
        LaplaceInterpolation::DEFAULT_MAX_ITER_MULTIPLIER,
    )
}
