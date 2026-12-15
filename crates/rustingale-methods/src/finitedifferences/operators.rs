//! Multi-dimensional finite-difference linear operators.
//!
//! Mirrors `fdmlinearop.hpp`, `fdmlinearopcomposite.hpp`,
//! `triplebandlinearop.{hpp,cpp}`, `ninepointlinearop.{hpp,cpp}`,
//! `firstderivativeop.{hpp,cpp}`, `secondderivativeop.{hpp,cpp}`,
//! `secondordermixedderivativeop.{hpp,cpp}`, and `nthorderderivativeop.{hpp,cpp}`.

use crate::finitedifferences::meshers::{FdmLinearOpLayout, FdmMesher};
use rustingale_core::{Integer, QlError, Real, Result, Size, Time, close, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_math::numerical_differentiation::calc_weights;
use std::sync::Arc;

/// Linear operator acting on finite-difference solution vectors (`QuantLib::FdmLinearOp`).
pub trait FdmLinearOp: Send + Sync {
    /// Applies the operator to vector `r`.
    fn apply(&self, r: &Array) -> Result<Array>;

    /// Applies the operator to vector `r`, writing the result into `out`.
    fn apply_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        let res = self.apply(r)?;
        ql_require!(
            out.len() == res.len(),
            "inconsistent output buffer length in apply_into ({} vs {})",
            out.len(),
            res.len()
        );
        out.copy_from_slice(res.as_slice());
        Ok(())
    }

    /// Exports the operator as a sparse matrix.
    fn to_matrix(&self) -> Result<SparseMatrix>;
}

/// Time-dependent composite linear operator supporting directional ADI splittings
/// (`QuantLib::FdmLinearOpComposite`).
pub trait FdmLinearOpComposite: FdmLinearOp {
    /// Number of spatial directions (splittings).
    fn size(&self) -> Size;

    /// Sets the active time window `[t1, t2]` with $t_1 \le t_2$.
    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()>;

    /// Applies the mixed-derivative portion of the operator.
    fn apply_mixed(&self, r: &Array) -> Result<Array>;

    /// Applies the mixed-derivative portion of the operator into `out`.
    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        let res = self.apply_mixed(r)?;
        ql_require!(
            out.len() == res.len(),
            "inconsistent output buffer length in apply_mixed_into ({} vs {})",
            out.len(),
            res.len()
        );
        out.copy_from_slice(res.as_slice());
        Ok(())
    }

    /// Applies the 1-D splitting along `direction`.
    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array>;

    /// Applies the 1-D splitting along `direction` into `out`.
    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        let res = self.apply_direction(direction, r)?;
        ql_require!(
            out.len() == res.len(),
            "inconsistent output buffer length in apply_direction_into ({} vs {})",
            out.len(),
            res.len()
        );
        out.copy_from_slice(res.as_slice());
        Ok(())
    }

    /// Solves $(I - s L_{\text{direction}}) x = r$.
    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array>;

    /// Solves $(I - s L_{\text{direction}}) x = r$ into `out`, reusing `temp`.
    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        s: Real,
        out: &mut [Real],
        _temp: &mut Vec<Real>,
    ) -> Result<()> {
        let res = self.solve_splitting(direction, r, s)?;
        ql_require!(
            out.len() == res.len(),
            "inconsistent output buffer length in solve_splitting_into ({} vs {})",
            out.len(),
            res.len()
        );
        out.copy_from_slice(res.as_slice());
        Ok(())
    }

    /// Applies an incomplete-LU or splitting preconditioner for iterative schemes.
    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array>;

    /// Optional per-direction sparse-matrix decomposition.
    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Err(QlError::InvalidOperation(
            "sparse matrix decomposition not implemented".to_string(),
        ))
    }
}

/// Triple-band linear operator acting along a single grid axis (`QuantLib::TripleBandLinearOp`).
#[derive(Clone)]
pub struct TripleBandLinearOp {
    direction: Size,
    i0: Arc<[Size]>,
    i2: Arc<[Size]>,
    reverse_index: Arc<[Size]>,
    lower: Vec<Real>,
    diag: Vec<Real>,
    upper: Vec<Real>,
    mesher: Arc<dyn FdmMesher>,
}

impl std::fmt::Debug for TripleBandLinearOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TripleBandLinearOp")
            .field("direction", &self.direction)
            .field("size", &self.diag.len())
            .finish_non_exhaustive()
    }
}

impl TripleBandLinearOp {
    /// Constructs a zero-initialized triple-band operator along `direction` on `mesher`.
    pub fn new(direction: Size, mesher: Arc<dyn FdmMesher>) -> Result<Self> {
        let layout = mesher.layout();
        let n = layout.size();
        ql_require!(
            direction < layout.dim().len(),
            "direction {direction} out of range for dimension {}",
            layout.dim().len()
        );

        let mut new_dim = layout.dim().to_vec();
        new_dim.swap(0, direction);
        let mut new_spacing = FdmLinearOpLayout::new(new_dim)?.spacing().to_vec();
        new_spacing.swap(0, direction);

        let mut i0 = vec![0_usize; n];
        let mut i2 = vec![0_usize; n];
        let mut reverse_index = vec![0_usize; n];

        layout.for_each_point(|iter| {
            let i = iter.index();
            i0[i] = layout.neighbourhood(iter, direction, -1);
            i2[i] = layout.neighbourhood(iter, direction, 1);
            let new_index: Size = iter
                .coordinates()
                .iter()
                .zip(new_spacing.iter())
                .map(|(&c, &s)| c * s)
                .sum();
            reverse_index[new_index] = i;
        });

        Ok(Self {
            direction,
            i0: Arc::from(i0),
            i2: Arc::from(i2),
            reverse_index: Arc::from(reverse_index),
            lower: vec![0.0; n],
            diag: vec![0.0; n],
            upper: vec![0.0; n],
            mesher,
        })
    }

    /// Lower band coefficients.
    pub fn lower(&self) -> &[Real] {
        &self.lower
    }

    /// Mutable lower band coefficients.
    pub fn lower_mut(&mut self) -> &mut [Real] {
        &mut self.lower
    }

    /// Diagonal coefficients.
    pub fn diag(&self) -> &[Real] {
        &self.diag
    }

    /// Mutable diagonal coefficients.
    pub fn diag_mut(&mut self) -> &mut [Real] {
        &mut self.diag
    }

    /// Upper band coefficients.
    pub fn upper(&self) -> &[Real] {
        &self.upper
    }

    /// Mutable upper band coefficients.
    pub fn upper_mut(&mut self) -> &mut [Real] {
        &mut self.upper
    }

    /// Direction index.
    pub const fn direction(&self) -> Size {
        self.direction
    }

    /// Associated mesher.
    pub fn mesher(&self) -> &Arc<dyn FdmMesher> {
        &self.mesher
    }

    /// Computes `self = a * x + y + b` (affine band combination).
    pub fn axpyb(&mut self, a: &Array, x: &Self, y: &Self, b: &Array) -> Result<()> {
        self.axpyb_scaled(a.as_slice(), x, &[], y, b.as_slice())
    }

    /// Computes `self = diag(a) * x + diag(y_scale) * y + diag(b)` without cloning `y`.
    ///
    /// Empty `a` or `b` omits that term; empty `y_scale` scales `y` by `1.0`.
    /// Length-`1` slices broadcast across all grid points.
    pub fn axpyb_scaled(
        &mut self,
        a: &[Real],
        x: &Self,
        y_scale: &[Real],
        y: &Self,
        b: &[Real],
    ) -> Result<()> {
        let size = self.mesher.layout().size();
        ql_require!(
            self.diag.len() == size
                && self.lower.len() == size
                && self.upper.len() == size
                && x.diag.len() == size
                && x.lower.len() == size
                && x.upper.len() == size
                && y.diag.len() == size
                && y.lower.len() == size
                && y.upper.len() == size,
            "TripleBandLinearOp size mismatch in axpyb"
        );
        ql_require!(
            a.is_empty() || a.len() == 1 || a.len() == size,
            "inconsistent length of a ({}) in axpyb (expected 0, 1, or {size})",
            a.len()
        );
        ql_require!(
            y_scale.is_empty() || y_scale.len() == 1 || y_scale.len() == size,
            "inconsistent length of y_scale ({}) in axpyb (expected 0, 1, or {size})",
            y_scale.len()
        );
        ql_require!(
            b.is_empty() || b.len() == 1 || b.len() == size,
            "inconsistent length of b ({}) in axpyb (expected 0, 1, or {size})",
            b.len()
        );

        let one = [1.0_f64];
        let ys = if y_scale.is_empty() { &one } else { y_scale };
        let yinc = usize::from(ys.len() > 1);

        let s_diag = &mut self.diag[..size];
        let s_lower = &mut self.lower[..size];
        let s_upper = &mut self.upper[..size];
        let x_diag = &x.diag[..size];
        let x_lower = &x.lower[..size];
        let x_upper = &x.upper[..size];
        let y_diag = &y.diag[..size];
        let y_lower = &y.lower[..size];
        let y_upper = &y.upper[..size];

        if a.is_empty() {
            if b.is_empty() {
                if y_scale.is_empty() {
                    s_diag.copy_from_slice(y_diag);
                    s_lower.copy_from_slice(y_lower);
                    s_upper.copy_from_slice(y_upper);
                } else {
                    for i in 0..size {
                        let k = ys[i * yinc];
                        s_diag[i] = k * y_diag[i];
                        s_lower[i] = k * y_lower[i];
                        s_upper[i] = k * y_upper[i];
                    }
                }
            } else {
                let binc = usize::from(b.len() > 1);
                for i in 0..size {
                    let k = ys[i * yinc];
                    s_diag[i] = k * y_diag[i] + b[i * binc];
                    s_lower[i] = k * y_lower[i];
                    s_upper[i] = k * y_upper[i];
                }
            }
        } else if b.is_empty() {
            let ainc = usize::from(a.len() > 1);
            for i in 0..size {
                let s = a[i * ainc];
                let k = ys[i * yinc];
                s_diag[i] = k * y_diag[i] + s * x_diag[i];
                s_lower[i] = k * y_lower[i] + s * x_lower[i];
                s_upper[i] = k * y_upper[i] + s * x_upper[i];
            }
        } else {
            let ainc = usize::from(a.len() > 1);
            let binc = usize::from(b.len() > 1);
            for i in 0..size {
                let s = a[i * ainc];
                let k = ys[i * yinc];
                s_diag[i] = k * y_diag[i] + s * x_diag[i] + b[i * binc];
                s_lower[i] = k * y_lower[i] + s * x_lower[i];
                s_upper[i] = k * y_upper[i] + s * x_upper[i];
            }
        }
        Ok(())
    }

    /// Returns `self + other`.
    pub fn add_op(&self, other: &Self) -> Result<Self> {
        ql_require!(
            self.diag.len() == other.diag.len(),
            "TripleBandLinearOp size mismatch"
        );
        let mut ret = self.clone();
        for i in 0..ret.diag.len() {
            ret.lower[i] += other.lower[i];
            ret.diag[i] += other.diag[i];
            ret.upper[i] += other.upper[i];
        }
        Ok(ret)
    }

    /// Adds vector `u` onto the main diagonal.
    pub fn add_array(&self, u: &Array) -> Result<Self> {
        let n = self.diag.len();
        ql_require!(u.len() == n, "inconsistent length of array");
        let mut ret = self.clone();
        for i in 0..n {
            ret.diag[i] += u[i];
        }
        Ok(ret)
    }

    /// Left-multiplies by `diag(u)` (`diag(u) * self`).
    pub fn mult(&self, u: &Array) -> Result<Self> {
        let n = self.diag.len();
        ql_require!(u.len() == n, "inconsistent length of array");
        let mut ret = self.clone();
        for i in 0..n {
            let s = u[i];
            ret.lower[i] *= s;
            ret.diag[i] *= s;
            ret.upper[i] *= s;
        }
        Ok(ret)
    }

    /// Right-multiplies by `diag(u)` (`self * diag(u)`).
    pub fn mult_r(&self, u: &Array) -> Result<Self> {
        let n = self.diag.len();
        ql_require!(u.len() == n, "inconsistent length of rhs");
        let mut ret = self.clone();
        for i in 0..n {
            ret.lower[i] *= u[self.i0[i]];
            ret.diag[i] *= u[i];
            ret.upper[i] *= u[self.i2[i]];
        }
        Ok(ret)
    }

    /// Solves $(a \cdot \text{self} + b I) x = r$ via Thomas tridiagonal elimination.
    pub fn solve_splitting(&self, r: &Array, a: Real, b: Real) -> Result<Array> {
        let size = self.mesher.layout().size();
        let mut out = vec![0.0_f64; size];
        let mut temp = vec![0.0_f64; size];
        self.solve_splitting_into(r.as_slice(), a, b, &mut out, &mut temp)?;
        Ok(Array::from_vec(out))
    }

    /// Solves $(a \cdot \text{self} + b I) x = r$ into `out`, reusing `temp`.
    pub fn solve_splitting_into(
        &self,
        r: &[Real],
        a: Real,
        b: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        let size = self.mesher.layout().size();
        ql_require!(r.len() == size, "inconsistent size of rhs");
        ql_require!(out.len() == size, "inconsistent size of out");
        if size == 0 {
            return Ok(());
        }

        let r = &r[..size];
        let out = &mut out[..size];
        let lower = &self.lower[..size];
        let diag = &self.diag[..size];
        let upper = &self.upper[..size];

        if size == 1 {
            let i0 = if self.direction == 0 {
                0
            } else {
                self.reverse_index[0]
            };
            let beta = a * diag[i0] + b;
            ql_require!(!close(beta, 0.0), "division by zero in solve_splitting");
            out[i0] = r[i0] / beta;
            return Ok(());
        }

        if temp.len() < size {
            temp.resize(size, 0.0);
        }
        let temp = &mut temp[..size];

        if self.direction == 0 {
            let mut beta = a * diag[0] + b;
            ql_require!(!close(beta, 0.0), "division by zero in solve_splitting");
            beta = 1.0 / beta;
            out[0] = r[0] * beta;

            for j in 1..size {
                let t_j = a * upper[j - 1] * beta;
                temp[j] = t_j;
                beta = b + a * (diag[j] - t_j * lower[j]);
                ql_require!(!close(beta, 0.0), "division by zero in solve_splitting");
                beta = 1.0 / beta;
                out[j] = (r[j] - a * lower[j] * out[j - 1]) * beta;
            }

            for j in (1..=(size - 2)).rev() {
                out[j] -= temp[j + 1] * out[j + 1];
            }
            out[0] -= temp[1] * out[1];
        } else {
            let rev = &self.reverse_index[..size];
            let mut previous = rev[0];
            let mut beta = a * diag[previous] + b;
            ql_require!(!close(beta, 0.0), "division by zero in solve_splitting");
            beta = 1.0 / beta;
            out[previous] = r[previous] * beta;

            for j in 1..size {
                let current = rev[j];
                let t_j = a * upper[previous] * beta;
                temp[j] = t_j;
                beta = b + a * (diag[current] - t_j * lower[current]);
                ql_require!(!close(beta, 0.0), "division by zero in solve_splitting");
                beta = 1.0 / beta;
                out[current] = (r[current] - a * lower[current] * out[previous]) * beta;
                previous = current;
            }

            for j in (1..=(size - 2)).rev() {
                let ij = rev[j];
                let ij1 = rev[j + 1];
                out[ij] -= temp[j + 1] * out[ij1];
            }
            out[rev[0]] -= temp[1] * out[rev[1]];
        }
        Ok(())
    }

    /// Computes `out = self * r` directly on slices.
    pub fn apply_into_slice(&self, r: &[Real], out: &mut [Real]) -> Result<()> {
        let size = self.mesher.layout().size();
        ql_require!(r.len() == size, "inconsistent length of r");
        ql_require!(out.len() == size, "inconsistent length of out");
        let r = &r[..size];
        let out = &mut out[..size];
        let i0 = &self.i0[..size];
        let i2 = &self.i2[..size];
        let lower = &self.lower[..size];
        let diag = &self.diag[..size];
        let upper = &self.upper[..size];
        for i in 0..size {
            out[i] = r[i0[i]] * lower[i] + r[i] * diag[i] + r[i2[i]] * upper[i];
        }
        Ok(())
    }

    /// Accumulates `out += self * r` directly on slices.
    pub fn apply_add_into_slice(&self, r: &[Real], out: &mut [Real]) -> Result<()> {
        let size = self.mesher.layout().size();
        ql_require!(r.len() == size, "inconsistent length of r");
        ql_require!(out.len() == size, "inconsistent length of out");
        let r = &r[..size];
        let out = &mut out[..size];
        let i0 = &self.i0[..size];
        let i2 = &self.i2[..size];
        let lower = &self.lower[..size];
        let diag = &self.diag[..size];
        let upper = &self.upper[..size];
        for i in 0..size {
            out[i] += r[i0[i]] * lower[i] + r[i] * diag[i] + r[i2[i]] * upper[i];
        }
        Ok(())
    }
}

impl FdmLinearOp for TripleBandLinearOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        let size = self.mesher.layout().size();
        let mut out = vec![0.0_f64; size];
        self.apply_into_slice(r.as_slice(), &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        self.apply_into_slice(r.as_slice(), out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let n = self.mesher.layout().size();
        let mut m = SparseMatrix::new(n, n);
        for i in 0..n {
            let v0 = m.get(i, self.i0[i]) + self.lower[i];
            m.set(i, self.i0[i], v0);
            let vd = m.get(i, i) + self.diag[i];
            m.set(i, i, vd);
            let v2 = m.get(i, self.i2[i]) + self.upper[i];
            m.set(i, self.i2[i], v2);
        }
        Ok(m)
    }
}

/// First-order spatial derivative operator (`QuantLib::FirstDerivativeOp`).
pub fn first_derivative_op(
    direction: Size,
    mesher: &Arc<dyn FdmMesher>,
) -> Result<TripleBandLinearOp> {
    let mut op = TripleBandLinearOp::new(direction, mesher.clone())?;
    let dim_dir = mesher.layout().dim()[direction];
    mesher.layout().try_for_each_point(|iter| {
        let i = iter.index();
        let co = iter.coordinates()[direction];
        let hm = mesher.dminus(iter, direction);
        let hp = mesher.dplus(iter, direction);
        if co == 0 {
            let hp_val = hp.ok_or_else(|| QlError::InvalidArgument("missing dplus".to_string()))?;
            op.lower[i] = 0.0;
            op.upper[i] = 1.0 / hp_val;
            op.diag[i] = -op.upper[i];
        } else if co == dim_dir - 1 {
            let hm_val =
                hm.ok_or_else(|| QlError::InvalidArgument("missing dminus".to_string()))?;
            op.diag[i] = 1.0 / hm_val;
            op.lower[i] = -op.diag[i];
            op.upper[i] = 0.0;
        } else {
            let hm_val =
                hm.ok_or_else(|| QlError::InvalidArgument("missing dminus".to_string()))?;
            let hp_val = hp.ok_or_else(|| QlError::InvalidArgument("missing dplus".to_string()))?;
            let zetam1 = hm_val * (hm_val + hp_val);
            let zeta0 = hm_val * hp_val;
            let zetap1 = hp_val * (hm_val + hp_val);
            op.lower[i] = -hp_val / zetam1;
            op.diag[i] = (hp_val - hm_val) / zeta0;
            op.upper[i] = hm_val / zetap1;
        }
        Ok(())
    })?;
    Ok(op)
}

/// Second-order spatial derivative operator (`QuantLib::SecondDerivativeOp`).
pub fn second_derivative_op(
    direction: Size,
    mesher: &Arc<dyn FdmMesher>,
) -> Result<TripleBandLinearOp> {
    let mut op = TripleBandLinearOp::new(direction, mesher.clone())?;
    let dim_dir = mesher.layout().dim()[direction];
    mesher.layout().try_for_each_point(|iter| {
        let i = iter.index();
        let co = iter.coordinates()[direction];
        if co == 0 || co == dim_dir - 1 {
            op.lower[i] = 0.0;
            op.diag[i] = 0.0;
            op.upper[i] = 0.0;
        } else {
            let hm = mesher
                .dminus(iter, direction)
                .ok_or_else(|| QlError::InvalidArgument("missing dminus".to_string()))?;
            let hp = mesher
                .dplus(iter, direction)
                .ok_or_else(|| QlError::InvalidArgument("missing dplus".to_string()))?;
            let zetam1 = hm * (hm + hp);
            let zeta0 = hm * hp;
            let zetap1 = hp * (hm + hp);
            op.lower[i] = 2.0 / zetam1;
            op.diag[i] = -2.0 / zeta0;
            op.upper[i] = 2.0 / zetap1;
        }
        Ok(())
    })?;
    Ok(op)
}

/// Nine-point linear operator acting across two grid axes (`QuantLib::NinePointLinearOp`).
#[derive(Clone)]
pub struct NinePointLinearOp {
    d0: Size,
    d1: Size,
    i00: Arc<[Size]>,
    i10: Arc<[Size]>,
    i20: Arc<[Size]>,
    i01: Arc<[Size]>,
    i21: Arc<[Size]>,
    i02: Arc<[Size]>,
    i12: Arc<[Size]>,
    i22: Arc<[Size]>,
    a00: Vec<Real>,
    a10: Vec<Real>,
    a20: Vec<Real>,
    a01: Vec<Real>,
    a11: Vec<Real>,
    a21: Vec<Real>,
    a02: Vec<Real>,
    a12: Vec<Real>,
    a22: Vec<Real>,
    mesher: Arc<dyn FdmMesher>,
}

impl std::fmt::Debug for NinePointLinearOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NinePointLinearOp")
            .field("d0", &self.d0)
            .field("d1", &self.d1)
            .field("size", &self.a11.len())
            .finish_non_exhaustive()
    }
}

impl NinePointLinearOp {
    /// Creates a zero-initialized 9-point stencil operator for directions `(d0, d1)`.
    pub fn new(d0: Size, d1: Size, mesher: Arc<dyn FdmMesher>) -> Result<Self> {
        let layout = mesher.layout();
        let ndims = layout.dim().len();
        ql_require!(
            d0 != d1 && d0 < ndims && d1 < ndims,
            "inconsistent derivative directions ({d0}, {d1}) for {ndims}-D mesher"
        );
        let n = layout.size();
        let mut i00 = vec![0; n];
        let mut i10 = vec![0; n];
        let mut i20 = vec![0; n];
        let mut i01 = vec![0; n];
        let mut i21 = vec![0; n];
        let mut i02 = vec![0; n];
        let mut i12 = vec![0; n];
        let mut i22 = vec![0; n];
        layout.for_each_point(|iter| {
            let i = iter.index();
            i10[i] = layout.neighbourhood(iter, d1, -1);
            i01[i] = layout.neighbourhood(iter, d0, -1);
            i21[i] = layout.neighbourhood(iter, d0, 1);
            i12[i] = layout.neighbourhood(iter, d1, 1);
            i00[i] = layout.neighbourhood_2d(iter, d0, -1, d1, -1);
            i20[i] = layout.neighbourhood_2d(iter, d0, 1, d1, -1);
            i02[i] = layout.neighbourhood_2d(iter, d0, -1, d1, 1);
            i22[i] = layout.neighbourhood_2d(iter, d0, 1, d1, 1);
        });
        Ok(Self {
            d0,
            d1,
            i00: Arc::from(i00),
            i10: Arc::from(i10),
            i20: Arc::from(i20),
            i01: Arc::from(i01),
            i21: Arc::from(i21),
            i02: Arc::from(i02),
            i12: Arc::from(i12),
            i22: Arc::from(i22),
            a00: vec![0.0; n],
            a10: vec![0.0; n],
            a20: vec![0.0; n],
            a01: vec![0.0; n],
            a11: vec![0.0; n],
            a21: vec![0.0; n],
            a02: vec![0.0; n],
            a12: vec![0.0; n],
            a22: vec![0.0; n],
            mesher,
        })
    }

    /// Scales every row by `u[i]`.
    pub fn mult(&self, u: &Array) -> Result<Self> {
        let n = self.a11.len();
        ql_require!(u.len() == n, "inconsistent length of u");
        let mut ret = self.clone();
        for i in 0..n {
            let s = u[i];
            ret.a00[i] *= s;
            ret.a01[i] *= s;
            ret.a02[i] *= s;
            ret.a10[i] *= s;
            ret.a11[i] *= s;
            ret.a12[i] *= s;
            ret.a20[i] *= s;
            ret.a21[i] *= s;
            ret.a22[i] *= s;
        }
        Ok(ret)
    }

    /// Computes `out = self * u` directly on slices.
    pub fn apply_into_slice(&self, u: &[Real], out: &mut [Real]) -> Result<()> {
        let n = self.mesher.layout().size();
        ql_require!(
            u.len() == n,
            "inconsistent length of u ({} vs {n})",
            u.len()
        );
        ql_require!(
            out.len() == n,
            "inconsistent length of out ({} vs {n})",
            out.len()
        );
        let u = &u[..n];
        let out = &mut out[..n];
        let (a00, a01, a02) = (&self.a00[..n], &self.a01[..n], &self.a02[..n]);
        let (a10, a11, a12) = (&self.a10[..n], &self.a11[..n], &self.a12[..n]);
        let (a20, a21, a22) = (&self.a20[..n], &self.a21[..n], &self.a22[..n]);
        let (i00, i01, i02) = (&self.i00[..n], &self.i01[..n], &self.i02[..n]);
        let (i10, i12) = (&self.i10[..n], &self.i12[..n]);
        let (i20, i21, i22) = (&self.i20[..n], &self.i21[..n], &self.i22[..n]);
        for i in 0..n {
            out[i] = a00[i] * u[i00[i]]
                + a01[i] * u[i01[i]]
                + a02[i] * u[i02[i]]
                + a10[i] * u[i10[i]]
                + a11[i] * u[i]
                + a12[i] * u[i12[i]]
                + a20[i] * u[i20[i]]
                + a21[i] * u[i21[i]]
                + a22[i] * u[i22[i]];
        }
        Ok(())
    }

    /// Accumulates `out += self * u` directly on slices.
    pub fn apply_add_into_slice(&self, u: &[Real], out: &mut [Real]) -> Result<()> {
        let n = self.mesher.layout().size();
        ql_require!(
            u.len() == n,
            "inconsistent length of u ({} vs {n})",
            u.len()
        );
        ql_require!(
            out.len() == n,
            "inconsistent length of out ({} vs {n})",
            out.len()
        );
        let u = &u[..n];
        let out = &mut out[..n];
        let (a00, a01, a02) = (&self.a00[..n], &self.a01[..n], &self.a02[..n]);
        let (a10, a11, a12) = (&self.a10[..n], &self.a11[..n], &self.a12[..n]);
        let (a20, a21, a22) = (&self.a20[..n], &self.a21[..n], &self.a22[..n]);
        let (i00, i01, i02) = (&self.i00[..n], &self.i01[..n], &self.i02[..n]);
        let (i10, i12) = (&self.i10[..n], &self.i12[..n]);
        let (i20, i21, i22) = (&self.i20[..n], &self.i21[..n], &self.i22[..n]);
        for i in 0..n {
            out[i] += a00[i] * u[i00[i]]
                + a01[i] * u[i01[i]]
                + a02[i] * u[i02[i]]
                + a10[i] * u[i10[i]]
                + a11[i] * u[i]
                + a12[i] * u[i12[i]]
                + a20[i] * u[i20[i]]
                + a21[i] * u[i21[i]]
                + a22[i] * u[i22[i]];
        }
        Ok(())
    }

    /// Accumulates `out += scale * (self * u)` directly on slices.
    pub fn apply_add_scaled_into_slice(
        &self,
        u: &[Real],
        scale: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        let n = self.mesher.layout().size();
        ql_require!(
            u.len() == n,
            "inconsistent length of u ({} vs {n})",
            u.len()
        );
        ql_require!(
            scale.len() == n,
            "inconsistent length of scale ({} vs {n})",
            scale.len()
        );
        ql_require!(
            out.len() == n,
            "inconsistent length of out ({} vs {n})",
            out.len()
        );
        let u = &u[..n];
        let scale = &scale[..n];
        let out = &mut out[..n];
        let (a00, a01, a02) = (&self.a00[..n], &self.a01[..n], &self.a02[..n]);
        let (a10, a11, a12) = (&self.a10[..n], &self.a11[..n], &self.a12[..n]);
        let (a20, a21, a22) = (&self.a20[..n], &self.a21[..n], &self.a22[..n]);
        let (i00, i01, i02) = (&self.i00[..n], &self.i01[..n], &self.i02[..n]);
        let (i10, i12) = (&self.i10[..n], &self.i12[..n]);
        let (i20, i21, i22) = (&self.i20[..n], &self.i21[..n], &self.i22[..n]);
        for i in 0..n {
            out[i] += scale[i]
                * (a00[i] * u[i00[i]]
                    + a01[i] * u[i01[i]]
                    + a02[i] * u[i02[i]]
                    + a10[i] * u[i10[i]]
                    + a11[i] * u[i]
                    + a12[i] * u[i12[i]]
                    + a20[i] * u[i20[i]]
                    + a21[i] * u[i21[i]]
                    + a22[i] * u[i22[i]]);
        }
        Ok(())
    }
}

impl FdmLinearOp for NinePointLinearOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let n = self.mesher.layout().size();
        let mut out = vec![0.0_f64; n];
        self.apply_into_slice(u.as_slice(), &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        self.apply_into_slice(u.as_slice(), out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let n = self.mesher.layout().size();
        let mut m = SparseMatrix::new(n, n);
        for i in 0..n {
            let add_pt = |mat: &mut SparseMatrix, col: Size, val: Real| {
                let cur = mat.get(i, col);
                mat.set(i, col, cur + val);
            };
            add_pt(&mut m, self.i00[i], self.a00[i]);
            add_pt(&mut m, self.i01[i], self.a01[i]);
            add_pt(&mut m, self.i02[i], self.a02[i]);
            add_pt(&mut m, self.i10[i], self.a10[i]);
            add_pt(&mut m, i, self.a11[i]);
            add_pt(&mut m, self.i12[i], self.a12[i]);
            add_pt(&mut m, self.i20[i], self.a20[i]);
            add_pt(&mut m, self.i21[i], self.a21[i]);
            add_pt(&mut m, self.i22[i], self.a22[i]);
        }
        Ok(m)
    }
}

fn set_mixed_point(
    op: &mut NinePointLinearOp,
    mesher: &dyn FdmMesher,
    iter: &crate::finitedifferences::meshers::FdmLinearOpIterator,
    d0: Size,
    d1: Size,
    dim0: Size,
    dim1: Size,
) {
    let i = iter.index();
    let c0 = iter.coordinates()[d0];
    let c1 = iter.coordinates()[d1];
    let hm0 = mesher.dminus(iter, d0).unwrap_or(1.0);
    let hp0 = mesher.dplus(iter, d0).unwrap_or(1.0);
    let hm1 = mesher.dminus(iter, d1).unwrap_or(1.0);
    let hp1 = mesher.dplus(iter, d1).unwrap_or(1.0);

    if c0 == 0 && c1 == 0 {
        let val = 1.0 / (hp0 * hp1);
        op.a11[i] = val;
        op.a22[i] = val;
        op.a21[i] = -val;
        op.a12[i] = -val;
    } else if c0 == dim0 - 1 && c1 == 0 {
        let val = 1.0 / (hm0 * hp1);
        op.a01[i] = val;
        op.a12[i] = val;
        op.a11[i] = -val;
        op.a02[i] = -val;
    } else if c0 == 0 && c1 == dim1 - 1 {
        let val = 1.0 / (hp0 * hm1);
        op.a10[i] = val;
        op.a21[i] = val;
        op.a20[i] = -val;
        op.a11[i] = -val;
    } else if c0 == dim0 - 1 && c1 == dim1 - 1 {
        let val = 1.0 / (hm0 * hm1);
        op.a00[i] = val;
        op.a11[i] = val;
        op.a10[i] = -val;
        op.a01[i] = -val;
    } else {
        set_mixed_edge_or_interior(op, i, c0, c1, dim0, dim1, hm0, hp0, hm1, hp1);
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches 5 grid stencils without extra structs"
)]
fn set_mixed_edge_or_interior(
    op: &mut NinePointLinearOp,
    i: Size,
    c0: Size,
    c1: Size,
    dim0: Size,
    dim1: Size,
    hm0: Real,
    hp0: Real,
    hm1: Real,
    hp1: Real,
) {
    let zetam1 = hm0 * (hm0 + hp0);
    let zeta0 = hm0 * hp0;
    let zetap1 = hp0 * (hm0 + hp0);
    let phim1 = hm1 * (hm1 + hp1);
    let phi0 = hm1 * hp1;
    let phip1 = hp1 * (hm1 + hp1);

    if c0 == 0 {
        op.a10[i] = hp1 / (hp0 * phim1);
        op.a20[i] = -op.a10[i];
        op.a21[i] = (hp1 - hm1) / (hp0 * phi0);
        op.a11[i] = -op.a21[i];
        op.a22[i] = hm1 / (hp0 * phip1);
        op.a12[i] = -op.a22[i];
    } else if c0 == dim0 - 1 {
        op.a00[i] = hp1 / (hm0 * phim1);
        op.a10[i] = -op.a00[i];
        op.a11[i] = (hp1 - hm1) / (hm0 * phi0);
        op.a01[i] = -op.a11[i];
        op.a12[i] = hm1 / (hm0 * phip1);
        op.a02[i] = -op.a12[i];
    } else if c1 == 0 {
        op.a01[i] = hp0 / (zetam1 * hp1);
        op.a02[i] = -op.a01[i];
        op.a12[i] = (hp0 - hm0) / (zeta0 * hp1);
        op.a11[i] = -op.a12[i];
        op.a22[i] = hm0 / (zetap1 * hp1);
        op.a21[i] = -op.a22[i];
    } else if c1 == dim1 - 1 {
        op.a00[i] = hp0 / (zetam1 * hm1);
        op.a01[i] = -op.a00[i];
        op.a11[i] = (hp0 - hm0) / (zeta0 * hm1);
        op.a10[i] = -op.a11[i];
        op.a21[i] = hm0 / (zetap1 * hm1);
        op.a20[i] = -op.a21[i];
    } else {
        op.a00[i] = hp0 * hp1 / (zetam1 * phim1);
        op.a10[i] = -(hp0 - hm0) * hp1 / (zeta0 * phim1);
        op.a20[i] = -hm0 * hp1 / (zetap1 * phim1);
        op.a01[i] = -hp0 * (hp1 - hm1) / (zetam1 * phi0);
        op.a11[i] = (hp0 - hm0) * (hp1 - hm1) / (zeta0 * phi0);
        op.a21[i] = hm0 * (hp1 - hm1) / (zetap1 * phi0);
        op.a02[i] = -hp0 * hm1 / (zetam1 * phip1);
        op.a12[i] = hm1 * (hp0 - hm0) / (zeta0 * phip1);
        op.a22[i] = hm0 * hm1 / (zetap1 * phip1);
    }
}

/// Second-order mixed spatial derivative $\partial^2 / (\partial x_{d_0}\partial x_{d_1})$
/// (`QuantLib::SecondOrderMixedDerivativeOp`).
pub fn second_order_mixed_derivative_op(
    d0: Size,
    d1: Size,
    mesher: &Arc<dyn FdmMesher>,
) -> Result<NinePointLinearOp> {
    let mut op = NinePointLinearOp::new(d0, d1, mesher.clone())?;
    let dim0 = mesher.layout().dim()[d0];
    let dim1 = mesher.layout().dim()[d1];
    mesher.layout().for_each_point(|iter| {
        set_mixed_point(&mut op, mesher.as_ref(), iter, d0, d1, dim0, dim1);
    });
    Ok(op)
}

/// Arbitrary-order spatial finite-difference derivative operator using Fornberg weights
/// (`QuantLib::NthOrderDerivativeOp`).
#[derive(Debug, Clone)]
pub struct NthOrderDerivativeOp {
    matrix: SparseMatrix,
}

impl NthOrderDerivativeOp {
    /// Builds an `order`-th derivative operator along `direction` with stencil size `n_points`.
    pub fn new(
        direction: Size,
        order: Size,
        n_points: Size,
        mesher: &dyn FdmMesher,
    ) -> Result<Self> {
        let layout = mesher.layout();
        ql_require!(
            direction < layout.dim().len(),
            "direction {direction} out of range for dimension {}",
            layout.dim().len()
        );
        let n = layout.size();
        let nx = layout.dim()[direction] as Integer;
        ql_require!(
            nx >= 2,
            "direction {direction} requires at least 2 grid points (got {nx})"
        );

        let raw = mesher.locations(direction);
        // Preserve sorted unique coordinate values along `direction`.
        let mut x_values: Vec<Real> = raw.iter().copied().collect();
        x_values.sort_by(f64::total_cmp);
        x_values.dedup_by(|a, b| (*a - *b).abs() <= 1e-15);
        ql_require!(
            x_values.len() as Integer == nx,
            "inconsistent set of grid values in direction {direction}"
        );

        let n_pts = n_points as Integer;
        ql_require!(
            n_pts > 1 && n_pts <= nx,
            "inconsistent number of points ({n_points})"
        );
        let h_points = n_pts / 2;
        let is_even = n_pts == 2 * h_points;

        let mut matrix = SparseMatrix::new(n, n);
        let mut x_offsets = Array::new(n_points);

        layout.try_for_each_point(|iter| {
            let ix = iter.coordinates()[direction] as Integer;
            let offset = (h_points - ix).max(0)
                - (h_points - (nx - usize::from(!is_even) as Integer - ix)).max(0);
            let ilx = ix - h_points + offset;

            for j in 0..n_pts {
                let idx = (ilx + j) as Size;
                x_offsets[j as Size] = x_values[idx] - x_values[ix as Size];
            }

            let weights = calc_weights(&x_offsets, order)?;
            let i = iter.index();
            for j in 0..n_pts {
                let k = layout.neighbourhood(iter, direction, ilx - ix + j);
                matrix.set(i, k, weights[j as Size]);
            }
            Ok(())
        })?;

        Ok(Self { matrix })
    }
}

impl FdmLinearOp for NthOrderDerivativeOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        rustingale_math::matrix_utilities::prod(&self.matrix, r)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        Ok(self.matrix.clone())
    }
}
