//! Dense 2-D real matrix backed by `nalgebra::DMatrix<f64>` matching `ql/math/matrix.hpp`.

use crate::array::Array;
use nalgebra::DMatrix;
use rustingale_core::{QlError, Real, Result, Size};
use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

/// Dense 2-D real numerical matrix (`QuantLib::Matrix`), backed by `nalgebra::DMatrix<Real>`.
///
/// # Examples
///
/// ```
/// use rustingale_math::Matrix;
///
/// let m = Matrix::identity(3);
/// assert_eq!(m.determinant()?, 1.0);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Matrix {
    inner: DMatrix<Real>,
}

impl Default for Matrix {
    fn default() -> Self {
        Self::zeros(0, 0)
    }
}

impl Matrix {
    /// Creates a `rows x cols` matrix filled with zeros.
    pub fn zeros(rows: Size, cols: Size) -> Self {
        Self {
            inner: DMatrix::zeros(rows, cols),
        }
    }

    /// Creates a `rows x cols` matrix filled with `value`.
    pub fn from_elem(rows: Size, cols: Size, value: Real) -> Self {
        Self {
            inner: DMatrix::from_element(rows, cols, value),
        }
    }

    /// Creates an `n x n` identity matrix.
    pub fn identity(n: Size) -> Self {
        Self {
            inner: DMatrix::identity(n, n),
        }
    }

    /// Creates a `rows x cols` matrix from row-major data.
    pub fn from_row_slice(rows: Size, cols: Size, data: &[Real]) -> Self {
        Self {
            inner: DMatrix::from_row_slice(rows, cols, data),
        }
    }

    /// Creates a `rows x cols` matrix from column-major data.
    pub fn from_column_slice(rows: Size, cols: Size, data: &[Real]) -> Self {
        Self {
            inner: DMatrix::from_column_slice(rows, cols, data),
        }
    }

    /// Creates a `rows x cols` matrix by evaluating `f(row, col)`.
    pub fn from_fn<F: FnMut(Size, Size) -> Real>(rows: Size, cols: Size, f: F) -> Self {
        Self {
            inner: DMatrix::from_fn(rows, cols, f),
        }
    }

    /// Creates a matrix from a slice of rows (`&[&[Real]]`).
    pub fn from_rows(rows: &[&[Real]]) -> Result<Self> {
        let nrows = rows.len();
        if nrows == 0 {
            return Ok(Self::default());
        }
        let ncols = rows[0].len();
        for (i, r) in rows.iter().enumerate() {
            if r.len() != ncols {
                return Err(QlError::InvalidArgument(format!(
                    "row {i} has length {}, expected {ncols}",
                    r.len()
                )));
            }
        }
        Ok(Self::from_fn(nrows, ncols, |r, c| rows[r][c]))
    }

    /// Wraps an existing `nalgebra::DMatrix<Real>`.
    pub fn from_dmatrix(inner: DMatrix<Real>) -> Self {
        Self { inner }
    }

    /// Returns a reference to the underlying `nalgebra::DMatrix<Real>`.
    #[inline]
    pub fn as_dmatrix(&self) -> &DMatrix<Real> {
        &self.inner
    }

    /// Returns a mutable reference to the underlying `nalgebra::DMatrix<Real>`.
    #[inline]
    pub fn as_dmatrix_mut(&mut self) -> &mut DMatrix<Real> {
        &mut self.inner
    }

    /// Consumes the matrix and returns the underlying `nalgebra::DMatrix<Real>`.
    #[inline]
    pub fn into_dmatrix(self) -> DMatrix<Real> {
        self.inner
    }

    /// Number of rows.
    #[inline]
    pub fn rows(&self) -> Size {
        self.inner.nrows()
    }

    /// Number of columns.
    #[inline]
    pub fn columns(&self) -> Size {
        self.inner.ncols()
    }

    /// Returns `true` if the matrix has zero rows or zero columns.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns the main diagonal as an [`Array`].
    pub fn diagonal(&self) -> Array {
        Array::from_dvector(self.inner.diagonal())
    }

    /// Extracts row `i` as an [`Array`].
    pub fn row(&self, i: Size) -> Array {
        Array::from_fn(self.columns(), |j| self[(i, j)])
    }

    /// Extracts column `j` as an [`Array`] via a contiguous slice copy.
    pub fn column(&self, j: Size) -> Array {
        Array::from_slice(self.column_slice(j))
    }

    /// Returns column `j` as a contiguous slice.
    #[inline]
    pub fn column_slice(&self, j: Size) -> &[Real] {
        let m = self.rows();
        let start = j * m;
        &self.inner.as_slice()[start..start + m]
    }

    /// Returns the transpose of this matrix (`QuantLib::transpose`).
    pub fn transpose(&self) -> Self {
        Self {
            inner: self.inner.transpose(),
        }
    }

    /// Returns the determinant of a square matrix (`QuantLib::determinant`).
    pub fn determinant(&self) -> Result<Real> {
        if self.rows() != self.columns() {
            return Err(QlError::InvalidArgument(format!(
                "determinant requires square matrix, got {}x{}",
                self.rows(),
                self.columns()
            )));
        }
        Ok(self.inner.determinant())
    }

    /// Returns the inverse of a non-singular square matrix (`QuantLib::inverse`).
    pub fn inverse(&self) -> Result<Self> {
        if self.rows() != self.columns() {
            return Err(QlError::InvalidArgument(format!(
                "inverse requires square matrix, got {}x{}",
                self.rows(),
                self.columns()
            )));
        }
        self.inner
            .clone()
            .try_inverse()
            .map(Self::from_dmatrix)
            .ok_or_else(|| QlError::InvalidOperation("matrix is singular".into()))
    }

    /// Outer product $v_1 v_2^T$ (`QuantLib::outerProduct`).
    pub fn outer_product(v1: &Array, v2: &Array) -> Self {
        Self::from_fn(v1.len(), v2.len(), |i, j| v1[i] * v2[j])
    }

    /// Frobenius norm $\sqrt{\sum_{i,j} A_{ij}^2}$.
    pub fn frobenius_norm(&self) -> Real {
        self.inner.norm()
    }
}

/// Free-function transpose matching `QuantLib::transpose`.
pub fn transpose(m: &Matrix) -> Matrix {
    m.transpose()
}

/// Free-function outer product matching `QuantLib::outerProduct`.
pub fn outer_product(v1: &Array, v2: &Array) -> Matrix {
    Matrix::outer_product(v1, v2)
}

/// Free-function inverse matching `QuantLib::inverse`.
pub fn inverse(m: &Matrix) -> Result<Matrix> {
    m.inverse()
}

/// Free-function determinant matching `QuantLib::determinant`.
pub fn determinant(m: &Matrix) -> Result<Real> {
    m.determinant()
}

impl Index<(Size, Size)> for Matrix {
    type Output = Real;

    #[inline]
    fn index(&self, (row, col): (Size, Size)) -> &Self::Output {
        &self.inner[(row, col)]
    }
}

impl IndexMut<(Size, Size)> for Matrix {
    #[inline]
    fn index_mut(&mut self, (row, col): (Size, Size)) -> &mut Self::Output {
        &mut self.inner[(row, col)]
    }
}

impl Neg for &Matrix {
    type Output = Matrix;
    fn neg(self) -> Matrix {
        Matrix {
            inner: -&self.inner,
        }
    }
}

impl Neg for Matrix {
    type Output = Self;
    fn neg(self) -> Self {
        Self { inner: -self.inner }
    }
}

impl Add<&Matrix> for &Matrix {
    type Output = Matrix;
    fn add(self, rhs: &Matrix) -> Matrix {
        assert_eq!(
            (self.rows(), self.columns()),
            (rhs.rows(), rhs.columns()),
            "Matrix + Matrix dimension mismatch"
        );
        Matrix {
            inner: &self.inner + &rhs.inner,
        }
    }
}
impl Add<Matrix> for Matrix {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += &rhs;
        self
    }
}
impl Add<&Matrix> for Matrix {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: &Self) -> Self {
        self += rhs;
        self
    }
}
impl Add<Matrix> for &Matrix {
    type Output = Matrix;
    #[inline]
    fn add(self, mut rhs: Matrix) -> Matrix {
        rhs += self;
        rhs
    }
}
impl AddAssign<&Matrix> for Matrix {
    fn add_assign(&mut self, rhs: &Self) {
        assert_eq!(
            (self.rows(), self.columns()),
            (rhs.rows(), rhs.columns()),
            "Matrix += Matrix dimension mismatch"
        );
        self.inner += &rhs.inner;
    }
}

impl Sub<&Matrix> for &Matrix {
    type Output = Matrix;
    fn sub(self, rhs: &Matrix) -> Matrix {
        assert_eq!(
            (self.rows(), self.columns()),
            (rhs.rows(), rhs.columns()),
            "Matrix - Matrix dimension mismatch"
        );
        Matrix {
            inner: &self.inner - &rhs.inner,
        }
    }
}
impl Sub<Matrix> for Matrix {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= &rhs;
        self
    }
}
impl Sub<&Matrix> for Matrix {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: &Self) -> Self {
        self -= rhs;
        self
    }
}
impl Sub<Matrix> for &Matrix {
    type Output = Matrix;
    fn sub(self, rhs: Matrix) -> Matrix {
        self - &rhs
    }
}
impl SubAssign<&Matrix> for Matrix {
    fn sub_assign(&mut self, rhs: &Self) {
        assert_eq!(
            (self.rows(), self.columns()),
            (rhs.rows(), rhs.columns()),
            "Matrix -= Matrix dimension mismatch"
        );
        self.inner -= &rhs.inner;
    }
}

// Matrix * Matrix
impl Mul<&Matrix> for &Matrix {
    type Output = Matrix;
    fn mul(self, rhs: &Matrix) -> Matrix {
        assert_eq!(
            self.columns(),
            rhs.rows(),
            "Matrix * Matrix dimension mismatch"
        );
        Matrix {
            inner: &self.inner * &rhs.inner,
        }
    }
}
impl Mul<Matrix> for Matrix {
    type Output = Self;
    fn mul(self, rhs: Self) -> Self {
        &self * &rhs
    }
}
impl Mul<&Matrix> for Matrix {
    type Output = Self;
    fn mul(self, rhs: &Self) -> Self {
        &self * rhs
    }
}
impl Mul<Matrix> for &Matrix {
    type Output = Matrix;
    fn mul(self, rhs: Matrix) -> Matrix {
        self * &rhs
    }
}

// Matrix * Array
impl Mul<&Array> for &Matrix {
    type Output = Array;
    fn mul(self, rhs: &Array) -> Array {
        assert_eq!(
            self.columns(),
            rhs.len(),
            "Matrix * Array dimension mismatch"
        );
        Array::from_dvector(&self.inner * rhs.as_dvector())
    }
}
impl Mul<Array> for &Matrix {
    type Output = Array;
    fn mul(self, rhs: Array) -> Array {
        self * &rhs
    }
}
impl Mul<&Array> for Matrix {
    type Output = Array;
    fn mul(self, rhs: &Array) -> Array {
        &self * rhs
    }
}
impl Mul<Array> for Matrix {
    type Output = Array;
    fn mul(self, rhs: Array) -> Array {
        &self * &rhs
    }
}

// Array * Matrix (row vector * matrix = (M^T * v))
impl Mul<&Matrix> for &Array {
    type Output = Array;
    fn mul(self, rhs: &Matrix) -> Array {
        assert_eq!(self.len(), rhs.rows(), "Array * Matrix dimension mismatch");
        Array::from_dvector(rhs.as_dmatrix().tr_mul(self.as_dvector()))
    }
}
impl Mul<Matrix> for &Array {
    type Output = Array;
    fn mul(self, rhs: Matrix) -> Array {
        self * &rhs
    }
}
impl Mul<&Matrix> for Array {
    type Output = Array;
    fn mul(self, rhs: &Matrix) -> Array {
        &self * rhs
    }
}
impl Mul<Matrix> for Array {
    type Output = Array;
    fn mul(self, rhs: Matrix) -> Array {
        &self * &rhs
    }
}

// Scalar multiplication and division
impl Mul<Real> for &Matrix {
    type Output = Matrix;
    fn mul(self, rhs: Real) -> Matrix {
        Matrix {
            inner: &self.inner * rhs,
        }
    }
}
impl Mul<Real> for Matrix {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: Real) -> Self {
        self *= rhs;
        self
    }
}
impl Mul<&Matrix> for Real {
    type Output = Matrix;
    #[inline]
    fn mul(self, rhs: &Matrix) -> Matrix {
        rhs * self
    }
}
impl Mul<Matrix> for Real {
    type Output = Matrix;
    #[inline]
    fn mul(self, rhs: Matrix) -> Matrix {
        rhs * self
    }
}
impl MulAssign<Real> for Matrix {
    fn mul_assign(&mut self, rhs: Real) {
        self.inner *= rhs;
    }
}

impl Div<Real> for &Matrix {
    type Output = Matrix;
    fn div(self, rhs: Real) -> Matrix {
        Matrix {
            inner: &self.inner / rhs,
        }
    }
}
impl Div<Real> for Matrix {
    type Output = Self;
    #[inline]
    fn div(mut self, rhs: Real) -> Self {
        self /= rhs;
        self
    }
}
impl DivAssign<Real> for Matrix {
    fn div_assign(&mut self, rhs: Real) {
        self.inner /= rhs;
    }
}

impl fmt::Display for Matrix {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for r in 0..self.rows() {
            write!(f, "| ")?;
            for c in 0..self.columns() {
                if c > 0 {
                    write!(f, ", ")?;
                }
                write!(f, "{}", self[(r, c)])?;
            }
            writeln!(f, " |")?;
        }
        Ok(())
    }
}
