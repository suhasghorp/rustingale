//! 1-D real vector backed by `nalgebra::DVector<f64>` matching `ql/math/array.hpp`.

use nalgebra::DVector;
use rustingale_core::{Real, Size};
use std::fmt;
use std::ops::{
    Add, AddAssign, Div, DivAssign, Index, IndexMut, Mul, MulAssign, Neg, Sub, SubAssign,
};

/// 1-D real numerical vector (`QuantLib::Array`), backed by `nalgebra::DVector<Real>`.
///
/// # Examples
///
/// ```
/// use rustingale_math::{Array, dot_product};
///
/// let a = Array::from_slice(&[1.0, 2.0, 3.0]);
/// let b = Array::from_slice(&[4.0, 5.0, 6.0]);
/// assert_eq!(dot_product(&a, &b), 32.0);
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Array {
    inner: DVector<Real>,
}

impl Default for Array {
    fn default() -> Self {
        Self::new(0)
    }
}

impl Array {
    /// Creates an array of `size` zeros.
    pub fn new(size: Size) -> Self {
        Self {
            inner: DVector::zeros(size),
        }
    }

    /// Creates an array of `size` elements initialized to `value`.
    pub fn from_elem(size: Size, value: Real) -> Self {
        Self {
            inner: DVector::from_element(size, value),
        }
    }

    /// Creates an arithmetic progression: `a[i] = value + i * increment`.
    pub fn from_increment(size: Size, value: Real, increment: Real) -> Self {
        Self {
            inner: DVector::from_fn(size, |i, _| value + (i as Real) * increment),
        }
    }

    /// Creates an array from a `Vec<Real>`.
    pub fn from_vec(data: Vec<Real>) -> Self {
        Self {
            inner: DVector::from_vec(data),
        }
    }

    /// Creates an array by copying a slice.
    pub fn from_slice(slice: &[Real]) -> Self {
        Self {
            inner: DVector::from_column_slice(slice),
        }
    }

    /// Creates an array by evaluating `f(i)` for `i` in `0..size`.
    pub fn from_fn<F: FnMut(Size) -> Real>(size: Size, mut f: F) -> Self {
        Self {
            inner: DVector::from_fn(size, |i, _| f(i)),
        }
    }

    /// Wraps an existing `nalgebra::DVector<Real>`.
    pub fn from_dvector(inner: DVector<Real>) -> Self {
        Self { inner }
    }

    /// Returns a reference to the underlying `nalgebra::DVector<Real>`.
    #[inline]
    pub fn as_dvector(&self) -> &DVector<Real> {
        &self.inner
    }

    /// Returns a mutable reference to the underlying `nalgebra::DVector<Real>`.
    #[inline]
    pub fn as_dvector_mut(&mut self) -> &mut DVector<Real> {
        &mut self.inner
    }

    /// Consumes the array and returns the underlying `nalgebra::DVector<Real>`.
    #[inline]
    pub fn into_dvector(self) -> DVector<Real> {
        self.inner
    }

    /// Consumes the array and returns its underlying `Vec<Real>` without copying.
    #[inline]
    pub fn into_vec(self) -> Vec<Real> {
        self.inner.data.into()
    }

    /// Returns the number of elements.
    #[inline]
    pub fn len(&self) -> Size {
        self.inner.len()
    }

    /// Returns `true` if the array has zero length.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    /// Returns the underlying data as a slice.
    #[inline]
    pub fn as_slice(&self) -> &[Real] {
        self.inner.as_slice()
    }

    /// Returns the underlying data as a mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [Real] {
        self.inner.as_mut_slice()
    }

    /// Returns an iterator over elements.
    #[inline]
    pub fn iter(&self) -> std::slice::Iter<'_, Real> {
        self.inner.as_slice().iter()
    }

    /// Returns a mutable iterator over elements.
    #[inline]
    pub fn iter_mut(&mut self) -> std::slice::IterMut<'_, Real> {
        self.inner.as_mut_slice().iter_mut()
    }

    /// Returns the first element, if non-empty.
    #[inline]
    pub fn first(&self) -> Option<Real> {
        self.as_slice().first().copied()
    }

    /// Returns the last element, if non-empty.
    #[inline]
    pub fn last(&self) -> Option<Real> {
        self.as_slice().last().copied()
    }

    /// Resizes the array to `new_len`, preserving existing elements and zero-filling new ones.
    ///
    /// When `new_len <= self.len()`, shrinks in place without reallocating.
    pub fn resize(&mut self, new_len: Size) {
        if new_len == self.len() {
            return;
        }
        let old = std::mem::replace(&mut self.inner, DVector::zeros(0));
        let mut v: Vec<Real> = old.data.into();
        v.resize(new_len, 0.0);
        self.inner = DVector::from_vec(v);
    }

    /// Dot product (`QuantLib::DotProduct`).
    #[inline]
    pub fn dot(&self, other: &Self) -> Real {
        assert_eq!(self.len(), other.len(), "Array dot product size mismatch");
        self.inner.dot(&other.inner)
    }

    /// Euclidean 2-norm (`QuantLib::Norm2`).
    #[inline]
    pub fn norm2(&self) -> Real {
        self.inner.norm()
    }

    /// Element-wise absolute value (`QuantLib::Abs`).
    pub fn abs(&self) -> Self {
        Self {
            inner: self.inner.abs(),
        }
    }

    /// Element-wise square root (`QuantLib::Sqrt`).
    pub fn sqrt(&self) -> Self {
        Self {
            inner: self.inner.map(Real::sqrt),
        }
    }

    /// Element-wise natural logarithm (`QuantLib::Log`).
    pub fn ln(&self) -> Self {
        Self {
            inner: self.inner.map(Real::ln),
        }
    }

    /// Element-wise exponential (`QuantLib::Exp`).
    pub fn exp(&self) -> Self {
        Self {
            inner: self.inner.map(Real::exp),
        }
    }

    /// Element-wise power (`QuantLib::Pow`).
    pub fn powf(&self, exponent: Real) -> Self {
        Self {
            inner: self.inner.map(|x| x.powf(exponent)),
        }
    }

    /// Maps a unary function over every element.
    pub fn map<F: FnMut(Real) -> Real>(&self, f: F) -> Self {
        Self {
            inner: self.inner.map(f),
        }
    }

    /// Sum of all elements.
    #[inline]
    pub fn sum(&self) -> Real {
        self.inner.sum()
    }
}

/// Free-function dot product matching `QuantLib::DotProduct`.
#[inline]
pub fn dot_product(a: &Array, b: &Array) -> Real {
    a.dot(b)
}

/// Free-function 2-norm matching `QuantLib::Norm2`.
#[inline]
pub fn norm2(a: &Array) -> Real {
    a.norm2()
}

impl From<Vec<Real>> for Array {
    fn from(v: Vec<Real>) -> Self {
        Self::from_vec(v)
    }
}

impl From<&[Real]> for Array {
    fn from(s: &[Real]) -> Self {
        Self::from_slice(s)
    }
}

impl<const N: usize> From<[Real; N]> for Array {
    fn from(a: [Real; N]) -> Self {
        Self::from_slice(&a)
    }
}

impl FromIterator<Real> for Array {
    fn from_iter<I: IntoIterator<Item = Real>>(iter: I) -> Self {
        Self::from_vec(iter.into_iter().collect())
    }
}

impl Index<Size> for Array {
    type Output = Real;

    #[inline]
    fn index(&self, index: Size) -> &Self::Output {
        &self.inner[index]
    }
}

impl IndexMut<Size> for Array {
    #[inline]
    fn index_mut(&mut self, index: Size) -> &mut Self::Output {
        &mut self.inner[index]
    }
}

impl<'a> IntoIterator for &'a Array {
    type Item = &'a Real;
    type IntoIter = std::slice::Iter<'a, Real>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<'a> IntoIterator for &'a mut Array {
    type Item = &'a mut Real;
    type IntoIter = std::slice::IterMut<'a, Real>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter_mut()
    }
}

impl Neg for &Array {
    type Output = Array;

    fn neg(self) -> Array {
        Array {
            inner: -&self.inner,
        }
    }
}

impl Neg for Array {
    type Output = Self;

    fn neg(self) -> Self {
        Self { inner: -self.inner }
    }
}

// Array +/-/*// Array (owned and borrowed combinations)
impl Add<&Array> for &Array {
    type Output = Array;

    fn add(self, rhs: &Array) -> Array {
        assert_eq!(self.len(), rhs.len(), "Array + Array size mismatch");
        Array {
            inner: &self.inner + &rhs.inner,
        }
    }
}

impl Add<Array> for Array {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Self) -> Self {
        self += &rhs;
        self
    }
}

impl Add<&Array> for Array {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: &Self) -> Self {
        self += rhs;
        self
    }
}

impl Add<Array> for &Array {
    type Output = Array;
    #[inline]
    fn add(self, mut rhs: Array) -> Array {
        rhs += self;
        rhs
    }
}

impl AddAssign<&Array> for Array {
    fn add_assign(&mut self, rhs: &Self) {
        assert_eq!(self.len(), rhs.len(), "Array += Array size mismatch");
        self.inner += &rhs.inner;
    }
}

impl Sub<&Array> for &Array {
    type Output = Array;

    fn sub(self, rhs: &Array) -> Array {
        assert_eq!(self.len(), rhs.len(), "Array - Array size mismatch");
        Array {
            inner: &self.inner - &rhs.inner,
        }
    }
}

impl Sub<Array> for Array {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Self) -> Self {
        self -= &rhs;
        self
    }
}

impl Sub<&Array> for Array {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: &Self) -> Self {
        self -= rhs;
        self
    }
}

impl Sub<Array> for &Array {
    type Output = Array;
    fn sub(self, rhs: Array) -> Array {
        self - &rhs
    }
}

impl SubAssign<&Array> for Array {
    fn sub_assign(&mut self, rhs: &Self) {
        assert_eq!(self.len(), rhs.len(), "Array -= Array size mismatch");
        self.inner -= &rhs.inner;
    }
}

impl Mul<&Array> for &Array {
    type Output = Array;

    fn mul(self, rhs: &Array) -> Array {
        assert_eq!(self.len(), rhs.len(), "Array * Array size mismatch");
        Array {
            inner: self.inner.component_mul(&rhs.inner),
        }
    }
}

impl Mul<Array> for Array {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: Self) -> Self {
        self *= &rhs;
        self
    }
}

impl Mul<&Array> for Array {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: &Self) -> Self {
        self *= rhs;
        self
    }
}

impl Mul<Array> for &Array {
    type Output = Array;
    #[inline]
    fn mul(self, mut rhs: Array) -> Array {
        rhs *= self;
        rhs
    }
}

impl MulAssign<&Array> for Array {
    fn mul_assign(&mut self, rhs: &Self) {
        assert_eq!(self.len(), rhs.len(), "Array *= Array size mismatch");
        self.inner.component_mul_assign(&rhs.inner);
    }
}

impl Div<&Array> for &Array {
    type Output = Array;

    fn div(self, rhs: &Array) -> Array {
        assert_eq!(self.len(), rhs.len(), "Array / Array size mismatch");
        Array {
            inner: self.inner.component_div(&rhs.inner),
        }
    }
}

impl Div<Array> for Array {
    type Output = Self;
    #[inline]
    fn div(mut self, rhs: Self) -> Self {
        self /= &rhs;
        self
    }
}

impl Div<&Array> for Array {
    type Output = Self;
    #[inline]
    fn div(mut self, rhs: &Self) -> Self {
        self /= rhs;
        self
    }
}

impl Div<Array> for &Array {
    type Output = Array;
    fn div(self, rhs: Array) -> Array {
        self / &rhs
    }
}

impl DivAssign<&Array> for Array {
    fn div_assign(&mut self, rhs: &Self) {
        assert_eq!(self.len(), rhs.len(), "Array /= Array size mismatch");
        self.inner.component_div_assign(&rhs.inner);
    }
}

// Scalar operators
impl Add<Real> for &Array {
    type Output = Array;
    fn add(self, rhs: Real) -> Array {
        Array {
            inner: self.inner.add_scalar(rhs),
        }
    }
}
impl Add<Real> for Array {
    type Output = Self;
    #[inline]
    fn add(mut self, rhs: Real) -> Self {
        self += rhs;
        self
    }
}
impl Add<&Array> for Real {
    type Output = Array;
    #[inline]
    fn add(self, rhs: &Array) -> Array {
        rhs + self
    }
}
impl Add<Array> for Real {
    type Output = Array;
    #[inline]
    fn add(self, rhs: Array) -> Array {
        rhs + self
    }
}
impl AddAssign<Real> for Array {
    fn add_assign(&mut self, rhs: Real) {
        self.inner.add_scalar_mut(rhs);
    }
}

impl Sub<Real> for &Array {
    type Output = Array;
    fn sub(self, rhs: Real) -> Array {
        Array {
            inner: self.inner.add_scalar(-rhs),
        }
    }
}
impl Sub<Real> for Array {
    type Output = Self;
    #[inline]
    fn sub(mut self, rhs: Real) -> Self {
        self -= rhs;
        self
    }
}
impl Sub<&Array> for Real {
    type Output = Array;
    fn sub(self, rhs: &Array) -> Array {
        Array {
            inner: rhs.inner.map(|x| self - x),
        }
    }
}
impl Sub<Array> for Real {
    type Output = Array;
    fn sub(self, mut rhs: Array) -> Array {
        for x in rhs.as_mut_slice() {
            *x = self - *x;
        }
        rhs
    }
}
impl SubAssign<Real> for Array {
    fn sub_assign(&mut self, rhs: Real) {
        self.inner.add_scalar_mut(-rhs);
    }
}

impl Mul<Real> for &Array {
    type Output = Array;
    fn mul(self, rhs: Real) -> Array {
        Array {
            inner: &self.inner * rhs,
        }
    }
}
impl Mul<Real> for Array {
    type Output = Self;
    #[inline]
    fn mul(mut self, rhs: Real) -> Self {
        self *= rhs;
        self
    }
}
impl Mul<&Array> for Real {
    type Output = Array;
    #[inline]
    fn mul(self, rhs: &Array) -> Array {
        rhs * self
    }
}
impl Mul<Array> for Real {
    type Output = Array;
    #[inline]
    fn mul(self, rhs: Array) -> Array {
        rhs * self
    }
}
impl MulAssign<Real> for Array {
    fn mul_assign(&mut self, rhs: Real) {
        self.inner *= rhs;
    }
}

impl Div<Real> for &Array {
    type Output = Array;
    fn div(self, rhs: Real) -> Array {
        Array {
            inner: &self.inner / rhs,
        }
    }
}
impl Div<Real> for Array {
    type Output = Self;
    #[inline]
    fn div(mut self, rhs: Real) -> Self {
        self /= rhs;
        self
    }
}
impl Div<&Array> for Real {
    type Output = Array;
    fn div(self, rhs: &Array) -> Array {
        Array {
            inner: rhs.inner.map(|x| self / x),
        }
    }
}
impl Div<Array> for Real {
    type Output = Array;
    fn div(self, mut rhs: Array) -> Array {
        for x in rhs.as_mut_slice() {
            *x = self / *x;
        }
        rhs
    }
}
impl DivAssign<Real> for Array {
    fn div_assign(&mut self, rhs: Real) {
        self.inner /= rhs;
    }
}

impl fmt::Display for Array {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[ ")?;
        for (i, x) in self.iter().enumerate() {
            if i > 0 {
                write!(f, "; ")?;
            }
            write!(f, "{x}")?;
        }
        write!(f, " ]")
    }
}
