//! Linear least-squares regression matching `ql/math/generallinearleastsquares.hpp`
//! and `ql/math/linearleastsquaresregression.hpp`.

use crate::array::{Array, dot_product};
use crate::matrix::Matrix;
use crate::matrix_utilities::svd::Svd;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};

/// General linear least-squares regression via SVD (Numerical Recipes, 2nd ed.),
/// matching `QuantLib::GeneralLinearLeastSquares`.
#[derive(Debug, Clone)]
pub struct GeneralLinearLeastSquares {
    a: Array,
    err: Array,
    residuals: Array,
    standard_errors: Array,
}

impl GeneralLinearLeastSquares {
    /// Fits $y_i \approx \sum_{j=0}^{m-1} a_j v_j(x_i)$ using SVD with singular-value
    /// truncation threshold $n \varepsilon \sigma_0$.
    pub fn new<X, F>(x: &[X], y: &[Real], basis: &[F]) -> Result<Self>
    where
        F: Fn(&X) -> Real,
    {
        let n = y.len();
        let m = basis.len();
        ql_require!(x.len() == n, "sample set need to be of the same size");
        ql_require!(n >= m, "sample set is too small");
        ql_require!(m > 0, "basis function set must not be empty");

        let mut design = Matrix::zeros(n, m);
        for (j, f) in basis.iter().enumerate() {
            for (i, xi) in x.iter().enumerate() {
                design[(i, j)] = f(xi);
            }
        }

        let svd = Svd::new(&design);
        let v = svd.v();
        let u = svd.u();
        let w = svd.singular_values();
        let threshold = (n as Real) * QL_EPSILON * w[0];

        let mut a = Array::new(m);
        let mut err = Array::new(m);

        for i in 0..m {
            if w[i] > threshold {
                let mut u_dot_y = 0.0;
                for (row, &yi) in y.iter().enumerate() {
                    u_dot_y += u[(row, i)] * yi;
                }
                let coeff = u_dot_y / w[i];

                for j in 0..m {
                    a[j] += coeff * v[(j, i)];
                    err[j] += (v[(j, i)] * v[(j, i)]) / (w[i] * w[i]);
                }
            }
        }

        err = err.sqrt();
        let fitted = &design * &a;
        let residuals = Array::from_fn(n, |i| fitted[i] - y[i]);

        let chi_sq = dot_product(&residuals, &residuals);
        let multiplier = if n > 2 {
            (chi_sq / ((n - 2) as Real)).sqrt()
        } else {
            0.0
        };
        let standard_errors = &err * multiplier;

        Ok(Self {
            a,
            err,
            residuals,
            standard_errors,
        })
    }

    /// Regression coefficients $a$.
    pub fn coefficients(&self) -> &Array {
        &self.a
    }

    /// Fit residuals $A a - y$.
    pub fn residuals(&self) -> &Array {
        &self.residuals
    }

    /// Standard parameter errors as reported by Excel/R ($\text{error} \cdot \sqrt{\chi^2 / (n - 2)}$).
    pub fn standard_errors(&self) -> &Array {
        &self.standard_errors
    }

    /// Modeling uncertainty as defined in Numerical Recipes ($\sqrt{\sum_i (V_{ji}/w_i)^2}$).
    pub fn error(&self) -> &Array {
        &self.err
    }

    /// Number of data points $n$.
    pub fn size(&self) -> Size {
        self.residuals.len()
    }

    /// Number of basis functions / fitted parameters $m$.
    pub fn dim(&self) -> Size {
        self.a.len()
    }
}

/// Trait implemented by predictor types accepted by [`LinearRegression::simple`] and
/// [`LinearRegression::with_intercept`] (`Real`, [`Array`], `Vec<Real>`, `&[Real]`).
pub trait RegressionArgument {
    /// Number of coordinate features in this sample.
    fn num_features(&self) -> Size;
    /// Value of coordinate feature `index`.
    fn feature(&self, index: Size) -> Real;
}

impl RegressionArgument for Real {
    #[inline]
    fn num_features(&self) -> Size {
        1
    }
    #[inline]
    fn feature(&self, index: Size) -> Real {
        debug_assert_eq!(index, 0, "Real has only feature index 0");
        *self
    }
}

impl RegressionArgument for Array {
    #[inline]
    fn num_features(&self) -> Size {
        self.len()
    }
    #[inline]
    fn feature(&self, index: Size) -> Real {
        self[index]
    }
}

impl RegressionArgument for Vec<Real> {
    #[inline]
    fn num_features(&self) -> Size {
        self.len()
    }
    #[inline]
    fn feature(&self, index: Size) -> Real {
        self[index]
    }
}

impl RegressionArgument for &[Real] {
    #[inline]
    fn num_features(&self) -> Size {
        self.len()
    }
    #[inline]
    fn feature(&self, index: Size) -> Real {
        self[index]
    }
}

/// Linear regression supporting both custom basis functions and automatic linear/affine bases,
/// matching `QuantLib::LinearRegression` and `QuantLib::LinearLeastSquaresRegression`.
#[derive(Debug, Clone)]
pub struct LinearRegression {
    inner: GeneralLinearLeastSquares,
}

/// Compatibility alias matching `QuantLib::LinearLeastSquaresRegression`.
pub type LinearLeastSquaresRegression = LinearRegression;

impl LinearRegression {
    /// Fits a linear least-squares regression with explicit basis functions `basis`.
    pub fn new<X, F>(x: &[X], y: &[Real], basis: &[F]) -> Result<Self>
    where
        F: Fn(&X) -> Real,
    {
        Ok(Self {
            inner: GeneralLinearLeastSquares::new(x, y, basis)?,
        })
    }

    /// Fits $y_i = a_0 + a_1 x_{i,0} + \dots + a_d x_{i,d-1} + \varepsilon$ (default intercept `1.0`).
    pub fn simple<X: RegressionArgument>(x: &[X], y: &[Real]) -> Result<Self> {
        Self::with_intercept(x, y, 1.0)
    }

    /// Fits a linear model over the coordinates of `x`, prepending a constant basis function
    /// returning `intercept` whenever `intercept != 0.0`.
    pub fn with_intercept<X: RegressionArgument>(
        x: &[X],
        y: &[Real],
        intercept: Real,
    ) -> Result<Self> {
        type BasisFn<T> = Box<dyn Fn(&T) -> Real>;
        ql_require!(!x.is_empty(), "input sample set must not be empty");
        let n_features = x[0].num_features();
        let mut basis: Vec<BasisFn<X>> = Vec::with_capacity(n_features + 1);
        if intercept != 0.0 {
            basis.push(Box::new(move |_: &X| intercept));
        }
        for idx in 0..n_features {
            basis.push(Box::new(move |arg: &X| arg.feature(idx)));
        }
        Self::new(x, y, &basis)
    }

    /// Returns a reference to the underlying [`GeneralLinearLeastSquares`] fit.
    pub fn as_general(&self) -> &GeneralLinearLeastSquares {
        &self.inner
    }

    /// Regression coefficients $a$.
    pub fn coefficients(&self) -> &Array {
        self.inner.coefficients()
    }

    /// Fit residuals $A a - y$.
    pub fn residuals(&self) -> &Array {
        self.inner.residuals()
    }

    /// Standard parameter errors ($\text{error} \cdot \sqrt{\chi^2 / (n - 2)}$).
    pub fn standard_errors(&self) -> &Array {
        self.inner.standard_errors()
    }

    /// Modeling uncertainty as defined in Numerical Recipes.
    pub fn error(&self) -> &Array {
        self.inner.error()
    }

    /// Number of data points $n$.
    pub fn size(&self) -> Size {
        self.inner.size()
    }

    /// Number of fitted parameters $m$.
    pub fn dim(&self) -> Size {
        self.inner.dim()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_1d_linear_regression_quantlib_example() {
        let x = [2.4, 1.8, 2.5, 3.0, 2.1, 1.2, 2.0, 2.7, 3.6];
        let y = [7.8, 5.5, 8.0, 9.0, 6.5, 4.0, 6.3, 8.4, 10.2];
        let m = LinearRegression::simple(&x, &y).unwrap();
        let coeff_expected = [0.9448, 2.6853];
        let errors_expected = [0.3654, 0.1487];
        for i in 0..2 {
            assert!((m.coefficients()[i] - coeff_expected[i]).abs() <= 0.0002);
            assert!((m.standard_errors()[i] - errors_expected[i]).abs() <= 0.0002);
        }
    }

    #[test]
    fn test_multidim_linear_regression_exact() {
        let x = vec![
            Array::from_slice(&[1.0, 2.0]),
            Array::from_slice(&[2.0, 0.5]),
            Array::from_slice(&[3.0, 1.0]),
            Array::from_slice(&[4.0, 3.0]),
            Array::from_slice(&[5.0, 2.5]),
        ];
        // y = 2.0 + 3.0 * x0 - 1.5 * x1
        let y: Vec<Real> = x.iter().map(|xi| 2.0 + 3.0 * xi[0] - 1.5 * xi[1]).collect();
        let m = LinearRegression::with_intercept(&x, &y, 1.0).unwrap();
        assert_eq!(m.dim(), 3);
        assert!((m.coefficients()[0] - 2.0).abs() < 1e-12);
        assert!((m.coefficients()[1] - 3.0).abs() < 1e-12);
        assert!((m.coefficients()[2] - (-1.5)).abs() < 1e-12);
    }
}
