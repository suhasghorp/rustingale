//! Gaussian quadrature rules and integrators matching
//! `ql/math/integrals/gaussianquadratures.{hpp,cpp}`.

use crate::array::Array;
use crate::integrals::gaussian_orthogonal_polynomial::{
    GaussChebyshev2ndPolynomial, GaussChebyshevPolynomial, GaussGegenbauerPolynomial,
    GaussHermitePolynomial, GaussHyperbolicPolynomial, GaussJacobiPolynomial,
    GaussLaguerrePolynomial, GaussLegendrePolynomial, GaussianOrthogonalPolynomial,
};
use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use crate::matrix_utilities::tqr_eigen::{
    EigenVectorCalculation, ShiftStrategy, TqrEigenDecomposition,
};
use rustingale_core::{QL_MAX_REAL, QlError, Real, Result, Size, ql_require};
use std::collections::HashMap;
use std::sync::Arc;

/// Generic $n$-point Gaussian quadrature via the Golub-Welsch tridiagonal QR algorithm
/// (`QuantLib::GaussianQuadrature`).
#[derive(Debug, Clone)]
pub struct GaussianQuadrature {
    x: Array,
    w: Array,
}

impl GaussianQuadrature {
    /// Constructs an `n`-point Gaussian quadrature rule for orthogonal polynomial `orth_poly`.
    pub fn new(n: Size, orth_poly: &dyn GaussianOrthogonalPolynomial) -> Result<Self> {
        ql_require!(n >= 1, "quadrature order must be at least 1");

        let mut diag = Array::new(n);
        let mut e = Array::new(n - 1);

        diag[0] = orth_poly.alpha(0);
        for i in 1..n {
            diag[i] = orth_poly.alpha(i);
            e[i - 1] = orth_poly.beta(i).sqrt();
        }

        let tqr = TqrEigenDecomposition::new(
            &diag,
            &e,
            EigenVectorCalculation::OnlyFirstRowEigenVector,
            ShiftStrategy::Overrelaxation,
        )?;

        let x = tqr.eigenvalues().clone();
        let ev = tqr.eigenvectors();
        let mut w = Array::new(n);

        let mu_0 = orth_poly.mu_0();
        for i in 0..n {
            let wx = orth_poly.w(x[i]);
            let v0i = ev[(0, i)];
            if wx > 0.0 {
                w[i] = mu_0 * v0i * v0i / wx;
            } else {
                w[i] = (mu_0.ln() + 2.0 * v0i.abs().ln() - orth_poly.log_w(x[i])).exp();
            }

            if !w[i].is_finite() {
                if v0i != 0.0 {
                    w[i] = (mu_0.ln() + 2.0 * v0i.abs().ln() - orth_poly.log_w(x[i])).exp();
                }
                if !w[i].is_finite() {
                    w[i] = 0.0;
                }
            }
        }

        Ok(Self { x, w })
    }

    /// Evaluates $\sum_{i=0}^{n-1} w_i f(x_i)$.
    pub fn integrate<F: FnMut(Real) -> Real>(&self, mut f: F) -> Real {
        let mut sum = 0.0;
        for i in (0..self.order()).rev() {
            sum += self.w[i] * f(self.x[i]);
        }
        sum
    }

    /// Returns the quadrature order $n$.
    pub fn order(&self) -> Size {
        self.x.len()
    }

    /// Returns the quadrature weights.
    pub const fn weights(&self) -> &Array {
        &self.w
    }

    /// Returns the quadrature abscissae (nodes).
    pub const fn x(&self) -> &Array {
        &self.x
    }
}

/// Multi-dimensional tensor-product Gaussian quadrature
/// (`QuantLib::MultiDimGaussianIntegration`).
#[derive(Debug, Clone)]
pub struct MultiDimGaussianIntegration {
    weights: Array,
    x: Vec<Array>,
}

impl MultiDimGaussianIntegration {
    /// Creates a multi-dimensional quadrature rule from per-dimension orders `ns`
    /// and a 1-D quadrature generator `gen_quad`.
    pub fn new<F>(ns: &[Size], gen_quad: F) -> Result<Self>
    where
        F: Fn(Size) -> Result<GaussianQuadrature>,
    {
        ql_require!(!ns.is_empty(), "dimensions must not be empty");
        let total_points: Size = ns.iter().product();
        let m = ns.len();

        let mut weights = Array::from_elem(total_points, 1.0);
        let mut x = vec![Array::new(m); total_points];

        let mut spacing = vec![1_usize; m];
        for j in 1..m {
            spacing[j] = spacing[j - 1] * ns[j - 1];
        }

        let mut cache: HashMap<Size, (Array, Array)> = HashMap::new();
        for &order in ns {
            if let std::collections::hash_map::Entry::Vacant(entry) = cache.entry(order) {
                let quad = gen_quad(order)?;
                entry.insert((quad.x().clone(), quad.weights().clone()));
            }
        }

        for i in 0..total_points {
            for j in 0..m {
                let order = ns[j];
                let nx = (i / spacing[j]) % order;
                let (qx, qw) = &cache[&order];
                weights[i] *= qw[nx];
                x[i][j] = qx[nx];
            }
        }

        Ok(Self { weights, x })
    }

    /// Evaluates the multi-dimensional integral of `f`.
    pub fn integrate<F: Fn(&Array) -> Real>(&self, f: F) -> Real {
        let mut s = 0.0;
        for (i, xi) in self.x.iter().enumerate() {
            s += self.weights[i] * f(xi);
        }
        s
    }

    /// Returns the tensor-product weights.
    pub const fn weights(&self) -> &Array {
        &self.weights
    }

    /// Returns the tensor-product abscissae.
    pub fn x(&self) -> &[Array] {
        &self.x
    }
}

macro_rules! define_quadrature_wrapper {
    ($(#[$meta:meta])* $name:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: GaussianQuadrature,
        }

        impl $name {
            /// Evaluates the quadrature sum $\sum w_i f(x_i)$.
            pub fn integrate<F: Fn(Real) -> Real>(&self, f: F) -> Real {
                self.inner.integrate(f)
            }

            /// Returns the quadrature order.
            pub fn order(&self) -> Size {
                self.inner.order()
            }

            /// Returns the quadrature weights.
            pub const fn weights(&self) -> &Array {
                self.inner.weights()
            }

            /// Returns the quadrature abscissae.
            pub const fn x(&self) -> &Array {
                self.inner.x()
            }

            /// Returns a reference to the underlying [`GaussianQuadrature`].
            pub const fn as_quadrature(&self) -> &GaussianQuadrature {
                &self.inner
            }

            /// Converts into the underlying [`GaussianQuadrature`].
            pub fn into_quadrature(self) -> GaussianQuadrature {
                self.inner
            }
        }
    };
}

define_quadrature_wrapper!(
    /// Generalized Gauss-Laguerre quadrature on $[0, \infty)$ (`QuantLib::GaussLaguerreIntegration`).
    GaussLaguerreIntegration
);

impl GaussLaguerreIntegration {
    /// Creates an `n`-point generalized Gauss-Laguerre quadrature with parameter `s > -1`.
    pub fn new(n: Size, s: Real) -> Result<Self> {
        let poly = GaussLaguerrePolynomial::new(s)?;
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }

    /// Creates an `n`-point standard Gauss-Laguerre quadrature (`s = 0.0`).
    pub fn with_order(n: Size) -> Result<Self> {
        Self::new(n, 0.0)
    }
}

define_quadrature_wrapper!(
    /// Generalized Gauss-Hermite quadrature on $(-\infty, \infty)$ (`QuantLib::GaussHermiteIntegration`).
    GaussHermiteIntegration
);

impl GaussHermiteIntegration {
    /// Creates an `n`-point generalized Gauss-Hermite quadrature with parameter `mu > -0.5`.
    pub fn new(n: Size, mu: Real) -> Result<Self> {
        let poly = GaussHermitePolynomial::new(mu)?;
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }

    /// Creates an `n`-point standard Gauss-Hermite quadrature (`mu = 0.0`).
    pub fn with_order(n: Size) -> Result<Self> {
        Self::new(n, 0.0)
    }
}

define_quadrature_wrapper!(
    /// Gauss-Jacobi quadrature on $[-1, 1]$ (`QuantLib::GaussJacobiIntegration`).
    GaussJacobiIntegration
);

impl GaussJacobiIntegration {
    /// Creates an `n`-point Gauss-Jacobi quadrature with parameters `alpha` and `beta`.
    pub fn new(n: Size, alpha: Real, beta: Real) -> Result<Self> {
        let poly = GaussJacobiPolynomial::new(alpha, beta)?;
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

define_quadrature_wrapper!(
    /// Gauss-Hyperbolic quadrature on $(-\infty, \infty)$ (`QuantLib::GaussHyperbolicIntegration`).
    GaussHyperbolicIntegration
);

impl GaussHyperbolicIntegration {
    /// Creates an `n`-point Gauss-Hyperbolic quadrature.
    pub fn new(n: Size) -> Result<Self> {
        let poly = GaussHyperbolicPolynomial::new();
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

define_quadrature_wrapper!(
    /// Gauss-Legendre quadrature on $[-1, 1]$ (`QuantLib::GaussLegendreIntegration`).
    GaussLegendreIntegration
);

impl GaussLegendreIntegration {
    /// Creates an `n`-point Gauss-Legendre quadrature.
    pub fn new(n: Size) -> Result<Self> {
        let poly = GaussLegendrePolynomial::new();
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

define_quadrature_wrapper!(
    /// Gauss-Chebyshev quadrature of the first kind on $[-1, 1]$
    /// (`QuantLib::GaussChebyshevIntegration`).
    GaussChebyshevIntegration
);

impl GaussChebyshevIntegration {
    /// Creates an `n`-point Gauss-Chebyshev quadrature.
    pub fn new(n: Size) -> Result<Self> {
        let poly = GaussChebyshevPolynomial::new();
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

define_quadrature_wrapper!(
    /// Gauss-Chebyshev quadrature of the second kind on $[-1, 1]$
    /// (`QuantLib::GaussChebyshev2ndIntegration`).
    GaussChebyshev2ndIntegration
);

impl GaussChebyshev2ndIntegration {
    /// Creates an `n`-point Gauss-Chebyshev (2nd kind) quadrature.
    pub fn new(n: Size) -> Result<Self> {
        let poly = GaussChebyshev2ndPolynomial::new();
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

define_quadrature_wrapper!(
    /// Gauss-Gegenbauer quadrature on $[-1, 1]$ (`QuantLib::GaussGegenbauerIntegration`).
    GaussGegenbauerIntegration
);

impl GaussGegenbauerIntegration {
    /// Creates an `n`-point Gauss-Gegenbauer quadrature with parameter `lambda`.
    pub fn new(n: Size, lambda: Real) -> Result<Self> {
        let poly = GaussGegenbauerPolynomial::new(lambda)?;
        Ok(Self {
            inner: GaussianQuadrature::new(n, &poly)?,
        })
    }
}

/// Adapter exposing a [`GaussianQuadrature`] on $[-1, 1]$ as an [`Integrator`] over any $[a, b]$
/// (`QuantLib::detail::GaussianQuadratureIntegrator`).
#[derive(Debug, Clone)]
pub struct GaussianQuadratureIntegrator {
    state: IntegratorState,
    integration: Arc<GaussianQuadrature>,
}

impl GaussianQuadratureIntegrator {
    /// Wraps a [`GaussianQuadrature`] as an [`Integrator`].
    pub fn from_quadrature(integration: GaussianQuadrature) -> Self {
        let n = integration.order();
        Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, n),
            integration: Arc::new(integration),
        }
    }

    /// Returns the underlying [`GaussianQuadrature`].
    pub fn integration(&self) -> &GaussianQuadrature {
        &self.integration
    }

    /// Alias for [`Self::integration`] matching `QuantLib::GaussianQuadratureIntegrator::getIntegration`.
    pub fn get_integration(&self) -> &GaussianQuadrature {
        self.integration()
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats: &mut RunStats| {
            let c1 = 0.5 * (hi - lo);
            let c2 = f64::midpoint(lo, hi);
            stats.evaluations += self.integration.order();
            Ok(c1 * self.integration.integrate(|x| f(c1 * x + c2)))
        })
    }
}

impl Integrator for GaussianQuadratureIntegrator {
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.integrate_fn(f, a, b)
    }

    fn absolute_accuracy(&self) -> Real {
        self.state.absolute_accuracy()
    }

    fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()> {
        self.state.set_absolute_accuracy(accuracy)
    }

    fn max_evaluations(&self) -> Size {
        self.state.max_evaluations()
    }

    fn set_max_evaluations(&mut self, max_evaluations: Size) {
        self.state.set_max_evaluations(max_evaluations);
    }

    fn absolute_error(&self) -> Real {
        self.state.absolute_error()
    }

    fn number_of_evaluations(&self) -> Size {
        self.state.number_of_evaluations()
    }
}

macro_rules! define_quadrature_integrator {
    ($(#[$meta:meta])* $name:ident, $quad:ident) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name {
            inner: GaussianQuadratureIntegrator,
        }

        impl $name {
            /// Creates a new `$name` with `n` quadrature points.
            pub fn new(n: Size) -> Result<Self> {
                let quad = $quad::new(n)?;
                Ok(Self {
                    inner: GaussianQuadratureIntegrator::from_quadrature(quad.into_quadrature()),
                })
            }

            /// Returns the underlying [`GaussianQuadrature`].
            pub fn integration(&self) -> &GaussianQuadrature {
                self.inner.integration()
            }

            /// Alias for [`Self::integration`].
            pub fn get_integration(&self) -> &GaussianQuadrature {
                self.inner.integration()
            }

            /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic
            /// dispatch.
            ///
            /// # Errors
            ///
            /// Returns an error if `a` or `b` is `NaN`.
            pub fn integrate_fn<F: FnMut(Real) -> Real>(
                &self,
                f: F,
                a: Real,
                b: Real,
            ) -> Result<Real> {
                self.inner.integrate_fn(f, a, b)
            }
        }

        impl Integrator for $name {
            fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
                self.inner.integrate(f, a, b)
            }
            fn absolute_accuracy(&self) -> Real {
                self.inner.absolute_accuracy()
            }
            fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()> {
                self.inner.set_absolute_accuracy(accuracy)
            }
            fn max_evaluations(&self) -> Size {
                self.inner.max_evaluations()
            }
            fn set_max_evaluations(&mut self, max_evaluations: Size) {
                self.inner.set_max_evaluations(max_evaluations);
            }
            fn absolute_error(&self) -> Real {
                self.inner.absolute_error()
            }
            fn number_of_evaluations(&self) -> Size {
                self.inner.number_of_evaluations()
            }
        }
    };
}

define_quadrature_integrator!(
    /// Gauss-Legendre [`Integrator`] over arbitrary $[a, b]$ (`QuantLib::GaussLegendreIntegrator`).
    GaussLegendreIntegrator,
    GaussLegendreIntegration
);

define_quadrature_integrator!(
    /// Gauss-Chebyshev [`Integrator`] over arbitrary $[a, b]$ (`QuantLib::GaussChebyshevIntegrator`).
    GaussChebyshevIntegrator,
    GaussChebyshevIntegration
);

define_quadrature_integrator!(
    /// Gauss-Chebyshev (2nd kind) [`Integrator`] over arbitrary $[a, b]$
    /// (`QuantLib::GaussChebyshev2ndIntegrator`).
    GaussChebyshev2ndIntegrator,
    GaussChebyshev2ndIntegration
);

// Tabulated Gauss-Legendre abscissas and weights from Abramowitz and Stegun.
const X6: [Real; 3] = [
    0.238_619_186_083_197,
    0.661_209_386_466_265,
    0.932_469_514_203_152,
];
const W6: [Real; 3] = [
    0.467_913_934_572_691,
    0.360_761_573_048_139,
    0.171_324_492_379_170,
];

const X7: [Real; 4] = [
    0.000_000_000_000_000,
    0.405_845_151_377_397,
    0.741_531_185_599_394,
    0.949_107_912_342_759,
];
const W7: [Real; 4] = [
    0.417_959_183_673_469,
    0.381_830_050_505_119,
    0.279_705_391_489_277,
    0.129_484_966_168_870,
];

const X12: [Real; 6] = [
    0.125_233_408_511_469,
    0.367_831_498_998_180,
    0.587_317_954_286_617,
    0.769_902_674_194_305,
    0.904_117_256_370_475,
    0.981_560_634_246_719,
];
const W12: [Real; 6] = [
    0.249_147_045_813_403,
    0.233_492_536_538_355,
    0.203_167_426_723_066,
    0.160_078_328_543_346,
    0.106_939_325_995_318,
    0.047_175_336_386_512,
];

const X20: [Real; 10] = [
    0.076_526_521_133_497,
    0.227_785_851_141_645,
    0.373_706_088_715_420,
    0.510_867_001_950_827,
    0.636_053_680_726_515,
    0.746_331_906_460_151,
    0.839_116_971_822_219,
    0.912_234_428_251_326,
    0.963_971_927_277_914,
    0.993_128_599_185_095,
];
const W20: [Real; 10] = [
    0.152_753_387_130_726,
    0.149_172_986_472_604,
    0.142_096_109_318_382,
    0.131_688_638_449_177,
    0.118_194_531_961_518,
    0.101_930_119_817_240,
    0.083_276_741_576_704,
    0.062_672_048_334_109,
    0.040_601_429_800_387,
    0.017_614_007_139_152,
];

/// Tabulated Gauss-Legendre quadrature for orders 6, 7, 12, and 20
/// (`QuantLib::TabulatedGaussLegendre`).
#[derive(Debug, Clone, Copy)]
pub struct TabulatedGaussLegendre {
    order: Size,
    w: &'static [Real],
    x: &'static [Real],
}

impl Default for TabulatedGaussLegendre {
    fn default() -> Self {
        Self::new(20).expect("order 20 is supported")
    }
}

impl TabulatedGaussLegendre {
    /// Creates a `TabulatedGaussLegendre` of order `n` (supported: 6, 7, 12, 20).
    pub fn new(n: Size) -> Result<Self> {
        let mut instance = Self {
            order: 20,
            w: &W20,
            x: &X20,
        };
        instance.set_order(n)?;
        Ok(instance)
    }

    /// Sets the quadrature order (supported: 6, 7, 12, 20).
    pub fn set_order(&mut self, order: Size) -> Result<()> {
        match order {
            6 => {
                self.order = 6;
                self.x = &X6;
                self.w = &W6;
            }
            7 => {
                self.order = 7;
                self.x = &X7;
                self.w = &W7;
            }
            12 => {
                self.order = 12;
                self.x = &X12;
                self.w = &W12;
            }
            20 => {
                self.order = 20;
                self.x = &X20;
                self.w = &W20;
            }
            _ => {
                return Err(QlError::InvalidArgument(format!(
                    "order {order} not supported"
                )));
            }
        }
        Ok(())
    }

    /// Returns the active quadrature order.
    pub const fn order(&self) -> Size {
        self.order
    }

    /// Integrates `f` over $[-1, 1]$ using the tabulated rule.
    pub fn integrate<F: Fn(Real) -> Real>(&self, f: F) -> Real {
        let (mut val, start_idx) = if self.order % 2 == 0 {
            (0.0, 0)
        } else {
            (self.w[0] * f(self.x[0]), 1)
        };

        for i in start_idx..self.x.len() {
            val += self.w[i] * f(self.x[i]);
            val += self.w[i] * f(-self.x[i]);
        }
        val
    }
}
