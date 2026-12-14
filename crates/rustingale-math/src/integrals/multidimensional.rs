//! Integration over several dimensions, matching `ql/experimental/math/multidimintegrator.hpp`
//! and `multidimquadrature.hpp`.

use crate::integrals::{GaussHermiteIntegration, Integrator};
use rustingale_core::{QlError, Real, Result, Size, ql_require};
use std::cell::{Cell, RefCell};

/// Integral over a box, with a one-dimensional integrator for each dimension
/// (`QuantLib::MultidimIntegral`).
///
/// The number of evaluations is the product of those of all the integrators.
pub struct MultidimIntegral {
    integrators: Vec<Box<dyn Integrator>>,
}

impl std::fmt::Debug for MultidimIntegral {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultidimIntegral")
            .field("dimension", &self.integrators.len())
            .finish_non_exhaustive()
    }
}

impl MultidimIntegral {
    /// Creates an integral with as many dimensions as there are `integrators`.
    ///
    /// # Errors
    /// Returns an error if there are none.
    pub fn new(integrators: Vec<Box<dyn Integrator>>) -> Result<Self> {
        ql_require!(!integrators.is_empty(), "no integrators given");
        Ok(Self { integrators })
    }

    /// Integrates `f` from `a[i]` to `b[i]` along each dimension `i`.
    ///
    /// # Errors
    /// Returns an error if `a` or `b` have the wrong size, or if an integrator fails.
    pub fn integrate(&self, f: &dyn Fn(&[Real]) -> Real, a: &[Real], b: &[Real]) -> Result<Real> {
        let dimension = self.integrators.len();
        ql_require!(
            a.len() == dimension && b.len() == dimension,
            "incompatible integration problem dimensions"
        );
        let section = Section {
            integrators: &self.integrators,
            f,
            a,
            b,
            point: RefCell::new(vec![0.0; dimension]),
            error: Cell::new(None),
        };
        let value = section.integrate(dimension)?;
        // an error inside an outer integrand, which can't return it
        section.error.take().map_or(Ok(value), Err)
    }
}

/// An integral being computed, at the point set by the outer dimensions.
struct Section<'a> {
    integrators: &'a [Box<dyn Integrator>],
    f: &'a dyn Fn(&[Real]) -> Real,
    a: &'a [Real],
    b: &'a [Real],
    point: RefCell<Vec<Real>>,
    error: Cell<Option<QlError>>,
}

impl Section<'_> {
    /// Integrates over the first `dimensions`, which is at least 1.
    fn integrate(&self, dimensions: Size) -> Result<Real> {
        let last = dimensions - 1;
        let integrand = |z: Real| {
            self.point.borrow_mut()[last] = z;
            if last == 0 {
                return (self.f)(&self.point.borrow());
            }
            self.integrate(last).unwrap_or_else(|error| {
                self.error.set(Some(error));
                0.0
            })
        };
        self.integrators[last].integrate(&integrand, self.a[last], self.b[last])
    }
}

/// Integral over the whole space by Gauss-Hermite quadrature along each dimension
/// (`QuantLib::GaussianQuadMultidimIntegrator`).
///
/// It suits functions that decrease like $e^{-|x|^2}$. The function is evaluated at
/// `order` points raised to the number of dimensions.
#[derive(Debug, Clone)]
pub struct GaussianQuadMultidimIntegrator {
    dimension: Size,
    /// Nodes and weights, the same for every dimension.
    nodes: Vec<(Real, Real)>,
}

impl GaussianQuadMultidimIntegrator {
    /// Creates a quadrature of the given `order` along each dimension, with parameter `mu` of
    /// the Hermite weight, normally 0.
    ///
    /// # Errors
    /// Returns an error if `dimension` or `order` are 0, or if `mu` is not above -0.5.
    pub fn new(dimension: Size, order: Size, mu: Real) -> Result<Self> {
        ql_require!(dimension > 0, "no dimensions given");
        let quadrature = GaussHermiteIntegration::new(order, mu)?;
        Ok(Self {
            dimension,
            nodes: quadrature
                .x()
                .iter()
                .copied()
                .zip(quadrature.weights().iter().copied())
                .collect(),
        })
    }

    /// Order of the quadrature.
    pub fn order(&self) -> Size {
        self.nodes.len()
    }

    /// Integrates `f`.
    pub fn integrate<F: FnMut(&[Real]) -> Real>(&self, mut f: F) -> Real {
        let mut sum = 0.0;
        self.for_each_node(|x, weight| sum += weight * f(x));
        sum
    }

    /// Integrates each component of `f`, which must always return the same number of them.
    pub fn integrate_vector<F: FnMut(&[Real]) -> Vec<Real>>(&self, mut f: F) -> Vec<Real> {
        let mut sums = Vec::new();
        self.for_each_node(|x, weight| {
            let values = f(x);
            sums.resize(values.len(), 0.0);
            for (sum, value) in sums.iter_mut().zip(values) {
                *sum += weight * value;
            }
        });
        sums
    }

    /// Calls `visit` with every node and its weight.
    fn for_each_node<V: FnMut(&[Real], Real)>(&self, mut visit: V) {
        let mut indexes = vec![0; self.dimension];
        let mut point = vec![self.nodes[0].0; self.dimension];
        loop {
            visit(&point, indexes.iter().map(|&i| self.nodes[i].1).product());
            // the next node, counting with the first dimension as the last digit
            let Some(d) = indexes.iter().position(|&i| i + 1 < self.nodes.len()) else {
                return;
            };
            indexes[..d].fill(0);
            point[..d].fill(self.nodes[0].0);
            indexes[d] += 1;
            point[d] = self.nodes[indexes[d]].0;
        }
    }
}
