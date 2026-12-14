//! Latent-variable model (`ql/experimental/math/latentmodel.hpp`).

use std::cell::RefCell;

use rustingale_core::{Probability, Real, Result, Size, ql_require};
use rustingale_math::integrals::{
    DefaultPolicy, GaussHermiteIntegration, Integrator, MultidimIntegral, TrapezoidIntegral,
};

use super::copula::Copula;

/// Nodes of the quadrature along each factor, as in C++.
const QUADRATURE_ORDER: Size = 25;

/// How a [`LatentModel`] integrates over its systemic factors
/// (`QuantLib::LatentModelIntegrationType`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FactorIntegration {
    /// Gauss-Hermite quadrature of order 25 along each factor
    /// (`GaussianQuadrature`).
    ///
    /// It is meant for Gaussian factors and is less accurate for t factors
    /// of low order.
    #[default]
    GaussHermite,
    /// Trapezoid rule along each factor, refined until two results differ by
    /// less than `accuracy`.
    Trapezoid {
        /// The absolute accuracy.
        accuracy: Real,
        /// The number of times that the steps can be halved.
        max_iterations: Size,
        /// The range of each factor is from minus this to this.
        bound: Real,
    },
}

impl FactorIntegration {
    /// The trapezoid rule as C++ has it: an accuracy of 1e-4 in a range wide
    /// enough for t factors of low order (`Trapezoid`).
    pub const TRAPEZOID: Self = Self::Trapezoid {
        accuracy: 1.0e-4,
        max_iterations: 20,
        bound: 35.0,
    };
}

/// Latent variables driven by common systemic factors and by one
/// idiosyncratic factor each (`QuantLib::LatentModel`).
///
/// The variable `i` is `Y_i = sum_k a_ik M_k + sqrt(1 - sum_k a_ik^2) Z_i`,
/// for independent factors `M_k` and `Z_i` with the distributions of the
/// copula `C`, so that the correlation of two variables is the product of
/// their weights.
///
/// The model is immutable: where C++ observes a correlation quote, build a
/// model for the new correlation.
#[derive(Debug, Clone)]
pub struct LatentModel<C> {
    weights: Vec<Vec<Real>>,
    idiosyncratic_weights: Vec<Real>,
    copula: C,
    /// The nodes and weights of the quadrature.
    quadrature: Vec<(Real, Real)>,
    integration: FactorIntegration,
}

impl<C: Copula> LatentModel<C> {
    /// Model with the `weights` of the systemic factors by variable and
    /// factor, and the copula's `parameters`.
    ///
    /// # Errors
    /// Returns an error if there are no variables or factors, the variables
    /// have different numbers of factors, the squared weights of a variable
    /// do not add up to less than one, or the copula's parameters are not
    /// valid.
    pub fn new(weights: Vec<Vec<Real>>, parameters: &C::Parameters) -> Result<Self> {
        ql_require!(!weights.is_empty(), "no latent variables given");
        let factors = weights[0].len();
        ql_require!(factors > 0, "no systemic factors given");
        let idiosyncratic_weights = weights
            .iter()
            .enumerate()
            .map(|(i, w)| {
                ql_require!(
                    w.len() == factors,
                    "variable {i} has {} factors instead of {factors}",
                    w.len()
                );
                let explained: Real = w.iter().map(|w| w * w).sum();
                ql_require!(
                    explained < 1.0,
                    "the squared weights of variable {i} add up to {explained}, not less than 1"
                );
                Ok((1.0 - explained).sqrt())
            })
            .collect::<Result<Vec<_>>>()?;
        let copula = C::new(&weights, parameters)?;
        let hermite = GaussHermiteIntegration::with_order(QUADRATURE_ORDER)?;
        let quadrature = hermite
            .x()
            .iter()
            .copied()
            .zip(hermite.weights().iter().copied())
            .collect();
        Ok(Self {
            weights,
            idiosyncratic_weights,
            copula,
            quadrature,
            integration: FactorIntegration::default(),
        })
    }

    /// Model with a single systemic factor, giving all of the `variables` the
    /// same pairwise `correlation`.
    ///
    /// # Errors
    /// Returns an error if the correlation is not in `[0, 1)`, there are no
    /// variables, or the copula's parameters are not valid.
    pub fn one_factor(
        correlation: Real,
        variables: Size,
        parameters: &C::Parameters,
    ) -> Result<Self> {
        ql_require!(
            (0.0..1.0).contains(&correlation),
            "correlation ({correlation}) must be in [0, 1)"
        );
        Self::new(vec![vec![correlation.sqrt()]; variables], parameters)
    }

    /// The same model, integrating over the factors in the given way.
    #[must_use]
    pub const fn with_integration(mut self, integration: FactorIntegration) -> Self {
        self.integration = integration;
        self
    }

    /// The number of latent variables.
    pub fn size(&self) -> Size {
        self.weights.len()
    }

    /// The number of systemic factors.
    pub fn factor_count(&self) -> Size {
        self.weights[0].len()
    }

    /// The distributions of the factors and variables.
    pub const fn copula(&self) -> &C {
        &self.copula
    }

    /// The weight of each systemic factor in `variable`.
    pub fn weights(&self, variable: Size) -> &[Real] {
        &self.weights[variable]
    }

    /// The weight of the idiosyncratic factor in `variable`.
    pub fn idiosyncratic_weight(&self, variable: Size) -> Real {
        self.idiosyncratic_weights[variable]
    }

    /// The correlation of two latent variables.
    pub fn correlation(&self, i: Size, j: Size) -> Real {
        if i == j {
            1.0
        } else {
            dot(&self.weights[i], &self.weights[j])
        }
    }

    /// The value of `variable` given the systemic `factors` and its own
    /// `idiosyncratic` factor.
    pub fn latent_value(&self, variable: Size, factors: &[Real], idiosyncratic: Real) -> Real {
        dot(&self.weights[variable], factors) + self.idiosyncratic_weights[variable] * idiosyncratic
    }

    /// The probability that `variable` is below `y` given the systemic
    /// `factors`.
    pub fn conditional_cumulative(&self, variable: Size, y: Real, factors: &[Real]) -> Probability {
        self.copula.cumulative_idiosyncratic(
            (y - dot(&self.weights[variable], factors)) / self.idiosyncratic_weights[variable],
        )
    }

    /// The expected value of `f` over the systemic factors
    /// (`integratedExpectedValue`).
    ///
    /// Its cost grows exponentially with the number of factors.
    ///
    /// # Errors
    /// Returns an error if the integration does not converge; a quadrature
    /// cannot fail.
    pub fn expected_value(&self, f: impl FnMut(&[Real]) -> Real) -> Result<Real> {
        match self.integration {
            FactorIntegration::GaussHermite => {
                let mut f = f;
                let mut sum = 0.0;
                self.for_each_node(|weight, point| sum += weight * f(point));
                Ok(sum)
            }
            FactorIntegration::Trapezoid {
                accuracy,
                max_iterations,
                bound,
            } => {
                let integrators = (0..self.factor_count())
                    .map(|_| -> Result<Box<dyn Integrator>> {
                        Ok(Box::new(TrapezoidIntegral::<DefaultPolicy>::new(
                            accuracy,
                            max_iterations,
                        )?))
                    })
                    .collect::<Result<Vec<_>>>()?;
                let bounds = vec![bound; self.factor_count()];
                let lower = vec![-bound; self.factor_count()];
                let f = RefCell::new(f);
                MultidimIntegral::new(integrators)?.integrate(
                    &|point| self.copula.density(point) * (f.borrow_mut())(point),
                    &lower,
                    &bounds,
                )
            }
        }
    }

    /// The expected values of `size` functions over the systemic factors:
    /// `f` fills the slice with their values
    /// (`integratedExpectedValueV`).
    ///
    /// With the trapezoid rule, which C++ does not support here, the
    /// functions are integrated one at a time.
    ///
    /// # Errors
    /// Returns an error if the integration does not converge; a quadrature
    /// cannot fail.
    pub fn expected_values(
        &self,
        size: Size,
        mut f: impl FnMut(&[Real], &mut [Real]),
    ) -> Result<Vec<Real>> {
        let mut values = vec![0.0; size];
        if self.integration != FactorIntegration::GaussHermite {
            return (0..size)
                .map(|i| {
                    self.expected_value(|point| {
                        f(point, &mut values);
                        values[i]
                    })
                })
                .collect();
        }
        let mut sums = vec![0.0; size];
        self.for_each_node(|weight, point| {
            f(point, &mut values);
            for (sum, value) in sums.iter_mut().zip(&values) {
                *sum += weight * value;
            }
        });
        Ok(sums)
    }

    /// Calls `visit` with the probability and the factors of each node of the
    /// quadrature.
    fn for_each_node(&self, mut visit: impl FnMut(Real, &[Real])) {
        let mut indices = vec![0; self.factor_count()];
        let mut point = vec![self.quadrature[0].0; self.factor_count()];
        loop {
            let weight: Real = indices.iter().map(|&i| self.quadrature[i].1).product();
            visit(weight * self.copula.density(&point), &point);
            // the next node, the first factor varying fastest
            let mut factor = 0;
            loop {
                if factor == indices.len() {
                    return;
                }
                indices[factor] += 1;
                if indices[factor] < self.quadrature.len() {
                    break;
                }
                indices[factor] = 0;
                point[factor] = self.quadrature[0].0;
                factor += 1;
            }
            point[factor] = self.quadrature[indices[factor]].0;
        }
    }
}

fn dot(a: &[Real], b: &[Real]) -> Real {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}
