//! Copulas of the factors of a latent model
//! (`ql/experimental/math/{gaussian,t}copulapolicy.{hpp,cpp}`).

use std::fmt::Debug;

use rustingale_core::{Integer, Probability, Real, Result, Size, ql_require};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, CumulativeStudentDistribution, InverseCumulativeNormal,
    InverseCumulativeStudent, NormalDistribution, StudentDistribution,
};

use super::convolved_student_t::BehrensFisherDistribution;

/// The distributions of a [`LatentModel`](super::LatentModel)'s variables.
///
/// Systemic and idiosyncratic factors have zero mean and unit variance; all
/// the idiosyncratic factors have the same distribution.
pub trait Copula: Debug + Clone + Send + Sync + Sized {
    /// What defines the distributions besides the weights (C++'s
    /// `initTraits`).
    type Parameters;

    /// Copula of the latent variables with the given `weights` of the
    /// systemic factors, by variable and factor.
    ///
    /// The model has checked that the weights are not empty, have the same
    /// length and leave some variance to the idiosyncratic factors.
    ///
    /// # Errors
    /// Returns an error if the parameters are not valid or do not fit the
    /// weights.
    fn new(weights: &[Vec<Real>], parameters: &Self::Parameters) -> Result<Self>;

    /// The cumulative probability of the latent `variable` at `y`.
    fn cumulative_latent(&self, y: Real, variable: Size) -> Probability;

    /// The value of the latent `variable` with cumulative probability `p`.
    ///
    /// # Errors
    /// Returns an error if `p` is not strictly between 0 and 1.
    fn inverse_cumulative_latent(&self, p: Probability, variable: Size) -> Result<Real>;

    /// The cumulative probability of an idiosyncratic factor at `z`.
    fn cumulative_idiosyncratic(&self, z: Real) -> Probability;

    /// The value of an idiosyncratic factor with cumulative probability `p`.
    ///
    /// # Errors
    /// Returns an error if `p` is not strictly between 0 and 1.
    fn inverse_cumulative_idiosyncratic(&self, p: Probability) -> Result<Real>;

    /// The value of the systemic `factor` with cumulative probability `p`.
    ///
    /// # Errors
    /// Returns an error if `p` is not strictly between 0 and 1.
    fn inverse_cumulative_systemic(&self, p: Probability, factor: Size) -> Result<Real>;

    /// The joint density of the systemic factors at `factors`.
    fn density(&self, factors: &[Real]) -> Real;
}

/// Gaussian factors, whose combinations are Gaussian too
/// (`QuantLib::GaussianCopulaPolicy`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct GaussianCopulaPolicy;

impl Copula for GaussianCopulaPolicy {
    type Parameters = ();

    fn new(_weights: &[Vec<Real>], (): &()) -> Result<Self> {
        Ok(Self)
    }

    fn cumulative_latent(&self, y: Real, _variable: Size) -> Probability {
        CumulativeNormalDistribution::standard().value(y)
    }

    fn inverse_cumulative_latent(&self, p: Probability, _variable: Size) -> Result<Real> {
        InverseCumulativeNormal::try_standard_value(p)
    }

    fn cumulative_idiosyncratic(&self, z: Real) -> Probability {
        CumulativeNormalDistribution::standard().value(z)
    }

    fn inverse_cumulative_idiosyncratic(&self, p: Probability) -> Result<Real> {
        InverseCumulativeNormal::try_standard_value(p)
    }

    fn inverse_cumulative_systemic(&self, p: Probability, _factor: Size) -> Result<Real> {
        InverseCumulativeNormal::try_standard_value(p)
    }

    fn density(&self, factors: &[Real]) -> Real {
        let normal = NormalDistribution::standard();
        factors.iter().map(|&m| normal.value(m)).product()
    }
}

/// The orders of a [`StudentCopulaPolicy`]'s t distributions
/// (`TCopulaPolicy::initTraits`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StudentCopulaOrders {
    /// Of each systemic factor.
    pub systemic: Vec<Integer>,
    /// Of the idiosyncratic factors.
    pub idiosyncratic: Integer,
}

impl StudentCopulaOrders {
    /// Orders for a model with a single systemic factor.
    pub fn one_factor(systemic: Integer, idiosyncratic: Integer) -> Self {
        Self {
            systemic: vec![systemic],
            idiosyncratic,
        }
    }
}

/// A Student-t variable scaled to unit variance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct UnitStudent {
    order: Integer,
    scale: Real,
    density: StudentDistribution,
    cumulative: CumulativeStudentDistribution,
    inverse: InverseCumulativeStudent,
}

impl UnitStudent {
    pub(super) fn new(order: Integer) -> Result<Self> {
        ql_require!(
            order > 2,
            "t distribution of order {order} does not have a finite variance"
        );
        let nu = Real::from(order);
        Ok(Self {
            order,
            scale: ((nu - 2.0) / nu).sqrt(),
            density: StudentDistribution::new(order)?,
            cumulative: CumulativeStudentDistribution::new(order)?,
            inverse: InverseCumulativeStudent::new(order)?,
        })
    }

    pub(super) const fn order(&self) -> Integer {
        self.order
    }

    pub(super) fn density(&self, x: Real) -> Real {
        self.density.value(x / self.scale) / self.scale
    }

    pub(super) fn cumulative(&self, x: Real) -> Probability {
        self.cumulative.value(x / self.scale)
    }

    pub(super) fn inverse_cumulative(&self, p: Probability) -> Result<Real> {
        Ok(self.inverse.try_value(p)? * self.scale)
    }
}

/// Student-t factors of odd order, scaled to unit variance
/// (`QuantLib::TCopulaPolicy`).
#[derive(Debug, Clone, PartialEq)]
pub struct StudentCopulaPolicy {
    systemic: Vec<UnitStudent>,
    idiosyncratic: UnitStudent,
    latent: Vec<BehrensFisherDistribution>,
}

impl StudentCopulaPolicy {
    /// The order of the t distribution and what scales it to unit variance,
    /// of each systemic factor and then of the idiosyncratic ones.
    pub(super) fn orders_and_scales(&self) -> impl Iterator<Item = (Integer, Real)> + '_ {
        self.systemic
            .iter()
            .chain([&self.idiosyncratic])
            .map(|t| (t.order, t.scale))
    }
}

impl Copula for StudentCopulaPolicy {
    type Parameters = StudentCopulaOrders;

    fn new(weights: &[Vec<Real>], orders: &StudentCopulaOrders) -> Result<Self> {
        let systemic = orders
            .systemic
            .iter()
            .map(|&order| UnitStudent::new(order))
            .collect::<Result<Vec<_>>>()?;
        let idiosyncratic = UnitStudent::new(orders.idiosyncratic)?;
        let latent = weights
            .iter()
            .map(|weights| {
                ql_require!(
                    weights.len() == systemic.len(),
                    "{} systemic t distributions given for {} factors",
                    systemic.len(),
                    weights.len()
                );
                let explained: Real = weights.iter().map(|w| w * w).sum();
                let mut terms: Vec<_> = systemic
                    .iter()
                    .zip(weights)
                    .map(|(t, w)| (t.order, w * t.scale))
                    .collect();
                terms.push((
                    idiosyncratic.order,
                    (1.0 - explained).sqrt() * idiosyncratic.scale,
                ));
                BehrensFisherDistribution::new(&terms)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            systemic,
            idiosyncratic,
            latent,
        })
    }

    fn cumulative_latent(&self, y: Real, variable: Size) -> Probability {
        self.latent[variable].cumulative(y)
    }

    fn inverse_cumulative_latent(&self, p: Probability, variable: Size) -> Result<Real> {
        self.latent[variable].inverse_cumulative(p)
    }

    fn cumulative_idiosyncratic(&self, z: Real) -> Probability {
        self.idiosyncratic.cumulative(z)
    }

    fn inverse_cumulative_idiosyncratic(&self, p: Probability) -> Result<Real> {
        self.idiosyncratic.inverse_cumulative(p)
    }

    fn inverse_cumulative_systemic(&self, p: Probability, factor: Size) -> Result<Real> {
        self.systemic[factor].inverse_cumulative(p)
    }

    fn density(&self, factors: &[Real]) -> Real {
        self.systemic
            .iter()
            .zip(factors)
            .map(|(t, m)| t.density(*m))
            .product()
    }
}
