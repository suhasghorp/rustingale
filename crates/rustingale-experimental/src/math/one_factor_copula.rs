//! Copulas with one systemic factor, each factor Gaussian or Student-t
//! (`ql/experimental/credit/onefactor{,gaussian,student}copula.{hpp,cpp}`).

use rustingale_core::{Integer, Probability, Real, Result, Size, ql_require};
use rustingale_math::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal, NormalDistribution,
};
use rustingale_math::solvers1d::Brent;

use super::copula::{Copula, UnitStudent};

/// Step of the trapezoid rule for the distribution of the latent variables.
const STEP: Real = 0.025;
/// What is neglected at each end of a distribution, roughly.
const NEGLECTED: Probability = 1.0e-16;

/// The distribution of a factor of a [`OneFactorCopulaPolicy`], with zero
/// mean and unit variance.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FactorDistribution {
    /// The normal distribution.
    Gaussian,
    /// The scaled t distribution of the given order, above 2.
    Student(Integer),
}

/// The distributions of the systemic and the idiosyncratic factors of a
/// [`OneFactorCopulaPolicy`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OneFactorDistributions {
    /// Of the systemic factor.
    pub systemic: FactorDistribution,
    /// Of the idiosyncratic factors.
    pub idiosyncratic: FactorDistribution,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum Factor {
    Gaussian,
    Student(UnitStudent),
}

impl Factor {
    fn new(distribution: FactorDistribution) -> Result<Self> {
        Ok(match distribution {
            FactorDistribution::Gaussian => Self::Gaussian,
            FactorDistribution::Student(order) => Self::Student(UnitStudent::new(order)?),
        })
    }

    fn density(&self, x: Real) -> Real {
        match self {
            Self::Gaussian => NormalDistribution::standard().value(x),
            Self::Student(t) => t.density(x),
        }
    }

    fn cumulative(&self, x: Real) -> Probability {
        match self {
            Self::Gaussian => CumulativeNormalDistribution::standard().value(x),
            Self::Student(t) => t.cumulative(x),
        }
    }

    fn inverse_cumulative(&self, p: Probability) -> Result<Real> {
        match self {
            Self::Gaussian => InverseCumulativeNormal::try_standard_value(p),
            Self::Student(t) => t.inverse_cumulative(p),
        }
    }

    /// Values far enough apart for their probabilities to be added up.
    fn nodes(&self) -> Vec<(Real, Probability)> {
        let end = match self {
            Self::Gaussian => Real::asinh(9.0),
            Self::Student(t) => NEGLECTED.powf(-Real::from(t.order()).recip()).asinh(),
        };
        let count = (end / STEP).ceil() as i32;
        (-count..=count)
            .map(|k| {
                let t = STEP * Real::from(k);
                let x = t.sinh();
                (x, STEP * t.cosh() * self.density(x))
            })
            .collect()
    }
}

/// The distribution of `a M + b Z`.
#[derive(Debug, Clone, PartialEq)]
struct Sum {
    /// Values and probabilities of the term with the least weight.
    minor: Vec<(Real, Probability)>,
    minor_weight: Real,
    major: Factor,
    major_weight: Real,
}

impl Sum {
    fn new(systemic: Factor, weight: Real, idiosyncratic: Factor) -> Self {
        let other = (1.0 - weight * weight).sqrt();
        let (minor, minor_weight, major, major_weight) = if weight.abs() > other {
            (idiosyncratic, other, systemic, weight.abs())
        } else {
            (systemic, weight.abs(), idiosyncratic, other)
        };
        Self {
            minor: minor.nodes(),
            minor_weight,
            major,
            major_weight,
        }
    }

    /// Accurate in the lower tail; the distribution is symmetric.
    fn cumulative(&self, y: Real) -> Probability {
        if y > 0.0 {
            return 1.0 - self.cumulative(-y);
        }
        self.minor
            .iter()
            .map(|(x, p)| {
                p * self
                    .major
                    .cumulative((y - self.minor_weight * x) / self.major_weight)
            })
            .sum()
    }

    fn inverse_cumulative(&self, p: Probability) -> Result<Real> {
        ql_require!(
            p > 0.0 && p < 1.0,
            "probability ({p}) must be strictly between 0 and 1"
        );
        if p > 0.5 {
            return Ok(-self.inverse_cumulative(1.0 - p)?);
        }
        // in the logarithms, on which the tails are close to linear
        let target = p.ln();
        let excess = |u: Real| self.cumulative(-u.sinh()).ln() - target;
        let mut high = 1.0;
        while excess(high) > 0.0 {
            high *= 2.0;
        }
        let low = if high > 1.0 { 0.5 * high } else { 0.0 };
        if excess(low) <= 0.0 {
            return Ok(-low.sinh());
        }
        let guess = Real::midpoint(low, high);
        Ok(-Brent::new()
            .solve_with_bracket(excess, 1.0e-13, guess, low, high)?
            .sinh())
    }
}

/// One systemic factor and idiosyncratic ones, each of them Gaussian or
/// Student-t of any order above 2 (`QuantLib::OneFactorGaussianCopula`,
/// `OneFactorStudentCopula`, `OneFactorGaussianStudentCopula` and
/// `OneFactorStudentGaussianCopula`).
///
/// The distribution of the latent variables is integrated numerically with
/// an accuracy of some 1e-12. C++ tabulates it in steps of 0.1 from -10 to 10
/// and interpolates linearly, after integrating over both factors with steps
/// of 0.05. Where C++ passes one of these to its older `CDO` class, use a
/// [`PoolLossModel`](crate::credit::PoolLossModel) with this copula and an
/// [`IntegralCdoEngine`](crate::credit::IntegralCdoEngine).
///
/// See J. Hull and A. White, "The perfect copula" (2006).
#[derive(Debug, Clone, PartialEq)]
pub struct OneFactorCopulaPolicy {
    systemic: Factor,
    idiosyncratic: Factor,
    /// The distinct distributions of the latent variables.
    sums: Vec<Sum>,
    /// Which of them each variable has.
    variables: Vec<Size>,
}

impl Copula for OneFactorCopulaPolicy {
    type Parameters = OneFactorDistributions;

    fn new(weights: &[Vec<Real>], parameters: &OneFactorDistributions) -> Result<Self> {
        let systemic = Factor::new(parameters.systemic)?;
        let idiosyncratic = Factor::new(parameters.idiosyncratic)?;
        let mut distinct: Vec<Real> = Vec::new();
        let variables = weights
            .iter()
            .map(|weights| {
                let [weight] = weights[..] else {
                    return Err(rustingale_core::QlError::InvalidArgument(format!(
                        "{} systemic factors given to a one-factor copula",
                        weights.len()
                    )));
                };
                Ok(distinct
                    .iter()
                    .position(|known| known.total_cmp(&weight).is_eq())
                    .unwrap_or_else(|| {
                        distinct.push(weight);
                        distinct.len() - 1
                    }))
            })
            .collect::<Result<_>>()?;
        Ok(Self {
            systemic,
            idiosyncratic,
            sums: distinct
                .into_iter()
                .map(|weight| Sum::new(systemic, weight, idiosyncratic))
                .collect(),
            variables,
        })
    }

    fn cumulative_latent(&self, y: Real, variable: Size) -> Probability {
        self.sums[self.variables[variable]].cumulative(y)
    }

    fn inverse_cumulative_latent(&self, p: Probability, variable: Size) -> Result<Real> {
        self.sums[self.variables[variable]].inverse_cumulative(p)
    }

    fn cumulative_idiosyncratic(&self, z: Real) -> Probability {
        self.idiosyncratic.cumulative(z)
    }

    fn inverse_cumulative_idiosyncratic(&self, p: Probability) -> Result<Real> {
        self.idiosyncratic.inverse_cumulative(p)
    }

    fn inverse_cumulative_systemic(&self, p: Probability, _factor: Size) -> Result<Real> {
        self.systemic.inverse_cumulative(p)
    }

    fn density(&self, factors: &[Real]) -> Real {
        factors.iter().map(|&m| self.systemic.density(m)).product()
    }
}
