//! Kernel functions matching `ql/math/kernelfunctions.hpp`.

use crate::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_core::constants::{M_SQRT2, M_SQRTPI};
use rustingale_core::{Real, Result};

/// Statistical kernel function trait (`QuantLib::KernelFunction`).
///
/// A nonnegative, real-valued symmetric function integrating to one (up to scaling).
pub trait KernelFunction {
    /// Evaluates the kernel at `x`.
    fn value(&self, x: Real) -> Real;
}

/// Gaussian kernel function (`QuantLib::GaussianKernel`).
///
/// Defined as $K(x) = \sqrt{2\pi}\,\phi_{\mu,\sigma}(x)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GaussianKernel {
    nd: NormalDistribution,
    cnd: CumulativeNormalDistribution,
    norm_fact: Real,
}

impl GaussianKernel {
    /// Creates a Gaussian kernel with mean `average` and standard deviation `sigma > 0`.
    pub fn new(average: Real, sigma: Real) -> Result<Self> {
        let nd = NormalDistribution::new(average, sigma)?;
        let cnd = CumulativeNormalDistribution::new(average, sigma)?;
        Ok(Self {
            nd,
            cnd,
            norm_fact: M_SQRT2 * M_SQRTPI,
        })
    }

    /// Evaluates the Gaussian kernel at `x`.
    pub fn value(&self, x: Real) -> Real {
        self.nd.value(x) * self.norm_fact
    }

    /// Evaluates the first derivative of the Gaussian kernel at `x`.
    pub fn derivative(&self, x: Real) -> Real {
        self.nd.derivative(x) * self.norm_fact
    }

    /// Evaluates the primitive (antiderivative) of the Gaussian kernel at `x`.
    pub fn primitive(&self, x: Real) -> Real {
        self.cnd.value(x) * self.norm_fact
    }
}

impl KernelFunction for GaussianKernel {
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}
