//! Stochastic collocation inverse cumulative distribution function matching
//! `ql/math/randomnumbers/stochasticcollocationinvcdf.{hpp,cpp}`.

use crate::array::Array;
use crate::distributions::{CumulativeNormalDistribution, InverseCumulativeNormal};
use crate::matrix_utilities::tqr_eigen::{
    EigenVectorCalculation, ShiftStrategy, TqrEigenDecomposition,
};
use crate::randomnumbers::InverseCumulative;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};
use std::f64::consts::SQRT_2;

/// Computes the `n` physicist's Gauss-Hermite quadrature nodes in ascending order.
fn gauss_hermite_nodes(n: Size) -> Result<Vec<Real>> {
    let diag = Array::new(n); // alpha(i) = 0.0
    let mut sub = Array::new(n.saturating_sub(1));
    for i in 1..n {
        // For GaussHermitePolynomial(mu = 0), beta(i) = i / 2.0
        sub[i - 1] = ((i as Real) * 0.5).sqrt();
    }
    let tqr = TqrEigenDecomposition::new(
        &diag,
        &sub,
        EigenVectorCalculation::WithoutEigenVector,
        ShiftStrategy::Overrelaxation,
    )?;
    let mut nodes: Vec<Real> = tqr.eigenvalues().iter().copied().collect();
    nodes.sort_by(Real::total_cmp);
    Ok(nodes)
}

#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
struct BarycentricLagrange {
    x: Vec<Real>,
    y: Vec<Real>,
    lambda: Vec<Real>,
}

impl BarycentricLagrange {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Self {
        let n = x.len();
        let mut lambda = vec![1.0; n];
        if n > 1 {
            let cm1 = 4.0 / (x[n - 1] - x[0]);
            for i in 0..n {
                let mut prod = 1.0;
                let x_i = x[i];
                for (j, &x_j) in x.iter().enumerate() {
                    if i != j {
                        prod *= cm1 * (x_i - x_j);
                    }
                }
                lambda[i] = 1.0 / prod;
            }
        }
        Self { x, y, lambda }
    }

    fn value(&self, target: Real) -> Real {
        let n = self.x.len();
        if n == 1 {
            return self.y[0];
        }
        let eps = 10.0 * QL_EPSILON * (1.0 + target.abs());
        let idx = self.x.partition_point(|&xi| xi < target - eps);
        if idx < n && (self.x[idx] - target).abs() <= eps {
            return self.y[idx];
        }

        let mut num = 0.0;
        let mut den = 0.0;
        for i in 0..n {
            let diff = target - self.x[i];
            if diff == 0.0 {
                return self.y[i];
            }
            let alpha = self.lambda[i] / diff;
            num += alpha * self.y[i];
            den += alpha;
        }
        num / den
    }
}

/// Stochastic collocation inverse cumulative distribution function
/// (`QuantLib::StochasticCollocationInvCDF`).
///
/// Reference: L. A. Grzelak, J. A. S. Witteveen, M. Suárez-Taboada, C. W. Oosterlee,
/// *The Stochastic Collocation Monte Carlo Sampler: Highly efficient sampling from
/// "expensive" distributions*.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct StochasticCollocationInvCDF {
    x: Vec<Real>,
    sigma: Real,
    y: Vec<Real>,
    interpl: BarycentricLagrange,
}

impl StochasticCollocationInvCDF {
    /// Builds a stochastic collocation approximation of `inv_cdf` using `lagrange_order`
    /// Gauss-Hermite collocation nodes.
    ///
    /// Optional `p_max` or `p_min` rescales the normal collocation grid to cover
    /// the tail probability range `[p_min, p_max]`.
    pub fn new<F>(
        inv_cdf: F,
        lagrange_order: Size,
        p_max: Option<Real>,
        p_min: Option<Real>,
    ) -> Result<Self>
    where
        F: Fn(Real) -> Real,
    {
        ql_require!(lagrange_order > 0, "lagrange_order must be greater than 0");
        let nodes = gauss_hermite_nodes(lagrange_order)?;
        let x: Vec<Real> = nodes.into_iter().map(|v| SQRT_2 * v).collect();

        let sigma = if let Some(pm) = p_max {
            x[x.len() - 1] / InverseCumulativeNormal::standard_value(pm)
        } else if let Some(pm) = p_min {
            x[0] / InverseCumulativeNormal::standard_value(pm)
        } else {
            1.0
        };

        let normal_cdf = CumulativeNormalDistribution::standard();
        let y: Vec<Real> = x
            .iter()
            .map(|&xi| inv_cdf(normal_cdf.value(xi / sigma)))
            .collect();

        let interpl = BarycentricLagrange::new(x.clone(), y.clone());
        Ok(Self {
            x,
            sigma,
            y,
            interpl,
        })
    }

    /// Evaluates the collocation surrogate at standard normal variate `x`.
    #[inline]
    pub fn value(&self, x: Real) -> Real {
        self.interpl.value(x * self.sigma)
    }

    /// Evaluates the inverse CDF surrogate at uniform probability `u` in `(0, 1)`.
    #[inline]
    pub fn call(&self, u: Real) -> Real {
        self.value(InverseCumulativeNormal::standard_value(u))
    }

    /// Collocation nodes `x`.
    pub fn nodes(&self) -> &[Real] {
        &self.x
    }

    /// Collocation target values `y`.
    pub fn values(&self) -> &[Real] {
        &self.y
    }

    /// Scaling factor `sigma`.
    pub const fn sigma(&self) -> Real {
        self.sigma
    }
}

impl InverseCumulative for StochasticCollocationInvCDF {
    #[inline]
    fn value(&self, u: Real) -> Real {
        self.call(u)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::randomnumbers::{InverseCumulativeRsg, SobolRsg};

    #[test]
    fn collocation_reproduces_smooth_transformed_normal() {
        let mu = 0.25;
        let vol = 0.35;
        let inv_cdf =
            |u: Real| -> Real { (mu + vol * InverseCumulativeNormal::standard_value(u)).exp() };

        let sc = StochasticCollocationInvCDF::new(inv_cdf, 15, None, None).unwrap();
        let cdf = CumulativeNormalDistribution::standard();

        let mut x = -3.0;
        while x <= 3.0 {
            let u = cdf.value(x);
            let calc1 = sc.call(u);
            let calc2 = sc.value(x);
            let expected = inv_cdf(u);
            assert!(
                (calc1 - calc2).abs() < 1.0e-7,
                "x={x}: calc1={calc1} vs calc2={calc2}"
            );
            assert!(
                (calc2 - expected).abs() < 1.0e-8,
                "x={x}: calc2={calc2} vs expected={expected}"
            );
            x += 0.25;
        }

        // Also test p_max and p_min rescaling and InverseCumulative trait usage
        let sc_max =
            StochasticCollocationInvCDF::new(inv_cdf, 15, Some(0.999_999_9), None).unwrap();
        let sc_min = StochasticCollocationInvCDF::new(inv_cdf, 15, None, Some(1.0e-7)).unwrap();
        assert!(sc_max.sigma() > 0.0);
        assert!(sc_min.sigma() > 0.0);
        let u = cdf.value(2.5);
        assert!((sc_max.call(u) - inv_cdf(u)).abs() < 1.0e-8);
        assert!((sc_min.call(u) - inv_cdf(u)).abs() < 1.0e-8);

        let sobol = SobolRsg::with_seed(2, 42).unwrap();
        let mut rsg = InverseCumulativeRsg::with_distribution(sobol, sc);
        let sample = rsg.next_sequence();
        assert!(sample.value[0] > 0.0 && sample.value[1] > 0.0);
    }
}
