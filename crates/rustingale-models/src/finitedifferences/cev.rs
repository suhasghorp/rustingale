//! Constant elasticity of variance finite-difference pieces
//! (`ql/methods/finitedifferences/meshers/fdmcev1dmesher.{hpp,cpp}`,
//! `ql/methods/finitedifferences/operators/fdmcevop.{hpp,cpp}` and
//! `ql/methods/finitedifferences/utilities/fdmdiscountdirichletboundary.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, QL_EPSILON, Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, Fdm1dMesher, FdmBoundarySide, FdmLinearOp, FdmLinearOpComposite,
    FdmMesher, FdmTimeDepDirichletBoundary, TripleBandLinearOp, Uniform1dMesher,
    second_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;

use crate::rnd::{CevRndCalculator, RiskNeutralDensityCalculator};

/// Grid for the CEV forward `f` (`QuantLib::FdmCEV1dMesher`).
///
/// The upper bound is `scale_factor` times the `1 - eps` quantile at
/// `maturity`. The lower bound is zero (or `QL_EPSILON` for `beta < 0`, where
/// the diffusion is infinite at zero) when more than `eps` of the mass is
/// absorbed there, and otherwise the `eps` quantile over `scale_factor`. The
/// points concentrate around `c_point` when it lies within the bounds.
pub struct FdmCev1dMesher {
    helper: Box<dyn Fdm1dMesher>,
}

impl std::fmt::Debug for FdmCev1dMesher {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmCev1dMesher")
            .field("locations", &self.locations())
            .finish()
    }
}

impl FdmCev1dMesher {
    /// Grid of `size` points for `f0`, `alpha`, `beta` over `maturity`.
    ///
    /// # Errors
    /// Returns an error if `beta` is one or the quantiles or grid cannot be
    /// computed.
    #[expect(clippy::too_many_arguments, reason = "C++'s constructor")]
    pub fn new(
        size: Size,
        f0: Real,
        alpha: Real,
        beta: Real,
        maturity: Time,
        eps: Real,
        scale_factor: Real,
        c_point: Option<(Real, Real)>,
    ) -> Result<Self> {
        let rnd = CevRndCalculator::new(f0, alpha, beta)?;
        let upper_bound = scale_factor * rnd.invcdf(1.0 - eps, maturity)?;
        let lower_bound = if rnd.mass_at_zero(maturity)? > eps {
            if beta < 0.0 { QL_EPSILON } else { 0.0 }
        } else {
            rnd.invcdf(eps, maturity)? / scale_factor
        };
        let helper: Box<dyn Fdm1dMesher> = match c_point {
            Some((point, _)) if (lower_bound..=upper_bound).contains(&point) => {
                Box::new(Concentrating1dMesher::single_point(
                    lower_bound,
                    upper_bound,
                    size,
                    c_point,
                    false,
                )?)
            }
            _ => Box::new(Uniform1dMesher::new(lower_bound, upper_bound, size)?),
        };
        Ok(Self { helper })
    }
}

impl Fdm1dMesher for FdmCev1dMesher {
    fn size(&self) -> Size {
        self.helper.size()
    }

    fn dplus(&self, index: Size) -> Option<Real> {
        self.helper.dplus(index)
    }

    fn dminus(&self, index: Size) -> Option<Real> {
        self.helper.dminus(index)
    }

    fn location(&self, index: Size) -> Real {
        self.helper.location(index)
    }

    fn locations(&self) -> &[Real] {
        self.helper.locations()
    }
}

/// Backward operator of the CEV forward `df = alpha f^beta dW`, discounted
/// at the curve's forward rate (`QuantLib::FdmCEVOp`).
///
/// As in C++, the second derivative is taken along the mesher's first
/// direction whatever `direction` is. In other directions the splitting
/// solve is the identity (C++ returns zeros there).
#[derive(Clone)]
pub struct FdmCevOp {
    r_ts: Arc<dyn YieldTermStructure>,
    direction: Size,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
}

impl std::fmt::Debug for FdmCevOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmCevOp")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmCevOp {
    /// Operator for `alpha` and `beta` on `mesher` along `direction`,
    /// discounted on `r_ts`. C++ takes `f0` too and does not use it.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        r_ts: Arc<dyn YieldTermStructure>,
        alpha: Real,
        beta: Real,
        direction: Size,
    ) -> Result<Self> {
        let diffusion: Array = mesher
            .locations(direction)
            .iter()
            .map(|&f| 0.5 * alpha * alpha * f.powf(2.0 * beta))
            .collect();
        Ok(Self {
            r_ts,
            direction,
            dxx_map: second_derivative_op(0, mesher)?.mult(&diffusion)?,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
        })
    }
}

impl FdmLinearOp for FdmCevOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmCevOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .r_ts
            .forward_rate_time(t1, t2, Compounding::Continuous, Frequency::Annual, false)?
            .rate();
        self.map_t.axpyb(
            &Array::new(0),
            &self.dxx_map,
            &self.dxx_map,
            &Array::from_elem(1, -r),
        )
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction {
            self.map_t.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(self.direction, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map_t.to_matrix()?])
    }
}

/// Dirichlet boundary worth `value_on_boundary` at `maturity_time`,
/// discounted on `r_ts` back to each time
/// (`QuantLib::FdmDiscountDirichletBoundary`).
///
/// # Errors
/// Returns an error if `direction` is out of the mesher's bounds.
pub fn fdm_discount_dirichlet_boundary(
    mesher: &dyn FdmMesher,
    r_ts: Arc<dyn YieldTermStructure>,
    maturity_time: Time,
    value_on_boundary: Real,
    direction: Size,
    side: FdmBoundarySide,
) -> Result<FdmTimeDepDirichletBoundary> {
    FdmTimeDepDirichletBoundary::new(
        mesher,
        move |t| {
            // NaN if the curve cannot discount: the solution shows it
            let discount = |t| r_ts.discount_time(t, false).unwrap_or(Real::NAN);
            value_on_boundary * discount(maturity_time) / discount(t)
        },
        direction,
        side,
    )
}
