//! Backward operator of the extended Ornstein-Uhlenbeck process
//! (`ql/experimental/finitedifferences/fdmextendedornsteinuhlenbeckop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, first_derivative_op,
    second_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;
use crate::processes::ExtendedOrnsteinUhlenbeckProcess;

/// Backward operator of an [`ExtendedOrnsteinUhlenbeckProcess`] along one
/// direction of a mesh (`QuantLib::FdmExtendedOrnsteinUhlenbeckOp`).
///
/// The other directions, such as the content of a storage, do not move.
#[derive(Clone)]
pub struct FdmExtendedOrnsteinUhlenbeckOp {
    process: ExtendedOrnsteinUhlenbeckProcess,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    direction: Size,
    dimensions: Size,
    x: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
}

impl std::fmt::Debug for FdmExtendedOrnsteinUhlenbeckOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmExtendedOrnsteinUhlenbeckOp")
            .field("process", &self.process)
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmExtendedOrnsteinUhlenbeckOp {
    /// Operator of `process` on `mesher` along `direction`, discounted on
    /// `discount_curve` if there is one.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: ExtendedOrnsteinUhlenbeckProcess,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
        direction: Size,
    ) -> Result<Self> {
        let variance = process.volatility() * process.volatility();
        let diffusion = Array::from_elem(mesher.layout().size(), 0.5 * variance);
        Ok(Self {
            process,
            discount_curve,
            direction,
            dimensions: mesher.layout().dim().len(),
            x: mesher.locations(direction),
            dx_map: first_derivative_op(direction, mesher)?,
            dxx_map: second_derivative_op(direction, mesher)?.mult(&diffusion)?,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
        })
    }
}

impl FdmLinearOp for FdmExtendedOrnsteinUhlenbeckOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmExtendedOrnsteinUhlenbeckOp {
    fn size(&self) -> Size {
        self.dimensions
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .discount_curve
            .as_deref()
            .map_or(Ok(0.0), |curve| forward_rate(curve, t1, t2))?;
        let t = Real::midpoint(t1, t2);
        let drift: Array = self.x.iter().map(|&x| self.process.drift(t, x)).collect();
        self.map_t.axpyb(
            &drift,
            &self.dx_map,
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

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, a, 1.0)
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
