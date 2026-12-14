//! Backward Ornstein-Uhlenbeck finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmornsteinuhlenbeckop.{hpp,cpp}`).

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
use crate::processes::OrnsteinUhlenbeckProcess;

/// Backward operator of an Ornstein-Uhlenbeck process, discounted at the
/// curve's forward rate (`QuantLib::FdmOrnsteinUhlenbeckOp`).
///
/// In other directions the splitting solve is the identity, as in C++.
#[derive(Clone)]
pub struct FdmOrnsteinUhlenbeckOp {
    r_ts: Arc<dyn YieldTermStructure>,
    direction: Size,
    generator: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
}

impl std::fmt::Debug for FdmOrnsteinUhlenbeckOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmOrnsteinUhlenbeckOp")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmOrnsteinUhlenbeckOp {
    /// Operator of `process` on `mesher` along `direction`, discounted on
    /// `r_ts`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &OrnsteinUhlenbeckProcess,
        r_ts: Arc<dyn YieldTermStructure>,
        direction: Size,
    ) -> Result<Self> {
        let drift: Array = mesher
            .locations(direction)
            .iter()
            .map(|&x| process.drift(0.0, x))
            .collect();
        let variance = process.volatility() * process.volatility();
        let diffusion = Array::from_elem(mesher.layout().size(), 0.5 * variance);
        let generator = first_derivative_op(direction, mesher)?
            .mult(&drift)?
            .add_op(&second_derivative_op(direction, mesher)?.mult(&diffusion)?)?;
        Ok(Self {
            r_ts,
            direction,
            generator,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
        })
    }
}

impl FdmLinearOp for FdmOrnsteinUhlenbeckOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmOrnsteinUhlenbeckOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        self.map_t.axpyb(
            &Array::new(0),
            &self.generator,
            &self.generator,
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
