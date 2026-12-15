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
    drift_buf: Vec<Real>,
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
        let x = mesher.locations(direction);
        let x_len = x.len();
        Ok(Self {
            process,
            discount_curve,
            direction,
            dimensions: mesher.layout().dim().len(),
            x,
            drift_buf: vec![0.0; x_len],
            dx_map: first_derivative_op(direction, mesher)?,
            dxx_map: second_derivative_op(direction, mesher)?.mult(&diffusion)?,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
        })
    }

    /// Accumulates `out += self * u` directly into `out`.
    pub(super) fn apply_add_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        self.map_t.apply_add_into_slice(u.as_slice(), out)
    }
}

impl FdmLinearOp for FdmExtendedOrnsteinUhlenbeckOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        self.map_t.apply_into_slice(u.as_slice(), out)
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
        for (dst, &xi) in self.drift_buf.iter_mut().zip(self.x.iter()) {
            *dst = self.process.drift(t, xi);
        }
        self.map_t
            .axpyb_scaled(&self.drift_buf, &self.dx_map, &[], &self.dxx_map, &[-r])
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }

    fn apply_mixed_into(&self, _r: &Array, out: &mut [Real]) -> Result<()> {
        out.fill(0.0);
        Ok(())
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction {
            self.map_t.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        if direction == self.direction {
            self.map_t.apply_into_slice(r.as_slice(), out)
        } else {
            out.fill(0.0);
            Ok(())
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, a, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        a: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        if direction == self.direction {
            self.map_t
                .solve_splitting_into(r.as_slice(), a, 1.0, out, temp)
        } else {
            out.copy_from_slice(r.as_slice());
            Ok(())
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(self.direction, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map_t.to_matrix()?])
    }
}
