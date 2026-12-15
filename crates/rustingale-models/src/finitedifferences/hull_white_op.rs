//! Backward Hull-White finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmhullwhiteop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, first_derivative_op,
    second_derivative_op,
};

use crate::shortrate::{HullWhite, OneFactorModel, OneFactorShortRateDynamics};

/// Backward operator of the Hull-White state variable `x` (`r = x + φ(t)`) in one
/// direction of a mesher (`QuantLib::FdmHullWhiteOp`).
#[derive(Clone)]
pub struct FdmHullWhiteOp {
    direction: Size,
    /// State variable at each grid point.
    x: Array,
    dz_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    diag_buf: Vec<Real>,
    dynamics: Arc<dyn OneFactorShortRateDynamics>,
}

impl std::fmt::Debug for FdmHullWhiteOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmHullWhiteOp")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmHullWhiteOp {
    /// Operator for `model` along `direction`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators or the model dynamics cannot be
    /// built.
    pub fn new(mesher: &Arc<dyn FdmMesher>, model: &HullWhite, direction: Size) -> Result<Self> {
        let x = mesher.locations(direction);
        let sigma = model.sigma();
        let dz_map = first_derivative_op(direction, mesher)?
            .mult(&(-model.a() * &x))?
            .add_op(
                &second_derivative_op(direction, mesher)?.mult(&Array::from_elem(
                    mesher.layout().size(),
                    0.5 * sigma * sigma,
                ))?,
            )?;
        Ok(Self {
            direction,
            x,
            dz_map,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
            diag_buf: vec![0.0; mesher.layout().size()],
            dynamics: model.dynamics()?,
        })
    }

    /// The operator's band matrix after the last `set_time`.
    pub(super) const fn map(&self) -> &TripleBandLinearOp {
        &self.map_t
    }
}

/// `φ` averaged over `[t1, t2]`: the short rate at `x = 0` (trapezoid rule).
pub(super) fn average_phi(dynamics: &dyn OneFactorShortRateDynamics, t1: Time, t2: Time) -> Real {
    Real::midpoint(dynamics.short_rate(t1, 0.0), dynamics.short_rate(t2, 0.0))
}

impl FdmLinearOp for FdmHullWhiteOp {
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

impl FdmLinearOpComposite for FdmHullWhiteOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let phi = average_phi(self.dynamics.as_ref(), t1, t2);
        let x = self.x.as_slice();
        for (dst, &xi) in self.diag_buf.iter_mut().zip(x.iter()) {
            *dst = -(xi + phi);
        }
        self.map_t
            .axpyb_scaled(&[], &self.dz_map, &[], &self.dz_map, &self.diag_buf)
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

    /// Identity in other directions (C++ returns zeros there, which would wipe the
    /// solution if a scheme ever split along them).
    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        dt: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        if direction == self.direction {
            self.map_t
                .solve_splitting_into(r.as_slice(), dt, 1.0, out, temp)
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
