//! Finite-difference operator of independent Brownian motions
//! (`ql/methods/finitedifferences/operators/fdmwienerop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, second_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;

/// The backward operator of independent Brownian motions with variances
/// `lambdas`, discounted on a curve if one is given
/// (`QuantLib::FdmWienerOp`): `sum_i 0.5 lambda_i d^2/dx_i^2 - r`.
#[derive(Clone)]
pub struct FdmWienerOp {
    r_ts: Option<Arc<dyn YieldTermStructure>>,
    ops: Vec<TripleBandLinearOp>,
    r: Real,
}

impl std::fmt::Debug for FdmWienerOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmWienerOp")
            .field("dimensions", &self.ops.len())
            .field("discounted", &self.r_ts.is_some())
            .finish_non_exhaustive()
    }
}

impl FdmWienerOp {
    /// The operator on `mesher`, one variance per direction, discounting
    /// on `r_ts` if given (else not at all).
    ///
    /// # Errors
    /// Returns an error if `lambdas` does not have the mesher's dimension.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        r_ts: Option<Arc<dyn YieldTermStructure>>,
        lambdas: &Array,
    ) -> Result<Self> {
        ql_require!(
            mesher.layout().dim().len() == lambdas.len(),
            "mesher and lambdas need to be of the same dimension"
        );
        let size = mesher.layout().size();
        let ops = lambdas
            .iter()
            .enumerate()
            .map(|(i, &lambda)| {
                second_derivative_op(i, mesher)?.mult(&Array::from_elem(size, 0.5 * lambda))
            })
            .collect::<Result<_>>()?;
        Ok(Self { r_ts, ops, r: 0.0 })
    }

    fn op(&self, direction: Size) -> Result<&TripleBandLinearOp> {
        self.ops
            .get(direction)
            .ok_or_else(|| QlError::InvalidArgument("direction is too large".into()))
    }
}

impl FdmLinearOp for FdmWienerOp {
    fn apply(&self, x: &Array) -> Result<Array> {
        let mut y = -self.r * x;
        for op in &self.ops {
            y += &op.apply(x)?;
        }
        Ok(y)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let n = self.ops.first().map_or(0, |op| op.mesher().layout().size());
        let mut sum = SparseMatrix::new(n, n);
        for m in self.to_matrix_decomp()? {
            for (r, c, value) in m.iter_entries() {
                sum.set(r, c, sum.get(r, c) + value);
            }
        }
        Ok(sum)
    }
}

impl FdmLinearOpComposite for FdmWienerOp {
    fn size(&self) -> Size {
        self.ops.len()
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        if let Some(r_ts) = &self.r_ts {
            self.r = forward_rate(r_ts.as_ref(), t1, t2)?;
        }
        Ok(())
    }

    fn apply_mixed(&self, x: &Array) -> Result<Array> {
        Ok(Array::new(x.len()))
    }

    fn apply_direction(&self, direction: Size, x: &Array) -> Result<Array> {
        self.op(direction)?.apply(x)
    }

    fn solve_splitting(&self, direction: Size, x: &Array, s: Real) -> Result<Array> {
        self.op(direction)?.solve_splitting(x, s, 1.0)
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        self.ops.iter().map(FdmLinearOp::to_matrix).collect()
    }
}
