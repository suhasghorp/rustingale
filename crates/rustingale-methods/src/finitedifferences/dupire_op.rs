//! Dupire finite-difference operator for normal local volatilities
//! (`ql/experimental/finitedifferences/fdmdupire1dop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;

use super::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, second_derivative_op,
};

/// Dupire's equation for undiscounted calls `c(K)` on a forward without
/// drift, `dc/dT = 1/2 sigma(K)^2 d2c/dK2`, with `sigma` the normal local
/// volatility at strike `K` (`QuantLib::FdmDupire1dOp`). Rolling the payoff
/// `(F - K)+` back over the time to expiry gives the calls of every strike
/// at once.
///
/// The operator has no mixed derivative, so [`apply_mixed`] is zero. C++
/// returns its argument there, which spoils the schemes that use it, such as
/// Craig-Sneyd (`QUANTLIB_DEFECTS.md`).
///
/// [`apply_mixed`]: FdmLinearOpComposite::apply_mixed
#[derive(Clone)]
pub struct FdmDupire1dOp {
    map: TripleBandLinearOp,
}

impl std::fmt::Debug for FdmDupire1dOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmDupire1dOp").finish_non_exhaustive()
    }
}

impl FdmDupire1dOp {
    /// Operator on the strikes of the one-dimensional `mesher`, with the
    /// normal `local_volatility` at each of them.
    ///
    /// # Errors
    /// Returns an error if the mesher is not one-dimensional or there is not
    /// one volatility per strike.
    pub fn new(mesher: &Arc<dyn FdmMesher>, local_volatility: &Array) -> Result<Self> {
        let dimensions = mesher.layout().dim().len();
        ql_require!(
            dimensions == 1,
            "the Dupire operator needs a one-dimensional mesher, got {dimensions}"
        );
        let (strikes, volatilities) = (mesher.layout().size(), local_volatility.len());
        ql_require!(
            strikes == volatilities,
            "{strikes} strikes but {volatilities} local volatilities"
        );
        let half_variance: Array = local_volatility.iter().map(|&v| 0.5 * v * v).collect();
        Ok(Self {
            map: second_derivative_op(0, mesher)?.mult(&half_variance)?,
        })
    }
}

impl FdmLinearOp for FdmDupire1dOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map.apply(u)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmDupire1dOp {
    fn size(&self) -> Size {
        1
    }

    /// The volatilities do not depend on time.
    fn set_time(&mut self, _t1: Time, _t2: Time) -> Result<()> {
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        ql_require!(direction == 0, "direction too large");
        self.map.apply(r)
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        ql_require!(direction == 0, "direction too large");
        self.map.solve_splitting(r, dt, 1.0)
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map.to_matrix()?])
    }
}
