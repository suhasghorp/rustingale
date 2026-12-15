//! ZABR finite-difference operator
//! (`ql/experimental/finitedifferences/fdmzabrop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;

use super::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp, TripleBandLinearOp,
    second_derivative_op, second_order_mixed_derivative_op,
};

/// Backward operator of the ZABR model on the forward `f` (direction 0) and
/// the volatility `v` (direction 1) (`QuantLib::FdmZabrOp`):
/// `df = v f^beta dW_1`, `dv = nu v^gamma dW_2`, `dW_1 dW_2 = rho dt`,
/// undiscounted. `gamma = 1` is the SABR model.
///
/// C++'s `FdmZabrUnderlyingPart` and `FdmZabrVolatilityPart`, which only hold
/// one band matrix each, are the two directions of this operator.
#[derive(Clone)]
pub struct FdmZabrOp {
    forward: TripleBandLinearOp,
    volatility: TripleBandLinearOp,
    correlation: NinePointLinearOp,
}

impl std::fmt::Debug for FdmZabrOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmZabrOp").finish_non_exhaustive()
    }
}

impl FdmZabrOp {
    /// Operator for `beta`, `nu`, `rho` and `gamma` on the two-dimensional
    /// `mesher`, whose forwards and volatilities must not be negative.
    ///
    /// # Errors
    /// Returns an error if the mesher is not two-dimensional, has a negative
    /// coordinate, or the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        beta: Real,
        nu: Real,
        rho: Real,
        gamma: Real,
    ) -> Result<Self> {
        let dimensions = mesher.layout().dim().len();
        ql_require!(
            dimensions == 2,
            "the ZABR operator needs a two-dimensional mesher, got {dimensions}"
        );
        let (f, v) = (mesher.locations(0), mesher.locations(1));
        ql_require!(
            f.iter().chain(v.iter()).all(|&x| x >= 0.0),
            "the ZABR grid must not have negative forwards or volatilities"
        );
        let forward_coefficient: Array = f
            .iter()
            .zip(v.iter())
            .map(|(&f, &v)| 0.5 * v * v * f.powf(2.0 * beta))
            .collect();
        let volatility_coefficient: Array = v
            .iter()
            .map(|&v| 0.5 * nu * nu * v.powf(2.0 * gamma))
            .collect();
        let correlation_coefficient: Array = f
            .iter()
            .zip(v.iter())
            .map(|(&f, &v)| nu * rho * v.powf(gamma + 1.0) * f.powf(beta))
            .collect();
        Ok(Self {
            forward: second_derivative_op(0, mesher)?.mult(&forward_coefficient)?,
            volatility: second_derivative_op(1, mesher)?.mult(&volatility_coefficient)?,
            correlation: second_order_mixed_derivative_op(0, 1, mesher)?
                .mult(&correlation_coefficient)?,
        })
    }

    fn map(&self, direction: Size) -> Result<&TripleBandLinearOp> {
        match direction {
            0 => Ok(&self.forward),
            1 => Ok(&self.volatility),
            _ => Err(QlError::InvalidArgument("direction too large".to_owned())),
        }
    }
}

impl FdmLinearOp for FdmZabrOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; u.len()];
        self.apply_into(u, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        let u_s = u.as_slice();
        self.forward.apply_into_slice(u_s, out)?;
        self.volatility.apply_add_into_slice(u_s, out)?;
        self.correlation.apply_add_into_slice(u_s, out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let decomp = self.to_matrix_decomp()?;
        let n = decomp[0].rows();
        let mut sum = SparseMatrix::new(n, n);
        for m in decomp {
            for (r, c, value) in m.iter_entries() {
                sum.set(r, c, sum.get(r, c) + value);
            }
        }
        Ok(sum)
    }
}

impl FdmLinearOpComposite for FdmZabrOp {
    fn size(&self) -> Size {
        2
    }

    /// The coefficients do not depend on time.
    fn set_time(&mut self, _t1: Time, _t2: Time) -> Result<()> {
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        self.correlation.apply(r)
    }

    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        self.correlation.apply_into_slice(r.as_slice(), out)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        self.map(direction)?.apply(r)
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        self.map(direction)?.apply_into_slice(r.as_slice(), out)
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        self.map(direction)?.solve_splitting(r, dt, 1.0)
    }

    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        dt: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        self.map(direction)?
            .solve_splitting_into(r.as_slice(), dt, 1.0, out, temp)
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.forward.to_matrix()?,
            self.volatility.to_matrix()?,
            self.correlation.to_matrix()?,
        ])
    }
}
