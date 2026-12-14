//! Black-Scholes Fokker-Planck operator
//! (`ql/methods/finitedifferences/operators/fdmblackscholesfwdop.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, first_derivative_op,
    second_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::black_scholes::Volatility;
use super::forward_rate;
use crate::processes::GeneralizedBlackScholesProcess;

/// Forward (Fokker-Planck) Black-Scholes operator in `ln S`
/// (`QuantLib::FdmBlackScholesFwdOp`): rolls the risk-neutral density
/// forward in time, without discounting.
#[derive(Clone)]
pub struct FdmBlackScholesFwdOp {
    mesher: Arc<dyn FdmMesher>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    volatility: Volatility,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    direction: Size,
}

impl fmt::Debug for FdmBlackScholesFwdOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdmBlackScholesFwdOp")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmBlackScholesFwdOp {
    /// Operator in `direction` using the Black forward variance at `strike`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        strike: Real,
        direction: Size,
    ) -> Result<Self> {
        Self::build(
            mesher,
            process,
            Volatility::black(process, strike),
            direction,
        )
    }

    /// Operator in `direction` using the process's local volatility; where it
    /// cannot be computed, `illegal_local_vol_overwrite` is used if given.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn with_local_vol(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        illegal_local_vol_overwrite: Option<Real>,
        direction: Size,
    ) -> Result<Self> {
        let volatility = Volatility::local(
            mesher.as_ref(),
            process,
            illegal_local_vol_overwrite,
            direction,
        );
        Self::build(mesher, process, volatility, direction)
    }

    fn build(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        volatility: Volatility,
        direction: Size,
    ) -> Result<Self> {
        Ok(Self {
            mesher: Arc::clone(mesher),
            r_ts: Arc::clone(process.risk_free_rate()),
            q_ts: Arc::clone(process.dividend_yield()),
            volatility,
            dx_map: first_derivative_op(direction, mesher)?,
            dxx_map: second_derivative_op(direction, mesher)?,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
            direction,
        })
    }
}

impl FdmLinearOp for FdmBlackScholesFwdOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmBlackScholesFwdOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        let q = forward_rate(self.q_ts.as_ref(), t1, t2)?;
        let variances = self.volatility.variances(t1, t2)?;
        // the coefficients are inside the derivatives
        let half_v = if variances.len() == 1 {
            Array::from_elem(self.mesher.layout().size(), 0.5 * variances[0])
        } else {
            0.5 * &variances
        };
        self.map_t.axpyb(
            &Array::from_elem(1, 1.0),
            &self.dx_map.mult_r(&((q - r) + &half_v))?,
            &self.dxx_map.mult_r(&half_v)?,
            &Array::new(0),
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
