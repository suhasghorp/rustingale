//! SABR finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmsabrop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, QlError, Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp, TripleBandLinearOp,
    first_derivative_op, second_derivative_op, second_order_mixed_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;

/// Backward operator of the SABR model on the forward `f` (direction 0) and
/// the log volatility `x = ln alpha` (direction 1)
/// (`QuantLib::FdmSabrOp`): `df = e^x f^beta dW_1`,
/// `dx = -nu²/2 dt + nu dW_2`, `dW_1 dW_2 = rho dt`, discounted at the
/// curve's forward rate, half in each direction.
#[derive(Clone)]
pub struct FdmSabrOp {
    r_ts: Arc<dyn YieldTermStructure>,
    dff_map: TripleBandLinearOp,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    correlation_map: NinePointLinearOp,
    map_f: TripleBandLinearOp,
    map_a: TripleBandLinearOp,
}

impl std::fmt::Debug for FdmSabrOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmSabrOp").finish_non_exhaustive()
    }
}

impl FdmSabrOp {
    /// Operator for `beta`, `nu` and `rho` on `mesher`, discounted on
    /// `r_ts`. C++ takes `f0` and `alpha` too and does not use them: the
    /// volatility is the mesher's second coordinate.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        r_ts: Arc<dyn YieldTermStructure>,
        beta: Real,
        nu: Real,
        rho: Real,
    ) -> Result<Self> {
        let size = mesher.layout().size();
        let (f, x) = (mesher.locations(0), mesher.locations(1));
        let diffusion: Array = f
            .iter()
            .zip(x.iter())
            .map(|(&f, &x)| 0.5 * (2.0 * x).exp() * f.powf(2.0 * beta))
            .collect();
        let correlation: Array = f
            .iter()
            .zip(x.iter())
            .map(|(&f, &x)| rho * nu * x.exp() * f.powf(beta))
            .collect();
        Ok(Self {
            r_ts,
            dff_map: second_derivative_op(0, mesher)?.mult(&diffusion)?,
            dx_map: first_derivative_op(1, mesher)?
                .mult(&Array::from_elem(size, -0.5 * nu * nu))?,
            dxx_map: second_derivative_op(1, mesher)?
                .mult(&Array::from_elem(size, 0.5 * nu * nu))?,
            correlation_map: second_order_mixed_derivative_op(0, 1, mesher)?.mult(&correlation)?,
            map_f: TripleBandLinearOp::new(0, Arc::clone(mesher))?,
            map_a: TripleBandLinearOp::new(1, Arc::clone(mesher))?,
        })
    }
}

impl FdmLinearOp for FdmSabrOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        Ok(&(&self.map_f.apply(u)? + &self.map_a.apply(u)?) + &self.correlation_map.apply(u)?)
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

impl FdmLinearOpComposite for FdmSabrOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .r_ts
            .forward_rate_time(t1, t2, Compounding::Continuous, Frequency::Annual, false)?
            .rate();
        let half_rate = Array::from_elem(1, -0.5 * r);
        self.map_f
            .axpyb(&Array::new(0), &self.dff_map, &self.dff_map, &half_rate)?;
        self.map_a.axpyb(
            &Array::from_elem(1, 1.0),
            &self.dx_map,
            &self.dxx_map,
            &half_rate,
        )
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        self.correlation_map.apply(r)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.map_f.apply(r),
            1 => self.map_a.apply(r),
            _ => Err(QlError::InvalidArgument("direction too large".to_owned())),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        match direction {
            0 => self.map_f.solve_splitting(r, dt, 1.0),
            1 => self.map_a.solve_splitting(r, dt, 1.0),
            _ => Err(QlError::InvalidArgument("direction too large".to_owned())),
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(1, &self.solve_splitting(0, r, dt)?, dt)
    }

    /// In C++'s order: the volatility part first.
    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.map_a.to_matrix()?,
            self.map_f.to_matrix()?,
            self.correlation_map.to_matrix()?,
        ])
    }
}
