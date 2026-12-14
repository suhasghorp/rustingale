//! Black-Scholes equity with a Cox-Ingersoll-Ross short rate by finite
//! differences (`ql/methods/finitedifferences/operators/fdmcirop.{hpp,cpp}`
//! and `ql/methods/finitedifferences/solvers/fdmcirsolver.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, QlError, Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Fdm2DimSolver, FdmLinearOp, FdmLinearOpComposite, FdmMesher, FdmSchemeDesc, FdmSolverDesc,
    NinePointLinearOp, TripleBandLinearOp, first_derivative_op, second_derivative_op,
    second_order_mixed_derivative_op,
};
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;

use super::quanto_helper::FdmQuantoHelper;
use crate::processes::{CoxIngersollRossProcess, GeneralizedBlackScholesProcess};

/// Backward operator for `ln S` (direction 0) under Black-Scholes with the
/// short rate `r` (direction 1) following a CIR process
/// (`QuantLib::FdmCIROp`).
///
/// Each of the two directions discounts at half the short rate. The terms
/// are C++'s as they stand: the rate's diffusion is `sigma² r` (not half
/// of it) and the mixed term `2 rho sigma_r sigma_S` (without `sqrt(r)`);
/// the equity volatility is the Black forward volatility at `strike`.
#[derive(Clone)]
pub struct FdmCirOp {
    rates: Array,
    q_ts: Arc<dyn YieldTermStructure>,
    vol_ts: Arc<dyn BlackVolTermStructure>,
    strike: Real,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    dy_map: TripleBandLinearOp,
    mixed_map: NinePointLinearOp,
    map_x: TripleBandLinearOp,
    map_y: TripleBandLinearOp,
    map_mixed: NinePointLinearOp,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
}

impl std::fmt::Debug for FdmCirOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmCirOp")
            .field("strike", &self.strike)
            .finish_non_exhaustive()
    }
}

impl FdmCirOp {
    /// Operator for `bs_process`'s equity and `cir_process`'s rate,
    /// correlated by `rho`, on `mesher`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        cir_process: &CoxIngersollRossProcess,
        bs_process: &GeneralizedBlackScholesProcess,
        rho: Real,
        strike: Real,
    ) -> Result<Self> {
        let size = mesher.layout().size();
        let rates = mesher.locations(1);
        let sigma = cir_process.volatility();
        let rate_drift: Array = rates
            .iter()
            .map(|&r| cir_process.speed() * (cir_process.level() - r))
            .collect();
        let dy_map = second_derivative_op(1, mesher)?
            .mult(&(sigma * sigma * &rates))?
            .add_op(&first_derivative_op(1, mesher)?.mult(&rate_drift)?)?;
        let mixed_map = second_order_mixed_derivative_op(0, 1, mesher)?
            .mult(&Array::from_elem(size, 2.0 * rho * sigma))?;
        Ok(Self {
            q_ts: Arc::clone(bs_process.dividend_yield()),
            vol_ts: Arc::clone(bs_process.black_volatility()),
            strike,
            dx_map: first_derivative_op(0, mesher)?,
            dxx_map: second_derivative_op(0, mesher)?,
            dy_map,
            map_x: TripleBandLinearOp::new(0, Arc::clone(mesher))?,
            map_y: TripleBandLinearOp::new(1, Arc::clone(mesher))?,
            map_mixed: mixed_map.clone(),
            mixed_map,
            rates,
            quanto_helper: None,
        })
    }

    /// Lowers the equity drift by the quanto adjustment of `quanto_helper`.
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Option<Arc<FdmQuantoHelper>>) -> Self {
        self.quanto_helper = quanto_helper;
        self
    }
}

impl FdmLinearOp for FdmCirOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let dx = self.map_x.apply(u)?;
        let dy = self.map_y.apply(u)?;
        let dz = self.map_mixed.apply(u)?;
        Ok(&(&dy + &dx) + &dz)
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

impl FdmLinearOpComposite for FdmCirOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let q = self
            .q_ts
            .forward_rate_time(t1, t2, Compounding::Continuous, Frequency::Annual, false)?
            .rate();
        let v = self
            .vol_ts
            .black_forward_variance_time(t1, t2, self.strike, false)?
            / (t2 - t1);
        let half_rate = -0.5 * &self.rates;
        let size = self.rates.len();

        // equity: drift r - q - v/2, diffusion v/2
        let quanto = match &self.quanto_helper {
            Some(helper) => helper.quanto_adjustment(v.sqrt(), t1, t2)?,
            None => 0.0,
        };
        let drift = &(&self.rates - q) - (0.5 * v + quanto);
        self.map_x.axpyb(
            &drift,
            &self.dx_map,
            &self.dxx_map.mult(&Array::from_elem(size, 0.5 * v))?,
            &half_rate,
        )?;
        // rates
        self.map_y
            .axpyb(&Array::new(0), &self.dy_map, &self.dy_map, &half_rate)?;
        // mixed, scaled by the equity volatility
        self.map_mixed = self.mixed_map.mult(&Array::from_elem(size, v.sqrt()))?;
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        self.map_mixed.apply(r)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.map_x.apply(r),
            1 => self.map_y.apply(r),
            _ => Err(QlError::InvalidArgument("direction too large".to_owned())),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        match direction {
            0 => self.map_x.solve_splitting(r, dt, 1.0),
            1 => self.map_y.solve_splitting(r, dt, 1.0),
            _ => Err(QlError::InvalidArgument("direction too large".to_owned())),
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(1, &self.solve_splitting(0, r, dt)?, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.map_x.to_matrix()?,
            self.map_y.to_matrix()?,
            self.map_mixed.to_matrix()?,
        ])
    }
}

/// Solver for [`FdmCirOp`] on an `(ln S, r)` mesher (`QuantLib::FdmCIRSolver`).
///
/// C++ is a lazy object observing the processes; this rolls back when built.
#[derive(Debug, Clone)]
pub struct FdmCirSolver {
    solver: Fdm2DimSolver,
}

impl FdmCirSolver {
    /// Solves `desc` under the two processes with `scheme`.
    ///
    /// # Errors
    /// Returns an error if the operator, rollback or interpolation fails.
    pub fn new(
        cir_process: &CoxIngersollRossProcess,
        bs_process: &GeneralizedBlackScholesProcess,
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        rho: Real,
        strike: Real,
        quanto_helper: Option<Arc<FdmQuantoHelper>>,
    ) -> Result<Self> {
        let op = FdmCirOp::new(&desc.mesher, cir_process, bs_process, rho, strike)?
            .with_quanto_helper(quanto_helper);
        Ok(Self {
            solver: Fdm2DimSolver::new(desc, scheme, Box::new(op))?,
        })
    }

    /// Value at spot `s` and short rate `r`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn value_at(&self, s: Real, r: Real) -> Result<Real> {
        self.solver.interpolate_at(s.ln(), r)
    }

    /// First derivative in the spot.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn delta_at(&self, s: Real, r: Real) -> Result<Real> {
        Ok(self.solver.derivative_x(s.ln(), r)? / s)
    }

    /// Second derivative in the spot.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn gamma_at(&self, s: Real, r: Real) -> Result<Real> {
        let x = s.ln();
        Ok((self.solver.derivative_xx(x, r)? - self.solver.derivative_x(x, r)?) / (s * s))
    }

    /// Theta at `(s, r)`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, s: Real, r: Real) -> Result<Option<Real>> {
        self.solver.theta_at(s.ln(), r)
    }
}
