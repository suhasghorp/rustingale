//! Bates finite-difference operator and solver
//! (`ql/methods/finitedifferences/operators/fdmbatesop.{hpp,cpp}` and
//! `ql/methods/finitedifferences/solvers/fdmbatessolver.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{Real, Result, SimpleQuote, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Fdm2DimSolver, FdmBoundaryConditionSet, FdmLinearOp, FdmLinearOpComposite, FdmMesher,
    FdmSchemeDesc, FdmSolverDesc,
};
use rustingale_termstructures::yields::ZeroSpreadedTermStructure;

use super::heston_op::FdmHestonOp;
use super::quanto_helper::FdmQuantoHelper;
use crate::processes::{BatesProcess, HestonProcess};

/// Expected solution after a jump from one point of the `ln S` grid, as a
/// linear function of the solution on the grid.
#[derive(Debug, Clone, Default)]
struct JumpStencil {
    /// Grid points and their weights.
    weights: Vec<(Size, Real)>,
    /// What the boundary values beyond the grid contribute.
    constant: Real,
}

/// Backward Bates operator on a `(ln S, v)` mesher
/// (`QuantLib::FdmBatesOp`): the Heston operator, with the drift lowered by
/// the mean of the jumps, plus the integral over the jumps.
///
/// The integral is taken by Gauss-Hermite quadrature on the solution,
/// interpolated linearly along `ln S` and extrapolated linearly beyond the
/// grid unless a boundary condition gives a value there. It is explicit: a
/// part of the mixed term for the splitting schemes. Since the mesh and the
/// boundary values do not change with time, its weights are computed once,
/// not at every step as in C++.
#[derive(Clone)]
pub struct FdmBatesOp {
    heston: FdmHestonOp,
    lambda: Real,
    mesher: Arc<dyn FdmMesher>,
    /// One per point of the `ln S` grid.
    stencils: Vec<JumpStencil>,
}

impl fmt::Debug for FdmBatesOp {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("FdmBatesOp")
            .field("heston", &self.heston)
            .field("lambda", &self.lambda)
            .finish_non_exhaustive()
    }
}

impl FdmBatesOp {
    /// Operator for `process` on the 2-D `mesher`, with the jumps integrated
    /// by a quadrature of `integration_order` points and `bc_set` giving the
    /// solution beyond the grid.
    ///
    /// # Errors
    /// Returns an error if `mesher` is not 2-D, its `ln S` axis has fewer
    /// than two points, the Heston operator or the quadrature cannot be
    /// built, or a boundary condition has no value beyond the boundary
    /// (only the Dirichlet ones do).
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &BatesProcess,
        bc_set: &FdmBoundaryConditionSet,
        integration_order: Size,
        quanto_helper: Option<Arc<FdmQuantoHelper>>,
    ) -> Result<Self> {
        let (lambda, delta, nu) = (process.lambda(), process.delta(), process.nu());
        let mean_jump = (nu + 0.5 * delta * delta).exp_m1();
        let compensated = HestonProcess::new(
            Arc::clone(process.risk_free_rate()),
            Arc::new(ZeroSpreadedTermStructure::continuous(
                Arc::clone(process.dividend_yield()),
                Arc::new(SimpleQuote::new(lambda * mean_jump)),
            )),
            Arc::clone(process.s0()),
            process.v0(),
            process.kappa(),
            process.theta(),
            process.sigma(),
            process.rho(),
        );
        let heston =
            FdmHestonOp::new(mesher, &compensated, None, 1.0)?.with_quanto_helper(quanto_helper);

        let quadrature = GaussHermiteIntegration::with_order(integration_order)?.into_quadrature();
        let jumps: Vec<(Real, Real)> = quadrature
            .x()
            .iter()
            .zip(quadrature.weights())
            .map(|(&y, &w)| {
                (
                    std::f64::consts::SQRT_2 * delta * y + nu,
                    w * (-y * y).exp() / std::f64::consts::PI.sqrt(),
                )
            })
            .collect();
        Ok(Self {
            heston,
            lambda,
            mesher: Arc::clone(mesher),
            stencils: jump_stencils(mesher.as_ref(), &jumps, bc_set)?,
        })
    }

    /// Rate of change of `r` from the jumps.
    fn integro(&self, r: &Array) -> Array {
        let layout = self.mesher.layout();
        let spacing = layout.spacing()[0];
        let mut result = Array::new(r.len());
        for iter in layout {
            let (index, i) = (iter.index(), iter.coordinates()[0]);
            let row = index - i * spacing;
            let stencil = &self.stencils[i];
            let expected: Real = stencil
                .weights
                .iter()
                .map(|&(k, w)| w * r[row + k * spacing])
                .sum();
            result[index] = self.lambda * (expected + stencil.constant - r[index]);
        }
        result
    }
}

/// The stencils of jumps `(size, probability)` from each point of the `ln S`
/// axis of `mesher`.
fn jump_stencils(
    mesher: &dyn FdmMesher,
    jumps: &[(Real, Real)],
    bc_set: &FdmBoundaryConditionSet,
) -> Result<Vec<JumpStencil>> {
    let layout = mesher.layout();
    let n = layout.dim()[0];
    ql_require!(n >= 2, "at least two points needed in the first direction");
    let locations = mesher.locations(0);
    let x: Vec<Real> = (0..n).map(|i| locations[i * layout.spacing()[0]]).collect();
    x.iter()
        .map(|&from| {
            let mut stencil = JumpStencil::default();
            for &(jump, probability) in jumps {
                let to = from + jump;
                if let Some(value) = bc_set.value_beyond(to)? {
                    stencil.constant += probability * value;
                } else {
                    let k = x.partition_point(|&node| node <= to).clamp(1, n - 1) - 1;
                    let w = (to - x[k]) / (x[k + 1] - x[k]);
                    stencil.weights.push((k, probability * (1.0 - w)));
                    stencil.weights.push((k + 1, probability * w));
                }
            }
            Ok(stencil)
        })
        .collect()
}

impl FdmLinearOp for FdmBatesOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        Ok(&self.heston.apply(r)? + &self.integro(r))
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        Err(not_a_sparse_matrix())
    }
}

impl FdmLinearOpComposite for FdmBatesOp {
    fn size(&self) -> Size {
        self.heston.size()
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.heston.set_time(t1, t2)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(&self.heston.apply_mixed(r)? + &self.integro(r))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        self.heston.apply_direction(direction, r)
    }

    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        self.heston.solve_splitting(direction, r, s)
    }

    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array> {
        self.heston.preconditioner(r, s)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Err(not_a_sparse_matrix())
    }
}

fn not_a_sparse_matrix() -> rustingale_core::QlError {
    rustingale_core::QlError::InvalidOperation(
        "the jump part of the Bates operator has no sparse matrix".to_owned(),
    )
}

/// Solves the Bates PIDE on a `(ln S, v)` mesher
/// (`QuantLib::FdmBatesSolver`).
#[derive(Debug, Clone)]
pub struct FdmBatesSolver {
    solver: Fdm2DimSolver,
}

impl FdmBatesSolver {
    /// C++'s default order of the quadrature over the jumps.
    pub const DEFAULT_INTEGRATION_ORDER: Size = 12;

    /// Solves `desc` under `process` with `scheme` (C++ default:
    /// Hundsdorfer), a quadrature of `integration_order` points over the
    /// jumps ([`DEFAULT_INTEGRATION_ORDER`](Self::DEFAULT_INTEGRATION_ORDER))
    /// and an optional quanto helper.
    ///
    /// # Errors
    /// Returns an error if the operator, rollback or interpolation fails.
    pub fn new(
        process: &BatesProcess,
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        integration_order: Size,
        quanto_helper: Option<Arc<FdmQuantoHelper>>,
    ) -> Result<Self> {
        let op = FdmBatesOp::new(
            &desc.mesher,
            process,
            &desc.bc_set,
            integration_order,
            quanto_helper,
        )?;
        Ok(Self {
            solver: Fdm2DimSolver::new(desc, scheme, Box::new(op))?,
        })
    }

    /// Value at spot `s` and variance `v`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn value_at(&self, s: Real, v: Real) -> Result<Real> {
        self.solver.interpolate_at(s.ln(), v)
    }

    /// First derivative in the spot.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn delta_at(&self, s: Real, v: Real) -> Result<Real> {
        Ok(self.solver.derivative_x(s.ln(), v)? / s)
    }

    /// Second derivative in the spot.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn gamma_at(&self, s: Real, v: Real) -> Result<Real> {
        let x = s.ln();
        Ok((self.solver.derivative_xx(x, v)? - self.solver.derivative_x(x, v)?) / (s * s))
    }

    /// Theta at `(s, v)`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, s: Real, v: Real) -> Result<Option<Real>> {
        self.solver.theta_at(s.ln(), v)
    }
}
