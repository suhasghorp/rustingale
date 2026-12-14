//! Generic finite-difference solvers on 1-, 2-, 3- and N-dimensional meshes
//! (`ql/methods/finitedifferences/solvers/fdmsolverdesc.hpp`,
//! `fdm1dimsolver.{hpp,cpp}`, `fdm2dimsolver.{hpp,cpp}`, `fdm3dimsolver.{hpp,cpp}` and `fdmndimsolver.hpp`).
//!
//! The C++ solvers are lazy objects that roll back on first use; these roll back
//! when built, so a solver always holds its solution.

use std::sync::{Arc, OnceLock};

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::interpolations::{
    BicubicSpline, CubicInterpolation, DataTable, MonotonicCubicNaturalSpline, MultiCubicSpline,
};
use rustingale_math::{Array, Matrix};

use super::meshers::FdmMesher;
use super::operators::FdmLinearOpComposite;
use super::schemes::{
    FdmBackwardSolver, FdmBoundaryConditionSet, FdmInnerValueCalculator, FdmSchemeDesc,
    FdmSnapshotCondition, FdmStepConditionComposite,
};
use super::tridiagonal_operator::StepCondition;

/// Everything a finite-difference solver needs besides the operator
/// (`QuantLib::FdmSolverDesc`).
#[derive(Clone)]
pub struct FdmSolverDesc {
    /// The mesh.
    pub mesher: Arc<dyn FdmMesher>,
    /// Boundary conditions.
    pub bc_set: FdmBoundaryConditionSet,
    /// Step conditions (exercise, dividends, ...) and their stopping times.
    pub condition: Arc<FdmStepConditionComposite>,
    /// Payoff at maturity.
    pub calculator: Arc<dyn FdmInnerValueCalculator>,
    /// Time to maturity.
    pub maturity: Time,
    /// Number of time steps.
    pub time_steps: Size,
    /// Number of implicit damping steps before the scheme's.
    pub damping_steps: Size,
}

impl std::fmt::Debug for FdmSolverDesc {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmSolverDesc")
            .field("maturity", &self.maturity)
            .field("time_steps", &self.time_steps)
            .field("damping_steps", &self.damping_steps)
            .finish_non_exhaustive()
    }
}

/// A rolled-back solution and, for theta, a snapshot slightly after today.
#[derive(Debug, Clone)]
struct Rollback {
    values: Array,
    /// Solution at `theta_time`, unless a stopping time is at `0` (C++ then
    /// returns `Null` from `thetaAt`).
    theta: Option<(Array, Time)>,
}

impl Rollback {
    /// Rolls the averaged payoff back to today, recording a snapshot at
    /// `0.99 · min(1/365, first stopping time or maturity)`.
    fn new(
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        op: Box<dyn FdmLinearOpComposite>,
    ) -> Result<Self> {
        let first_stop = desc
            .condition
            .stopping_times()
            .first()
            .copied()
            .unwrap_or(desc.maturity);
        let theta_time = 0.99 * (1.0 / 365.0_f64).min(first_stop);
        let snapshot = Arc::new(FdmSnapshotCondition::new(theta_time));
        // the snapshot comes after the solver's conditions, as in C++'s
        // `joinConditions`: it sees the solution after early exercise
        let conditions = Arc::new(FdmStepConditionComposite::new(
            &[desc.condition.stopping_times().to_vec(), vec![theta_time]],
            vec![
                Arc::clone(&desc.condition) as Arc<dyn StepCondition>,
                Arc::clone(&snapshot) as Arc<dyn StepCondition>,
            ],
        ));
        let theta_defined = conditions.stopping_times().first() != Some(&0.0);

        let mut values = Array::new(desc.mesher.layout().size());
        desc.mesher.layout().try_for_each_point(|iter| {
            values[iter.index()] = desc.calculator.avg_inner_value(iter, desc.maturity)?;
            Ok(())
        })?;
        FdmBackwardSolver::new(op, desc.bc_set.clone(), Some(conditions), scheme).rollback(
            &mut values,
            desc.maturity,
            0.0,
            desc.time_steps,
            desc.damping_steps,
        )?;
        let theta = if theta_defined {
            Some((snapshot.values()?, theta_time))
        } else {
            None
        };
        Ok(Self { values, theta })
    }
}

/// Grid locations along each direction of `mesher`.
fn axes(mesher: &dyn FdmMesher) -> Vec<Vec<Real>> {
    let layout = mesher.layout();
    (0..layout.dim().len())
        .map(|d| {
            let locations = mesher.locations(d);
            let spacing = layout.spacing()[d];
            (0..layout.dim()[d])
                .map(|i| locations[i * spacing])
                .collect()
        })
        .collect()
}

/// Solver on a 1-D mesh, interpolating with a monotonic natural cubic spline
/// (`QuantLib::Fdm1DimSolver`).
#[derive(Debug, Clone)]
pub struct Fdm1DimSolver {
    x: Vec<Real>,
    interpolation: CubicInterpolation,
    theta: Option<(Array, Time)>,
    theta_interp: OnceLock<CubicInterpolation>,
}

impl Fdm1DimSolver {
    /// Rolls `desc`'s payoff back to today under `op` with `scheme`.
    ///
    /// # Errors
    /// Returns an error if the mesh is not 1-D or the rollback or interpolation fails.
    pub fn new(
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        op: Box<dyn FdmLinearOpComposite>,
    ) -> Result<Self> {
        ql_require!(
            desc.mesher.layout().dim().len() == 1,
            "Fdm1DimSolver requires a 1-D mesher"
        );
        let x = desc.mesher.locations(0).as_slice().to_vec();
        let rollback = Rollback::new(desc, scheme, op)?;
        Ok(Self {
            interpolation: MonotonicCubicNaturalSpline::new(
                x.clone(),
                rollback.values.as_slice().to_vec(),
            )?,
            x,
            theta: rollback.theta,
            theta_interp: OnceLock::new(),
        })
    }

    /// Value at `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn interpolate_at(&self, x: Real) -> Result<Real> {
        self.interpolation.value(x)
    }

    /// Theta at `x`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, x: Real) -> Result<Option<Real>> {
        let Some((values, time)) = &self.theta else {
            return Ok(None);
        };
        let interp = if let Some(cached) = self.theta_interp.get() {
            cached
        } else {
            let built = MonotonicCubicNaturalSpline::new(self.x.clone(), values.as_slice().to_vec())?;
            let _ = self.theta_interp.set(built);
            self.theta_interp
                .get()
                .expect("theta_interp was just initialized")
        };
        let later = interp.value(x)?;
        Ok(Some((later - self.interpolate_at(x)?) / time))
    }

    /// First derivative at `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_x(&self, x: Real) -> Result<Real> {
        self.interpolation.derivative(x)
    }

    /// Second derivative at `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_xx(&self, x: Real) -> Result<Real> {
        self.interpolation.second_derivative(x)
    }
}

/// Bicubic spline through the slice of `values` with `x` varying fastest, then `y`.
fn bicubic(x: &[Real], y: &[Real], values: &[Real]) -> Result<BicubicSpline> {
    let z = Matrix::from_fn(y.len(), x.len(), |j, i| values[i + j * x.len()]);
    BicubicSpline::new(x.to_vec(), y.to_vec(), z)
}

/// Solver on a 2-D mesh, interpolating with a bicubic spline
/// (`QuantLib::Fdm2DimSolver`).
#[derive(Debug, Clone)]
pub struct Fdm2DimSolver {
    x: Vec<Real>,
    y: Vec<Real>,
    interpolation: BicubicSpline,
    theta: Option<(Array, Time)>,
    theta_interp: OnceLock<BicubicSpline>,
}

impl Fdm2DimSolver {
    /// Rolls `desc`'s payoff back to today under `op` with `scheme`.
    ///
    /// # Errors
    /// Returns an error if the mesh is not 2-D or the rollback or interpolation fails.
    pub fn new(
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        op: Box<dyn FdmLinearOpComposite>,
    ) -> Result<Self> {
        ql_require!(
            desc.mesher.layout().dim().len() == 2,
            "Fdm2DimSolver requires a 2-D mesher"
        );
        let mut grid = axes(desc.mesher.as_ref()).into_iter();
        let (x, y) = (
            grid.next().unwrap_or_default(),
            grid.next().unwrap_or_default(),
        );
        let rollback = Rollback::new(desc, scheme, op)?;
        Ok(Self {
            interpolation: bicubic(&x, &y, rollback.values.as_slice())?,
            x,
            y,
            theta: rollback.theta,
            theta_interp: OnceLock::new(),
        })
    }

    /// Value at `(x, y)`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn interpolate_at(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.value(x, y)
    }

    /// Theta at `(x, y)`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, x: Real, y: Real) -> Result<Option<Real>> {
        let Some((values, time)) = &self.theta else {
            return Ok(None);
        };
        let interp = if let Some(cached) = self.theta_interp.get() {
            cached
        } else {
            let built = bicubic(&self.x, &self.y, values.as_slice())?;
            let _ = self.theta_interp.set(built);
            self.theta_interp
                .get()
                .expect("theta_interp was just initialized")
        };
        let later = interp.value(x, y)?;
        Ok(Some((later - self.interpolate_at(x, y)?) / time))
    }

    /// First derivative in `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_x(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.derivative_x(x, y)
    }

    /// First derivative in `y`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_y(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.derivative_y(x, y)
    }

    /// Second derivative in `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_xx(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.second_derivative_x(x, y)
    }

    /// Second derivative in `y`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_yy(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.second_derivative_y(x, y)
    }

    /// Mixed derivative in `x` and `y`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn derivative_xy(&self, x: Real, y: Real) -> Result<Real> {
        self.interpolation.derivative_xy(x, y)
    }
}

/// Solver on a 3-D mesh: a bicubic spline in `(x, y)` on each `z` slice, joined
/// by a monotonic natural cubic spline in `z` (`QuantLib::Fdm3DimSolver`).
#[derive(Debug, Clone)]
pub struct Fdm3DimSolver {
    x: Vec<Real>,
    y: Vec<Real>,
    z: Vec<Real>,
    slices: Vec<BicubicSpline>,
    theta: Option<(Array, Time)>,
    theta_slices: OnceLock<Vec<BicubicSpline>>,
}

impl Fdm3DimSolver {
    /// Rolls `desc`'s payoff back to today under `op` with `scheme`.
    ///
    /// # Errors
    /// Returns an error if the mesh is not 3-D or the rollback or interpolation fails.
    pub fn new(
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        op: Box<dyn FdmLinearOpComposite>,
    ) -> Result<Self> {
        ql_require!(
            desc.mesher.layout().dim().len() == 3,
            "Fdm3DimSolver requires a 3-D mesher"
        );
        let mut grid = axes(desc.mesher.as_ref()).into_iter();
        let (x, y, z) = (
            grid.next().unwrap_or_default(),
            grid.next().unwrap_or_default(),
            grid.next().unwrap_or_default(),
        );
        let rollback = Rollback::new(desc, scheme, op)?;
        let slices = Self::slices(&x, &y, z.len(), &rollback.values)?;
        Ok(Self {
            x,
            y,
            z,
            slices,
            theta: rollback.theta,
            theta_slices: OnceLock::new(),
        })
    }

    fn slices(x: &[Real], y: &[Real], nz: Size, values: &Array) -> Result<Vec<BicubicSpline>> {
        let n = x.len() * y.len();
        (0..nz)
            .map(|i| bicubic(x, y, &values.as_slice()[i * n..(i + 1) * n]))
            .collect()
    }

    fn across_z(&self, slices: &[BicubicSpline], x: Real, y: Real, z: Real) -> Result<Real> {
        let values = slices
            .iter()
            .map(|s| s.value(x, y))
            .collect::<Result<Vec<_>>>()?;
        MonotonicCubicNaturalSpline::new(self.z.clone(), values)?.value(z)
    }

    /// Value at `(x, y, z)`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn interpolate_at(&self, x: Real, y: Real, z: Real) -> Result<Real> {
        self.across_z(&self.slices, x, y, z)
    }

    /// Theta at `(x, y, z)`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, x: Real, y: Real, z: Real) -> Result<Option<Real>> {
        let Some((values, time)) = &self.theta else {
            return Ok(None);
        };
        let later_slices = if let Some(cached) = self.theta_slices.get() {
            cached
        } else {
            let built = Self::slices(&self.x, &self.y, self.z.len(), values)?;
            let _ = self.theta_slices.set(built);
            self.theta_slices
                .get()
                .expect("theta_slices was just initialized")
        };
        let later = self.across_z(later_slices, x, y, z)?;
        Ok(Some((later - self.interpolate_at(x, y, z)?) / time))
    }
}

/// Solver on a mesh of any dimension, interpolating with a multi-dimensional
/// cubic spline (`QuantLib::FdmNdimSolver<N>`; the dimension is the mesher's).
#[derive(Debug)]
pub struct FdmNdimSolver {
    grid: Vec<Vec<Real>>,
    interpolation: MultiCubicSpline,
    theta: Option<(Array, Time)>,
}

impl FdmNdimSolver {
    /// Rolls `desc`'s payoff back to today under `op` with `scheme`.
    ///
    /// # Errors
    /// Returns an error if the rollback or interpolation fails.
    pub fn new(
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        op: Box<dyn FdmLinearOpComposite>,
    ) -> Result<Self> {
        let grid = axes(desc.mesher.as_ref());
        let rollback = Rollback::new(desc, scheme, op)?;
        let interpolation = Self::spline(&grid, desc.mesher.as_ref(), &rollback.values)?;
        Ok(Self {
            grid,
            interpolation,
            theta: rollback.theta,
        })
    }

    fn spline(
        grid: &[Vec<Real>],
        mesher: &dyn FdmMesher,
        values: &Array,
    ) -> Result<MultiCubicSpline> {
        let mut table = DataTable::from_grid(&grid.to_vec())?;
        mesher.layout().for_each_point(|iter| {
            table.set(iter.coordinates(), values[iter.index()]);
        });
        MultiCubicSpline::new(grid.to_vec(), table, vec![false; grid.len()])
    }

    /// Value at the point `x`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn interpolate_at(&self, x: &[Real]) -> Result<Real> {
        self.interpolation.value(x)
    }

    /// Theta at the point `x`; `None` if a stopping time is at `0`.
    ///
    /// `mesher` must be the one the solver was built with.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, mesher: &dyn FdmMesher, x: &[Real]) -> Result<Option<Real>> {
        let Some((values, time)) = &self.theta else {
            return Ok(None);
        };
        let later = Self::spline(&self.grid, mesher, values)?.value(x)?;
        Ok(Some((later - self.interpolate_at(x)?) / time))
    }
}
