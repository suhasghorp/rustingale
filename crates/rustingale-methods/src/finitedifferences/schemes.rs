//! Multi-dimensional ADI/ODE finite-difference time-stepping schemes, boundary
//! conditions, step conditions, and backward solvers.
//!
//! Mirrors `douglasscheme.{hpp,cpp}`, `craigsneydscheme.{hpp,cpp}`,
//! `modifiedcraigsneydscheme.{hpp,cpp}`, `hundsdorferscheme.{hpp,cpp}`,
//! `impliciteulerscheme.{hpp,cpp}`, `expliciteulerscheme.{hpp,cpp}`,
//! `cranknicolsonscheme.{hpp,cpp}`, `methodoflinesscheme.{hpp,cpp}`,
//! `trbdf2scheme.hpp`, `fdmbackwardsolver.{hpp,cpp}`, `fdmdirichletboundary.{hpp,cpp}`,
//! `fdmstepconditioncomposite.{hpp,cpp}`, and `fdminnervaluecalculator.{hpp,cpp}`.

use crate::finitedifferences::meshers::{FdmLinearOpIterator, FdmLinearOpLayout, FdmMesher};
use crate::finitedifferences::operators::FdmLinearOpComposite;
use crate::finitedifferences::tridiagonal_operator::{FiniteDifferenceModel, StepCondition};
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::integrals::{Integrator, SimpsonIntegral};
use rustingale_math::matrix_utilities::{BiCGStab, GMRES};
use rustingale_math::ode::AdaptiveRungeKutta;
use std::f64::consts::SQRT_2;
use std::sync::Arc;

/// Boundary side for multi-dimensional FDM boundaries (`QuantLib::FdmDirichletBoundary::Side`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FdmBoundarySide {
    /// No boundary side.
    None,
    /// Lower spatial boundary along the chosen direction.
    Lower,
    /// Upper spatial boundary along the chosen direction.
    Upper,
}

/// Abstract spatial boundary condition acting on an [`FdmLinearOpComposite`].
pub trait FdmBoundaryCondition: Send + Sync {
    /// Adjusts operator `op` before applying $L u$.
    fn apply_before_applying(&self, op: &mut dyn FdmLinearOpComposite) -> Result<()>;

    /// Adjusts vector `x` after applying $L u$.
    fn apply_after_applying(&self, x: &mut Array) -> Result<()>;

    /// Adjusts operator `op` and `rhs` before solving $(I - s L) u = \text{rhs}$.
    fn apply_before_solving(
        &self,
        op: &mut dyn FdmLinearOpComposite,
        rhs: &mut Array,
    ) -> Result<()>;

    /// Adjusts vector `rhs` after solving $(I - s L) u = \text{rhs}$.
    fn apply_after_solving(&self, rhs: &mut Array) -> Result<()>;

    /// Updates the boundary to time `t`, before the step's adjustments
    /// (C++'s schemes call it after setting the operator's time). Only
    /// time-dependent boundaries need it; they keep their state behind
    /// `&self`, since the schemes share the conditions.
    fn set_time(&self, _t: Time) {}

    /// The solution at `x` along the boundary's direction if that is beyond
    /// the boundary, `None` if it is not. The operators with an integral
    /// over jumps need it.
    ///
    /// # Errors
    /// Returns an error for a boundary that does not say what lies beyond
    /// it, which is the default.
    fn value_beyond(&self, _x: Real) -> Result<Option<Real>> {
        Err(rustingale_core::QlError::InvalidOperation(
            "the boundary condition has no value beyond the boundary".to_string(),
        ))
    }
}

/// Collection of multi-dimensional boundary conditions.
#[derive(Default, Clone)]
pub struct FdmBoundaryConditionSet {
    conditions: Vec<Arc<dyn FdmBoundaryCondition>>,
}

impl std::fmt::Debug for FdmBoundaryConditionSet {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmBoundaryConditionSet")
            .field("len", &self.conditions.len())
            .finish_non_exhaustive()
    }
}

impl FdmBoundaryConditionSet {
    /// Creates an empty boundary condition set.
    pub fn new(conditions: Vec<Arc<dyn FdmBoundaryCondition>>) -> Self {
        Self { conditions }
    }

    /// Invokes [`FdmBoundaryCondition::apply_before_applying`] on every condition.
    pub fn apply_before_applying(&self, op: &mut dyn FdmLinearOpComposite) -> Result<()> {
        for bc in &self.conditions {
            bc.apply_before_applying(op)?;
        }
        Ok(())
    }

    /// Invokes [`FdmBoundaryCondition::apply_after_applying`] on every condition.
    pub fn apply_after_applying(&self, x: &mut Array) -> Result<()> {
        for bc in &self.conditions {
            bc.apply_after_applying(x)?;
        }
        Ok(())
    }

    /// Invokes [`FdmBoundaryCondition::apply_before_solving`] on every condition.
    pub fn apply_before_solving(
        &self,
        op: &mut dyn FdmLinearOpComposite,
        rhs: &mut Array,
    ) -> Result<()> {
        for bc in &self.conditions {
            bc.apply_before_solving(op, rhs)?;
        }
        Ok(())
    }

    /// [`FdmBoundaryCondition::value_beyond`] of the last condition `x` is
    /// beyond; `None` if there is none.
    ///
    /// # Errors
    /// Returns an error if a condition has no value beyond its boundary.
    pub fn value_beyond(&self, x: Real) -> Result<Option<Real>> {
        let mut value = None;
        for bc in &self.conditions {
            value = bc.value_beyond(x)?.or(value);
        }
        Ok(value)
    }

    /// Invokes [`FdmBoundaryCondition::set_time`] on every condition.
    pub fn set_time(&self, t: Time) {
        for bc in &self.conditions {
            bc.set_time(t);
        }
    }

    /// Invokes [`FdmBoundaryCondition::apply_after_solving`] on every condition.
    pub fn apply_after_solving(&self, rhs: &mut Array) -> Result<()> {
        for bc in &self.conditions {
            bc.apply_after_solving(rhs)?;
        }
        Ok(())
    }
}

/// Computes grid indices lying on a lower or upper boundary face (`QuantLib::FdmIndicesOnBoundary`).
pub fn indices_on_boundary(
    layout: &FdmLinearOpLayout,
    direction: Size,
    side: FdmBoundarySide,
) -> Result<Vec<Size>> {
    ql_require!(
        direction < layout.dim().len(),
        "direction {direction} out of bounds"
    );
    let dim_dir = layout.dim()[direction];
    let mut indices = Vec::new();
    layout.for_each_point(|iter| {
        let co = iter.coordinates()[direction];
        let hit = match side {
            FdmBoundarySide::Lower => co == 0,
            FdmBoundarySide::Upper => co == dim_dir - 1,
            _ => false,
        };
        if hit {
            indices.push(iter.index());
        }
    });
    Ok(indices)
}

/// Fixed-value Dirichlet boundary condition (`QuantLib::FdmDirichletBoundary`).
#[derive(Debug, Clone)]
pub struct FdmDirichletBoundary {
    side: FdmBoundarySide,
    value_on_boundary: Real,
    indices: Vec<Size>,
    x_extreme: Real,
}

impl FdmDirichletBoundary {
    /// Creates a Dirichlet boundary condition setting `value_on_boundary` along `direction`/`side`.
    pub fn new(
        mesher: &dyn FdmMesher,
        value_on_boundary: Real,
        direction: Size,
        side: FdmBoundarySide,
    ) -> Result<Self> {
        let layout = mesher.layout();
        let indices = indices_on_boundary(layout, direction, side)?;
        let locs = mesher.locations(direction);
        let x_extreme = match side {
            FdmBoundarySide::Lower => locs[0],
            FdmBoundarySide::Upper => {
                let last_coord = layout.dim()[direction] - 1;
                locs[layout.spacing()[direction] * last_coord]
            }
            _ => {
                return Err(rustingale_core::QlError::InvalidArgument(
                    "FdmDirichletBoundary requires Lower or Upper side".to_string(),
                ));
            }
        };
        Ok(Self {
            side,
            value_on_boundary,
            indices,
            x_extreme,
        })
    }
}

impl FdmBoundaryCondition for FdmDirichletBoundary {
    fn apply_before_applying(&self, _op: &mut dyn FdmLinearOpComposite) -> Result<()> {
        Ok(())
    }

    fn apply_after_applying(&self, x: &mut Array) -> Result<()> {
        for &idx in &self.indices {
            x[idx] = self.value_on_boundary;
        }
        Ok(())
    }

    fn apply_before_solving(
        &self,
        _op: &mut dyn FdmLinearOpComposite,
        _rhs: &mut Array,
    ) -> Result<()> {
        Ok(())
    }

    fn apply_after_solving(&self, rhs: &mut Array) -> Result<()> {
        self.apply_after_applying(rhs)
    }

    fn value_beyond(&self, x: Real) -> Result<Option<Real>> {
        let outside = (self.side == FdmBoundarySide::Lower && x < self.x_extreme)
            || (self.side == FdmBoundarySide::Upper && x > self.x_extreme);
        Ok(outside.then_some(self.value_on_boundary))
    }
}

/// Dirichlet boundary whose value depends on time
/// (`QuantLib::FdmTimeDepDirichletBoundary`, its scalar form).
///
/// The schemes set the time before each step's adjustments; the value is
/// then `value_on_boundary(t)` on every node of the boundary. Before the
/// first [`FdmBoundaryCondition::set_time`] it is NaN (C++ leaves it
/// uninitialized).
pub struct FdmTimeDepDirichletBoundary {
    indices: Vec<Size>,
    value_on_boundary: Box<dyn Fn(Time) -> Real + Send + Sync>,
    /// The current value's bits: the schemes share the boundary.
    value: std::sync::atomic::AtomicU64,
}

impl std::fmt::Debug for FdmTimeDepDirichletBoundary {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmTimeDepDirichletBoundary")
            .field("indices", &self.indices)
            .field("value", &self.value())
            .finish_non_exhaustive()
    }
}

impl FdmTimeDepDirichletBoundary {
    /// Boundary on `mesher`'s `side` along `direction`, worth
    /// `value_on_boundary(t)` at time `t`.
    ///
    /// # Errors
    /// Returns an error if `direction` is out of the mesher's bounds.
    pub fn new(
        mesher: &dyn FdmMesher,
        value_on_boundary: impl Fn(Time) -> Real + Send + Sync + 'static,
        direction: Size,
        side: FdmBoundarySide,
    ) -> Result<Self> {
        Ok(Self {
            indices: indices_on_boundary(mesher.layout(), direction, side)?,
            value_on_boundary: Box::new(value_on_boundary),
            value: std::sync::atomic::AtomicU64::new(Real::NAN.to_bits()),
        })
    }

    /// The value set by the last [`FdmBoundaryCondition::set_time`].
    pub fn value(&self) -> Real {
        Real::from_bits(self.value.load(std::sync::atomic::Ordering::Relaxed))
    }
}

impl FdmBoundaryCondition for FdmTimeDepDirichletBoundary {
    fn apply_before_applying(&self, _op: &mut dyn FdmLinearOpComposite) -> Result<()> {
        Ok(())
    }

    fn apply_after_applying(&self, x: &mut Array) -> Result<()> {
        let value = self.value();
        for &idx in &self.indices {
            x[idx] = value;
        }
        Ok(())
    }

    fn apply_before_solving(
        &self,
        _op: &mut dyn FdmLinearOpComposite,
        _rhs: &mut Array,
    ) -> Result<()> {
        Ok(())
    }

    fn apply_after_solving(&self, rhs: &mut Array) -> Result<()> {
        self.apply_after_applying(rhs)
    }

    fn set_time(&self, t: Time) {
        self.value.store(
            (self.value_on_boundary)(t).to_bits(),
            std::sync::atomic::Ordering::Relaxed,
        );
    }
}

/// Evaluates intrinsic/inner exercise values on a mesher node (`QuantLib::FdmInnerValueCalculator`).
pub trait FdmInnerValueCalculator: Send + Sync {
    /// Intrinsic value at grid coordinate `iter` and time `t`.
    ///
    /// # Errors
    /// Returns an error if the market data the value depends on cannot be evaluated.
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real>;

    /// Average inner value over `[iter - 0.5, iter + 0.5]` at time `t`.
    ///
    /// # Errors
    /// As [`Self::inner_value`].
    fn avg_inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        self.inner_value(iter, t)
    }
}

/// The zero payoff, for instruments whose step conditions pay everything
/// (`QuantLib::FdmZeroInnerValue`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FdmZeroInnerValue;

impl FdmInnerValueCalculator for FdmZeroInnerValue {
    fn inner_value(&self, _iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        Ok(0.0)
    }
}

/// Inner-value calculator evaluating `payoff(grid_mapping(x[direction]))`
/// (`QuantLib::FdmCellAveragingInnerValue`).
///
/// Its average inner value is the payoff averaged over each grid cell, which
/// smooths payoff discontinuities such as digitals. The averages depend only
/// on the mesher and payoff, so they are computed once here (C++ caches them
/// on first use).
pub struct FdmCellAveragingInnerValue {
    payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
    mesher: Arc<dyn FdmMesher>,
    direction: Size,
    grid_mapping: fn(Real) -> Real,
    /// Average inner value of each cell along `direction`.
    avg_inner_values: Vec<Real>,
}

impl std::fmt::Debug for FdmCellAveragingInnerValue {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmCellAveragingInnerValue")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmCellAveragingInnerValue {
    /// Calculator of `payoff` on the grid's own coordinate along `direction`.
    pub fn new(
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
    ) -> Self {
        Self::with_mapping(payoff, mesher, direction, |x| x)
    }

    /// Calculator of `payoff` on `grid_mapping` of the coordinate along
    /// `direction`.
    ///
    /// # Errors
    /// Returns an error if `direction` is out of bounds for `mesher.layout()`.
    pub fn try_with_mapping(
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
        grid_mapping: fn(Real) -> Real,
    ) -> Result<Self> {
        let layout_dim = mesher.layout().dim();
        ql_require!(
            direction < layout_dim.len(),
            "direction {direction} out of range for dimension {}",
            layout_dim.len()
        );
        let dim = layout_dim[direction];
        let mut calculator = Self {
            payoff,
            mesher,
            direction,
            grid_mapping,
            avg_inner_values: Vec::new(),
        };
        let mut values = vec![None; dim];
        calculator.mesher.layout().for_each_point(|iter| {
            let xn = iter.coordinates()[direction];
            if values[xn].is_none() {
                values[xn] = Some(calculator.avg_inner_value_calc(iter));
            }
        });
        calculator.avg_inner_values = values.into_iter().map(|v| v.unwrap_or(0.0)).collect();
        Ok(calculator)
    }

    /// Calculator of `payoff` on `grid_mapping` of the coordinate along
    /// `direction`.
    pub fn with_mapping(
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
        grid_mapping: fn(Real) -> Real,
    ) -> Self {
        Self::try_with_mapping(payoff, mesher, direction, grid_mapping)
            .expect("valid mesher direction in FdmCellAveragingInnerValue::with_mapping")
    }

    /// The payoff on the mapped coordinate `x`.
    fn mapped_payoff(&self, x: Real) -> Real {
        (self.payoff)((self.grid_mapping)(x))
    }

    /// Payoff at the grid point `iter`.
    fn payoff_at(&self, iter: &FdmLinearOpIterator) -> Real {
        self.mapped_payoff(self.mesher.location(iter, self.direction))
    }

    /// Simpson average of the payoff over the cell around `iter`; the plain inner
    /// value on the boundaries or when the integration fails
    /// (`FdmCellAveragingInnerValue::avgInnerValueCalc`).
    fn avg_inner_value_calc(&self, iter: &FdmLinearOpIterator) -> Real {
        let inner = self.payoff_at(iter);
        // the boundaries lack one of the distances: C++ tests the coordinate
        let (Some(dminus), Some(dplus)) = (
            self.mesher.dminus(iter, self.direction),
            self.mesher.dplus(iter, self.direction),
        ) else {
            return inner;
        };
        let loc = self.mesher.location(iter, self.direction);
        let (a, b) = (loc - dminus / 2.0, loc + dplus / 2.0);
        let f = |x: Real| self.mapped_payoff(x);
        let acc = if f(a) != 0.0 || f(b) != 0.0 {
            (f(a) + f(b)) * 5e-5
        } else {
            1e-4
        };
        SimpsonIntegral::new(acc, 8)
            .and_then(|simpson| simpson.integrate(&f, a, b))
            .map_or(inner, |integral| integral / (b - a))
    }
}

impl FdmInnerValueCalculator for FdmCellAveragingInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        Ok(self.payoff_at(iter))
    }

    fn avg_inner_value(&self, iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        Ok(self.avg_inner_values[iter.coordinates()[self.direction]])
    }
}

/// Inner-value calculator evaluating `payoff(exp(x[direction]))` on a log-spot
/// grid (`QuantLib::FdmLogInnerValue`): an [`FdmCellAveragingInnerValue`]
/// mapping the grid by `exp`.
#[derive(Debug)]
pub struct FdmLogInnerValue(FdmCellAveragingInnerValue);

impl FdmLogInnerValue {
    /// Creates a log-spot inner-value calculator along `direction`.
    pub fn new(
        payoff: Arc<dyn Fn(Real) -> Real + Send + Sync>,
        mesher: Arc<dyn FdmMesher>,
        direction: Size,
    ) -> Self {
        Self(FdmCellAveragingInnerValue::with_mapping(
            payoff,
            mesher,
            direction,
            Real::exp,
        ))
    }
}

impl FdmInnerValueCalculator for FdmLogInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        self.0.inner_value(iter, t)
    }

    fn avg_inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        self.0.avg_inner_value(iter, t)
    }
}

/// American early-exercise FDM step condition (`QuantLib::FdmAmericanStepCondition`).
pub struct FdmAmericanStepCondition {
    mesher: Arc<dyn FdmMesher>,
    calculator: Arc<dyn FdmInnerValueCalculator>,
    exercise_start: Time,
}

impl std::fmt::Debug for FdmAmericanStepCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmAmericanStepCondition")
            .field("exercise_start", &self.exercise_start)
            .finish_non_exhaustive()
    }
}

impl FdmAmericanStepCondition {
    /// Creates an American early-exercise step condition active for `t >= exercise_start`.
    pub fn new(
        mesher: Arc<dyn FdmMesher>,
        calculator: Arc<dyn FdmInnerValueCalculator>,
        exercise_start: Time,
    ) -> Self {
        Self {
            mesher,
            calculator,
            exercise_start,
        }
    }
}

impl StepCondition for FdmAmericanStepCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(
            a.len() == self.mesher.layout().size(),
            "inconsistent array length ({}) vs layout size ({})",
            a.len(),
            self.mesher.layout().size()
        );
        if t < self.exercise_start - 1e-12 {
            return Ok(());
        }
        self.mesher.layout().try_for_each_point(|iter| {
            let idx = iter.index();
            let inner = self.calculator.inner_value(iter, t)?;
            if inner > a[idx] {
                a[idx] = inner;
            }
            Ok(())
        })
    }
}

/// Bermudan early-exercise FDM step condition (`QuantLib::FdmBermudanStepCondition`):
/// at each exercise time the solution is floored at the inner value.
pub struct FdmBermudanStepCondition {
    mesher: Arc<dyn FdmMesher>,
    calculator: Arc<dyn FdmInnerValueCalculator>,
    exercise_times: Vec<Time>,
}

impl std::fmt::Debug for FdmBermudanStepCondition {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmBermudanStepCondition")
            .field("exercise_times", &self.exercise_times)
            .finish_non_exhaustive()
    }
}

impl FdmBermudanStepCondition {
    /// Condition exercising at `exercise_times`.
    pub const fn new(
        exercise_times: Vec<Time>,
        mesher: Arc<dyn FdmMesher>,
        calculator: Arc<dyn FdmInnerValueCalculator>,
    ) -> Self {
        Self {
            mesher,
            calculator,
            exercise_times,
        }
    }

    /// The exercise times; they must be stopping times of the rollback.
    pub fn exercise_times(&self) -> &[Time] {
        &self.exercise_times
    }
}

impl StepCondition for FdmBermudanStepCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        // C++ matches the time exactly; stopping times are merged with `close`,
        // so a tolerance is used here.
        if !self.exercise_times.iter().any(|&e| (e - t).abs() < 1e-12) {
            return Ok(());
        }
        ql_require!(
            self.mesher.layout().size() == a.len(),
            "inconsistent array dimensions"
        );
        self.mesher.layout().try_for_each_point(|iter| {
            let idx = iter.index();
            let inner = self.calculator.inner_value(iter, t)?;
            if inner > a[idx] {
                a[idx] = inner;
            }
            Ok(())
        })?;
        Ok(())
    }
}

/// Snapshot step condition capturing solution state at a given time (`QuantLib::FdmSnapshotCondition`).
#[derive(Debug)]
pub struct FdmSnapshotCondition {
    t: Time,
    values: std::sync::RwLock<Array>,
}

impl FdmSnapshotCondition {
    /// Creates a snapshot step condition firing at time `t`.
    pub fn new(t: Time) -> Self {
        Self {
            t,
            values: std::sync::RwLock::new(Array::new(0)),
        }
    }

    /// Trigger time.
    pub const fn time(&self) -> Time {
        self.t
    }

    /// Captured solution values.
    pub fn values(&self) -> Result<Array> {
        self.values.read().map(|g| g.clone()).map_err(|_| {
            rustingale_core::QlError::InvalidOperation("snapshot lock poisoned".to_string())
        })
    }
}

impl StepCondition for FdmSnapshotCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        if (t - self.t).abs() < 1e-12 {
            let mut guard = self.values.write().map_err(|_| {
                rustingale_core::QlError::InvalidOperation("snapshot lock poisoned".to_string())
            })?;
            *guard = a.clone();
        }
        Ok(())
    }
}

/// Composite step condition combining multiple conditions and stopping times
/// (`QuantLib::FdmStepConditionComposite`).
#[derive(Default)]
pub struct FdmStepConditionComposite {
    stopping_times: Vec<Time>,
    conditions: Vec<Arc<dyn StepCondition>>,
}

impl std::fmt::Debug for FdmStepConditionComposite {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmStepConditionComposite")
            .field("stopping_times", &self.stopping_times)
            .field("conditions_count", &self.conditions.len())
            .finish_non_exhaustive()
    }
}

impl FdmStepConditionComposite {
    /// Creates a composite step condition from groups of stopping times and conditions.
    pub fn new(
        stopping_times_groups: &[Vec<Time>],
        conditions: Vec<Arc<dyn StepCondition>>,
    ) -> Self {
        Self::from_slices(stopping_times_groups, conditions)
    }

    /// Creates a composite step condition from any slice-like groups of stopping times.
    pub fn from_slices<S: AsRef<[Time]>>(
        stopping_times_groups: &[S],
        conditions: Vec<Arc<dyn StepCondition>>,
    ) -> Self {
        let total: Size = stopping_times_groups.iter().map(|g| g.as_ref().len()).sum();
        let mut stopping_times = Vec::with_capacity(total);
        for grp in stopping_times_groups {
            stopping_times.extend_from_slice(grp.as_ref());
        }
        stopping_times.sort_by(f64::total_cmp);
        stopping_times.dedup_by(|a, b| rustingale_core::close(*a, *b));
        Self {
            stopping_times,
            conditions,
        }
    }

    /// Deduplicated sorted stopping times.
    pub fn stopping_times(&self) -> &[Time] {
        &self.stopping_times
    }

    /// Component conditions.
    pub fn conditions(&self) -> &[Arc<dyn StepCondition>] {
        &self.conditions
    }
}

impl StepCondition for FdmStepConditionComposite {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        for cond in &self.conditions {
            cond.apply_to(a, t)?;
        }
        Ok(())
    }
}

/// Iterative linear-system solver choice for implicit/TR-BDF2 schemes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum ImplicitSolverType {
    /// Biconjugate Gradient Stabilized (`BiCGStab`).
    BiCGStab,
    /// Generalized Minimal Residual (`GMRES`).
    Gmres,
}

/// Multi-dimensional finite-difference scheme identifier (`QuantLib::FdmSchemeDesc::FdmSchemeType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum FdmSchemeType {
    /// Hundsdorfer–Verwer ADI splitting.
    Hundsdorfer,
    /// Douglas–Rachford ADI splitting.
    Douglas,
    /// Craig–Sneyd ADI splitting.
    CraigSneyd,
    /// Modified Craig–Sneyd ADI splitting.
    ModifiedCraigSneyd,
    /// Fully implicit Euler scheme.
    ImplicitEuler,
    /// Forward explicit Euler scheme.
    ExplicitEuler,
    /// Method of Lines via adaptive Runge–Kutta ODE solver.
    MethodOfLines,
    /// Crank–Nicolson $\theta$-scheme.
    CrankNicolson,
    /// Trapezoidal BDF2 composite scheme.
    TrBDF2,
}

/// Finite-difference scheme configuration descriptor (`QuantLib::FdmSchemeDesc`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdmSchemeDesc {
    /// Scheme family.
    pub scheme_type: FdmSchemeType,
    /// Primary parameter ($\theta$, or ODE relative tolerance for `MethodOfLines`, or $\alpha$ for `TrBDF2`).
    pub theta: Real,
    /// Secondary parameter ($\mu$, or initial step size / solver tolerance).
    pub mu: Real,
}

impl FdmSchemeDesc {
    /// Creates a custom scheme descriptor.
    pub const fn new(scheme_type: FdmSchemeType, theta: Real, mu: Real) -> Self {
        Self {
            scheme_type,
            theta,
            mu,
        }
    }

    /// Douglas ADI scheme ($\theta = 0.5$).
    pub const fn douglas() -> Self {
        Self::new(FdmSchemeType::Douglas, 0.5, 0.0)
    }

    /// Crank–Nicolson scheme ($\theta = 0.5$).
    pub const fn crank_nicolson() -> Self {
        Self::new(FdmSchemeType::CrankNicolson, 0.5, 0.0)
    }

    /// Craig–Sneyd ADI scheme ($\theta = 0.5, \mu = 0.5$).
    pub const fn craig_sneyd() -> Self {
        Self::new(FdmSchemeType::CraigSneyd, 0.5, 0.5)
    }

    /// Modified Craig–Sneyd ADI scheme ($\theta = 1/3, \mu = 1/3$).
    pub const fn modified_craig_sneyd() -> Self {
        Self::new(FdmSchemeType::ModifiedCraigSneyd, 1.0 / 3.0, 1.0 / 3.0)
    }

    /// Hundsdorfer ADI scheme ($\theta = 0.5 + \sqrt{3}/6, \mu = 0.5$).
    pub fn hundsdorfer() -> Self {
        Self::new(FdmSchemeType::Hundsdorfer, 0.5 + 3.0_f64.sqrt() / 6.0, 0.5)
    }

    /// Modified Hundsdorfer ADI scheme ($\theta = 1 - \sqrt{2}/2, \mu = 0.5$).
    pub const fn modified_hundsdorfer() -> Self {
        Self::new(FdmSchemeType::Hundsdorfer, 1.0 - SQRT_2 / 2.0, 0.5)
    }

    /// Explicit Euler scheme.
    pub const fn explicit_euler() -> Self {
        Self::new(FdmSchemeType::ExplicitEuler, 0.0, 0.0)
    }

    /// Implicit Euler scheme.
    pub const fn implicit_euler() -> Self {
        Self::new(FdmSchemeType::ImplicitEuler, 0.0, 0.0)
    }

    /// Method of Lines adaptive Runge–Kutta ODE solver.
    pub const fn method_of_lines(eps: Real, rel_init_step_size: Real) -> Self {
        Self::new(FdmSchemeType::MethodOfLines, eps, rel_init_step_size)
    }

    /// TR-BDF2 scheme ($\alpha = 2 - \sqrt{2}$).
    pub const fn tr_bdf2() -> Self {
        Self::new(FdmSchemeType::TrBDF2, 2.0 - SQRT_2, 1e-8)
    }
}

fn solve_iterative_step(
    op: &dyn FdmLinearOpComposite,
    rhs: &Array,
    beta: Real,
    rel_tol: Real,
    solver_type: ImplicitSolverType,
) -> Result<(Array, Size)> {
    let closure_err = std::sync::Mutex::new(None::<rustingale_core::QlError>);
    let apply_f = |x: &Array| -> Array {
        match op.apply(x) {
            Ok(lx) => {
                let mut res = Array::new(x.len());
                for k in 0..x.len() {
                    res[k] = x[k] - beta * lx[k];
                }
                res
            }
            Err(err) => {
                if let Ok(mut slot) = closure_err.lock()
                    && slot.is_none()
                {
                    *slot = Some(err);
                }
                Array::new(x.len())
            }
        }
    };
    let precond = |x: &Array| -> Array {
        match op.preconditioner(x, -beta) {
            Ok(px) => px,
            Err(err) => {
                if let Ok(mut slot) = closure_err.lock()
                    && slot.is_none()
                {
                    *slot = Some(err);
                }
                x.clone()
            }
        }
    };
    let out = match solver_type {
        ImplicitSolverType::BiCGStab => {
            let max_iter = rhs.len().max(10);
            let res = BiCGStab::with_preconditioner(apply_f, max_iter, rel_tol, precond)
                .solve(rhs, Some(rhs))?;
            (res.x, res.iterations)
        }
        ImplicitSolverType::Gmres => {
            let max_iter = (rhs.len() / 10).max(10);
            let res = GMRES::with_preconditioner(apply_f, max_iter, rel_tol, precond)?
                .solve(rhs, Some(rhs))?;
            let iters = res.errors.len();
            (res.x, iters)
        }
    };
    if let Ok(mut slot) = closure_err.lock()
        && let Some(err) = slot.take()
    {
        return Err(err);
    }
    Ok(out)
}

/// Thread-safe shared handle wrapping an [`FdmLinearOpComposite`] operator for FDM schemes.
#[derive(Clone)]
pub struct FdmLinearOpHandle(Arc<std::sync::RwLock<Box<dyn FdmLinearOpComposite>>>);

impl std::fmt::Debug for FdmLinearOpHandle {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmLinearOpHandle").finish_non_exhaustive()
    }
}

impl FdmLinearOpHandle {
    /// Wraps a concrete [`FdmLinearOpComposite`] operator.
    pub fn new(op: impl FdmLinearOpComposite + 'static) -> Self {
        Self(Arc::new(std::sync::RwLock::new(Box::new(op))))
    }

    /// Wraps a boxed trait-object [`FdmLinearOpComposite`].
    pub fn from_boxed(op: Box<dyn FdmLinearOpComposite>) -> Self {
        Self(Arc::new(std::sync::RwLock::new(op)))
    }

    /// Acquires write access to the wrapped operator.
    fn write(&self) -> Result<std::sync::RwLockWriteGuard<'_, Box<dyn FdmLinearOpComposite>>> {
        self.0.write().map_err(|_| {
            rustingale_core::QlError::InvalidOperation("operator lock poisoned".to_string())
        })
    }
}

impl From<Arc<std::sync::RwLock<Box<dyn FdmLinearOpComposite>>>> for FdmLinearOpHandle {
    fn from(inner: Arc<std::sync::RwLock<Box<dyn FdmLinearOpComposite>>>) -> Self {
        Self(inner)
    }
}

impl From<Box<dyn FdmLinearOpComposite>> for FdmLinearOpHandle {
    fn from(op: Box<dyn FdmLinearOpComposite>) -> Self {
        Self::from_boxed(op)
    }
}

/// Multi-dimensional FDM evolver trait.
pub trait FdmScheme: Send + Sync {
    /// Sets time step $\Delta t$.
    fn set_step(&mut self, dt: Time);

    /// Advances solution `a` backwards from `t` by $\Delta t$.
    fn step(&mut self, a: &mut Array, t: Time) -> Result<()>;
}

/// Reusable scratch buffers for multi-stage ADI schemes.
#[derive(Default)]
struct AdiWorkspace {
    y: Array,
    y0: Array,
    yt: Array,
    rhs: Array,
    tmp: Array,
    tmp2: Array,
    thomas_temp: Vec<Real>,
}

impl AdiWorkspace {
    fn ensure_len(&mut self, n: Size) {
        if self.y.len() != n {
            self.y = Array::new(n);
            self.y0 = Array::new(n);
            self.yt = Array::new(n);
            self.rhs = Array::new(n);
            self.tmp = Array::new(n);
            self.tmp2 = Array::new(n);
            self.thomas_temp.resize(n, 0.0);
        }
    }
}

#[inline]
fn add_scaled_into(base: &[Real], scale: Real, delta: &[Real], out: &mut [Real]) {
    let n = out.len();
    let base = &base[..n];
    let delta = &delta[..n];
    for k in 0..n {
        out[k] = base[k] + scale * delta[k];
    }
}

#[inline]
fn sub_into(lhs: &[Real], rhs: &[Real], out: &mut [Real]) {
    let n = out.len();
    let lhs = &lhs[..n];
    let rhs = &rhs[..n];
    for k in 0..n {
        out[k] = lhs[k] - rhs[k];
    }
}

/// Douglas ADI splitting scheme (`QuantLib::DouglasScheme`).
pub struct DouglasScheme {
    dt: Time,
    theta: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    ws: AdiWorkspace,
}

impl std::fmt::Debug for DouglasScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DouglasScheme")
            .field("dt", &self.dt)
            .field("theta", &self.theta)
            .finish_non_exhaustive()
    }
}

impl DouglasScheme {
    /// Creates a Douglas ADI evolver.
    pub fn new(
        theta: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
    ) -> Self {
        Self {
            dt: 0.0,
            theta,
            map: map.into(),
            bc_set,
            ws: AdiWorkspace::default(),
        }
    }
}

impl FdmScheme for DouglasScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let n = a.len();
        self.ws.ensure_len(n);
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_applying(map.as_mut())?;
        map.apply_into(a, self.ws.tmp.as_mut_slice())?;
        add_scaled_into(
            a.as_slice(),
            self.dt,
            self.ws.tmp.as_slice(),
            self.ws.y.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.y)?;
        let n_dirs = map.size();
        let factor = self.theta * self.dt;
        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.y.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.y.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }
        self.bc_set.apply_after_solving(&mut self.ws.y)?;
        std::mem::swap(a, &mut self.ws.y);
        Ok(())
    }
}

/// Craig–Sneyd ADI splitting scheme (`QuantLib::CraigSneydScheme`).
pub struct CraigSneydScheme {
    dt: Time,
    theta: Real,
    mu: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    ws: AdiWorkspace,
}

impl std::fmt::Debug for CraigSneydScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CraigSneydScheme")
            .field("dt", &self.dt)
            .field("theta", &self.theta)
            .field("mu", &self.mu)
            .finish_non_exhaustive()
    }
}

impl CraigSneydScheme {
    /// Creates a Craig–Sneyd ADI evolver.
    pub fn new(
        theta: Real,
        mu: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
    ) -> Self {
        Self {
            dt: 0.0,
            theta,
            mu,
            map: map.into(),
            bc_set,
            ws: AdiWorkspace::default(),
        }
    }
}

impl FdmScheme for CraigSneydScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let n = a.len();
        self.ws.ensure_len(n);
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_applying(map.as_mut())?;
        map.apply_into(a, self.ws.tmp.as_mut_slice())?;
        add_scaled_into(
            a.as_slice(),
            self.dt,
            self.ws.tmp.as_slice(),
            self.ws.y.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.y)?;
        self.ws
            .y0
            .as_mut_slice()
            .copy_from_slice(self.ws.y.as_slice());

        let n_dirs = map.size();
        let factor = self.theta * self.dt;
        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.y.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.y.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }

        self.bc_set.apply_before_applying(map.as_mut())?;
        sub_into(
            self.ws.y.as_slice(),
            a.as_slice(),
            self.ws.rhs.as_mut_slice(),
        );
        map.apply_mixed_into(&self.ws.rhs, self.ws.tmp.as_mut_slice())?;
        let mu_dt = self.mu * self.dt;
        add_scaled_into(
            self.ws.y0.as_slice(),
            mu_dt,
            self.ws.tmp.as_slice(),
            self.ws.yt.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.yt)?;

        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.yt.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.yt.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }
        self.bc_set.apply_after_solving(&mut self.ws.yt)?;
        std::mem::swap(a, &mut self.ws.yt);
        Ok(())
    }
}

/// Modified Craig–Sneyd ADI splitting scheme (`QuantLib::ModifiedCraigSneydScheme`).
pub struct ModifiedCraigSneydScheme {
    dt: Time,
    theta: Real,
    mu: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    ws: AdiWorkspace,
}

impl std::fmt::Debug for ModifiedCraigSneydScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ModifiedCraigSneydScheme")
            .field("dt", &self.dt)
            .field("theta", &self.theta)
            .field("mu", &self.mu)
            .finish_non_exhaustive()
    }
}

impl ModifiedCraigSneydScheme {
    /// Creates a Modified Craig–Sneyd ADI evolver.
    pub fn new(
        theta: Real,
        mu: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
    ) -> Self {
        Self {
            dt: 0.0,
            theta,
            mu,
            map: map.into(),
            bc_set,
            ws: AdiWorkspace::default(),
        }
    }
}

impl FdmScheme for ModifiedCraigSneydScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let n = a.len();
        self.ws.ensure_len(n);
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_applying(map.as_mut())?;
        map.apply_into(a, self.ws.tmp.as_mut_slice())?;
        add_scaled_into(
            a.as_slice(),
            self.dt,
            self.ws.tmp.as_slice(),
            self.ws.y.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.y)?;
        self.ws
            .y0
            .as_mut_slice()
            .copy_from_slice(self.ws.y.as_slice());

        let n_dirs = map.size();
        let factor = self.theta * self.dt;
        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.y.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.y.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }

        self.bc_set.apply_before_applying(map.as_mut())?;
        sub_into(
            self.ws.y.as_slice(),
            a.as_slice(),
            self.ws.rhs.as_mut_slice(),
        );
        map.apply_mixed_into(&self.ws.rhs, self.ws.tmp.as_mut_slice())?;
        map.apply_into(&self.ws.rhs, self.ws.tmp2.as_mut_slice())?;
        let mu_dt = self.mu * self.dt;
        let rem_dt = (0.5 - self.mu) * self.dt;
        {
            let y0 = &self.ws.y0.as_slice()[..n];
            let mixed = &self.ws.tmp.as_slice()[..n];
            let full = &self.ws.tmp2.as_slice()[..n];
            let yt = &mut self.ws.yt.as_mut_slice()[..n];
            for k in 0..n {
                yt[k] = y0[k] + mu_dt * mixed[k] + rem_dt * full[k];
            }
        }
        self.bc_set.apply_after_applying(&mut self.ws.yt)?;

        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.yt.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.yt.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }
        self.bc_set.apply_after_solving(&mut self.ws.yt)?;
        std::mem::swap(a, &mut self.ws.yt);
        Ok(())
    }
}

/// Hundsdorfer–Verwer ADI splitting scheme (`QuantLib::HundsdorferScheme`).
pub struct HundsdorferScheme {
    dt: Time,
    theta: Real,
    mu: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    ws: AdiWorkspace,
}

impl std::fmt::Debug for HundsdorferScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HundsdorferScheme")
            .field("dt", &self.dt)
            .field("theta", &self.theta)
            .field("mu", &self.mu)
            .finish_non_exhaustive()
    }
}

impl HundsdorferScheme {
    /// Creates a Hundsdorfer–Verwer ADI evolver.
    pub fn new(
        theta: Real,
        mu: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
    ) -> Self {
        Self {
            dt: 0.0,
            theta,
            mu,
            map: map.into(),
            bc_set,
            ws: AdiWorkspace::default(),
        }
    }
}

impl FdmScheme for HundsdorferScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let n = a.len();
        self.ws.ensure_len(n);
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_applying(map.as_mut())?;
        map.apply_into(a, self.ws.tmp.as_mut_slice())?;
        add_scaled_into(
            a.as_slice(),
            self.dt,
            self.ws.tmp.as_slice(),
            self.ws.y.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.y)?;
        self.ws
            .y0
            .as_mut_slice()
            .copy_from_slice(self.ws.y.as_slice());

        let n_dirs = map.size();
        let factor = self.theta * self.dt;
        for i in 0..n_dirs {
            map.apply_direction_into(i, a, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.y.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.y.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }

        self.bc_set.apply_before_applying(map.as_mut())?;
        sub_into(
            self.ws.y.as_slice(),
            a.as_slice(),
            self.ws.rhs.as_mut_slice(),
        );
        map.apply_into(&self.ws.rhs, self.ws.tmp.as_mut_slice())?;
        let mu_dt = self.mu * self.dt;
        add_scaled_into(
            self.ws.y0.as_slice(),
            mu_dt,
            self.ws.tmp.as_slice(),
            self.ws.yt.as_mut_slice(),
        );
        self.bc_set.apply_after_applying(&mut self.ws.yt)?;

        for i in 0..n_dirs {
            map.apply_direction_into(i, &self.ws.y, self.ws.tmp.as_mut_slice())?;
            add_scaled_into(
                self.ws.yt.as_slice(),
                -factor,
                self.ws.tmp.as_slice(),
                self.ws.rhs.as_mut_slice(),
            );
            map.solve_splitting_into(
                i,
                &self.ws.rhs,
                -factor,
                self.ws.yt.as_mut_slice(),
                &mut self.ws.thomas_temp,
            )?;
        }
        self.bc_set.apply_after_solving(&mut self.ws.yt)?;
        std::mem::swap(a, &mut self.ws.yt);
        Ok(())
    }
}

/// Explicit Euler scheme (`QuantLib::ExplicitEulerScheme`).
pub struct ExplicitEulerScheme {
    dt: Time,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
}

impl std::fmt::Debug for ExplicitEulerScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExplicitEulerScheme")
            .field("dt", &self.dt)
            .finish_non_exhaustive()
    }
}

impl ExplicitEulerScheme {
    /// Creates an Explicit Euler evolver.
    pub fn new(map: impl Into<FdmLinearOpHandle>, bc_set: FdmBoundaryConditionSet) -> Self {
        Self {
            dt: 0.0,
            map: map.into(),
            bc_set,
        }
    }

    /// Executes an explicit step weighted by `theta`.
    pub fn step_with_theta(&mut self, a: &mut Array, t: Time, theta: Real) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_applying(map.as_mut())?;
        let applied = map.apply(a)?;
        let factor = theta * self.dt;
        for (a_k, &d_k) in a.iter_mut().zip(applied.iter()) {
            *a_k += factor * d_k;
        }
        self.bc_set.apply_after_applying(a)
    }
}

impl FdmScheme for ExplicitEulerScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        self.step_with_theta(a, t, 1.0)
    }
}

/// Implicit Euler scheme using Thomas (1-D) or iterative `BiCGStab`/`GMRES` ($N$-D)
/// (`QuantLib::ImplicitEulerScheme`).
pub struct ImplicitEulerScheme {
    dt: Time,
    iterations: Size,
    rel_tol: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    solver_type: ImplicitSolverType,
}

impl std::fmt::Debug for ImplicitEulerScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImplicitEulerScheme")
            .field("dt", &self.dt)
            .field("iterations", &self.iterations)
            .field("rel_tol", &self.rel_tol)
            .field("solver_type", &self.solver_type)
            .finish_non_exhaustive()
    }
}

impl ImplicitEulerScheme {
    /// Creates an Implicit Euler evolver.
    pub fn new(
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
        rel_tol: Real,
        solver_type: ImplicitSolverType,
    ) -> Self {
        Self {
            dt: 0.0,
            iterations: 0,
            rel_tol,
            map: map.into(),
            bc_set,
            solver_type,
        }
    }

    /// Total cumulative iterative solver iterations performed.
    pub const fn number_of_iterations(&self) -> Size {
        self.iterations
    }

    /// Executes an implicit step weighted by `theta`.
    pub fn step_with_theta(&mut self, a: &mut Array, t: Time, theta: Real) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let mut map = self.map.write()?;
        let t_prev = (t - self.dt).max(0.0);
        map.set_time(t_prev, t)?;
        self.bc_set.set_time(t_prev);
        self.bc_set.apply_before_solving(map.as_mut(), a)?;

        if map.size() == 1 {
            *a = map.solve_splitting(0, a, -theta * self.dt)?;
        } else {
            let (sol, iters) = solve_iterative_step(
                map.as_ref(),
                a,
                theta * self.dt,
                self.rel_tol,
                self.solver_type,
            )?;
            self.iterations += iters;
            *a = sol;
        }
        self.bc_set.apply_after_solving(a)
    }
}

impl FdmScheme for ImplicitEulerScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        self.step_with_theta(a, t, 1.0)
    }
}

/// Crank–Nicolson $\theta$-scheme (`QuantLib::CrankNicolsonScheme`).
#[derive(Debug)]
pub struct CrankNicolsonScheme {
    dt: Time,
    theta: Real,
    explicit: ExplicitEulerScheme,
    implicit: ImplicitEulerScheme,
}

impl CrankNicolsonScheme {
    /// Creates a Crank–Nicolson evolver combining Explicit and Implicit Euler steps.
    pub fn new(
        theta: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
        rel_tol: Real,
        solver_type: ImplicitSolverType,
    ) -> Self {
        let map = map.into();
        Self {
            dt: 0.0,
            theta,
            explicit: ExplicitEulerScheme::new(map.clone(), bc_set.clone()),
            implicit: ImplicitEulerScheme::new(map, bc_set, rel_tol, solver_type),
        }
    }

    /// Total iterative solver iterations performed by the implicit sub-step.
    pub const fn number_of_iterations(&self) -> Size {
        self.implicit.number_of_iterations()
    }
}

impl FdmScheme for CrankNicolsonScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
        self.explicit.set_step(dt);
        self.implicit.set_step(dt);
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        if !rustingale_core::close(self.theta, 1.0) {
            self.explicit.step_with_theta(a, t, 1.0 - self.theta)?;
        }
        if !rustingale_core::close(self.theta, 0.0) {
            self.implicit.step_with_theta(a, t, self.theta)?;
        }
        Ok(())
    }
}

/// Method of Lines ODE scheme using adaptive Runge–Kutta (`QuantLib::MethodOfLinesScheme`).
pub struct MethodOfLinesScheme {
    dt: Time,
    eps: Real,
    rel_init_step_size: Real,
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
}

impl std::fmt::Debug for MethodOfLinesScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MethodOfLinesScheme")
            .field("dt", &self.dt)
            .field("eps", &self.eps)
            .field("rel_init_step_size", &self.rel_init_step_size)
            .finish_non_exhaustive()
    }
}

impl MethodOfLinesScheme {
    /// Creates a Method of Lines ODE evolver.
    pub fn new(
        eps: Real,
        rel_init_step_size: Real,
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
    ) -> Self {
        Self {
            dt: 0.0,
            eps,
            rel_init_step_size,
            map: map.into(),
            bc_set,
        }
    }
}

impl FdmScheme for MethodOfLinesScheme {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        let rk = AdaptiveRungeKutta::new(self.eps, self.rel_init_step_size * self.dt, 0.0);
        let target_t = (t - self.dt).max(0.0);
        let init: Vec<Real> = a.iter().copied().collect();
        let closure_err = std::sync::Mutex::new(None::<rustingale_core::QlError>);
        let sol = rk.integrate(
            |cur_t, u| {
                let record_err = |err: rustingale_core::QlError| -> Vec<Real> {
                    if let Ok(mut slot) = closure_err.lock()
                        && slot.is_none()
                    {
                        *slot = Some(err);
                    }
                    vec![0.0; u.len()]
                };
                let mut map = match self.map.write() {
                    Ok(g) => g,
                    Err(e) => return record_err(e),
                };
                if let Err(e) = map.set_time(cur_t, cur_t + 0.0001) {
                    return record_err(e);
                }
                if let Err(e) = self.bc_set.apply_before_applying(map.as_mut()) {
                    return record_err(e);
                }
                let arr = Array::from_vec(u.to_vec());
                match map.apply(&arr) {
                    Ok(res) => res.iter().map(|&v| -v).collect(),
                    Err(e) => record_err(e),
                }
            },
            &init,
            t,
            target_t,
        )?;
        if let Ok(mut slot) = closure_err.lock()
            && let Some(err) = slot.take()
        {
            return Err(err);
        }
        let mut y = Array::from_vec(sol);
        self.bc_set.apply_after_solving(&mut y)?;
        *a = y;
        Ok(())
    }
}

/// Composite TR-BDF2 scheme (`QuantLib::TrBDF2Scheme`).
pub struct TrBDF2Scheme<S: FdmScheme> {
    dt: Time,
    beta: Real,
    alpha: Real,
    iterations: Size,
    map: FdmLinearOpHandle,
    trapezoidal: S,
    bc_set: FdmBoundaryConditionSet,
    rel_tol: Real,
    solver_type: ImplicitSolverType,
}

impl<S: FdmScheme + std::fmt::Debug> std::fmt::Debug for TrBDF2Scheme<S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TrBDF2Scheme")
            .field("dt", &self.dt)
            .field("alpha", &self.alpha)
            .field("iterations", &self.iterations)
            .finish_non_exhaustive()
    }
}

impl<S: FdmScheme> TrBDF2Scheme<S> {
    /// Creates a TR-BDF2 composite evolver.
    pub fn new(
        alpha: Real,
        map: impl Into<FdmLinearOpHandle>,
        trapezoidal: S,
        bc_set: FdmBoundaryConditionSet,
        rel_tol: Real,
        solver_type: ImplicitSolverType,
    ) -> Self {
        Self {
            dt: 0.0,
            beta: 0.0,
            alpha,
            iterations: 0,
            map: map.into(),
            trapezoidal,
            bc_set,
            rel_tol,
            solver_type,
        }
    }
}

impl<S: FdmScheme> FdmScheme for TrBDF2Scheme<S> {
    fn set_step(&mut self, dt: Time) {
        self.dt = dt;
        self.beta = (1.0 - self.alpha) / (2.0 - self.alpha) * dt;
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        ql_require!(t - self.dt > -1e-8, "step towards negative time given");
        ql_require!(
            self.alpha.is_finite() && self.alpha > 0.0 && self.alpha < 2.0,
            "TrBDF2 alpha ({}) must lie in (0, 2)",
            self.alpha
        );
        let intermediate = self.dt * self.alpha;
        let mut f_star = a.clone();
        self.trapezoidal.set_step(intermediate);
        self.trapezoidal.step(&mut f_star, t)?;

        let mut map = self.map.write()?;
        let t_next = (t - self.dt).max(0.0);
        let t_mid = (t - intermediate).max(t_next);
        map.set_time(t_next, t_mid)?;
        self.bc_set.set_time(t_next);
        self.bc_set.apply_before_solving(map.as_mut(), a)?;

        let n = a.len();
        let inv_alpha = 1.0 / self.alpha;
        let omp = 1.0 - self.alpha;
        let coeff_a = omp * omp * inv_alpha;
        let inv_two_minus_alpha = 1.0 / (2.0 - self.alpha);
        let mut f = Array::new(n);
        for k in 0..n {
            f[k] = (f_star[k] * inv_alpha - a[k] * coeff_a) * inv_two_minus_alpha;
        }

        if map.size() == 1 {
            *a = map.solve_splitting(0, &f, -self.beta)?;
        } else {
            let (sol, iters) =
                solve_iterative_step(map.as_ref(), &f, self.beta, self.rel_tol, self.solver_type)?;
            self.iterations += iters;
            *a = sol;
        }
        self.bc_set.apply_after_solving(a)
    }
}

/// Multi-dimensional backward PDE solver with optional implicit Euler Rannacher damping
/// (`QuantLib::FdmBackwardSolver`).
pub struct FdmBackwardSolver {
    map: FdmLinearOpHandle,
    bc_set: FdmBoundaryConditionSet,
    condition: Arc<FdmStepConditionComposite>,
    scheme_desc: FdmSchemeDesc,
}

impl std::fmt::Debug for FdmBackwardSolver {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmBackwardSolver")
            .field("scheme_desc", &self.scheme_desc)
            .finish_non_exhaustive()
    }
}

struct SchemeEvolver(Box<dyn FdmScheme>);

impl crate::finitedifferences::tridiagonal_operator::FiniteDifferenceEvolver for SchemeEvolver {
    fn set_step(&mut self, dt: Time) {
        self.0.set_step(dt);
    }
    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        self.0.step(a, t)
    }
}

impl FdmBackwardSolver {
    /// Constructs a backward solver for operator `map`.
    pub fn new(
        map: Box<dyn FdmLinearOpComposite>,
        bc_set: FdmBoundaryConditionSet,
        condition: Option<Arc<FdmStepConditionComposite>>,
        scheme_desc: FdmSchemeDesc,
    ) -> Self {
        Self::from_handle(
            FdmLinearOpHandle::from_boxed(map),
            bc_set,
            condition,
            scheme_desc,
        )
    }

    /// Constructs a backward solver from a shared [`FdmLinearOpHandle`].
    pub fn from_handle(
        map: impl Into<FdmLinearOpHandle>,
        bc_set: FdmBoundaryConditionSet,
        condition: Option<Arc<FdmStepConditionComposite>>,
        scheme_desc: FdmSchemeDesc,
    ) -> Self {
        Self {
            map: map.into(),
            bc_set,
            condition: condition.unwrap_or_else(|| Arc::new(FdmStepConditionComposite::default())),
            scheme_desc,
        }
    }

    /// Evolves solution vector `rhs` backwards from `from` to `to`.
    pub fn rollback(
        &self,
        rhs: &mut Array,
        from: Time,
        to: Time,
        steps: Size,
        damping_steps: Size,
    ) -> Result<()> {
        let delta_t = from - to;
        let all_steps = steps + damping_steps;
        ql_require!(all_steps > 0, "steps + damping_steps must be positive");
        let damping_to = from - (delta_t * damping_steps as Real) / all_steps as Real;

        if damping_steps != 0 && self.scheme_desc.scheme_type != FdmSchemeType::ImplicitEuler {
            let ev = ImplicitEulerScheme::new(
                self.map.clone(),
                self.bc_set.clone(),
                1e-8,
                ImplicitSolverType::BiCGStab,
            );
            let mut model = FiniteDifferenceModel::new(
                SchemeEvolver(Box::new(ev)),
                self.condition.stopping_times().to_vec(),
            );
            model.rollback(
                rhs,
                from,
                damping_to,
                damping_steps,
                Some(self.condition.as_ref()),
            )?;
        }

        let scheme: Box<dyn FdmScheme> = match self.scheme_desc.scheme_type {
            FdmSchemeType::Hundsdorfer => Box::new(HundsdorferScheme::new(
                self.scheme_desc.theta,
                self.scheme_desc.mu,
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::Douglas => Box::new(DouglasScheme::new(
                self.scheme_desc.theta,
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::CrankNicolson => Box::new(CrankNicolsonScheme::new(
                self.scheme_desc.theta,
                self.map.clone(),
                self.bc_set.clone(),
                1e-8,
                ImplicitSolverType::BiCGStab,
            )),
            FdmSchemeType::CraigSneyd => Box::new(CraigSneydScheme::new(
                self.scheme_desc.theta,
                self.scheme_desc.mu,
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::ModifiedCraigSneyd => Box::new(ModifiedCraigSneydScheme::new(
                self.scheme_desc.theta,
                self.scheme_desc.mu,
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::ImplicitEuler => {
                let ev = ImplicitEulerScheme::new(
                    self.map.clone(),
                    self.bc_set.clone(),
                    1e-8,
                    ImplicitSolverType::BiCGStab,
                );
                let mut model = FiniteDifferenceModel::new(
                    SchemeEvolver(Box::new(ev)),
                    self.condition.stopping_times().to_vec(),
                );
                return model.rollback(rhs, from, to, all_steps, Some(self.condition.as_ref()));
            }
            FdmSchemeType::ExplicitEuler => Box::new(ExplicitEulerScheme::new(
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::MethodOfLines => Box::new(MethodOfLinesScheme::new(
                self.scheme_desc.theta,
                self.scheme_desc.mu,
                self.map.clone(),
                self.bc_set.clone(),
            )),
            FdmSchemeType::TrBDF2 => {
                let tr = FdmSchemeDesc::craig_sneyd();
                let trap =
                    CraigSneydScheme::new(tr.theta, tr.mu, self.map.clone(), self.bc_set.clone());
                Box::new(TrBDF2Scheme::new(
                    self.scheme_desc.theta,
                    self.map.clone(),
                    trap,
                    self.bc_set.clone(),
                    self.scheme_desc.mu,
                    ImplicitSolverType::BiCGStab,
                ))
            }
        };

        let mut model = FiniteDifferenceModel::new(
            SchemeEvolver(scheme),
            self.condition.stopping_times().to_vec(),
        );
        model.rollback(rhs, damping_to, to, steps, Some(self.condition.as_ref()))
    }
}
