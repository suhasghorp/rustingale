//! Legacy 1-D tridiagonal finite-difference operators, boundary conditions, and schemes.
//!
//! Mirrors `tridiagonaloperator.{hpp,cpp}`, `dplus.hpp`, `dminus.hpp`,
//! `dzero.hpp`, `dplusdminus.hpp`, `boundarycondition.{hpp,cpp}`,
//! `mixedscheme.hpp`, `expliciteuler.hpp`, `impliciteuler.hpp`,
//! `cranknicolson.hpp`, and `finitedifferencemodel.hpp`.

use rustingale_core::{Rate, Real, Result, Size, Time, Volatility, close, ql_require};
use rustingale_math::Array;
use std::ops::{Add, Mul, Sub};

/// Side of a 1-D finite-difference domain to which a boundary condition applies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BoundaryConditionSide {
    /// No boundary side.
    None,
    /// Lower spatial boundary (`i = 0`).
    Lower,
    /// Upper spatial boundary (`i = n - 1`).
    Upper,
}

/// Abstract spatial boundary condition for 1-D tridiagonal operators (`QuantLib::BoundaryCondition`).
pub trait TridiagonalBoundaryCondition: Send + Sync {
    /// Modifies the operator `L` before applying $L u$.
    fn apply_before_applying(&self, op: &mut TridiagonalOperator) -> Result<()>;

    /// Adjusts the solution vector `u` after applying $L u$.
    fn apply_after_applying(&self, u: &mut Array) -> Result<()>;

    /// Modifies the operator `L` and `rhs` before solving $L u = \text{rhs}$.
    fn apply_before_solving(&self, op: &mut TridiagonalOperator, rhs: &mut Array) -> Result<()>;

    /// Adjusts the solution vector `u` after solving $L u = \text{rhs}$.
    fn apply_after_solving(&self, u: &mut Array) -> Result<()>;

    /// Updates time-dependent boundary condition parameters to time `t`.
    fn set_time(&mut self, _t: Time) {}
}

/// Neumann (first-derivative) boundary condition for 1-D tridiagonal operators (`QuantLib::NeumannBC`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NeumannBc {
    value: Real,
    side: BoundaryConditionSide,
}

impl NeumannBc {
    /// Creates a Neumann boundary condition fixing derivative increment `value` on `side`.
    pub const fn new(value: Real, side: BoundaryConditionSide) -> Self {
        Self { value, side }
    }
}

impl TridiagonalBoundaryCondition for NeumannBc {
    fn apply_before_applying(&self, op: &mut TridiagonalOperator) -> Result<()> {
        match self.side {
            BoundaryConditionSide::Lower => op.set_first_row(-1.0, 1.0),
            BoundaryConditionSide::Upper => op.set_last_row(-1.0, 1.0),
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for NeumannBC".to_string(),
            )),
        }
    }

    fn apply_after_applying(&self, u: &mut Array) -> Result<()> {
        match self.side {
            BoundaryConditionSide::Lower => {
                ql_require!(u.len() >= 2, "array too small for NeumannBC");
                u[0] = u[1] - self.value;
                Ok(())
            }
            BoundaryConditionSide::Upper => {
                ql_require!(u.len() >= 2, "array too small for NeumannBC");
                let n = u.len();
                u[n - 1] = u[n - 2] + self.value;
                Ok(())
            }
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for NeumannBC".to_string(),
            )),
        }
    }

    fn apply_before_solving(&self, op: &mut TridiagonalOperator, rhs: &mut Array) -> Result<()> {
        let n = rhs.len();
        ql_require!(
            n >= 2 && n == op.size(),
            "array size ({n}) incompatible with operator size ({}) in NeumannBC",
            op.size()
        );
        match self.side {
            BoundaryConditionSide::Lower => {
                op.set_first_row(-1.0, 1.0)?;
                rhs[0] = self.value;
                Ok(())
            }
            BoundaryConditionSide::Upper => {
                op.set_last_row(-1.0, 1.0)?;
                rhs[n - 1] = self.value;
                Ok(())
            }
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for NeumannBC".to_string(),
            )),
        }
    }

    fn apply_after_solving(&self, _u: &mut Array) -> Result<()> {
        Ok(())
    }
}

/// Dirichlet (fixed-value) boundary condition for 1-D tridiagonal operators (`QuantLib::DirichletBC`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirichletBc {
    value: Real,
    side: BoundaryConditionSide,
}

impl DirichletBc {
    /// Creates a Dirichlet boundary condition fixing node value `value` on `side`.
    pub const fn new(value: Real, side: BoundaryConditionSide) -> Self {
        Self { value, side }
    }
}

impl TridiagonalBoundaryCondition for DirichletBc {
    fn apply_before_applying(&self, op: &mut TridiagonalOperator) -> Result<()> {
        match self.side {
            BoundaryConditionSide::Lower => op.set_first_row(1.0, 0.0),
            BoundaryConditionSide::Upper => op.set_last_row(0.0, 1.0),
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for DirichletBC".to_string(),
            )),
        }
    }

    fn apply_after_applying(&self, u: &mut Array) -> Result<()> {
        match self.side {
            BoundaryConditionSide::Lower => {
                ql_require!(!u.is_empty(), "empty array in DirichletBC");
                u[0] = self.value;
                Ok(())
            }
            BoundaryConditionSide::Upper => {
                ql_require!(!u.is_empty(), "empty array in DirichletBC");
                let n = u.len();
                u[n - 1] = self.value;
                Ok(())
            }
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for DirichletBC".to_string(),
            )),
        }
    }

    fn apply_before_solving(&self, op: &mut TridiagonalOperator, rhs: &mut Array) -> Result<()> {
        let n = rhs.len();
        ql_require!(
            n >= 2 && n == op.size(),
            "array size ({n}) incompatible with operator size ({}) in DirichletBC",
            op.size()
        );
        match self.side {
            BoundaryConditionSide::Lower => {
                op.set_first_row(1.0, 0.0)?;
                rhs[0] = self.value;
                Ok(())
            }
            BoundaryConditionSide::Upper => {
                op.set_last_row(0.0, 1.0)?;
                rhs[n - 1] = self.value;
                Ok(())
            }
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "unsupported side for DirichletBC".to_string(),
            )),
        }
    }

    fn apply_after_solving(&self, _u: &mut Array) -> Result<()> {
        Ok(())
    }
}

/// Alias matching QuantLib's `NeumannBC` spelling.
pub type NeumannBC = NeumannBc;
/// Alias matching QuantLib's `DirichletBC` spelling.
pub type DirichletBC = DirichletBc;

/// Tridiagonal finite-difference operator (`QuantLib::TridiagonalOperator`).
#[derive(Debug, Clone, PartialEq)]
pub struct TridiagonalOperator {
    diagonal: Array,
    lower_diagonal: Array,
    upper_diagonal: Array,
}

impl TridiagonalOperator {
    /// Creates an uninitialized tridiagonal operator of size `size` (`0` or `>= 2`).
    pub fn with_size(size: Size) -> Result<Self> {
        if size == 0 {
            return Ok(Self {
                diagonal: Array::new(0),
                lower_diagonal: Array::new(0),
                upper_diagonal: Array::new(0),
            });
        }
        ql_require!(
            size >= 2,
            "invalid size ({size}) for tridiagonal operator (must be 0 or >= 2)"
        );
        Ok(Self {
            diagonal: Array::new(size),
            lower_diagonal: Array::new(size - 1),
            upper_diagonal: Array::new(size - 1),
        })
    }

    /// Creates a tridiagonal operator from explicit `lower`, `diagonal`, and `upper` bands.
    pub fn new(lower: Array, diagonal: Array, upper: Array) -> Result<Self> {
        let n = diagonal.len();
        ql_require!(n >= 2, "diagonal must have length >= 2");
        ql_require!(
            lower.len() == n - 1,
            "low diagonal vector of size {} instead of {}",
            lower.len(),
            n - 1
        );
        ql_require!(
            upper.len() == n - 1,
            "high diagonal vector of size {} instead of {}",
            upper.len(),
            n - 1
        );
        Ok(Self {
            diagonal,
            lower_diagonal: lower,
            upper_diagonal: upper,
        })
    }

    /// Returns the `size x size` identity operator.
    pub fn identity(size: Size) -> Result<Self> {
        ql_require!(size >= 2, "identity operator requires size >= 2");
        Self::new(
            Array::new(size - 1),
            Array::from_elem(size, 1.0),
            Array::new(size - 1),
        )
    }

    /// Grid size $n$.
    pub fn size(&self) -> Size {
        self.diagonal.len()
    }

    /// Lower diagonal entries (length $n - 1$).
    pub const fn lower_diagonal(&self) -> &Array {
        &self.lower_diagonal
    }

    /// Main diagonal entries (length $n$).
    pub const fn diagonal(&self) -> &Array {
        &self.diagonal
    }

    /// Upper diagonal entries (length $n - 1$).
    pub const fn upper_diagonal(&self) -> &Array {
        &self.upper_diagonal
    }

    /// Sets the first row `(diagonal[0], upper_diagonal[0])`.
    pub fn set_first_row(&mut self, val_b: Real, val_c: Real) -> Result<()> {
        ql_require!(self.size() >= 2, "uninitialized TridiagonalOperator");
        self.diagonal[0] = val_b;
        self.upper_diagonal[0] = val_c;
        Ok(())
    }

    /// Sets row `i` (`1 <= i <= n - 2`).
    pub fn set_mid_row(&mut self, i: Size, val_a: Real, val_b: Real, val_c: Real) -> Result<()> {
        let n = self.size();
        ql_require!(
            n >= 3 && i >= 1 && i <= n - 2,
            "out of range in TridiagonalOperator::set_mid_row"
        );
        self.lower_diagonal[i - 1] = val_a;
        self.diagonal[i] = val_b;
        self.upper_diagonal[i] = val_c;
        Ok(())
    }

    /// Sets all interior rows `1..n - 1` uniformly.
    pub fn set_mid_rows(&mut self, val_a: Real, val_b: Real, val_c: Real) -> Result<()> {
        let n = self.size();
        ql_require!(n >= 2, "uninitialized TridiagonalOperator");
        for i in 1..(n - 1) {
            self.lower_diagonal[i - 1] = val_a;
            self.diagonal[i] = val_b;
            self.upper_diagonal[i] = val_c;
        }
        Ok(())
    }

    /// Sets the last row `(lower_diagonal[n - 2], diagonal[n - 1])`.
    pub fn set_last_row(&mut self, val_a: Real, val_b: Real) -> Result<()> {
        let n = self.size();
        ql_require!(n >= 2, "uninitialized TridiagonalOperator");
        self.lower_diagonal[n - 2] = val_a;
        self.diagonal[n - 1] = val_b;
        Ok(())
    }

    /// Returns $L v$.
    pub fn apply_to(&self, v: &Array) -> Result<Array> {
        let n = self.size();
        ql_require!(n != 0, "uninitialized TridiagonalOperator");
        ql_require!(
            v.len() == n,
            "vector of the wrong size {} instead of {n}",
            v.len()
        );

        let mut result = Array::new(n);
        for j in 0..n {
            result[j] = self.diagonal[j] * v[j];
        }
        result[0] += self.upper_diagonal[0] * v[1];
        for j in 1..(n - 1) {
            result[j] += self.lower_diagonal[j - 1] * v[j - 1] + self.upper_diagonal[j] * v[j + 1];
        }
        result[n - 1] += self.lower_diagonal[n - 2] * v[n - 2];
        Ok(result)
    }

    /// Solves $L x = \text{rhs}$ via Thomas tridiagonal elimination and writes into `result`.
    pub fn solve_for_into(&self, rhs: &Array, result: &mut Array) -> Result<()> {
        let n = self.size();
        ql_require!(n != 0, "uninitialized TridiagonalOperator");
        ql_require!(
            rhs.len() == n,
            "rhs vector of size {} instead of {n}",
            rhs.len()
        );
        ql_require!(
            result.len() == n,
            "result vector of size {} instead of {n}",
            result.len()
        );

        let mut temp = vec![0.0_f64; n];
        let mut bet = self.diagonal[0];
        ql_require!(
            !close(bet, 0.0),
            "diagonal's first element ({bet}) cannot be close to zero"
        );
        result[0] = rhs[0] / bet;
        for j in 1..n {
            temp[j] = self.upper_diagonal[j - 1] / bet;
            bet = self.diagonal[j] - self.lower_diagonal[j - 1] * temp[j];
            ql_require!(!close(bet, 0.0), "division by zero in tridiagonal solve");
            result[j] = (rhs[j] - self.lower_diagonal[j - 1] * result[j - 1]) / bet;
        }
        for j in (1..(n - 1)).rev() {
            result[j] -= temp[j + 1] * result[j + 1];
        }
        result[0] -= temp[1] * result[1];
        Ok(())
    }

    /// Solves $L x = \text{rhs}$ via Thomas elimination and returns $x$.
    pub fn solve_for(&self, rhs: &Array) -> Result<Array> {
        let mut result = Array::new(rhs.len());
        self.solve_for_into(rhs, &mut result)?;
        Ok(result)
    }

    /// Solves $L x = \text{rhs}$ iteratively using Successive Over-Relaxation (SOR).
    pub fn sor(&self, rhs: &Array, tol: Real) -> Result<Array> {
        let n = self.size();
        ql_require!(n != 0, "uninitialized TridiagonalOperator");
        ql_require!(
            rhs.len() == n,
            "rhs vector of size {} instead of {n}",
            rhs.len()
        );

        let mut result = rhs.clone();
        let omega = 1.5;
        let mut err = 2.0 * tol;
        for sor_iter in 0..100_000 {
            if err <= tol {
                return Ok(result);
            }
            let mut temp = omega
                * (rhs[0] - self.upper_diagonal[0] * result[1] - self.diagonal[0] * result[0])
                / self.diagonal[0];
            err = temp * temp;
            result[0] += temp;
            for i in 1..(n - 1) {
                temp = omega
                    * (rhs[i]
                        - self.upper_diagonal[i] * result[i + 1]
                        - self.diagonal[i] * result[i]
                        - self.lower_diagonal[i - 1] * result[i - 1])
                    / self.diagonal[i];
                err += temp * temp;
                result[i] += temp;
            }
            let last = n - 1;
            temp = omega
                * (rhs[last]
                    - self.diagonal[last] * result[last]
                    - self.lower_diagonal[last - 1] * result[last - 1])
                / self.diagonal[last];
            err += temp * temp;
            result[last] += temp;

            if sor_iter == 99_999 && err > tol {
                return Err(rustingale_core::QlError::NotConverged(format!(
                    "SOR tolerance ({tol}) not reached in 100000 iterations (error = {err})"
                )));
            }
        }
        Ok(result)
    }

    /// Adds two operators element-wise (`L + R`).
    pub fn checked_add(&self, rhs: &Self) -> Result<Self> {
        ql_require!(
            self.size() == rhs.size(),
            "operator sizes {} and {} do not match",
            self.size(),
            rhs.size()
        );
        Self::new(
            &self.lower_diagonal + &rhs.lower_diagonal,
            &self.diagonal + &rhs.diagonal,
            &self.upper_diagonal + &rhs.upper_diagonal,
        )
    }

    /// Subtracts two operators element-wise (`L - R`).
    pub fn checked_sub(&self, rhs: &Self) -> Result<Self> {
        ql_require!(
            self.size() == rhs.size(),
            "operator sizes {} and {} do not match",
            self.size(),
            rhs.size()
        );
        Self::new(
            &self.lower_diagonal - &rhs.lower_diagonal,
            &self.diagonal - &rhs.diagonal,
            &self.upper_diagonal - &rhs.upper_diagonal,
        )
    }

    /// Scales an operator by scalar `a`.
    pub fn scale(&self, a: Real) -> Self {
        Self {
            diagonal: &self.diagonal * a,
            lower_diagonal: &self.lower_diagonal * a,
            upper_diagonal: &self.upper_diagonal * a,
        }
    }
}

impl Add for &TridiagonalOperator {
    type Output = TridiagonalOperator;
    fn add(self, rhs: Self) -> TridiagonalOperator {
        TridiagonalOperator {
            diagonal: &self.diagonal + &rhs.diagonal,
            lower_diagonal: &self.lower_diagonal + &rhs.lower_diagonal,
            upper_diagonal: &self.upper_diagonal + &rhs.upper_diagonal,
        }
    }
}

impl Sub for &TridiagonalOperator {
    type Output = TridiagonalOperator;
    fn sub(self, rhs: Self) -> TridiagonalOperator {
        TridiagonalOperator {
            diagonal: &self.diagonal - &rhs.diagonal,
            lower_diagonal: &self.lower_diagonal - &rhs.lower_diagonal,
            upper_diagonal: &self.upper_diagonal - &rhs.upper_diagonal,
        }
    }
}

impl Mul<Real> for &TridiagonalOperator {
    type Output = TridiagonalOperator;
    fn mul(self, rhs: Real) -> TridiagonalOperator {
        self.scale(rhs)
    }
}

impl Mul<&TridiagonalOperator> for Real {
    type Output = TridiagonalOperator;
    fn mul(self, rhs: &TridiagonalOperator) -> TridiagonalOperator {
        rhs.scale(self)
    }
}

/// Forward first-derivative operator $(u_{i+1} - u_i)/h$ (`QuantLib::DPlus`).
pub fn d_plus(grid_points: Size, h: Real) -> Result<TridiagonalOperator> {
    let mut op = TridiagonalOperator::with_size(grid_points)?;
    op.set_first_row(-1.0 / h, 1.0 / h)?;
    op.set_mid_rows(0.0, -1.0 / h, 1.0 / h)?;
    op.set_last_row(-1.0 / h, 1.0 / h)?;
    Ok(op)
}

/// Backward first-derivative operator $(u_i - u_{i-1})/h$ (`QuantLib::DMinus`).
pub fn d_minus(grid_points: Size, h: Real) -> Result<TridiagonalOperator> {
    let mut op = TridiagonalOperator::with_size(grid_points)?;
    op.set_first_row(-1.0 / h, 1.0 / h)?;
    op.set_mid_rows(-1.0 / h, 1.0 / h, 0.0)?;
    op.set_last_row(-1.0 / h, 1.0 / h)?;
    Ok(op)
}

/// Centered first-derivative operator $(u_{i+1} - u_{i-1})/(2h)$ (`QuantLib::DZero`).
pub fn d_zero(grid_points: Size, h: Real) -> Result<TridiagonalOperator> {
    let mut op = TridiagonalOperator::with_size(grid_points)?;
    op.set_first_row(-1.0 / h, 1.0 / h)?;
    op.set_mid_rows(-1.0 / (2.0 * h), 0.0, 1.0 / (2.0 * h))?;
    op.set_last_row(-1.0 / h, 1.0 / h)?;
    Ok(op)
}

/// Centered second-derivative operator $(u_{i+1} - 2 u_i + u_{i-1})/h^2$ (`QuantLib::DPlusDMinus`).
pub fn d_plus_d_minus(grid_points: Size, h: Real) -> Result<TridiagonalOperator> {
    let mut op = TridiagonalOperator::with_size(grid_points)?;
    let h2 = h * h;
    op.set_first_row(0.0, 0.0)?;
    op.set_mid_rows(1.0 / h2, -2.0 / h2, 1.0 / h2)?;
    op.set_last_row(0.0, 0.0)?;
    Ok(op)
}

/// Black–Scholes–Merton 1-D PDE tridiagonal spatial operator (`QuantLib::BSMOperator`).
pub fn bsm_operator(
    size: Size,
    dx: Real,
    r: Rate,
    q: Rate,
    sigma: Volatility,
) -> Result<TridiagonalOperator> {
    let sigma2 = sigma * sigma;
    let nu = r - q - 0.5 * sigma2;
    let pd = -(sigma2 / dx - nu) / (2.0 * dx);
    let pu = -(sigma2 / dx + nu) / (2.0 * dx);
    let pm = sigma2 / (dx * dx) + r;
    let mut op = TridiagonalOperator::with_size(size)?;
    op.set_mid_rows(pd, pm, pu)?;
    Ok(op)
}

/// Step condition applied at each backward time step (`QuantLib::StepCondition<Array>`).
pub trait StepCondition: Send + Sync {
    /// Applies the condition to solution array `a` at time `t`.
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()>;
}

/// American early-exercise step condition `a[i] = max(a[i], intrinsic[i])`.
#[derive(Debug, Clone)]
pub struct AmericanCondition {
    intrinsic_values: Array,
}

impl AmericanCondition {
    /// Creates an American early-exercise condition with fixed intrinsic payoff vector.
    pub fn new(intrinsic_values: Array) -> Self {
        Self { intrinsic_values }
    }
}

impl StepCondition for AmericanCondition {
    fn apply_to(&self, a: &mut Array, _t: Time) -> Result<()> {
        ql_require!(
            a.len() == self.intrinsic_values.len(),
            "array length {} does not match intrinsic values length {}",
            a.len(),
            self.intrinsic_values.len()
        );
        for (v, &intr) in a.iter_mut().zip(self.intrinsic_values.iter()) {
            if intr > *v {
                *v = intr;
            }
        }
        Ok(())
    }
}

/// No-op step condition.
#[derive(Debug, Clone, Copy, Default)]
pub struct NullCondition;

impl StepCondition for NullCondition {
    fn apply_to(&self, _a: &mut Array, _t: Time) -> Result<()> {
        Ok(())
    }
}

/// Keeps the solution from going below zero (`QuantLib::ZeroCondition`,
/// used by CEV models).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZeroCondition;

impl StepCondition for ZeroCondition {
    fn apply_to(&self, a: &mut Array, _t: Time) -> Result<()> {
        for v in a.iter_mut() {
            *v = v.max(0.0);
        }
        Ok(())
    }
}

/// Theta / mixed finite-difference evolver for 1-D tridiagonal operators (`QuantLib::MixedScheme`).
pub struct MixedScheme {
    l: TridiagonalOperator,
    i_op: TridiagonalOperator,
    explicit_part: TridiagonalOperator,
    implicit_part: TridiagonalOperator,
    theta: Real,
    dt: Time,
    bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
}

impl std::fmt::Debug for MixedScheme {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MixedScheme")
            .field("theta", &self.theta)
            .field("dt", &self.dt)
            .field("size", &self.l.size())
            .finish_non_exhaustive()
    }
}

impl MixedScheme {
    /// Creates a mixed $\theta$-scheme for spatial operator `l`, implicitness `theta` $\in [0, 1]$,
    /// and boundary conditions `bcs`.
    pub fn new(
        l: TridiagonalOperator,
        theta: Real,
        bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
    ) -> Result<Self> {
        let i_op = TridiagonalOperator::identity(l.size())?;
        Ok(Self {
            explicit_part: i_op.clone(),
            implicit_part: i_op.clone(),
            l,
            i_op,
            theta,
            dt: 0.0,
            bcs,
        })
    }

    /// Creates a Crank–Nicolson scheme ($\theta = 0.5$).
    pub fn crank_nicolson(
        l: TridiagonalOperator,
        bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
    ) -> Result<Self> {
        Self::new(l, 0.5, bcs)
    }

    /// Creates an Implicit Euler scheme ($\theta = 1.0$).
    pub fn implicit_euler(
        l: TridiagonalOperator,
        bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
    ) -> Result<Self> {
        Self::new(l, 1.0, bcs)
    }

    /// Creates an Explicit Euler scheme ($\theta = 0.0$).
    pub fn explicit_euler(
        l: TridiagonalOperator,
        bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
    ) -> Result<Self> {
        Self::new(l, 0.0, bcs)
    }

    /// Sets the step size $\Delta t$ and refreshes the explicit/implicit split operators.
    pub fn set_step(&mut self, dt: Time) {
        self.dt = dt;
        if !close(self.theta, 1.0) {
            let scaled = self.l.scale((1.0 - self.theta) * self.dt);
            self.explicit_part = &self.i_op - &scaled;
        }
        if !close(self.theta, 0.0) {
            let scaled = self.l.scale(self.theta * self.dt);
            self.implicit_part = &self.i_op + &scaled;
        }
    }

    /// Performs one backward step from `t` to `t - dt`.
    pub fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        for bc in &mut self.bcs {
            bc.set_time((t - self.dt).max(0.0));
        }
        if !close(self.theta, 1.0) {
            for bc in &self.bcs {
                bc.apply_before_applying(&mut self.explicit_part)?;
            }
            *a = self.explicit_part.apply_to(a)?;
            for bc in &self.bcs {
                bc.apply_after_applying(a)?;
            }
        }
        if !close(self.theta, 0.0) {
            for bc in &self.bcs {
                bc.apply_before_solving(&mut self.implicit_part, a)?;
            }
            *a = self.implicit_part.solve_for(a)?;
            for bc in &self.bcs {
                bc.apply_after_solving(a)?;
            }
        }
        Ok(())
    }
}

/// Trapezoidal rule and second-order backward difference for 1-D
/// tridiagonal operators (`QuantLib::TRBDF2`; see
/// <https://ssrn.com/abstract=1648878>).
///
/// Each step goes by the trapezoidal rule to `t - α dt`, with
/// `α = 2 - √2`, and from there to `t - dt` by the second-order backward
/// difference formula. With that `α` both solve the same system.
///
/// The boundary conditions get the time of the solution they adjust; C++
/// leaves them at `t`, the time before the step, all the way.
pub struct TridiagonalTrBdf2 {
    l: TridiagonalOperator,
    i_op: TridiagonalOperator,
    explicit_part: TridiagonalOperator,
    implicit_part: TridiagonalOperator,
    dt: Time,
    bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
}

impl std::fmt::Debug for TridiagonalTrBdf2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TridiagonalTrBdf2")
            .field("dt", &self.dt)
            .field("size", &self.l.size())
            .finish_non_exhaustive()
    }
}

impl TridiagonalTrBdf2 {
    /// Part of the step covered by the trapezoidal rule.
    const ALPHA: Real = 2.0 - std::f64::consts::SQRT_2;

    /// Scheme for the spatial operator `l` with boundary conditions `bcs`.
    ///
    /// # Errors
    /// Returns an error if `l` is too small.
    pub fn new(
        l: TridiagonalOperator,
        bcs: Vec<Box<dyn TridiagonalBoundaryCondition>>,
    ) -> Result<Self> {
        let i_op = TridiagonalOperator::identity(l.size())?;
        Ok(Self {
            explicit_part: i_op.clone(),
            implicit_part: i_op.clone(),
            l,
            i_op,
            dt: 0.0,
            bcs,
        })
    }

    /// Sets the step size.
    pub fn set_step(&mut self, dt: Time) {
        self.dt = dt;
        let scaled = self.l.scale(0.5 * Self::ALPHA * dt);
        self.explicit_part = &self.i_op - &scaled;
        self.implicit_part = &self.i_op + &scaled;
    }

    /// Performs one backward step from `t` to `t - dt`.
    ///
    /// # Errors
    /// Returns an error if a boundary condition or a solve fails.
    pub fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        const ALPHA: Real = TridiagonalTrBdf2::ALPHA;
        let initial = a.clone();

        // trapezoidal rule, explicit then implicit
        self.set_boundary_time(t);
        for bc in &self.bcs {
            bc.apply_before_applying(&mut self.explicit_part)?;
        }
        *a = self.explicit_part.apply_to(a)?;
        for bc in &self.bcs {
            bc.apply_after_applying(a)?;
        }
        self.set_boundary_time(t - ALPHA * self.dt);
        self.solve_implicit(a)?;

        // backward difference through the initial and the middle values;
        // what it gives on the boundaries the solve replaces
        let middle_weight = 1.0 / (ALPHA * (2.0 - ALPHA));
        let initial_weight = -(1.0 - ALPHA) * (1.0 - ALPHA) * middle_weight;
        for (value, &start) in a.iter_mut().zip(&initial) {
            *value = middle_weight * *value + initial_weight * start;
        }
        self.set_boundary_time(t - self.dt);
        self.solve_implicit(a)
    }

    /// Moves the boundary conditions to time `t`.
    fn set_boundary_time(&mut self, t: Time) {
        for bc in &mut self.bcs {
            bc.set_time(t.max(0.0));
        }
    }

    /// Solves the implicit part for `a`.
    fn solve_implicit(&mut self, a: &mut Array) -> Result<()> {
        for bc in &self.bcs {
            bc.apply_before_solving(&mut self.implicit_part, a)?;
        }
        *a = self.implicit_part.solve_for(a)?;
        for bc in &self.bcs {
            bc.apply_after_solving(a)?;
        }
        Ok(())
    }
}

/// Finite-difference rollback driver (`QuantLib::FiniteDifferenceModel`).
#[derive(Debug)]
pub struct FiniteDifferenceModel<S> {
    evolver: S,
    stopping_times: Vec<Time>,
}

impl<S> FiniteDifferenceModel<S> {
    /// Creates a model wrapping `evolver` with sorted deduplicated `stopping_times`.
    pub fn new(evolver: S, mut stopping_times: Vec<Time>) -> Self {
        stopping_times.sort_by(f64::total_cmp);
        stopping_times.dedup_by(|a, b| close(*a, *b));
        Self {
            evolver,
            stopping_times,
        }
    }

    /// Mutable access to the underlying evolver.
    pub const fn evolver_mut(&mut self) -> &mut S {
        &mut self.evolver
    }

    /// Immutable access to the underlying evolver.
    pub const fn evolver(&self) -> &S {
        &self.evolver
    }

    /// Stopping times.
    pub fn stopping_times(&self) -> &[Time] {
        &self.stopping_times
    }
}

/// Trait implemented by time-stepping schemes driven by [`FiniteDifferenceModel`].
pub trait FiniteDifferenceEvolver: Send + Sync {
    /// Sets the current step size `dt`.
    fn set_step(&mut self, dt: Time);

    /// Steps array `a` backwards from time `t` by `dt`.
    fn step(&mut self, a: &mut Array, t: Time) -> Result<()>;
}

/// Any FDM scheme can drive a [`FiniteDifferenceModel`] directly, as in C++
/// `FiniteDifferenceModel<HundsdorferScheme>`.
impl<T: crate::finitedifferences::schemes::FdmScheme> FiniteDifferenceEvolver for T {
    fn set_step(&mut self, dt: Time) {
        crate::finitedifferences::schemes::FdmScheme::set_step(self, dt);
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        crate::finitedifferences::schemes::FdmScheme::step(self, a, t)
    }
}

impl FiniteDifferenceEvolver for TridiagonalTrBdf2 {
    fn set_step(&mut self, dt: Time) {
        Self::set_step(self, dt);
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        Self::step(self, a, t)
    }
}

impl FiniteDifferenceEvolver for MixedScheme {
    fn set_step(&mut self, dt: Time) {
        Self::set_step(self, dt);
    }

    fn step(&mut self, a: &mut Array, t: Time) -> Result<()> {
        Self::step(self, a, t)
    }
}

impl<S: FiniteDifferenceEvolver> FiniteDifferenceModel<S> {
    /// Evolves solution `a` backwards from `from` to `to` over `steps` steps,
    /// honouring [`Self::stopping_times`] and applying `condition` after each step.
    pub fn rollback(
        &mut self,
        a: &mut Array,
        from: Time,
        to: Time,
        steps: Size,
        condition: Option<&dyn StepCondition>,
    ) -> Result<()> {
        ql_require!(from >= to, "trying to roll back from {from} to {to}");
        ql_require!(steps > 0, "number of steps must be positive");

        if close(from, to) {
            return Ok(());
        }

        // a stopping time at `from` (e.g. a dividend paid at maturity) applies
        // before the first step, as in C++
        if let Some(cond) = condition
            && self.stopping_times.last().is_some_and(|&t| close(t, from))
        {
            cond.apply_to(a, from)?;
        }

        let dt = (from - to) / steps as Real;
        let mut grid_times: Vec<Time> = (0..=steps).map(|i| to + i as Real * dt).collect();
        for &st in &self.stopping_times {
            if st >= to && st <= from && !grid_times.iter().any(|&gt| close(gt, st)) {
                grid_times.push(st);
            }
        }
        grid_times.sort_by(f64::total_cmp);
        grid_times.dedup_by(|x, y| close(*x, *y));

        let mut last_dt = f64::NAN;
        for i in (1..grid_times.len()).rev() {
            let now = grid_times[i];
            let next = grid_times[i - 1];
            let step_dt = now - next;
            if !close(step_dt, last_dt) {
                self.evolver.set_step(step_dt);
                last_dt = step_dt;
            }
            self.evolver.step(a, now)?;
            if let Some(cond) = condition {
                cond.apply_to(a, next)?;
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tr_bdf2_matches_cpp() -> Result<()> {
        let h = 0.05;
        let mut l = TridiagonalOperator::with_size(41)?;
        l.set_first_row(0.0, 0.0)?;
        l.set_mid_rows(
            -0.02 / (h * h) + 0.01 / (2.0 * h),
            2.0 * 0.02 / (h * h) + 0.05,
            -0.02 / (h * h) - 0.01 / (2.0 * h),
        )?;
        l.set_last_row(0.0, 0.0)?;
        let scheme = TridiagonalTrBdf2::new(
            l,
            vec![
                Box::new(NeumannBc::new(-0.04, BoundaryConditionSide::Lower)),
                Box::new(DirichletBc::new(0.0, BoundaryConditionSide::Upper)),
            ],
        )?;
        let mut u: Array = (0..41)
            .map(|i| (1.0 - Real::from(i) * h).max(0.0))
            .collect();
        FiniteDifferenceModel::new(scheme, Vec::new()).rollback(&mut u, 0.5, 0.0, 5, None)?;
        for (i, expected) in [
            (0, 0.946_454_960_181),
            (10, 0.482_787_327_54),
            (20, 0.051_779_659_933_6),
            (30, 1.190_044_502_69e-5),
        ] {
            assert!(
                (u[i] - expected).abs() < 1e-11,
                "{i}: {} instead of {expected}",
                u[i]
            );
        }
        Ok(())
    }

    #[test]
    fn zero_condition_removes_negative_values() -> Result<()> {
        let mut a = Array::from_vec(vec![-1.0, 0.0, 2.0]);
        ZeroCondition.apply_to(&mut a, 0.5)?;
        assert_eq!(a.as_slice(), &[0.0, 0.0, 2.0]);
        Ok(())
    }
}
