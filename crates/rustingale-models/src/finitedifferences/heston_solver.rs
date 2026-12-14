//! Finite-difference Heston solver
//! (`ql/methods/finitedifferences/solvers/fdmhestonsolver.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result};
use rustingale_methods::finitedifferences::{Fdm2DimSolver, FdmSchemeDesc, FdmSolverDesc};
use rustingale_termstructures::volatility::LocalVolTermStructure;

use super::{FdmHestonOp, FdmQuantoHelper};
use crate::processes::HestonProcess;

/// Heston (or stochastic local volatility) solver on a `(ln S, v)` mesher
/// (`QuantLib::FdmHestonSolver`).
///
/// C++ is a lazy object observing the process; this rolls back when built.
#[derive(Debug, Clone)]
pub struct FdmHestonSolver {
    solver: Fdm2DimSolver,
    rho: Real,
    sigma: Real,
}

impl FdmHestonSolver {
    /// Solves `desc` under `process` with `scheme` (C++ default: Hundsdorfer),
    /// optional leverage function, mixing factor (C++ default `1`) and quanto
    /// helper.
    ///
    /// # Errors
    /// Returns an error if the operator, rollback or interpolation fails.
    pub fn new(
        process: &HestonProcess,
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
        mixing_factor: Real,
        quanto_helper: Option<Arc<FdmQuantoHelper>>,
    ) -> Result<Self> {
        let op = FdmHestonOp::new(&desc.mesher, process, leverage_fct, mixing_factor)?
            .with_quanto_helper(quanto_helper);
        Ok(Self {
            solver: Fdm2DimSolver::new(desc, scheme, Box::new(op))?,
            rho: process.rho(),
            sigma: process.sigma(),
        })
    }

    /// Value at spot `s` and variance `v`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn value_at(&self, s: Real, v: Real) -> Result<Real> {
        self.solver.interpolate_at(s.ln(), v)
    }

    /// Theta at `(s, v)`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn theta_at(&self, s: Real, v: Real) -> Result<Option<Real>> {
        self.solver.theta_at(s.ln(), v)
    }

    /// First derivative in the spot. This is not the model-implied delta (see
    /// Mercurio & Morini, "A Note on Hedging with Local and Stochastic Volatility
    /// Models").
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

    /// Minimum-variance delta: the spot delta plus the variance sensitivity times
    /// `rho · sigma / s`.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn mean_variance_delta_at(&self, s: Real, v: Real) -> Result<Real> {
        let alpha = self.rho * self.sigma / s;
        Ok(self.delta_at(s, v)? + alpha * self.solver.derivative_y(s.ln(), v)?)
    }

    /// Minimum-variance gamma.
    ///
    /// # Errors
    /// Returns an error outside the grid.
    pub fn mean_variance_gamma_at(&self, s: Real, v: Real) -> Result<Real> {
        let x = s.ln();
        let alpha = self.rho * self.sigma / s;
        Ok(self.gamma_at(s, v)?
            + self.solver.derivative_yy(x, v)? * alpha * alpha
            + 2.0 * self.solver.derivative_xy(x, v)? * alpha / s)
    }
}
