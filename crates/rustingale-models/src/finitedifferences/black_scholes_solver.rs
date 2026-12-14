//! Black-Scholes finite-difference solver and the vanilla step conditions
//! (`ql/methods/finitedifferences/solvers/fdmblackscholessolver.{hpp,cpp}` and
//! `FdmStepConditionComposite::vanillaComposite` in
//! `ql/methods/finitedifferences/stepconditions/fdmstepconditioncomposite.cpp`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{Real, Result, Time};
use rustingale_methods::finitedifferences::{
    Fdm1DimSolver, FdmAmericanStepCondition, FdmBermudanStepCondition, FdmInnerValueCalculator,
    FdmMesher, FdmSchemeDesc, FdmSolverDesc, FdmStepConditionComposite, StepCondition,
};
use rustingale_time::{Date, DayCounter, Exercise, ExerciseType};

use super::{FdmBlackScholesOp, FdmDividendHandler, FdmQuantoHelper};
use crate::processes::GeneralizedBlackScholesProcess;

/// Step conditions of a vanilla option: discrete dividends and early exercise
/// (`QuantLib::FdmStepConditionComposite::vanillaComposite`).
///
/// Dividends paid between `reference_date` and the last exercise date shift the
/// solution on `mesher`'s first direction; their times, and the same times plus
/// `1e-5` for smoother convergence, are stopping times. American exercise floors
/// the solution at `calculator`'s inner value from the first exercise date on;
/// Bermudan exercise does so at each exercise date, which become stopping times.
///
/// # Errors
/// Returns an error if a dividend amount or the exercise dates cannot be computed.
pub fn vanilla_step_conditions(
    dividends: &[Arc<dyn Dividend>],
    exercise: &Exercise,
    mesher: &Arc<dyn FdmMesher>,
    calculator: &Arc<dyn FdmInnerValueCalculator>,
    reference_date: Date,
    day_counter: &DayCounter,
) -> Result<FdmStepConditionComposite> {
    let mut stopping_times: Vec<Vec<Time>> = Vec::new();
    let mut conditions: Vec<Arc<dyn StepCondition>> = Vec::new();
    let maturity_date = exercise.last_date()?;

    if !dividends.is_empty() {
        let paid: Vec<Arc<dyn Dividend>> = dividends
            .iter()
            .filter(|d| (reference_date..=maturity_date).contains(&d.date()))
            .cloned()
            .collect();
        let handler =
            FdmDividendHandler::new(&paid, Arc::clone(mesher), reference_date, day_counter, 0)?;
        let maturity = day_counter.year_fraction(reference_date, maturity_date);
        let times: Vec<Time> = handler
            .dividend_times()
            .iter()
            .map(|&t| t.min(maturity))
            .collect();
        stopping_times.push(times.iter().map(|&t| (t + 1e-5).min(maturity)).collect());
        stopping_times.push(times);
        conditions.push(Arc::new(handler));
    }

    match exercise.exercise_type() {
        ExerciseType::European => {}
        ExerciseType::American => {
            let start = day_counter.year_fraction(reference_date, exercise.date(0)?);
            conditions.push(Arc::new(FdmAmericanStepCondition::new(
                Arc::clone(mesher),
                Arc::clone(calculator),
                start,
            )));
        }
        ExerciseType::Bermudan => {
            let times: Vec<Time> = exercise
                .dates()
                .iter()
                .map(|&d| day_counter.year_fraction(reference_date, d))
                .collect();
            stopping_times.push(times.clone());
            conditions.push(Arc::new(FdmBermudanStepCondition::new(
                times,
                Arc::clone(mesher),
                Arc::clone(calculator),
            )));
        }
        _ => {
            return Err(rustingale_core::QlError::InvalidArgument(format!(
                "unsupported exercise type: {:?}",
                exercise.exercise_type()
            )));
        }
    }
    Ok(FdmStepConditionComposite::new(&stopping_times, conditions))
}

/// Where the Black-Scholes finite-difference operator takes its volatility from.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum FdmBlackScholesVolatility {
    /// The Black forward variance at the strike (C++ `localVol = false`).
    #[default]
    Black,
    /// The process's local volatility at each grid point (C++ `localVol = true`).
    Local {
        /// Volatility used where the local volatility cannot be computed; with
        /// `None` such points are an error (C++ `illegalLocalVolOverwrite`).
        illegal_local_vol_overwrite: Option<Real>,
    },
}

/// Black-Scholes solver on an `ln S` mesher (`QuantLib::FdmBlackScholesSolver`).
///
/// C++ is a lazy object observing the process; this rolls back when built.
#[derive(Debug, Clone)]
pub struct FdmBlackScholesSolver {
    solver: Fdm1DimSolver,
}

impl FdmBlackScholesSolver {
    /// Solves `desc` under `process` with `scheme`; with
    /// [`FdmBlackScholesVolatility::Black`] the variance is taken at `strike`.
    /// A quanto helper lowers the drift by its adjustment.
    ///
    /// # Errors
    /// Returns an error if the operator, rollback or interpolation fails.
    pub fn new(
        process: &GeneralizedBlackScholesProcess,
        strike: Real,
        desc: &FdmSolverDesc,
        scheme: FdmSchemeDesc,
        volatility: FdmBlackScholesVolatility,
        quanto_helper: Option<Arc<FdmQuantoHelper>>,
    ) -> Result<Self> {
        let op = match volatility {
            FdmBlackScholesVolatility::Black => {
                FdmBlackScholesOp::new(&desc.mesher, process, strike, 0)?
            }
            FdmBlackScholesVolatility::Local {
                illegal_local_vol_overwrite,
            } => FdmBlackScholesOp::with_local_vol(
                &desc.mesher,
                process,
                illegal_local_vol_overwrite,
                0,
            )?,
        }
        .with_quanto_helper(quanto_helper);
        Ok(Self {
            solver: Fdm1DimSolver::new(desc, scheme, Box::new(op))?,
        })
    }

    /// Value at spot `s`.
    ///
    /// # Errors
    /// Returns an error if `ln s` is outside the grid.
    pub fn value_at(&self, s: Real) -> Result<Real> {
        self.solver.interpolate_at(s.ln())
    }

    /// Delta at spot `s`.
    ///
    /// # Errors
    /// Returns an error if `ln s` is outside the grid.
    pub fn delta_at(&self, s: Real) -> Result<Real> {
        Ok(self.solver.derivative_x(s.ln())? / s)
    }

    /// Gamma at spot `s`.
    ///
    /// # Errors
    /// Returns an error if `ln s` is outside the grid.
    pub fn gamma_at(&self, s: Real) -> Result<Real> {
        let x = s.ln();
        Ok((self.solver.derivative_xx(x)? - self.solver.derivative_x(x)?) / (s * s))
    }

    /// Theta at spot `s`; `None` if a stopping time is at `0`.
    ///
    /// # Errors
    /// Returns an error if `ln s` is outside the grid.
    pub fn theta_at(&self, s: Real) -> Result<Option<Real>> {
        self.solver.theta_at(s.ln())
    }
}
