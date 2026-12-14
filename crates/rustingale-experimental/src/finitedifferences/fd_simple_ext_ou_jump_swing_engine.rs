//! Finite-difference engine for swing options on the Kluge process
//! (`ql/experimental/finitedifferences/fdsimpleextoujumpswingengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaSwingOption};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    Fdm3DimSolver, FdmMesher, FdmMesherComposite, FdmSchemeDesc, FdmSimpleSwingCondition,
    FdmStepConditionComposite, FdmZeroInnerValue, Uniform1dMesher,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::inner_values::{ExpPrice, PriceFunction, shape_value};
use super::{FdmExtOuJumpOp, LogPriceShape, jump_mesher, process_mesher, solver_desc};
use crate::processes::ExtOuWithJumpsProcess;

/// Prices swing options on an [`ExtOuWithJumpsProcess`] by finite
/// differences (`QuantLib::FdSimpleExtOUJumpSwingEngine`).
///
/// The third direction of the mesh counts the exercises used. Only the value
/// is given. An option whose last date is past is worth nothing, and one
/// with only today left its payoff.
#[derive(Clone)]
pub struct FdSimpleExtOuJumpSwingEngine {
    process: ExtOuWithJumpsProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    shape: Option<LogPriceShape>,
    t_grid: Size,
    x_grid: Size,
    y_grid: Size,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdSimpleExtOuJumpSwingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdSimpleExtOuJumpSwingEngine")
            .field("process", &self.process)
            .field("shape", &self.shape)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("y_grid", &self.y_grid)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdSimpleExtOuJumpSwingEngine {
    /// Engine on `process`, discounting on `discount_curve`, with C++'s
    /// defaults: 50 time steps, 200 by 50 grid points and the Hundsdorfer
    /// scheme.
    #[must_use]
    pub fn new(
        process: ExtOuWithJumpsProcess,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            process,
            discount_curve,
            shape: None,
            t_grid: 50,
            x_grid: 200,
            y_grid: 50,
            scheme: FdmSchemeDesc::hundsdorfer(),
        }
    }

    /// Adds `shape` to the log of the underlying's price.
    #[must_use]
    pub fn with_shape(mut self, shape: LogPriceShape) -> Self {
        self.shape = Some(shape);
        self
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `x_grid` grid points for the diffusive part.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Uses `y_grid` grid points for the jump part.
    #[must_use]
    pub const fn with_y_grid(mut self, y_grid: Size) -> Self {
        self.y_grid = y_grid;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

impl PricingEngine<VanillaSwingOption> for FdSimpleExtOuJumpSwingEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaSwingOption) -> Result<OptionResults> {
        let reference_date = self.discount_curve.reference_date();
        let exercise = option.exercise();
        if exercise.exercise().last_date()? < reference_date {
            return Ok(OptionResults::expired());
        }
        let times = exercise.exercise_times(self.discount_curve.day_counter(), reference_date)?;
        let maturity = times.last().copied().unwrap_or_default();
        let (x0, y0) = (self.process.diffusive().x0(), self.process.y0());
        if maturity <= 0.0 {
            let spot = (x0 + y0 + shape_value(self.shape.as_ref(), 0.0)?).exp();
            return Ok(OptionResults::from_value(option.final_value(spot)));
        }

        let rights = option.max_exercise_rights();
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_3d(
            process_mesher(self.x_grid, self.process.diffusive(), maturity)?,
            jump_mesher(self.y_grid, &self.process)?,
            Arc::new(Uniform1dMesher::new(0.0, rights as Real, rights + 1)?),
        )?);
        let payoff = *option.payoff();
        let price = ExpPrice::new(Arc::clone(&mesher), self.shape.clone(), &[0, 1]);
        let condition = FdmSimpleSwingCondition::new(
            times.clone(),
            Arc::clone(&mesher),
            Arc::new(PriceFunction::new([price], move |[s]| Ok(payoff.value(s)))),
            2,
            option.min_exercise_rights(),
        )?;
        let conditions = FdmStepConditionComposite::new(&[times], vec![Arc::new(condition)]);
        let op = FdmExtOuJumpOp::new(&mesher, &self.process, Arc::clone(&self.discount_curve), 32)?;
        let desc = solver_desc(
            mesher,
            conditions,
            Arc::new(FdmZeroInnerValue),
            maturity,
            self.t_grid,
        );
        let solver = Fdm3DimSolver::new(&desc, self.scheme, Box::new(op))?;
        Ok(OptionResults::from_value(
            solver.interpolate_at(x0, y0, 0.0)?,
        ))
    }
}
