//! Finite-difference engine for vanilla options on the Kluge process
//! (`ql/experimental/finitedifferences/fdextoujumpvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, Result, Size};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    Fdm2DimSolver, FdmInnerValueCalculator, FdmMesher, FdmMesherComposite, FdmSchemeDesc,
};
use rustingale_models::finitedifferences::vanilla_step_conditions;
use rustingale_termstructures::yields::YieldTermStructure;

use super::inner_values::{ExpPrice, PriceFunction, shape_value};
use super::{FdmExtOuJumpOp, LogPriceShape, jump_mesher, process_mesher, solver_desc};
use crate::processes::ExtOuWithJumpsProcess;

/// Prices vanilla options on an [`ExtOuWithJumpsProcess`] by finite
/// differences (`QuantLib::FdExtOUJumpVanillaEngine`).
///
/// European, American and Bermudan exercise are handled. Only the value is
/// given. An option whose last date is past is worth nothing, and one
/// expiring today its payoff.
#[derive(Clone)]
pub struct FdExtOuJumpVanillaEngine {
    process: ExtOuWithJumpsProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    shape: Option<LogPriceShape>,
    t_grid: Size,
    x_grid: Size,
    y_grid: Size,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdExtOuJumpVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdExtOuJumpVanillaEngine")
            .field("process", &self.process)
            .field("shape", &self.shape)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("y_grid", &self.y_grid)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdExtOuJumpVanillaEngine {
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

impl PricingEngine<VanillaOption> for FdExtOuJumpVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let day_counter = self.discount_curve.day_counter();
        let reference_date = self.discount_curve.reference_date();
        let exercise = option.exercise();
        let maturity_date = exercise.last_date()?;
        if maturity_date < reference_date {
            return Ok(OptionResults::expired());
        }
        let payoff = *option.payoff();
        let (x0, y0) = (self.process.diffusive().x0(), self.process.y0());
        let maturity = day_counter.year_fraction(reference_date, maturity_date);
        if maturity <= 0.0 {
            let spot = (x0 + y0 + shape_value(self.shape.as_ref(), 0.0)?).exp();
            return Ok(OptionResults::from_value(payoff.value(spot)));
        }

        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            process_mesher(self.x_grid, self.process.diffusive(), maturity)?,
            jump_mesher(self.y_grid, &self.process)?,
        )?);
        let price = ExpPrice::new(Arc::clone(&mesher), self.shape.clone(), &[0, 1]);
        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(PriceFunction::new([price], move |[s]| Ok(payoff.value(s))));
        let conditions = vanilla_step_conditions(
            &[],
            exercise,
            &mesher,
            &calculator,
            reference_date,
            day_counter,
        )?;
        let op = FdmExtOuJumpOp::new(&mesher, &self.process, Arc::clone(&self.discount_curve), 32)?;
        let desc = solver_desc(mesher, conditions, calculator, maturity, self.t_grid);
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;
        Ok(OptionResults::from_value(solver.interpolate_at(x0, y0)?))
    }
}
