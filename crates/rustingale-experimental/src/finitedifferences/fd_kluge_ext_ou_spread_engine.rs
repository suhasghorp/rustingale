//! Finite-difference engine for options on power and fuel
//! (`ql/experimental/finitedifferences/fdklugeextouspreadengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Result, Size};
use rustingale_instruments::{BasketOption, OptionResults, PricingEngine};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    FdmInnerValueCalculator, FdmMesher, FdmMesherComposite, FdmNdimSolver, FdmSchemeDesc,
};
use rustingale_models::finitedifferences::vanilla_step_conditions;
use rustingale_termstructures::yields::YieldTermStructure;

use super::inner_values::{ExpPrice, PriceFunction, shape_value};
use super::{FdmKlugeExtOuOp, LogPriceShape, jump_mesher, process_mesher, solver_desc};
use crate::processes::KlugeExtOuProcess;

/// Prices options on the power and fuel prices of a [`KlugeExtOuProcess`] by
/// finite differences (`QuantLib::FdKlugeExtOUSpreadEngine`).
///
/// The basket's first price is the power's, its second the fuel's. European,
/// American and Bermudan exercise are handled. Only the value is given. An
/// option whose last date is past is worth nothing, and one expiring today
/// its payoff.
#[derive(Clone)]
pub struct FdKlugeExtOuSpreadEngine {
    process: KlugeExtOuProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    fuel_shape: Option<LogPriceShape>,
    power_shape: Option<LogPriceShape>,
    t_grid: Size,
    x_grid: Size,
    y_grid: Size,
    u_grid: Size,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdKlugeExtOuSpreadEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdKlugeExtOuSpreadEngine")
            .field("process", &self.process)
            .field("fuel_shape", &self.fuel_shape)
            .field("power_shape", &self.power_shape)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("y_grid", &self.y_grid)
            .field("u_grid", &self.u_grid)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdKlugeExtOuSpreadEngine {
    /// Engine on `process`, discounting on `discount_curve`, with C++'s
    /// defaults: 25 time steps, 50 by 10 by 25 grid points and the
    /// Hundsdorfer scheme.
    #[must_use]
    pub fn new(process: KlugeExtOuProcess, discount_curve: Arc<dyn YieldTermStructure>) -> Self {
        Self {
            process,
            discount_curve,
            fuel_shape: None,
            power_shape: None,
            t_grid: 25,
            x_grid: 50,
            y_grid: 10,
            u_grid: 25,
            scheme: FdmSchemeDesc::hundsdorfer(),
        }
    }

    /// Adds `fuel_shape` to the log of the fuel's price.
    #[must_use]
    pub fn with_fuel_shape(mut self, fuel_shape: LogPriceShape) -> Self {
        self.fuel_shape = Some(fuel_shape);
        self
    }

    /// Adds `power_shape` to the log of the power's price.
    #[must_use]
    pub fn with_power_shape(mut self, power_shape: LogPriceShape) -> Self {
        self.power_shape = Some(power_shape);
        self
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `x_grid` grid points for the power's diffusive part.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Uses `y_grid` grid points for the power's jump part.
    #[must_use]
    pub const fn with_y_grid(mut self, y_grid: Size) -> Self {
        self.y_grid = y_grid;
        self
    }

    /// Uses `u_grid` grid points for the fuel.
    #[must_use]
    pub const fn with_u_grid(mut self, u_grid: Size) -> Self {
        self.u_grid = u_grid;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

impl PricingEngine<BasketOption> for FdKlugeExtOuSpreadEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let day_counter = self.discount_curve.day_counter();
        let reference_date = self.discount_curve.reference_date();
        let exercise = option.exercise();
        let maturity_date = exercise.last_date()?;
        if maturity_date < reference_date {
            return Ok(OptionResults::expired());
        }
        let payoff = option.payoff().clone();
        let (power, fuel) = (self.process.power(), self.process.fuel());
        let (x0, y0, u0) = (power.diffusive().x0(), power.y0(), fuel.x0());
        let maturity = day_counter.year_fraction(reference_date, maturity_date);
        if maturity <= 0.0 {
            let prices = [
                (x0 + y0 + shape_value(self.power_shape.as_ref(), 0.0)?).exp(),
                (u0 + shape_value(self.fuel_shape.as_ref(), 0.0)?).exp(),
            ];
            return Ok(OptionResults::from_value(payoff.value(&prices)?));
        }

        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_3d(
            process_mesher(self.x_grid, power.diffusive(), maturity)?,
            jump_mesher(self.y_grid, power)?,
            process_mesher(self.u_grid, fuel, maturity)?,
        )?);
        let prices = [
            ExpPrice::new(Arc::clone(&mesher), self.power_shape.clone(), &[0, 1]),
            ExpPrice::new(Arc::clone(&mesher), self.fuel_shape.clone(), &[2]),
        ];
        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(PriceFunction::new(prices, move |prices: [_; 2]| {
                payoff.value(&prices)
            }));
        let conditions = vanilla_step_conditions(
            &[],
            exercise,
            &mesher,
            &calculator,
            reference_date,
            day_counter,
        )?;
        let op =
            FdmKlugeExtOuOp::new(&mesher, &self.process, Arc::clone(&self.discount_curve), 16)?;
        let desc = solver_desc(mesher, conditions, calculator, maturity, self.t_grid);
        let solver = FdmNdimSolver::new(&desc, self.scheme, Box::new(op))?;
        Ok(OptionResults::from_value(
            solver.interpolate_at(&[x0, y0, u0])?,
        ))
    }
}
