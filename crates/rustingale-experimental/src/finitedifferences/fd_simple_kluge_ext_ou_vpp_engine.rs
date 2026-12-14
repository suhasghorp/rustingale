//! Finite-difference engine for virtual power plants
//! (`ql/experimental/finitedifferences/fdsimpleklugeextouvppengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine};
use rustingale_math::Array;
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    FdmMesher, FdmMesherComposite, FdmNdimSolver, FdmSchemeDesc, FdmStepConditionComposite,
    FdmZeroInnerValue, StepCondition, Uniform1dMesher,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::dyn_prog_vpp_intrinsic_value_engine::largest;
use super::inner_values::{ExpPrice, PriceFunction};
use super::{
    FdmKlugeExtOuOp, FdmVppStepCondition, LogPriceShape, VanillaVppOption, VppPrices, jump_mesher,
    process_mesher, solver_desc,
};
use crate::processes::KlugeExtOuProcess;

/// Prices virtual power plants on a [`KlugeExtOuProcess`] by finite
/// differences (`QuantLib::FdSimpleKlugeExtOUVPPEngine`).
///
/// The fourth direction of the mesh is the plant's state; the value is that
/// of the best state to start in. Only the value is given. A plant whose
/// last date is past is worth nothing.
///
/// Deviation: the plant generates at the exercise times only. C++ also lets
/// it at the steps of the time grid, so with more than one of these the
/// value counts periods twice.
#[derive(Clone)]
pub struct FdSimpleKlugeExtOuVppEngine {
    process: KlugeExtOuProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    fuel_shape: Option<LogPriceShape>,
    power_shape: Option<LogPriceShape>,
    t_grid: Size,
    x_grid: Size,
    y_grid: Size,
    u_grid: Size,
    fuel_cost_addon: Real,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdSimpleKlugeExtOuVppEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdSimpleKlugeExtOuVppEngine")
            .field("process", &self.process)
            .field("fuel_shape", &self.fuel_shape)
            .field("power_shape", &self.power_shape)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("y_grid", &self.y_grid)
            .field("u_grid", &self.u_grid)
            .field("fuel_cost_addon", &self.fuel_cost_addon)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdSimpleKlugeExtOuVppEngine {
    /// Engine on `process`, discounting on `discount_curve`, with C++'s
    /// defaults: one time step between the exercise times, 50 by 10 by 20
    /// grid points and the Hundsdorfer scheme.
    #[must_use]
    pub fn new(process: KlugeExtOuProcess, discount_curve: Arc<dyn YieldTermStructure>) -> Self {
        Self {
            process,
            discount_curve,
            fuel_shape: None,
            power_shape: None,
            t_grid: 1,
            x_grid: 50,
            y_grid: 10,
            u_grid: 20,
            fuel_cost_addon: 0.0,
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

    /// Uses `t_grid` time steps, besides those at the exercise times.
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

    /// Adds `fuel_cost_addon` to the fuel's price, such as the cost of
    /// emission rights (default zero).
    #[must_use]
    pub const fn with_fuel_cost_addon(mut self, fuel_cost_addon: Real) -> Self {
        self.fuel_cost_addon = fuel_cost_addon;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

/// The plant's condition, at the exercise times only.
struct AtTimes {
    condition: FdmVppStepCondition,
    times: Vec<Time>,
}

impl StepCondition for AtTimes {
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        // a tolerance, as the stopping times are merged with `close`
        if self.times.iter().any(|e| (e - t).abs() < 1.0e-12) {
            self.condition.apply_to(a, t)?;
        }
        Ok(())
    }
}

impl PricingEngine<VanillaVppOption> for FdSimpleKlugeExtOuVppEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaVppOption) -> Result<OptionResults> {
        let reference_date = self.discount_curve.reference_date();
        let exercise = option.exercise();
        if exercise.exercise().last_date()? < reference_date {
            return Ok(OptionResults::expired());
        }
        let times = exercise.exercise_times(self.discount_curve.day_counter(), reference_date)?;
        let maturity = times.last().copied().unwrap_or_default();
        ql_require!(
            maturity > 0.0,
            "exercise times after the reference date required"
        );

        let (power, fuel) = (self.process.power(), self.process.fuel());
        let terms = *option.terms();
        let states = FdmVppStepCondition::number_of_states(&terms);
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(vec![
            process_mesher(self.x_grid, power.diffusive(), maturity)?,
            jump_mesher(self.y_grid, power)?,
            process_mesher(self.u_grid, fuel, maturity)?,
            Arc::new(Uniform1dMesher::new(0.0, 1.0, states)?),
        ])?);
        let power_price = ExpPrice::new(Arc::clone(&mesher), self.power_shape.clone(), &[0, 1]);
        let fuel_price = ExpPrice::new(Arc::clone(&mesher), self.fuel_shape.clone(), &[2]);
        let prices = VppPrices {
            fuel: Arc::new(PriceFunction::new([fuel_price.clone()], |[fuel]| Ok(fuel))),
            spark_spread: Arc::new(PriceFunction::new(
                [power_price, fuel_price],
                move |[power, fuel]| Ok(power - terms.heat_rate * fuel),
            )),
            fuel_cost_addon: self.fuel_cost_addon,
        };
        let condition = AtTimes {
            condition: FdmVppStepCondition::new(terms, prices, Arc::clone(&mesher), 3)?,
            times: times.clone(),
        };
        let conditions = FdmStepConditionComposite::new(&[times], vec![Arc::new(condition)]);
        let op =
            FdmKlugeExtOuOp::new(&mesher, &self.process, Arc::clone(&self.discount_curve), 16)?;
        let desc = solver_desc(
            mesher,
            conditions,
            Arc::new(FdmZeroInnerValue),
            maturity,
            self.t_grid,
        );
        let solver = FdmNdimSolver::new(&desc, self.scheme, Box::new(op))?;

        // inside the mesh, whatever the rounding
        let last = (states - 1) as Real;
        let values = (0..states)
            .map(|state| {
                let state = (state as Real / last).clamp(1.0e-8, 1.0 - 1.0e-8);
                solver.interpolate_at(&[power.diffusive().x0(), power.y0(), fuel.x0(), state])
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(OptionResults::from_value(largest(values.into_iter())))
    }
}
