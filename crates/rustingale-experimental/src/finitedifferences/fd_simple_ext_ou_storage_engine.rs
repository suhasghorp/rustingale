//! Finite-difference engine for storage options
//! (`ql/experimental/finitedifferences/fdsimpleextoustorageengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, close_enough_n, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaStorageOption};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, Fdm2DimSolver, FdmInnerValueCalculator, FdmLinearOpIterator, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, FdmSimpleStorageCondition, FdmStepConditionComposite,
    Predefined1dMesher, Uniform1dMesher,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::inner_values::{ExpPrice, PriceFunction, shape_value};
use super::{FdmExtendedOrnsteinUhlenbeckOp, LogPriceShape, process_mesher, solver_desc};
use crate::processes::ExtendedOrnsteinUhlenbeckProcess;

/// Prices storage options on the exponential of an
/// [`ExtendedOrnsteinUhlenbeckProcess`] by finite differences
/// (`QuantLib::FdSimpleExtOUStorageEngine`).
///
/// The second direction of the mesh is the storage's content. Unless
/// [`Self::with_y_grid`] is called its points are those reached by trading
/// at the full rate from an empty or a full storage. Only the value is
/// given.
///
/// Deviations: what is left in the storage at the end is sold at the market
/// price, including the shape; C++ leaves the shape out there. An option
/// whose last date is past is worth nothing.
#[derive(Clone)]
pub struct FdSimpleExtOuStorageEngine {
    process: ExtendedOrnsteinUhlenbeckProcess,
    discount_curve: Arc<dyn YieldTermStructure>,
    shape: Option<LogPriceShape>,
    t_grid: Size,
    x_grid: Size,
    y_grid: Option<Size>,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdSimpleExtOuStorageEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdSimpleExtOuStorageEngine")
            .field("process", &self.process)
            .field("shape", &self.shape)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("y_grid", &self.y_grid)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdSimpleExtOuStorageEngine {
    /// Engine on `process`, discounting on `discount_curve`, with C++'s
    /// defaults: 50 time steps, 100 grid points for the price and the
    /// Douglas scheme.
    #[must_use]
    pub fn new(
        process: ExtendedOrnsteinUhlenbeckProcess,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            process,
            discount_curve,
            shape: None,
            t_grid: 50,
            x_grid: 100,
            y_grid: None,
            scheme: FdmSchemeDesc::douglas(),
        }
    }

    /// Adds `shape` to the log of the commodity's price.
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

    /// Uses `x_grid` grid points for the price.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Uses `y_grid` equally spaced points for the storage's content.
    #[must_use]
    pub const fn with_y_grid(mut self, y_grid: Size) -> Self {
        self.y_grid = Some(y_grid);
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }

    fn storage_mesher(&self, option: &VanillaStorageOption) -> Result<Arc<dyn Fdm1dMesher>> {
        let capacity = option.capacity();
        if let Some(size) = self.y_grid {
            return Ok(Arc::new(Uniform1dMesher::new(0.0, capacity, size)?));
        }
        let mut loads = Vec::new();
        let mut steps = 0.0;
        while steps * option.change_rate() <= capacity {
            let load = steps * option.change_rate();
            loads.extend([load, capacity - load]);
            steps += 1.0;
        }
        loads.sort_by(Real::total_cmp);
        loads.dedup_by(|a, b| close_enough_n(*a, *b, 100));
        Ok(Arc::new(Predefined1dMesher::new(&loads)?))
    }
}

/// The market value of the storage's content.
struct StorageValue {
    price: ExpPrice,
    mesher: Arc<dyn FdmMesher>,
}

impl FdmInnerValueCalculator for StorageValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Real) -> Result<Real> {
        Ok(self.price.value(iter, t)? * self.mesher.location(iter, 1))
    }
}

impl PricingEngine<VanillaStorageOption> for FdSimpleExtOuStorageEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaStorageOption) -> Result<OptionResults> {
        let day_counter = self.discount_curve.day_counter();
        let reference_date = self.discount_curve.reference_date();
        let maturity_date = option.exercise().last_date()?;
        if maturity_date < reference_date {
            return Ok(OptionResults::expired());
        }
        let x0 = self.process.x0();
        let maturity = day_counter.year_fraction(reference_date, maturity_date);
        if maturity <= 0.0 {
            let spot = (x0 + shape_value(self.shape.as_ref(), 0.0)?).exp();
            return Ok(OptionResults::from_value(spot * option.load()));
        }
        let times: Vec<Real> = option
            .exercise()
            .dates()
            .iter()
            .map(|&date| day_counter.year_fraction(reference_date, date))
            .collect();
        ql_require!(
            times.iter().all(|&t| t >= 0.0),
            "exercise dates must not contain past date"
        );

        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            process_mesher(self.x_grid, &self.process, maturity)?,
            self.storage_mesher(option)?,
        )?);
        let price = ExpPrice::new(Arc::clone(&mesher), self.shape.clone(), &[0]);
        let condition = FdmSimpleStorageCondition::new(
            times.clone(),
            Arc::clone(&mesher),
            Arc::new(PriceFunction::new([price.clone()], |[s]| Ok(s))),
            option.change_rate(),
        )?;
        let conditions = FdmStepConditionComposite::new(&[times], vec![Arc::new(condition)]);
        let op = FdmExtendedOrnsteinUhlenbeckOp::new(
            &mesher,
            self.process.clone(),
            Some(Arc::clone(&self.discount_curve)),
            0,
        )?;
        let calculator = StorageValue {
            price,
            mesher: Arc::clone(&mesher),
        };
        let desc = solver_desc(
            mesher,
            conditions,
            Arc::new(calculator),
            maturity,
            self.t_grid,
        );
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;
        Ok(OptionResults::from_value(
            solver.interpolate_at(x0, option.load())?,
        ))
    }
}
