//! Callable bonds on short-rate trees
//! (`ql/experimental/callablebonds/treecallablebondengine.{hpp,cpp}` and the
//! option-adjusted spreads of `callablebond.cpp`).

use std::sync::Arc;

use rustingale_core::{Compounding, Real, Result, Size, Spread, ql_require};
use rustingale_instruments::{BondResults, Instrument, PricingEngine, YieldSolverOptions};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::DiscretizedAsset;
use rustingale_models::{ShortRateModel, TermStructureConsistentModel};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, DayCounter, Frequency, InterestRate, TimeGrid};

use super::callable_bond::{CallableBond, CallableBondArguments};
use super::discretized_callable_bond::DiscretizedCallableBond;
use super::spreaded_lattice::SpreadedLattice;

/// How an option-adjusted spread over the curve is quoted.
#[derive(Debug, Clone)]
pub struct SpreadConvention {
    /// Day counter.
    pub day_counter: DayCounter,
    /// Compounding.
    pub compounding: Compounding,
    /// Compounding frequency.
    pub frequency: Frequency,
}

impl SpreadConvention {
    /// The spread over the curve's zero rate at the bond's maturity, quoted
    /// as `self`, turned into one quoted as `target`.
    fn convert(
        &self,
        spread: Spread,
        target: &Self,
        maturity: Date,
        curve: &dyn YieldTermStructure,
    ) -> Result<Spread> {
        let zero = curve
            .zero_rate(
                maturity,
                &self.day_counter,
                self.compounding,
                self.frequency,
                false,
            )?
            .rate();
        let equivalent = |rate| -> Result<Real> {
            Ok(InterestRate::new(
                rate,
                self.day_counter.clone(),
                self.compounding,
                self.frequency,
            )?
            .equivalent_rate_dates(
                target.day_counter.clone(),
                target.compounding,
                target.frequency,
                curve.reference_date(),
                maturity,
                None,
                None,
            )?
            .rate())
        };
        Ok(equivalent(spread + zero)? - equivalent(zero)?)
    }

    fn continuous(&self) -> Self {
        Self {
            day_counter: self.day_counter.clone(),
            compounding: Compounding::Continuous,
            frequency: Frequency::NoFrequency,
        }
    }
}

#[derive(Debug, Clone)]
enum Grid {
    Steps(Size),
    Fixed(TimeGrid),
}

/// Prices callable bonds on a short-rate model's tree, possibly at a spread
/// over its curve (`QuantLib::TreeCallableFixedRateBondEngine` and
/// `TreeCallableZeroCouponBondEngine`).
///
/// C++ asks the bond for its option-adjusted spread, duration and convexity,
/// passing the curve again; they need this engine, which knows its curve, so
/// they are its methods here. As in C++, the prices at a spread are values
/// on the curve's reference date, less the accrued amount at settlement.
#[derive(Clone)]
pub struct TreeCallableBondEngine {
    model: Arc<dyn ShortRateModel>,
    grid: Grid,
    term_structure: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

impl std::fmt::Debug for TreeCallableBondEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreeCallableBondEngine")
            .field("grid", &self.grid)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl TreeCallableBondEngine {
    /// An engine on `model`'s tree with at least `time_steps` steps,
    /// discounting on the model's term structure.
    pub fn new<M>(model: Arc<M>, time_steps: Size, evaluation_date: Date) -> Self
    where
        M: ShortRateModel + TermStructureConsistentModel + 'static,
    {
        let term_structure = Arc::clone(model.term_structure());
        Self::with_term_structure(model, time_steps, term_structure, evaluation_date)
    }

    /// An engine on a model without its own term structure, discounting on
    /// `term_structure`.
    pub fn with_term_structure(
        model: Arc<dyn ShortRateModel>,
        time_steps: Size,
        term_structure: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            model,
            grid: Grid::Steps(time_steps),
            term_structure,
            evaluation_date,
        }
    }

    /// Builds the tree on `grid`, which must hold the times of all payments
    /// and exercises.
    #[must_use]
    pub fn with_time_grid(mut self, grid: TimeGrid) -> Self {
        self.grid = Grid::Fixed(grid);
        self
    }

    /// The value of `bond` with a continuous `spread` added to the short
    /// rate.
    ///
    /// # Errors
    /// Returns an error if the model or the curve fails, or if a fixed grid
    /// misses a payment or exercise time.
    pub fn calculate_with_spread(
        &self,
        bond: &CallableBond,
        spread: Spread,
    ) -> Result<BondResults> {
        let curve = &*self.term_structure;
        let valuation_date = curve.reference_date();
        if bond.is_expired(self.evaluation_date)? {
            return Ok(BondResults {
                value: 0.0,
                settlement_value: 0.0,
                valuation_date,
            });
        }
        let args = CallableBondArguments::new(bond, self.evaluation_date)?;
        let mut asset = DiscretizedCallableBond::new(&args, curve, spread)?;
        let grid = match &self.grid {
            Grid::Steps(steps) => {
                TimeGrid::from_mandatory_times_with_steps(asset.mandatory_times(), *steps)?
            }
            Grid::Fixed(grid) => grid.clone(),
        };
        let mut lattice = self.model.tree(&grid)?;
        if spread != 0.0 {
            lattice = Arc::new(SpreadedLattice::new(lattice, spread));
        }
        asset.set_grid(grid);
        let redemption_time = asset.redemption_time();
        lattice.initialize(&mut asset, redemption_time)?;
        lattice.rollback(&mut asset, 0.0)?;
        let value = lattice.present_value(&asset)?;
        Ok(BondResults {
            value,
            settlement_value: value / curve.discount(args.settlement_date, false)?,
            valuation_date,
        })
    }

    /// The spread over the curve, quoted as `convention`, at which `bond`
    /// is worth `clean_price` (`QuantLib::CallableBond::OAS`); `settlement`
    /// defaults to the bond's settlement date. C++'s defaults are
    /// [`YieldSolverOptions::z_spread`].
    ///
    /// # Errors
    /// Returns an error if nothing is outstanding at settlement, if a
    /// valuation fails or if the solver finds no spread.
    pub fn oas(
        &self,
        bond: &CallableBond,
        clean_price: Real,
        convention: &SpreadConvention,
        settlement: Option<Date>,
        options: YieldSolverOptions,
    ) -> Result<Spread> {
        let (notional, accrued) = self.position(bond, settlement)?;
        let target = (clean_price + accrued) * notional / 100.0;
        let mut solver = Brent::new();
        solver.set_max_evaluations(options.max_iterations);
        let mut error = None;
        let solution = solver.solve_with_step(
            |spread| match self.calculate_with_spread(bond, spread) {
                Ok(results) => target - results.value,
                Err(e) => {
                    error.get_or_insert(e);
                    Real::NAN
                }
            },
            options.accuracy,
            options.guess,
            0.001,
        );
        let spread = error.map_or(solution, Err)?;
        convention
            .continuous()
            .convert(spread, convention, maturity(bond)?, &*self.term_structure)
    }

    /// The clean price of `bond` at the spread `oas` over the curve, quoted
    /// as `convention` (`QuantLib::CallableBond::cleanPriceOAS`);
    /// `settlement` defaults to the bond's settlement date.
    ///
    /// # Errors
    /// Returns an error if nothing is outstanding at settlement or if the
    /// valuation fails.
    pub fn clean_price_oas(
        &self,
        bond: &CallableBond,
        oas: Spread,
        convention: &SpreadConvention,
        settlement: Option<Date>,
    ) -> Result<Real> {
        let (notional, accrued) = self.position(bond, settlement)?;
        let spread = convention.convert(
            oas,
            &convention.continuous(),
            maturity(bond)?,
            &*self.term_structure,
        )?;
        Ok(self.calculate_with_spread(bond, spread)?.value * 100.0 / notional - accrued)
    }

    /// The relative change in the dirty price per unit of spread around
    /// `oas`, from spreads `bump` apart on both sides (C++'s default is
    /// 2e-4) (`QuantLib::CallableBond::effectiveDuration`).
    ///
    /// # Errors
    /// See [`Self::clean_price_oas`].
    pub fn effective_duration(
        &self,
        bond: &CallableBond,
        oas: Spread,
        convention: &SpreadConvention,
        bump: Real,
    ) -> Result<Real> {
        let [down, dirty, up] = self.bumped_prices(bond, oas, convention, bump)?;
        Ok(if dirty == 0.0 {
            0.0
        } else {
            (down - up) / (2.0 * dirty * bump)
        })
    }

    /// The relative second derivative of the dirty price in the spread
    /// around `oas`, from spreads `bump` apart on both sides (C++'s default
    /// is 2e-4) (`QuantLib::CallableBond::effectiveConvexity`).
    ///
    /// # Errors
    /// See [`Self::clean_price_oas`].
    pub fn effective_convexity(
        &self,
        bond: &CallableBond,
        oas: Spread,
        convention: &SpreadConvention,
        bump: Real,
    ) -> Result<Real> {
        let [down, dirty, up] = self.bumped_prices(bond, oas, convention, bump)?;
        Ok(if dirty == 0.0 {
            0.0
        } else {
            (up + down - 2.0 * dirty) / (bump * bump * dirty)
        })
    }

    /// The dirty prices at `oas - bump`, `oas` and `oas + bump`.
    fn bumped_prices(
        &self,
        bond: &CallableBond,
        oas: Spread,
        convention: &SpreadConvention,
        bump: Real,
    ) -> Result<[Real; 3]> {
        ql_require!(bump > 0.0, "positive bump required: {bump} not allowed");
        let (_, accrued) = self.position(bond, None)?;
        let dirty = |spread| -> Result<Real> {
            Ok(self.clean_price_oas(bond, spread, convention, None)? + accrued)
        };
        Ok([dirty(oas - bump)?, dirty(oas)?, dirty(oas + bump)?])
    }

    /// The notional and the accrued amount per 100 at `settlement`.
    fn position(&self, bond: &CallableBond, settlement: Option<Date>) -> Result<(Real, Real)> {
        let plain = bond.bond();
        let settlement = match settlement {
            Some(date) => date,
            None => plain.settlement_date(self.evaluation_date)?,
        };
        let notional = plain.notional(settlement);
        ql_require!(
            notional != 0.0,
            "the bond has no notional outstanding on {settlement}"
        );
        let accrued = plain.accrued_amount(Some(settlement), self.evaluation_date)?;
        Ok((notional, accrued))
    }
}

fn maturity(bond: &CallableBond) -> Result<Date> {
    bond.bond()
        .maturity_date()
        .ok_or_else(|| rustingale_core::QlError::InvalidArgument("the bond has no maturity".into()))
}

impl PricingEngine<CallableBond> for TreeCallableBondEngine {
    type Results = BondResults;

    fn calculate(&self, bond: &CallableBond) -> Result<BondResults> {
        self.calculate_with_spread(bond, 0.0)
    }
}
