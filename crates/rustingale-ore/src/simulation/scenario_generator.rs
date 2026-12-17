//! Cross-asset Monte Carlo scenario generation
//! (`QuantExt::ModelImpliedYtsFwdFwdCorrected` and
//! `ore::analytics::CrossAssetModelScenarioGenerator`).
//!
//! No global evaluation date or global `IndexManager` is touched: simulated
//! curves carry their own explicit `reference_date`, and path-local fixings
//! can be recorded directly onto a path-owned [`FixingHistory`](rustingale_indexes::FixingHistory).

use crate::models::cross_asset_model::{AssetType, CrossAssetModel};
use crate::models::cross_asset_state_process::CrossAssetStateProcess;
use crate::models::ir_lgm1f::IrLgm1fParametrization;
use crate::simulation::date_grid::{DateGrid, parse_period};
use rustingale_core::{DiscountFactor, QlError, Real, Result, Size, Time, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_math::Array;
use rustingale_math::interpolations::{Extrapolator, LogLinear};
use rustingale_math::randomnumbers::sobol::DirectionIntegers;
use rustingale_math::randomnumbers::sobol_brownian_bridge::{
    Burley2020SobolBrownianBridgeRsg, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::inverse_cumulative::InverseCumulativeRsg;
use rustingale_math::randomnumbers::random_sequence_generator::RandomSequenceGenerator;
use rustingale_methods::StochasticProcess;
use rustingale_termstructures::{InterpolatedDiscountCurve, TermStructure, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::collections::BTreeSet;
use std::sync::{Arc, RwLock};

/// Default tenors simulated in ORE's `CrossAssetModelScenarioGenerator`.
pub const DEFAULT_SIM_TENORS: [&str; 12] = [
    "3M", "6M", "1Y", "2Y", "3Y", "4Y", "5Y", "7Y", "10Y", "12Y", "15Y", "20Y",
];

/// Discount factor floor applied to simulated curves matching
/// `CrossAssetModelScenarioGenerator::next()`.
pub const DISCOUNT_FLOOR: DiscountFactor = 1.0e-5;

/// Model-implied yield term structure evaluated under forward-forward drift
/// correction (`QuantExt::LgmImpliedYtsFwdFwdCorrected`).
///
/// For any `t >= 0`, `T = t + dt`, and LGM state `x` at time `t`:
/// ```text
/// P(t, t + dt) = exp(-(H(T) - H(t)) * x - 0.5 * (H(T)^2 - H(t)^2) * zeta(t))
///                * initial_curve.discount_time(T, true)
///                / initial_curve.discount_time(t, true)
/// ```
/// When `t == 0`, returns `initial_curve.discount_time(dt, true)` directly.
pub fn lgm_implied_discount_fwd_fwd(
    param: &dyn IrLgm1fParametrization,
    initial_curve: &dyn YieldTermStructure,
    t: Time,
    x: Real,
    dt: Time,
) -> Result<DiscountFactor> {
    if t <= 0.0 {
        return initial_curve.discount_time(dt.max(0.0), true);
    }
    let big_t = t + dt;
    let h_t = param.h(t);
    let h_big_t = param.h(big_t);
    let zeta_t = param.zeta(t);
    let p_0_t = initial_curve.discount_time(t, true)?;
    let p_0_big_t = initial_curve.discount_time(big_t, true)?;
    let l = -((h_big_t - h_t) * x + 0.5 * (h_big_t * h_big_t - h_t * h_t) * zeta_t);
    Ok(l.exp() * (p_0_big_t / p_0_t))
}

/// Builds a simulated `LogLinear` discount curve anchored at `sim_date` from an
/// LGM1F parametrization and initial curve, using the given simulation `tenors`
/// and applying [`DISCOUNT_FLOOR`].
#[expect(
    clippy::too_many_arguments,
    reason = "explicit date, time, state, curve, tenors, and conventions mirror C++ scenario generation without global state"
)]
pub fn build_lgm_simulated_discount_curve(
    sim_date: Date,
    sim_time: Time,
    ir_state: Real,
    param: &dyn IrLgm1fParametrization,
    initial_curve: &dyn YieldTermStructure,
    tenors: &[Period],
    calendar: &Calendar,
    day_counter: &DayCounter,
    allow_extrapolation: bool,
) -> Result<InterpolatedDiscountCurve> {
    let mut dates = Vec::with_capacity(tenors.len() + 1);
    let mut dfs = Vec::with_capacity(tenors.len() + 1);
    dates.push(sim_date);
    dfs.push(1.0);

    for &tenor in tenors {
        let d = if tenor.units() == TimeUnit::Days {
            let unadj = sim_date.checked_add_days(tenor.length())?;
            calendar.adjust(unadj, BusinessDayConvention::Following)
        } else {
            calendar.advance(
                sim_date,
                tenor.length(),
                tenor.units(),
                BusinessDayConvention::Following,
                false,
            )?
        };
        if dates.last().is_some_and(|&prev| d <= prev) {
            continue;
        }
        let dt = day_counter.year_fraction(sim_date, d);
        let df = lgm_implied_discount_fwd_fwd(param, initial_curve, sim_time, ir_state, dt)?
            .max(DISCOUNT_FLOOR);
        dates.push(d);
        dfs.push(df);
    }

    let mut curve = InterpolatedDiscountCurve::with_interpolator(
        dates,
        dfs,
        day_counter.clone(),
        calendar.clone(),
        &LogLinear,
    )?;
    if allow_extrapolation {
        curve.enable_extrapolation();
    }
    Ok(curve)
}

/// Thread-safe swappable [`YieldTermStructure`] proxy scoped to a single
/// Monte Carlo worker/path.
///
/// Instruments and path-local [`IborIndex`] instances can bind to an
/// `Arc<DynamicYieldTermStructure>` once per path, and updating the inner
/// curve in-place for each `(sim_date, sample)` avoids reconstructing schedules
/// or legs while keeping zero global mutable state.
pub struct DynamicYieldTermStructure {
    calendar: Calendar,
    day_counter: DayCounter,
    extrapolate: bool,
    inner: RwLock<Arc<dyn YieldTermStructure>>,
}

impl std::fmt::Debug for DynamicYieldTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DynamicYieldTermStructure")
            .field("reference_date", &self.reference_date())
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl DynamicYieldTermStructure {
    /// Wraps an initial yield curve snapshot.
    pub fn new(initial: Arc<dyn YieldTermStructure>, allow_extrapolation: bool) -> Self {
        let calendar = initial.calendar().clone();
        let day_counter = initial.day_counter().clone();
        Self {
            calendar,
            day_counter,
            extrapolate: allow_extrapolation,
            inner: RwLock::new(initial),
        }
    }

    /// Replaces the current underlying yield curve snapshot.
    pub fn update(&self, next_curve: Arc<dyn YieldTermStructure>) -> Result<()> {
        let mut guard = self
            .inner
            .write()
            .map_err(|_| QlError::InvalidOperation("dynamic curve lock poisoned".into()))?;
        *guard = next_curve;
        Ok(())
    }

    /// Returns a cloned handle to the currently active snapshot.
    pub fn current(&self) -> Result<Arc<dyn YieldTermStructure>> {
        self.inner
            .read()
            .map(|g| Arc::clone(&*g))
            .map_err(|_| QlError::InvalidOperation("dynamic curve lock poisoned".into()))
    }
}

impl Extrapolator for DynamicYieldTermStructure {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for DynamicYieldTermStructure {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        self.inner
            .read()
            .map_or_else(|_| Date::min_date(), |g| g.reference_date())
    }

    fn max_date(&self) -> Date {
        self.inner
            .read()
            .map_or_else(|_| Date::min_date(), |g| g.max_date())
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl YieldTermStructure for DynamicYieldTermStructure {
    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        self.inner.read().ok().and_then(|g| g.flat_forward_nodes())
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        let guard = self
            .inner
            .read()
            .map_err(|_| QlError::InvalidOperation("dynamic curve lock poisoned".into()))?;
        guard.discount_time(t, self.extrapolate)
    }

    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        self.inner.read().ok().map(|g| Arc::clone(&*g))
    }
}

/// Random / low-discrepancy sequence generator configuration matching ORE's
/// `SequenceType` in `Simulation/Parameters`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SequenceType {
    /// Mersenne Twister pseudo-random Gaussian sequence.
    MersenneTwister,
    /// Sobol sequence with Brownian bridge transformation.
    SobolBrownianBridge {
        /// Ordering across factors and time steps.
        ordering: SobolBrownianGeneratorOrdering,
        /// Direction-integer set (e.g., [`DirectionIntegers::JoeKuoD7`]).
        direction_integers: DirectionIntegers,
    },
    /// Burley (2020) scrambled Sobol sequence with Brownian bridge.
    Burley2020SobolBrownianBridge {
        /// Ordering across factors and time steps.
        ordering: SobolBrownianGeneratorOrdering,
        /// Direction-integer set.
        direction_integers: DirectionIntegers,
        /// Owen scrambling seed.
        scramble_seed: u64,
    },
}

enum RsgDriver {
    Mt(
        Box<
            InverseCumulativeRsg<
                RandomSequenceGenerator<MersenneTwisterUniformRng>,
                InverseCumulativeNormal,
            >,
        >,
    ),
    SobolBb(SobolBrownianBridgeRsg),
    BurleySobolBb(Burley2020SobolBrownianBridgeRsg),
}

impl RsgDriver {
    fn new(seq_type: SequenceType, factors: Size, steps: Size, seed: u64) -> Result<Self> {
        match seq_type {
            SequenceType::MersenneTwister => {
                let mt = MersenneTwisterUniformRng::new(seed);
                let unif = RandomSequenceGenerator::new(factors * steps, mt)?;
                Ok(Self::Mt(Box::new(InverseCumulativeRsg::new(unif))))
            }
            SequenceType::SobolBrownianBridge {
                ordering,
                direction_integers,
            } => Ok(Self::SobolBb(SobolBrownianBridgeRsg::new(
                factors,
                steps,
                ordering,
                seed,
                direction_integers,
            )?)),
            SequenceType::Burley2020SobolBrownianBridge {
                ordering,
                direction_integers,
                scramble_seed,
            } => Ok(Self::BurleySobolBb(Burley2020SobolBrownianBridgeRsg::new(
                factors,
                steps,
                ordering,
                seed,
                direction_integers,
                scramble_seed,
            )?)),
        }
    }

    fn next_variates(&mut self) -> Vec<Real> {
        match self {
            Self::Mt(g) => g.next_sequence().value.clone(),
            Self::SobolBb(g) => g.next_sequence().value.clone(),
            Self::BurleySobolBb(g) => g.next_sequence().value.clone(),
        }
    }
}

/// One simulated market snapshot at a future [`DateGrid`] point on one path.
#[derive(Debug, Clone)]
pub struct ScenarioStep {
    /// Valuation date on the simulation grid.
    pub date: Date,
    /// Year fraction from `asof_date` under the grid day counter.
    pub time: Time,
    /// Domestic bank-account numeraire value `N(t) = N_0(t, x_0)`.
    pub numeraire: Real,
    /// Short-rate LGM states `z_i(t)` (one per currency `0..n_ccy`).
    pub ir_states: Vec<Real>,
    /// Simulated FX spot rates `S_j(t) = exp(x_fx_j(t))` (domestic per 1 unit foreign).
    pub fx_spots: Vec<Real>,
    /// Simulated equity spot prices `S_k(t) = exp(x_eq_k(t))` (in each equity's own currency).
    pub eq_spots: Vec<Real>,
}

/// Complete simulated scenario path over a [`DateGrid`].
#[derive(Debug, Clone)]
pub struct ScenarioPath {
    /// Ordered simulation step snapshots (`steps.len() == date_grid.len()`).
    pub steps: Vec<ScenarioStep>,
}

/// Multi-asset Monte Carlo scenario generator driving [`CrossAssetStateProcess`]
/// over a [`DateGrid`].
///
/// Matches `ore::analytics::CrossAssetModelScenarioGenerator` for IR-FX models
/// while keeping zero global mutable state.
pub struct CrossAssetModelScenarioGenerator {
    model: Arc<CrossAssetModel>,
    process: CrossAssetStateProcess,
    date_grid: DateGrid,
    tenors: Vec<Period>,
    initial_curves: Vec<Arc<dyn YieldTermStructure>>,
    allow_extrapolation: bool,
    rsg: RsgDriver,
    n_ccy: usize,
    n_fx: usize,
    n_eq: usize,
    factors: usize,
}

impl std::fmt::Debug for CrossAssetModelScenarioGenerator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrossAssetModelScenarioGenerator")
            .field("asof_date", &self.date_grid.asof_date())
            .field("grid_len", &self.date_grid.len())
            .field("n_ccy", &self.n_ccy)
            .field("n_fx", &self.n_fx)
            .field("n_eq", &self.n_eq)
            .field("factors", &self.factors)
            .field("allow_extrapolation", &self.allow_extrapolation)
            .finish_non_exhaustive()
    }
}

impl CrossAssetModelScenarioGenerator {
    /// Builds a scenario generator with explicit curves, grid, tenors, and RNG config.
    pub fn new(
        model: Arc<CrossAssetModel>,
        initial_curves: Vec<Arc<dyn YieldTermStructure>>,
        date_grid: DateGrid,
        tenors: Vec<Period>,
        sequence_type: SequenceType,
        seed: u64,
        allow_extrapolation: bool,
    ) -> Result<Self> {
        let n_ccy = model.components(AssetType::Ir);
        let n_fx = model.components(AssetType::Fx);
        let n_eq = model.components(AssetType::Eq);
        ql_require!(
            initial_curves.len() == n_ccy,
            "initial_curves length ({}) must match IR components ({n_ccy})",
            initial_curves.len()
        );
        ql_require!(
            !date_grid.is_empty(),
            "date_grid must contain at least one simulation date"
        );
        let mut process = CrossAssetStateProcess::new(Arc::clone(&model))?;
        let factors = process.factors();
        let steps = date_grid.time_grid().len() - 1;
        process.reset_cache(steps);
        let rsg = RsgDriver::new(sequence_type, factors, steps, seed)?;

        Ok(Self {
            model,
            process,
            date_grid,
            tenors,
            initial_curves,
            allow_extrapolation,
            rsg,
            n_ccy,
            n_fx,
            n_eq,
            factors,
        })
    }

    /// Parses the default 12 ORE simulation tenors (`3M..20Y`).
    pub fn default_sim_tenors() -> Result<Vec<Period>> {
        DEFAULT_SIM_TENORS.iter().map(|s| parse_period(s)).collect()
    }

    /// Returns the underlying calibrated [`CrossAssetModel`].
    #[must_use]
    pub const fn model(&self) -> &Arc<CrossAssetModel> {
        &self.model
    }

    /// Returns the simulation [`DateGrid`].
    #[must_use]
    pub const fn date_grid(&self) -> &DateGrid {
        &self.date_grid
    }

    /// Returns the simulated curve pillar tenors.
    #[must_use]
    pub fn tenors(&self) -> &[Period] {
        &self.tenors
    }

    /// Returns the initial `t0` yield curves (one per IR component).
    #[must_use]
    pub fn initial_curves(&self) -> &[Arc<dyn YieldTermStructure>] {
        &self.initial_curves
    }

    /// Advances the generator and returns the next simulated [`ScenarioPath`].
    pub fn next_path(&mut self) -> Result<ScenarioPath> {
        let variates = self.rsg.next_variates();
        let time_grid = self.date_grid.time_grid();
        let n_dates = self.date_grid.len();
        let grid_len = time_grid.len();
        ql_require!(
            grid_len == n_dates + 1,
            "expected TimeGrid with {} points (t0 + {} future dates), got {}",
            n_dates + 1,
            n_dates,
            grid_len
        );

        let mut state: Array = self.process.initial_values();
        let mut steps = Vec::with_capacity(n_dates);

        for i in 0..n_dates {
            let t = time_grid[i];
            let dt = time_grid.dt(i);
            let offset = i * self.factors;
            let dw = Array::from_slice(&variates[offset..offset + self.factors]);
            state = self.process.evolve(t, &state, dt, &dw)?;

            let next_t = time_grid[i + 1];
            let mut ir_states = Vec::with_capacity(self.n_ccy);
            for ccy in 0..self.n_ccy {
                let p_ir = self.model.p_idx(AssetType::Ir, ccy, 0)?;
                ir_states.push(state[p_ir]);
            }
            let mut fx_spots = Vec::with_capacity(self.n_fx);
            for fx in 0..self.n_fx {
                let p_fx = self.model.p_idx(AssetType::Fx, fx, 0)?;
                fx_spots.push(state[p_fx].exp());
            }
            let mut eq_spots = Vec::with_capacity(self.n_eq);
            for eq in 0..self.n_eq {
                let p_eq = self.model.p_idx(AssetType::Eq, eq, 0)?;
                eq_spots.push(state[p_eq].exp());
            }
            let numeraire = self.model.numeraire_scalar(0, next_t, ir_states[0], None)?;

            steps.push(ScenarioStep {
                date: self.date_grid.dates()[i],
                time: next_t,
                numeraire,
                ir_states,
                fx_spots,
                eq_spots,
            });
        }

        Ok(ScenarioPath { steps })
    }

    /// Constructs simulated `LogLinear` discount curves (one per IR component)
    /// for a given [`ScenarioStep`].
    pub fn build_discount_curves(
        &self,
        step: &ScenarioStep,
    ) -> Result<Vec<InterpolatedDiscountCurve>> {
        let null_cal = Calendar::new(NullCalendar::new());
        let mut curves = Vec::with_capacity(self.n_ccy);
        for ccy in 0..self.n_ccy {
            let param = self.model.ir_lgm1f(ccy)?;
            let curve = build_lgm_simulated_discount_curve(
                step.date,
                step.time,
                step.ir_states[ccy],
                param,
                self.initial_curves[ccy].as_ref(),
                &self.tenors,
                &null_cal,
                self.date_grid.day_counter(),
                self.allow_extrapolation,
            )?;
            curves.push(curve);
        }
        Ok(curves)
    }

    /// Builds a simulated `LogLinear` discount curve re-anchored on `asof_date`
    /// using the initial curve over the simulation `tenors` (`ScenarioSimMarket`
    /// `t0` curve).
    pub fn build_t0_sim_curve(&self, ccy: usize) -> Result<InterpolatedDiscountCurve> {
        let null_cal = Calendar::new(NullCalendar::new());
        let param = self.model.ir_lgm1f(ccy)?;
        build_lgm_simulated_discount_curve(
            self.date_grid.asof_date(),
            0.0,
            0.0,
            param,
            self.initial_curves[ccy].as_ref(),
            &self.tenors,
            &null_cal,
            self.date_grid.day_counter(),
            self.allow_extrapolation,
        )
    }
}

/// Applies path-local projected fixings over `[start_date, end_date)` onto `index`
/// using `index`'s currently attached forwarding curve (`FixingManager::Mode::Projected`).
///
/// Any fixing date `d` with `start_date <= d < end_date` that is a valid fixing
/// date and not already present in `index.fixing_history()` is forecasted from
/// `index`'s current forwarding curve (anchored at `start_date`) and recorded into
/// `index`'s path-local [`FixingHistory`](rustingale_indexes::FixingHistory).
pub fn apply_projected_fixings(
    index: &IborIndex,
    fixing_dates: &BTreeSet<Date>,
    start_date: Date,
    end_date: Date,
) -> Result<()> {
    let name = index.name();
    let history = index.fixing_history().history(&name);
    for &d in fixing_dates.range(start_date..end_date) {
        if !index.is_valid_fixing_date(d) {
            continue;
        }
        if history.get(d).is_some() {
            continue;
        }
        let rate = index.forecast_fixing(d)?;
        index.fixing_history().add_fixing(
            &name,
            d,
            rate,
            |fd| index.is_valid_fixing_date(fd),
            true,
        )?;
    }
    Ok(())
}
