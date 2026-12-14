//! Global and multi-curve term-structure bootstrapper matching
//! `ql/termstructures/globalbootstrap.{hpp,cpp}`, `ql/termstructures/globalbootstrapvars.{hpp,cpp}`,
//! and `ql/termstructures/multicurve.{hpp,cpp}`.

use crate::bootstrap::helper::BootstrapHelper;
use crate::bootstrap::iterative_bootstrap::format_ordinal;
use crate::bootstrap::traits::{BootstrapTraits, BootstrappableCurve};
use rustingale_core::{QlError, Quote, Real, Result, Size, Time, ql_require};
use rustingale_math::array::Array;
use rustingale_math::optimization::{
    CostFunction, EndCriteria, LevenbergMarquardt, NoConstraint, OptimizationMethod, Problem,
};
use rustingale_time::Date;
use std::collections::BTreeSet;
use std::sync::{Arc, Mutex, RwLock};

/// Thread-safe mutable market quote used by optimization-driven bootstrapping
/// (`SimpleQuoteVariables` in `ql/termstructures/globalbootstrapvars.hpp`).
#[derive(Debug, Default)]
pub struct BootstrapQuote {
    value: RwLock<Option<Real>>,
}

impl BootstrapQuote {
    /// Creates an empty (invalid) `BootstrapQuote`.
    #[must_use]
    pub const fn empty() -> Self {
        Self {
            value: RwLock::new(None),
        }
    }

    /// Creates a valid `BootstrapQuote` initialized to `value`.
    #[must_use]
    pub const fn new(value: Real) -> Self {
        Self {
            value: RwLock::new(Some(value)),
        }
    }

    /// Updates the stored quote value.
    pub fn set_value(&self, value: Real) {
        let mut guard = self
            .value
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = Some(value);
    }

    /// Clears the quote value, marking it invalid.
    pub fn reset(&self) {
        let mut guard = self
            .value
            .write()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        *guard = None;
    }
}

impl Quote for BootstrapQuote {
    fn value(&self) -> Result<Real> {
        let guard = self
            .value
            .read()
            .map_err(|_| QlError::InvalidOperation("BootstrapQuote lock poisoned".into()))?;
        guard.ok_or_else(|| QlError::InvalidQuote("invalid BootstrapQuote".into()))
    }

    fn is_valid(&self) -> bool {
        let guard = self
            .value
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.is_some()
    }
}

/// Interface for additional optimization variables co-calibrated during [`GlobalBootstrap`]
/// (`QuantLib::AdditionalBootstrapVariables`).
pub trait AdditionalBootstrapVariables: Send + Sync {
    /// Initializes variables to initial guesses and returns them in optimizer space.
    fn initialize(&self, valid_data: bool) -> Result<Array>;

    /// Updates variables from optimizer vector `x`.
    fn update(&self, x: &Array) -> Result<()>;
}

/// Additional optimization variables backed by [`BootstrapQuote`]s with optional
/// exponential lower-bound transforms (`QuantLib::SimpleQuoteVariables`).
#[derive(Debug, Clone)]
pub struct SimpleQuoteVariables {
    quotes: Vec<Arc<BootstrapQuote>>,
    initial_guesses: Vec<Real>,
    lower_bounds: Vec<Option<Real>>,
}

impl SimpleQuoteVariables {
    /// Creates a `SimpleQuoteVariables` set for `quotes`.
    pub fn new(
        quotes: Vec<Arc<BootstrapQuote>>,
        initial_guesses: Vec<Real>,
        lower_bounds: Vec<Option<Real>>,
    ) -> Result<Self> {
        ql_require!(
            initial_guesses.len() <= quotes.len(),
            "too many initial guesses ({}) for {} quotes",
            initial_guesses.len(),
            quotes.len()
        );
        ql_require!(
            lower_bounds.len() <= quotes.len(),
            "too many lower bounds ({}) for {} quotes",
            lower_bounds.len(),
            quotes.len()
        );
        Ok(Self {
            quotes,
            initial_guesses,
            lower_bounds,
        })
    }

    fn transform_direct(&self, x: Real, i: usize) -> Real {
        match self.lower_bounds.get(i).copied().flatten() {
            Some(lb) => x.exp() + lb,
            None => x,
        }
    }

    fn transform_inverse(&self, x: Real, i: usize) -> Result<Real> {
        match self.lower_bounds.get(i).copied().flatten() {
            Some(lb) => {
                ql_require!(
                    x > lb,
                    "initial guess ({x}) must be strictly greater than lower bound ({lb})"
                );
                Ok((x - lb).ln())
            }
            None => Ok(x),
        }
    }
}

impl AdditionalBootstrapVariables for SimpleQuoteVariables {
    fn initialize(&self, valid_data: bool) -> Result<Array> {
        let mut guesses = Vec::with_capacity(self.quotes.len());
        for (i, q) in self.quotes.iter().enumerate() {
            let guess = if valid_data {
                q.value()?
            } else {
                let g = self.initial_guesses.get(i).copied().unwrap_or(0.0);
                q.set_value(g);
                g
            };
            guesses.push(self.transform_inverse(guess, i)?);
        }
        Ok(Array::from_vec(guesses))
    }

    fn update(&self, x: &Array) -> Result<()> {
        for (i, q) in self.quotes.iter().enumerate() {
            if i < x.len() {
                q.set_value(self.transform_direct(x[i], i));
            }
        }
        Ok(())
    }
}

/// Callback returning additional grid pillar dates for [`GlobalBootstrap`].
pub type AdditionalDatesFn = Arc<dyn Fn() -> Vec<Date> + Send + Sync>;

/// Callback returning additional penalty residuals given `(times, data, curve)`.
pub type AdditionalPenaltiesFn<TS> =
    Arc<dyn Fn(&[Time], &[Real], &TS) -> Result<Array> + Send + Sync>;

/// Callback returning custom initial guesses given `(times, existing_data)`.
pub type InitialGuessFn = Arc<dyn Fn(&[Time], &[Real]) -> Result<Array> + Send + Sync>;

/// Global term-structure bootstrapper (`QuantLib::GlobalBootstrap`).
///
/// Solves all pillar values simultaneously via multi-dimensional nonlinear
/// optimization (defaulting to [`LevenbergMarquardt`]), supporting additional
/// dates, penalty residuals, per-instrument weights, custom initial guesses,
/// and co-calibrated [`AdditionalBootstrapVariables`].
pub struct GlobalBootstrap<TS: ?Sized> {
    accuracy: Option<Real>,
    optimizer: Option<Arc<Mutex<Box<dyn OptimizationMethod>>>>,
    end_criteria: Option<EndCriteria>,
    additional_helpers: Vec<Arc<dyn BootstrapHelper<TS>>>,
    additional_dates: Option<AdditionalDatesFn>,
    additional_penalties: Option<AdditionalPenaltiesFn<TS>>,
    additional_variables: Option<Arc<dyn AdditionalBootstrapVariables>>,
    instrument_weights: Vec<Real>,
    initial_guess_fn: Option<InitialGuessFn>,
}

impl<TS: ?Sized> Clone for GlobalBootstrap<TS> {
    fn clone(&self) -> Self {
        Self {
            accuracy: self.accuracy,
            optimizer: self.optimizer.clone(),
            end_criteria: self.end_criteria,
            additional_helpers: self.additional_helpers.clone(),
            additional_dates: self.additional_dates.clone(),
            additional_penalties: self.additional_penalties.clone(),
            additional_variables: self.additional_variables.clone(),
            instrument_weights: self.instrument_weights.clone(),
            initial_guess_fn: self.initial_guess_fn.clone(),
        }
    }
}

impl<TS: ?Sized> std::fmt::Debug for GlobalBootstrap<TS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GlobalBootstrap")
            .field("accuracy", &self.accuracy)
            .field("has_custom_optimizer", &self.optimizer.is_some())
            .field("end_criteria", &self.end_criteria)
            .field("n_additional_helpers", &self.additional_helpers.len())
            .field("has_additional_dates", &self.additional_dates.is_some())
            .field(
                "has_additional_penalties",
                &self.additional_penalties.is_some(),
            )
            .field(
                "has_additional_variables",
                &self.additional_variables.is_some(),
            )
            .field("instrument_weights", &self.instrument_weights)
            .field("has_initial_guess_fn", &self.initial_guess_fn.is_some())
            .finish()
    }
}

impl<TS: ?Sized> Default for GlobalBootstrap<TS> {
    fn default() -> Self {
        Self {
            accuracy: None,
            optimizer: None,
            end_criteria: None,
            additional_helpers: Vec::new(),
            additional_dates: None,
            additional_penalties: None,
            additional_variables: None,
            instrument_weights: Vec::new(),
            initial_guess_fn: None,
        }
    }
}

impl<TS: ?Sized> GlobalBootstrap<TS> {
    /// Creates a `GlobalBootstrap` with default Levenberg-Marquardt settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target accuracy override.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = Some(accuracy);
        self
    }

    /// Sets a custom [`OptimizationMethod`].
    #[must_use]
    pub fn with_optimizer<M: OptimizationMethod + 'static>(mut self, optimizer: M) -> Self {
        self.optimizer = Some(Arc::new(Mutex::new(Box::new(optimizer))));
        self
    }

    /// Sets custom [`EndCriteria`].
    #[must_use]
    pub const fn with_end_criteria(mut self, end_criteria: EndCriteria) -> Self {
        self.end_criteria = Some(end_criteria);
        self
    }

    /// Adds auxiliary helpers whose quotes must be valid (without adding pillars/errors directly).
    #[must_use]
    pub fn with_additional_helpers(mut self, helpers: Vec<Arc<dyn BootstrapHelper<TS>>>) -> Self {
        self.additional_helpers = helpers;
        self
    }

    /// Sets a callback supplying additional grid pillar dates.
    #[must_use]
    pub fn with_additional_dates<F>(mut self, f: F) -> Self
    where
        F: Fn() -> Vec<Date> + Send + Sync + 'static,
    {
        self.additional_dates = Some(Arc::new(f));
        self
    }

    /// Sets a callback supplying additional penalty residuals.
    #[must_use]
    pub fn with_additional_penalties<F>(mut self, f: F) -> Self
    where
        F: Fn(&[Time], &[Real], &TS) -> Result<Array> + Send + Sync + 'static,
    {
        self.additional_penalties = Some(Arc::new(f));
        self
    }

    /// Sets co-calibrated additional bootstrap variables.
    #[must_use]
    pub fn with_additional_variables(
        mut self,
        vars: Arc<dyn AdditionalBootstrapVariables>,
    ) -> Self {
        self.additional_variables = Some(vars);
        self
    }

    /// Sets per-instrument error weights (must be empty or match the number of instruments).
    #[must_use]
    pub fn with_instrument_weights(mut self, weights: Vec<Real>) -> Self {
        self.instrument_weights = weights;
        self
    }

    /// Sets a custom initial guess generator `(times, existing_data) -> Array`.
    #[must_use]
    pub fn with_initial_guess_fn<F>(mut self, f: F) -> Self
    where
        F: Fn(&[Time], &[Real]) -> Result<Array> + Send + Sync + 'static,
    {
        self.initial_guess_fn = Some(Arc::new(f));
        self
    }

    /// Prepares the curve grid, validates helper quotes, and returns the initial
    /// parameter vector together with the alive helpers and their weights.
    pub fn setup_cost_function<C, T, H>(
        &self,
        curve: &mut C,
        traits: &T,
        helpers: &[H],
    ) -> Result<PreparedGlobalState<C::Target>>
    where
        C: BootstrappableCurve<Target = TS> + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
        H: BootstrapHelper<TS> + Clone + 'static,
    {
        ql_require!(
            self.instrument_weights.is_empty() || self.instrument_weights.len() == helpers.len(),
            "GlobalBootstrap: number of instrument weights ({}) must match number of instruments ({})",
            self.instrument_weights.len(),
            helpers.len()
        );

        let first_date = traits.initial_date(curve);
        let mut alive_instruments: Vec<Arc<dyn BootstrapHelper<TS>>> = Vec::new();
        let mut alive_weights: Vec<Real> = Vec::new();

        for (i, h) in helpers.iter().enumerate() {
            if h.pillar_date() > first_date {
                let w = self.instrument_weights.get(i).copied().unwrap_or(1.0);
                alive_instruments.push(Arc::new(h.clone()));
                alive_weights.push(w);
            }
        }

        let mut alive_additional_helpers: Vec<Arc<dyn BootstrapHelper<TS>>> = Vec::new();
        for h in &self.additional_helpers {
            if h.pillar_date() > first_date {
                alive_additional_helpers.push(Arc::clone(h));
            }
        }

        let mut date_set = BTreeSet::new();
        date_set.insert(first_date);
        for h in &alive_instruments {
            date_set.insert(h.pillar_date());
        }
        if let Some(ref add_dates_fn) = self.additional_dates {
            for d in add_dates_fn() {
                if d > first_date {
                    date_set.insert(d);
                }
            }
        }

        let dates: Vec<Date> = date_set.into_iter().collect();
        let required_points = curve.interpolator_required_points();
        ql_require!(
            dates.len() >= required_points,
            "GlobalBootstrap: not enough curve points ({}) for interpolation requiring at least {required_points}",
            dates.len()
        );

        let times: Vec<Time> = dates
            .iter()
            .map(|&d| curve.time_from_reference(d))
            .collect();

        let mut max_date = dates[dates.len() - 1];
        for h in &alive_instruments {
            max_date = max_date.max(h.latest_relevant_date());
        }
        for h in &alive_additional_helpers {
            max_date = max_date.max(h.latest_relevant_date());
        }

        for (i, h) in alive_instruments.iter().enumerate() {
            if !h.is_valid_quote() {
                return Err(QlError::InvalidQuote(format!(
                    "{} instrument (maturity: {}, pillar: {}) has an invalid quote",
                    format_ordinal(i + 1),
                    h.maturity_date(),
                    h.pillar_date()
                )));
            }
        }
        for (i, h) in alive_additional_helpers.iter().enumerate() {
            if !h.is_valid_quote() {
                return Err(QlError::InvalidQuote(format!(
                    "{} additional instrument (maturity: {}) has an invalid quote",
                    format_ordinal(i + 1),
                    h.maturity_date()
                )));
            }
        }

        let init_data = vec![traits.initial_value(curve); dates.len()];
        curve.set_grid(dates, times, init_data);
        curve.set_max_date(max_date);
        curve.setup_prefix_interpolation(curve.times().len(), false)?;

        // Build initial guess
        let (mut guess_vec, needs_transform) = if let Some(ref init_fn) = self.initial_guess_fn {
            let empty_data: &[Real] = &[];
            let g = init_fn(curve.times(), empty_data)?;
            (g.as_slice().to_vec(), true)
        } else {
            let (g, nt) = traits.global_guess(curve, false)?;
            (g.as_slice().to_vec(), nt)
        };

        if traits.has_transform() && needs_transform {
            for (idx, val) in guess_vec.iter_mut().enumerate() {
                *val = traits.transform_inverse(*val, idx + 1, curve)?;
            }
        }

        if let Some(ref vars) = self.additional_variables {
            let add_guess = vars.initialize(false)?;
            guess_vec.extend_from_slice(add_guess.as_slice());
        }

        Ok(PreparedGlobalState {
            initial_guess: Array::from_vec(guess_vec),
            alive_instruments,
            alive_weights,
        })
    }

    /// Applies parameter vector `x` to `curve` (and any `additional_variables`) and
    /// updates the curve interpolation.
    pub fn set_cost_function_argument<C, T>(
        &self,
        curve: &mut C,
        traits: &T,
        x: &Array,
    ) -> Result<()>
    where
        C: BootstrappableCurve<Target = TS> + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
    {
        let n_pillars = curve.times().len() - 1;
        ql_require!(
            x.len() >= n_pillars,
            "GlobalBootstrap parameter vector length ({}) < pillar count ({n_pillars})",
            x.len()
        );
        for i in 0..n_pillars {
            let val = if traits.has_transform() {
                traits.transform_direct(x[i], i + 1, curve)
            } else {
                x[i]
            };
            traits.update_guess(curve.data_mut(), val, i + 1);
        }
        curve.update_interpolation()?;
        if let Some(ref vars) = self.additional_variables {
            let rem = Array::from_slice(&x.as_slice()[n_pillars..]);
            vars.update(&rem)?;
        }
        Ok(())
    }

    /// Evaluates the weighted helper quote errors and any additional penalty residuals.
    pub fn evaluate_cost_function<C>(
        &self,
        curve: &C,
        state: &PreparedGlobalState<TS>,
    ) -> Result<Array>
    where
        C: BootstrappableCurve<Target = TS> + ?Sized,
    {
        let add_errors = if let Some(ref penalty_fn) = self.additional_penalties {
            Some(penalty_fn(curve.times(), curve.data(), curve.as_target())?)
        } else {
            None
        };
        let add_len = add_errors.as_ref().map_or(0, Array::len);
        let mut result = Vec::with_capacity(state.alive_instruments.len() + add_len);
        for (h, &w) in state
            .alive_instruments
            .iter()
            .zip(state.alive_weights.iter())
        {
            result.push(h.quote_error(curve.as_target())? * w);
        }
        if let Some(add) = add_errors {
            result.extend_from_slice(add.as_slice());
        }
        Ok(Array::from_vec(result))
    }

    /// Bootstraps `curve` against `helpers` using `traits`.
    pub fn bootstrap<C, T, H>(&self, curve: &mut C, traits: &T, helpers: &mut [H]) -> Result<()>
    where
        C: BootstrappableCurve<Target = TS> + ?Sized,
        T: BootstrapTraits<C> + ?Sized,
        H: BootstrapHelper<TS> + Clone + 'static,
    {
        let state = self.setup_cost_function(curve, traits, helpers)?;
        let accuracy = self.accuracy.unwrap_or_else(|| curve.accuracy());
        let end_criteria = match self.end_criteria {
            Some(ec) => ec,
            None => EndCriteria::with_all(1000, 10, accuracy, accuracy, accuracy)?,
        };

        let no_constraint = NoConstraint;
        let initial_guess = state.initial_guess.clone();

        let (end_type, final_x) = {
            let curve_mutex = Mutex::new(&mut *curve);
            let cost = SingleGlobalCost {
                bootstrap: self,
                curve: &curve_mutex,
                traits,
                state: &state,
            };
            let mut problem = Problem::new(&cost, &no_constraint, initial_guess);

            let et = if let Some(ref opt_arc) = self.optimizer {
                let mut opt = opt_arc.lock().map_err(|_| {
                    QlError::InvalidOperation("global bootstrap optimizer mutex poisoned".into())
                })?;
                opt.minimize(&mut problem, &end_criteria)?
            } else {
                let mut opt = LevenbergMarquardt::new(accuracy, accuracy, accuracy, false);
                opt.minimize(&mut problem, &end_criteria)?
            };
            (et, problem.current_value().clone())
        };

        ql_require!(
            EndCriteria::succeeded(end_type),
            "global bootstrap failed to minimize to required accuracy: {end_type}"
        );
        self.set_cost_function_argument(curve, traits, &final_x)?;
        Ok(())
    }
}

/// Prepared state produced by [`GlobalBootstrap::setup_cost_function`] for single-curve
/// or multi-curve joint optimization.
pub struct PreparedGlobalState<TS: ?Sized> {
    /// Initial parameter vector in optimizer coordinates.
    pub initial_guess: Array,
    /// Alive instruments included in the cost function.
    pub alive_instruments: Vec<Arc<dyn BootstrapHelper<TS>>>,
    /// Weights aligned with `alive_instruments`.
    pub alive_weights: Vec<Real>,
}

impl<TS: ?Sized> std::fmt::Debug for PreparedGlobalState<TS> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("PreparedGlobalState")
            .field("initial_guess", &self.initial_guess)
            .field("alive_instruments_len", &self.alive_instruments.len())
            .field("alive_weights", &self.alive_weights)
            .finish()
    }
}

struct SingleGlobalCost<'a, C: ?Sized, T: ?Sized, TS: ?Sized> {
    bootstrap: &'a GlobalBootstrap<TS>,
    curve: &'a Mutex<&'a mut C>,
    traits: &'a T,
    state: &'a PreparedGlobalState<TS>,
}

impl<C, T, TS> CostFunction for SingleGlobalCost<'_, C, T, TS>
where
    C: BootstrappableCurve<Target = TS> + ?Sized,
    T: BootstrapTraits<C> + ?Sized,
    TS: ?Sized,
{
    fn values(&self, x: &Array) -> Result<Array> {
        let mut curve = self.curve.lock().map_err(|_| {
            QlError::InvalidOperation("global bootstrap curve mutex poisoned".into())
        })?;
        self.bootstrap
            .set_cost_function_argument(&mut **curve, self.traits, x)?;
        self.bootstrap.evaluate_cost_function(&**curve, self.state)
    }
}

/// Trait implemented by curves participating in joint [`MultiCurveBootstrap`] calibration.
pub trait MultiCurveBootstrapContributor: Send + Sync {
    /// Prepares the contributor curve and returns its initial parameter vector.
    fn setup_cost_function(&mut self) -> Result<Array>;

    /// Updates the contributor curve and publishes its trial snapshot to any linked handle.
    fn set_cost_function_argument(&mut self, v: &Array) -> Result<()>;

    /// Evaluates the contributor's residual vector.
    fn evaluate_cost_function(&self) -> Result<Array>;
}

/// Joint multi-curve bootstrapper (`QuantLib::MultiCurveBootstrap`).
///
/// Optimizes the concatenated parameter vectors of all registered
/// [`MultiCurveBootstrapContributor`] instances simultaneously so cyclic curve
/// dependencies (for example 3M vs 6M IBOR basis curves, or a curve and an OIS
/// spreaded discount curve) converge together.
pub struct MultiCurveBootstrap {
    optimizer: Box<dyn OptimizationMethod>,
    end_criteria: EndCriteria,
}

impl std::fmt::Debug for MultiCurveBootstrap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MultiCurveBootstrap")
            .field("end_criteria", &self.end_criteria)
            .finish_non_exhaustive()
    }
}

impl MultiCurveBootstrap {
    /// Creates a `MultiCurveBootstrap` using [`LevenbergMarquardt`] with `accuracy`.
    pub fn with_accuracy(accuracy: Real) -> Result<Self> {
        Ok(Self {
            optimizer: Box::new(LevenbergMarquardt::new(accuracy, accuracy, accuracy, false)),
            end_criteria: EndCriteria::with_all(1000, 10, accuracy, accuracy, accuracy)?,
        })
    }

    /// Creates a `MultiCurveBootstrap` with custom optimizer and end criteria.
    pub fn new(optimizer: Box<dyn OptimizationMethod>, end_criteria: EndCriteria) -> Self {
        Self {
            optimizer,
            end_criteria,
        }
    }

    /// Jointly calibrates all `contributors` in-place.
    pub fn run(
        &mut self,
        contributors: &mut [Box<dyn MultiCurveBootstrapContributor>],
    ) -> Result<()> {
        ql_require!(
            !contributors.is_empty(),
            "at least one contributor curve required for MultiCurveBootstrap"
        );

        let mut guess_sizes = Vec::with_capacity(contributors.len());
        let mut global_guess = Vec::new();

        for c in contributors.iter_mut() {
            let guess = c.setup_cost_function()?;
            guess_sizes.push(guess.len());
            global_guess.extend_from_slice(guess.as_slice());
        }

        let (end_type, final_x) = {
            let contrib_mutex = Mutex::new(&mut *contributors);
            let cost = MultiCurveCost {
                contributors: &contrib_mutex,
                guess_sizes: &guess_sizes,
            };
            let no_constraint = NoConstraint;
            let mut problem = Problem::new(&cost, &no_constraint, Array::from_vec(global_guess));
            let et = self.optimizer.minimize(&mut problem, &self.end_criteria)?;
            (et, problem.current_value().clone())
        };

        ql_require!(
            EndCriteria::succeeded(end_type),
            "global bootstrap failed to minimize to required accuracy (during multi curve bootstrap): {end_type}"
        );

        let mut offset = 0usize;
        for (c, &sz) in contributors.iter_mut().zip(guess_sizes.iter()) {
            let slice = Array::from_slice(&final_x.as_slice()[offset..offset + sz]);
            offset += sz;
            c.set_cost_function_argument(&slice)?;
        }

        Ok(())
    }
}

struct MultiCurveCost<'a> {
    contributors: &'a Mutex<&'a mut [Box<dyn MultiCurveBootstrapContributor>]>,
    guess_sizes: &'a [Size],
}

impl CostFunction for MultiCurveCost<'_> {
    fn values(&self, x: &Array) -> Result<Array> {
        let mut contributors = self
            .contributors
            .lock()
            .map_err(|_| QlError::InvalidOperation("multicurve bootstrap mutex poisoned".into()))?;

        let mut offset = 0usize;
        for (c, &sz) in contributors.iter_mut().zip(self.guess_sizes.iter()) {
            let slice = Array::from_slice(&x.as_slice()[offset..offset + sz]);
            offset += sz;
            c.set_cost_function_argument(&slice)?;
        }

        let mut results = Vec::with_capacity(contributors.len());
        let mut total_len = 0usize;
        for c in contributors.iter() {
            let r = c.evaluate_cost_function()?;
            total_len += r.len();
            results.push(r);
        }

        let mut combined = Vec::with_capacity(total_len);
        for r in results {
            combined.extend_from_slice(r.as_slice());
        }
        Ok(Array::from_vec(combined))
    }
}
