//! Single-factor Gaussian Short Rate (`Gsr`) model matching
//! `ql/models/shortrate/onefactormodels/gsr.{hpp,cpp}`.

use crate::calibration::model::{
    CalibratedModel, CalibratedModelBase, CalibrationHelper, CalibrationResult,
    TermStructureConsistentModel, calibrate_model,
};
use crate::calibration::parameter::{ConstantParameter, Parameter, PiecewiseConstantParameter};
use crate::processes::gsr_mf::GsrProcess;
use crate::processes::short_rate::ForwardMeasureProcess1D;
use crate::shortrate::gaussian1d::Gaussian1dModel;
use rustingale_core::{Quote, Real, Result, SimpleQuote, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::optimization::{Constraint, EndCriteria, NoConstraint, OptimizationMethod};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;
use std::sync::{Arc, PoisonError, RwLock};

/// One-factor Gaussian Short Rate (GSR) model in the $T$-forward measure (`QuantLib::Gsr`).
///
/// Arguments are `[reversion, sigma]`, matching QuantLib's `CalibratedModel` layout
/// (`arguments_[0] = reversion_`, `arguments_[1] = sigma_`).
#[derive(Clone)]
pub struct Gsr {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    vol_step_dates: Vec<Date>,
    volatilities: Vec<Arc<dyn Quote>>,
    reversions: Vec<Arc<dyn Quote>>,
    vol_step_times: Vec<Time>,
    vol_step_times_array: Array,
    state_process: Arc<GsrProcess>,
}

impl std::fmt::Debug for Gsr {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gsr")
            .field("vol_steps", &self.vol_step_dates.len())
            .field("volatilities", &self.volatility().as_slice())
            .field("reversion", &self.reversion().as_slice())
            .field("numeraire_time", &self.numeraire_time())
            .finish_non_exhaustive()
    }
}

fn compute_step_times(
    term_structure: &dyn YieldTermStructure,
    vol_step_dates: &[Date],
) -> Result<(Vec<Time>, Array)> {
    let mut times = Vec::with_capacity(vol_step_dates.len());
    for (j, &date) in vol_step_dates.iter().enumerate() {
        let t = term_structure.time_from_reference(date);
        if j == 0 {
            ql_require!(t > 0.0, "volsteptimes must be positive ({t})");
        } else {
            ql_require!(
                t > times[j - 1],
                "volsteptimes must be strictly increasing ({}@{} , {t}@{j})",
                times[j - 1],
                j - 1
            );
        }
        times.push(t);
    }
    let arr = Array::from_vec(times.clone());
    Ok((times, arr))
}

impl Gsr {
    /// Creates a `Gsr` model with constant mean `reversion`, step dates `vol_step_dates`,
    /// piecewise `volatilities`, and forward-measure horizon `t_forward` (QuantLib default `60.0`).
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        vol_step_dates: Vec<Date>,
        volatilities: &[Real],
        reversion: Real,
        t_forward: Time,
    ) -> Result<Self> {
        let vol_quotes: Vec<Arc<dyn Quote>> = volatilities
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        let rev_quotes: Vec<Arc<dyn Quote>> = vec![Arc::new(SimpleQuote::new(reversion))];
        Self::with_quotes(
            term_structure,
            vol_step_dates,
            vol_quotes,
            rev_quotes,
            t_forward,
        )
    }

    /// Creates a `Gsr` model with piecewise mean `reversions` sharing `vol_step_dates`.
    pub fn with_piecewise_reversion(
        term_structure: Arc<dyn YieldTermStructure>,
        vol_step_dates: Vec<Date>,
        volatilities: &[Real],
        reversions: &[Real],
        t_forward: Time,
    ) -> Result<Self> {
        let vol_quotes: Vec<Arc<dyn Quote>> = volatilities
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        let rev_quotes: Vec<Arc<dyn Quote>> = reversions
            .iter()
            .map(|&r| Arc::new(SimpleQuote::new(r)) as Arc<dyn Quote>)
            .collect();
        Self::with_quotes(
            term_structure,
            vol_step_dates,
            vol_quotes,
            rev_quotes,
            t_forward,
        )
    }

    /// Creates a `Gsr` model backed by floating [`Quote`] handles for `volatilities` and `reversions`.
    pub fn with_quotes(
        term_structure: Arc<dyn YieldTermStructure>,
        vol_step_dates: Vec<Date>,
        volatilities: Vec<Arc<dyn Quote>>,
        reversions: Vec<Arc<dyn Quote>>,
        t_forward: Time,
    ) -> Result<Self> {
        let (vol_step_times, vol_step_times_array) =
            compute_step_times(term_structure.as_ref(), &vol_step_dates)?;

        ql_require!(
            volatilities.len() == vol_step_times.len() + 1,
            "there must be n+1 volatilities ({}) for n volatility step times ({})",
            volatilities.len(),
            vol_step_times.len()
        );
        ql_require!(
            reversions.len() == 1 || reversions.len() == vol_step_times.len() + 1,
            "there must be 1 or n+1 reversions ({}) for n volatility step times ({})",
            reversions.len(),
            vol_step_times.len()
        );

        let rev_param: Parameter = if reversions.len() == 1 {
            ConstantParameter::with_value(reversions[0].value()?, Arc::new(NoConstraint))?
                .into_parameter()
        } else {
            let mut rev_vals = Vec::with_capacity(reversions.len());
            for q in &reversions {
                rev_vals.push(q.value()?);
            }
            PiecewiseConstantParameter::with_values(
                &vol_step_times,
                Array::from_vec(rev_vals),
                Arc::new(NoConstraint),
            )?
            .into_parameter()
        };

        let mut vol_vals = Vec::with_capacity(volatilities.len());
        for q in &volatilities {
            vol_vals.push(q.value()?);
        }
        let sigma_param = PiecewiseConstantParameter::with_values(
            &vol_step_times,
            Array::from_vec(vol_vals),
            Arc::new(NoConstraint),
        )?
        .into_parameter();

        let state_process = Arc::new(GsrProcess::new(
            vol_step_times_array.clone(),
            sigma_param.params().clone(),
            rev_param.params().clone(),
            t_forward,
            Some(term_structure.reference_date()),
            Some(term_structure.day_counter().clone()),
        )?);

        let base = CalibratedModelBase::from_arguments(vec![rev_param, sigma_param]);
        Ok(Self {
            base,
            term_structure,
            vol_step_dates,
            volatilities,
            reversions,
            vol_step_times,
            vol_step_times_array,
            state_process,
        })
    }

    /// Returns the forward-measure horizon $T$.
    #[must_use]
    pub fn numeraire_time(&self) -> Time {
        self.state_process.forward_measure_time()
    }

    /// Sets the forward-measure horizon $T$ and refreshes the state process.
    pub fn set_numeraire_time(&mut self, t: Time) {
        let process = Arc::make_mut(&mut self.state_process);
        process.set_forward_measure_time(t);
    }

    /// Returns the calibrated mean-reversion parameter vector.
    #[must_use]
    pub fn reversion(&self) -> &Array {
        self.base.arguments()[0].params()
    }

    /// Returns the calibrated piecewise volatility vector.
    #[must_use]
    pub fn volatility(&self) -> &Array {
        self.base.arguments()[1].params()
    }

    /// Returns the volatility step dates.
    #[must_use]
    pub fn vol_step_dates(&self) -> &[Date] {
        &self.vol_step_dates
    }

    /// Re-reads the underlying volatility and reversion quotes and refreshes the process.
    pub fn sync_quotes(&mut self) -> Result<()> {
        for (i, q) in self.reversions.iter().enumerate() {
            let val = q.value()?;
            self.base.arguments_mut()[0].set_param(i, val)?;
        }
        for (i, q) in self.volatilities.iter().enumerate() {
            let val = q.value()?;
            self.base.arguments_mut()[1].set_param(i, val)?;
        }
        self.generate_arguments()
    }

    /// Returns a `fix_parameters` mask fixing reversions and leaving volatilities free.
    #[must_use]
    pub fn fixed_reversions(&self) -> Vec<bool> {
        let mut res = vec![true; self.reversions.len()];
        res.resize(self.reversions.len() + self.volatilities.len(), false);
        res
    }

    /// Returns a `fix_parameters` mask fixing volatilities and leaving reversions free.
    #[must_use]
    pub fn fixed_volatilities(&self) -> Vec<bool> {
        let mut res = vec![false; self.reversions.len()];
        res.resize(self.reversions.len() + self.volatilities.len(), true);
        res
    }

    /// Returns a `fix_parameters` mask freeing only volatility index `i`.
    pub fn move_volatility(&self, i: Size) -> Result<Vec<bool>> {
        ql_require!(
            i < self.volatilities.len(),
            "volatility with index {i} does not exist (0..{})",
            self.volatilities.len() - 1
        );
        let mut res = vec![true; self.reversions.len() + self.volatilities.len()];
        res[self.reversions.len() + i] = false;
        Ok(res)
    }

    /// Returns a `fix_parameters` mask freeing only reversion index `i`.
    pub fn move_reversion(&self, i: Size) -> Result<Vec<bool>> {
        ql_require!(
            i < self.reversions.len(),
            "reversion with index {i} does not exist (0..{})",
            self.reversions.len() - 1
        );
        let mut res = vec![true; self.reversions.len() + self.volatilities.len()];
        res[i] = false;
        Ok(res)
    }

    /// Sequentially calibrates piecewise volatilities one step at a time while keeping
    /// reversions fixed (`QuantLib::Gsr::calibrateVolatilitiesIterative`).
    pub fn calibrate_volatilities_iterative<H: CalibrationHelper>(
        model: &mut Arc<RwLock<Self>>,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        let n_vols = model
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .volatilities
            .len();
        let n_helpers = helpers.len();
        for i in 0..n_helpers {
            let mask = model
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .move_volatility(i.min(n_vols - 1))?;
            calibrate_model(
                model,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                weights,
                &mask,
            )?;
        }
        Ok(())
    }

    /// Sequentially calibrates piecewise reversions one step at a time while keeping
    /// volatilities fixed (`QuantLib::Gsr::calibrateReversionsIterative`).
    pub fn calibrate_reversions_iterative<H: CalibrationHelper>(
        model: &mut Arc<RwLock<Self>>,
        helpers: &mut [H],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        constraint: Option<&Arc<dyn Constraint>>,
        weights: &[Real],
    ) -> Result<()> {
        let n_revs = model
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .reversions
            .len();
        let n_helpers = helpers.len();
        for i in 0..n_helpers {
            let mask = model
                .read()
                .unwrap_or_else(PoisonError::into_inner)
                .move_reversion(i.min(n_revs - 1))?;
            calibrate_model(
                model,
                &mut helpers[i..=i],
                method,
                end_criteria,
                constraint.cloned(),
                weights,
                &mask,
            )?;
        }
        Ok(())
    }
}

impl TermStructureConsistentModel for Gsr {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl CalibratedModel for Gsr {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let (vol_step_times, vol_step_times_array) =
            compute_step_times(self.term_structure.as_ref(), &self.vol_step_dates)?;
        self.vol_step_times = vol_step_times;
        self.vol_step_times_array = vol_step_times_array.clone();

        let revs = self.base.arguments()[0].params().clone();
        let vols = self.base.arguments()[1].params().clone();
        let process = Arc::make_mut(&mut self.state_process);
        process.flush_cache();
        process.set_times(vol_step_times_array)?;
        process.set_vols(vols)?;
        process.set_reversions(revs)?;
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl Gaussian1dModel for Gsr {
    fn state_process(&self) -> Arc<dyn StochasticProcess1D> {
        Arc::clone(&self.state_process) as Arc<dyn StochasticProcess1D>
    }

    fn zerobond_impl(
        &self,
        t_mat: Time,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        let curve = yts.unwrap_or(&self.term_structure);
        if t == 0.0 {
            return curve.discount_time(t_mat, true);
        }
        let p = &self.state_process;
        let x = y * p.std_deviation(0.0, 0.0, t) + p.expectation(0.0, 0.0, t);
        let g_tt = p.g(t, t_mat, x)?;
        let y_t = p.y(t)?;
        let d = curve.discount_time(t_mat, true)? / curve.discount_time(t, true)?;
        Ok(d * (-x * g_tt - 0.5 * y_t * g_tt * g_tt).exp())
    }

    fn numeraire_impl(
        &self,
        t: Time,
        y: Real,
        yts: Option<&Arc<dyn YieldTermStructure>>,
    ) -> Result<Real> {
        let t_fwd = self.state_process.forward_measure_time();
        let curve = yts.unwrap_or(&self.term_structure);
        if t == 0.0 {
            return curve.discount_time(t_fwd, true);
        }
        self.zerobond_impl(t_fwd, t, y, yts)
    }
}
