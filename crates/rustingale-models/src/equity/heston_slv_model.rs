//! Heston Stochastic Local Volatility (SLV) FDM and Monte Carlo calibration models matching
//! `ql/models/equity/hestonslvfdmmodel.{hpp,cpp}` and
//! `ql/models/equity/hestonslvmcmodel.{hpp,cpp}`.

use crate::equity::fdm_slv_ops::{
    FdmHestonFwdOp, FdmHestonGreensAlgorithm, FdmHestonGreensFct, FdmMesherIntegral,
    FdmSquareRootTransform,
};
use crate::equity::heston_model::HestonModel;
use crate::marketmodels::BrownianGeneratorFactory;
use crate::processes::{HestonProcess, HestonSLVProcess};
use crate::rnd::{
    LocalVolRndCalculator, RiskNeutralDensityCalculator, SquareRootProcessRndCalculator,
};
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, Time, Volatility, ql_require};
use rustingale_math::Array;
use rustingale_math::integrals::DiscreteSimpsonIntegral;
use rustingale_math::interpolations::{Bilinear, Extrapolator, Interpolator2D};
use rustingale_math::matrix::Matrix;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, CraigSneydScheme, DouglasScheme, ExplicitEulerScheme, Fdm1dMesher,
    FdmBoundaryConditionSet, FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmScheme,
    FdmSchemeDesc, FdmSchemeType, HundsdorferScheme, ImplicitEulerScheme, ImplicitSolverType,
    ModifiedCraigSneydScheme, Predefined1dMesher,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{
    BlackVarianceSurfaceExtrapolation, FixedLocalVolSurface, LocalVolTermStructure,
    VolatilityTermStructure,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, TimeGrid};
use std::sync::{Arc, OnceLock, PoisonError, RwLock};

/// Parameters controlling the 2-D Fokker–Planck PDE leverage calibration in [`HestonSlvFdmModel`]
/// (`QuantLib::HestonSLVFokkerPlanckFdmParams`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HestonSlvFokkerPlanckFdmParams {
    /// Spatial spot grid size $N_x$.
    pub x_grid: Size,
    /// Variance grid size $N_v$.
    pub v_grid: Size,
    /// Maximum time steps per year at $t = 0$.
    pub t_max_steps_per_year: Size,
    /// Minimum time steps per year at $t \to \infty$.
    pub t_min_steps_per_year: Size,
    /// Exponential decay rate of step density with time.
    pub t_step_number_decay: Real,
    /// Number of initial Rannacher implicit-Euler smoothing steps.
    pub n_rannacher_time_steps: Size,
    /// Predictor-corrector iterations per time step.
    pub prediction_correction_steps: Size,
    /// Concentrating density parameter around $x_0 = \ln S_0$.
    pub x0_density: Real,
    /// Tail probability cutoff defining local-vol spatial domain bounds.
    pub local_vol_eps_prob: Real,
    /// Max quadrature evaluations in `LocalVolRndCalculator`.
    pub max_integration_iterations: Size,
    /// Lower tail quantile cutoff for variance grid bounds.
    pub v_lower_eps: Real,
    /// Upper tail quantile cutoff for variance grid bounds.
    pub v_upper_eps: Real,
    /// Hard minimum variance floor.
    pub v_min: Real,
    /// Concentrating density around $v_0$.
    pub v0_density: Real,
    /// Concentrating density near lower variance boundary.
    pub v_lower_bound_density: Real,
    /// Concentrating density near upper variance boundary.
    pub v_upper_bound_density: Real,
    /// Probability tail threshold beyond which wing leverage values are flat-clamped.
    pub leverage_fct_prop_eps: Real,
    /// Short-maturity density initializer at step $t_1$.
    pub greens_algorithm: FdmHestonGreensAlgorithm,
    /// Variance coordinate transformation (`Plain`, `Power`, or `Log`).
    pub trafo_type: FdmSquareRootTransform,
    /// ADI finite-difference time-stepping descriptor.
    pub scheme_desc: FdmSchemeDesc,
}

impl Default for HestonSlvFokkerPlanckFdmParams {
    fn default() -> Self {
        Self {
            x_grid: 201,
            v_grid: 301,
            t_max_steps_per_year: 1_000,
            t_min_steps_per_year: 25,
            t_step_number_decay: 3.0,
            n_rannacher_time_steps: 0,
            prediction_correction_steps: 2,
            x0_density: 0.1,
            local_vol_eps_prob: 1.0e-4,
            max_integration_iterations: 10_000,
            v_lower_eps: 1.0e-8,
            v_upper_eps: 1.0e-8,
            v_min: 0.0,
            v0_density: 1.0,
            v_lower_bound_density: 1.0,
            v_upper_bound_density: 1.0,
            leverage_fct_prop_eps: 1.0e-6,
            greens_algorithm: FdmHestonGreensAlgorithm::Gaussian,
            trafo_type: FdmSquareRootTransform::Plain,
            scheme_desc: FdmSchemeDesc::modified_craig_sneyd(),
        }
    }
}

/// Snapshot of evolved joint Fokker–Planck probability density logged at a calibration step
/// (`QuantLib::HestonSLVFDMModel::LogEntry`).
#[derive(Clone)]
pub struct HestonSlvLogEntry {
    /// Calibration time $t$.
    pub t: Time,
    /// Joint density vector on `mesher`.
    pub prob: Array,
    /// Active 2-D mesher at time `t`.
    pub mesher: Arc<FdmMesherComposite>,
}

impl std::fmt::Debug for HestonSlvLogEntry {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonSlvLogEntry")
            .field("t", &self.t)
            .field("prob_len", &self.prob.len())
            .finish_non_exhaustive()
    }
}

/// Shared dynamic view into an evolving `FixedLocalVolSurface` so PDE operators and
/// `HestonSLVProcess` observe per-step slice updates without full clones.
#[derive(Clone)]
struct SharedLocalVolSurface {
    inner: Arc<RwLock<FixedLocalVolSurface>>,
    day_counter: DayCounter,
    calendar: Calendar,
    reference_date: Date,
    max_date: Date,
    extrapolation: bool,
}

impl SharedLocalVolSurface {
    fn new(inner: Arc<RwLock<FixedLocalVolSurface>>) -> Self {
        let (day_counter, calendar, reference_date, max_date) = {
            let guard = inner.read().unwrap_or_else(PoisonError::into_inner);
            (
                guard.day_counter().clone(),
                guard.calendar().clone(),
                guard.reference_date(),
                guard.max_date(),
            )
        };
        Self {
            inner,
            day_counter,
            calendar,
            reference_date,
            max_date,
            extrapolation: false,
        }
    }
}

impl Extrapolator for SharedLocalVolSurface {
    fn enable_extrapolation(&mut self) {
        self.extrapolation = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolation = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolation
    }
}

impl TermStructure for SharedLocalVolSurface {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        self.max_date
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for SharedLocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Real {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        guard.min_strike()
    }

    fn max_strike(&self) -> Real {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        guard.max_strike()
    }
}

impl LocalVolTermStructure for SharedLocalVolSurface {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let guard = self.inner.read().unwrap_or_else(PoisonError::into_inner);
        guard.local_vol_impl(t, strike)
    }
}

fn variance_mesher(
    rnd: &SquareRootProcessRndCalculator,
    t0: Time,
    t1: Time,
    v_grid: Size,
    v0: Real,
    params: &HestonSlvFokkerPlanckFdmParams,
) -> Result<Arc<dyn Fdm1dMesher>> {
    let mut lower_bound = Real::INFINITY;
    let mut upper_bound = Real::NEG_INFINITY;
    for i in 0..=10_usize {
        let t = (t0 + (i as Real) / 10.0 * (t1 - t0)).max(1.0e-12);
        lower_bound = lower_bound.min(rnd.invcdf(params.v_lower_eps, t)?);
        upper_bound = upper_bound.max(rnd.invcdf(1.0 - params.v_upper_eps, t)?);
    }
    lower_bound = lower_bound.max(params.v_min);

    let (lo, hi, center) = match params.trafo_type {
        FdmSquareRootTransform::Log => {
            ql_require!(
                lower_bound > 0.0 && upper_bound > 0.0,
                "non-positive variance bound for Log transform"
            );
            (lower_bound.ln(), upper_bound.ln(), v0.ln())
        }
        FdmSquareRootTransform::Plain | FdmSquareRootTransform::Power => {
            (lower_bound, upper_bound, v0)
        }
    };
    let c_points = [
        (lo, params.v_lower_bound_density, false),
        (center, params.v0_density, true),
        (hi, params.v_upper_bound_density, false),
    ];
    Ok(Arc::new(Concentrating1dMesher::multi_point(
        lo, hi, v_grid, &c_points, 1.0e-8,
    )?))
}

fn integrate_pdf(
    p: &Array,
    mesher: &FdmMesherComposite,
    trafo_type: FdmSquareRootTransform,
    alpha: Real,
) -> Result<Real> {
    let integral =
        FdmMesherIntegral::new(mesher, |x, f| DiscreteSimpsonIntegral::new().value(x, f));
    if trafo_type == FdmSquareRootTransform::Power {
        let mut tp = Array::new(p.len());
        for iter in mesher.layout() {
            let idx = iter.index();
            let nu = mesher.location(&iter, 1);
            tp[idx] = p[idx] * nu.powf(alpha - 1.0);
        }
        integral.integrate(&tp)
    } else {
        integral.integrate(p)
    }
}

fn rescale_pdf(
    p: &Array,
    mesher: &FdmMesherComposite,
    trafo_type: FdmSquareRootTransform,
    alpha: Real,
) -> Result<Array> {
    let total = integrate_pdf(p, mesher, trafo_type, alpha)?;
    Ok(p / total)
}

fn reshape_pdf(
    p: &Array,
    old_mesher: &FdmMesherComposite,
    new_mesher: &FdmMesherComposite,
) -> Result<Array> {
    let old_size = old_mesher.layout().size();
    ql_require!(
        old_size == new_mesher.layout().size() && old_size == p.len(),
        "inconsistent mesher or vector size given"
    );
    let cols = old_mesher.layout().dim()[0];
    let rows = old_mesher.layout().dim()[1];
    let mut m = Matrix::zeros(rows, cols);
    for i in 0..rows {
        for j in 0..cols {
            m[(i, j)] = p[i * cols + j];
        }
    }
    let old_x = old_mesher.meshers()[0].locations().to_vec();
    let old_y = old_mesher.meshers()[1].locations().to_vec();
    let interp = Bilinear.interpolate(old_x, old_y, m)?;
    let x_min = interp.x_min();
    let x_max = interp.x_max();
    let y_min = interp.y_min();
    let y_max = interp.y_max();

    let mut p_new = Array::new(p.len());
    for iter in new_mesher.layout() {
        let x = new_mesher.location(&iter, 0);
        let v = new_mesher.location(&iter, 1);
        p_new[iter.index()] = if x > x_max || x < x_min || v > y_max || v < y_min {
            0.0
        } else {
            interp.value(x, v)?
        };
    }
    Ok(p_new)
}

fn make_scheme(
    desc: FdmSchemeDesc,
    op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>>,
) -> Result<Box<dyn FdmScheme>> {
    let bcs = FdmBoundaryConditionSet::default();
    match desc.scheme_type {
        FdmSchemeType::Hundsdorfer => Ok(Box::new(HundsdorferScheme::new(
            desc.theta, desc.mu, op, bcs,
        ))),
        FdmSchemeType::Douglas => Ok(Box::new(DouglasScheme::new(desc.theta, op, bcs))),
        FdmSchemeType::CraigSneyd => Ok(Box::new(CraigSneydScheme::new(
            desc.theta, desc.mu, op, bcs,
        ))),
        FdmSchemeType::ModifiedCraigSneyd => Ok(Box::new(ModifiedCraigSneydScheme::new(
            desc.theta, desc.mu, op, bcs,
        ))),
        FdmSchemeType::ImplicitEuler => Ok(Box::new(ImplicitEulerScheme::new(
            op,
            bcs,
            1.0e-8,
            ImplicitSolverType::BiCGStab,
        ))),
        FdmSchemeType::ExplicitEuler => Ok(Box::new(ExplicitEulerScheme::new(op, bcs))),
        other => Err(QlError::InvalidArgument(format!(
            "unsupported FDM scheme type for HestonSLV: {other:?}"
        ))),
    }
}

#[derive(Clone)]
struct SlvFdmCache {
    leverage_function: Arc<FixedLocalVolSurface>,
    log_entries: Vec<HestonSlvLogEntry>,
}

/// Forward Fokker–Planck PDE calibration for the Heston Stochastic Local Volatility model
/// (`QuantLib::HestonSLVFDMModel`).
#[derive(Clone)]
pub struct HestonSlvFdmModel {
    local_vol: Arc<dyn LocalVolTermStructure>,
    heston_model: Arc<RwLock<HestonModel>>,
    end_date: Date,
    params: HestonSlvFokkerPlanckFdmParams,
    logging: bool,
    mandatory_dates: Vec<Date>,
    mixing_factor: Real,
    cache: OnceLock<SlvFdmCache>,
}

impl std::fmt::Debug for HestonSlvFdmModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonSlvFdmModel")
            .field("end_date", &self.end_date)
            .field("mixing_factor", &self.mixing_factor)
            .field("logging", &self.logging)
            .finish_non_exhaustive()
    }
}

impl HestonSlvFdmModel {
    /// Creates a `HestonSlvFdmModel`.
    #[must_use]
    pub fn new(
        local_vol: Arc<dyn LocalVolTermStructure>,
        heston_model: Arc<RwLock<HestonModel>>,
        end_date: Date,
        params: HestonSlvFokkerPlanckFdmParams,
        logging: bool,
        mandatory_dates: Vec<Date>,
        mixing_factor: Real,
    ) -> Self {
        Self {
            local_vol,
            heston_model,
            end_date,
            params,
            logging,
            mandatory_dates,
            mixing_factor,
            cache: OnceLock::new(),
        }
    }

    /// Returns the underlying [`HestonProcess`].
    #[must_use]
    pub fn heston_process(&self) -> Arc<HestonProcess> {
        let model = self
            .heston_model
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process())
    }

    /// Returns the target market [`LocalVolTermStructure`].
    #[must_use]
    pub fn local_vol(&self) -> &Arc<dyn LocalVolTermStructure> {
        &self.local_vol
    }

    /// Computes (lazily on first call) and returns the calibrated leverage function $L(t, S)$.
    ///
    /// # Errors
    /// Returns an error if model dates, local volatility bounds, mesher construction, or PDE
    /// evolution fail.
    pub fn leverage_function(&self) -> Result<Arc<FixedLocalVolSurface>> {
        Ok(Arc::clone(&self.get_cache()?.leverage_function))
    }

    /// Computes (lazily on first call) and returns logged density snapshots when `logging == true`.
    ///
    /// # Errors
    /// Returns an error if calibration fails.
    pub fn log_entries(&self) -> Result<&[HestonSlvLogEntry]> {
        Ok(&self.get_cache()?.log_entries)
    }

    fn get_cache(&self) -> Result<&SlvFdmCache> {
        if let Some(c) = self.cache.get() {
            return Ok(c);
        }
        let built = self.perform_calculations()?;
        let _ = self.cache.set(built);
        Ok(self.cache.get().expect("SlvFdmCache initialized"))
    }

    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib::HestonSLVFDMModel::performCalculations forward PDE loop"
    )]
    fn perform_calculations(&self) -> Result<SlvFdmCache> {
        let heston_process = self.heston_process();
        let spot = Arc::clone(heston_process.s0());
        let r_ts = Arc::clone(heston_process.risk_free_rate());
        let q_ts = Arc::clone(heston_process.dividend_yield());

        let v0 = heston_process.v0();
        let kappa = heston_process.kappa();
        let theta = heston_process.theta();
        let sigma = heston_process.sigma();
        let mixed_sigma = self.mixing_factor * sigma;
        let alpha = 2.0 * kappa * theta / (mixed_sigma * mixed_sigma);

        let x_grid = self.params.x_grid;
        let v_grid = self.params.v_grid;
        let dc = r_ts.day_counter().clone();
        let reference_date = r_ts.reference_date();

        ql_require!(
            reference_date < self.end_date,
            "reference date must be smaller than final calibration date"
        );
        let t_final = dc.year_fraction(reference_date, self.end_date);
        ql_require!(
            self.local_vol.max_time() >= t_final,
            "final calibration maturity exceeds local volatility surface"
        );

        let max_dt = 1.0 / (self.params.t_max_steps_per_year as Real);
        let min_dt = 1.0 / (self.params.t_min_steps_per_year as Real);
        let mut t_idx = 0.0;
        let mut times =
            Vec::with_capacity((t_final * self.params.t_min_steps_per_year as Real) as Size + 2);
        times.push(t_idx);
        while t_idx < t_final {
            let decay_factor = (-self.params.t_step_number_decay * t_idx).exp();
            let dt = max_dt * decay_factor + min_dt * (1.0 - decay_factor);
            t_idx += dt;
            times.push(t_final.min(t_idx));
        }
        for &d in &self.mandatory_dates {
            times.push(dc.year_fraction(reference_date, d));
        }
        let time_grid = TimeGrid::from_mandatory_times(times)?;
        let grid_times = time_grid.times().to_vec();
        ql_require!(
            grid_times.len() >= 3,
            "HestonSlvFdmModel requires at least 3 time grid points"
        );

        let local_vol_rnd = LocalVolRndCalculator::with_time_grid(
            Arc::clone(&spot),
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
            Arc::clone(&self.local_vol),
            time_grid,
            x_grid,
            self.params.x0_density,
            self.params.local_vol_eps_prob,
            self.params.max_integration_iterations,
            None,
        )?;
        let rescale_steps = local_vol_rnd.rescale_time_steps()?;
        let sqrt_rnd = SquareRootProcessRndCalculator::new(v0, kappa, theta, mixed_sigma)?;
        let trafo_type = self.params.trafo_type;

        let mut x_meshers: Vec<Arc<dyn Fdm1dMesher>> = Vec::with_capacity(grid_times.len());
        let mut v_meshers: Vec<Arc<dyn Fdm1dMesher>> = Vec::with_capacity(grid_times.len());
        x_meshers.push(local_vol_rnd.mesher(0.0)?);
        v_meshers.push(Arc::new(Predefined1dMesher::new(&vec![v0; v_grid])?));

        let mut rescale_idx = 0_usize;
        for (i, &ti) in grid_times.iter().enumerate().skip(1) {
            x_meshers.push(local_vol_rnd.mesher(ti)?);
            if rescale_idx < rescale_steps.len() && i == rescale_steps[rescale_idx] {
                rescale_idx += 1;
                let t0_seg = grid_times[rescale_steps[rescale_idx - 1]];
                let t1_seg = if rescale_idx < rescale_steps.len() {
                    grid_times[rescale_steps[rescale_idx]]
                } else {
                    *grid_times.last().expect("non-empty time grid")
                };
                v_meshers.push(variance_mesher(
                    &sqrt_rnd,
                    t0_seg,
                    t1_seg,
                    v_grid,
                    v0,
                    &self.params,
                )?);
            } else {
                v_meshers.push(Arc::clone(v_meshers.last().expect("non-empty v_meshers")));
            }
        }

        let mut mesher = Arc::new(FdmMesherComposite::from_2d(
            Arc::clone(&x_meshers[1]),
            Arc::clone(&v_meshers[1]),
        )?);
        let lv0 = self.local_vol.local_vol_time(0.0, spot.value()?, true)? / v0.sqrt();
        let mut l_mat = Matrix::zeros(x_grid, grid_times.len());
        for j in 0..x_grid {
            l_mat[(j, 0)] = lv0;
            l_mat[(j, 1)] = lv0;
        }

        let mut v_strikes = Vec::with_capacity(grid_times.len());
        for xm in &x_meshers {
            let locs = xm.locations();
            let slice: Vec<Real> = locs.iter().map(|&x| x.exp()).collect();
            v_strikes.push(slice);
        }

        let lev_surface = Arc::new(RwLock::new(FixedLocalVolSurface::from_times_and_strikes(
            reference_date,
            &grid_times,
            v_strikes,
            l_mat,
            dc,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        )?));
        let lev_view: Arc<dyn LocalVolTermStructure> =
            Arc::new(SharedLocalVolSurface::new(Arc::clone(&lev_surface)));

        let mut heston_fwd_op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
            Arc::new(RwLock::new(Box::new(FdmHestonFwdOp::new(
                Arc::clone(&mesher) as _,
                &heston_process,
                trafo_type,
                Some(Arc::clone(&lev_view)),
                self.mixing_factor,
            )?)));

        let mut p = FdmHestonGreensFct::new(
            Arc::clone(&mesher) as _,
            Arc::clone(&heston_process),
            trafo_type,
            lv0,
        )
        .get(grid_times[1], self.params.greens_algorithm)?;

        let mut log_entries = Vec::new();
        if self.logging {
            log_entries.push(HestonSlvLogEntry {
                t: grid_times[1],
                prob: p.clone(),
                mesher: Arc::clone(&mesher),
            });
        }

        let simpson = DiscreteSimpsonIntegral::new();
        for i in 2..grid_times.len() {
            let t = grid_times[i];
            let dt = t - grid_times[i - 1];

            if !Arc::ptr_eq(&mesher.meshers()[0], &x_meshers[i])
                || !Arc::ptr_eq(&mesher.meshers()[1], &v_meshers[i])
            {
                let new_mesher = Arc::new(FdmMesherComposite::from_2d(
                    Arc::clone(&x_meshers[i]),
                    Arc::clone(&v_meshers[i]),
                )?);
                p = reshape_pdf(&p, &mesher, &new_mesher)?;
                mesher = new_mesher;
                p = rescale_pdf(&p, &mesher, trafo_type, alpha)?;
                heston_fwd_op = Arc::new(RwLock::new(Box::new(FdmHestonFwdOp::new(
                    Arc::clone(&mesher) as _,
                    &heston_process,
                    trafo_type,
                    Some(Arc::clone(&lev_view)),
                    self.mixing_factor,
                )?)));
            }

            let mut pn = p.clone();
            let x_vals: Vec<Real> = mesher.meshers()[0]
                .locations()
                .iter()
                .map(|&lx| lx.exp())
                .collect();
            let v_arr = Array::from_slice(mesher.meshers()[1].locations());
            let v_p_weight =
                (trafo_type == FdmSquareRootTransform::Power).then(|| v_arr.powf(alpha - 1.0));
            let v_vp_weight = match trafo_type {
                FdmSquareRootTransform::Log => v_arr.exp(),
                FdmSquareRootTransform::Power => v_arr.powf(alpha),
                FdmSquareRootTransform::Plain => v_arr.clone(),
            };
            let mut l_col = vec![1.0; x_vals.len()];
            let mut p_slice = Array::new(v_grid);
            let mut integrand = Array::new(v_grid);

            for _r in 0..self.params.prediction_correction_steps {
                let fdm_scheme_desc = if i < self.params.n_rannacher_time_steps + 2 {
                    FdmSchemeDesc::implicit_euler()
                } else {
                    self.params.scheme_desc
                };
                let mut fdm_scheme = make_scheme(fdm_scheme_desc, Arc::clone(&heston_fwd_op))?;

                for (j, &s_j) in x_vals.iter().enumerate() {
                    for k in 0..v_grid {
                        p_slice[k] = pn[j + k * x_grid];
                    }
                    let p_int = if let Some(w) = &v_p_weight {
                        for k in 0..v_grid {
                            integrand[k] = w[k] * p_slice[k];
                        }
                        simpson.value(&v_arr, &integrand)?
                    } else {
                        simpson.value(&v_arr, &p_slice)?
                    };
                    for k in 0..v_grid {
                        integrand[k] = v_vp_weight[k] * p_slice[k];
                    }
                    let vp_int = simpson.value(&v_arr, &integrand)?;
                    let scale = p_int / vp_int;
                    let lv = self.local_vol.local_vol_time(t, s_j, true)?;
                    let l_val = if scale.is_finite() && scale >= 0.0 {
                        lv * scale.sqrt()
                    } else {
                        1.0
                    };
                    l_col[j] = l_val.clamp(0.001, 50.0);
                }

                {
                    let mut guard = lev_surface.write().map_err(|_| {
                        QlError::InvalidOperation("leverage surface lock poisoned".into())
                    })?;
                    guard.update_slice(i, None, &l_col)?;
                }

                let s_lower_bound = x_vals[0].max(
                    local_vol_rnd
                        .invcdf(self.params.leverage_fct_prop_eps, t)?
                        .exp(),
                );
                let s_upper_bound = x_vals[x_vals.len() - 1].min(
                    local_vol_rnd
                        .invcdf(1.0 - self.params.leverage_fct_prop_eps, t)?
                        .exp(),
                );
                let lower_l = lev_view.local_vol_time(t, s_lower_bound, true)?;
                let upper_l = lev_view.local_vol_time(t, s_upper_bound, true)?;

                for (j, &s_j) in x_vals.iter().enumerate() {
                    if s_j < s_lower_bound {
                        l_col[j] = lower_l;
                    } else if s_j > s_upper_bound {
                        l_col[j] = upper_l;
                    }
                }
                {
                    let mut guard = lev_surface.write().map_err(|_| {
                        QlError::InvalidOperation("leverage surface lock poisoned".into())
                    })?;
                    guard.update_slice(i, None, &l_col)?;
                }

                pn = p.clone();
                fdm_scheme.set_step(dt);
                fdm_scheme.step(&mut pn, t)?;
            }

            p = rescale_pdf(&pn, &mesher, trafo_type, alpha)?;
            if self.logging {
                log_entries.push(HestonSlvLogEntry {
                    t,
                    prob: p.clone(),
                    mesher: Arc::clone(&mesher),
                });
            }
        }

        let final_surface = {
            let guard = lev_surface.read().unwrap_or_else(PoisonError::into_inner);
            guard.clone()
        };
        Ok(SlvFdmCache {
            leverage_function: Arc::new(final_surface),
            log_entries,
        })
    }
}

/// Particle Monte Carlo calibration for the Heston Stochastic Local Volatility model
/// (`QuantLib::HestonSLVMCModel`).
#[derive(Clone)]
pub struct HestonSlvMcModel {
    local_vol: Arc<dyn LocalVolTermStructure>,
    heston_model: Arc<RwLock<HestonModel>>,
    brownian_generator_factory: Arc<dyn BrownianGeneratorFactory>,
    end_date: Date,
    n_bins: Size,
    calibration_paths: Size,
    mixing_factor: Real,
    time_grid: TimeGrid,
    leverage_cache: OnceLock<Arc<FixedLocalVolSurface>>,
}

impl std::fmt::Debug for HestonSlvMcModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonSlvMcModel")
            .field("end_date", &self.end_date)
            .field("n_bins", &self.n_bins)
            .field("calibration_paths", &self.calibration_paths)
            .field("mixing_factor", &self.mixing_factor)
            .finish_non_exhaustive()
    }
}

impl HestonSlvMcModel {
    /// Creates a `HestonSlvMcModel` for Monte Carlo particle leverage calibration.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `n_bins == 0`,
    /// `calibration_paths == 0`, or the time grid cannot be constructed.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::HestonSLVMCModel constructor"
    )]
    pub fn new(
        local_vol: Arc<dyn LocalVolTermStructure>,
        heston_model: Arc<RwLock<HestonModel>>,
        brownian_generator_factory: Arc<dyn BrownianGeneratorFactory>,
        end_date: Date,
        time_steps_per_year: Size,
        n_bins: Size,
        calibration_paths: Size,
        mandatory_dates: &[Date],
        mixing_factor: Real,
    ) -> Result<Self> {
        ql_require!(n_bins >= 1, "n_bins must be positive");
        ql_require!(calibration_paths >= 1, "calibration_paths must be positive");
        ql_require!(
            calibration_paths >= n_bins,
            "calibration_paths ({calibration_paths}) must be >= n_bins ({n_bins})"
        );

        let (dc, ref_date) = {
            let model = heston_model
                .read()
                .map_err(|_| QlError::InvalidOperation("heston model lock poisoned".into()))?;
            let r_ts = model.process().risk_free_rate();
            (r_ts.day_counter().clone(), r_ts.reference_date())
        };

        let mut grid_times = Vec::with_capacity(mandatory_dates.len() + 1);
        for &d in mandatory_dates {
            grid_times.push(dc.year_fraction(ref_date, d));
        }
        grid_times.push(dc.year_fraction(ref_date, end_date));
        let last_t = *grid_times
            .last()
            .ok_or_else(|| QlError::InvalidArgument("empty grid times".into()))?;
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "last_t * time_steps_per_year is bounded and non-negative"
        )]
        let steps = (last_t * (time_steps_per_year as Real)).max(2.0) as Size;
        let time_grid = TimeGrid::from_mandatory_times_with_steps(grid_times, steps)?;

        Ok(Self {
            local_vol,
            heston_model,
            brownian_generator_factory,
            end_date,
            n_bins,
            calibration_paths,
            mixing_factor,
            time_grid,
            leverage_cache: OnceLock::new(),
        })
    }

    /// Returns the underlying [`HestonProcess`].
    #[must_use]
    pub fn heston_process(&self) -> Arc<HestonProcess> {
        let model = self
            .heston_model
            .read()
            .unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process())
    }

    /// Returns the target market [`LocalVolTermStructure`].
    #[must_use]
    pub fn local_vol(&self) -> &Arc<dyn LocalVolTermStructure> {
        &self.local_vol
    }

    /// Computes (lazily on first call) and returns the calibrated leverage function $L(t, S)$.
    ///
    /// # Errors
    /// Returns an error if Brownian generation, process evolution, or surface construction fails.
    pub fn leverage_function(&self) -> Result<Arc<FixedLocalVolSurface>> {
        if let Some(cached) = self.leverage_cache.get() {
            return Ok(Arc::clone(cached));
        }
        let built = Arc::new(self.perform_calculations()?);
        let _ = self.leverage_cache.set(Arc::clone(&built));
        Ok(Arc::clone(
            self.leverage_cache
                .get()
                .expect("MC leverage_cache initialized"),
        ))
    }

    fn perform_calculations(&self) -> Result<FixedLocalVolSurface> {
        let heston_process = self.heston_process();
        let spot_val = heston_process.s0().value()?;
        let v0 = heston_process.v0();
        let dc = heston_process.risk_free_rate().day_counter().clone();
        let reference_date = heston_process.risk_free_rate().reference_date();

        let lv0 = self.local_vol.local_vol_time(0.0, spot_val, true)? / v0.sqrt();
        let n_times = self.time_grid.len();
        let mut l_mat = Matrix::zeros(self.n_bins, n_times);
        for i in 0..self.n_bins {
            l_mat[(i, 0)] = lv0;
        }

        let u = (self.n_bins / 2) as Real;
        let dx = spot_val * QL_EPSILON.sqrt();
        let base_strikes: Vec<Real> = (0..self.n_bins)
            .map(|j| spot_val + ((j as Real) - u) * dx)
            .collect();
        let mut v_strikes = vec![base_strikes; n_times];

        let lev_surface = Arc::new(RwLock::new(FixedLocalVolSurface::from_times_and_strikes(
            reference_date,
            self.time_grid.times(),
            v_strikes.clone(),
            l_mat,
            dc,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        )?));
        let lev_view: Arc<dyn LocalVolTermStructure> =
            Arc::new(SharedLocalVolSurface::new(Arc::clone(&lev_surface)));
        let slv_process =
            HestonSLVProcess::with_mixing_factor(heston_process, lev_view, self.mixing_factor);

        let mut pairs = vec![(spot_val, v0); self.calibration_paths];
        let k = self.calibration_paths / self.n_bins;
        let m = self.calibration_paths % self.n_bins;
        let time_steps = n_times - 1;

        let mut paths = vec![0.0_f64; self.calibration_paths * time_steps * 2];
        let mut brownian = self.brownian_generator_factory.create(2, time_steps)?;
        let mut step_tmp = [0.0_f64; 2];
        for i in 0..self.calibration_paths {
            brownian.next_path()?;
            for j in 0..time_steps {
                brownian.next_step(&mut step_tmp)?;
                let idx = (i * time_steps + j) * 2;
                paths[idx] = step_tmp[0];
                paths[idx + 1] = step_tmp[1];
            }
        }

        let mut x0 = [0.0_f64; 2];
        let mut x1 = [0.0_f64; 2];
        let mut dw = [0.0_f64; 2];
        let mut col_vals = vec![0.0; self.n_bins];

        for n in 1..n_times {
            let t = self.time_grid[n - 1];
            let dt = self.time_grid.dt(n - 1);

            for (i, pair) in pairs.iter_mut().enumerate() {
                x0[0] = pair.0;
                x0[1] = pair.1;
                let idx = (i * time_steps + (n - 1)) * 2;
                dw[0] = paths[idx];
                dw[1] = paths[idx + 1];
                slv_process.evolve_into(t, &x0, dt, &dw, &mut x1)?;
                pair.0 = x1[0];
                pair.1 = x1[1];
            }

            pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));

            let mut s = 0_usize;
            for i in 0..self.n_bins {
                let inc = k + usize::from(i < m);
                let e = s + inc;
                let sum = pairs[s..e].iter().map(|p| p.1).sum::<Real>() / (inc as Real);
                let strike_mid = f64::midpoint(pairs[e - 1].0, pairs[s].0);
                v_strikes[n][i] = strike_mid;
                let lv = self.local_vol.local_vol_time(t, strike_mid, true)?;
                col_vals[i] = (lv * lv / sum.max(1.0e-18)).sqrt();
                s = e;
            }

            {
                let mut guard = lev_surface.write().map_err(|_| {
                    QlError::InvalidOperation("leverage surface lock poisoned".into())
                })?;
                guard.update_slice(n, Some(v_strikes[n].clone()), &col_vals)?;
            }
        }

        let final_surface = {
            let guard = lev_surface
                .read()
                .map_err(|_| QlError::InvalidOperation("leverage surface lock poisoned".into()))?;
            guard.clone()
        };
        Ok(final_surface)
    }
}
