//! Local volatility Fokker–Planck forward operator and risk-neutral density calculator
//! matching `ql/methods/finitedifferences/operators/fdmlocalvolfwdop.{hpp,cpp}` and
//! `ql/methods/finitedifferences/utilities/localvolrndcalculator.{hpp,cpp}`.

use crate::rnd::{InvCdfHelper, RiskNeutralDensityCalculator};
use rustingale_core::{
    Compounding, QL_EPSILON, QlError, Quote, Real, Result, Size, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_math::distributions::{InverseCumulativeNormal, NormalDistribution};
use rustingale_math::integrals::{DiscreteSimpsonIntegral, GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::{CubicInterpolation, CubicNaturalSpline};
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, DouglasScheme, Fdm1dMesher, FdmBoundaryConditionSet, FdmLinearOp,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmScheme, Predefined1dMesher,
    TripleBandLinearOp, first_derivative_op, second_derivative_op,
};
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Frequency, TimeGrid};
use std::sync::{Arc, OnceLock};

/// Local volatility Fokker–Planck forward PDE operator (`QuantLib::FdmLocalVolFwdOp`).
#[derive(Clone)]
pub struct FdmLocalVolFwdOp {
    mesher: Arc<dyn FdmMesher>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    local_vol: Arc<dyn LocalVolTermStructure>,
    x: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    direction: Size,
}

impl std::fmt::Debug for FdmLocalVolFwdOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmLocalVolFwdOp")
            .field("direction", &self.direction)
            .finish_non_exhaustive()
    }
}

impl FdmLocalVolFwdOp {
    /// Creates an `FdmLocalVolFwdOp` along `direction` on `mesher`.
    pub fn new(
        mesher: Arc<dyn FdmMesher>,
        _spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        local_vol: Arc<dyn LocalVolTermStructure>,
        direction: Size,
    ) -> Result<Self> {
        let mut x_vals = Vec::with_capacity(mesher.layout().size());
        for iter in mesher.layout() {
            x_vals.push(mesher.location(&iter, direction).exp());
        }
        let x = Array::from_vec(x_vals);
        let dx_map = first_derivative_op(direction, &mesher)?;
        let dxx_map = second_derivative_op(direction, &mesher)?;
        let map_t = TripleBandLinearOp::new(direction, Arc::clone(&mesher))?;
        Ok(Self {
            mesher,
            r_ts,
            q_ts,
            local_vol,
            x,
            dx_map,
            dxx_map,
            map_t,
            direction,
        })
    }
}

impl FdmLinearOp for FdmLocalVolFwdOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.map_t.apply(r)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmLocalVolFwdOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .r_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .q_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();

        let t_mid = f64::midpoint(t1, t2);
        let n = self.mesher.layout().size();
        let mut v = Array::new(n);
        for iter in self.mesher.layout() {
            let i = iter.index();
            let vol = self.local_vol.local_vol_time(t_mid, self.x[i], true)?;
            v[i] = vol * vol;
        }
        let half_v = &v * 0.5;
        let dx_coeff = &half_v + (-r + q);
        let lhs = self.dx_map.mult_r(&dx_coeff)?;
        let rhs = self.dxx_map.mult_r(&half_v)?;
        self.map_t
            .axpyb(&Array::from_vec(vec![1.0]), &lhs, &rhs, &Array::new(0))
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction {
            self.map_t.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(self.direction, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map_t.to_matrix()?])
    }
}

#[derive(Clone)]
struct LocalVolCache {
    xm: Vec<Arc<dyn Fdm1dMesher>>,
    pm: Vec<Vec<Real>>,
    rescale_time_steps: Vec<Size>,
    p_fct: Vec<CubicInterpolation>,
}

/// Risk-neutral terminal log-spot ($x = \ln S$) density calculator computed by solving
/// the 1-D Fokker–Planck forward PDE under a [`LocalVolTermStructure`]
/// (`QuantLib::LocalVolRNDCalculator`).
#[derive(Clone)]
pub struct LocalVolRndCalculator {
    x_grid: Size,
    t_grid: Size,
    x0_density: Real,
    local_vol_prob_eps: Real,
    max_iter: Size,
    gaussian_step_size: Option<Time>,
    spot: Arc<dyn Quote>,
    local_vol: Arc<dyn LocalVolTermStructure>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    time_grid: TimeGrid,
    cache: OnceLock<LocalVolCache>,
}

impl std::fmt::Debug for LocalVolRndCalculator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocalVolRndCalculator")
            .field("x_grid", &self.x_grid)
            .field("t_grid", &self.t_grid)
            .field("x0_density", &self.x0_density)
            .field("local_vol_prob_eps", &self.local_vol_prob_eps)
            .finish_non_exhaustive()
    }
}

impl LocalVolRndCalculator {
    /// Creates a `LocalVolRndCalculator` with a uniform [`TimeGrid`] over `[0, local_vol.max_time()]`
    /// using QuantLib's defaults (`x_grid = 101`, `t_grid = 51`, `x0_density = 0.1`,
    /// `eps = 1e-6`, `max_iter = 10000`, `gaussian_step_size = None`).
    pub fn new(
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        local_vol: Arc<dyn LocalVolTermStructure>,
    ) -> Result<Self> {
        Self::with_params(
            spot, r_ts, q_ts, local_vol, 101, 51, 0.1, 1.0e-6, 10_000, None,
        )
    }

    /// Creates a `LocalVolRndCalculator` with uniform time steps and explicit parameters.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::LocalVolRNDCalculator constructor"
    )]
    pub fn with_params(
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        local_vol: Arc<dyn LocalVolTermStructure>,
        x_grid: Size,
        t_grid: Size,
        x0_density: Real,
        local_vol_prob_eps: Real,
        max_iter: Size,
        gaussian_step_size: Option<Time>,
    ) -> Result<Self> {
        let time_grid = TimeGrid::new(local_vol.max_time(), t_grid)?;
        Ok(Self {
            x_grid,
            t_grid,
            x0_density,
            local_vol_prob_eps,
            max_iter,
            gaussian_step_size,
            spot,
            local_vol,
            r_ts,
            q_ts,
            time_grid,
            cache: OnceLock::new(),
        })
    }

    /// Creates a `LocalVolRndCalculator` using an explicit [`TimeGrid`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::LocalVolRNDCalculator TimeGrid constructor"
    )]
    pub fn with_time_grid(
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        local_vol: Arc<dyn LocalVolTermStructure>,
        time_grid: TimeGrid,
        x_grid: Size,
        x0_density: Real,
        local_vol_prob_eps: Real,
        max_iter: Size,
        gaussian_step_size: Option<Time>,
    ) -> Result<Self> {
        ql_require!(
            time_grid.len() >= 2,
            "time grid must contain at least 2 points"
        );
        let t_grid = time_grid.len() - 1;
        Ok(Self {
            x_grid,
            t_grid,
            x0_density,
            local_vol_prob_eps,
            max_iter,
            gaussian_step_size,
            spot,
            local_vol,
            r_ts,
            q_ts,
            time_grid,
            cache: OnceLock::new(),
        })
    }

    /// Returns the underlying [`TimeGrid`].
    #[must_use]
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Returns the spatial 1-D mesher at grid time `t`.
    pub fn mesher(&self, t: Time) -> Result<Arc<dyn Fdm1dMesher>> {
        let cache = self.get_cache()?;
        let idx = self.time_grid.index(t)?;
        ql_require!(idx <= cache.xm.len(), "inconsistent time {t} given");
        if idx > 0 {
            Ok(Arc::clone(&cache.xm[idx - 1]))
        } else {
            let x0 = self.spot.value()?.ln();
            Ok(Arc::new(Predefined1dMesher::new(&vec![x0; self.x_grid])?))
        }
    }

    /// Returns the 1-based time-step indices at which domain rescaling occurred.
    pub fn rescale_time_steps(&self) -> Result<Vec<Size>> {
        let cache = self.get_cache()?;
        Ok(cache.rescale_time_steps.clone())
    }

    fn get_cache(&self) -> Result<&LocalVolCache> {
        if let Some(c) = self.cache.get() {
            return Ok(c);
        }
        let built = self.perform_calculations()?;
        let _ = self.cache.set(built);
        Ok(self.cache.get().expect("LocalVolCache initialized"))
    }

    fn rescale_pdf(x: &Array, p: &Array) -> Result<Array> {
        let integral = DiscreteSimpsonIntegral::new().value(x, p)?;
        Ok(p / integral)
    }

    fn probability_interpolation(cache: &LocalVolCache, idx: Size, x: Real) -> Result<Real> {
        let locs = cache.xm[idx].locations();
        if x < locs[0] || x > locs[locs.len() - 1] {
            Ok(0.0)
        } else {
            cache.p_fct[idx].value(x)
        }
    }

    #[expect(
        clippy::too_many_lines,
        reason = "FDM forward Fokker-Planck density evolution loop over time grid"
    )]
    fn perform_calculations(&self) -> Result<LocalVolCache> {
        let s0 = self.spot.value()?;
        let s_t = self.time_grid[1];
        let mut t = match self.gaussian_step_size {
            Some(step) if step > 0.0 => s_t.min(step),
            _ => s_t.min(0.5 * s_t),
        };
        let vol = self.local_vol.local_vol_time(0.0, s0, true)?;
        let std_dev = vol * t.sqrt();
        let mut xm = -0.5 * std_dev * std_dev
            + (s0 * self.q_ts.discount_time(t, true)? / self.r_ts.discount_time(t, true)?).ln();

        let std_dev_first = vol * s_t.sqrt();
        let norm_inv_eps = InverseCumulativeNormal::standard().value(1.0 - self.local_vol_prob_eps);
        let mut s_lower_bound = xm - norm_inv_eps * std_dev_first;
        let mut s_upper_bound = xm + norm_inv_eps * std_dev_first;

        let mut mesher: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::single_point(
            s_lower_bound,
            s_upper_bound,
            self.x_grid,
            Some((xm, self.x0_density)),
            true,
        )?);

        let mut x = Array::from_vec(mesher.locations().to_vec());
        let gaussian_pdf = NormalDistribution::new(xm, std_dev)?;
        let mut p = Array::from_vec(
            x.as_slice()
                .iter()
                .map(|&xi| gaussian_pdf.value(xi))
                .collect(),
        );
        p = Self::rescale_pdf(&x, &p)?;

        ql_require!(
            x.len() > 10,
            "x grid is too small; minimum size is greater than 10"
        );
        let b = (x.len() as Real * 0.04).floor().max(1.0) as Size;

        let make_evolver = |m: &Arc<dyn Fdm1dMesher>| -> Result<DouglasScheme> {
            let comp = Arc::new(FdmMesherComposite::from_1d(Arc::clone(m))?);
            let op = FdmLocalVolFwdOp::new(
                comp,
                Arc::clone(&self.spot),
                Arc::clone(&self.r_ts),
                Arc::clone(&self.q_ts),
                Arc::clone(&self.local_vol),
                0,
            )?;
            let boxed: Box<dyn FdmLinearOpComposite> = Box::new(op);
            Ok(DouglasScheme::new(
                0.5,
                Arc::new(std::sync::RwLock::new(boxed)),
                FdmBoundaryConditionSet::default(),
            ))
        };

        let mut evolver = make_evolver(&mesher)?;
        let mut xm_vec = Vec::with_capacity(self.t_grid);
        let mut pm_vec = Vec::with_capacity(self.t_grid);
        let mut p_fct_vec = Vec::with_capacity(self.t_grid);
        let mut rescale_time_steps = Vec::new();
        let last_grid_time = *self
            .time_grid
            .times()
            .last()
            .ok_or_else(|| QlError::InvalidArgument("empty time grid".into()))?;

        for i in 1..=self.t_grid {
            let dt = self.time_grid[i] - t;
            let p_slice = p.as_slice();
            let max_left = p_slice[..b]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));
            let max_right = p_slice[p_slice.len() - b..]
                .iter()
                .fold(0.0_f64, |acc, &v| acc.max(v.abs()));

            if max_left.max(max_right) > self.local_vol_prob_eps {
                rescale_time_steps.push(i);
                let old_lower = s_lower_bound;
                let old_upper = s_upper_bound;

                let simpson = DiscreteSimpsonIntegral::new();
                xm = simpson.value(&x, &(&x * &p))?;
                let vols = Array::from_vec(
                    x.as_slice()
                        .iter()
                        .map(|&xi| self.local_vol.local_vol_time(t + dt, xi.exp(), true))
                        .collect::<Result<Vec<Real>>>()?,
                );
                let vm = simpson.value(&x, &vols)? / (x[x.len() - 1] - x[0]);
                let scaling_factor = vm * (0.5 * last_grid_time).sqrt();

                if max_left > self.local_vol_prob_eps {
                    s_lower_bound -= scaling_factor * (old_upper - old_lower);
                }
                if max_right > self.local_vol_prob_eps {
                    s_upper_bound += scaling_factor * (old_upper - old_lower);
                }

                mesher = Arc::new(Concentrating1dMesher::single_point(
                    s_lower_bound,
                    s_upper_bound,
                    self.x_grid,
                    Some((xm, 0.1)),
                    false,
                )?);

                let p_spline =
                    CubicNaturalSpline::new(x.as_slice().to_vec(), p.as_slice().to_vec())?;
                let xn = Array::from_vec(mesher.locations().to_vec());
                let mut pn = Array::new(xn.len());
                for (j, &xnj) in xn.as_slice().iter().enumerate() {
                    if xnj >= old_lower && xnj <= old_upper {
                        pn[j] = p_spline.value(xnj)?;
                    }
                }

                x = xn;
                p = Self::rescale_pdf(&x, &pn)?;
                evolver = make_evolver(&mesher)?;
            }

            evolver.set_step(dt);
            t += dt;
            if dt > QL_EPSILON {
                evolver.step(&mut p, t)?;
                p = Self::rescale_pdf(&x, &p)?;
            }

            let spline =
                CubicNaturalSpline::new(mesher.locations().to_vec(), p.as_slice().to_vec())?;
            pm_vec.push(p.as_slice().to_vec());
            xm_vec.push(Arc::clone(&mesher));
            p_fct_vec.push(spline);
        }

        Ok(LocalVolCache {
            xm: xm_vec,
            pm: pm_vec,
            rescale_time_steps,
            p_fct: p_fct_vec,
        })
    }
}

impl RiskNeutralDensityCalculator for LocalVolRndCalculator {
    fn pdf(&self, x: Real, t: Time) -> Result<Real> {
        let cache = self.get_cache()?;
        let times = self.time_grid.times();
        let last_time = *times
            .last()
            .ok_or_else(|| QlError::InvalidArgument("empty time grid".into()))?;
        ql_require!(t > 0.0, "positive time expected");
        ql_require!(
            t <= last_time,
            "given time ({t}) exceeds local vol time grid ({last_time})"
        );

        let t_min = times[1].min(1.0 / 365.0);
        if t <= t_min {
            let s0 = self.spot.value()?;
            let vol = self.local_vol.local_vol_time(0.0, s0, true)?;
            let std_dev = vol * t.sqrt();
            let xm = -0.5 * std_dev * std_dev
                + (s0 * self.q_ts.discount_time(t, true)? / self.r_ts.discount_time(t, true)?).ln();
            Ok(NormalDistribution::new(xm, std_dev)?.value(x))
        } else if t <= times[1] {
            let s0 = self.spot.value()?;
            let vol = self.local_vol.local_vol_time(0.0, s0, true)?;
            let std_dev = vol * t_min.sqrt();
            let xm = -0.5 * std_dev * std_dev
                + (s0 * self.q_ts.discount_time(t_min, true)?
                    / self.r_ts.discount_time(t_min, true)?)
                .ln();
            let gaussian_pdf = NormalDistribution::new(xm, std_dev)?;
            let delta_t = times[1] - t_min;
            let p0 = Self::probability_interpolation(cache, 0, x)?;
            Ok(gaussian_pdf.value(x) * (times[1] - t) / delta_t + p0 * (t - t_min) / delta_t)
        } else {
            let lb_idx = times.partition_point(|&ti| ti < t);
            let idx = lb_idx - 1;
            let delta_t = times[lb_idx] - times[lb_idx - 1];
            let prev = Self::probability_interpolation(cache, idx - 1, x)?;
            let curr = Self::probability_interpolation(cache, idx, x)?;
            Ok(prev * (times[lb_idx] - t) / delta_t + curr * (t - times[lb_idx - 1]) / delta_t)
        }
    }

    fn cdf(&self, x: Real, t: Time) -> Result<Real> {
        let cache = self.get_cache()?;
        let tc = self.time_grid.closest_time(t);
        let idx = if tc > t {
            self.time_grid.index(tc)? - 1
        } else {
            (cache.xm.len() - 1).min(self.time_grid.index(tc)?)
        };

        let locs = cache.xm[idx].locations();
        let mut xl = locs[0];
        let mut xr = locs[locs.len() - 1];
        if x < xl {
            return Ok(0.0);
        }
        if x > xr {
            return Ok(1.0);
        }

        let mut addition = 0.1 * (xr - xl);
        let integrator =
            GaussLobattoIntegral::with_defaults(self.max_iter, 0.1 * self.local_vol_prob_eps)?;
        if x > f64::midpoint(xl, xr) {
            while self.pdf(xr, t)? > 0.01 * self.local_vol_prob_eps {
                addition *= 1.1;
                xr += addition;
            }
            let integral = integrator.integrate(&|xi| self.pdf(xi, t).unwrap_or(0.0), x, xr)?;
            Ok(1.0 - integral)
        } else {
            while self.pdf(xl, t)? > 0.01 * self.local_vol_prob_eps {
                addition *= 1.1;
                xl -= addition;
            }
            integrator.integrate(&|xi| self.pdf(xi, t).unwrap_or(0.0), xl, x)
        }
    }

    fn invcdf(&self, p: Real, t: Time) -> Result<Real> {
        let cache = self.get_cache()?;
        let close_grid_time = self.time_grid.closest_time(t);
        if close_grid_time == 0.0 {
            let locs = cache.xm[0].locations();
            let step_size = 0.02 * (locs[locs.len() - 1] - locs[0]);
            InvCdfHelper::new(
                self,
                self.spot.value()?.ln(),
                0.1 * self.local_vol_prob_eps,
                self.max_iter,
                step_size,
            )
            .inverse_cdf(p, t)
        } else {
            let idx = self.time_grid.index(close_grid_time)? - 1;
            let x = Array::from_vec(cache.xm[idx].locations().to_vec());
            let p_arr = Array::from_vec(cache.pm[idx].clone());
            let step_size = 0.005 * (x[x.len() - 1] - x[0]);
            let xm = DiscreteSimpsonIntegral::new().value(&x, &(&x * &p_arr))?;
            InvCdfHelper::new(
                self,
                xm,
                0.1 * self.local_vol_prob_eps,
                self.max_iter,
                step_size,
            )
            .inverse_cdf(p, t)
        }
    }
}
