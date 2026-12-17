//! Multi-factor Hull-White interest-rate model (`QuantExt::HwModel`, `IrHwParametrization`,
//! `IrHwConstantParametrization`, `IrHwPiecewiseParametrization`, `IrHwStateProcess`).

use crate::models::ir_model::{IrMeasure, IrModel};
use crate::models::parametrization::{Parametrization, ZERO_CUTOFF};
use rustingale_core::{Compounding, Real, Result, Size, Time, close_enough, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::optimization::NoConstraint;
use rustingale_math::{Array, Matrix};
use rustingale_methods::StochasticProcess;
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Frequency;
use std::fmt;
use std::sync::{Arc, Mutex, PoisonError};

/// Discretization scheme for [`HwModel`] (`QuantExt::HwModel::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum HwDiscretization {
    /// Standard Euler-Maruyama discretization.
    #[default]
    Euler,
    /// Exact discretization.
    Exact,
}

/// Multi-factor Hull-White parametrization interface (`QuantExt::IrHwParametrization`).
///
/// Represents an $n$-factor short-rate state driven by $m$ correlated Brownian motions.
pub trait IrHwParametrization: Parametrization {
    /// Number of state factors $n$.
    fn n(&self) -> Size;

    /// Number of Brownian drivers $m$.
    fn m(&self) -> Size;

    /// Instantaneous volatility matrix $\sigma_x(t)$ of dimensions $m \times n$.
    fn sigma_x(&self, t: Time) -> Matrix;

    /// Instantaneous mean-reversion vector $\kappa(t)$ of length $n$.
    fn kappa(&self, t: Time) -> Array;

    /// Integrated covariance matrix $y(t)$ of dimensions $n \times n$.
    fn y(&self, t: Time) -> Matrix;

    /// Zero-coupon bond loading vector $g(t, T)$ of length $n$.
    fn g(&self, t: Time, maturity: Time) -> Result<Array>;

    /// Underlying yield term structure.
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure>;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn IrHwParametrization>;
}

/// Constant-parameter multi-factor Hull-White parametrization
/// (`QuantExt::IrHwConstantParametrization`).
#[derive(Clone)]
pub struct IrHwConstantParametrization {
    n: Size,
    m: Size,
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    sigma: Parameter,
    kappa: Parameter,
}

impl fmt::Debug for IrHwConstantParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrHwConstantParametrization")
            .field("n", &self.n)
            .field("m", &self.m)
            .field("currency", &self.currency)
            .field("name", &self.name)
            .finish_non_exhaustive()
    }
}

impl IrHwConstantParametrization {
    /// Creates a constant $n$-factor Hull-White parametrization with $m \times n$ volatility
    /// matrix `sigma` and mean-reversion vector `kappa` of length $n$.
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        sigma: &Matrix,
        kappa: &Array,
        name: Option<String>,
    ) -> Result<Self> {
        let n = kappa.len();
        let m = sigma.rows();
        ql_require!(
            sigma.columns() == n,
            "IrHwConstantParametrization: sigma ({}x{}) inconsistent with kappa ({n})",
            sigma.rows(),
            sigma.columns()
        );
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        let mut sigma_p = Parameter::new(
            n * m,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        let mut kappa_p = Parameter::new(
            n,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        for i in 0..m {
            for j in 0..n {
                sigma_p.set_param(i * n + j, sigma[(i, j)])?;
            }
        }
        for i in 0..n {
            kappa_p.set_param(i, kappa.as_slice()[i])?;
        }
        Ok(Self {
            n,
            m,
            currency,
            name: nm,
            term_structure,
            sigma: sigma_p,
            kappa: kappa_p,
        })
    }

    #[inline]
    fn sigma_comp(&self, i: Size, j: Size) -> Real {
        self.sigma.params().as_slice()[i * self.n + j]
    }

    #[inline]
    fn kappa_comp(&self, i: Size) -> Real {
        self.kappa.params().as_slice()[i]
    }
}

impl Parametrization for IrHwConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.sigma),
            1 => Some(&self.kappa),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.sigma),
            1 => Some(&mut self.kappa),
            _ => None,
        }
    }
}

impl IrHwParametrization for IrHwConstantParametrization {
    fn n(&self) -> Size {
        self.n
    }

    fn m(&self) -> Size {
        self.m
    }

    fn sigma_x(&self, _t: Time) -> Matrix {
        let mut res = Matrix::zeros(self.m, self.n);
        for i in 0..self.m {
            for j in 0..self.n {
                res[(i, j)] = self.sigma_comp(i, j);
            }
        }
        res
    }

    fn kappa(&self, _t: Time) -> Array {
        let mut res = Array::new(self.n);
        for i in 0..self.n {
            res.as_mut_slice()[i] = self.kappa_comp(i);
        }
        res
    }

    fn y(&self, t: Time) -> Matrix {
        let mut y = Matrix::zeros(self.n, self.n);
        for i in 0..self.n {
            let ki = self.kappa_comp(i);
            for j in 0..=i {
                let kj = self.kappa_comp(j);
                let kij = ki + kj;
                let tmp = if kij.abs() < ZERO_CUTOFF {
                    t
                } else {
                    (1.0 - (-kij * t).exp()) / kij
                };
                let mut sum = 0.0;
                for k in 0..self.m {
                    sum += self.sigma_comp(k, i) * self.sigma_comp(k, j) * tmp;
                }
                y[(i, j)] = sum;
                y[(j, i)] = sum;
            }
        }
        y
    }

    fn g(&self, t: Time, maturity: Time) -> Result<Array> {
        ql_require!(
            t <= maturity,
            "IrHwConstantParametrization::g({t}, {maturity}) invalid, expected t <= T"
        );
        let mut g = Array::new(self.n);
        let dt = maturity - t;
        for i in 0..self.n {
            let ki = self.kappa_comp(i);
            g.as_mut_slice()[i] = if ki.abs() < ZERO_CUTOFF {
                dt
            } else {
                (1.0 - (-ki * dt).exp()) / ki
            };
        }
        Ok(g)
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn clone_box(&self) -> Box<dyn IrHwParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant multi-factor Hull-White parametrization
/// (`QuantExt::IrHwPiecewiseParametrization`).
#[derive(Clone)]
pub struct IrHwPiecewiseParametrization {
    n: Size,
    m: Size,
    currency: Currency,
    name: String,
    term_structure: Arc<dyn YieldTermStructure>,
    times: Vec<Real>,
    sigma: Parameter,
    kappa: Parameter,
}

impl fmt::Debug for IrHwPiecewiseParametrization {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrHwPiecewiseParametrization")
            .field("n", &self.n)
            .field("m", &self.m)
            .field("currency", &self.currency)
            .field("name", &self.name)
            .field("times", &self.times)
            .finish_non_exhaustive()
    }
}

impl IrHwPiecewiseParametrization {
    /// Creates a piecewise-constant $n$-factor Hull-White parametrization over `times`.
    ///
    /// Expects `sigma.len() == times.len() + 1` and `kappa.len() == times.len() + 1`.
    pub fn new(
        currency: Currency,
        term_structure: Arc<dyn YieldTermStructure>,
        times: Vec<Real>,
        sigma: &[Matrix],
        kappa: &[Array],
        name: Option<String>,
    ) -> Result<Self> {
        for i in 1..times.len() {
            ql_require!(
                times[i] > times[i - 1],
                "IrHwPiecewiseParametrization: times must be strictly increasing"
            );
        }
        let buckets = times.len() + 1;
        ql_require!(
            sigma.len() == buckets,
            "IrHwPiecewiseParametrization: sigma len ({}) inconsistent with times len ({})",
            sigma.len(),
            times.len()
        );
        ql_require!(
            kappa.len() == buckets,
            "IrHwPiecewiseParametrization: kappa len ({}) inconsistent with times len ({})",
            kappa.len(),
            times.len()
        );
        let n = kappa[0].len();
        let m = sigma[0].rows();
        ql_require!(
            sigma[0].columns() == n,
            "IrHwPiecewiseParametrization: sigma ({}x{}) inconsistent with kappa ({n})",
            m,
            sigma[0].columns()
        );
        for (k_idx, (s_k, k_k)) in sigma.iter().zip(kappa.iter()).enumerate() {
            ql_require!(
                s_k.rows() == m && s_k.columns() == n,
                "IrHwPiecewiseParametrization: sigma[{k_idx}] shape ({}x{}) inconsistent with {m}x{n}",
                s_k.rows(),
                s_k.columns()
            );
            ql_require!(
                k_k.len() == n,
                "IrHwPiecewiseParametrization: kappa[{k_idx}] len ({}) inconsistent with {n}",
                k_k.len()
            );
        }
        let nm = match name {
            Some(s) => s,
            None => currency.code()?.to_owned(),
        };
        let mut sigma_p = Parameter::new(
            n * m * buckets,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        let mut kappa_p = Parameter::new(
            n * buckets,
            Arc::new(NullParameterImpl),
            Arc::new(NoConstraint),
        );
        for i in 0..m {
            for j in 0..n {
                for (k_idx, s_k) in sigma.iter().enumerate() {
                    let flat = i * (n * buckets) + j * buckets + k_idx;
                    sigma_p.set_param(flat, s_k[(i, j)])?;
                }
            }
        }
        for i in 0..n {
            for (k_idx, kap_k) in kappa.iter().enumerate() {
                kappa_p.set_param(buckets * i + k_idx, kap_k.as_slice()[i])?;
            }
        }
        Ok(Self {
            n,
            m,
            currency,
            name: nm,
            term_structure,
            times,
            sigma: sigma_p,
            kappa: kappa_p,
        })
    }

    #[inline]
    fn time_index(&self, t: Time) -> usize {
        self.times.partition_point(|&ti| ti <= t)
    }

    #[inline]
    fn sigma_comp(&self, i: Size, j: Size, time_idx: usize) -> Real {
        let buckets = self.times.len() + 1;
        self.sigma.params().as_slice()[i * (self.n * buckets) + j * buckets + time_idx]
    }

    #[inline]
    fn kappa_comp(&self, i: Size, time_idx: usize) -> Real {
        let buckets = self.times.len() + 1;
        self.kappa.params().as_slice()[buckets * i + time_idx]
    }

    fn sigma_x_ind(&self, time_idx: usize) -> Matrix {
        let mut res = Matrix::zeros(self.m, self.n);
        for i in 0..self.m {
            for j in 0..self.n {
                res[(i, j)] = self.sigma_comp(i, j, time_idx);
            }
        }
        res
    }

    fn kappa_ind(&self, time_idx: usize) -> Array {
        let mut res = Array::new(self.n);
        for i in 0..self.n {
            res.as_mut_slice()[i] = self.kappa_comp(i, time_idx);
        }
        res
    }

    #[expect(clippy::too_many_arguments, reason = "ports QuantExt HwPiecewiseParametrization::y_part helper")]
    fn y_part(
        &self,
        a: Real,
        b: Real,
        t: Time,
        kappa: &Array,
        sigma: &Matrix,
        i: Size,
        j: Size,
    ) -> Real {
        let ks = kappa.as_slice();
        let kij = ks[i] + ks[j];
        let tmp = if kij.abs() < ZERO_CUTOFF {
            b - a
        } else {
            ((-kij * (t - b)).exp() - (-kij * (t - a)).exp()) / kij
        };
        let mut res = 0.0;
        for k in 0..self.m {
            res += sigma[(k, i)] * sigma[(k, j)] * tmp;
        }
        res
    }

    fn g_part(t: Time, a: Real, b: Real, kappa: Real) -> Real {
        if kappa.abs() < ZERO_CUTOFF {
            b - a
        } else {
            ((-kappa * (a - t)).exp() - (-kappa * (b - t)).exp()) / kappa
        }
    }
}

impl Parametrization for IrHwPiecewiseParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        2
    }

    fn parameter_times(&self, _i: Size) -> &[Real] {
        &self.times
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.sigma),
            1 => Some(&self.kappa),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.sigma),
            1 => Some(&mut self.kappa),
            _ => None,
        }
    }
}

impl IrHwParametrization for IrHwPiecewiseParametrization {
    fn n(&self) -> Size {
        self.n
    }

    fn m(&self) -> Size {
        self.m
    }

    fn sigma_x(&self, t: Time) -> Matrix {
        self.sigma_x_ind(self.time_index(t))
    }

    fn kappa(&self, t: Time) -> Array {
        self.kappa_ind(self.time_index(t))
    }

    fn y(&self, t: Time) -> Matrix {
        let mut y = Matrix::zeros(self.n, self.n);
        let k0 = self.time_index(t);
        for k in 0..k0 {
            let sig = self.sigma_x_ind(k);
            let kap = self.kappa_ind(k);
            let a = if k == 0 { 0.0 } else { self.times[k - 1] };
            let b = self.times[k];
            for i in 0..self.n {
                for j in 0..=i {
                    y[(i, j)] += self.y_part(a, b, t, &kap, &sig, i, j);
                }
            }
        }
        let sig = self.sigma_x_ind(k0);
        let kap = self.kappa_ind(k0);
        let a0 = if k0 == 0 { 0.0 } else { self.times[k0 - 1] };
        for i in 0..self.n {
            for j in 0..=i {
                y[(i, j)] += self.y_part(a0, t, t, &kap, &sig, i, j);
            }
        }
        for i in 0..self.n {
            for j in 0..i {
                y[(j, i)] = y[(i, j)];
            }
        }
        y
    }

    fn g(&self, t: Time, maturity: Time) -> Result<Array> {
        ql_require!(
            t <= maturity,
            "IrHwPiecewiseParametrization::g({t}, {maturity}) invalid, expected t <= T"
        );
        let mut g = Array::new(self.n);
        let k0 = self.time_index(t);
        let k1 = self.time_index(maturity);
        for k in k0..k1 {
            let kap = self.kappa_ind(k);
            let a = if k == k0 { t } else { self.times[k - 1] };
            let b = self.times[k];
            for i in 0..self.n {
                g.as_mut_slice()[i] += Self::g_part(t, a, b, kap.as_slice()[i]);
            }
        }
        let kap = self.kappa_ind(k1);
        let a1 = if k1 == k0 { t } else { self.times[k1 - 1] };
        for i in 0..self.n {
            g.as_mut_slice()[i] += Self::g_part(t, a1, maturity, kap.as_slice()[i]);
        }
        Ok(g)
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }

    fn clone_box(&self) -> Box<dyn IrHwParametrization> {
        Box::new(self.clone())
    }
}

#[derive(Debug, Clone, Default)]
struct HwStepCache {
    time_steps_drift: Size,
    time_steps_diff: Size,
    step_idx_drift: usize,
    step_idx_diff: usize,
    drift_y: Vec<Matrix>,
    diff_sigma: Vec<Matrix>,
}

/// Stochastic process for multi-factor Hull-White state variables (`QuantExt::IrHwStateProcess`).
pub struct IrHwStateProcess {
    parametrization: Box<dyn IrHwParametrization>,
    measure: IrMeasure,
    discretization: HwDiscretization,
    evaluate_bank_account: bool,
    cache: Mutex<HwStepCache>,
}

impl fmt::Debug for IrHwStateProcess {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("IrHwStateProcess")
            .field("n", &self.parametrization.n())
            .field("m", &self.parametrization.m())
            .field("measure", &self.measure)
            .field("discretization", &self.discretization)
            .field("evaluate_bank_account", &self.evaluate_bank_account)
            .finish_non_exhaustive()
    }
}

impl IrHwStateProcess {
    /// Creates a Hull-White state process.
    pub fn new(
        parametrization: Box<dyn IrHwParametrization>,
        measure: IrMeasure,
        discretization: HwDiscretization,
        evaluate_bank_account: bool,
    ) -> Self {
        Self {
            parametrization,
            measure,
            discretization,
            evaluate_bank_account,
            cache: Mutex::new(HwStepCache::default()),
        }
    }

    /// Resets per-step caches for `time_steps` simulation steps (`0` disables caching).
    pub fn reset_cache(&self, time_steps: Size) {
        let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        guard.time_steps_drift = time_steps;
        guard.time_steps_diff = time_steps;
        guard.step_idx_drift = 0;
        guard.step_idx_diff = 0;
        guard.drift_y.clear();
        guard.diff_sigma.clear();
    }

    fn cached_y(&self, t: Time) -> Matrix {
        let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.time_steps_drift > 0 && guard.drift_y.len() == guard.time_steps_drift {
            let idx = guard.step_idx_drift;
            guard.step_idx_drift = (idx + 1) % guard.time_steps_drift;
            return guard.drift_y[idx].clone();
        }
        let y = self.parametrization.y(t);
        if guard.time_steps_drift > 0 {
            guard.drift_y.push(y.clone());
        }
        y
    }

    fn cached_diffusion(&self, t: Time) -> Matrix {
        let mut guard = self.cache.lock().unwrap_or_else(PoisonError::into_inner);
        if guard.time_steps_diff > 0 && guard.diff_sigma.len() == guard.time_steps_diff {
            let idx = guard.step_idx_diff;
            guard.step_idx_diff = (idx + 1) % guard.time_steps_diff;
            return guard.diff_sigma[idx].clone();
        }
        let n = self.parametrization.n();
        let m = self.parametrization.m();
        let sz = self.size();
        let sig = self.parametrization.sigma_x(t);
        let mut res = Matrix::zeros(sz, m);
        for i in 0..n {
            for j in 0..m {
                res[(i, j)] = sig[(j, i)];
            }
        }
        if guard.time_steps_diff > 0 {
            guard.diff_sigma.push(res.clone());
        }
        res
    }
}

impl StochasticProcess for IrHwStateProcess {
    fn size(&self) -> Size {
        let n = self.parametrization.n();
        let n_aux = if self.evaluate_bank_account && self.measure == IrMeasure::Ba {
            n
        } else {
            0
        };
        n + n_aux
    }

    fn factors(&self) -> Size {
        self.parametrization.m()
    }

    fn initial_values(&self) -> Array {
        Array::new(self.size())
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }

    fn drift(&self, t: Time, s: &Array) -> Result<Array> {
        let n = self.parametrization.n();
        let y = self.cached_y(t);
        let kap = self.parametrization.kappa(t);
        let xs = s.as_slice();
        let include_ba = self.evaluate_bank_account && self.measure == IrMeasure::Ba;
        let out_len = if include_ba { 2 * n } else { n };
        let mut res = vec![0.0; out_len];
        for i in 0..n {
            let mut y_sum = 0.0;
            for j in 0..n {
                y_sum += y[(i, j)];
            }
            res[i] = y_sum - kap.as_slice()[i] * xs[i];
            if include_ba {
                res[n + i] = xs[i];
            }
        }
        Ok(Array::from_vec(res))
    }

    fn diffusion(&self, t: Time, _s: &Array) -> Result<Matrix> {
        Ok(self.cached_diffusion(t))
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        let mu = self.drift(t0, x0)?;
        let n = self.size();
        let mut out = x0.clone();
        for i in 0..n {
            out.as_mut_slice()[i] += mu.as_slice()[i] * dt;
        }
        Ok(out)
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut d = self.diffusion(t0, x0)?;
        let s = dt.sqrt();
        for i in 0..d.rows() {
            for j in 0..d.columns() {
                d[(i, j)] *= s;
            }
        }
        Ok(d)
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let sd = self.std_deviation(t0, x0, dt)?;
        let n = sd.rows();
        let m = sd.columns();
        let mut cov = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..=i {
                let mut sum = 0.0;
                for k in 0..m {
                    sum += sd[(i, k)] * sd[(j, k)];
                }
                cov[(i, j)] = sum;
                cov[(j, i)] = sum;
            }
        }
        Ok(cov)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(
            self.discretization == HwDiscretization::Euler,
            "IrHwStateProcess::evolve: only Euler discretization is supported"
        );
        let mu = self.drift(t0, x0)?;
        let diff = self.diffusion(t0, x0)?;
        let sdt = dt.sqrt();
        let n = self.size();
        let m = self.factors();
        let mut out = Vec::with_capacity(n);
        for i in 0..n {
            let mut sto = 0.0;
            for j in 0..m {
                sto += diff[(i, j)] * dw.as_slice()[j];
            }
            out.push(x0.as_slice()[i] + mu.as_slice()[i] * dt + sto * sdt);
        }
        Ok(Array::from_vec(out))
    }
}

/// Multi-factor Hull-White interest-rate model (`QuantExt::HwModel`).
#[derive(Debug)]
pub struct HwModel {
    parametrization: Box<dyn IrHwParametrization>,
    measure: IrMeasure,
    discretization: HwDiscretization,
    evaluate_bank_account: bool,
    process: Arc<IrHwStateProcess>,
}

impl Clone for HwModel {
    fn clone(&self) -> Self {
        Self::new(
            self.parametrization.clone_box(),
            self.measure,
            self.discretization,
            self.evaluate_bank_account,
        )
    }
}

impl HwModel {
    /// Creates a multi-factor Hull-White model.
    pub fn new(
        parametrization: Box<dyn IrHwParametrization>,
        measure: IrMeasure,
        discretization: HwDiscretization,
        evaluate_bank_account: bool,
    ) -> Self {
        let process = Arc::new(IrHwStateProcess::new(
            parametrization.clone_box(),
            measure,
            discretization,
            evaluate_bank_account,
        ));
        Self {
            parametrization,
            measure,
            discretization,
            evaluate_bank_account,
            process,
        }
    }

    /// Returns the underlying `IrHwParametrization`.
    pub fn parametrization(&self) -> &dyn IrHwParametrization {
        self.parametrization.as_ref()
    }

    /// Mutable access to the underlying `IrHwParametrization`.
    pub fn parametrization_mut(&mut self) -> &mut dyn IrHwParametrization {
        self.parametrization.as_mut()
    }

    /// Resets internal step caches in the state process.
    pub fn reset_cache(&self, time_steps: Size) {
        self.process.reset_cache(time_steps);
    }

    /// Returns the discretization scheme.
    pub fn discretization(&self) -> HwDiscretization {
        self.discretization
    }
}

impl IrModel for HwModel {
    fn measure(&self) -> IrMeasure {
        self.measure
    }

    fn parametrization_base(&self) -> &dyn Parametrization {
        self.parametrization.as_ref()
    }

    fn parametrization_base_mut(&mut self) -> &mut dyn Parametrization {
        self.parametrization.as_mut()
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        self.parametrization.term_structure()
    }

    fn n(&self) -> Size {
        self.parametrization.n()
    }

    fn m(&self) -> Size {
        self.parametrization.m()
    }

    fn n_aux(&self) -> Size {
        if self.evaluate_bank_account && self.measure == IrMeasure::Ba {
            self.parametrization.n()
        } else {
            0
        }
    }

    fn m_aux(&self) -> Size {
        0
    }

    fn state_process(&self) -> Option<Arc<dyn StochasticProcess>> {
        Some(self.process.clone())
    }

    fn discount_bond(
        &self,
        t: Time,
        maturity: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        if close_enough(t, maturity) {
            return Ok(1.0);
        }
        ql_require!(
            maturity >= t && t >= 0.0,
            "T ({maturity}) >= t ({t}) >= 0 required in HwModel::discount_bond"
        );
        let gt = self.parametrization.g(t, maturity)?;
        let yt = self.parametrization.y(t);
        let n = self.n();
        let mut dp = 0.0;
        let mut quad = 0.0;
        for i in 0..n {
            dp += gt.as_slice()[i] * x.as_slice()[i];
            for j in 0..n {
                quad += gt.as_slice()[i] * yt[(i, j)] * gt.as_slice()[j];
            }
        }
        let curve = discount_curve.unwrap_or_else(|| self.parametrization.term_structure().as_ref());
        let ratio = curve.discount_time(maturity, true)? / curve.discount_time(t, true)?;
        Ok(ratio * (-dp - 0.5 * quad).exp())
    }

    fn numeraire(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        ql_require!(
            self.measure == IrMeasure::Ba,
            "HwModel::numeraire supports Ba measure only"
        );
        let n = self.n();
        let aux_sum: Real = x.as_slice().iter().skip(n).sum();
        let curve = discount_curve.unwrap_or_else(|| self.parametrization.term_structure().as_ref());
        Ok(aux_sum.exp() / curve.discount_time(t, true)?)
    }

    fn short_rate(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        let n = self.n();
        let x_sum: Real = x.as_slice().iter().take(n).sum();
        let curve = discount_curve.unwrap_or_else(|| self.parametrization.term_structure().as_ref());
        let fwd = curve
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::Annual, true)?
            .rate();
        Ok(x_sum + fwd)
    }

    fn marginal_step(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        self.process.evolve(t0, x0, dt, dw)
    }

    fn update(&mut self) {
        self.parametrization.update();
        self.process = Arc::new(IrHwStateProcess::new(
            self.parametrization.clone_box(),
            self.measure,
            self.discretization,
            self.evaluate_bank_account,
        ));
    }

    fn clone_box(&self) -> Box<dyn IrModel> {
        Box::new(self.clone())
    }
}
