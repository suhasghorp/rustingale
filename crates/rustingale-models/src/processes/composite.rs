//! Composite stochastic processes: arrays of 1-D processes and joint multi-model processes.
//!
//! Mirrors `ql/processes/stochasticprocessarray.{hpp,cpp}` and
//! `ql/processes/jointstochasticprocess.{hpp,cpp}`.

use rustingale_core::{DiscountFactor, QL_EPSILON, QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::matrix_utilities::{SalvagingAlgorithm, Svd, pseudo_sqrt, rank_reduced_sqrt};
use rustingale_math::{Array, Matrix};
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_time::Date;
use std::collections::HashMap;
use std::sync::{Arc, RwLock};

#[inline]
fn f64_key(x: Real) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

/// Array of correlated 1-D stochastic processes (`QuantLib::StochasticProcessArray`).
#[derive(Clone)]
pub struct StochasticProcessArray {
    processes: Vec<Arc<dyn StochasticProcess1D>>,
    sqrt_correlation: Matrix,
}

impl std::fmt::Debug for StochasticProcessArray {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StochasticProcessArray")
            .field("size", &self.processes.len())
            .field("sqrt_correlation", &self.sqrt_correlation)
            .finish_non_exhaustive()
    }
}

impl StochasticProcessArray {
    /// Creates a `StochasticProcessArray` from `processes` and their `correlation` matrix.
    pub fn new(processes: Vec<Arc<dyn StochasticProcess1D>>, correlation: &Matrix) -> Result<Self> {
        ql_require!(!processes.is_empty(), "no processes given");
        ql_require!(
            correlation.rows() == processes.len() && correlation.columns() == processes.len(),
            "mismatch between number of processes ({}) and size of correlation matrix ({}x{})",
            processes.len(),
            correlation.rows(),
            correlation.columns()
        );
        let sqrt_correlation = pseudo_sqrt(correlation, SalvagingAlgorithm::Spectral)?;
        Ok(Self {
            processes,
            sqrt_correlation,
        })
    }

    /// Returns the `i`-th constituent 1-D process, if in bounds.
    pub fn process(&self, i: Size) -> Option<&Arc<dyn StochasticProcess1D>> {
        self.processes.get(i)
    }

    /// Returns the slice of constituent 1-D processes.
    pub fn processes(&self) -> &[Arc<dyn StochasticProcess1D>] {
        &self.processes
    }

    /// Returns the salvaged correlation matrix $\sqrt{C} \sqrt{C}^T$.
    pub fn correlation(&self) -> Matrix {
        &self.sqrt_correlation * self.sqrt_correlation.transpose()
    }
}

impl StochasticProcess for StochasticProcessArray {
    fn size(&self) -> Size {
        self.processes.len()
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(self.processes.iter().map(|p| p.x0()).collect())
    }

    fn initial_values_into(&self, out: &mut [Real]) {
        assert_eq!(
            out.len(),
            self.processes.len(),
            "output length {} does not match process size {}",
            out.len(),
            self.processes.len()
        );
        for (dst, p) in out.iter_mut().zip(&self.processes) {
            *dst = p.x0();
        }
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(
            x.len() == self.processes.len(),
            "state length {} does not match process size {}",
            x.len(),
            self.processes.len()
        );
        Ok(Array::from_vec(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.drift(t, x[i]))
                .collect(),
        ))
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(
            x.len() == self.processes.len(),
            "state length {} does not match process size {}",
            x.len(),
            self.processes.len()
        );
        let mut tmp = self.sqrt_correlation.clone();
        let cols = tmp.columns();
        for (i, p) in self.processes.iter().enumerate() {
            let sigma = p.diffusion(t, x[i]);
            for j in 0..cols {
                tmp[(i, j)] *= sigma;
            }
        }
        Ok(tmp)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        ql_require!(
            x0.len() == self.processes.len(),
            "state length {} does not match process size {}",
            x0.len(),
            self.processes.len()
        );
        Ok(Array::from_vec(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.expectation(t0, x0[i], dt))
                .collect(),
        ))
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        ql_require!(
            x0.len() == self.processes.len(),
            "state length {} does not match process size {}",
            x0.len(),
            self.processes.len()
        );
        let mut tmp = self.sqrt_correlation.clone();
        let cols = tmp.columns();
        for (i, p) in self.processes.iter().enumerate() {
            let sigma = p.std_deviation(t0, x0[i], dt);
            for j in 0..cols {
                tmp[(i, j)] *= sigma;
            }
        }
        Ok(tmp)
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let tmp = self.std_deviation(t0, x0, dt)?;
        Ok(&tmp * tmp.transpose())
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let mut out = vec![0.0; self.processes.len()];
        self.evolve_into(t0, x0.as_slice(), dt, dw.as_slice(), &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn evolve_into(
        &self,
        t0: Time,
        x0: &[Real],
        dt: Time,
        dw: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        let n = self.processes.len();
        ql_require!(
            x0.len() == n,
            "state length {} does not match process size {n}",
            x0.len(),
        );
        ql_require!(
            out.len() == n,
            "output length {} does not match process size {n}",
            out.len(),
        );
        let cols = self.sqrt_correlation.columns();
        ql_require!(
            dw.len() == cols,
            "dw length {} does not match factor count {cols}",
            dw.len(),
        );
        for (i, p) in self.processes.iter().enumerate() {
            let mut dz = 0.0;
            for (k, &dw_k) in dw.iter().enumerate() {
                dz += self.sqrt_correlation[(i, k)] * dw_k;
            }
            out[i] = p.evolve(t0, x0[i], dt, dz);
        }
        Ok(())
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == self.processes.len() && dx.len() == self.processes.len(),
            "apply length mismatch for StochasticProcessArray"
        );
        Ok(Array::from_vec(
            self.processes
                .iter()
                .enumerate()
                .map(|(i, p)| p.apply(x0[i], dx[i]))
                .collect(),
        ))
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.processes[0].time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

/// Model-specific hooks for [`JointStochasticProcess`] (replacing QuantLib C++'s
/// pure-virtual methods on `JointStochasticProcess`).
pub trait JointStochasticModel: Send + Sync {
    /// Hook invoked before evolving each constituent process.
    fn pre_evolve(&self, _t0: Time, _x0: &Array, _dt: Time, _dw: &Array) -> Result<()> {
        Ok(())
    }

    /// Hook invoked after evolving all constituent processes; returns the adjusted state.
    fn post_evolve(
        &self,
        _t0: Time,
        _x0: &Array,
        _dt: Time,
        _dw: &Array,
        y0: &Array,
    ) -> Result<Array> {
        Ok(y0.clone())
    }

    /// Evaluates the stochastic numeraire $N(t, \mathbf{x})$.
    fn numeraire(&self, t: Time, x: &Array) -> Result<DiscountFactor>;

    /// Returns `true` if the cross-model correlation depends on the state $\mathbf{x}_0$.
    fn correlation_is_state_dependent(&self) -> bool;

    /// Returns the cross-model correlation matrix (zero on intra-model blocks).
    fn cross_model_correlation(&self, t0: Time, x0: &Array) -> Result<Matrix>;
}

type CorrelationCache = Arc<RwLock<HashMap<(u64, u64), Arc<Matrix>>>>;

/// Multi-model composite stochastic process for hybrid products
/// (`QuantLib::JointStochasticProcess`).
#[derive(Clone)]
pub struct JointStochasticProcess {
    constituents: Vec<Arc<dyn StochasticProcess>>,
    model: Arc<dyn JointStochasticModel>,
    size: Size,
    factors: Size,
    model_factors: Size,
    vsize: Vec<Size>,
    vfactors: Vec<Size>,
    correlation_cache: CorrelationCache,
}

impl std::fmt::Debug for JointStochasticProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JointStochasticProcess")
            .field("n_constituents", &self.constituents.len())
            .field("size", &self.size)
            .field("factors", &self.factors)
            .field("model_factors", &self.model_factors)
            .finish_non_exhaustive()
    }
}

impl JointStochasticProcess {
    /// Creates a `JointStochasticProcess` over `constituents` and cross-model `model`.
    ///
    /// When `factors` is `None`, uses the sum of constituent factor counts; otherwise validates
    /// `factors <= size`.
    pub fn new(
        constituents: Vec<Arc<dyn StochasticProcess>>,
        model: Arc<dyn JointStochasticModel>,
        factors: Option<Size>,
    ) -> Result<Self> {
        let mut size = 0;
        let mut model_factors = 0;
        let mut vsize = Vec::with_capacity(constituents.len() + 1);
        let mut vfactors = Vec::with_capacity(constituents.len() + 1);

        for proc_item in &constituents {
            vsize.push(size);
            size += proc_item.size();
            vfactors.push(model_factors);
            model_factors += proc_item.factors();
        }
        vsize.push(size);
        vfactors.push(model_factors);

        let resolved_factors = match factors {
            Some(f) => {
                ql_require!(f <= size, "too many factors given ({f} > {size})");
                f
            }
            None => model_factors,
        };

        Ok(Self {
            constituents,
            model,
            size,
            factors: resolved_factors,
            model_factors,
            vsize,
            vfactors,
            correlation_cache: Arc::new(RwLock::new(HashMap::new())),
        })
    }

    /// Returns the constituent stochastic processes.
    pub fn constituents(&self) -> &[Arc<dyn StochasticProcess>] {
        &self.constituents
    }

    /// Returns the cross-model hooks implementation.
    pub fn model(&self) -> &Arc<dyn JointStochasticModel> {
        &self.model
    }

    /// Evaluates the numeraire via the underlying [`JointStochasticModel`].
    pub fn numeraire(&self, t: Time, x: &Array) -> Result<DiscountFactor> {
        self.model.numeraire(t, x)
    }

    /// Returns whether cross-model correlation depends on state.
    pub fn correlation_is_state_dependent(&self) -> bool {
        self.model.correlation_is_state_dependent()
    }

    /// Returns the cross-model correlation matrix at `(t0, x0)`.
    pub fn cross_model_correlation(&self, t0: Time, x0: &Array) -> Result<Matrix> {
        self.model.cross_model_correlation(t0, x0)
    }

    /// Extracts the sub-vector of `x` belonging to constituent `i`.
    pub fn slice(&self, x: &Array, i: Size) -> Result<Array> {
        ql_require!(
            i < self.constituents.len(),
            "constituent index {i} out of bounds ({})",
            self.constituents.len()
        );
        let start = self.vsize[i];
        let end = self.vsize[i + 1];
        ql_require!(
            x.len() >= end,
            "state length {} too small for constituent {i} slice [{start}..{end}]",
            x.len()
        );
        Ok(Array::from_slice(&x.as_slice()[start..end]))
    }

    /// Clears the cached correlation-transformation matrices.
    pub fn flush_cache(&self) {
        if let Ok(mut cache) = self.correlation_cache.write() {
            cache.clear();
        }
    }

    fn compute_correlation_transform(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut cov = self.covariance(t0, x0, dt)?;
        let sqrt_diag: Vec<Real> = cov.diagonal().iter().map(|&d| d.max(0.0).sqrt()).collect();
        for i in 0..cov.rows() {
            for j in i..cov.columns() {
                let div = sqrt_diag[i] * sqrt_diag[j];
                let val = if div > 0.0 { cov[(i, j)] / div } else { 0.0 };
                cov[(i, j)] = val;
                cov[(j, i)] = val;
            }
        }

        let mut diff = Matrix::zeros(self.size, self.model_factors);
        for (j, proc_item) in self.constituents.iter().enumerate() {
            let vs = self.vsize[j];
            let vf = self.vfactors[j];
            let mut std_dev = proc_item.std_deviation(t0, &self.slice(x0, j)?, dt)?;
            let nrows = std_dev.rows();
            let ncols = std_dev.columns();

            for i in 0..nrows {
                let mut norm_sq = 0.0;
                for c in 0..ncols {
                    norm_sq += std_dev[(i, c)] * std_dev[(i, c)];
                }
                let vol = norm_sq.sqrt();
                if vol > 0.0 {
                    for c in 0..ncols {
                        std_dev[(i, c)] /= vol;
                    }
                } else {
                    for c in 0..ncols {
                        std_dev[(i, c)] = 100.0 * (i as Real) * QL_EPSILON;
                    }
                }
            }

            let svd = Svd::new(&std_dev);
            let s = svd.singular_values();
            let mut w = Matrix::zeros(s.len(), s.len());
            let tol = QL_EPSILON.sqrt();
            for (i, &si) in s.iter().enumerate() {
                if si.abs() > tol {
                    w[(i, i)] = 1.0 / si;
                }
            }
            let inv = (svd.u() * &w) * svd.v().transpose();
            for i in 0..inv.rows() {
                for c in 0..inv.columns() {
                    diff[(i + vs, vf + c)] = inv[(i, c)];
                }
            }
        }

        let mut rs = rank_reduced_sqrt(&cov, self.factors, 1.0, SalvagingAlgorithm::Spectral)?;
        if rs.columns() < self.factors {
            let mut tmp = Matrix::zeros(cov.rows(), self.factors);
            for r in 0..rs.rows() {
                for c in 0..rs.columns() {
                    tmp[(r, c)] = rs[(r, c)];
                }
            }
            rs = tmp;
        }

        Ok(diff.transpose() * &rs)
    }
}

impl StochasticProcess for JointStochasticProcess {
    fn size(&self) -> Size {
        self.size
    }

    fn factors(&self) -> Size {
        self.factors
    }

    fn initial_values(&self) -> Array {
        let mut ret_val = Array::new(self.size);
        for (i, proc_item) in self.constituents.iter().enumerate() {
            let p_init = proc_item.initial_values();
            let vs = self.vsize[i];
            ret_val.as_mut_slice()[vs..vs + p_init.len()].copy_from_slice(p_init.as_slice());
        }
        ret_val
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        let mut ret_val = Array::new(self.size);
        for (i, proc_item) in self.constituents.iter().enumerate() {
            let p_drift = proc_item.drift(t, &self.slice(x, i)?)?;
            let vs = self.vsize[i];
            ret_val.as_mut_slice()[vs..vs + p_drift.len()].copy_from_slice(p_drift.as_slice());
        }
        Ok(ret_val)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        let mut ret_val = Array::new(self.size);
        for (i, proc_item) in self.constituents.iter().enumerate() {
            let p_exp = proc_item.expectation(t0, &self.slice(x0, i)?, dt)?;
            let vs = self.vsize[i];
            ret_val.as_mut_slice()[vs..vs + p_exp.len()].copy_from_slice(p_exp.as_slice());
        }
        Ok(ret_val)
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        let dt = 0.001;
        let cov = &self.covariance(t, x, dt)? * (1.0 / dt);
        pseudo_sqrt(&cov, SalvagingAlgorithm::Spectral)
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut ret_val = Matrix::zeros(self.size, self.size);
        for (j, proc_item) in self.constituents.iter().enumerate() {
            let vs = self.vsize[j];
            let p_cov = proc_item.covariance(t0, &self.slice(x0, j)?, dt)?;
            for r in 0..p_cov.rows() {
                for c in 0..p_cov.columns() {
                    ret_val[(vs + r, vs + c)] = p_cov[(r, c)];
                }
            }
        }

        let volatility: Vec<Real> = ret_val
            .diagonal()
            .iter()
            .map(|&d| d.max(0.0).sqrt())
            .collect();
        let mut cross_model_covar = self.model.cross_model_correlation(t0, x0)?;
        ql_require!(
            cross_model_covar.rows() == self.size && cross_model_covar.columns() == self.size,
            "crossModelCorrelation dimensions {}x{} do not match size {}",
            cross_model_covar.rows(),
            cross_model_covar.columns(),
            self.size
        );
        for i in 0..self.size {
            for j in 0..self.size {
                cross_model_covar[(i, j)] *= volatility[i] * volatility[j];
            }
        }

        Ok(ret_val + cross_model_covar)
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let cov = self.covariance(t0, x0, dt)?;
        pseudo_sqrt(&cov, SalvagingAlgorithm::Spectral)
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        let mut ret_val = Array::new(self.size);
        for (i, proc_item) in self.constituents.iter().enumerate() {
            let p_apply = proc_item.apply(&self.slice(x0, i)?, &self.slice(dx, i)?)?;
            let vs = self.vsize[i];
            ret_val.as_mut_slice()[vs..vs + p_apply.len()].copy_from_slice(p_apply.as_slice());
        }
        Ok(ret_val)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(
            dw.len() == self.factors,
            "dw length {} does not match factors {}",
            dw.len(),
            self.factors
        );
        let key = (f64_key(t0), f64_key(dt));
        let state_dep = self.model.correlation_is_state_dependent();

        let cached_m: Option<Arc<Matrix>> = if state_dep {
            None
        } else {
            let cache = self
                .correlation_cache
                .read()
                .map_err(|_| QlError::InvalidOperation("correlation cache lock poisoned".into()))?;
            cache.get(&key).map(Arc::clone)
        };

        let dv = if let Some(m) = cached_m {
            m.as_ref() * dw
        } else {
            let m = Arc::new(self.compute_correlation_transform(t0, x0, dt)?);
            if !state_dep {
                let mut cache = self.correlation_cache.write().map_err(|_| {
                    QlError::InvalidOperation("correlation cache lock poisoned".into())
                })?;
                cache.insert(key, Arc::clone(&m));
            }
            m.as_ref() * dw
        };

        self.model.pre_evolve(t0, x0, dt, &dv)?;

        let mut ret_val = Array::new(self.size);
        for (i, proc_item) in self.constituents.iter().enumerate() {
            let vf = self.vfactors[i];
            let nf = proc_item.factors();
            let dz = Array::from_slice(&dv.as_slice()[vf..vf + nf]);
            let x = self.slice(x0, i)?;
            let r = proc_item.evolve(t0, &x, dt, &dz)?;
            let vs = self.vsize[i];
            ret_val.as_mut_slice()[vs..vs + r.len()].copy_from_slice(r.as_slice());
        }

        self.model.post_evolve(t0, x0, dt, &dv, &ret_val)
    }

    fn time(&self, date: Date) -> Result<Time> {
        ql_require!(!self.constituents.is_empty(), "process list is empty");
        self.constituents[0].time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
