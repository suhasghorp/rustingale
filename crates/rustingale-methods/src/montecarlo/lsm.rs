//! Longstaff–Schwartz polynomial basis systems and backward-regression path pricer.
//!
//! Mirrors `ql/methods/montecarlo/lsmbasissystem.{hpp,cpp}` and
//! `ql/methods/montecarlo/longstaffschwartzpathpricer.hpp`.

use crate::montecarlo::path::{BasisFunction, EarlyExercisePathPricer, PathPricer};
use rustingale_core::{DiscountFactor, Real, Result, Size, ql_require};
use rustingale_math::Array;
use rustingale_math::integrals::{
    GaussChebyshev2ndPolynomial, GaussChebyshevPolynomial, GaussHermitePolynomial,
    GaussHyperbolicPolynomial, GaussLaguerrePolynomial, GaussLegendrePolynomial,
    GaussianOrthogonalPolynomial,
};
use rustingale_math::linear_least_squares::GeneralLinearLeastSquares;
use rustingale_time::TimeGrid;
use std::collections::BTreeSet;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};

/// Orthogonal/power polynomial family for Longstaff–Schwartz continuation regression
/// (`QuantLib::LsmBasisSystem::PolynomialType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum PolynomialType {
    /// Power monomials $1, x, x^2, \dots$
    Monomial,
    /// Weighted Gauss–Laguerre polynomials.
    Laguerre,
    /// Weighted Gauss–Hermite polynomials.
    Hermite,
    /// Weighted Gauss–Hyperbolic polynomials.
    Hyperbolic,
    /// Weighted Gauss–Legendre polynomials.
    Legendre,
    /// Weighted Gauss–Chebyshev polynomials (1st kind).
    Chebyshev,
    /// Weighted Gauss–Chebyshev polynomials (2nd kind).
    Chebyshev2nd,
}

fn next_order_tuples(v: &[Vec<Size>]) -> Vec<Vec<Size>> {
    let dim = v[0].len();
    let mut unique = BTreeSet::new();
    for i in 0..dim {
        for tuple in v {
            let mut x = tuple.clone();
            x[i] += 1;
            unique.insert(x);
        }
    }
    unique.into_iter().collect()
}

/// Factory for 1-D and multi-dimensional Longstaff–Schwartz regression basis systems
/// (`QuantLib::LsmBasisSystem`).
#[derive(Debug, Clone, Copy)]
pub struct LsmBasisSystem;

impl LsmBasisSystem {
    /// Generates 1-D basis functions up to degree `order`.
    pub fn path_basis_system(order: Size, poly_type: PolynomialType) -> Vec<BasisFunction<Real>> {
        let mut ret: Vec<BasisFunction<Real>> = Vec::with_capacity(order + 1);
        for i in 0..=order {
            let f: BasisFunction<Real> = match poly_type {
                PolynomialType::Monomial => Arc::new(move |&x: &Real| {
                    let mut p = 1.0;
                    for _ in 0..i {
                        p *= x;
                    }
                    p
                }),
                PolynomialType::Laguerre => {
                    let p = GaussLaguerrePolynomial::default();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
                PolynomialType::Hermite => {
                    let p = GaussHermitePolynomial::default();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
                PolynomialType::Hyperbolic => {
                    let p = GaussHyperbolicPolynomial::new();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
                PolynomialType::Legendre => {
                    let p = GaussLegendrePolynomial::new();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
                PolynomialType::Chebyshev => {
                    let p = GaussChebyshevPolynomial::new();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
                PolynomialType::Chebyshev2nd => {
                    let p = GaussChebyshev2ndPolynomial::new();
                    Arc::new(move |&x: &Real| p.weighted_value(i, x))
                }
            };
            ret.push(f);
        }
        ret
    }

    /// Generates tensor-product multivariate basis functions of total degree up to `order`
    /// across `dim` state variables.
    pub fn multi_path_basis_system(
        dim: Size,
        order: Size,
        poly_type: PolynomialType,
    ) -> Result<Vec<BasisFunction<Array>>> {
        ql_require!(dim > 0, "zero dimension in multiPathBasisSystem");
        let path_basis = Self::path_basis_system(order, poly_type);
        let mut ret: Vec<BasisFunction<Array>> = Vec::new();

        let make_multidim = |factors: Vec<BasisFunction<Real>>| -> BasisFunction<Array> {
            Arc::new(move |a: &Array| -> Real {
                let mut prod = factors[0](&a[0]);
                for (k, f) in factors.iter().enumerate().skip(1) {
                    prod *= f(&a[k]);
                }
                prod
            })
        };

        // 0-th order constant term
        ret.push(make_multidim(vec![path_basis[0].clone(); dim]));

        let mut tuples = vec![vec![0_usize; dim]];
        for _ in 1..=order {
            tuples = next_order_tuples(&tuples);
            for tuple in &tuples {
                let term: Vec<BasisFunction<Real>> =
                    tuple.iter().map(|&idx| path_basis[idx].clone()).collect();
                ret.push(make_multidim(term));
            }
        }
        Ok(ret)
    }
}

/// Longstaff–Schwartz Monte Carlo path pricer for American/Bermudan options
/// (`QuantLib::LongstaffSchwartzPathPricer`).
pub struct LongstaffSchwartzPathPricer<P, S> {
    path_pricer: Arc<dyn EarlyExercisePathPricer<P, S>>,
    step_discount_factors: Vec<DiscountFactor>,
    basis: Vec<BasisFunction<S>>,
    len: Size,
    state: RwLock<LsmState<P>>,
    exercised_count: AtomicU64,
    priced_count: AtomicU64,
}

struct LsmState<P> {
    calibration_phase: bool,
    paths: Vec<P>,
    coeff: Vec<Array>,
}

impl<P, S> std::fmt::Debug for LongstaffSchwartzPathPricer<P, S> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LongstaffSchwartzPathPricer")
            .field("len", &self.len)
            .field("basis_len", &self.basis.len())
            .finish_non_exhaustive()
    }
}

impl<P, S> LongstaffSchwartzPathPricer<P, S>
where
    P: Clone + Send + Sync,
    S: Send + Sync,
{
    /// Constructs a Longstaff–Schwartz pricer using step discount factors
    /// $DF(t_{i+1}) / DF(t_i)$ computed from `discount_at(t)`.
    pub fn new<F>(
        times: &TimeGrid,
        path_pricer: Arc<dyn EarlyExercisePathPricer<P, S>>,
        discount_at: F,
    ) -> Result<Self>
    where
        F: Fn(Real) -> DiscountFactor,
    {
        ql_require!(times.len() >= 2, "TimeGrid must have at least 2 points");
        let len = times.len();
        let mut step_dfs = Vec::with_capacity(len - 1);
        for i in 0..(len - 1) {
            let d_cur = discount_at(times[i]);
            let d_nxt = discount_at(times[i + 1]);
            ql_require!(d_cur > 0.0, "non-positive discount factor at step {i}");
            step_dfs.push(d_nxt / d_cur);
        }
        Self::from_step_discounts(step_dfs, path_pricer)
    }

    /// Constructs a Longstaff–Schwartz pricer directly from per-step discount factors
    /// `step_discount_factors` of length `times.size() - 1`.
    pub fn from_step_discounts(
        step_discount_factors: Vec<DiscountFactor>,
        path_pricer: Arc<dyn EarlyExercisePathPricer<P, S>>,
    ) -> Result<Self> {
        let len = step_discount_factors.len() + 1;
        ql_require!(len >= 2, "must supply at least 1 step discount factor");
        let basis = path_pricer.basis_system();
        let n_reg = len.saturating_sub(2);
        Ok(Self {
            path_pricer,
            step_discount_factors,
            basis,
            len,
            state: RwLock::new(LsmState {
                calibration_phase: true,
                paths: Vec::new(),
                coeff: vec![Array::new(0); n_reg],
            }),
            exercised_count: AtomicU64::new(0),
            priced_count: AtomicU64::new(0),
        })
    }

    /// Regresses continuation values backwards over collected calibration paths
    /// and switches the pricer into pricing mode.
    pub fn calibrate(&self) -> Result<()> {
        let mut guard = self.state.write().map_err(|_| {
            rustingale_core::QlError::InvalidOperation("LSM state lock poisoned".to_string())
        })?;
        self.exercised_count.store(0, Ordering::Relaxed);
        self.priced_count.store(0, Ordering::Relaxed);
        let n = guard.paths.len();
        ql_require!(n > 0, "no calibration paths collected");

        let mut prices = vec![0.0_f64; n];
        let mut exercise = vec![0.0_f64; n];
        for (i, path) in guard.paths.iter().enumerate() {
            prices[i] = self.path_pricer.exercise_value(path, self.len - 1);
        }

        let mut x: Vec<S> = Vec::with_capacity(n);
        let mut y: Vec<Real> = Vec::with_capacity(n);

        for i in (1..(self.len - 1)).rev() {
            x.clear();
            y.clear();
            let df = self.step_discount_factors[i];

            for (j, path) in guard.paths.iter().enumerate() {
                exercise[j] = self.path_pricer.exercise_value(path, i);
                if exercise[j] > 0.0 {
                    x.push(self.path_pricer.state(path, i));
                    y.push(df * prices[j]);
                }
            }

            let coeffs = if self.basis.len() <= x.len() {
                let basis_refs: Vec<&dyn Fn(&S) -> Real> = self
                    .basis
                    .iter()
                    .map(|b| b.as_ref() as &dyn Fn(&S) -> Real)
                    .collect();
                GeneralLinearLeastSquares::new(&x, &y, &basis_refs)?
                    .coefficients()
                    .clone()
            } else {
                Array::new(self.basis.len())
            };

            let mut k = 0;
            for j in 0..n {
                prices[j] *= df;
                if exercise[j] > 0.0 {
                    let mut cont = 0.0;
                    for (l, basis_l) in self.basis.iter().enumerate() {
                        cont += coeffs[l] * basis_l(&x[k]);
                    }
                    if cont < exercise[j] {
                        prices[j] = exercise[j];
                    }
                    k += 1;
                }
            }
            guard.coeff[i - 1] = coeffs;
        }

        guard.paths.clear();
        guard.paths.shrink_to_fit();
        guard.calibration_phase = false;
        Ok(())
    }

    /// Sample mean of optimal exercise probability recorded during pricing passes.
    pub fn exercise_probability(&self) -> Result<Real> {
        let total = self.priced_count.load(Ordering::Relaxed);
        ql_require!(total > 0, "empty sample set");
        let exercised = self.exercised_count.load(Ordering::Relaxed);
        Ok(exercised as Real / total as Real)
    }
}

impl<P, S> PathPricer<P> for LongstaffSchwartzPathPricer<P, S>
where
    P: Clone + Send + Sync,
    S: Send + Sync,
{
    fn price(&self, path: &P) -> Result<Real> {
        {
            let guard = self.state.read().map_err(|_| {
                rustingale_core::QlError::InvalidOperation("LSM state lock poisoned".to_string())
            })?;

            if !guard.calibration_phase {
                let mut price = self.path_pricer.exercise_value(path, self.len - 1);
                let mut exercised = price > 0.0;

                for i in (1..(self.len - 1)).rev() {
                    price *= self.step_discount_factors[i];
                    let ex = self.path_pricer.exercise_value(path, i);
                    if ex > 0.0 {
                        let reg_val = self.path_pricer.state(path, i);
                        let coeffs = &guard.coeff[i - 1];
                        let mut cont = 0.0;
                        for (l, basis_l) in self.basis.iter().enumerate() {
                            cont += coeffs[l] * basis_l(&reg_val);
                        }
                        if cont < ex {
                            price = ex;
                            exercised = true;
                        }
                    }
                }

                self.priced_count.fetch_add(1, Ordering::Relaxed);
                if exercised {
                    self.exercised_count.fetch_add(1, Ordering::Relaxed);
                }
                return Ok(price * self.step_discount_factors[0]);
            }
        }

        let mut guard = self.state.write().map_err(|_| {
            rustingale_core::QlError::InvalidOperation("LSM state lock poisoned".to_string())
        })?;
        if guard.calibration_phase {
            guard.paths.push(path.clone());
            return Ok(0.0);
        }
        drop(guard);
        self.price(path)
    }
}
