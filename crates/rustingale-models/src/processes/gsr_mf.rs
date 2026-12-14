//! GSR (Gaussian Short Rate) and Markov Functional state stochastic processes.
//!
//! Mirrors `ql/processes/gsrprocesscore.{hpp,cpp}`,
//! `ql/processes/gsrprocess.{hpp,cpp}`, and
//! `ql/processes/mfstateprocess.{hpp,cpp}`.

use crate::processes::short_rate::ForwardMeasureProcess1D;
use rustingale_core::{
    QL_EPSILON, QL_MIN_POSITIVE_REAL, QlError, Real, Result, Size, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_time::{Date, DayCounter};
use std::collections::HashMap;
use std::sync::Mutex;

#[inline]
fn f64_key(x: Real) -> u64 {
    if x == 0.0 {
        0.0_f64.to_bits()
    } else {
        x.to_bits()
    }
}

#[inline]
fn f64_pair_key(a: Real, b: Real) -> (u64, u64) {
    (f64_key(a), f64_key(b))
}

#[derive(Debug, Default, Clone)]
struct GsrCache {
    cache1: HashMap<(u64, u64), Real>,
    cache2a: HashMap<(u64, u64), Real>,
    cache2b: HashMap<(u64, u64), Real>,
    cache3: HashMap<(u64, u64), Real>,
    cache4: HashMap<u64, Real>,
    cache5: HashMap<(u64, u64), Real>,
}

impl GsrCache {
    fn clear(&mut self) {
        self.cache1.clear();
        self.cache2a.clear();
        self.cache2b.clear();
        self.cache3.clear();
        self.cache4.clear();
        self.cache5.clear();
    }
}

/// Core computation engine for the GSR process in the risk-neutral and $T$-forward
/// measures (`QuantLib::detail::GsrProcessCore`).
#[derive(Debug)]
pub struct GsrProcessCore {
    times: Array,
    vols: Array,
    reversions: Array,
    t_forward: Time,
    rev_zero: Vec<bool>,
    cache: Mutex<GsrCache>,
}

impl Clone for GsrProcessCore {
    fn clone(&self) -> Self {
        let cache_guard = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Self {
            times: self.times.clone(),
            vols: self.vols.clone(),
            reversions: self.reversions.clone(),
            t_forward: self.t_forward,
            rev_zero: self.rev_zero.clone(),
            cache: Mutex::new(cache_guard.clone()),
        }
    }
}

impl GsrProcessCore {
    /// Creates a `GsrProcessCore` with step `times`, piecewise `vols`, piecewise `reversions`
    /// (or length 1 for constant reversion), and forward measure horizon `t_forward`.
    pub fn new(times: Array, vols: Array, reversions: Array, t_forward: Time) -> Result<Self> {
        let rev_zero = vec![false; reversions.len()];
        let core = Self {
            times,
            vols,
            reversions,
            t_forward,
            rev_zero,
            cache: Mutex::new(GsrCache::default()),
        };
        core.check_times_vols_reversions()?;
        core.flush_cache();
        Ok(core)
    }

    /// Replaces the step times and validates invariants.
    pub fn set_times(&mut self, times: Array) -> Result<()> {
        self.times = times;
        self.check_times_vols_reversions()?;
        self.flush_cache();
        Ok(())
    }

    /// Replaces the piecewise volatilities and validates invariants.
    pub fn set_vols(&mut self, vols: Array) -> Result<()> {
        self.vols = vols;
        self.check_times_vols_reversions()?;
        self.flush_cache();
        Ok(())
    }

    /// Replaces the piecewise reversions and validates invariants.
    pub fn set_reversions(&mut self, reversions: Array) -> Result<()> {
        self.reversions = reversions;
        self.check_times_vols_reversions()?;
        self.flush_cache();
        Ok(())
    }

    /// Sets the forward-measure horizon $T$ and flushes caches.
    pub fn set_forward_measure_time(&mut self, t_forward: Time) {
        self.t_forward = t_forward;
        self.flush_cache();
    }

    fn check_times_vols_reversions(&self) -> Result<()> {
        ql_require!(
            !self.vols.is_empty() && self.times.len() == self.vols.len() - 1,
            "number of volatilities ({}) compared to number of times ({}) must be bigger by one",
            self.vols.len(),
            self.times.len()
        );
        ql_require!(
            (!self.reversions.is_empty() && self.times.len() == self.reversions.len() - 1)
                || self.reversions.len() == 1,
            "number of reversions ({}) compared to number of times ({}) must be bigger by one, or exactly 1 reversion must be given",
            self.reversions.len(),
            self.times.len()
        );
        for i in 0..self.times.len().saturating_sub(1) {
            ql_require!(
                self.times[i] < self.times[i + 1],
                "times must be increasing ({}@{i}, {}@{})",
                self.times[i],
                self.times[i + 1],
                i + 1
            );
        }
        Ok(())
    }

    /// Flushes all memoization caches and updates small-reversion flags.
    pub fn flush_cache(&self) {
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.clear();
    }

    fn refresh_rev_zero(&mut self) {
        self.rev_zero.resize(self.reversions.len(), false);
        for (flag, &rev) in self.rev_zero.iter_mut().zip(self.reversions.iter()) {
            *flag = rev.abs() < 1e-4;
        }
    }

    fn is_rev_zero(&self, index: Size) -> bool {
        let r = self.rev(index);
        r.abs() < 1e-4
    }

    fn lower_index(&self, t: Time) -> Size {
        self.times.as_slice().partition_point(|&x| x <= t)
    }

    fn upper_index(&self, t: Time) -> Size {
        if t < QL_MIN_POSITIVE_REAL {
            return 0;
        }
        self.times
            .as_slice()
            .partition_point(|&x| x <= t - QL_EPSILON)
            + 1
    }

    fn time2(&self, index: Size) -> Real {
        if index == 0 {
            0.0
        } else if index > self.times.len() {
            self.t_forward
        } else {
            self.times[index - 1]
        }
    }

    fn capped_time(&self, index: Size, cap: Option<Real>) -> Real {
        match cap {
            Some(c) => c.min(self.time2(index)),
            None => self.time2(index),
        }
    }

    fn floored_time(&self, index: Size, floor: Option<Real>) -> Real {
        match floor {
            Some(f) => f.max(self.time2(index)),
            None => self.time2(index),
        }
    }

    fn vol(&self, index: Size) -> Real {
        if index >= self.vols.len() {
            self.vols[self.vols.len() - 1]
        } else {
            self.vols[index]
        }
    }

    fn rev(&self, index: Size) -> Real {
        if index >= self.reversions.len() {
            self.reversions[self.reversions.len() - 1]
        } else {
            self.reversions[index]
        }
    }

    /// Returns the piecewise volatility $\sigma(t)$.
    pub fn sigma(&self, t: Time) -> Real {
        self.vol(self.lower_index(t))
    }

    /// Returns the piecewise mean reversion $\kappa(t)$.
    pub fn reversion(&self, t: Time) -> Real {
        self.rev(self.lower_index(t))
    }

    /// Conditional expectation, $x_0$-dependent part $A(w, t) x(w)$.
    pub fn expectation_x0dep_part(&self, w: Time, xw: Real, dt: Time) -> Real {
        let t = w + dt;
        let key = f64_pair_key(w, t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache1.get(&key) {
                return xw * val;
            }
        }
        let mut res2 = 1.0;
        let start = self.lower_index(w);
        let end = self.upper_index(t);
        for i in start..end {
            res2 *= (-self.rev(i)
                * (self.capped_time(i + 1, Some(t)) - self.floored_time(i, Some(w))))
            .exp();
        }
        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache1.insert(key, res2);
        res2 * xw
    }

    /// Conditional expectation, $x_0$-independent part in the risk-neutral measure.
    pub fn expectation_rn_part(&self, w: Time, dt: Time) -> Real {
        let t = w + dt;
        let key = f64_pair_key(w, t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache2a.get(&key) {
                return val;
            }
        }

        let mut res = 0.0;
        let start_k = self.lower_index(w);
        let end_k = self.upper_index(t);

        for k in start_k..end_k {
            // l < k
            for l in 0..k {
                let mut res2 = 1.0;
                // alpha_l
                res2 *= if self.is_rev_zero(l) {
                    self.vol(l) * self.vol(l) * (self.time2(l + 1) - self.time2(l))
                } else {
                    self.vol(l) * self.vol(l) / (2.0 * self.rev(l))
                        * (1.0 - (-2.0 * self.rev(l) * (self.time2(l + 1) - self.time2(l))).exp())
                };
                // zeta_i (i > k)
                for i in (k + 1)..end_k {
                    res2 *=
                        (-self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))).exp();
                }
                // beta_j (j < k)
                for j in (l + 1)..k {
                    res2 *= (-2.0 * self.rev(j) * (self.time2(j + 1) - self.time2(j))).exp();
                }
                // zeta_k beta_k
                let ft_k = self.floored_time(k, Some(w));
                let ct_k1 = self.capped_time(k + 1, Some(t));
                res2 *= if self.is_rev_zero(k) {
                    2.0 * self.time2(k) - ft_k - ct_k1 - 2.0 * (self.time2(k) - ct_k1)
                } else {
                    ((self.rev(k) * (2.0 * self.time2(k) - ft_k - ct_k1)).exp()
                        - (2.0 * self.rev(k) * (self.time2(k) - ct_k1)).exp())
                        / self.rev(k)
                };
                res += res2;
            }

            // l == k
            let mut res2 = 1.0;
            let ft_k = self.floored_time(k, Some(w));
            let ct_k1 = self.capped_time(k + 1, Some(t));
            res2 *= if self.is_rev_zero(k) {
                self.vol(k) * self.vol(k) / 4.0
                    * (4.0 * (ct_k1 - self.time2(k)).powi(2)
                        - ((ft_k - 2.0 * self.time2(k) + ct_k1).powi(2) + (ct_k1 - ft_k).powi(2)))
            } else {
                self.vol(k) * self.vol(k) / (2.0 * self.rev(k) * self.rev(k))
                    * ((-2.0 * self.rev(k) * (ct_k1 - self.time2(k))).exp() + 1.0
                        - ((-self.rev(k) * (ft_k - 2.0 * self.time2(k) + ct_k1)).exp()
                            + (-self.rev(k) * (ct_k1 - ft_k)).exp()))
            };
            for i in (k + 1)..end_k {
                res2 *= (-self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))).exp();
            }
            res += res2;
        }

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache2a.insert(key, res);
        res
    }

    /// Conditional expectation, drift adjustment for the $T$-forward measure.
    pub fn expectation_tf_part(&self, w: Time, dt: Time) -> Real {
        let t = w + dt;
        let key = f64_pair_key(w, t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache2b.get(&key) {
                return val;
            }
        }

        let mut res = 0.0;
        let start_k = self.lower_index(w);
        let end_k = self.upper_index(t);
        let end_t = self.upper_index(self.t_forward);

        for k in start_k..end_k {
            let mut res2 = 0.0;
            let ft_k = self.floored_time(k, Some(w));
            let ct_k1_t = self.capped_time(k + 1, Some(t));
            let ct_k1_big_t = self.capped_time(k + 1, Some(self.t_forward));

            // l > k
            for l in (k + 1)..end_t {
                let mut res3 = 1.0;
                // eta_l
                res3 *= if self.is_rev_zero(l) {
                    self.capped_time(l + 1, Some(self.t_forward)) - self.time2(l)
                } else {
                    (1.0 - (-self.rev(l)
                        * (self.capped_time(l + 1, Some(self.t_forward)) - self.time2(l)))
                    .exp())
                        / self.rev(l)
                };
                // zeta_i (i > k)
                for i in (k + 1)..end_k {
                    res3 *=
                        (-self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))).exp();
                }
                // gamma_j (j > k)
                for j in (k + 1)..l {
                    res3 *= (-self.rev(j) * (self.time2(j + 1) - self.time2(j))).exp();
                }
                // zeta_k gamma_k
                res3 *= if self.is_rev_zero(k) {
                    (ct_k1_t - self.time2(k + 1) - (2.0 * ft_k - ct_k1_t - self.time2(k + 1))) / 2.0
                } else {
                    ((self.rev(k) * (ct_k1_t - self.time2(k + 1))).exp()
                        - (self.rev(k) * (2.0 * ft_k - ct_k1_t - self.time2(k + 1))).exp())
                        / (2.0 * self.rev(k))
                };
                res2 += res3;
            }

            // l == k
            let mut res3 = if self.is_rev_zero(k) {
                (-(ct_k1_t - ct_k1_big_t).powi(2) - 2.0 * (ct_k1_t - ft_k).powi(2)
                    + (2.0 * ft_k - ct_k1_big_t - ct_k1_t).powi(2))
                    / 4.0
            } else {
                (2.0 - (self.rev(k) * (ct_k1_t - ct_k1_big_t)).exp()
                    - (2.0 * (-self.rev(k) * (ct_k1_t - ft_k)).exp()
                        - (self.rev(k) * (2.0 * ft_k - ct_k1_big_t - ct_k1_t)).exp()))
                    / (2.0 * self.rev(k) * self.rev(k))
            };
            for i in (k + 1)..end_k {
                res3 *= (-self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))).exp();
            }
            res2 += res3;
            res += -self.vol(k) * self.vol(k) * res2;
        }

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache2b.insert(key, res);
        res
    }

    /// Conditional variance $\operatorname{Var}(x_{w+dt} \mid x_w)$.
    pub fn variance(&self, w: Time, dt: Time) -> Real {
        let t = w + dt;
        let key = f64_pair_key(w, t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache3.get(&key) {
                return val;
            }
        }

        let mut res = 0.0;
        let start_k = self.lower_index(w);
        let end_k = self.upper_index(t);

        for k in start_k..end_k {
            let mut res2 = self.vol(k) * self.vol(k);
            let ft_k = self.floored_time(k, Some(w));
            let ct_k1 = self.capped_time(k + 1, Some(t));
            res2 *= if self.is_rev_zero(k) {
                -(ft_k - ct_k1)
            } else {
                (1.0 - (2.0 * self.rev(k) * (ft_k - ct_k1)).exp()) / (2.0 * self.rev(k))
            };
            for i in (k + 1)..end_k {
                res2 *=
                    (-2.0 * self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))).exp();
            }
            res += res2;
        }

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache3.insert(key, res);
        res
    }

    /// Auxiliary variance function $y(t)$.
    pub fn y(&self, t: Time) -> Real {
        let key = f64_key(t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache4.get(&key) {
                return val;
            }
        }

        let mut res = 0.0;
        let end = self.upper_index(t);
        for i in 0..end {
            let mut res2 = 1.0;
            for j in (i + 1)..end {
                res2 *=
                    (-2.0 * self.rev(j) * (self.capped_time(j + 1, Some(t)) - self.time2(j))).exp();
            }
            res2 *= if self.is_rev_zero(i) {
                self.vol(i) * self.vol(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i))
            } else {
                self.vol(i) * self.vol(i) / (2.0 * self.rev(i))
                    * (1.0
                        - (-2.0 * self.rev(i) * (self.capped_time(i + 1, Some(t)) - self.time2(i)))
                            .exp())
            };
            res += res2;
        }

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache4.insert(key, res);
        res
    }

    /// Discount-bond sensitivity function $G(t, w)$.
    pub fn g(&self, t: Time, w: Time) -> Real {
        let key = f64_pair_key(w, t);
        {
            let cache = self
                .cache
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if let Some(&val) = cache.cache5.get(&key) {
                return val;
            }
        }

        let mut res = 0.0;
        let start = self.lower_index(t);
        let end = self.upper_index(w);
        for i in start..end {
            let mut res2 = 1.0;
            for j in start..i {
                res2 *= (-self.rev(j) * (self.time2(j + 1) - self.floored_time(j, Some(t)))).exp();
            }
            res2 *= if self.is_rev_zero(i) {
                self.capped_time(i + 1, Some(w)) - self.floored_time(i, Some(t))
            } else {
                (1.0 - (-self.rev(i)
                    * (self.capped_time(i + 1, Some(w)) - self.floored_time(i, Some(t))))
                .exp())
                    / self.rev(i)
            };
            res += res2;
        }

        let mut cache = self
            .cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        cache.cache5.insert(key, res);
        res
    }
}

/// Gaussian Short Rate (GSR) stochastic process with piecewise-constant volatilities
/// and mean reversions in the $T$-forward measure (`QuantLib::GsrProcess`).
#[derive(Debug, Clone)]
pub struct GsrProcess {
    core: GsrProcessCore,
    forward_measure_time: Time,
    reference_date: Option<Date>,
    dc: Option<DayCounter>,
}

impl GsrProcess {
    /// Creates a `GsrProcess` in the `t_forward`-forward measure.
    pub fn new(
        times: Array,
        vols: Array,
        reversions: Array,
        t_forward: Time,
        reference_date: Option<Date>,
        dc: Option<DayCounter>,
    ) -> Result<Self> {
        let mut core = GsrProcessCore::new(times, vols, reversions, t_forward)?;
        core.refresh_rev_zero();
        core.flush_cache();
        Ok(Self {
            core,
            forward_measure_time: t_forward,
            reference_date,
            dc,
        })
    }

    /// Creates a `GsrProcess` with default `t_forward = 60.0` and no reference date / day counter.
    pub fn with_defaults(times: Array, vols: Array, reversions: Array) -> Result<Self> {
        Self::new(times, vols, reversions, 60.0, None, None)
    }

    /// Flushes internal memoization caches.
    pub fn flush_cache(&self) {
        self.core.flush_cache();
    }

    /// Replaces the step times and flushes caches.
    pub fn set_times(&mut self, times: Array) -> Result<()> {
        self.core.set_times(times)
    }

    /// Replaces the piecewise volatilities and flushes caches.
    pub fn set_vols(&mut self, vols: Array) -> Result<()> {
        self.core.set_vols(vols)
    }

    /// Replaces the piecewise reversions and flushes caches.
    pub fn set_reversions(&mut self, reversions: Array) -> Result<()> {
        self.core.set_reversions(reversions)?;
        self.core.refresh_rev_zero();
        Ok(())
    }

    fn check_t(&self, t: Time) -> Result<()> {
        ql_require!(
            t <= self.forward_measure_time && t >= 0.0,
            "t ({t}) must not be greater than forward measure time ({}) and non-negative",
            self.forward_measure_time
        );
        Ok(())
    }

    /// Piecewise volatility $\sigma(t)$.
    pub fn sigma(&self, t: Time) -> Real {
        self.core.sigma(t)
    }

    /// Piecewise mean reversion $\kappa(t)$.
    pub fn reversion(&self, t: Time) -> Real {
        self.core.reversion(t)
    }

    /// Auxiliary variance function $y(t)$ validated against `[0, T]`.
    pub fn y(&self, t: Time) -> Result<Real> {
        self.check_t(t)?;
        Ok(self.core.y(t))
    }

    /// Discount-bond sensitivity function $G(t, w)$ validated against `0 <= t <= w <= T`.
    pub fn g(&self, t: Time, w: Time, _x: Real) -> Result<Real> {
        ql_require!(
            w >= t,
            "G(t,w) should be called with w ({w}) not lesser than t ({t})"
        );
        ql_require!(
            t >= 0.0 && w <= self.forward_measure_time,
            "G(t,w) should be called with (t,w)=({t},{w}) in Range [0,{}]",
            self.forward_measure_time
        );
        Ok(self.core.g(t, w))
    }

    /// Fallible version of [`StochasticProcess1D::diffusion`].
    pub fn try_diffusion(&self, t: Time, _x: Real) -> Result<Real> {
        self.check_t(t)?;
        Ok(self.sigma(t))
    }

    /// Fallible version of [`StochasticProcess1D::expectation`].
    pub fn try_expectation(&self, w: Time, xw: Real, dt: Time) -> Result<Real> {
        self.check_t(w + dt)?;
        Ok(self.core.expectation_x0dep_part(w, xw, dt)
            + self.core.expectation_rn_part(w, dt)
            + self.core.expectation_tf_part(w, dt))
    }

    /// Fallible version of [`StochasticProcess1D::variance`].
    pub fn try_variance(&self, w: Time, _x: Real, dt: Time) -> Result<Real> {
        self.check_t(w + dt)?;
        Ok(self.core.variance(w, dt))
    }

    /// Fallible version of [`StochasticProcess1D::std_deviation`].
    pub fn try_std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        Ok(self.try_variance(t0, x0, dt)?.max(0.0).sqrt())
    }
}

impl ForwardMeasureProcess1D for GsrProcess {
    fn forward_measure_time(&self) -> Time {
        self.forward_measure_time
    }

    fn set_forward_measure_time(&mut self, t: Time) {
        self.forward_measure_time = t;
        self.core.set_forward_measure_time(t);
    }
}

impl StochasticProcess1D for GsrProcess {
    fn x0(&self) -> Real {
        0.0
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.core.y(t)
            - self.core.g(t, self.forward_measure_time) * self.sigma(t) * self.sigma(t)
            - self.reversion(t) * x
    }

    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.try_diffusion(t, x).unwrap_or(Real::NAN)
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.try_expectation(t0, x0, dt).unwrap_or(Real::NAN)
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.try_std_deviation(t0, x0, dt).unwrap_or(Real::NAN)
    }

    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.try_variance(t0, x0, dt).unwrap_or(Real::NAN)
    }

    fn time(&self, d: Date) -> Result<Time> {
        match (&self.reference_date, &self.dc) {
            (Some(ref_date), Some(dc)) => Ok(dc.year_fraction(*ref_date, d)),
            _ => Err(QlError::MissingData(
                "time cannot be computed without reference date and day counter".to_string(),
            )),
        }
    }
}

/// Markov functional state process (`QuantLib::MfStateProcess`).
///
/// Governed by $dx = \sigma(t) e^{at}\,dW(t)$.
#[derive(Debug, Clone, PartialEq)]
pub struct MfStateProcess {
    reversion: Real,
    reversion_zero: bool,
    times: Array,
    vols: Array,
}

impl MfStateProcess {
    /// Creates an `MfStateProcess` with mean `reversion`, step `times`, and piecewise `vols`.
    pub fn new(reversion: Real, times: Array, vols: Array) -> Result<Self> {
        let reversion_zero = reversion.abs() < QL_EPSILON;
        let process = Self {
            reversion,
            reversion_zero,
            times,
            vols,
        };
        process.check_times_vols()?;
        Ok(process)
    }

    /// Replaces the step times and validates invariants.
    pub fn set_times(&mut self, times: Array) -> Result<()> {
        self.times = times;
        self.check_times_vols()
    }

    /// Replaces the piecewise volatilities and validates invariants.
    pub fn set_vols(&mut self, vols: Array) -> Result<()> {
        self.vols = vols;
        self.check_times_vols()
    }

    fn check_times_vols(&self) -> Result<()> {
        ql_require!(
            !self.vols.is_empty() && self.times.len() == self.vols.len() - 1,
            "number of volatilities ({}) compared to number of times ({}) must be bigger by one",
            self.vols.len(),
            self.times.len()
        );
        for i in 0..self.times.len().saturating_sub(1) {
            ql_require!(
                self.times[i] < self.times[i + 1],
                "times must be increasing ({}@{i}, {}@{})",
                self.times[i],
                self.times[i + 1],
                i + 1
            );
        }
        for (i, &v) in self.vols.iter().enumerate() {
            ql_require!(v >= 0.0, "volatilities must be non negative ({v}@{i})");
        }
        Ok(())
    }

    /// Returns the mean reversion parameter.
    #[must_use]
    pub const fn reversion(&self) -> Real {
        self.reversion
    }

    /// Returns the step times.
    pub const fn times(&self) -> &Array {
        &self.times
    }

    /// Returns the piecewise volatilities.
    pub const fn vols(&self) -> &Array {
        &self.vols
    }
}

impl StochasticProcess1D for MfStateProcess {
    fn x0(&self) -> Real {
        0.0
    }

    fn drift(&self, _t: Time, _x: Real) -> Real {
        0.0
    }

    fn diffusion(&self, t: Time, _x: Real) -> Real {
        let i = self.times.as_slice().partition_point(|&x| x <= t);
        self.vols[i]
    }

    fn expectation(&self, _t0: Time, x0: Real, _dt: Time) -> Real {
        x0
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).max(0.0).sqrt()
    }

    fn variance(&self, t: Time, _x: Real, dt: Time) -> Real {
        if dt < QL_EPSILON {
            return 0.0;
        }
        if self.times.is_empty() {
            return if self.reversion_zero {
                dt
            } else {
                1.0 / (2.0 * self.reversion)
                    * ((2.0 * self.reversion * (t + dt)).exp() - (2.0 * self.reversion * t).exp())
            };
        }

        let i = self.times.as_slice().partition_point(|&x| x <= t);
        let j = self.times.as_slice().partition_point(|&x| x <= t + dt);

        let mut v = 0.0;
        for k in i..j {
            let t_prev = if k > 0 { self.times[k - 1] } else { 0.0 };
            let t_lo = t_prev.max(t);
            if self.reversion_zero {
                v += self.vols[k] * self.vols[k] * (self.times[k] - t_lo);
            } else {
                v += 1.0 / (2.0 * self.reversion)
                    * self.vols[k]
                    * self.vols[k]
                    * ((2.0 * self.reversion * self.times[k]).exp()
                        - (2.0 * self.reversion * t_lo).exp());
            }
        }

        let t_prev_j = if j > 0 { self.times[j - 1] } else { 0.0 };
        let t_lo_j = t_prev_j.max(t);
        if self.reversion_zero {
            v += self.vols[j] * self.vols[j] * (t + dt - t_lo_j);
        } else {
            v += 1.0 / (2.0 * self.reversion)
                * self.vols[j]
                * self.vols[j]
                * ((2.0 * self.reversion * (t + dt)).exp() - (2.0 * self.reversion * t_lo_j).exp());
        }

        v
    }
}
