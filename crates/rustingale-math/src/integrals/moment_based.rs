//! Moment-based Gaussian orthogonal polynomials matching
//! `ql/math/integrals/momentbasedgaussianpolynomial.hpp`.

use crate::integrals::gaussian_orthogonal_polynomial::GaussianOrthogonalPolynomial;
use rustingale_core::{Real, Size, close_enough};
use std::sync::Mutex;

/// Provider of raw moments $\mu_i = \int x^i w(x)\,dx$ and weight function $w(x)$
/// for [`MomentBasedGaussianPolynomial`].
pub trait MomentProvider: Send + Sync {
    /// Returns the $i$-th raw moment $\mu_i = \int x^i w(x)\,dx$.
    fn moment(&self, i: Size) -> Real;

    /// Evaluates the weight function $w(x)$.
    fn w(&self, x: Real) -> Real;

    /// Evaluates $\ln w(x)$ (defaults to `self.w(x).ln()`).
    fn log_w(&self, x: Real) -> Real {
        self.w(x).ln()
    }
}

#[derive(Debug, Clone)]
struct MomentCache {
    b: Vec<Real>,
    c: Vec<Real>,
    z: Vec<Vec<Real>>,
}

impl Default for MomentCache {
    fn default() -> Self {
        Self {
            b: Vec::new(),
            c: Vec::new(),
            z: vec![Vec::new()],
        }
    }
}

/// Gaussian orthogonal polynomial derived from the raw moments of a distribution
/// (`QuantLib::MomentBasedGaussianPolynomial`).
#[derive(Debug)]
pub struct MomentBasedGaussianPolynomial<P> {
    provider: P,
    cache: Mutex<MomentCache>,
}

impl<P: Clone> Clone for MomentBasedGaussianPolynomial<P> {
    fn clone(&self) -> Self {
        let cache = self
            .cache
            .lock()
            .map_or_else(|_| MomentCache::default(), |g| g.clone());
        Self {
            provider: self.provider.clone(),
            cache: Mutex::new(cache),
        }
    }
}

impl<P: MomentProvider> MomentBasedGaussianPolynomial<P> {
    /// Creates a new `MomentBasedGaussianPolynomial` from `provider`.
    pub fn new(provider: P) -> Self {
        Self {
            provider,
            cache: Mutex::new(MomentCache::default()),
        }
    }

    /// Returns a reference to the underlying [`MomentProvider`].
    pub const fn provider(&self) -> &P {
        &self.provider
    }

    /// Returns the $i$-th raw moment.
    pub fn moment(&self, i: Size) -> Real {
        self.provider.moment(i)
    }

    fn z_cached(&self, cache: &mut MomentCache, k: isize, i: usize) -> Real {
        if k == -1 {
            return 0.0;
        }
        let ku = k as usize;
        let cols = cache.z[0].len();
        if cols <= i {
            for row in &mut cache.z {
                row.resize(i + 1, Real::NAN);
            }
        }
        if cache.z.len() <= ku {
            let new_cols = cache.z[0].len();
            cache.z.resize(ku + 1, vec![Real::NAN; new_cols]);
        }

        if cache.z[ku][i].is_nan() {
            let val = if ku == 0 {
                self.provider.moment(i)
            } else {
                let a = self.alpha_cached(cache, ku - 1);
                let b = self.beta_cached(cache, ku - 1);
                self.z_cached(cache, k - 1, i + 1)
                    - a * self.z_cached(cache, k - 1, i)
                    - b * self.z_cached(cache, k - 2, i)
            };
            cache.z[ku][i] = val;
        }
        cache.z[ku][i]
    }

    fn alpha_cached(&self, cache: &mut MomentCache, u: Size) -> Real {
        if cache.b.len() <= u {
            cache.b.resize(u + 1, Real::NAN);
        }
        if cache.b[u].is_nan() {
            let val = if u == 0 {
                self.provider.moment(1)
            } else {
                let iu = u as isize;
                -self.z_cached(cache, iu - 1, u) / self.z_cached(cache, iu - 1, u - 1)
                    + self.z_cached(cache, iu, u + 1) / self.z_cached(cache, iu, u)
            };
            cache.b[u] = val;
        }
        cache.b[u]
    }

    fn beta_cached(&self, cache: &mut MomentCache, u: Size) -> Real {
        if u == 0 {
            return 1.0;
        }
        if cache.c.len() <= u {
            cache.c.resize(u + 1, Real::NAN);
        }
        if cache.c[u].is_nan() {
            let iu = u as isize;
            let val = self.z_cached(cache, iu, u) / self.z_cached(cache, iu - 1, u - 1);
            cache.c[u] = val;
        }
        cache.c[u]
    }
}

impl<P: MomentProvider> GaussianOrthogonalPolynomial for MomentBasedGaussianPolynomial<P> {
    fn mu_0(&self) -> Real {
        let m0 = self.provider.moment(0);
        assert!(close_enough(m0, 1.0), "zero moment must be one (got {m0})");
        m0
    }

    fn alpha(&self, i: Size) -> Real {
        let mut guard = self.cache.lock().expect("moment cache mutex poisoned");
        self.alpha_cached(&mut guard, i)
    }

    fn beta(&self, i: Size) -> Real {
        let mut guard = self.cache.lock().expect("moment cache mutex poisoned");
        self.beta_cached(&mut guard, i)
    }

    fn w(&self, x: Real) -> Real {
        self.provider.w(x)
    }

    fn log_w(&self, x: Real) -> Real {
        self.provider.log_w(x)
    }
}
