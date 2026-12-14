//! The variance-gamma process
//! (`ql/experimental/variancegamma/variancegammaprocess.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Quote, Real, Result, ql_require};
use rustingale_termstructures::YieldTermStructure;

/// A Brownian motion with drift run on a random, gamma-distributed clock
/// (`QuantLib::VarianceGammaProcess`).
///
/// With $b(t) = \theta t + \sigma W(t)$ and $T(t)$ a gamma process of mean
/// rate 1 and variance rate $\nu$, the log-return of the underlying is
/// $b(T(t))$ plus the drift that makes its forward the one of the curves.
///
/// C++ makes it a `StochasticProcess1D` whose drift and diffusion always
/// throw; here it is only the market and the parameters. C++ does not check
/// the parameters, and gives NaN prices if the underlying has no finite mean.
#[derive(Clone)]
pub struct VarianceGammaProcess {
    s0: Arc<dyn Quote>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    risk_free_rate: Arc<dyn YieldTermStructure>,
    sigma: Real,
    nu: Real,
    theta: Real,
}

impl std::fmt::Debug for VarianceGammaProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VarianceGammaProcess")
            .field("s0", &self.s0.value().ok())
            .field("sigma", &self.sigma)
            .field("nu", &self.nu)
            .field("theta", &self.theta)
            .finish_non_exhaustive()
    }
}

impl VarianceGammaProcess {
    /// Process with volatility `sigma` and drift `theta` of the Brownian
    /// motion, and variance rate `nu` of the clock.
    ///
    /// # Errors
    /// Returns an error if `sigma` or `nu` is not positive and finite, or if
    /// the mean of the underlying is infinite, that is unless
    /// $\theta\nu + \sigma^2\nu/2 < 1$.
    pub fn new(
        s0: Arc<dyn Quote>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        risk_free_rate: Arc<dyn YieldTermStructure>,
        sigma: Real,
        nu: Real,
        theta: Real,
    ) -> Result<Self> {
        ql_require!(
            sigma > 0.0 && sigma.is_finite(),
            "sigma ({sigma}) must be positive"
        );
        ql_require!(nu > 0.0 && nu.is_finite(), "nu ({nu}) must be positive");
        let process = Self {
            s0,
            dividend_yield,
            risk_free_rate,
            sigma,
            nu,
            theta,
        };
        ql_require!(
            process.moment_base(1.0) > 0.0,
            "the mean of the underlying is infinite with sigma {sigma}, nu {nu} and theta {theta}"
        );
        Ok(process)
    }

    /// The spot.
    pub const fn s0(&self) -> &Arc<dyn Quote> {
        &self.s0
    }

    /// The dividend yield curve.
    pub const fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.dividend_yield
    }

    /// The risk-free curve.
    pub const fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.risk_free_rate
    }

    /// The volatility of the Brownian motion.
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// The variance rate of the gamma clock.
    pub const fn nu(&self) -> Real {
        self.nu
    }

    /// The drift of the Brownian motion.
    pub const fn theta(&self) -> Real {
        self.theta
    }

    /// $1 - p\theta\nu - p^2\sigma^2\nu/2$; the `p`-th moment of the
    /// underlying, $p > 0$, is finite if and only if it is positive.
    pub(super) fn moment_base(&self, p: Real) -> Real {
        1.0 - p * self.nu * (self.theta + 0.5 * p * self.sigma * self.sigma)
    }

    /// The drift per year of the log-return that makes the process a
    /// martingale.
    pub(super) fn martingale_drift(&self) -> Real {
        self.moment_base(1.0).ln() / self.nu
    }
}
