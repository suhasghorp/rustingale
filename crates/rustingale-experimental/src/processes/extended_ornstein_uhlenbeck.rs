//! Ornstein-Uhlenbeck process with a time-dependent level
//! (`ql/experimental/processes/extendedornsteinuhlenbeckprocess.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Time, Volatility, ql_require};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_methods::StochasticProcess1D;
use rustingale_models::processes::OrnsteinUhlenbeckProcess;

/// How the level is integrated over a time step
/// (`QuantLib::ExtendedOrnsteinUhlenbeckProcess::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ExtendedOrnsteinUhlenbeckDiscretization {
    /// Constant at its value in the middle of the step.
    #[default]
    MidPoint,
    /// Linear between the ends of the step.
    Trapezoidal,
    /// Integrated numerically.
    GaussLobatto {
        /// The absolute accuracy; C++'s default is 1e-4.
        accuracy: Real,
    },
}

/// Ornstein-Uhlenbeck process around a moving level,
/// `dx = a (b(t) - x) dt + σ dW`
/// (`QuantLib::ExtendedOrnsteinUhlenbeckProcess`).
#[derive(Clone)]
pub struct ExtendedOrnsteinUhlenbeckProcess {
    /// The process around zero.
    centered: OrnsteinUhlenbeckProcess,
    level: Arc<dyn Fn(Time) -> Real + Send + Sync>,
    discretization: ExtendedOrnsteinUhlenbeckDiscretization,
}

impl std::fmt::Debug for ExtendedOrnsteinUhlenbeckProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ExtendedOrnsteinUhlenbeckProcess")
            .field("speed", &self.speed())
            .field("volatility", &self.volatility())
            .field("x0", &self.centered.x0())
            .field("discretization", &self.discretization)
            .finish_non_exhaustive()
    }
}

impl ExtendedOrnsteinUhlenbeckProcess {
    /// Process starting at `x0` around `level`, integrated by the mid-point
    /// rule.
    ///
    /// # Errors
    /// Returns an error if `speed` or `volatility` is negative.
    pub fn new(
        speed: Real,
        volatility: Volatility,
        x0: Real,
        level: impl Fn(Time) -> Real + Send + Sync + 'static,
    ) -> Result<Self> {
        ql_require!(speed >= 0.0, "negative speed ({speed}) given");
        Ok(Self {
            centered: OrnsteinUhlenbeckProcess::new(speed, volatility, x0, 0.0)?,
            level: Arc::new(level),
            discretization: ExtendedOrnsteinUhlenbeckDiscretization::default(),
        })
    }

    /// Integrates the level by `discretization`.
    ///
    /// # Errors
    /// Returns an error if a Gauss-Lobatto accuracy is not positive.
    pub fn with_discretization(
        mut self,
        discretization: ExtendedOrnsteinUhlenbeckDiscretization,
    ) -> Result<Self> {
        if let ExtendedOrnsteinUhlenbeckDiscretization::GaussLobatto { accuracy } = discretization {
            ql_require!(accuracy > 0.0, "accuracy ({accuracy}) must be positive");
        }
        self.discretization = discretization;
        Ok(self)
    }

    /// The mean-reversion speed.
    #[must_use]
    pub const fn speed(&self) -> Real {
        self.centered.speed()
    }

    /// The volatility.
    #[must_use]
    pub const fn volatility(&self) -> Volatility {
        self.centered.volatility()
    }

    /// The level at `t`.
    #[must_use]
    pub fn level(&self, t: Time) -> Real {
        (self.level)(t)
    }
}

impl StochasticProcess1D for ExtendedOrnsteinUhlenbeckProcess {
    fn x0(&self) -> Real {
        self.centered.x0()
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.centered.drift(t, x) + self.speed() * self.level(t)
    }

    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.centered.diffusion(t, x)
    }

    /// NaN if the Gauss-Lobatto integration fails.
    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        let speed = self.speed();
        // 1 - exp(-a dt)
        let reversion = -(-speed * dt).exp_m1();
        let shift = match self.discretization {
            ExtendedOrnsteinUhlenbeckDiscretization::MidPoint => {
                self.level(t0 + 0.5 * dt) * reversion
            }
            ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal => {
                let (start, end) = (self.level(t0), self.level(t0 + dt));
                // C++ divides by zero without a step or mean reversion
                let mean_decay = if speed * dt == 0.0 {
                    1.0
                } else {
                    reversion / (speed * dt)
                };
                end - (1.0 - reversion) * start - (end - start) * mean_decay
            }
            ExtendedOrnsteinUhlenbeckDiscretization::GaussLobatto { accuracy } => {
                // the decay is under the integral, where C++'s growing
                // exponential of the time overflows
                let end = t0 + dt;
                let integral =
                    GaussLobattoIntegral::with_defaults(100_000, accuracy).and_then(|integral| {
                        integral.integrate(&|t| self.level(t) * (speed * (t - end)).exp(), t0, end)
                    });
                speed * integral.unwrap_or(Real::NAN)
            }
        };
        self.centered.expectation(t0, x0, dt) + shift
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.centered.std_deviation(t0, x0, dt)
    }

    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.centered.variance(t0, x0, dt)
    }
}
