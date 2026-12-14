//! Ornstein-Uhlenbeck process with time-dependent parameters
//! (`ql/experimental/shortrate/generalizedornsteinuhlenbeckprocess.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QL_EPSILON, Real, Time, Volatility};
use rustingale_methods::stochastic_process::StochasticProcess1D;

/// A parameter that depends on time.
pub type TimeFunction = Arc<dyn Fn(Time) -> Real + Send + Sync>;

/// Process `dx = a(t) (level - x) dt + sigma(t) dW`
/// (`QuantLib::GeneralizedOrnsteinUhlenbeckProcess`).
///
/// Over a step, the parameters are those at its start. C++ refuses negative
/// initial values and levels, which the process can take, and treats the
/// variance of negative speeds as that of a zero one.
#[derive(Clone)]
pub struct GeneralizedOrnsteinUhlenbeckProcess {
    x0: Real,
    level: Real,
    speed: TimeFunction,
    volatility: TimeFunction,
}

impl std::fmt::Debug for GeneralizedOrnsteinUhlenbeckProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneralizedOrnsteinUhlenbeckProcess")
            .field("x0", &self.x0)
            .field("level", &self.level)
            .finish_non_exhaustive()
    }
}

impl GeneralizedOrnsteinUhlenbeckProcess {
    /// Process from `x0` that reverts to `level`.
    pub const fn new(speed: TimeFunction, volatility: TimeFunction, x0: Real, level: Real) -> Self {
        Self {
            x0,
            level,
            speed,
            volatility,
        }
    }

    /// The speed of reversion at time `t`.
    pub fn speed(&self, t: Time) -> Real {
        (self.speed)(t)
    }

    /// The volatility at time `t`.
    pub fn volatility(&self, t: Time) -> Volatility {
        (self.volatility)(t)
    }

    /// The level the process reverts to.
    pub const fn level(&self) -> Real {
        self.level
    }
}

impl StochasticProcess1D for GeneralizedOrnsteinUhlenbeckProcess {
    fn x0(&self) -> Real {
        self.x0
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.speed(t) * (self.level - x)
    }

    fn diffusion(&self, t: Time, _x: Real) -> Real {
        self.volatility(t)
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.level + (x0 - self.level) * (-self.speed(t0) * dt).exp()
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).sqrt()
    }

    fn variance(&self, t0: Time, _x0: Real, dt: Time) -> Real {
        let speed = self.speed(t0);
        let vol = self.volatility(t0);
        if speed.abs() < QL_EPSILON.sqrt() {
            vol * vol * dt
        } else {
            0.5 * vol * vol / speed * -(-2.0 * speed * dt).exp_m1()
        }
    }
}
