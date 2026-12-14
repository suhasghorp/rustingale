//! Geman-Roncoroni process of electricity prices
//! (`ql/experimental/processes/gemanroncoroniprocess.{hpp,cpp}`).

use std::sync::{Mutex, PoisonError};

use rustingale_core::constants::M_PI;
use rustingale_core::{BigNatural, Real, Result, Time, ql_require};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_methods::StochasticProcess1D;

/// Parameters of a [`GemanRoncoroniProcess`], named as in the paper.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GemanRoncoroniParameters {
    /// Initial log price.
    pub x0: Real,
    /// Constant part of the mean.
    pub alpha: Real,
    /// Slope of the mean.
    pub beta: Real,
    /// Weight of the mean's yearly cosine.
    pub gamma: Real,
    /// Weight of the mean's half-yearly cosine.
    pub delta: Real,
    /// Phase of the yearly cosine.
    pub eps: Real,
    /// Phase of the half-yearly cosine.
    pub zeta: Real,
    /// Height above the mean beyond which jumps go down.
    pub d: Real,
    /// Multiple of a year over which the jump intensity repeats.
    pub k: Real,
    /// Phase of the jump intensity.
    pub tau: Real,
    /// Constant part of the variance.
    pub sig2: Real,
    /// Weight of the variance's squared cosine.
    pub a: Real,
    /// Phase of the variance.
    pub b: Real,
    /// Mean-reversion speed.
    pub theta1: Real,
    /// Largest jump intensity.
    pub theta2: Real,
    /// Decay of the jump-size density.
    pub theta3: Real,
    /// Largest jump.
    pub psi: Real,
}

/// Geman and Roncoroni's mean-reverting process with jumps
/// (`QuantLib::GemanRoncoroniProcess`): *Understanding the Fine Structure
/// of Electricity Prices* (2006).
///
/// Jumps go up near the mean and down when the price is far above it.
///
/// [`StochasticProcess1D::evolve`] draws the jumps from a generator of its
/// own, so paths depend on the order of the calls; [`Self::evolve_with`]
/// takes the draws. Deviation: the generator is seeded at construction; C++
/// seeds it from the first normal draw.
#[derive(Debug)]
pub struct GemanRoncoroniProcess {
    parameters: GemanRoncoroniParameters,
    jump_rng: Mutex<MersenneTwisterUniformRng>,
}

impl GemanRoncoroniProcess {
    /// Process with `parameters`, its jumps drawn from a generator seeded by
    /// `seed`.
    ///
    /// # Errors
    /// Returns an error unless `theta1`, `theta3`, `psi` and `k` are
    /// positive, `theta2` is non-negative and the variance is never
    /// negative.
    pub fn new(parameters: GemanRoncoroniParameters, seed: BigNatural) -> Result<Self> {
        let p = &parameters;
        ql_require!(
            p.theta1 > 0.0 && p.theta2 >= 0.0 && p.theta3 > 0.0 && p.psi > 0.0 && p.k > 0.0,
            "theta1, theta3, psi and k must be positive and theta2 non-negative"
        );
        ql_require!(
            p.sig2 >= 0.0 && p.sig2 + p.a >= 0.0,
            "the variance must not be negative"
        );
        Ok(Self {
            parameters,
            jump_rng: Mutex::new(MersenneTwisterUniformRng::new(seed)),
        })
    }

    /// The parameters.
    #[must_use]
    pub const fn parameters(&self) -> &GemanRoncoroniParameters {
        &self.parameters
    }

    /// The seasonal mean of the log price at `t`.
    #[must_use]
    pub fn mean(&self, t: Time) -> Real {
        let p = &self.parameters;
        p.alpha
            + p.beta * t
            + p.gamma * (p.eps + 2.0 * M_PI * t).cos()
            + p.delta * (p.zeta + 4.0 * M_PI * t).cos()
    }

    fn variance_rate(&self, t: Time) -> Real {
        let p = &self.parameters;
        p.sig2 + p.a * (M_PI * t + p.b).cos().powi(2)
    }

    /// The state after `dt`, given the normal draw `dw` and the uniform
    /// draws `du` of the jump's time and size.
    #[must_use]
    pub fn evolve_with(&self, t0: Time, x0: Real, dt: Time, dw: Real, du: [Real; 2]) -> Real {
        let p = &self.parameters;
        let t = t0 + 0.5 * dt;
        let jump = -(du[1] * (-p.theta3 * p.psi).exp_m1()).ln_1p() / p.theta3;
        if x0 > self.mean(t) + p.d {
            return x0 - jump;
        }
        let diffused = self.expectation(t, x0, dt) + self.std_deviation(t, x0, dt) * dw;
        let season = (M_PI * (t - p.tau) / p.k).sin().abs();
        let intensity = p.theta2 * (2.0 / (1.0 + season) - 1.0);
        if -du[0].ln() < intensity * dt {
            diffused + jump
        } else {
            diffused
        }
    }
}

impl StochasticProcess1D for GemanRoncoroniProcess {
    fn x0(&self) -> Real {
        self.parameters.x0
    }

    /// Without the jumps.
    fn drift(&self, t: Time, x: Real) -> Real {
        let p = &self.parameters;
        let mean_slope = p.beta
            - 2.0 * M_PI * p.gamma * (p.eps + 2.0 * M_PI * t).sin()
            - 4.0 * M_PI * p.delta * (p.zeta + 4.0 * M_PI * t).sin();
        mean_slope + p.theta1 * (self.mean(t) - x)
    }

    fn diffusion(&self, t: Time, _x: Real) -> Real {
        self.variance_rate(t).sqrt()
    }

    fn std_deviation(&self, t0: Time, _x0: Real, dt: Time) -> Real {
        let theta1 = self.parameters.theta1;
        (self.variance_rate(t0) / (2.0 * theta1) * -(-2.0 * theta1 * dt).exp_m1()).sqrt()
    }

    fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        let du = {
            let mut rng = self.jump_rng.lock().unwrap_or_else(PoisonError::into_inner);
            [rng.next().value, rng.next().value]
        };
        self.evolve_with(t0, x0, dt, dw, du)
    }
}
