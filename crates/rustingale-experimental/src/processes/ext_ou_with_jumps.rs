//! Ornstein-Uhlenbeck process plus exponential jumps
//! (`ql/experimental/processes/extouwithjumpsprocess.{hpp,cpp}`).

use rustingale_core::{QL_EPSILON, Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::{Array, Matrix};
use rustingale_methods::{StochasticProcess, StochasticProcess1D};

use super::ExtendedOrnsteinUhlenbeckProcess;

/// Kluge's model of electricity prices, whose logarithm is `X + Y`
/// (`QuantLib::ExtOUWithJumpsProcess`).
///
/// `X` is an [`ExtendedOrnsteinUhlenbeckProcess`]. `Y` jumps up with
/// intensity `λ` by exponential amounts of mean `1/η` and decays at the
/// speed `β`: `dY = -β Y dt + J dN`. See Hambly, Howison and Kluge,
/// *Modelling spikes and pricing swing options in electricity markets*.
///
/// The three factors drive `X`, the time to the next jump and the jump's
/// size. A time step has at most one jump.
#[derive(Debug, Clone)]
pub struct ExtOuWithJumpsProcess {
    diffusive: ExtendedOrnsteinUhlenbeckProcess,
    y0: Real,
    beta: Real,
    jump_intensity: Real,
    eta: Real,
}

impl ExtOuWithJumpsProcess {
    /// Process with the diffusive part `diffusive` and jumps starting at
    /// `y0`.
    ///
    /// # Errors
    /// Returns an error unless `beta`, `jump_intensity` and `eta` are
    /// positive.
    pub fn new(
        diffusive: ExtendedOrnsteinUhlenbeckProcess,
        y0: Real,
        beta: Real,
        jump_intensity: Real,
        eta: Real,
    ) -> Result<Self> {
        ql_require!(
            beta > 0.0 && jump_intensity > 0.0 && eta > 0.0,
            "beta ({beta}), jump intensity ({jump_intensity}) and eta ({eta}) must be positive"
        );
        Ok(Self {
            diffusive,
            y0,
            beta,
            jump_intensity,
            eta,
        })
    }

    /// The diffusive part (C++ `getExtendedOrnsteinUhlenbeckProcess`).
    #[must_use]
    pub const fn diffusive(&self) -> &ExtendedOrnsteinUhlenbeckProcess {
        &self.diffusive
    }

    /// The initial value of the jump part.
    #[must_use]
    pub const fn y0(&self) -> Real {
        self.y0
    }

    /// The decay speed of the jumps.
    #[must_use]
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// The number of jumps per year.
    #[must_use]
    pub const fn jump_intensity(&self) -> Real {
        self.jump_intensity
    }

    /// The inverse of the mean jump.
    #[must_use]
    pub const fn eta(&self) -> Real {
        self.eta
    }

    /// The jump part after `dt`, given the draws of the jump's time and size.
    pub(super) fn evolve_jumps(&self, y: Real, dt: Time, dw_time: Real, dw_size: Real) -> Real {
        let exponential = |dw: Real, rate: Real| {
            let u = CumulativeNormalDistribution::standard()
                .value(dw)
                .clamp(QL_EPSILON, 1.0 - QL_EPSILON);
            -u.ln() / rate
        };
        let decayed = y * (-self.beta * dt).exp();
        if exponential(dw_time, self.jump_intensity) < dt {
            decayed + exponential(dw_size, self.eta)
        } else {
            decayed
        }
    }
}

impl StochasticProcess for ExtOuWithJumpsProcess {
    fn size(&self) -> Size {
        2
    }

    fn factors(&self) -> Size {
        3
    }

    fn initial_values(&self) -> Array {
        vec![self.diffusive.x0(), self.y0].into()
    }

    fn initial_values_into(&self, out: &mut [Real]) {
        assert_eq!(out.len(), 2, "two state variables required");
        out[0] = self.diffusive.x0();
        out[1] = self.y0;
    }

    /// Without the jumps.
    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "two state variables required");
        Ok(vec![self.diffusive.drift(t, x[0]), -self.beta * x[1]].into())
    }

    /// Without the jumps. Deviation: there is a column for each factor; C++
    /// leaves out the last.
    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 2, "two state variables required");
        let mut diffusion = Matrix::zeros(2, 3);
        diffusion[(0, 0)] = self.diffusive.diffusion(t, x[0]);
        Ok(diffusion)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let mut out = vec![0.0; 2];
        self.evolve_into(t0, x0.as_slice(), dt, dw.as_slice(), &mut out)?;
        Ok(out.into())
    }

    fn evolve_into(
        &self,
        t0: Time,
        x0: &[Real],
        dt: Time,
        dw: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        ql_require!(
            x0.len() == 2 && dw.len() == 3 && out.len() == 2,
            "two state variables and three draws required"
        );
        out[0] = self.diffusive.evolve(t0, x0[0], dt, dw[0]);
        out[1] = self.evolve_jumps(x0[1], dt, dw[1], dw[2]);
        Ok(())
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
