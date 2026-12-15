//! Correlated power and gas prices
//! (`ql/experimental/processes/klugeextouprocess.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::{Array, Matrix};
use rustingale_methods::{StochasticProcess, StochasticProcess1D};

use super::{ExtOuWithJumpsProcess, ExtendedOrnsteinUhlenbeckProcess};

/// A Kluge process of power prices with a correlated Ornstein-Uhlenbeck
/// process of fuel prices (`QuantLib::KlugeExtOUProcess`).
///
/// The state is `(X, Y, U)`: the power price is `exp(X + Y)` and the fuel
/// price `exp(U)`. `rho` correlates the diffusions of `X` and `U`.
#[derive(Debug, Clone)]
pub struct KlugeExtOuProcess {
    rho: Real,
    power: ExtOuWithJumpsProcess,
    fuel: ExtendedOrnsteinUhlenbeckProcess,
}

impl KlugeExtOuProcess {
    /// Joint process of `power` and `fuel`.
    ///
    /// # Errors
    /// Returns an error if `rho` is not in `[-1, 1]`.
    pub fn new(
        rho: Real,
        power: ExtOuWithJumpsProcess,
        fuel: ExtendedOrnsteinUhlenbeckProcess,
    ) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&rho),
            "correlation ({rho}) must be in [-1, 1]"
        );
        Ok(Self { rho, power, fuel })
    }

    /// The power process (C++ `getKlugeProcess`).
    #[must_use]
    pub const fn power(&self) -> &ExtOuWithJumpsProcess {
        &self.power
    }

    /// The fuel process (C++ `getExtOUProcess`).
    #[must_use]
    pub const fn fuel(&self) -> &ExtendedOrnsteinUhlenbeckProcess {
        &self.fuel
    }

    /// The correlation.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    fn orthogonal(&self) -> Real {
        (1.0 - self.rho * self.rho).sqrt()
    }
}

impl StochasticProcess for KlugeExtOuProcess {
    fn size(&self) -> Size {
        3
    }

    fn factors(&self) -> Size {
        4
    }

    fn initial_values(&self) -> Array {
        vec![self.power.diffusive().x0(), self.power.y0(), self.fuel.x0()].into()
    }

    fn initial_values_into(&self, out: &mut [Real]) {
        assert_eq!(out.len(), 3, "three state variables required");
        out[0] = self.power.diffusive().x0();
        out[1] = self.power.y0();
        out[2] = self.fuel.x0();
    }

    /// Without the jumps.
    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 3, "three state variables required");
        Ok(vec![
            self.power.diffusive().drift(t, x[0]),
            -self.power.beta() * x[1],
            self.fuel.drift(t, x[2]),
        ]
        .into())
    }

    /// Without the jumps. Deviation: C++ writes the fuel's row and column
    /// past the end of its matrix.
    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 3, "three state variables required");
        let fuel = self.fuel.diffusion(t, x[2]);
        let mut diffusion = Matrix::zeros(3, 4);
        diffusion[(0, 0)] = self.power.diffusive().diffusion(t, x[0]);
        diffusion[(2, 0)] = self.rho * fuel;
        diffusion[(2, 3)] = self.orthogonal() * fuel;
        Ok(diffusion)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let mut out = vec![0.0; 3];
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
            x0.len() == 3 && dw.len() == 4 && out.len() == 3,
            "three state variables and four draws required"
        );
        let dz = dw[3] * self.orthogonal() + dw[0] * self.rho;
        out[0] = self.power.diffusive().evolve(t0, x0[0], dt, dw[0]);
        out[1] = self.power.evolve_jumps(x0[1], dt, dw[1], dw[2]);
        out[2] = self.fuel.evolve(t0, x0[2], dt, dz);
        Ok(())
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
