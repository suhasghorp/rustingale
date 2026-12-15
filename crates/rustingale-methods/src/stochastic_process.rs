//! Multi-dimensional and 1-D stochastic process traits and discretizations.
//!
//! Mirrors `QuantLib::StochasticProcess`, `QuantLib::StochasticProcess1D`,
//! `QuantLib::EulerDiscretization`, and `QuantLib::EndEulerDiscretization`.

use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::{Array, Matrix};
use rustingale_time::Date;
use std::sync::Arc;

/// Discretization scheme for a multi-dimensional [`StochasticProcess`].
pub trait Discretization: Send + Sync {
    /// Drift increment $\mu_{\Delta t}(t_0, x_0, \Delta t)$.
    fn drift(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Array>;

    /// Diffusion matrix increment $\sigma_{\Delta t}(t_0, x_0, \Delta t)$.
    fn diffusion(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix>;

    /// Covariance matrix increment $V(t_0, x_0, \Delta t)$.
    fn covariance(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix>;
}

/// Discretization scheme for a 1-D [`StochasticProcess1D`].
pub trait Discretization1D: Send + Sync {
    /// Drift increment $\mu_{\Delta t}(t_0, x_0, \Delta t)$.
    fn drift(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real>;

    /// Diffusion increment $\sigma_{\Delta t}(t_0, x_0, \Delta t)$.
    fn diffusion(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real>;

    /// Variance increment $V(t_0, x_0, \Delta t)$.
    fn variance(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real>;
}

/// Standard Euler discretization evaluated at step start $t_0$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EulerDiscretization;

impl Discretization for EulerDiscretization {
    fn drift(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Array> {
        Ok(&process.drift(t0, x0)? * dt)
    }

    fn diffusion(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix> {
        ql_require!(dt >= 0.0, "negative dt ({dt}) in EulerDiscretization");
        Ok(&process.diffusion(t0, x0)? * dt.sqrt())
    }

    fn covariance(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix> {
        let sigma = process.diffusion(t0, x0)?;
        let sigma_t = sigma.transpose();
        Ok(&(sigma * sigma_t) * dt)
    }
}

impl Discretization1D for EulerDiscretization {
    fn drift(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        Ok(process.drift(t0, x0) * dt)
    }

    fn diffusion(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        ql_require!(dt >= 0.0, "negative dt ({dt}) in EulerDiscretization");
        Ok(process.diffusion(t0, x0) * dt.sqrt())
    }

    fn variance(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        let sigma = process.diffusion(t0, x0);
        Ok(sigma * sigma * dt)
    }
}

/// End-point Euler discretization evaluated at step end $t_0 + \Delta t$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct EndEulerDiscretization;

impl Discretization for EndEulerDiscretization {
    fn drift(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Array> {
        Ok(&process.drift(t0 + dt, x0)? * dt)
    }

    fn diffusion(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix> {
        ql_require!(dt >= 0.0, "negative dt ({dt}) in EndEulerDiscretization");
        Ok(&process.diffusion(t0 + dt, x0)? * dt.sqrt())
    }

    fn covariance(
        &self,
        process: &dyn StochasticProcess,
        t0: Time,
        x0: &Array,
        dt: Time,
    ) -> Result<Matrix> {
        let sigma = process.diffusion(t0 + dt, x0)?;
        let sigma_t = sigma.transpose();
        Ok(&(sigma * sigma_t) * dt)
    }
}

impl Discretization1D for EndEulerDiscretization {
    fn drift(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        Ok(process.drift(t0 + dt, x0) * dt)
    }

    fn diffusion(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        ql_require!(dt >= 0.0, "negative dt ({dt}) in EndEulerDiscretization");
        Ok(process.diffusion(t0 + dt, x0) * dt.sqrt())
    }

    fn variance(
        &self,
        process: &dyn StochasticProcess1D,
        t0: Time,
        x0: Real,
        dt: Time,
    ) -> Result<Real> {
        let sigma = process.diffusion(t0 + dt, x0);
        Ok(sigma * sigma * dt)
    }
}

/// Multi-dimensional stochastic process governed by
/// $d\mathbf{x}_t = \mu(t, \mathbf{x}_t)\,dt + \sigma(t, \mathbf{x}_t)\cdot d\mathbf{W}_t$.
pub trait StochasticProcess: Send + Sync {
    /// Number of state variables (dimensions).
    fn size(&self) -> Size;

    /// Number of independent Brownian/Wiener factors (defaults to [`Self::size`]).
    fn factors(&self) -> Size {
        self.size()
    }

    /// Initial state vector $\mathbf{x}_0$.
    fn initial_values(&self) -> Array;

    /// Writes the initial state vector $\mathbf{x}_0$ into `out` without allocating
    /// when overridden by a process.
    fn initial_values_into(&self, out: &mut [Real]) {
        let init = self.initial_values();
        assert_eq!(
            out.len(),
            init.len(),
            "output length {} does not match state size {}",
            out.len(),
            init.len()
        );
        out.copy_from_slice(init.as_slice());
    }

    /// Drift vector $\mu(t, \mathbf{x})$.
    fn drift(&self, t: Time, x: &Array) -> Result<Array>;

    /// Diffusion matrix $\sigma(t, \mathbf{x})$.
    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix>;

    /// Conditional expectation $E[\mathbf{x}_{t_0 + \Delta t} \mid \mathbf{x}_{t_0} = \mathbf{x}_0]$.
    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        let disc = EulerDiscretization;
        let dx = Discretization::drift(&disc, self.as_process(), t0, x0, dt)?;
        self.apply(x0, &dx)
    }

    /// Conditional standard deviation matrix $S(t_0, \mathbf{x}_0, \Delta t)$.
    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let disc = EulerDiscretization;
        Discretization::diffusion(&disc, self.as_process(), t0, x0, dt)
    }

    /// Conditional covariance matrix $V(t_0, \mathbf{x}_0, \Delta t)$.
    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let disc = EulerDiscretization;
        Discretization::covariance(&disc, self.as_process(), t0, x0, dt)
    }

    /// Evolves the state over $\Delta t$ given standard normal draws `dw`.
    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let mu = self.expectation(t0, x0, dt)?;
        let sigma = self.std_deviation(t0, x0, dt)?;
        let shock = &sigma * dw;
        self.apply(&mu, &shock)
    }

    /// Evolves the state over $\Delta t$ given standard normal draws `dw`, writing
    /// the new state into `out` without allocating when overridden by a process.
    fn evolve_into(
        &self,
        t0: Time,
        x0: &[Real],
        dt: Time,
        dw: &[Real],
        out: &mut [Real],
    ) -> Result<()> {
        let size = self.size();
        ql_require!(
            out.len() == size,
            "output length {} does not match state size {size}",
            out.len()
        );
        let x0_arr = Array::from_vec(x0.to_vec());
        let dw_arr = Array::from_vec(dw.to_vec());
        let evolved = self.evolve(t0, &x0_arr, dt, &dw_arr)?;
        ql_require!(
            evolved.len() == size,
            "evolved length {} does not match state size {size}",
            evolved.len()
        );
        out.copy_from_slice(evolved.as_slice());
        Ok(())
    }

    /// Applies an increment `dx` to state `x0` (default: $\mathbf{x}_0 + \Delta \mathbf{x}$).
    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(
            x0.len() == dx.len(),
            "state length {} does not match increment length {}",
            x0.len(),
            dx.len()
        );
        Ok(x0 + dx)
    }

    /// Maps a calendar `Date` to process time $t$.
    fn time(&self, _date: Date) -> Result<Time> {
        Err(QlError::InvalidOperation(
            "date/time adjustment not supported by this process".to_string(),
        ))
    }

    /// Helper view as `&dyn StochasticProcess` for discretization defaults.
    fn as_process(&self) -> &dyn StochasticProcess;
}

/// 1-dimensional stochastic process governed by
/// $dx_t = \mu(t, x_t)\,dt + \sigma(t, x_t)\,dW_t$.
pub trait StochasticProcess1D: Send + Sync {
    /// Initial state value $x_0$.
    fn x0(&self) -> Real;

    /// Drift $\mu(t, x)$.
    fn drift(&self, t: Time, x: Real) -> Real;

    /// Diffusion $\sigma(t, x)$.
    fn diffusion(&self, t: Time, x: Real) -> Real;

    /// Conditional expectation $E[x_{t_0 + \Delta t} \mid x_{t_0} = x_0]$.
    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.apply(x0, self.drift(t0, x0) * dt)
    }

    /// Conditional standard deviation $S(t_0, x_0, \Delta t)$.
    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.diffusion(t0, x0) * dt.max(0.0).sqrt()
    }

    /// Conditional variance $V(t_0, x_0, \Delta t)$.
    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        let s = self.std_deviation(t0, x0, dt);
        s * s
    }

    /// Evolves the state over $\Delta t$ given a standard normal draw `dw`.
    fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        self.apply(
            self.expectation(t0, x0, dt),
            self.std_deviation(t0, x0, dt) * dw,
        )
    }

    /// Applies an increment `dx` to state `x0` (default: $x_0 + \Delta x$).
    fn apply(&self, x0: Real, dx: Real) -> Real {
        x0 + dx
    }

    /// Maps a calendar `Date` to process time $t$.
    fn time(&self, _date: Date) -> Result<Time> {
        Err(QlError::InvalidOperation(
            "date/time adjustment not supported by this 1-D process".to_string(),
        ))
    }
}

/// Adapter wrapping any `Arc<dyn StochasticProcess1D>` as a 1-D [`StochasticProcess`].
#[derive(Clone)]
pub struct Process1DAdapter(pub Arc<dyn StochasticProcess1D>);

impl Process1DAdapter {
    /// Wraps a 1-D stochastic process as a multi-dimensional [`StochasticProcess`].
    pub fn new(process: Arc<dyn StochasticProcess1D>) -> Self {
        Self(process)
    }
}

impl From<Arc<dyn StochasticProcess1D>> for Process1DAdapter {
    fn from(process: Arc<dyn StochasticProcess1D>) -> Self {
        Self(process)
    }
}

impl std::fmt::Debug for Process1DAdapter {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Process1DAdapter")
            .field("x0", &self.0.x0())
            .finish_non_exhaustive()
    }
}

impl StochasticProcess for Process1DAdapter {
    fn size(&self) -> Size {
        1
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.0.x0()])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 1, "1-D array required");
        Ok(Array::from_vec(vec![self.0.drift(t, x[0])]))
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        ql_require!(x.len() == 1, "1-D array required");
        Ok(Matrix::from_elem(1, 1, self.0.diffusion(t, x[0])))
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        ql_require!(x0.len() == 1, "1-D array required");
        Ok(Array::from_vec(vec![self.0.expectation(t0, x0[0], dt)]))
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        ql_require!(x0.len() == 1, "1-D array required");
        Ok(Matrix::from_elem(1, 1, self.0.std_deviation(t0, x0[0], dt)))
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        ql_require!(x0.len() == 1, "1-D array required");
        Ok(Matrix::from_elem(1, 1, self.0.variance(t0, x0[0], dt)))
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        ql_require!(x0.len() == 1 && dw.len() == 1, "1-D arrays required");
        Ok(Array::from_vec(vec![self.0.evolve(t0, x0[0], dt, dw[0])]))
    }

    fn apply(&self, x0: &Array, dx: &Array) -> Result<Array> {
        ql_require!(x0.len() == 1 && dx.len() == 1, "1-D arrays required");
        Ok(Array::from_vec(vec![self.0.apply(x0[0], dx[0])]))
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.0.time(date)
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
