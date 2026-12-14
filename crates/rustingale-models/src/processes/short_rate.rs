//! Short-rate and forward-measure stochastic processes.
//!
//! Mirrors `ql/processes/ornsteinuhlenbeckprocess.{hpp,cpp}`,
//! `ql/processes/squarerootprocess.{hpp,cpp}`,
//! `ql/processes/coxingersollrossprocess.{hpp,cpp}`,
//! `ql/processes/forwardmeasureprocess.{hpp,cpp}`,
//! `ql/processes/hullwhiteprocess.{hpp,cpp}`, and
//! `ql/processes/g2process.{hpp,cpp}`.

use rustingale_core::{
    Compounding, QL_EPSILON, QlError, Rate, Real, Result, Size, Time, Volatility, ql_require,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::{Array, Matrix};
use rustingale_methods::stochastic_process::{
    Discretization1D, EulerDiscretization, StochasticProcess, StochasticProcess1D,
};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;
use std::sync::Arc;

/// Forward-measure multi-dimensional stochastic process (`QuantLib::ForwardMeasureProcess`).
pub trait ForwardMeasureProcess: StochasticProcess {
    /// Returns the forward-measure maturity time $T$.
    fn forward_measure_time(&self) -> Time;

    /// Sets the forward-measure maturity time $T$.
    fn set_forward_measure_time(&mut self, t: Time);
}

/// Forward-measure 1-D stochastic process (`QuantLib::ForwardMeasureProcess1D`).
pub trait ForwardMeasureProcess1D: StochasticProcess1D {
    /// Returns the forward-measure maturity time $T$.
    fn forward_measure_time(&self) -> Time;

    /// Sets the forward-measure maturity time $T$.
    fn set_forward_measure_time(&mut self, t: Time);
}

/// Ornstein-Uhlenbeck process (`QuantLib::OrnsteinUhlenbeckProcess`).
///
/// Governed by $dx = a(r - x_t)\,dt + \sigma\,dW_t$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct OrnsteinUhlenbeckProcess {
    x0: Real,
    speed: Real,
    level: Real,
    volatility: Volatility,
}

impl OrnsteinUhlenbeckProcess {
    /// Creates an `OrnsteinUhlenbeckProcess` with mean-reversion `speed`,
    /// `volatility >= 0.0`, initial value `x0`, and long-run `level`.
    pub fn new(speed: Real, vol: Volatility, x0: Real, level: Real) -> Result<Self> {
        ql_require!(vol >= 0.0, "negative volatility given ({vol})");
        Ok(Self {
            x0,
            speed,
            level,
            volatility: vol,
        })
    }

    /// Creates an `OrnsteinUhlenbeckProcess` with `x0 = 0.0` and `level = 0.0`.
    pub fn with_defaults(speed: Real, vol: Volatility) -> Result<Self> {
        Self::new(speed, vol, 0.0, 0.0)
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub const fn speed(&self) -> Real {
        self.speed
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub const fn volatility(&self) -> Volatility {
        self.volatility
    }

    /// Returns the long-run mean level $r$.
    #[must_use]
    pub const fn level(&self) -> Real {
        self.level
    }
}

impl StochasticProcess1D for OrnsteinUhlenbeckProcess {
    fn x0(&self) -> Real {
        self.x0
    }

    fn drift(&self, _t: Time, x: Real) -> Real {
        self.speed * (self.level - x)
    }

    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.volatility
    }

    fn expectation(&self, _t0: Time, x0: Real, dt: Time) -> Real {
        self.level + (x0 - self.level) * (-self.speed * dt).exp()
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).max(0.0).sqrt()
    }

    fn variance(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        if self.speed.abs() < QL_EPSILON.sqrt() {
            self.volatility * self.volatility * dt
        } else {
            0.5 * self.volatility * self.volatility / self.speed
                * (1.0 - (-2.0 * self.speed * dt).exp())
        }
    }
}

/// Square-root (Feller / CIR) process (`QuantLib::SquareRootProcess`).
///
/// Governed by $dx = a(b - x_t)\,dt + \sigma\sqrt{x_t}\,dW_t$.
#[derive(Clone)]
pub struct SquareRootProcess {
    x0: Real,
    mean: Real,
    speed: Real,
    volatility: Volatility,
    discretization: Arc<dyn Discretization1D>,
}

impl std::fmt::Debug for SquareRootProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SquareRootProcess")
            .field("x0", &self.x0)
            .field("mean", &self.mean)
            .field("speed", &self.speed)
            .field("volatility", &self.volatility)
            .finish_non_exhaustive()
    }
}

impl SquareRootProcess {
    /// Creates a `SquareRootProcess` with long-run mean `b`, speed `a`, volatility `sigma`,
    /// initial value `x0`, and default [`EulerDiscretization`].
    pub fn new(b: Real, a: Real, sigma: Volatility, x0: Real) -> Self {
        Self::with_discretization(b, a, sigma, x0, Arc::new(EulerDiscretization))
    }

    /// Creates a `SquareRootProcess` with a custom [`Discretization1D`].
    pub fn with_discretization(
        b: Real,
        a: Real,
        sigma: Volatility,
        x0: Real,
        discretization: Arc<dyn Discretization1D>,
    ) -> Self {
        Self {
            x0,
            mean: b,
            speed: a,
            volatility: sigma,
            discretization,
        }
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.speed
    }

    /// Returns the long-run mean $b$.
    #[must_use]
    pub const fn b(&self) -> Real {
        self.mean
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Volatility {
        self.volatility
    }
}

impl StochasticProcess1D for SquareRootProcess {
    fn x0(&self) -> Real {
        self.x0
    }

    fn drift(&self, _t: Time, x: Real) -> Real {
        self.speed * (self.mean - x)
    }

    fn diffusion(&self, _t: Time, x: Real) -> Real {
        self.volatility * x.sqrt()
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.discretization
            .drift(self, t0, x0, dt)
            .map_or(Real::NAN, |dx| self.apply(x0, dx))
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.discretization
            .diffusion(self, t0, x0, dt)
            .unwrap_or(Real::NAN)
    }

    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.discretization
            .variance(self, t0, x0, dt)
            .unwrap_or(Real::NAN)
    }
}

/// Cox-Ingersoll-Ross process using Andersen's Quadratic Exponential discretization
/// (`QuantLib::CoxIngersollRossProcess`).
///
/// Governed by $dx(t) = k(\theta - x(t))\,dt + \sigma\sqrt{x(t)}\,dW(t)$.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CoxIngersollRossProcess {
    x0: Real,
    speed: Real,
    level: Real,
    volatility: Volatility,
}

impl CoxIngersollRossProcess {
    /// Creates a `CoxIngersollRossProcess` with `volatility >= 0.0`.
    pub fn new(speed: Real, vol: Volatility, x0: Real, level: Real) -> Result<Self> {
        ql_require!(vol >= 0.0, "negative volatility given ({vol})");
        Ok(Self {
            x0,
            speed,
            level,
            volatility: vol,
        })
    }

    /// Returns the mean-reversion speed $k$.
    #[must_use]
    pub const fn speed(&self) -> Real {
        self.speed
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub const fn volatility(&self) -> Volatility {
        self.volatility
    }

    /// Returns the long-run level $\theta$.
    #[must_use]
    pub const fn level(&self) -> Real {
        self.level
    }
}

impl StochasticProcess1D for CoxIngersollRossProcess {
    fn x0(&self) -> Real {
        self.x0
    }

    fn drift(&self, _t: Time, x: Real) -> Real {
        self.speed * (self.level - x)
    }

    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.volatility
    }

    fn expectation(&self, _t0: Time, x0: Real, dt: Time) -> Real {
        self.level + (x0 - self.level) * (-self.speed * dt).exp()
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).max(0.0).sqrt()
    }

    fn variance(&self, _t0: Time, _x0: Real, dt: Time) -> Real {
        let exponent1 = (-self.speed * dt).exp();
        let exponent2 = (-2.0 * self.speed * dt).exp();
        let fraction = (self.volatility * self.volatility) / self.speed;
        self.x0 * fraction * (exponent1 - exponent2)
            + self.level * fraction * (1.0 - exponent1) * (1.0 - exponent1)
    }

    fn evolve(&self, _t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        let ex = (-self.speed * dt).exp();
        let m = self.level + (x0 - self.level) * ex;
        let v2 = self.volatility * self.volatility;
        let s2 = x0 * v2 * ex / self.speed * (1.0 - ex)
            + self.level * v2 / (2.0 * self.speed) * (1.0 - ex) * (1.0 - ex);
        let psi = s2 / (m * m);

        if psi <= 1.5 {
            let b2 = 2.0 / psi - 1.0 + (2.0 / psi * (2.0 / psi - 1.0)).sqrt();
            let b = b2.sqrt();
            let a = m / (1.0 + b2);
            a * (b + dw) * (b + dw)
        } else {
            let p = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p) / m;
            let u = CumulativeNormalDistribution::standard().value(dw);
            if u <= p {
                0.0
            } else {
                ((1.0 - p) / (1.0 - u)).ln() / beta
            }
        }
    }
}

/// Hull-White one-factor short-rate stochastic process (`QuantLib::HullWhiteProcess`).
#[derive(Clone)]
pub struct HullWhiteProcess {
    process: OrnsteinUhlenbeckProcess,
    h: Arc<dyn YieldTermStructure>,
    a: Real,
    sigma: Real,
}

impl std::fmt::Debug for HullWhiteProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HullWhiteProcess")
            .field("x0", &self.process.x0())
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .finish_non_exhaustive()
    }
}

impl HullWhiteProcess {
    /// Creates a `HullWhiteProcess` fitted to yield curve `h` with `a >= 0.0` and `sigma >= 0.0`.
    pub fn new(h: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Result<Self> {
        ql_require!(a >= 0.0, "negative a given ({a})");
        ql_require!(sigma >= 0.0, "negative sigma given ({sigma})");
        let r0 = h
            .forward_rate_time(
                0.0,
                0.0,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let process = OrnsteinUhlenbeckProcess::new(a, sigma, r0, 0.0)?;
        Ok(Self {
            process,
            h,
            a,
            sigma,
        })
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Returns the yield term structure.
    pub fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.h
    }

    /// Evaluates the deterministic shift $\alpha(t)$.
    pub fn alpha(&self, t: Time) -> Result<Real> {
        let alfa = if self.a > QL_EPSILON {
            (self.sigma / self.a) * (1.0 - (-self.a * t).exp())
        } else {
            self.sigma * t
        };
        let half_alfa_sq = 0.5 * alfa * alfa;
        let fwd = self
            .h
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(half_alfa_sq + fwd)
    }

    /// Fallible version of [`StochasticProcess1D::drift`].
    pub fn try_drift(&self, t: Time, x: Real) -> Result<Real> {
        let alpha_drift = if self.a > QL_EPSILON {
            self.sigma * self.sigma / (2.0 * self.a) * (1.0 - (-2.0 * self.a * t).exp())
        } else {
            self.sigma * self.sigma * t
        };
        let shift = 0.0001;
        let f = self
            .h
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let fup = self
            .h
            .forward_rate_time(
                t + shift,
                t + shift,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let f_prime = (fup - f) / shift;
        Ok(self.process.drift(t, x) + alpha_drift + self.a * f + f_prime)
    }

    /// Fallible version of [`StochasticProcess1D::expectation`].
    pub fn try_expectation(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        Ok(self.process.expectation(t0, x0, dt) + self.alpha(t0 + dt)?
            - self.alpha(t0)? * (-self.a * dt).exp())
    }
}

impl StochasticProcess1D for HullWhiteProcess {
    fn x0(&self) -> Real {
        self.process.x0()
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.try_drift(t, x).unwrap_or(Real::NAN)
    }

    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.process.diffusion(t, x)
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.try_expectation(t0, x0, dt).unwrap_or(Real::NAN)
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.process.std_deviation(t0, x0, dt)
    }

    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.process.variance(t0, x0, dt)
    }
}

/// Forward Hull-White stochastic process in the $T$-forward measure
/// (`QuantLib::HullWhiteForwardProcess`).
#[derive(Clone)]
pub struct HullWhiteForwardProcess {
    process: OrnsteinUhlenbeckProcess,
    h: Arc<dyn YieldTermStructure>,
    a: Real,
    sigma: Real,
    forward_measure_time: Time,
}

impl std::fmt::Debug for HullWhiteForwardProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HullWhiteForwardProcess")
            .field("x0", &self.process.x0())
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .field("forward_measure_time", &self.forward_measure_time)
            .finish_non_exhaustive()
    }
}

impl HullWhiteForwardProcess {
    /// Creates a `HullWhiteForwardProcess` with default `forward_measure_time = 0.0`.
    pub fn new(h: Arc<dyn YieldTermStructure>, a: Real, sigma: Real) -> Result<Self> {
        ql_require!(a >= 0.0, "negative a given ({a})");
        ql_require!(sigma >= 0.0, "negative sigma given ({sigma})");
        let r0 = h
            .forward_rate_time(
                0.0,
                0.0,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let process = OrnsteinUhlenbeckProcess::new(a, sigma, r0, 0.0)?;
        Ok(Self {
            process,
            h,
            a,
            sigma,
            forward_measure_time: 0.0,
        })
    }

    /// Builder method setting the $T$-forward measure maturity time.
    #[must_use]
    pub const fn with_forward_measure_time(mut self, t: Time) -> Self {
        self.forward_measure_time = t;
        self
    }

    /// Returns the mean-reversion speed $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Returns the volatility $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Returns the yield term structure.
    pub fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.h
    }

    /// Evaluates the deterministic shift $\alpha(t)$.
    pub fn alpha(&self, t: Time) -> Result<Real> {
        let alfa = if self.a > QL_EPSILON {
            (self.sigma / self.a) * (1.0 - (-self.a * t).exp())
        } else {
            self.sigma * t
        };
        let half_alfa_sq = 0.5 * alfa * alfa;
        let fwd = self
            .h
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(half_alfa_sq + fwd)
    }

    /// Evaluates $M_T(s, t, T)$ (the $T$-forward measure drift adjustment integral).
    #[must_use]
    pub fn m_t(&self, s: Real, t: Real, t_mat: Real) -> Real {
        if self.a > QL_EPSILON {
            let coeff = (self.sigma * self.sigma) / (self.a * self.a);
            let exp1 = (-self.a * (t - s)).exp();
            let exp2 = (-self.a * (t_mat - t)).exp();
            let exp3 = (-self.a * (t_mat + t - 2.0 * s)).exp();
            coeff * (1.0 - exp1) - 0.5 * coeff * (exp2 - exp3)
        } else {
            let coeff = (self.sigma * self.sigma) / 2.0;
            coeff * (t - s) * (2.0 * t_mat - t - s)
        }
    }

    /// Evaluates $B(t, T) = \frac{1 - e^{-a(T-t)}}{a}$.
    #[must_use]
    pub fn b(&self, t: Time, t_mat: Time) -> Real {
        if self.a > QL_EPSILON {
            (1.0 - (-self.a * (t_mat - t)).exp()) / self.a
        } else {
            t_mat - t
        }
    }

    /// Fallible version of [`StochasticProcess1D::drift`].
    pub fn try_drift(&self, t: Time, x: Real) -> Result<Real> {
        let alpha_drift = if self.a > QL_EPSILON {
            self.sigma * self.sigma / (2.0 * self.a) * (1.0 - (-2.0 * self.a * t).exp())
        } else {
            self.sigma * self.sigma * t
        };
        let shift = 0.0001;
        let f = self
            .h
            .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let fup = self
            .h
            .forward_rate_time(
                t + shift,
                t + shift,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let f_prime = (fup - f) / shift;
        let b_val = self.b(t, self.forward_measure_time);
        Ok(
            self.process.drift(t, x) + alpha_drift + self.a * f + f_prime
                - b_val * self.sigma * self.sigma,
        )
    }

    /// Fallible version of [`StochasticProcess1D::expectation`].
    pub fn try_expectation(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        Ok(self.process.expectation(t0, x0, dt) + self.alpha(t0 + dt)?
            - self.alpha(t0)? * (-self.a * dt).exp()
            - self.m_t(t0, t0 + dt, self.forward_measure_time))
    }
}

impl ForwardMeasureProcess1D for HullWhiteForwardProcess {
    fn forward_measure_time(&self) -> Time {
        self.forward_measure_time
    }

    fn set_forward_measure_time(&mut self, t: Time) {
        self.forward_measure_time = t;
    }
}

impl StochasticProcess1D for HullWhiteForwardProcess {
    fn x0(&self) -> Real {
        self.process.x0()
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.try_drift(t, x).unwrap_or(Real::NAN)
    }

    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.process.diffusion(t, x)
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.try_expectation(t0, x0, dt).unwrap_or(Real::NAN)
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.process.std_deviation(t0, x0, dt)
    }

    fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.process.variance(t0, x0, dt)
    }
}

struct G2Params {
    a: Real,
    sigma: Real,
    b: Real,
    eta: Real,
    rho: Real,
}

fn g2_phi(
    ts: Option<&Arc<dyn YieldTermStructure>>,
    params: &G2Params,
    t: Time,
    caller: &str,
) -> Result<Real> {
    let curve =
        ts.ok_or_else(|| QlError::MissingData(format!("no term structure given to {caller}")))?;
    let forward = curve
        .forward_rate_time(t, t, Compounding::Continuous, Frequency::NoFrequency, true)?
        .rate();
    let temp1 = if params.a.abs() > QL_EPSILON {
        params.sigma * (1.0 - (-params.a * t).exp()) / params.a
    } else {
        params.sigma * t
    };
    let temp2 = if params.b.abs() > QL_EPSILON {
        params.eta * (1.0 - (-params.b * t).exp()) / params.b
    } else {
        params.eta * t
    };
    Ok(0.5 * temp1 * temp1 + 0.5 * temp2 * temp2 + params.rho * temp1 * temp2 + forward)
}

fn g2_std_deviation(
    x_process: &OrnsteinUhlenbeckProcess,
    y_process: &OrnsteinUhlenbeckProcess,
    params: &G2Params,
    t0: Time,
    x0: &Array,
    dt: Time,
) -> Result<Matrix> {
    ql_require!(x0.len() == 2, "G2 state vector must have length 2");
    if dt <= 0.0 {
        return Ok(Matrix::zeros(2, 2));
    }
    let sigma1 = x_process.std_deviation(t0, x0[0], dt);
    let sigma2 = y_process.std_deviation(t0, x0[1], dt);
    let expa = (-params.a * dt).exp();
    let expb = (-params.b * dt).exp();
    let h_val =
        (params.rho * params.sigma * params.eta) / (params.a + params.b) * (1.0 - expa * expb);
    let den = (0.5 * params.sigma * params.eta)
        * ((1.0 - expa * expa) * (1.0 - expb * expb) / (params.a * params.b)).sqrt();
    let new_rho = if den > 0.0 {
        (h_val / den).clamp(-1.0, 1.0)
    } else {
        params.rho
    };
    let mut tmp = Matrix::zeros(2, 2);
    tmp[(0, 0)] = sigma1;
    tmp[(0, 1)] = 0.0;
    tmp[(1, 0)] = new_rho * sigma2;
    tmp[(1, 1)] = (1.0 - new_rho * new_rho).max(0.0).sqrt() * sigma2;
    Ok(tmp)
}

/// Two-factor G2++ short-rate stochastic process (`QuantLib::G2Process`).
///
/// Simulates the shifted state $(z_1, z_2) = (x + \varphi(t), y)$ so that
/// $r(t) = z_1(t) + z_2(t)$ and $E[r(t)] = \varphi(t)$.
#[derive(Clone)]
pub struct G2Process {
    x0: Real,
    y0: Real,
    a: Real,
    sigma: Real,
    b: Real,
    eta: Real,
    rho: Real,
    x_process: OrnsteinUhlenbeckProcess,
    y_process: OrnsteinUhlenbeckProcess,
    term_structure: Option<Arc<dyn YieldTermStructure>>,
}

impl std::fmt::Debug for G2Process {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2Process")
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .field("b", &self.b)
            .field("eta", &self.eta)
            .field("rho", &self.rho)
            .field("has_term_structure", &self.term_structure.is_some())
            .finish_non_exhaustive()
    }
}

impl G2Process {
    /// Creates a `G2Process` with an optional yield term structure.
    pub fn new(
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
        term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&rho),
            "correlation rho ({rho}) must be in [-1, 1]"
        );
        let x_process = OrnsteinUhlenbeckProcess::new(a, sigma, 0.0, 0.0)?;
        let y_process = OrnsteinUhlenbeckProcess::new(b, eta, 0.0, 0.0)?;
        Ok(Self {
            x0: 0.0,
            y0: 0.0,
            a,
            sigma,
            b,
            eta,
            rho,
            x_process,
            y_process,
            term_structure,
        })
    }

    /// Returns $z_1(0) = \varphi(0)$ when a curve is attached, or `0.0` otherwise.
    pub fn x0(&self) -> Real {
        if self.term_structure.is_some() {
            self.phi(0.0).unwrap_or(self.x0)
        } else {
            self.x0
        }
    }

    /// Returns $y(0) = 0.0$.
    #[must_use]
    pub const fn y0(&self) -> Real {
        self.y0
    }

    /// Returns parameter $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Returns parameter $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Returns parameter $b$.
    #[must_use]
    pub const fn b(&self) -> Real {
        self.b
    }

    /// Returns parameter $\eta$.
    #[must_use]
    pub const fn eta(&self) -> Real {
        self.eta
    }

    /// Returns correlation $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Returns the optional yield term structure.
    pub fn term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.term_structure.as_ref()
    }

    /// Evaluates the deterministic shift $\varphi(t)$ fitting the initial term structure.
    pub fn phi(&self, t: Time) -> Result<Real> {
        g2_phi(
            self.term_structure.as_ref(),
            &G2Params {
                a: self.a,
                sigma: self.sigma,
                b: self.b,
                eta: self.eta,
                rho: self.rho,
            },
            t,
            "G2Process",
        )
    }

    /// Returns the short rate $r(t) = z_1 + z_2$.
    #[must_use]
    pub const fn short_rate(&self, _t: Time, z1: Real, z2: Real) -> Rate {
        z1 + z2
    }
}

impl StochasticProcess for G2Process {
    fn size(&self) -> Size {
        2
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.x0(), self.y0])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "G2 state vector must have length 2");
        let shift_drift = if self.term_structure.is_some() {
            let h = 1.0e-4;
            let phi_t = self.phi(t)?;
            let phi_th = self.phi(t + h)?;
            let phi_prime = (phi_th - phi_t) / h;
            self.a * phi_t + phi_prime
        } else {
            0.0
        };
        Ok(Array::from_vec(vec![
            self.x_process.drift(t, x[0]) + shift_drift,
            self.y_process.drift(t, x[1]),
        ]))
    }

    fn diffusion(&self, _t: Time, _x: &Array) -> Result<Matrix> {
        let mut tmp = Matrix::zeros(2, 2);
        tmp[(0, 0)] = self.sigma;
        tmp[(0, 1)] = 0.0;
        tmp[(1, 0)] = self.rho * self.sigma;
        tmp[(1, 1)] = (1.0 - self.rho * self.rho).max(0.0).sqrt() * self.eta;
        Ok(tmp)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        ql_require!(x0.len() == 2, "G2 state vector must have length 2");
        let shift_exp = if self.term_structure.is_some() {
            self.phi(t0 + dt)? - self.phi(t0)? * (-self.a * dt).exp()
        } else {
            0.0
        };
        Ok(Array::from_vec(vec![
            self.x_process.expectation(t0, x0[0], dt) + shift_exp,
            self.y_process.expectation(t0, x0[1], dt),
        ]))
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        g2_std_deviation(
            &self.x_process,
            &self.y_process,
            &G2Params {
                a: self.a,
                sigma: self.sigma,
                b: self.b,
                eta: self.eta,
                rho: self.rho,
            },
            t0,
            x0,
            dt,
        )
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let sigma = self.std_deviation(t0, x0, dt)?;
        Ok(&sigma * sigma.transpose())
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

/// Forward-measure two-factor G2++ process (`QuantLib::G2ForwardProcess`).
#[derive(Clone)]
pub struct G2ForwardProcess {
    x0: Real,
    y0: Real,
    a: Real,
    sigma: Real,
    b: Real,
    eta: Real,
    rho: Real,
    x_process: OrnsteinUhlenbeckProcess,
    y_process: OrnsteinUhlenbeckProcess,
    term_structure: Option<Arc<dyn YieldTermStructure>>,
    forward_measure_time: Time,
}

impl std::fmt::Debug for G2ForwardProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2ForwardProcess")
            .field("a", &self.a)
            .field("sigma", &self.sigma)
            .field("b", &self.b)
            .field("eta", &self.eta)
            .field("rho", &self.rho)
            .field("forward_measure_time", &self.forward_measure_time)
            .field("has_term_structure", &self.term_structure.is_some())
            .finish_non_exhaustive()
    }
}

impl G2ForwardProcess {
    /// Creates a `G2ForwardProcess` with default `forward_measure_time = 0.0`.
    pub fn new(
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
        term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        ql_require!(
            (-1.0..=1.0).contains(&rho),
            "correlation rho ({rho}) must be in [-1, 1]"
        );
        let x_process = OrnsteinUhlenbeckProcess::new(a, sigma, 0.0, 0.0)?;
        let y_process = OrnsteinUhlenbeckProcess::new(b, eta, 0.0, 0.0)?;
        Ok(Self {
            x0: 0.0,
            y0: 0.0,
            a,
            sigma,
            b,
            eta,
            rho,
            x_process,
            y_process,
            term_structure,
            forward_measure_time: 0.0,
        })
    }

    /// Builder method setting the $T$-forward measure maturity time.
    #[must_use]
    pub const fn with_forward_measure_time(mut self, t: Time) -> Self {
        self.forward_measure_time = t;
        self
    }

    /// Returns $z_1(0) = \varphi(0)$ when a curve is attached, or `0.0` otherwise.
    pub fn x0(&self) -> Real {
        if self.term_structure.is_some() {
            self.phi(0.0).unwrap_or(self.x0)
        } else {
            self.x0
        }
    }

    /// Returns $y(0) = 0.0$.
    #[must_use]
    pub const fn y0(&self) -> Real {
        self.y0
    }

    /// Returns parameter $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Returns parameter $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }

    /// Returns parameter $b$.
    #[must_use]
    pub const fn b(&self) -> Real {
        self.b
    }

    /// Returns parameter $\eta$.
    #[must_use]
    pub const fn eta(&self) -> Real {
        self.eta
    }

    /// Returns correlation $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Returns the optional yield term structure.
    pub fn term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.term_structure.as_ref()
    }

    /// Evaluates the deterministic shift $\varphi(t)$ fitting the initial term structure.
    pub fn phi(&self, t: Time) -> Result<Real> {
        g2_phi(
            self.term_structure.as_ref(),
            &G2Params {
                a: self.a,
                sigma: self.sigma,
                b: self.b,
                eta: self.eta,
                rho: self.rho,
            },
            t,
            "G2ForwardProcess",
        )
    }

    /// Returns the short rate $r(t) = z_1 + z_2$.
    #[must_use]
    pub const fn short_rate(&self, _t: Time, z1: Real, z2: Real) -> Rate {
        z1 + z2
    }

    fn x_forward_drift(&self, t: Time, t_mat: Time) -> Real {
        let expat = (-self.a * (t_mat - t)).exp();
        let expbt = (-self.b * (t_mat - t)).exp();
        -(self.sigma * self.sigma / self.a) * (1.0 - expat)
            - (self.rho * self.sigma * self.eta / self.b) * (1.0 - expbt)
    }

    fn y_forward_drift(&self, t: Time, t_mat: Time) -> Real {
        let expat = (-self.a * (t_mat - t)).exp();
        let expbt = (-self.b * (t_mat - t)).exp();
        -(self.eta * self.eta / self.b) * (1.0 - expbt)
            - (self.rho * self.sigma * self.eta / self.a) * (1.0 - expat)
    }

    fn mx_t(&self, s: Real, t: Real, t_mat: Real) -> Real {
        let mut m = ((self.sigma * self.sigma) / (self.a * self.a)
            + (self.rho * self.sigma * self.eta) / (self.a * self.b))
            * (1.0 - (-self.a * (t - s)).exp());
        m += -(self.sigma * self.sigma) / (2.0 * self.a * self.a)
            * ((-self.a * (t_mat - t)).exp() - (-self.a * (t_mat + t - 2.0 * s)).exp());
        m += -(self.rho * self.sigma * self.eta) / (self.b * (self.a + self.b))
            * ((-self.b * (t_mat - t)).exp()
                - (-self.b * t_mat - self.a * t + (self.a + self.b) * s).exp());
        m
    }

    fn my_t(&self, s: Real, t: Real, t_mat: Real) -> Real {
        let mut m = ((self.eta * self.eta) / (self.b * self.b)
            + (self.rho * self.sigma * self.eta) / (self.a * self.b))
            * (1.0 - (-self.b * (t - s)).exp());
        m += -(self.eta * self.eta) / (2.0 * self.b * self.b)
            * ((-self.b * (t_mat - t)).exp() - (-self.b * (t_mat + t - 2.0 * s)).exp());
        m += -(self.rho * self.sigma * self.eta) / (self.a * (self.a + self.b))
            * ((-self.a * (t_mat - t)).exp()
                - (-self.a * t_mat - self.b * t + (self.a + self.b) * s).exp());
        m
    }
}

impl ForwardMeasureProcess for G2ForwardProcess {
    fn forward_measure_time(&self) -> Time {
        self.forward_measure_time
    }

    fn set_forward_measure_time(&mut self, t: Time) {
        self.forward_measure_time = t;
    }
}

impl StochasticProcess for G2ForwardProcess {
    fn size(&self) -> Size {
        2
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.x0(), self.y0])
    }

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 2, "G2Forward state vector must have length 2");
        let shift_drift = if self.term_structure.is_some() {
            let h = 1.0e-4;
            let phi_t = self.phi(t)?;
            let phi_th = self.phi(t + h)?;
            let phi_prime = (phi_th - phi_t) / h;
            self.a * phi_t + phi_prime
        } else {
            0.0
        };
        Ok(Array::from_vec(vec![
            self.x_process.drift(t, x[0])
                + self.x_forward_drift(t, self.forward_measure_time)
                + shift_drift,
            self.y_process.drift(t, x[1]) + self.y_forward_drift(t, self.forward_measure_time),
        ]))
    }

    fn diffusion(&self, _t: Time, _x: &Array) -> Result<Matrix> {
        let mut tmp = Matrix::zeros(2, 2);
        tmp[(0, 0)] = self.sigma;
        tmp[(0, 1)] = 0.0;
        tmp[(1, 0)] = self.rho * self.sigma;
        tmp[(1, 1)] = (1.0 - self.rho * self.rho).max(0.0).sqrt() * self.eta;
        Ok(tmp)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        ql_require!(x0.len() == 2, "G2Forward state vector must have length 2");
        let shift_exp = if self.term_structure.is_some() {
            self.phi(t0 + dt)? - self.phi(t0)? * (-self.a * dt).exp()
        } else {
            0.0
        };
        Ok(Array::from_vec(vec![
            self.x_process.expectation(t0, x0[0], dt)
                - self.mx_t(t0, t0 + dt, self.forward_measure_time)
                + shift_exp,
            self.y_process.expectation(t0, x0[1], dt)
                - self.my_t(t0, t0 + dt, self.forward_measure_time),
        ]))
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        g2_std_deviation(
            &self.x_process,
            &self.y_process,
            &G2Params {
                a: self.a,
                sigma: self.sigma,
                b: self.b,
                eta: self.eta,
                rho: self.rho,
            },
            t0,
            x0,
            dt,
        )
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let sigma = self.std_deviation(t0, x0, dt)?;
        Ok(&sigma * sigma.transpose())
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}
