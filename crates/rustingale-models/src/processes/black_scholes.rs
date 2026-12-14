//! Black-Scholes, Geometric Brownian Motion, and Merton-76 stochastic processes.
//!
//! Mirrors `ql/processes/geometricbrownianprocess.{hpp,cpp}`,
//! `ql/processes/blackscholesprocess.{hpp,cpp}`, and
//! `ql/processes/merton76process.{hpp,cpp}`.

use rustingale_core::{Compounding, QlError, Quote, Real, Result, Time, ql_require};
use rustingale_methods::stochastic_process::{
    Discretization1D, EulerDiscretization, StochasticProcess1D,
};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTermStructure, LocalConstantVol, LocalVolCurve,
    LocalVolSurface, LocalVolTermStructure,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Frequency};
use std::sync::Arc;

/// Geometric Brownian motion process (`QuantLib::GeometricBrownianMotionProcess`).
///
/// Describes the stochastic process governed by
/// $dS(t, S) = \mu S\,dt + \sigma S\,dW_t$.
#[derive(Clone)]
pub struct GeometricBrownianMotionProcess {
    initial_value: Real,
    mue: Real,
    sigma: Real,
    discretization: Arc<dyn Discretization1D>,
}

impl std::fmt::Debug for GeometricBrownianMotionProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeometricBrownianMotionProcess")
            .field("initial_value", &self.initial_value)
            .field("mue", &self.mue)
            .field("sigma", &self.sigma)
            .finish_non_exhaustive()
    }
}

impl GeometricBrownianMotionProcess {
    /// Creates a `GeometricBrownianMotionProcess` with default [`EulerDiscretization`].
    pub fn new(initial_value: Real, mue: Real, sigma: Real) -> Self {
        Self::with_discretization(initial_value, mue, sigma, Arc::new(EulerDiscretization))
    }

    /// Creates a `GeometricBrownianMotionProcess` with a custom [`Discretization1D`].
    pub fn with_discretization(
        initial_value: Real,
        mue: Real,
        sigma: Real,
        discretization: Arc<dyn Discretization1D>,
    ) -> Self {
        Self {
            initial_value,
            mue,
            sigma,
            discretization,
        }
    }

    /// Returns the initial asset level $S_0$.
    #[must_use]
    pub const fn initial_value(&self) -> Real {
        self.initial_value
    }

    /// Returns the drift parameter $\mu$.
    #[must_use]
    pub const fn mue(&self) -> Real {
        self.mue
    }

    /// Returns the volatility parameter $\sigma$.
    #[must_use]
    pub const fn sigma(&self) -> Real {
        self.sigma
    }
}

impl StochasticProcess1D for GeometricBrownianMotionProcess {
    fn x0(&self) -> Real {
        self.initial_value
    }

    fn drift(&self, _t: Time, x: Real) -> Real {
        self.mue * x
    }

    fn diffusion(&self, _t: Time, x: Real) -> Real {
        self.sigma * x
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

/// Generalized Black-Scholes stochastic process (`QuantLib::GeneralizedBlackScholesProcess`).
///
/// Describes the stochastic process $S$ governed by
/// $$d\ln S(t) = \left(r(t) - q(t) - \frac{\sigma(t, S)^2}{2}\right) dt + \sigma\,dW_t.$$
///
/// While the public interface is expressed in terms of $S$, internal increments
/// operate in $\ln S$.
#[derive(Clone)]
pub struct GeneralizedBlackScholesProcess {
    x0: Arc<dyn Quote>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    risk_free_rate: Arc<dyn YieldTermStructure>,
    black_volatility: Arc<dyn BlackVolTermStructure>,
    local_volatility: Arc<dyn LocalVolTermStructure>,
    discretization: Arc<dyn Discretization1D>,
    force_discretization: bool,
    is_strike_independent: bool,
}

impl std::fmt::Debug for GeneralizedBlackScholesProcess {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GeneralizedBlackScholesProcess")
            .field("x0", &self.x0.value().ok())
            .field("force_discretization", &self.force_discretization)
            .field("is_strike_independent", &self.is_strike_independent)
            .finish_non_exhaustive()
    }
}

impl GeneralizedBlackScholesProcess {
    /// Creates a `GeneralizedBlackScholesProcess` deriving local volatility from `black_vol_ts`
    /// via [`LocalVolSurface`] and using [`EulerDiscretization`].
    pub fn new(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
    ) -> Self {
        Self::with_discretization(
            x0,
            dividend_ts,
            risk_free_ts,
            black_vol_ts,
            Arc::new(EulerDiscretization),
            false,
        )
    }

    /// Creates a `GeneralizedBlackScholesProcess` with an explicit [`Discretization1D`] and
    /// `force_discretization` flag.
    pub fn with_discretization(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
        discretization: Arc<dyn Discretization1D>,
        force_discretization: bool,
    ) -> Self {
        let local_volatility: Arc<dyn LocalVolTermStructure> =
            Arc::new(LocalVolSurface::with_quote(
                Arc::clone(&black_vol_ts),
                Arc::clone(&risk_free_ts),
                Arc::clone(&dividend_ts),
                Arc::clone(&x0),
            ));
        Self {
            x0,
            dividend_yield: dividend_ts,
            risk_free_rate: risk_free_ts,
            black_volatility: black_vol_ts,
            local_volatility,
            discretization,
            force_discretization,
            is_strike_independent: false,
        }
    }

    /// Creates a `GeneralizedBlackScholesProcess` from a [`BlackConstantVol`],
    /// enabling exact strike-independent local volatility and variance integration.
    pub fn with_constant_vol(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol: Arc<BlackConstantVol>,
    ) -> Result<Self> {
        let spot = x0.value()?;
        let vol = black_vol.black_vol_time(0.0, spot, true)?;
        let local_volatility: Arc<dyn LocalVolTermStructure> = Arc::new(LocalConstantVol::new(
            black_vol.reference_date(),
            vol,
            black_vol.day_counter().clone(),
        ));
        Ok(Self {
            x0,
            dividend_yield: dividend_ts,
            risk_free_rate: risk_free_ts,
            black_volatility: black_vol,
            local_volatility,
            discretization: Arc::new(EulerDiscretization),
            force_discretization: false,
            is_strike_independent: true,
        })
    }

    /// Creates a `GeneralizedBlackScholesProcess` from a [`BlackVarianceCurve`],
    /// using [`LocalVolCurve`] and strike-independent variance integration.
    pub fn with_variance_curve(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_curve: Arc<BlackVarianceCurve>,
    ) -> Self {
        let local_volatility: Arc<dyn LocalVolTermStructure> =
            Arc::new(LocalVolCurve::new(Arc::clone(&black_vol_curve)));
        Self {
            x0,
            dividend_yield: dividend_ts,
            risk_free_rate: risk_free_ts,
            black_volatility: black_vol_curve,
            local_volatility,
            discretization: Arc::new(EulerDiscretization),
            force_discretization: false,
            is_strike_independent: true,
        }
    }

    /// Creates a `GeneralizedBlackScholesProcess` with an externally supplied
    /// [`LocalVolTermStructure`].
    pub fn with_local_vol(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
        local_vol_ts: Arc<dyn LocalVolTermStructure>,
    ) -> Self {
        Self {
            x0,
            dividend_yield: dividend_ts,
            risk_free_rate: risk_free_ts,
            black_volatility: black_vol_ts,
            local_volatility: local_vol_ts,
            discretization: Arc::new(EulerDiscretization),
            force_discretization: false,
            is_strike_independent: false,
        }
    }

    /// Sets the `force_discretization` flag.
    #[must_use]
    pub const fn force_discretization(mut self, force: bool) -> Self {
        self.force_discretization = force;
        self
    }

    /// Whether the Black volatility is known not to depend on the strike.
    pub const fn is_strike_independent(&self) -> bool {
        self.is_strike_independent
    }

    /// Marks whether the Black volatility surface is strike-independent.
    #[must_use]
    pub const fn strike_independent(mut self, strike_independent: bool) -> Self {
        self.is_strike_independent = strike_independent;
        self
    }

    /// Replaces the 1-D discretization scheme.
    #[must_use]
    pub fn with_scheme(mut self, discretization: Arc<dyn Discretization1D>) -> Self {
        self.discretization = discretization;
        self
    }

    /// Fallible version of [`StochasticProcess1D::drift`].
    pub fn try_drift(&self, t: Time, x: Real) -> Result<Real> {
        let sigma = self.try_diffusion(t, x)?;
        let t1 = t + 0.0001;
        let r = self
            .risk_free_rate
            .forward_rate_time(t, t1, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        let q = self
            .dividend_yield
            .forward_rate_time(t, t1, Compounding::Continuous, Frequency::NoFrequency, true)?
            .rate();
        Ok(r - q - 0.5 * sigma * sigma)
    }

    /// Fallible version of [`StochasticProcess1D::diffusion`].
    pub fn try_diffusion(&self, t: Time, x: Real) -> Result<Real> {
        self.local_volatility.local_vol_time(t, x, true)
    }

    /// Fallible version of [`StochasticProcess1D::expectation`].
    pub fn try_expectation(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        if self.is_strike_independent && !self.force_discretization {
            let r = self
                .risk_free_rate
                .forward_rate_time(
                    t0,
                    t0 + dt,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    true,
                )?
                .rate();
            let q = self
                .dividend_yield
                .forward_rate_time(
                    t0,
                    t0 + dt,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    true,
                )?
                .rate();
            Ok(x0 * (dt * (r - q)).exp())
        } else {
            Err(QlError::InvalidOperation(
                "expectation not implemented for strike-dependent or discretized Black-Scholes process"
                    .to_string(),
            ))
        }
    }

    /// Fallible version of [`StochasticProcess1D::variance`].
    pub fn try_variance(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        if self.is_strike_independent && !self.force_discretization {
            let v_end = self
                .black_volatility
                .black_variance_time(t0 + dt, 0.01, true)?;
            let v_start = self.black_volatility.black_variance_time(t0, 0.01, true)?;
            Ok(v_end - v_start)
        } else {
            self.discretization.variance(self, t0, x0, dt)
        }
    }

    /// Fallible version of [`StochasticProcess1D::std_deviation`].
    pub fn try_std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Result<Real> {
        if self.is_strike_independent && !self.force_discretization {
            let var = self.try_variance(t0, x0, dt)?;
            ql_require!(
                var >= 0.0,
                "negative variance ({var}) in GeneralizedBlackScholesProcess"
            );
            Ok(var.sqrt())
        } else {
            self.discretization.diffusion(self, t0, x0, dt)
        }
    }

    /// Fallible version of [`StochasticProcess1D::evolve`].
    pub fn try_evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Result<Real> {
        if self.is_strike_independent && !self.force_discretization {
            let var = self.try_variance(t0, x0, dt)?;
            let r = self
                .risk_free_rate
                .forward_rate_time(
                    t0,
                    t0 + dt,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    true,
                )?
                .rate();
            let q = self
                .dividend_yield
                .forward_rate_time(
                    t0,
                    t0 + dt,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    true,
                )?
                .rate();
            let drift = (r - q) * dt - 0.5 * var;
            Ok(self.apply(x0, var.max(0.0).sqrt() * dw + drift))
        } else {
            let drift = self.discretization.drift(self, t0, x0, dt)?;
            let std_dev = self.try_std_deviation(t0, x0, dt)?;
            Ok(self.apply(x0, drift + std_dev * dw))
        }
    }

    /// Returns the state variable quote $S_0$.
    pub fn state_variable(&self) -> &Arc<dyn Quote> {
        &self.x0
    }

    /// Returns the dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.dividend_yield
    }

    /// Returns the risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.risk_free_rate
    }

    /// Returns the Black volatility term structure.
    pub fn black_volatility(&self) -> &Arc<dyn BlackVolTermStructure> {
        &self.black_volatility
    }

    /// Returns the local volatility term structure.
    pub fn local_volatility(&self) -> &Arc<dyn LocalVolTermStructure> {
        &self.local_volatility
    }
}

impl StochasticProcess1D for GeneralizedBlackScholesProcess {
    fn x0(&self) -> Real {
        self.x0.value().unwrap_or(Real::NAN)
    }

    fn drift(&self, t: Time, x: Real) -> Real {
        self.try_drift(t, x).unwrap_or(Real::NAN)
    }

    fn diffusion(&self, t: Time, x: Real) -> Real {
        self.try_diffusion(t, x).unwrap_or(Real::NAN)
    }

    fn apply(&self, x0: Real, dx: Real) -> Real {
        x0 * dx.exp()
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

    fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        self.try_evolve(t0, x0, dt, dw).unwrap_or(Real::NAN)
    }

    fn time(&self, date: Date) -> Result<Time> {
        Ok(self
            .risk_free_rate
            .day_counter()
            .year_fraction(self.risk_free_rate.reference_date(), date))
    }
}

macro_rules! delegate_gbsm_methods {
    ($name:ident) => {
        impl $name {
            /// Returns a reference to the underlying [`GeneralizedBlackScholesProcess`].
            pub const fn inner(&self) -> &GeneralizedBlackScholesProcess {
                &self.inner
            }

            /// Consumes `self` and returns the underlying [`GeneralizedBlackScholesProcess`].
            pub fn into_inner(self) -> GeneralizedBlackScholesProcess {
                self.inner
            }

            /// Sets the `force_discretization` flag.
            #[must_use]
            pub fn force_discretization(mut self, force: bool) -> Self {
                self.inner = self.inner.force_discretization(force);
                self
            }

            /// Marks whether the Black volatility surface is strike-independent.
            #[must_use]
            pub fn strike_independent(mut self, strike_independent: bool) -> Self {
                self.inner = self.inner.strike_independent(strike_independent);
                self
            }

            /// Replaces the 1-D discretization scheme.
            #[must_use]
            pub fn with_scheme(mut self, discretization: Arc<dyn Discretization1D>) -> Self {
                self.inner = self.inner.with_scheme(discretization);
                self
            }

            /// Returns the state variable quote $S_0$.
            pub fn state_variable(&self) -> &Arc<dyn Quote> {
                self.inner.state_variable()
            }

            /// Returns the dividend yield term structure.
            pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
                self.inner.dividend_yield()
            }

            /// Returns the risk-free rate term structure.
            pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
                self.inner.risk_free_rate()
            }

            /// Returns the Black volatility term structure.
            pub fn black_volatility(&self) -> &Arc<dyn BlackVolTermStructure> {
                self.inner.black_volatility()
            }

            /// Returns the local volatility term structure.
            pub fn local_volatility(&self) -> &Arc<dyn LocalVolTermStructure> {
                self.inner.local_volatility()
            }
        }

        impl StochasticProcess1D for $name {
            fn x0(&self) -> Real {
                self.inner.x0()
            }

            fn drift(&self, t: Time, x: Real) -> Real {
                self.inner.drift(t, x)
            }

            fn diffusion(&self, t: Time, x: Real) -> Real {
                self.inner.diffusion(t, x)
            }

            fn apply(&self, x0: Real, dx: Real) -> Real {
                self.inner.apply(x0, dx)
            }

            fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
                self.inner.expectation(t0, x0, dt)
            }

            fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
                self.inner.std_deviation(t0, x0, dt)
            }

            fn variance(&self, t0: Time, x0: Real, dt: Time) -> Real {
                self.inner.variance(t0, x0, dt)
            }

            fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
                self.inner.evolve(t0, x0, dt, dw)
            }

            fn time(&self, date: Date) -> Result<Time> {
                self.inner.time(date)
            }
        }
    };
}

/// Black-Scholes (1973) stochastic process without dividends (`QuantLib::BlackScholesProcess`).
///
/// Describes the stochastic process $S$ governed by
/// $$d\ln S(t) = \left(r(t) - \frac{\sigma(t, S)^2}{2}\right) dt + \sigma\,dW_t.$$
#[derive(Debug, Clone)]
pub struct BlackScholesProcess {
    inner: GeneralizedBlackScholesProcess,
}

impl BlackScholesProcess {
    /// Creates a `BlackScholesProcess` with zero dividend yield.
    pub fn new(
        x0: Arc<dyn Quote>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
    ) -> Result<Self> {
        let zero_div = Arc::new(FlatForward::continuous(
            risk_free_ts.reference_date(),
            0.0,
            DayCounter::new(Actual365Fixed::new()),
        )?);
        Ok(Self {
            inner: GeneralizedBlackScholesProcess::new(x0, zero_div, risk_free_ts, black_vol_ts),
        })
    }

    /// Creates a `BlackScholesProcess` from a [`BlackConstantVol`].
    pub fn with_constant_vol(
        x0: Arc<dyn Quote>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol: Arc<BlackConstantVol>,
    ) -> Result<Self> {
        let zero_div = Arc::new(FlatForward::continuous(
            risk_free_ts.reference_date(),
            0.0,
            DayCounter::new(Actual365Fixed::new()),
        )?);
        Ok(Self {
            inner: GeneralizedBlackScholesProcess::with_constant_vol(
                x0,
                zero_div,
                risk_free_ts,
                black_vol,
            )?,
        })
    }
}

delegate_gbsm_methods!(BlackScholesProcess);

/// Merton (1973) extension to Black-Scholes with continuous dividend yield
/// (`QuantLib::BlackScholesMertonProcess`).
#[derive(Debug, Clone)]
pub struct BlackScholesMertonProcess {
    inner: GeneralizedBlackScholesProcess,
}

impl BlackScholesMertonProcess {
    /// Creates a `BlackScholesMertonProcess`.
    pub fn new(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
    ) -> Self {
        Self {
            inner: GeneralizedBlackScholesProcess::new(x0, dividend_ts, risk_free_ts, black_vol_ts),
        }
    }

    /// Creates a `BlackScholesMertonProcess` from a [`BlackConstantVol`].
    pub fn with_constant_vol(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol: Arc<BlackConstantVol>,
    ) -> Result<Self> {
        Ok(Self {
            inner: GeneralizedBlackScholesProcess::with_constant_vol(
                x0,
                dividend_ts,
                risk_free_ts,
                black_vol,
            )?,
        })
    }

    /// Creates a `BlackScholesMertonProcess` from a [`BlackVarianceCurve`].
    pub fn with_variance_curve(
        x0: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_curve: Arc<BlackVarianceCurve>,
    ) -> Self {
        Self {
            inner: GeneralizedBlackScholesProcess::with_variance_curve(
                x0,
                dividend_ts,
                risk_free_ts,
                black_vol_curve,
            ),
        }
    }
}

delegate_gbsm_methods!(BlackScholesMertonProcess);

/// Black (1976) forward/futures stochastic process (`QuantLib::BlackProcess`).
///
/// Describes the stochastic process $S$ governed by
/// $$d\ln S(t) = -\frac{\sigma(t, S)^2}{2}\,dt + \sigma\,dW_t.$$
#[derive(Debug, Clone)]
pub struct BlackProcess {
    inner: GeneralizedBlackScholesProcess,
}

impl BlackProcess {
    /// Creates a `BlackProcess` setting dividend yield equal to `risk_free_ts`.
    pub fn new(
        x0: Arc<dyn Quote>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
    ) -> Self {
        Self {
            inner: GeneralizedBlackScholesProcess::new(
                x0,
                Arc::clone(&risk_free_ts),
                risk_free_ts,
                black_vol_ts,
            ),
        }
    }

    /// Creates a `BlackProcess` from a [`BlackConstantVol`].
    pub fn with_constant_vol(
        x0: Arc<dyn Quote>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol: Arc<BlackConstantVol>,
    ) -> Result<Self> {
        Ok(Self {
            inner: GeneralizedBlackScholesProcess::with_constant_vol(
                x0,
                Arc::clone(&risk_free_ts),
                risk_free_ts,
                black_vol,
            )?,
        })
    }
}

delegate_gbsm_methods!(BlackProcess);

/// Garman-Kohlhagen (1983) FX stochastic process (`QuantLib::GarmanKohlagenProcess`).
#[derive(Debug, Clone)]
pub struct GarmanKohlagenProcess {
    inner: GeneralizedBlackScholesProcess,
}

impl GarmanKohlagenProcess {
    /// Creates a `GarmanKohlagenProcess` with foreign and domestic risk-free curves.
    pub fn new(
        x0: Arc<dyn Quote>,
        foreign_risk_free_ts: Arc<dyn YieldTermStructure>,
        domestic_risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
    ) -> Self {
        Self {
            inner: GeneralizedBlackScholesProcess::new(
                x0,
                foreign_risk_free_ts,
                domestic_risk_free_ts,
                black_vol_ts,
            ),
        }
    }

    /// Creates a `GarmanKohlagenProcess` from a [`BlackConstantVol`].
    pub fn with_constant_vol(
        x0: Arc<dyn Quote>,
        foreign_risk_free_ts: Arc<dyn YieldTermStructure>,
        domestic_risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol: Arc<BlackConstantVol>,
    ) -> Result<Self> {
        Ok(Self {
            inner: GeneralizedBlackScholesProcess::with_constant_vol(
                x0,
                foreign_risk_free_ts,
                domestic_risk_free_ts,
                black_vol,
            )?,
        })
    }
}

delegate_gbsm_methods!(GarmanKohlagenProcess);

/// Merton-76 jump-diffusion process (`QuantLib::Merton76Process`).
#[derive(Clone)]
pub struct Merton76Process {
    black_process: BlackScholesMertonProcess,
    jump_intensity: Arc<dyn Quote>,
    log_mean_jump: Arc<dyn Quote>,
    log_jump_volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for Merton76Process {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Merton76Process")
            .field("x0", &self.x0())
            .field("jump_intensity", &self.jump_intensity.value().ok())
            .field("log_mean_jump", &self.log_mean_jump.value().ok())
            .field(
                "log_jump_volatility",
                &self.log_jump_volatility.value().ok(),
            )
            .finish_non_exhaustive()
    }
}

impl Merton76Process {
    /// Creates a `Merton76Process` combining a Black-Scholes-Merton diffusion with
    /// log-normal Poisson jumps.
    pub fn new(
        state_variable: Arc<dyn Quote>,
        dividend_ts: Arc<dyn YieldTermStructure>,
        risk_free_ts: Arc<dyn YieldTermStructure>,
        black_vol_ts: Arc<dyn BlackVolTermStructure>,
        jump_intensity: Arc<dyn Quote>,
        log_mean_jump: Arc<dyn Quote>,
        log_jump_volatility: Arc<dyn Quote>,
    ) -> Self {
        Self {
            black_process: BlackScholesMertonProcess::new(
                state_variable,
                dividend_ts,
                risk_free_ts,
                black_vol_ts,
            ),
            jump_intensity,
            log_mean_jump,
            log_jump_volatility,
        }
    }

    /// Replaces the 1-D discretization scheme on the underlying diffusion process.
    #[must_use]
    pub fn with_scheme(mut self, discretization: Arc<dyn Discretization1D>) -> Self {
        self.black_process = self.black_process.with_scheme(discretization);
        self
    }

    /// Fallible drift placeholder matching QuantLib C++ (`Merton76Process` does not implement drift).
    pub fn try_drift(&self, _t: Time, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Merton76Process does not implement drift".to_string(),
        ))
    }

    /// Fallible diffusion placeholder matching QuantLib C++ (`Merton76Process` does not implement diffusion).
    pub fn try_diffusion(&self, _t: Time, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Merton76Process does not implement diffusion".to_string(),
        ))
    }

    /// Fallible apply placeholder matching QuantLib C++ (`Merton76Process` does not implement apply).
    pub fn try_apply(&self, _x0: Real, _dx: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Merton76Process does not implement apply".to_string(),
        ))
    }

    /// Returns the state variable quote $S_0$.
    pub fn state_variable(&self) -> &Arc<dyn Quote> {
        self.black_process.state_variable()
    }

    /// Returns the dividend yield term structure.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        self.black_process.dividend_yield()
    }

    /// Returns the risk-free rate term structure.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        self.black_process.risk_free_rate()
    }

    /// Returns the Black volatility term structure.
    pub fn black_volatility(&self) -> &Arc<dyn BlackVolTermStructure> {
        self.black_process.black_volatility()
    }

    /// Returns the jump intensity quote $\lambda$.
    pub fn jump_intensity(&self) -> &Arc<dyn Quote> {
        &self.jump_intensity
    }

    /// Returns the mean log-jump size quote $\mu_J$.
    pub fn log_mean_jump(&self) -> &Arc<dyn Quote> {
        &self.log_mean_jump
    }

    /// Returns the log-jump volatility quote $\sigma_J$.
    pub fn log_jump_volatility(&self) -> &Arc<dyn Quote> {
        &self.log_jump_volatility
    }
}

impl StochasticProcess1D for Merton76Process {
    fn x0(&self) -> Real {
        self.black_process.x0()
    }

    fn drift(&self, _t: Time, _x: Real) -> Real {
        Real::NAN
    }

    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        Real::NAN
    }

    fn apply(&self, _x0: Real, _dx: Real) -> Real {
        Real::NAN
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.black_process.time(date)
    }
}
