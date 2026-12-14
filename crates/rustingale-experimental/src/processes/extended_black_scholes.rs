//! Black-Scholes process with a choice of schemes
//! (`ql/experimental/processes/extendedblackscholesprocess.{hpp,cpp}`).

use rustingale_core::{Compounding, Rate, Real, Result, Time};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Date, Frequency};

/// Relative distance between the prices that give the slope of a volatility.
const LOG_PRICE_STEP: Real = 1e-4;

/// How an [`ExtendedBlackScholesMertonProcess`] moves over a time step
/// (`QuantLib::ExtendedBlackScholesMertonProcess::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[non_exhaustive]
pub enum ExtendedBlackScholesDiscretization {
    /// Euler's scheme on the logarithm of the price.
    Euler,
    /// Milstein's scheme on the logarithm of the price, which adds
    /// `sigma sigma' (dw^2 - 1) dt / 2` to Euler's, with the slope of the
    /// volatility against the logarithm. C++ has the volatility in place of
    /// its slope, which is the term for the price itself: it adds an error to
    /// steps that are exact without it.
    #[default]
    Milstein,
    /// The average of the drift and the diffusion at the two ends of the
    /// step, with the drift corrected for the slope of the diffusion.
    PredictorCorrector,
}

/// Black-Scholes-Merton process whose diffusion is the Black volatility to
/// the current time, at the strike equal to the current price
/// (`QuantLib::ExtendedBlackScholesMertonProcess`).
///
/// This is the local volatility only if the surface is flat.
///
/// # Errors in evolution
/// Values are NaN if the market data cannot give them, as in
/// [`GeneralizedBlackScholesProcess`], whose `try_` methods say why.
#[derive(Debug, Clone)]
pub struct ExtendedBlackScholesMertonProcess {
    process: GeneralizedBlackScholesProcess,
    discretization: ExtendedBlackScholesDiscretization,
}

impl ExtendedBlackScholesMertonProcess {
    /// The process on the market data of `process`, with the given scheme.
    pub const fn new(
        process: GeneralizedBlackScholesProcess,
        discretization: ExtendedBlackScholesDiscretization,
    ) -> Self {
        Self {
            process,
            discretization,
        }
    }

    /// The process that has the market data.
    pub const fn inner(&self) -> &GeneralizedBlackScholesProcess {
        &self.process
    }

    /// The scheme.
    pub const fn discretization(&self) -> ExtendedBlackScholesDiscretization {
        self.discretization
    }

    /// Fallible version of [`StochasticProcess1D::diffusion`].
    ///
    /// # Errors
    /// Returns an error if the volatility cannot be read.
    pub fn try_diffusion(&self, t: Time, x: Real) -> Result<Real> {
        self.process.black_volatility().black_vol_time(t, x, true)
    }

    /// Fallible version of [`StochasticProcess1D::drift`].
    ///
    /// # Errors
    /// Returns an error if a rate or the volatility cannot be read.
    pub fn try_drift(&self, t: Time, x: Real) -> Result<Real> {
        let sigma = self.try_diffusion(t, x)?;
        Ok(self.carry(t, t + 0.0001)? - 0.5 * sigma * sigma)
    }

    /// Fallible version of [`StochasticProcess1D::evolve`].
    ///
    /// # Errors
    /// Returns an error if a rate or the volatility cannot be read.
    pub fn try_evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Result<Real> {
        let drift = self.try_drift(t0, x0)?;
        let sigma = self.try_diffusion(t0, x0)?;
        // C++ leaves half the variance out of the drift here, and only works
        // if the volatility doesn't depend on the strike
        let euler = drift * dt + sigma * dt.sqrt() * dw;
        let step = match self.discretization {
            ExtendedBlackScholesDiscretization::Euler => euler,
            ExtendedBlackScholesDiscretization::Milstein => {
                euler + 0.5 * sigma * self.slope(t0, x0)? * (dw * dw - 1.0) * dt
            }
            ExtendedBlackScholesDiscretization::PredictorCorrector => {
                let predictor = self.apply(x0, euler);
                let end_drift = self.try_drift(t0 + dt, predictor)?;
                let end_sigma = self.try_diffusion(t0 + dt, predictor)?;
                // a diffusion averaged over the step moves the mean by half
                // its product with its slope, which the drift must take back
                let start = drift - 0.5 * sigma * self.slope(t0, x0)?;
                let end = end_drift - 0.5 * end_sigma * self.slope(t0 + dt, predictor)?;
                Real::midpoint(start, end) * dt + Real::midpoint(sigma, end_sigma) * dt.sqrt() * dw
            }
        };
        Ok(self.apply(x0, step))
    }

    /// Slope of the diffusion in the logarithm of the price.
    fn slope(&self, t: Time, x: Real) -> Result<Real> {
        let up = self.try_diffusion(t, x * LOG_PRICE_STEP.exp())?;
        let down = self.try_diffusion(t, x * (-LOG_PRICE_STEP).exp())?;
        Ok((up - down) / (2.0 * LOG_PRICE_STEP))
    }

    /// Risk-free rate less dividend yield between two times.
    fn carry(&self, start: Time, end: Time) -> Result<Rate> {
        let rate = |curve: &std::sync::Arc<dyn rustingale_termstructures::YieldTermStructure>| {
            curve
                .forward_rate_time(
                    start,
                    end,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    true,
                )
                .map(|rate| rate.rate())
        };
        Ok(rate(self.process.risk_free_rate())? - rate(self.process.dividend_yield())?)
    }
}

impl StochasticProcess1D for ExtendedBlackScholesMertonProcess {
    fn x0(&self) -> Real {
        self.process.x0()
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

    /// The forward price, which doesn't depend on the volatility.
    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.carry(t0, t0 + dt)
            .map_or(Real::NAN, |carry| x0 * (carry * dt).exp())
    }

    fn evolve(&self, t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        self.try_evolve(t0, x0, dt, dw).unwrap_or(Real::NAN)
    }

    fn time(&self, date: Date) -> Result<Time> {
        self.process.time(date)
    }
}
