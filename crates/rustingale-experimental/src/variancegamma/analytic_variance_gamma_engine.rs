//! Variance-gamma engine for European options by integration
//! (`ql/experimental/variancegamma/analyticvariancegammaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, QlError, Real, Result, StrikedPayoff, Time, ql_require};
use rustingale_engines::BlackCalculator;
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::GammaFunction;
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_time::ExerciseType;

use super::VarianceGammaProcess;

/// Where C++ splits the integral, as the density can be singular at 0.
const SPLIT: Real = 0.1;
const MAX_EVALUATIONS: usize = 2000;

/// Prices European options under a [`VarianceGammaProcess`] as the average of
/// Black-Scholes prices over the gamma-distributed clock
/// (`QuantLib::VarianceGammaEngine`). Only the value is provided.
///
/// Deviations from C++:
/// - The density of the clock is computed in logs, and the range of
///   integration always covers its mean. C++ stops at $15\sqrt{\nu t}$, short
///   of the mean $t$ if $\nu < t/225$, and fails there.
/// - For $t < \nu$ the density is infinite at 0; a change of variable removes
///   the singularity. C++ integrates over it with a fixed rule and misses
///   part of the mass: in its own test `testSingularityAtZero`, which does
///   not check the price, it gives 1.806 instead of 2.360.
/// - An option expiring on the reference date is worth its payoff.
#[derive(Debug, Clone)]
pub struct VarianceGammaEngine {
    process: Arc<VarianceGammaProcess>,
    absolute_error: Real,
}

impl VarianceGammaEngine {
    /// C++'s default accuracy of the integration.
    pub const DEFAULT_ABSOLUTE_ERROR: Real = 1.0e-5;

    /// Engine for `process`.
    pub const fn new(process: Arc<VarianceGammaProcess>) -> Self {
        Self {
            process,
            absolute_error: Self::DEFAULT_ABSOLUTE_ERROR,
        }
    }

    /// Sets the accuracy of the integration.
    ///
    /// # Errors
    /// Returns an error if `absolute_error` is not positive.
    pub fn with_absolute_error(mut self, absolute_error: Real) -> Result<Self> {
        ql_require!(absolute_error > 0.0, "absolute error must be positive");
        self.absolute_error = absolute_error;
        Ok(self)
    }
}

/// Black-Scholes price given the clock, times the density of the clock.
struct Integrand<'a> {
    payoff: &'a StrikedPayoff,
    /// The factors of the forward that do not depend on the clock.
    forward: Real,
    discount: Real,
    sigma: Real,
    nu: Real,
    /// Growth of the forward per unit of the clock.
    growth: Real,
    /// Shape $t/\nu$ of the gamma distribution.
    shape: Real,
    /// Log of the normalization of the density.
    log_norm: Real,
}

impl Integrand<'_> {
    /// Black-Scholes price if the clock shows `x`; NaN if it cannot be
    /// computed, which the caller reports.
    fn price(&self, x: Real) -> Real {
        let forward = (self.forward * (self.growth * x).exp()).max(Real::MIN_POSITIVE);
        BlackCalculator::with_payoff(self.payoff, forward, self.sigma * x.sqrt(), self.discount)
            .map_or(Real::NAN, |black| black.value())
    }

    fn at(&self, x: Real) -> Real {
        let log_density = (self.shape - 1.0) * x.ln() - x / self.nu - self.log_norm;
        self.price(x) * log_density.exp()
    }

    /// The integrand in $u = x^a$, $a = t/\nu \le 1$, regular at 0.
    fn at_power(&self, u: Real) -> Real {
        let x = u.powf(1.0 / self.shape);
        self.price(x) * (-x / self.nu - self.log_norm).exp() / self.shape
    }
}

impl PricingEngine<VanillaOption> for VarianceGammaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        const MAX_TAIL_ITERS: usize = 10_000;
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = exercise.last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(OptionResults::expired());
        }
        let s0 = process.s0().value()?;
        ql_require!(s0 > 0.0, "negative or null underlying given");
        let t: Time = risk_free
            .day_counter()
            .year_fraction(risk_free.reference_date(), maturity);
        if t <= 0.0 {
            return Ok(OptionResults::from_value(option.payoff().value(s0)));
        }
        let discount = risk_free.discount(maturity, false)?;
        let dividend_discount = process.dividend_yield().discount(maturity, false)?;

        let (sigma, nu) = (process.sigma(), process.nu());
        let shape = t / nu;
        let integrand = Integrand {
            payoff: option.payoff(),
            forward: s0 * dividend_discount / discount * (process.martingale_drift() * t).exp(),
            discount,
            sigma,
            nu,
            growth: process.theta() + 0.5 * sigma * sigma,
            shape,
            log_norm: GammaFunction.log_value(shape)? + shape * nu.ln(),
        };

        let deviation = (nu * t).sqrt();
        let mut upper = t + 15.0 * deviation;
        let mut tail_converged = false;
        for _ in 0..MAX_TAIL_ITERS {
            if integrand.at(upper).abs() <= self.absolute_error * 1.0e-4 {
                tail_converged = true;
                break;
            }
            upper *= 1.5;
            if !upper.is_finite() {
                return Err(QlError::NotConverged(
                    "variance-gamma tail upper limit overflowed".into(),
                ));
            }
        }
        if !tail_converged {
            return Err(QlError::NotConverged(
                "variance-gamma tail upper limit exceeded max iterations".into(),
            ));
        }

        // Narrow intervals around the mean, so that the rule cannot miss a
        // concentrated density.
        let mut nodes = vec![SPLIT, t - 6.0 * deviation, t, t + 6.0 * deviation, upper];
        nodes.retain(|&x| x > 0.0 && x <= upper);
        nodes.sort_by(Real::total_cmp);
        nodes.dedup();

        let integrator = GaussLobattoIntegral::with_defaults(MAX_EVALUATIONS, self.absolute_error)?;
        let first = nodes[0];
        let mut value = if shape <= 1.0 {
            integrator.integrate(&|u| integrand.at_power(u), 0.0, first.powf(shape))?
        } else {
            integrator.integrate(&|x| integrand.at(x), 0.0, first)?
        };
        for interval in nodes.windows(2) {
            value += integrator.integrate(&|x| integrand.at(x), interval[0], interval[1])?;
        }
        ql_require!(value.is_finite(), "the integral does not converge");
        Ok(OptionResults::from_value(value))
    }
}
