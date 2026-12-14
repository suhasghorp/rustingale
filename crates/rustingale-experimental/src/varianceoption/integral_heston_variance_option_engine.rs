//! Heston engine for variance options (`ql/experimental/varianceoption/
//! integralhestonvarianceoptionengine.{hpp,cpp}`).

use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedPayoff, StrikedTypePayoff,
    Time, ql_require,
};
use rustingale_instruments::{Instrument, OptionResults, PricingEngine};
use rustingale_math::FastFourierTransform;
use rustingale_models::processes::HestonProcess;

use super::VarianceOption;

/// Spacing of the frequencies for calls, the one of C++: sqrt(2 pi) / 256.
const CALL_STEP: Real = 0.009_791_516_697_777_345;
/// Positive frequencies taken at least, as many as in C++, and at most.
const MIN_CALL_POINTS: Size = 256 * 256 / 2;
const MAX_CALL_POINTS: Size = 1 << 24;
/// Estimate of what is left beyond the last frequency.
const CALL_ACCURACY: Real = 1.0e-10;

/// Prices options on the integrated Heston variance by inverting its
/// characteristic function (`QuantLib::IntegralHestonVarianceOptionEngine`),
/// as described in <http://www.econ.univpm.it/recchioni/finance/w4/>. Only
/// the value is provided.
///
/// Calls are integrated with an accuracy of many digits. For any other
/// payoff the density of the variance is computed on a grid and the payoff
/// summed over it, as in C++; with C++'s 4096 points, the variances are 0.04
/// apart and the kink of the payoff makes an error of that step squared:
/// 0.2% for the put of C++'s test. [`Self::with_grid_points`] reduces it. If
/// accuracy matters, price a put from the call by parity.
///
/// Deviations from C++:
/// - C++ refuses processes with a dividend yield; the integrated variance
///   does not depend on it, and here it is ignored.
/// - For calls, frequencies are added until the rest is negligible. C++ stops
///   at 321 and, if the imaginary part of the sum then exceeds 1e-12, fails,
///   which valid parameters can cause (σ = 0.4, θ = 0.06, κ = 1.5).
/// - The density is computed with a fast Fourier transform, not a double
///   loop.
#[derive(Debug, Clone)]
pub struct IntegralHestonVarianceOptionEngine {
    process: Arc<HestonProcess>,
    grid_points: Size,
}

impl IntegralHestonVarianceOptionEngine {
    /// C++'s number of points for payoffs other than calls.
    pub const DEFAULT_GRID_POINTS: Size = 64 * 64;

    /// Engine for `process`.
    pub const fn new(process: Arc<HestonProcess>) -> Self {
        Self {
            process,
            grid_points: Self::DEFAULT_GRID_POINTS,
        }
    }

    /// Sets the number `n` of points for payoffs other than calls. The
    /// variances are $\sqrt{2\pi/n}$ apart.
    ///
    /// # Errors
    /// Returns an error unless `n` is a power of two from 16 to $2^{24}$.
    pub fn with_grid_points(mut self, n: Size) -> Result<Self> {
        ql_require!(
            n.is_power_of_two() && (16..=1 << 24).contains(&n),
            "number of grid points ({n}) must be a power of two from 16 to 2^24"
        );
        self.grid_points = n;
        Ok(self)
    }

    /// $E[e^{-i\xi V}]$, with $V$ the variance integrated up to `tau`.
    fn characteristic(&self, xi: Real, tau: Time) -> Complex64 {
        let p = &self.process;
        let (kappa, sigma) = (p.kappa(), p.sigma());
        let i_xi = Complex64::new(0.0, xi);
        let shape = 2.0 * kappa * p.theta() / (sigma * sigma);
        let zeta = 0.5 * (kappa * kappa + 2.0 * sigma * sigma * i_xi).sqrt();
        let decay = (-2.0 * tau * zeta).exp();
        let beta = 0.5 * kappa + zeta + decay * (zeta - 0.5 * kappa);
        (shape * (2.0 * zeta / beta).ln()
            - p.v0() * i_xi * (1.0 - decay) / beta
            - shape * tau * (zeta - 0.5 * kappa))
            .exp()
    }

    /// Undiscounted price of a call.
    fn call(&self, strike: Real, tau: Time) -> Result<Real> {
        // The terms of opposite frequencies are conjugate. At 0, the transform
        // of (K - V)^+ is K^2 / 2.
        let mut sum = 0.5 * strike * strike;
        let mut converged = false;
        for j in 1..=MAX_CALL_POINTS {
            let xi = j as Real * CALL_STEP;
            let i_xi = Complex64::new(0.0, xi);
            let payoff = ((i_xi * strike).exp() - 1.0) / (i_xi * i_xi) - strike / i_xi;
            let term = self.characteristic(xi, tau) * payoff;
            sum += 2.0 * term.re;
            if j >= MIN_CALL_POINTS && term.norm() * xi < CALL_ACCURACY {
                converged = true;
                break;
            }
        }
        ql_require!(
            converged,
            "the integral over the frequencies does not converge"
        );
        let put = sum * CALL_STEP / (2.0 * PI);
        let p = &self.process;
        let mean =
            p.theta() * tau + (1.0 - (-p.kappa() * tau).exp()) * (p.v0() - p.theta()) / p.kappa();
        Ok(put + mean - strike)
    }

    /// Undiscounted price of any payoff.
    fn general(&self, payoff: &StrikedPayoff, tau: Time) -> Result<Real> {
        let n = self.grid_points;
        let step = (2.0 * PI / n as Real).sqrt();
        let node = |j: Size| (j as Real - n as Real / 2.0) * step;
        let sign = |j: Size| if j % 2 == 0 { 1.0 } else { -1.0 };

        let input: Vec<Complex64> = (0..n)
            .map(|j| sign(j) * self.characteristic(node(j), tau))
            .collect();
        let order = n.trailing_zeros() as Size;
        let density = FastFourierTransform::new(order)?.transform_vec(&input)?;
        let sum: Real = density
            .iter()
            .enumerate()
            .map(|(k, y)| payoff.value(-node(k)) * sign(k) * y.re)
            .sum();
        Ok(sum * step * step / (2.0 * PI))
    }
}

impl PricingEngine<VarianceOption> for IntegralHestonVarianceOptionEngine {
    type Results = OptionResults;

    /// # Errors
    /// Returns an error unless the parameters are positive and satisfy the
    /// Feller condition $2\kappa\theta > \sigma^2$, as in C++, or if the
    /// discount curve cannot be evaluated.
    fn calculate(&self, option: &VarianceOption) -> Result<OptionResults> {
        let p = &self.process;
        let risk_free = p.risk_free_rate();
        let today = risk_free.reference_date();
        if option.is_expired(today)? {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            p.kappa() > 0.0 && p.theta() > 0.0 && p.sigma() > 0.0 && p.v0() >= 0.0,
            "invalid Heston parameters"
        );
        let feller = 2.0 * p.kappa() * p.theta() / (p.sigma() * p.sigma()) - 1.0;
        ql_require!(
            feller > 0.0,
            "this parameter must be greater than zero-> {feller}"
        );
        let maturity = option.maturity_date();
        let tau = risk_free.day_counter().year_fraction(today, maturity);
        let value = match option.payoff() {
            StrikedPayoff::PlainVanilla(payoff) if is_call(payoff) => {
                self.call(payoff.strike(), tau)?
            }
            payoff => self.general(payoff, tau)?,
        };
        Ok(OptionResults::from_value(
            option.notional() * risk_free.discount(maturity, false)? * value,
        ))
    }
}

/// The integral for calls holds for strikes that are not negative.
fn is_call(payoff: &PlainVanillaPayoff) -> bool {
    payoff.option_type() == OptionType::Call && payoff.strike() >= 0.0
}
