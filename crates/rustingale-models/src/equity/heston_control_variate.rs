//! The Heston call price as a control variate plus a Fourier integral
//! (`AP_Helper` of `ql/pricingengines/vanilla/analytichestonengine.{hpp,cpp}`).

use num_complex::Complex64;
use rustingale_core::constants::M_PI;
use rustingale_core::{OptionType, QL_EPSILON, Real, Result, Time, ql_require};
use rustingale_math::integrals::exponential::{ci_complex, si_complex};
use rustingale_termstructures::black_formula;

use super::analytic_pricers::{ComplexLogFormula, heston_chf, heston_ln_chf};
use super::heston_model::HestonModel;

/// The parameters of a Heston model with constant coefficients.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HestonParameters {
    /// Mean-reversion speed of the variance.
    pub kappa: Real,
    /// Long-run variance.
    pub theta: Real,
    /// Volatility of the variance.
    pub sigma: Real,
    /// Correlation of the spot and its variance.
    pub rho: Real,
    /// Variance today.
    pub v0: Real,
}

impl From<&HestonModel> for HestonParameters {
    fn from(model: &HestonModel) -> Self {
        Self {
            kappa: model.kappa(),
            theta: model.theta(),
            sigma: model.sigma(),
            rho: model.rho(),
            v0: model.v0(),
        }
    }
}

impl HestonParameters {
    /// The normalized characteristic function at `z` for time `t`.
    #[must_use]
    pub fn chf(&self, z: Complex64, t: Time) -> Complex64 {
        heston_chf(self.kappa, self.theta, self.sigma, self.rho, self.v0, z, t)
    }

    /// The logarithm of [`Self::chf`].
    #[must_use]
    pub fn ln_chf(&self, z: Complex64, t: Time) -> Complex64 {
        heston_ln_chf(self.kappa, self.theta, self.sigma, self.rho, self.v0, z, t)
    }

    /// The expected average variance up to `t`.
    #[must_use]
    pub fn average_variance(&self, t: Time) -> Real {
        (1.0 - (-self.kappa * t).exp()) * (self.v0 - self.theta) / (self.kappa * t) + self.theta
    }
}

/// The formula [`ComplexLogFormula::OptimalCV`] stands for at maturity `t`
/// (`QuantLib::AnalyticHestonEngine::optimalControlVariate`).
#[must_use]
pub fn optimal_control_variate(t: Time, parameters: &HestonParameters) -> ComplexLogFormula {
    let HestonParameters {
        kappa,
        theta,
        sigma,
        rho,
        v0,
    } = *parameters;
    if t > 0.15
        && (v0 + t * kappa * theta) / sigma * (1.0 - rho * rho).sqrt() < 0.15
        && ((kappa - 0.5 * rho * sigma) * (v0 + t * kappa * theta)
            + kappa * theta * (4.0 * (1.0 - rho * rho)).ln())
            / (sigma * sigma)
            < 0.1
    {
        ComplexLogFormula::AsymptoticChF
    } else {
        ComplexLogFormula::AngledContour
    }
}

/// Splits the undiscounted Heston call price into a control variate, which
/// has a closed form, and `forward / pi` times the integral over `[0, inf)`
/// of what it leaves out (`QuantLib::AnalyticHestonEngine::AP_Helper`).
#[derive(Debug, Clone)]
pub struct HestonControlVariate {
    parameters: HestonParameters,
    term: Time,
    forward: Real,
    strike: Real,
    formula: ComplexLogFormula,
    alpha: Real,
    /// Logarithm of the forward over the strike.
    frequency: Real,
    /// `exp(alpha * frequency)`.
    damping: Real,
    /// Black variance of the control variate, per year.
    variance: Real,
    /// Tangent of the angle by which the contour is turned.
    tan_phi: Real,
    /// Slope and offset of the characteristic function's asymptote.
    phi: Complex64,
    psi: Complex64,
}

impl HestonControlVariate {
    /// The split for a call maturing at `term`, with the contour shifted by
    /// `alpha` (normally -0.5). [`ComplexLogFormula::OptimalCV`] is resolved
    /// by [`optimal_control_variate`].
    ///
    /// # Errors
    /// Returns an error if `formula` has no control variate (Gatheral's and
    /// the branch correction).
    pub fn new(
        parameters: HestonParameters,
        term: Time,
        forward: Real,
        strike: Real,
        formula: ComplexLogFormula,
        alpha: Real,
    ) -> Result<Self> {
        ql_require!(
            !matches!(
                formula,
                ComplexLogFormula::Gatheral | ComplexLogFormula::BranchCorrection
            ),
            "Gatheral and Branch-Correction are not supported as control-variate"
        );
        let formula = if formula == ComplexLogFormula::OptimalCV {
            optimal_control_variate(term, &parameters)
        } else {
            formula
        };
        let HestonParameters {
            kappa,
            theta,
            sigma,
            rho,
            v0,
        } = parameters;
        let frequency = (forward / strike).ln();
        let drift = v0 + term * kappa * theta;
        let rho_bar = (1.0 - rho * rho).sqrt();

        let variance = if formula == ComplexLogFormula::AndersenPiterbargOptCV {
            -8.0 * parameters.chf(Complex64::new(0.0, alpha), term).re.ln() / term
        } else {
            parameters.average_variance(term)
        };
        let turned = (rho - sigma * frequency / drift) * frequency < 0.0;
        let tan_phi = if turned {
            (M_PI / 12.0 * frequency.signum()).tan()
        } else {
            0.0
        };
        Ok(Self {
            parameters,
            term,
            forward,
            strike,
            formula,
            alpha,
            frequency,
            damping: (alpha * frequency).exp(),
            variance,
            tan_phi,
            phi: -drift / sigma * Complex64::new(rho_bar, rho),
            psi: Complex64::new(
                (kappa - 0.5 * rho * sigma) * drift
                    + kappa * theta * (4.0 * (1.0 - rho * rho)).ln(),
                -((0.5 * rho * rho * sigma - kappa * rho) / rho_bar * drift
                    - 2.0 * kappa * theta * (rho / rho_bar).atan()),
            ) / (sigma * sigma),
        })
    }

    /// The formula in use, never [`ComplexLogFormula::OptimalCV`].
    #[must_use]
    pub const fn formula(&self) -> ComplexLogFormula {
        self.formula
    }

    /// The scale that suits the integrand: one over that of the Black
    /// control variate's decay, within bounds, or 1 for the asymptotic
    /// control variate.
    #[must_use]
    pub fn scaling(&self) -> Real {
        if self.formula == ComplexLogFormula::AsymptoticChF {
            1.0
        } else {
            let variance = self.parameters.average_variance(self.term);
            (0.25 / (0.5 * variance * self.term).sqrt()).clamp(0.25, 1000.0)
        }
    }

    /// The characteristic function of the Black model with the control
    /// variate's variance.
    fn black_chf(&self, z: Complex64) -> Complex64 {
        (-0.5 * self.variance * self.term * (z * z + Complex64::new(-z.im, z.re))).exp()
    }

    /// The integrand at `u`.
    #[must_use]
    pub fn integrand(&self, u: Real) -> Real {
        let i = Complex64::i();
        let wave = Complex64::new(0.0, u * self.frequency).exp();
        if matches!(
            self.formula,
            ComplexLogFormula::AndersenPiterbarg | ComplexLogFormula::AndersenPiterbargOptCV
        ) {
            let z = Complex64::new(u, -self.alpha);
            let shifted = z - i;
            let difference = self.black_chf(shifted) - self.parameters.chf(shifted, self.term);
            return (wave * difference / (z * shifted)).re * self.damping;
        }
        let direction = Complex64::new(1.0, self.tan_phi);
        let z = Complex64::new(u, u * self.tan_phi - self.alpha);
        let shifted = z - i;
        let control = match self.formula {
            ComplexLogFormula::AngledContour => self.black_chf(shifted),
            ComplexLogFormula::AsymptoticChF => (direction * u * self.phi + self.psi).exp(),
            _ => Complex64::from(0.0),
        };
        let difference = control - self.parameters.chf(shifted, self.term);
        (-u * self.tan_phi * self.frequency).exp()
            * (wave * direction * difference / (z * shifted)).re
            * self.damping
    }

    /// The control variate: the undiscounted price it gives the call.
    ///
    /// # Errors
    /// Returns an error if the asymptotic formula is used with an `alpha`
    /// other than -0.5, or a special function does not converge.
    pub fn value(&self) -> Result<Real> {
        let (forward, strike, alpha) = (self.forward, self.strike, self.alpha);
        match self.formula {
            ComplexLogFormula::AsymptoticChF => {
                ql_require!(
                    (alpha - (-0.5)).abs() < 1e-12,
                    "alpha must be equal to -0.5 for AsymptoticChF"
                );
                let half = Complex64::new(self.phi.re, self.phi.im + self.frequency) * 0.5;
                let inner = self.psi.exp()
                    * (-2.0 * ci_complex(-half)? * half.sin()
                        + half.cos() * (Complex64::from(M_PI) + 2.0 * si_complex(half)?));
                Ok(forward - (strike * forward).sqrt() / M_PI * inner.re)
            }
            ComplexLogFormula::AngledContourNoCV => {
                // the residues that the contour leaves out
                let mut value = if alpha <= 0.0 { forward } else { 0.0 };
                if alpha <= -1.0 {
                    value -= strike;
                }
                if alpha == 0.0 {
                    value -= 0.5 * forward;
                }
                if (alpha + 1.0).abs() <= QL_EPSILON {
                    value += 0.5 * strike;
                }
                Ok(value)
            }
            _ => black_formula(
                OptionType::Call,
                strike,
                forward,
                (self.variance * self.term).sqrt(),
                1.0,
                0.0,
            ),
        }
    }
}
