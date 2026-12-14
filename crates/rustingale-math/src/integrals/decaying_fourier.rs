//! Fourier integrals over the positive half-line whose integrand decays. Not
//! in QuantLib, whose engines cut such integrals off at a fixed point.

use num_complex::Complex64;
use rustingale_core::{Real, Result};

use super::GaussLegendreIntegration;

/// Nodes per panel.
const NODES: usize = 64;
/// The panels double in width from 1, so this many reach 65535.
const MAX_PANELS: usize = 16;
/// What is left of the integral, relative to what was summed, when it stops.
const TOLERANCE: Real = 1e-14;

/// Integrates the real part of a complex function over `(0, ∞)` by
/// Gauss-Legendre quadrature on panels of doubling width, until the modulus
/// of the function has died out.
///
/// The modulus is what is watched since the real part oscillates. The
/// function is never evaluated at zero, so it may have a removable
/// singularity in its real part there. If it hasn't died out at 65535 the
/// integral stops there.
#[derive(Debug, Clone)]
pub struct DecayingFourierIntegral {
    quadrature: GaussLegendreIntegration,
}

impl DecayingFourierIntegral {
    /// Computes the quadrature, to be used for any number of integrals.
    ///
    /// # Errors
    /// Returns an error if the quadrature's nodes can't be found.
    pub fn new() -> Result<Self> {
        Ok(Self {
            quadrature: GaussLegendreIntegration::new(NODES)?,
        })
    }

    /// The integral of the real part of `f`.
    ///
    /// # Errors
    /// Returns the first error of `f`.
    pub fn integrate(&self, f: impl Fn(Real) -> Result<Complex64>) -> Result<Real> {
        let (nodes, weights) = (self.quadrature.x(), self.quadrature.weights());
        let (mut sum, mut size) = (0.0, 0.0);
        let (mut left, mut width) = (0.0, 1.0);
        for _ in 0..MAX_PANELS {
            let half = 0.5 * width;
            // the modulus at the node nearest the right end
            let (mut last_node, mut last_modulus) = (left, 0.0);
            for (&x, &w) in nodes.iter().zip(weights.iter()) {
                let node = left + half * (x + 1.0);
                let value = f(node)?;
                sum += half * w * value.re;
                size += half * w * value.re.abs();
                if node > last_node {
                    (last_node, last_modulus) = (node, value.norm());
                }
            }
            left += width;
            width *= 2.0;
            if last_modulus * left <= TOLERANCE * size {
                break;
            }
        }
        Ok(sum)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustingale_core::QlError;

    #[test]
    fn inverts_a_gaussian_at_any_scale() {
        // ∫ exp(-s²x²/2) cos(kx) dx = sqrt(π/2)/s exp(-k²/(2s²))
        let integral = DecayingFourierIntegral::new().unwrap();
        for (s, k) in [(1.0, 0.0), (0.01, 0.005), (0.05, 0.1), (10.0, 3.0)] {
            let calculated = integral
                .integrate(|x| Ok(Complex64::new(-0.5 * s * s * x * x, k * x).exp()))
                .unwrap();
            let expected =
                (std::f64::consts::FRAC_PI_2).sqrt() / s * (-0.5 * k * k / (s * s)).exp();
            assert!(
                (calculated - expected).abs() < 1e-12 * (1.0 + 1.0 / s),
                "s {s}, k {k}: {calculated} vs {expected}"
            );
        }
    }

    #[test]
    fn passes_errors_on_and_stops_without_decay() {
        let integral = DecayingFourierIntegral::new().unwrap();
        let error = integral.integrate(|_| Err(QlError::InvalidOperation("no".into())));
        assert!(error.is_err());
        let constant = integral
            .integrate(|_| Ok(Complex64::new(1.0, 0.0)))
            .unwrap();
        assert!((constant - 65535.0).abs() < 1e-6, "{constant}");
    }
}
