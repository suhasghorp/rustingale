//! Box-Muller Gaussian random number generator matching
//! `ql/math/randomnumbers/boxmullergaussianrng.hpp`.

use crate::randomnumbers::UniformRng;
use crate::statistics::Sample;
use rustingale_core::Real;

/// Box-Muller standard normal Gaussian RNG (`QuantLib::BoxMullerGaussianRng<RNG>`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BoxMullerGaussianRng<RNG> {
    uniform_generator: RNG,
    return_first: bool,
    first_value: Real,
    second_value: Real,
    first_weight: Real,
    second_weight: Real,
    weight: Real,
}

impl<RNG: UniformRng> BoxMullerGaussianRng<RNG> {
    /// Creates a new `BoxMullerGaussianRng` wrapping `uniform_generator`.
    pub const fn new(uniform_generator: RNG) -> Self {
        Self {
            uniform_generator,
            return_first: true,
            first_value: 0.0,
            second_value: 0.0,
            first_weight: 0.0,
            second_weight: 0.0,
            weight: 0.0,
        }
    }

    /// Returns a sample from the standard normal distribution `N(0, 1)`.
    pub fn next(&mut self) -> Sample<Real> {
        if self.return_first {
            let (x1, x2, r) = loop {
                let s1 = self.uniform_generator.next();
                let x1 = s1.value * 2.0 - 1.0;
                self.first_weight = s1.weight;
                let s2 = self.uniform_generator.next();
                let x2 = s2.value * 2.0 - 1.0;
                self.second_weight = s2.weight;
                let r = x1 * x1 + x2 * x2;
                if r < 1.0 && r != 0.0 {
                    break (x1, x2, r);
                }
            };
            let ratio = (-2.0 * r.ln() / r).sqrt();
            self.first_value = x1 * ratio;
            self.second_value = x2 * ratio;
            self.weight = self.first_weight * self.second_weight;
            self.return_first = false;
            Sample::new(self.first_value, self.weight)
        } else {
            self.return_first = true;
            Sample::new(self.second_value, self.weight)
        }
    }
}
