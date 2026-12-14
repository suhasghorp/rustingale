//! Black-Scholes calculator
//! (`ql/pricingengines/blackscholescalculator.{hpp,cpp}`).

use rustingale_core::{DiscountFactor, OptionType, Real, Result, StrikedPayoff, Time, ql_require};

use crate::black_calculator::BlackCalculator;

/// The 1973 Black-Scholes formula: a [`BlackCalculator`] on the forward of a
/// spot price (`QuantLib::BlackScholesCalculator`).
///
/// The sensitivities to the spot are those at the calculator's own one;
/// everything else is in [`black`](Self::black).
#[derive(Debug, Clone)]
pub struct BlackScholesCalculator {
    black: BlackCalculator,
    spot: Real,
}

impl BlackScholesCalculator {
    /// Calculator for a vanilla option. `growth` is the discount factor of
    /// the dividend yield.
    ///
    /// # Errors
    /// Returns an error unless the spot and the discount factors are
    /// positive and the strike and the standard deviation non-negative.
    pub fn new(
        option_type: OptionType,
        strike: Real,
        spot: Real,
        growth: DiscountFactor,
        std_dev: Real,
        discount: DiscountFactor,
    ) -> Result<Self> {
        let forward = forward(spot, growth, discount)?;
        Ok(Self {
            black: BlackCalculator::new(option_type, strike, forward, std_dev, discount)?,
            spot,
        })
    }

    /// Calculator for `payoff`.
    ///
    /// # Errors
    /// As [`new`](Self::new), or if the calculator does not know the payoff.
    pub fn with_payoff(
        payoff: &StrikedPayoff,
        spot: Real,
        growth: DiscountFactor,
        std_dev: Real,
        discount: DiscountFactor,
    ) -> Result<Self> {
        let forward = forward(spot, growth, discount)?;
        Ok(Self {
            black: BlackCalculator::with_payoff(payoff, forward, std_dev, discount)?,
            spot,
        })
    }

    /// The calculator on the forward.
    pub const fn black(&self) -> &BlackCalculator {
        &self.black
    }

    /// The option's value.
    pub fn value(&self) -> Real {
        self.black.value()
    }

    /// The spot price.
    pub const fn spot(&self) -> Real {
        self.spot
    }

    /// Sensitivity to the spot.
    ///
    /// # Errors
    /// As [`BlackCalculator::delta`].
    pub fn delta(&self) -> Result<Real> {
        self.black.delta(self.spot)
    }

    /// Relative sensitivity to a relative change of the spot.
    ///
    /// # Errors
    /// As [`BlackCalculator::elasticity`].
    pub fn elasticity(&self) -> Result<Real> {
        self.black.elasticity(self.spot)
    }

    /// Second derivative with respect to the spot.
    ///
    /// # Errors
    /// As [`BlackCalculator::gamma`].
    pub fn gamma(&self) -> Result<Real> {
        self.black.gamma(self.spot)
    }

    /// Sensitivity to the time to `maturity`.
    ///
    /// # Errors
    /// As [`BlackCalculator::theta`].
    pub fn theta(&self, maturity: Time) -> Result<Real> {
        self.black.theta(self.spot, maturity)
    }

    /// Sensitivity to the time to `maturity` per day of a 365-day year.
    ///
    /// # Errors
    /// As [`BlackCalculator::theta_per_day`].
    pub fn theta_per_day(&self, maturity: Time) -> Result<Real> {
        self.black.theta_per_day(self.spot, maturity)
    }
}

/// Forward of `spot`.
fn forward(spot: Real, growth: DiscountFactor, discount: DiscountFactor) -> Result<Real> {
    ql_require!(spot > 0.0, "spot ({spot}) must be positive");
    ql_require!(growth > 0.0, "growth ({growth}) must be positive");
    ql_require!(discount > 0.0, "discount ({discount}) must be positive");
    Ok(spot * growth / discount)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustingale_core::{PlainVanillaPayoff, SuperSharePayoff};

    /// Haug, "Option pricing formulas", 1998, p. 2-8.
    #[test]
    fn prices_and_greeks_at_the_spot() {
        let (t, vol): (Real, Real) = (0.25, 0.30);
        let (growth, discount) = (1.0, (-0.08 * t).exp());
        let std_dev = vol * t.sqrt();
        let calculator =
            BlackScholesCalculator::new(OptionType::Call, 65.0, 60.0, growth, std_dev, discount)
                .unwrap();
        assert!((calculator.value() - 2.1334).abs() < 1e-4);
        assert_eq!(calculator.spot(), 60.0);

        let value = |spot| {
            let payoff = PlainVanillaPayoff::new(OptionType::Call, 65.0).into();
            BlackScholesCalculator::with_payoff(&payoff, spot, growth, std_dev, discount)
                .unwrap()
                .value()
        };
        let h = 1e-3;
        let delta = (value(60.0 + h) - value(60.0 - h)) / (2.0 * h);
        let gamma = (value(60.0 + h) - 2.0 * value(60.0) + value(60.0 - h)) / (h * h);
        assert!((calculator.delta().unwrap() - delta).abs() < 1e-7);
        assert!((calculator.gamma().unwrap() - gamma).abs() < 1e-5);
        let elasticity = delta * 60.0 / value(60.0);
        assert!((calculator.elasticity().unwrap() - elasticity).abs() < 1e-6);
        let theta = calculator.theta(t).unwrap();
        assert!(theta < 0.0);
        assert_eq!(calculator.theta_per_day(t).unwrap(), theta / 365.0);
    }

    #[test]
    fn bad_input_is_an_error() {
        let build = |spot, growth, discount| {
            BlackScholesCalculator::new(OptionType::Call, 65.0, spot, growth, 0.2, discount)
        };
        assert!(build(0.0, 1.0, 1.0).is_err());
        assert!(build(60.0, 0.0, 1.0).is_err());
        assert!(build(60.0, 1.0, 0.0).is_err());
        let payoff = SuperSharePayoff::new(60.0, 70.0, 1.0).unwrap().into();
        assert!(BlackScholesCalculator::with_payoff(&payoff, 60.0, 1.0, 0.2, 1.0).is_err());
    }
}
