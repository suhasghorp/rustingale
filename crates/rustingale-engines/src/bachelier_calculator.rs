//! Bachelier (normal) calculator (`ql/pricingengines/bacheliercalculator.{hpp,cpp}`).

use rustingale_core::constants::{M_1_SQRTPI, M_SQRT_2};
use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Real,
    Result, StrikedPayoff, StrikedTypePayoff, Time, close, ql_require,
};
use rustingale_math::distributions::CumulativeNormalDistribution;

use crate::black_calculator::elasticity;

/// Bachelier value and sensitivities of a striked payoff on a normally distributed
/// forward (`QuantLib::BachelierCalculator`), with `d = (F - K) / σ` and `σ` the
/// absolute standard deviation.
///
/// Negative strikes and forwards are allowed.
///
/// As in C++, [`BachelierCalculator::value`] and the Greeks use the plain vanilla
/// formulas whatever the payoff; the payoff only changes
/// [`BachelierCalculator::alpha`] and [`BachelierCalculator::beta`].
///
/// Call or put is taken from the payoff. C++ infers it from `α ≥ 0`, so a put whose
/// `N(d)` is exactly 1 (out of the money at zero volatility, or deep out of the
/// money) is valued as a call, at `F - K` instead of 0.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BachelierCalculator {
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    variance: Real,
    d: Real,
    alpha: Real,
    beta: Real,
    n_d: Real,
    cum_d: Real,
}

impl BachelierCalculator {
    /// Calculator for a plain vanilla option of type `option_type` struck at `strike`,
    /// with absolute standard deviation `std_dev = σ√T` (C++ default `discount = 1`).
    ///
    /// # Errors
    /// Returns an error if `std_dev < 0` or `discount ≤ 0`.
    pub fn new(
        option_type: OptionType,
        strike: Real,
        forward: Real,
        std_dev: Real,
        discount: Real,
    ) -> Result<Self> {
        Self::with_payoff(
            &PlainVanillaPayoff::new(option_type, strike).into(),
            forward,
            std_dev,
            discount,
        )
    }

    /// Calculator for `payoff`.
    ///
    /// # Errors
    /// As [`BachelierCalculator::new`].
    pub fn with_payoff(
        payoff: &StrikedPayoff,
        forward: Real,
        std_dev: Real,
        discount: Real,
    ) -> Result<Self> {
        ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
        ql_require!(discount > 0.0, "discount ({discount}) must be positive");
        let strike = payoff.strike();

        let (d, cum_d, n_d) = if std_dev >= QL_EPSILON {
            let d = (forward - strike) / std_dev;
            let f = CumulativeNormalDistribution::standard();
            (d, f.value(d), f.derivative(d))
        } else if close(forward, strike) {
            (0.0, 0.5, M_SQRT_2 * M_1_SQRTPI)
        } else if forward > strike {
            (QL_MAX_REAL, 1.0, 0.0)
        } else {
            (QL_MIN_REAL, 0.0, 0.0)
        };

        let (mut alpha, mut beta) = match payoff.option_type() {
            OptionType::Call => (cum_d, -cum_d),
            OptionType::Put => (cum_d - 1.0, 1.0 - cum_d),
        };
        match payoff {
            StrikedPayoff::PlainVanilla(_) | StrikedPayoff::Gap(_) => {}
            StrikedPayoff::SuperFund(_) | StrikedPayoff::SuperShare(_) => {
                return Err(QlError::InvalidArgument(format!(
                    "unsupported payoff type: {}",
                    payoff.name()
                )));
            }
            StrikedPayoff::CashOrNothing(p) => {
                alpha = 0.0;
                beta = match p.option_type() {
                    OptionType::Call => cum_d,
                    OptionType::Put => 1.0 - cum_d,
                };
            }
            StrikedPayoff::AssetOrNothing(p) => {
                beta = 0.0;
                alpha = match p.option_type() {
                    OptionType::Call => cum_d,
                    OptionType::Put => 1.0 - cum_d,
                };
            }
        }

        Ok(Self {
            option_type: payoff.option_type(),
            strike,
            forward,
            std_dev,
            discount,
            variance: std_dev * std_dev,
            d,
            alpha,
            beta,
            n_d,
            cum_d,
        })
    }

    fn is_call(&self) -> bool {
        self.option_type == OptionType::Call
    }

    /// Option value, `(F-K)·N(d) + σ·n(d)` for a call, floored at zero.
    pub fn value(&self) -> Real {
        let intrinsic = self.forward - self.strike;
        let time_value = if self.std_dev > QL_EPSILON {
            self.std_dev * self.n_d
        } else {
            0.0
        };
        let result = if self.is_call() {
            intrinsic * self.cum_d + time_value
        } else {
            -intrinsic * (1.0 - self.cum_d) + time_value
        };
        self.discount * result.max(0.0)
    }

    /// Sensitivity to the underlying forward, `N(d)` for a call and `-N(-d)` for a put.
    pub fn delta_forward(&self) -> Real {
        if self.is_call() {
            self.discount * self.cum_d
        } else {
            self.discount * (self.cum_d - 1.0)
        }
    }

    /// Sensitivity to the underlying spot, assuming `dF/dS = F/S`.
    pub fn delta(&self, spot: Real) -> Real {
        self.delta_forward() * self.forward / spot
    }

    /// Percentage sensitivity to a percentage change in the forward.
    pub fn elasticity_forward(&self) -> Real {
        elasticity(self.value(), self.delta_forward(), self.forward)
    }

    /// Percentage sensitivity to a percentage change in the spot.
    pub fn elasticity(&self, spot: Real) -> Real {
        elasticity(self.value(), self.delta(spot), spot)
    }

    /// Second derivative with respect to the forward, `n(d)/σ`.
    pub fn gamma_forward(&self) -> Real {
        if self.std_dev <= QL_EPSILON {
            return 0.0;
        }
        self.discount * self.n_d / self.std_dev
    }

    /// Second derivative with respect to the spot.
    pub fn gamma(&self, spot: Real) -> Real {
        if self.std_dev <= QL_EPSILON {
            return 0.0;
        }
        let dforward_ds = self.forward / spot;
        self.discount * self.n_d / self.std_dev * dforward_ds * dforward_ds
    }

    /// Sensitivity to time to maturity.
    ///
    /// The variance term is `½σ²Γ`, without the `S²` of the Black formula, as in C++.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn theta(&self, spot: Real, maturity: Time) -> Result<Real> {
        ql_require!(
            maturity >= 0.0,
            "maturity ({maturity}) must be non-negative"
        );
        if close(maturity, 0.0) {
            return Ok(0.0);
        }
        Ok(-(self.discount.ln() * self.value()
            + (self.forward / spot).ln() * spot * self.delta(spot)
            + 0.5 * self.variance * self.gamma(spot))
            / maturity)
    }

    /// Theta per day, assuming 365 days a year.
    ///
    /// # Errors
    /// As [`BachelierCalculator::theta`].
    pub fn theta_per_day(&self, spot: Real, maturity: Time) -> Result<Real> {
        Ok(self.theta(spot, maturity)? / 365.0)
    }

    /// Sensitivity to volatility, `discount · √T · n(d)`.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn vega(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if maturity <= QL_EPSILON || self.std_dev <= QL_EPSILON {
            return Ok(0.0);
        }
        Ok(self.discount * maturity.sqrt() * self.n_d)
    }

    /// Sensitivity to the discounting rate.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn rho(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        Ok(maturity * (self.delta_forward() * self.forward - self.value()))
    }

    /// Sensitivity to the dividend (foreign) rate.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn dividend_rho(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        let delta_fwd = if self.is_call() {
            self.cum_d
        } else {
            self.cum_d - 1.0
        };
        Ok(-maturity * self.discount * delta_fwd * self.forward)
    }

    /// Probability of ending in the money, `N(d)` for a call and `N(-d)` for a put.
    pub fn itm_cash_probability(&self) -> Real {
        if self.is_call() {
            self.cum_d
        } else {
            1.0 - self.cum_d
        }
    }

    /// Same as [`BachelierCalculator::itm_cash_probability`]: under a normal forward
    /// there is no drift adjustment between the measures.
    pub fn itm_asset_probability(&self) -> Real {
        self.itm_cash_probability()
    }

    /// Sensitivity to the strike, `-N(d)` for a call and `N(-d)` for a put.
    pub fn strike_sensitivity(&self) -> Real {
        if self.is_call() {
            -self.discount * self.cum_d
        } else {
            self.discount * (1.0 - self.cum_d)
        }
    }

    /// Second derivative with respect to the strike, `n(d)/σ`.
    pub fn strike_gamma(&self) -> Real {
        if self.std_dev <= QL_EPSILON {
            return 0.0;
        }
        self.discount * self.n_d / self.std_dev
    }

    /// Sensitivity of vega to the forward (vanna), `-d · n(d) · √T / σ`.
    ///
    /// Unlike [`crate::BlackCalculator::vanna`] it takes no spot, and it is not
    /// discounted, as in C++.
    pub fn vanna(&self, maturity: Time) -> Real {
        if maturity <= QL_EPSILON || self.std_dev <= QL_EPSILON {
            return 0.0;
        }
        -self.d * self.n_d * maturity.sqrt() / self.std_dev
    }

    /// Sensitivity of vega to volatility (volga), `d²/σ · vega`.
    pub fn volga(&self, maturity: Time) -> Real {
        if maturity <= QL_EPSILON || self.std_dev <= QL_EPSILON {
            return 0.0;
        }
        // maturity > 0 here, so vega cannot fail
        self.d * self.d / self.std_dev * self.discount * maturity.sqrt() * self.n_d
    }

    /// The `α` coefficient (C++ `alpha()`).
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// The `β` coefficient (C++ `beta()`).
    pub const fn beta(&self) -> Real {
        self.beta
    }
}
