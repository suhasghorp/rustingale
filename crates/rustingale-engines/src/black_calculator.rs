//! Black 1976 calculator (`ql/pricingengines/blackcalculator.{hpp,cpp}`).

use rustingale_core::constants::{M_1_SQRTPI, M_SQRT_2};
use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Real,
    Result, StrikedPayoff, StrikedTypePayoff, Time, close, ql_require,
};
use rustingale_math::distributions::CumulativeNormalDistribution;

/// Black 1976 value and sensitivities of a striked payoff on a lognormal forward
/// (`QuantLib::BlackCalculator`).
///
/// The value is written as `discount · (forward · α + x · β)`, where `α`, `β` and
/// `x` depend on the payoff: for a plain vanilla call `α = N(d₁)`, `β = -N(d₂)` and
/// `x = K`.
///
/// The zero-volatility branches of the Greeks take call or put from the payoff.
/// C++ infers it from `α ≥ 0`, which misreads an out-of-the-money put at zero
/// volatility (`α = -1 + N(d₁) = 0`) as a call and gives it a delta of `+1`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BlackCalculator {
    option_type: OptionType,
    strike: Real,
    forward: Real,
    std_dev: Real,
    discount: Real,
    variance: Real,
    d1: Real,
    d2: Real,
    alpha: Real,
    beta: Real,
    dalpha_dd1: Real,
    dbeta_dd2: Real,
    n_d1: Real,
    cum_d1: Real,
    n_d2: Real,
    cum_d2: Real,
    x: Real,
    dx_ds: Real,
    dx_dstrike: Real,
}

impl BlackCalculator {
    /// Calculator for a plain vanilla option of type `option_type` struck at `strike`,
    /// with total standard deviation `std_dev = σ√T` (C++ default `discount = 1`).
    ///
    /// # Errors
    /// Returns an error if `strike < 0`, `forward ≤ 0`, `std_dev < 0` or
    /// `discount ≤ 0`.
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
    /// As [`BlackCalculator::new`].
    pub fn with_payoff(
        payoff: &StrikedPayoff,
        forward: Real,
        std_dev: Real,
        discount: Real,
    ) -> Result<Self> {
        let strike = payoff.strike();
        ql_require!(strike >= 0.0, "strike ({strike}) must be non-negative");
        ql_require!(forward > 0.0, "forward ({forward}) must be positive");
        ql_require!(std_dev >= 0.0, "stdDev ({std_dev}) must be non-negative");
        ql_require!(discount > 0.0, "discount ({discount}) must be positive");

        let (d1, d2, cum_d1, cum_d2, n_d1, n_d2) = if std_dev >= QL_EPSILON {
            if close(strike, 0.0) {
                (QL_MAX_REAL, QL_MAX_REAL, 1.0, 1.0, 0.0, 0.0)
            } else {
                let d1 = (forward / strike).ln() / std_dev + 0.5 * std_dev;
                let d2 = d1 - std_dev;
                let f = CumulativeNormalDistribution::standard();
                (
                    d1,
                    d2,
                    f.value(d1),
                    f.value(d2),
                    f.derivative(d1),
                    f.derivative(d2),
                )
            }
        } else if close(forward, strike) {
            let n = M_SQRT_2 * M_1_SQRTPI;
            (0.0, 0.0, 0.5, 0.5, n, n)
        } else if forward > strike {
            (QL_MAX_REAL, QL_MAX_REAL, 1.0, 1.0, 0.0, 0.0)
        } else {
            (QL_MIN_REAL, QL_MIN_REAL, 0.0, 0.0, 0.0, 0.0)
        };

        // The part shared by every payoff; for a plain vanilla it is the only part.
        let (mut alpha, mut dalpha_dd1, mut beta, mut dbeta_dd2) = match payoff.option_type() {
            OptionType::Call => (cum_d1, n_d1, -cum_d2, -n_d2),
            OptionType::Put => (-1.0 + cum_d1, n_d1, 1.0 - cum_d2, -n_d2),
        };
        let mut x = strike;
        let mut dx_dstrike = 1.0;

        match payoff {
            StrikedPayoff::PlainVanilla(_) => {}
            StrikedPayoff::CashOrNothing(p) => {
                alpha = 0.0;
                dalpha_dd1 = 0.0;
                x = p.cash_payoff();
                dx_dstrike = 0.0;
                (beta, dbeta_dd2) = match p.option_type() {
                    OptionType::Call => (cum_d2, n_d2),
                    OptionType::Put => (1.0 - cum_d2, -n_d2),
                };
            }
            StrikedPayoff::AssetOrNothing(p) => {
                beta = 0.0;
                dbeta_dd2 = 0.0;
                (alpha, dalpha_dd1) = match p.option_type() {
                    OptionType::Call => (cum_d1, n_d1),
                    OptionType::Put => (1.0 - cum_d1, -n_d1),
                };
            }
            StrikedPayoff::Gap(p) => {
                x = p.second_strike();
                dx_dstrike = 0.0;
            }
            StrikedPayoff::SuperFund(_) | StrikedPayoff::SuperShare(_) => {
                return Err(QlError::InvalidArgument(format!(
                    "unsupported payoff type: {}",
                    payoff.name()
                )));
            }
        }

        Ok(Self {
            option_type: payoff.option_type(),
            strike,
            forward,
            std_dev,
            discount,
            variance: std_dev * std_dev,
            d1,
            d2,
            alpha,
            beta,
            dalpha_dd1,
            dbeta_dd2,
            n_d1,
            cum_d1,
            n_d2,
            cum_d2,
            x,
            // will probably disappear once super-share is properly handled (C++ note)
            dx_ds: 0.0,
            dx_dstrike,
        })
    }

    fn zero_vol(&self) -> bool {
        self.std_dev <= QL_EPSILON
    }

    fn is_call(&self) -> bool {
        self.option_type == OptionType::Call
    }

    /// Undiscounted zero-volatility forward delta: ±1 in the money, ±½ at the money.
    fn zero_vol_forward_delta(&self) -> Real {
        let sign = if self.is_call() { 1.0 } else { -1.0 };
        if close(self.forward, self.strike) {
            0.5 * sign
        } else if (self.forward > self.strike) == self.is_call() {
            sign
        } else {
            0.0
        }
    }

    /// Option value.
    pub fn value(&self) -> Real {
        self.discount * (self.forward * self.alpha + self.x * self.beta)
    }

    /// Sensitivity to the underlying forward.
    pub fn delta_forward(&self) -> Real {
        if self.zero_vol() {
            return self.discount * self.zero_vol_forward_delta();
        }
        let temp = self.std_dev * self.forward;
        let dalpha_dforward = self.dalpha_dd1 / temp;
        let dbeta_dforward = self.dbeta_dd2 / temp;
        self.discount * (dalpha_dforward * self.forward + self.alpha + dbeta_dforward * self.x)
    }

    /// Sensitivity to the underlying spot.
    ///
    /// # Errors
    /// Returns an error if `spot ≤ 0`.
    pub fn delta(&self, spot: Real) -> Result<Real> {
        ql_require!(
            spot > 0.0,
            "positive spot value required: {spot} not allowed"
        );
        let dforward_ds = self.forward / spot;
        if self.zero_vol() {
            return Ok(self.discount * self.zero_vol_forward_delta() * dforward_ds);
        }
        let temp = self.std_dev * spot;
        let dalpha_ds = self.dalpha_dd1 / temp;
        let dbeta_ds = self.dbeta_dd2 / temp;
        Ok(self.discount
            * (dalpha_ds * self.forward
                + self.alpha * dforward_ds
                + dbeta_ds * self.x
                + self.beta * self.dx_ds))
    }

    /// Percentage sensitivity to a percentage change in the forward.
    pub fn elasticity_forward(&self) -> Real {
        elasticity(self.value(), self.delta_forward(), self.forward)
    }

    /// Percentage sensitivity to a percentage change in the spot.
    ///
    /// # Errors
    /// Returns an error if `spot ≤ 0`.
    pub fn elasticity(&self, spot: Real) -> Result<Real> {
        Ok(elasticity(self.value(), self.delta(spot)?, spot))
    }

    /// Second derivative with respect to the forward.
    pub fn gamma_forward(&self) -> Real {
        if self.zero_vol() {
            return 0.0;
        }
        let temp = self.std_dev * self.forward;
        let dalpha_dforward = self.dalpha_dd1 / temp;
        let dbeta_dforward = self.dbeta_dd2 / temp;
        let d2alpha = -dalpha_dforward / self.forward * (1.0 + self.d1 / self.std_dev);
        let d2beta = -dbeta_dforward / self.forward * (1.0 + self.d2 / self.std_dev);
        self.discount * (d2alpha * self.forward + 2.0 * dalpha_dforward + d2beta * self.x)
    }

    /// Second derivative with respect to the spot.
    ///
    /// # Errors
    /// Returns an error if `spot ≤ 0`.
    pub fn gamma(&self, spot: Real) -> Result<Real> {
        ql_require!(
            spot > 0.0,
            "positive spot value required: {spot} not allowed"
        );
        if self.zero_vol() {
            return Ok(0.0);
        }
        let dforward_ds = self.forward / spot;
        let temp = self.std_dev * spot;
        let dalpha_ds = self.dalpha_dd1 / temp;
        let dbeta_ds = self.dbeta_dd2 / temp;
        let d2alpha = -dalpha_ds / spot * (1.0 + self.d1 / self.std_dev);
        let d2beta = -dbeta_ds / spot * (1.0 + self.d2 / self.std_dev);
        Ok(self.discount
            * (d2alpha * self.forward
                + 2.0 * dalpha_ds * dforward_ds
                + d2beta * self.x
                + 2.0 * dbeta_ds * self.dx_ds))
    }

    /// Sensitivity to time to maturity.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0` or `spot ≤ 0`.
    pub fn theta(&self, spot: Real, maturity: Time) -> Result<Real> {
        ql_require!(
            maturity >= 0.0,
            "maturity ({maturity}) must be non-negative"
        );
        if close(maturity, 0.0) {
            return Ok(0.0);
        }
        Ok(-(self.discount.ln() * self.value()
            + (self.forward / spot).ln() * spot * self.delta(spot)?
            + 0.5 * self.variance * spot * spot * self.gamma(spot)?)
            / maturity)
    }

    /// Theta per day, assuming 365 days a year.
    ///
    /// # Errors
    /// As [`BlackCalculator::theta`].
    pub fn theta_per_day(&self, spot: Real, maturity: Time) -> Result<Real> {
        Ok(self.theta(spot, maturity)? / 365.0)
    }

    /// Sensitivity to volatility.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn vega(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if self.zero_vol() {
            return Ok(0.0);
        }
        let temp = (self.strike / self.forward).ln() / self.variance;
        // actually dα/dσ / √T
        let dalpha_dsigma = self.dalpha_dd1 * (temp + 0.5);
        let dbeta_dsigma = self.dbeta_dd2 * (temp - 0.5);
        Ok(
            self.discount
                * maturity.sqrt()
                * (dalpha_dsigma * self.forward + dbeta_dsigma * self.x),
        )
    }

    /// Sensitivity to the discounting rate.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn rho(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if self.zero_vol() {
            return Ok(maturity * (self.delta_forward() * self.forward - self.value()));
        }
        // actually dα/dr / T
        let dalpha_dr = self.dalpha_dd1 / self.std_dev;
        let dbeta_dr = self.dbeta_dd2 / self.std_dev;
        let temp = dalpha_dr * self.forward + self.alpha * self.forward + dbeta_dr * self.x;
        Ok(maturity * (self.discount * temp - self.value()))
    }

    /// Sensitivity to the dividend (foreign) rate.
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn dividend_rho(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if self.zero_vol() {
            let delta_fwd = self.delta_forward() / self.discount;
            return Ok(-maturity * self.discount * delta_fwd * self.forward);
        }
        // actually dα/dq / T
        let dalpha_dq = -self.dalpha_dd1 / self.std_dev;
        let dbeta_dq = -self.dbeta_dd2 / self.std_dev;
        let temp = dalpha_dq * self.forward - self.alpha * self.forward + dbeta_dq * self.x;
        Ok(maturity * self.discount * temp)
    }

    /// Probability of ending in the money under the bond (cash) measure, `N(d₂)`.
    pub const fn itm_cash_probability(&self) -> Real {
        self.cum_d2
    }

    /// Probability of ending in the money under the asset measure, `N(d₁)`.
    pub const fn itm_asset_probability(&self) -> Real {
        self.cum_d1
    }

    /// Sensitivity to the strike.
    pub fn strike_sensitivity(&self) -> Real {
        if self.zero_vol() {
            // dV/dK = -(undiscounted forward delta) for vanillas at zero vol
            let itm_weight = self.zero_vol_forward_delta().abs();
            return if self.is_call() {
                -self.discount * itm_weight
            } else {
                self.discount * itm_weight
            };
        }
        let temp = self.std_dev * self.strike;
        let dalpha_dstrike = -self.dalpha_dd1 / temp;
        let dbeta_dstrike = -self.dbeta_dd2 / temp;
        self.discount
            * (dalpha_dstrike * self.forward + dbeta_dstrike * self.x + self.beta * self.dx_dstrike)
    }

    /// Second derivative with respect to the strike.
    pub fn strike_gamma(&self) -> Real {
        if self.zero_vol() {
            return 0.0;
        }
        let temp = self.std_dev * self.strike;
        let dalpha_dstrike = -self.dalpha_dd1 / temp;
        let dbeta_dstrike = -self.dbeta_dd2 / temp;
        let d2alpha = -dalpha_dstrike / self.strike * (1.0 - self.d1 / self.std_dev);
        let d2beta = -dbeta_dstrike / self.strike * (1.0 - self.d2 / self.std_dev);
        self.discount
            * (d2alpha * self.forward + d2beta * self.x + 2.0 * dbeta_dstrike * self.dx_dstrike)
    }

    /// Sensitivity of vega to the spot (vanna).
    ///
    /// # Errors
    /// Returns an error if `spot ≤ 0` or `maturity < 0`.
    pub fn vanna(&self, spot: Real, maturity: Time) -> Result<Real> {
        ql_require!(
            spot > 0.0,
            "positive spot value required: {spot} not allowed"
        );
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if self.zero_vol() {
            return Ok(0.0);
        }
        Ok(-self.d2 / (spot * self.std_dev) * self.vega(maturity)?)
    }

    /// Sensitivity of vega to volatility (volga).
    ///
    /// # Errors
    /// Returns an error if `maturity < 0`.
    pub fn volga(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        if self.zero_vol() {
            return Ok(0.0);
        }
        Ok(self.vega(maturity)? * self.d1 * self.d2 / self.std_dev)
    }

    /// The `α` coefficient of `discount · (forward · α + x · β)`.
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// The `β` coefficient of `discount · (forward · α + x · β)`.
    pub const fn beta(&self) -> Real {
        self.beta
    }
}

/// `delta / value · underlying`, with C++'s limits when the value vanishes.
pub(crate) fn elasticity(value: Real, delta: Real, underlying: Real) -> Real {
    if value > QL_EPSILON {
        delta / value * underlying
    } else if delta.abs() < QL_EPSILON {
        0.0
    } else if delta > 0.0 {
        QL_MAX_REAL
    } else {
        QL_MIN_REAL
    }
}
