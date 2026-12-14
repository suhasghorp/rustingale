//! Closed forms for digital payoffs that may be collected before expiry
//! (`ql/pricingengines/americanpayoffatexpiry.{hpp,cpp}` and
//! `americanpayoffathit.{hpp,cpp}`).

use rustingale_core::constants::M_TWOPI;
use rustingale_core::{
    DiscountFactor, OptionType, QL_EPSILON, QlError, Real, Result, StrikedPayoff,
    StrikedTypePayoff, Time, ql_require,
};
use rustingale_math::distributions::CumulativeNormalDistribution;

/// What a digital payoff pays: a fixed amount, or the asset itself.
#[derive(Debug, Clone, Copy, PartialEq)]
enum Digital {
    Cash(Real),
    Asset,
}

impl Digital {
    /// C++ finds the amount by downcasting; other payoffs leave it unset
    /// there, and are refused here.
    fn of(payoff: &StrikedPayoff) -> Result<Self> {
        match payoff {
            StrikedPayoff::CashOrNothing(p) => Ok(Self::Cash(p.cash_payoff())),
            StrikedPayoff::AssetOrNothing(_) => Ok(Self::Asset),
            StrikedPayoff::PlainVanilla(_)
            | StrikedPayoff::Gap(_)
            | StrikedPayoff::SuperFund(_)
            | StrikedPayoff::SuperShare(_) => Err(QlError::InvalidArgument(
                "cash-or-nothing or asset-or-nothing payoff required".into(),
            )),
        }
    }
}

fn check_inputs(
    spot: Real,
    discount: DiscountFactor,
    dividend_discount: DiscountFactor,
    variance: Real,
) -> Result<()> {
    ql_require!(spot > 0.0, "positive spot value required");
    ql_require!(discount > 0.0, "positive discount required");
    ql_require!(
        dividend_discount > 0.0,
        "positive dividend discount required"
    );
    ql_require!(variance >= 0.0, "negative variance not allowed");
    Ok(())
}

/// Value of a digital paid at expiry if the strike is touched before it
/// (knock-in), or only if it is not (knock-out)
/// (`QuantLib::AmericanPayoffAtExpiry`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmericanPayoffAtExpiry {
    discount: DiscountFactor,
    k: Real,
    x: Real,
    y: Real,
    cum_d1: Real,
    cum_d2: Real,
}

impl AmericanPayoffAtExpiry {
    /// The closed form for `payoff`, a cash-or-nothing or asset-or-nothing
    /// digital whose strike is the barrier.
    ///
    /// # Errors
    /// Returns an error for a non-positive spot or discount, a negative
    /// variance, or a payoff that is not a digital.
    pub fn new(
        spot: Real,
        discount: DiscountFactor,
        dividend_discount: DiscountFactor,
        variance: Real,
        payoff: &StrikedPayoff,
        knock_in: bool,
    ) -> Result<Self> {
        check_inputs(spot, discount, dividend_discount, variance)?;
        let std_dev = variance.sqrt();
        let option_type = payoff.option_type();
        let strike = payoff.strike();
        let forward = spot * dividend_discount / discount;
        let mut mu = (dividend_discount / discount).ln() / variance - 0.5;
        let k = match Digital::of(payoff)? {
            Digital::Cash(cash) => cash,
            Digital::Asset => {
                mu += 1.0;
                forward
            }
        };
        let log_h_s = (strike / spot).ln();
        let log_s_h = (spot / strike).ln();

        // up (call) or down (put), and in or out
        let (eta, phi) = match (option_type, knock_in) {
            (OptionType::Call, true) => (-1.0, 1.0),
            (OptionType::Call, false) => (-1.0, -1.0),
            (OptionType::Put, true) => (1.0, -1.0),
            (OptionType::Put, false) => (1.0, 1.0),
        };

        let (mut cum_d1, mut cum_d2) = if variance >= QL_EPSILON {
            let f = CumulativeNormalDistribution::standard();
            let d1 = phi * (log_s_h / std_dev + mu * std_dev);
            let d2 = eta * (log_h_s / std_dev + mu * std_dev);
            (f.value(d1), f.value(d2))
        } else {
            (
                if log_s_h * phi > 0.0 { 1.0 } else { 0.0 },
                if log_h_s * eta > 0.0 { 1.0 } else { 0.0 },
            )
        };

        let touched = match option_type {
            OptionType::Call => strike <= spot,
            OptionType::Put => strike >= spot,
        };
        if touched {
            // knocked in already, or out
            let p = if knock_in { 0.5 } else { 0.0 };
            (cum_d1, cum_d2) = (p, p);
        }

        let in_the_money = match option_type {
            OptionType::Call => strike < spot,
            OptionType::Put => strike > spot,
        };
        let x = 1.0;
        let mut y = if in_the_money {
            1.0
        } else if cum_d2 == 0.0 {
            // check needed on some extreme cases
            0.0
        } else {
            (strike / spot).powf(2.0 * mu)
        };
        if !knock_in {
            y = -y;
        }
        Ok(Self {
            discount,
            k,
            x,
            y,
            cum_d1,
            cum_d2,
        })
    }

    /// The value.
    pub fn value(&self) -> Real {
        self.discount * self.k * (self.x * self.cum_d1 + self.y * self.cum_d2)
    }
}

/// `ln N(x)`, with the asymptotic tail where `N(x)` underflows.
pub(crate) fn log_cum_normal(x: Real) -> Real {
    if x > -30.0 {
        return CumulativeNormalDistribution::standard().value(x).ln();
    }
    let z2 = 1.0 / (x * x);
    -0.5 * x * x - (-x).ln() - 0.5 * M_TWOPI.ln() + (-z2 * (1.0 - z2 * (3.0 - 15.0 * z2))).ln_1p()
}

/// Value and Greeks of a digital paid as soon as the strike is touched
/// (`QuantLib::AmericanPayoffAtHit`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AmericanPayoffAtHit {
    spot: Real,
    variance: Real,
    std_dev: Real,
    k: Real,
    mu: Real,
    lambda: Real,
    mu_plus_lambda: Real,
    mu_minus_lambda: Real,
    log_h_s: Real,
    d1: Real,
    d2: Real,
    alpha: Real,
    beta: Real,
    dalpha_dd1: Real,
    dbeta_dd2: Real,
    in_the_money: bool,
    forward: Real,
    x: Real,
}

impl AmericanPayoffAtHit {
    /// The closed form for `payoff`, a cash-or-nothing or asset-or-nothing
    /// digital whose strike is the barrier.
    ///
    /// # Errors
    /// Returns an error for a non-positive spot or discount, a negative
    /// variance, or a payoff that is not a digital.
    pub fn new(
        spot: Real,
        discount: DiscountFactor,
        dividend_discount: DiscountFactor,
        variance: Real,
        payoff: &StrikedPayoff,
    ) -> Result<Self> {
        check_inputs(spot, discount, dividend_discount, variance)?;
        let digital = Digital::of(payoff)?;
        let std_dev = variance.sqrt();
        let option_type = payoff.option_type();
        let strike = payoff.strike();
        let log_h_s = (strike / spot).ln();

        // C++'s null-discount branches cannot be reached past the checks
        let mu = (dividend_discount / discount).ln() / variance - 0.5;
        let lambda = (mu * mu - 2.0 * discount.ln() / variance).sqrt();
        let (d1, d2, cum_d1, cum_d2, cum_minus_d1, cum_minus_d2, n_d1, n_d2) =
            if variance >= QL_EPSILON {
                let d1 = log_h_s / std_dev + lambda * std_dev;
                let d2 = d1 - 2.0 * lambda * std_dev;
                let f = CumulativeNormalDistribution::standard();
                // N(-d) directly, since 1 - N(d) loses the tail to cancellation
                (
                    d1,
                    d2,
                    f.value(d1),
                    f.value(d2),
                    f.value(-d1),
                    f.value(-d2),
                    f.derivative(d1),
                    f.derivative(d2),
                )
            } else {
                // C++ leaves d1 and d2 unset here
                let c = if log_h_s > 0.0 { 1.0 } else { 0.0 };
                (0.0, 0.0, c, c, 1.0 - c, 1.0 - c, 0.0, 0.0)
            };

        let (mut alpha, mut dalpha_dd1, mut beta, mut dbeta_dd2) = match option_type {
            // up-and-in: an American call with a digital payoff
            OptionType::Call if strike > spot => (cum_minus_d1, -n_d1, cum_minus_d2, -n_d2),
            // down-and-in: an American put with a digital payoff
            OptionType::Put if strike < spot => (cum_d1, n_d1, cum_d2, n_d2),
            _ => (0.5, 0.0, 0.5, 0.0),
        };

        let mu_plus_lambda = mu + lambda;
        let mu_minus_lambda = mu - lambda;
        let in_the_money = match option_type {
            OptionType::Call => strike < spot,
            OptionType::Put => strike > spot,
        };
        let (forward, x) = if in_the_money {
            (1.0, 1.0)
        } else {
            let mut forward = (strike / spot).powf(mu_plus_lambda);
            let mut x = (strike / spot).powf(mu_minus_lambda);
            // at small variance a power can overflow where the probability it
            // multiplies underflows; the product is finite, so it is taken in logs
            let sign = -option_type.sign();
            let log_norm = 0.5 * M_TWOPI.ln();
            if !forward.is_finite() && variance >= QL_EPSILON {
                alpha = (mu_plus_lambda * log_h_s + log_cum_normal(sign * d1)).exp();
                dalpha_dd1 = sign * (mu_plus_lambda * log_h_s - 0.5 * d1 * d1 - log_norm).exp();
                forward = 1.0;
            }
            if !x.is_finite() && variance >= QL_EPSILON {
                beta = (mu_minus_lambda * log_h_s + log_cum_normal(sign * d2)).exp();
                dbeta_dd2 = sign * (mu_minus_lambda * log_h_s - 0.5 * d2 * d2 - log_norm).exp();
                x = 1.0;
            }
            (forward, x)
        };

        let k = match digital {
            Digital::Cash(cash) => cash,
            Digital::Asset if in_the_money => spot,
            Digital::Asset => strike,
        };
        Ok(Self {
            spot,
            variance,
            std_dev,
            k,
            mu,
            lambda,
            mu_plus_lambda,
            mu_minus_lambda,
            log_h_s,
            d1,
            d2,
            alpha,
            beta,
            dalpha_dd1,
            dbeta_dd2,
            in_the_money,
            forward,
            x,
        })
    }

    /// The value.
    pub fn value(&self) -> Real {
        self.k * (self.forward * self.alpha + self.x * self.beta)
    }

    /// `(dforward/dS, dX/dS)`, zero in the money.
    fn power_deltas(&self) -> (Real, Real) {
        if self.in_the_money {
            (0.0, 0.0)
        } else {
            (
                -self.mu_plus_lambda * self.forward / self.spot,
                -self.mu_minus_lambda * self.x / self.spot,
            )
        }
    }

    /// The sensitivity to the spot.
    pub fn delta(&self) -> Real {
        let temp_delta = -self.spot * self.std_dev;
        let dalpha_ds = self.dalpha_dd1 / temp_delta;
        let dbeta_ds = self.dbeta_dd2 / temp_delta;
        let (dforward_ds, dx_ds) = self.power_deltas();
        self.k
            * (dalpha_ds * self.forward
                + self.alpha * dforward_ds
                + dbeta_ds * self.x
                + self.beta * dx_ds)
    }

    /// The second derivative by the spot.
    pub fn gamma(&self) -> Real {
        let spot = self.spot;
        let temp_delta = -spot * self.std_dev;
        let dalpha_ds = self.dalpha_dd1 / temp_delta;
        let dbeta_ds = self.dbeta_dd2 / temp_delta;
        let d2alpha_ds2 = -dalpha_ds / spot * (1.0 - self.d1 / self.std_dev);
        let d2beta_ds2 = -dbeta_ds / spot * (1.0 - self.d2 / self.std_dev);
        let (dforward_ds, dx_ds) = self.power_deltas();
        let (d2forward_ds2, d2x_ds2) = if self.in_the_money {
            (0.0, 0.0)
        } else {
            (
                self.mu_plus_lambda * self.forward / (spot * spot) * (1.0 + self.mu_plus_lambda),
                self.mu_minus_lambda * self.x / (spot * spot) * (1.0 + self.mu_minus_lambda),
            )
        };
        self.k
            * (d2alpha_ds2 * self.forward
                + dalpha_ds * dforward_ds
                + dalpha_ds * dforward_ds
                + self.alpha * d2forward_ds2
                + d2beta_ds2 * self.x
                + dbeta_ds * dx_ds
                + dbeta_ds * dx_ds
                + self.beta * d2x_ds2)
    }

    /// The sensitivity to the risk-free rate, for a time to `maturity`.
    ///
    /// # Errors
    /// Returns an error if `maturity` is negative.
    pub fn rho(&self, maturity: Time) -> Result<Real> {
        ql_require!(maturity >= 0.0, "negative maturity not allowed");
        // actually D.Dr / T
        let scale = self.lambda * self.std_dev;
        let dalpha_dr = -self.dalpha_dd1 / scale * (1.0 + self.mu);
        let dbeta_dr = self.dbeta_dd2 / scale * (1.0 + self.mu);
        let (dforward_dr, dx_dr) = if self.in_the_money {
            (0.0, 0.0)
        } else {
            let ratio = (1.0 + self.mu) / self.lambda;
            (
                self.forward * (1.0 + ratio) * self.log_h_s / self.variance,
                self.x * (1.0 - ratio) * self.log_h_s / self.variance,
            )
        };
        Ok(maturity
            * self.k
            * (dalpha_dr * self.forward
                + self.alpha * dforward_dr
                + dbeta_dr * self.x
                + self.beta * dx_dr))
    }
}

#[cfg(test)]
mod tests {
    use super::log_cum_normal;

    #[test]
    fn log_cum_normal_both_sides_of_the_switch() {
        // ln N(-5), from erfc
        assert!((log_cum_normal(-5.0) - -15.064_998_393_988_724).abs() < 1e-9);
        // ln N(-40), from the asymptotic series to seven terms (four are kept)
        assert!((log_cum_normal(-40.0) - -804.608_442_013_753_8).abs() < 1e-10);
    }
}
