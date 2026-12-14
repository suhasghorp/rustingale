//! Barone-Adesi and Whaley American approximation
//! (`ql/pricingengines/vanilla/baroneadesiwhaleyengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    DiscountFactor, OptionType, Payoff, QL_EPSILON, Real, Result, StrikedPayoff, StrikedTypePayoff,
    close_n, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::{black_european_results, expired_results};
use crate::BlackCalculator;

/// Prices American options with the Barone-Adesi and Whaley (1987) quadratic
/// approximation (`QuantLib::BaroneAdesiWhaleyApproximationEngine`).
///
/// When early exercise is never optimal (a call without dividends, or a put
/// without interest) the European Black value and Greeks are returned; otherwise
/// only the value. A vanishing variance gives the European value floored at the
/// intrinsic value. Payoff at expiry is not handled, and negative interest rates
/// are rejected when early exercise can be optimal.
#[derive(Debug, Clone)]
pub struct BaroneAdesiWhaleyApproximationEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl BaroneAdesiWhaleyApproximationEngine {
    /// Engine for `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The critical spot above (call) or below (put) which exercise is optimal,
    /// found by Newton iteration to relative accuracy `tolerance` in the strike
    /// (`BaroneAdesiWhaleyApproximationEngine::criticalPrice`).
    ///
    /// # Errors
    /// Returns an error if `risk_free_discount > 1` (negative rates) or the Black
    /// formula fails.
    pub fn critical_price(
        payoff: &impl StrikedTypePayoff,
        risk_free_discount: DiscountFactor,
        dividend_discount: DiscountFactor,
        variance: Real,
        tolerance: Real,
    ) -> Result<Real> {
        ql_require!(
            risk_free_discount <= 1.0,
            "the Barone-Adesi-Whaley approximation is not applicable with negative interest \
             rates (risk-free discount factor: {risk_free_discount})"
        );
        let strike = payoff.strike();
        let option_type = payoff.option_type();
        let std_dev = variance.sqrt();

        // seed value
        let n = 2.0 * (dividend_discount / risk_free_discount).ln() / variance;
        let m = -2.0 * risk_free_discount.ln() / variance;
        let bt = (dividend_discount / risk_free_discount).ln();
        let root = ((n - 1.0) * (n - 1.0) + 4.0 * m).sqrt();
        let mut si = match option_type {
            OptionType::Call => {
                let qu = f64::midpoint(-(n - 1.0), root);
                let su = strike / (1.0 - 1.0 / qu);
                let h = -(bt + 2.0 * std_dev) * strike / (su - strike);
                strike + (su - strike) * (1.0 - h.exp())
            }
            OptionType::Put => {
                let qu = (-(n - 1.0) - root) / 2.0;
                let su = strike / (1.0 - 1.0 / qu);
                let h = (bt - 2.0 * std_dev) * strike / (strike - su);
                let si = su + (strike - su) * h.exp();
                // for a vanishing variance h diverges and the seed overflows; su is
                // its finite limit (the critical price tends to the strike)
                if si > 0.0 && si.is_finite() { si } else { su }
            }
        };

        // Newton-Raphson for the critical price
        let n_cdf = CumulativeNormalDistribution::default();
        let k = big_k(risk_free_discount, variance);
        let sign = match option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let q = f64::midpoint(-(n - 1.0), sign * ((n - 1.0) * (n - 1.0) + 4.0 * k).sqrt());
        // LHS, RHS and the slope b_i at `si`
        let evaluate = |si: Real| -> Result<(Real, Real, Real)> {
            let forward = si * dividend_discount / risk_free_discount;
            let d1 = ((forward / strike).ln() + 0.5 * variance) / std_dev;
            let black = black_formula(
                option_type,
                strike,
                forward,
                std_dev,
                risk_free_discount,
                0.0,
            )?;
            Ok(match option_type {
                OptionType::Call => (
                    si - strike,
                    black + (1.0 - dividend_discount * n_cdf.value(d1)) * si / q,
                    dividend_discount * n_cdf.value(d1) * (1.0 - 1.0 / q)
                        + (1.0 - dividend_discount * n_cdf.derivative(d1) / std_dev) / q,
                ),
                OptionType::Put => (
                    strike - si,
                    black - (1.0 - dividend_discount * n_cdf.value(-d1)) * si / q,
                    -dividend_discount * n_cdf.value(-d1) * (1.0 - 1.0 / q)
                        - (1.0 + dividend_discount * n_cdf.derivative(-d1) / std_dev) / q,
                ),
            })
        };
        let (mut lhs, mut rhs, mut bi) = evaluate(si)?;
        while (lhs - rhs).abs() / strike > tolerance {
            si = match option_type {
                OptionType::Call => (strike + rhs - bi * si) / (1.0 - bi),
                OptionType::Put => (strike - rhs + bi * si) / (1.0 + bi),
            };
            (lhs, rhs, bi) = evaluate(si)?;
        }
        Ok(si)
    }
}

/// `K = 2r / (σ²(1 - e^{-rT}))` from discount factor and variance, `2/σ²T` at `r = 0`.
fn big_k(risk_free_discount: DiscountFactor, variance: Real) -> Real {
    if close_n(risk_free_discount, 1.0, 1000) {
        2.0 / variance
    } else {
        -2.0 * risk_free_discount.ln() / (variance * (1.0 - risk_free_discount))
    }
}

/// Whether early exercise is never optimal: a call with `q ≤ 0` and `q ≤ r`, or a
/// put with `r ≤ 0` and `r ≤ q`, in discount-factor terms.
pub(crate) fn early_exercise_never_optimal(
    option_type: OptionType,
    risk_free_discount: DiscountFactor,
    dividend_discount: DiscountFactor,
) -> bool {
    match option_type {
        OptionType::Call => dividend_discount >= 1.0 && dividend_discount >= risk_free_discount,
        OptionType::Put => risk_free_discount >= 1.0 && risk_free_discount >= dividend_discount,
    }
}

/// Market quantities an American approximation needs at the last exercise date.
pub(crate) struct AmericanMarket {
    pub variance: Real,
    pub dividend_discount: DiscountFactor,
    pub risk_free_discount: DiscountFactor,
    pub spot: Real,
    pub black: BlackCalculator,
}

/// Checks the exercise (American, no payoff at expiry) and reads the market at its
/// last date; `None` if the option has expired.
pub(crate) fn american_market(
    process: &GeneralizedBlackScholesProcess,
    option: &VanillaOption,
) -> Result<Option<AmericanMarket>> {
    let exercise = option.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::American,
        "not an American Option"
    );
    ql_require!(!exercise.payoff_at_expiry(), "payoff at expiry not handled");
    let maturity = exercise.last_date()?;
    if maturity < process.risk_free_rate().reference_date() {
        return Ok(None);
    }
    let payoff = option.payoff();
    let variance = process
        .black_volatility()
        .black_variance(maturity, payoff.strike(), false)?;
    let dividend_discount = process.dividend_yield().discount(maturity, false)?;
    let risk_free_discount = process.risk_free_rate().discount(maturity, false)?;
    let spot = process.state_variable().value()?;
    ql_require!(spot > 0.0, "negative or null underlying given");
    let forward = spot * dividend_discount / risk_free_discount;
    let black = BlackCalculator::with_payoff(payoff, forward, variance.sqrt(), risk_free_discount)?;
    Ok(Some(AmericanMarket {
        variance,
        dividend_discount,
        risk_free_discount,
        spot,
        black,
    }))
}

impl PricingEngine<VanillaOption> for BaroneAdesiWhaleyApproximationEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let Some(market) = american_market(&self.process, option)? else {
            return Ok(expired_results());
        };
        let AmericanMarket {
            variance,
            dividend_discount,
            risk_free_discount,
            spot,
            black,
        } = market;
        let payoff: &StrikedPayoff = option.payoff();
        let option_type = payoff.option_type();

        if early_exercise_never_optimal(option_type, risk_free_discount, dividend_discount) {
            return black_european_results(
                &self.process,
                &black,
                spot,
                option.exercise().last_date()?,
            );
        }
        if variance < QL_EPSILON {
            // no time value: the critical-price calculation degenerates, and the
            // American price is the European one floored at intrinsic
            return Ok(OptionResults::from_value(
                black.value().max(payoff.value(spot)),
            ));
        }

        // early exercise can be optimal
        let n_cdf = CumulativeNormalDistribution::default();
        let sk = Self::critical_price(
            payoff,
            risk_free_discount,
            dividend_discount,
            variance,
            1e-6,
        )?;
        let forward_sk = sk * dividend_discount / risk_free_discount;
        let d1 = ((forward_sk / payoff.strike()).ln() + 0.5 * variance) / variance.sqrt();
        let n = 2.0 * (dividend_discount / risk_free_discount).ln() / variance;
        let k = big_k(risk_free_discount, variance);
        let root = ((n - 1.0) * (n - 1.0) + 4.0 * k).sqrt();
        let value = match option_type {
            OptionType::Call => {
                let q = f64::midpoint(-(n - 1.0), root);
                let a = (sk / q) * (1.0 - dividend_discount * n_cdf.value(d1));
                if spot < sk {
                    black.value() + a * (spot / sk).powf(q)
                } else {
                    spot - payoff.strike()
                }
            }
            OptionType::Put => {
                let q = (-(n - 1.0) - root) / 2.0;
                let a = -(sk / q) * (1.0 - dividend_discount * n_cdf.value(-d1));
                if spot > sk {
                    black.value() + a * (spot / sk).powf(q)
                } else {
                    payoff.strike() - spot
                }
            }
        };
        Ok(OptionResults::from_value(value))
    }
}
