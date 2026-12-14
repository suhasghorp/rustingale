//! Ju-Zhong quadratic American approximation
//! (`ql/pricingengines/vanilla/juquadraticengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Payoff, QL_EPSILON, Result, StrikedTypePayoff, close_n};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula::black_formula;

use super::analytic_european_engine::{black_european_results, expired_results};
use super::barone_adesi_whaley_engine::{
    AmericanMarket, BaroneAdesiWhaleyApproximationEngine, american_market,
    early_exercise_never_optimal,
};

/// Prices American options with the Ju and Zhong (1999) improvement of the
/// Barone-Adesi and Whaley quadratic approximation
/// (`QuantLib::JuQuadraticApproximationEngine`).
///
/// Value, delta and gamma when early exercise can be optimal (the value is floored
/// at the exercise value); the European Black value and Greeks when it never is.
/// The formulas are written in terms of `α/h` so that a vanishing risk-free rate
/// stays finite, as in current C++.
#[derive(Debug, Clone)]
pub struct JuQuadraticApproximationEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl JuQuadraticApproximationEngine {
    /// Engine for `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<VanillaOption> for JuQuadraticApproximationEngine {
    type Results = OptionResults;

    #[expect(
        clippy::too_many_lines,
        reason = "transcribes the C++ formulas in one place"
    )]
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
        let payoff = option.payoff();
        let option_type = payoff.option_type();
        let strike = payoff.strike();

        if early_exercise_never_optimal(option_type, risk_free_discount, dividend_discount) {
            return black_european_results(
                &self.process,
                &black,
                spot,
                option.exercise().last_date()?,
            );
        }
        if variance < QL_EPSILON {
            return Ok(OptionResults::from_value(
                black.value().max(payoff.value(spot)),
            ));
        }

        // early exercise can be optimal
        let n_cdf = CumulativeNormalDistribution::default();
        let n_pdf = NormalDistribution::default();
        let std_dev = variance.sqrt();
        let sk = BaroneAdesiWhaleyApproximationEngine::critical_price(
            payoff,
            risk_free_discount,
            dividend_discount,
            variance,
            1e-6,
        )?;
        let forward_sk = sk * dividend_discount / risk_free_discount;

        let alpha = -2.0 * risk_free_discount.ln() / variance;
        let beta = 2.0 * (dividend_discount / risk_free_discount).ln() / variance;
        let h = 1.0 - risk_free_discount;
        let phi = match option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        // α and h vanish with the risk-free rate but α/h tends to 2/σ²T; the
        // formulas use α/h, α·λ' and α·V_E_h so nothing diverges
        let alpha_over_h = if close_n(risk_free_discount, 1.0, 1000) {
            2.0 / variance
        } else {
            alpha / h
        };
        let temp_root = ((beta - 1.0) * (beta - 1.0) + 4.0 * alpha_over_h).sqrt();
        let lambda = f64::midpoint(-(beta - 1.0), phi * temp_root);
        let alpha_lambda_prime = -phi * alpha_over_h * alpha_over_h / temp_root;

        let black_sk = black_formula(
            option_type,
            strike,
            forward_sk,
            std_dev,
            risk_free_discount,
            0.0,
        )?;
        let h_a = phi * (sk - strike) - black_sk;

        let d1_sk = ((forward_sk / strike).ln() + 0.5 * variance) / std_dev;
        let d2_sk = d1_sk - std_dev;
        // α times the terms of V_E_h; α / ln(df_r) is exactly -2/σ²T
        let part1 = forward_sk * n_pdf.value(d1_sk) / std_dev;
        let part2 =
            2.0 * phi * forward_sk * n_cdf.value(phi * d1_sk) * dividend_discount.ln() / variance;
        let part3 = phi * alpha * strike * n_cdf.value(phi * d2_sk);
        let alpha_v_e_h = part1 + part2 + part3;

        let denominator = 2.0 * lambda + beta - 1.0;
        let b = (1.0 - h) * alpha_lambda_prime / (2.0 * denominator);
        let c = -((1.0 - h) / denominator)
            * (alpha_v_e_h / h_a + alpha_over_h + alpha_lambda_prime / denominator);
        let log_ratio = (spot / sk).ln();
        let chi = log_ratio * (b * log_ratio + c);

        if phi * (sk - spot) <= 0.0 {
            return Ok(OptionResults {
                delta: Some(phi),
                gamma: Some(0.0),
                ..OptionResults::from_value(phi * (spot - strike))
            });
        }

        let value = black.value() + h_a * (spot / sk).powf(lambda) / (1.0 - chi);
        let temp_chi_prime = (2.0 * b / spot) * log_ratio;
        let chi_prime = temp_chi_prime + c / spot;
        let chi_double_prime = 2.0 * b / (spot * spot) - temp_chi_prime / spot - c / (spot * spot);
        let forward = spot * dividend_discount / risk_free_discount;
        let d1_s = ((forward / strike).ln() + 0.5 * variance) / std_dev;
        let one_minus_chi = 1.0 - chi;
        let premium = (phi * (sk - strike) - black_sk) * (spot / sk).powf(lambda);
        // the original paper has a typo: the first terms are the Black-Scholes
        // delta and gamma
        let delta = phi * dividend_discount * n_cdf.value(phi * d1_s)
            + (lambda / (spot * one_minus_chi) + chi_prime / (one_minus_chi * one_minus_chi))
                * premium;
        let gamma = dividend_discount * n_pdf.value(phi * d1_s) / (spot * std_dev)
            + (2.0 * lambda * chi_prime / (spot * one_minus_chi * one_minus_chi)
                + 2.0 * chi_prime * chi_prime / one_minus_chi.powi(3)
                + chi_double_prime / (one_minus_chi * one_minus_chi)
                + lambda * (lambda - 1.0) / (spot * spot * one_minus_chi))
                * premium;

        // deep in the money the correction can fall below the exercise value,
        // which the holder can always take instead
        let exercise_value = payoff.value(spot);
        Ok(if value < exercise_value {
            OptionResults {
                delta: Some(phi),
                gamma: Some(0.0),
                ..OptionResults::from_value(exercise_value)
            }
        } else {
            OptionResults {
                delta: Some(delta),
                gamma: Some(gamma),
                ..OptionResults::from_value(value)
            }
        })
    }
}
