//! Analytic engine for American binary barrier options
//! (`ql/pricingengines/barrier/analyticbinarybarrierengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, QL_EPSILON, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Exercise, ExerciseType};

use crate::american_payoff::log_cum_normal;
use crate::vanilla::{AnalyticEuropeanEngine, expired_results};

/// Prices cash-or-nothing and asset-or-nothing options paid at expiry with a
/// single barrier, monitored continuously from today
/// (`QuantLib::AnalyticBinaryBarrierEngine`; Haug, *Option Pricing Formulas*,
/// 2nd ed., section 4.19.5).
///
/// The option needs an American exercise from today paid at expiry; its
/// rebate is ignored. A knocked-out option is worth nothing; a knocked-in one
/// is the European digital, priced (with its Greeks) by
/// [`AnalyticEuropeanEngine`]. Otherwise only the value is given.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticBinaryBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticBinaryBarrierEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

/// The probability-like weights `(N(x1), N(x2), N(y1), N(y2))` and the
/// reflection factor `(H/S)^(2μ)`.
struct Weights {
    cum_x1: Real,
    cum_x2: Real,
    cum_y1: Real,
    cum_y2: Real,
    h_s_2mu: Real,
}

impl PricingEngine<BarrierOption> for AnalyticBinaryBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let exercise = option.exercise();
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            exercise.exercise_type() == ExerciseType::American,
            "non-American exercise given"
        );
        ql_require!(exercise.payoff_at_expiry(), "payoff must be at expiry");
        let black_vol = process.black_volatility();
        ql_require!(
            exercise.date(0)? <= black_vol.reference_date(),
            "American option with window exercise not handled yet"
        );
        let payoff = option.payoff();
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let variance = black_vol.black_variance(last_date, payoff.strike(), false)?;
        let barrier = option.barrier();
        ql_require!(barrier > 0.0, "positive barrier value required");
        let barrier_type = option.barrier_type();

        let touched = if barrier_type.is_down() {
            spot <= barrier
        } else {
            spot >= barrier
        };
        if touched && !barrier_type.is_knock_in() {
            // knocked out, no value
            let zero = Some(0.0);
            return Ok(OptionResults {
                delta: zero,
                gamma: zero,
                vega: zero,
                theta: zero,
                rho: zero,
                dividend_rho: zero,
                ..OptionResults::from_value(0.0)
            });
        }
        if touched {
            // knocked in: a European digital
            let european = VanillaOption::new(*payoff, Exercise::european(last_date));
            let results = AnalyticEuropeanEngine::new(Arc::clone(process)).calculate(&european)?;
            return Ok(OptionResults {
                delta: results.delta,
                gamma: results.gamma,
                vega: results.vega,
                theta: results.theta,
                rho: results.rho,
                dividend_rho: results.dividend_rho,
                ..OptionResults::from_value(results.value)
            });
        }

        let discount = process.risk_free_rate().discount(last_date, false)?;
        let dividend_discount = process.dividend_yield().discount(last_date, false)?;
        ql_require!(discount > 0.0, "positive discount required");
        ql_require!(
            dividend_discount > 0.0,
            "positive dividend discount required"
        );
        ql_require!(variance >= 0.0, "negative variance not allowed");
        let value = payoff_at_expiry(
            spot,
            variance,
            discount,
            dividend_discount,
            payoff,
            barrier,
            barrier_type,
        )?;
        Ok(OptionResults::from_value(value))
    }
}

/// C++'s `AnalyticBinaryBarrierEngine_helper::payoffAtExpiry`.
fn payoff_at_expiry(
    spot: Real,
    variance: Real,
    discount: Real,
    dividend_discount: Real,
    payoff: &StrikedPayoff,
    barrier: Real,
    barrier_type: BarrierType,
) -> Result<Real> {
    let option_type = payoff.option_type();
    let strike = payoff.strike();
    let std_dev = variance.sqrt();
    let mut mu = (dividend_discount / discount).ln() / variance - 0.5;
    let k = match payoff {
        StrikedPayoff::CashOrNothing(p) => p.cash_payoff(),
        StrikedPayoff::AssetOrNothing(_) => {
            mu += 1.0;
            spot * dividend_discount / discount
        }
        // C++ leaves the amount at zero
        StrikedPayoff::PlainVanilla(_)
        | StrikedPayoff::Gap(_)
        | StrikedPayoff::SuperFund(_)
        | StrikedPayoff::SuperShare(_) => {
            return Err(QlError::InvalidArgument(
                "cash-or-nothing or asset-or-nothing payoff required".into(),
            ));
        }
    };

    let log_s_x = (spot / strike).ln();
    let log_s_h = (spot / barrier).ln();
    let log_h_s = (barrier / spot).ln();
    let log_h2_sx = (barrier * barrier / (spot * strike)).ln();
    let eta = if barrier_type.is_down() { 1.0 } else { -1.0 };
    let phi = option_type.sign();

    let weights = if variance >= QL_EPSILON {
        // mu * stddev instead of (mu + 1) * stddev: the asset-or-nothing mu
        // is already mu + 1
        let x1 = phi * (log_s_x / std_dev + mu * std_dev);
        let x2 = phi * (log_s_h / std_dev + mu * std_dev);
        let y1 = eta * (log_h2_sx / std_dev + mu * std_dev);
        let y2 = eta * (log_h_s / std_dev + mu * std_dev);
        let f = CumulativeNormalDistribution::standard();
        let h_s_2mu = (barrier / spot).powf(2.0 * mu);
        if h_s_2mu.is_finite() {
            Weights {
                cum_x1: f.value(x1),
                cum_x2: f.value(x2),
                cum_y1: f.value(y1),
                cum_y2: f.value(y2),
                h_s_2mu,
            }
        } else {
            // at small variance (H/S)^(2 mu) can overflow where N(y)
            // underflows; the product is finite, so it is taken in logs
            Weights {
                cum_x1: f.value(x1),
                cum_x2: f.value(x2),
                cum_y1: (2.0 * mu * log_h_s + log_cum_normal(y1)).exp(),
                cum_y2: (2.0 * mu * log_h_s + log_cum_normal(y2)).exp(),
                h_s_2mu: 1.0,
            }
        }
    } else {
        // as in C++, the indicators ignore the option's and the barrier's
        // directions, and an overflowing power times a zero one is NaN
        let indicator = |x: Real| if x > 0.0 { 1.0 } else { 0.0 };
        Weights {
            cum_x1: indicator(log_s_x),
            cum_x2: indicator(log_s_h),
            cum_y1: indicator(log_h2_sx),
            cum_y2: indicator(log_h_s),
            h_s_2mu: (barrier / spot).powf(2.0 * mu),
        }
    };
    let Weights {
        cum_x1,
        cum_x2,
        cum_y1,
        cum_y2,
        h_s_2mu,
    } = weights;

    let above = strike >= barrier;
    // Haug's B1-B4 terms
    let alpha = match (barrier_type, option_type) {
        (BarrierType::DownIn, OptionType::Call) if above => h_s_2mu * cum_y1,
        (BarrierType::DownIn, OptionType::Call) => cum_x1 - cum_x2 + h_s_2mu * cum_y2,
        (BarrierType::DownIn, OptionType::Put) if above => cum_x2 + h_s_2mu * (-cum_y1 + cum_y2),
        (BarrierType::DownIn, OptionType::Put) => cum_x1,
        (BarrierType::UpIn, OptionType::Call) if above => cum_x1,
        (BarrierType::UpIn, OptionType::Call) => cum_x2 + h_s_2mu * (-cum_y1 + cum_y2),
        (BarrierType::UpIn, OptionType::Put) if above => cum_x1 - cum_x2 + h_s_2mu * cum_y2,
        (BarrierType::UpIn, OptionType::Put) => h_s_2mu * cum_y1,
        (BarrierType::DownOut, OptionType::Call) if above => cum_x1 - h_s_2mu * cum_y1,
        (BarrierType::DownOut, OptionType::Call) => cum_x2 - h_s_2mu * cum_y2,
        (BarrierType::DownOut, OptionType::Put) if above => {
            cum_x1 - cum_x2 + h_s_2mu * (cum_y1 - cum_y2)
        }
        (BarrierType::DownOut, OptionType::Put) => 0.0,
        (BarrierType::UpOut, OptionType::Call) if above => 0.0,
        (BarrierType::UpOut, OptionType::Call) => cum_x1 - cum_x2 + h_s_2mu * (cum_y1 - cum_y2),
        (BarrierType::UpOut, OptionType::Put) if above => cum_x2 - h_s_2mu * cum_y2,
        (BarrierType::UpOut, OptionType::Put) => cum_x1 - h_s_2mu * cum_y1,
    };
    Ok(discount * k * alpha)
}
