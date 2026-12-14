//! Analytic Black-Scholes engine for European options
//! (`ql/pricingengines/vanilla/analyticeuropeanengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, ExerciseType};

use crate::BlackCalculator;

/// Prices European options with the Black-Scholes formula
/// (`QuantLib::AnalyticEuropeanEngine`).
///
/// The forward is estimated with the process's risk-free curve; the payoff is
/// discounted with `discount_curve` when one is given (e.g. an OIS curve), and with
/// the risk-free curve otherwise.
///
/// The evaluation date is the risk-free curve's reference date: an option whose
/// exercise date is before it is expired, and is worth nothing with all Greeks zero,
/// as C++'s `Instrument::NPV` reports through `setupExpired`.
#[derive(Clone)]
pub struct AnalyticEuropeanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
}

impl std::fmt::Debug for AnalyticEuropeanEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyticEuropeanEngine")
            .field("process", &self.process)
            .field("separate_discount_curve", &self.discount_curve.is_some())
            .finish()
    }
}

impl AnalyticEuropeanEngine {
    /// Engine discounting with the process's risk-free curve.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            discount_curve: None,
        }
    }

    /// Engine discounting with `discount_curve`.
    pub const fn with_discount_curve(
        process: Arc<GeneralizedBlackScholesProcess>,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            process,
            discount_curve: Some(discount_curve),
        }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// Results of an expired option: no value and no sensitivities
/// (C++ `OneAssetOption::setupExpired`).
pub(crate) fn expired_results() -> OptionResults {
    OptionResults::expired()
}

/// The European Black results the American approximation engines report when
/// early exercise is never optimal: value and all the [`BlackCalculator`] Greeks,
/// with rho, dividend rho and vega/theta times measured by each curve's day
/// counter from its reference date.
pub(crate) fn black_european_results(
    process: &GeneralizedBlackScholesProcess,
    black: &BlackCalculator,
    spot: Real,
    maturity: Date,
) -> Result<OptionResults> {
    let time = |ts: &dyn TermStructure| {
        ts.day_counter()
            .year_fraction(ts.reference_date(), maturity)
    };
    let t_rho = time(process.risk_free_rate().as_ref());
    let t_div = time(process.dividend_yield().as_ref());
    let t_vol = time(process.black_volatility().as_ref());
    Ok(OptionResults {
        value: black.value(),
        delta: Some(black.delta(spot)?),
        delta_forward: Some(black.delta_forward()),
        elasticity: Some(black.elasticity(spot)?),
        gamma: Some(black.gamma(spot)?),
        rho: Some(black.rho(t_rho)?),
        dividend_rho: Some(black.dividend_rho(t_div)?),
        vega: Some(black.vega(t_vol)?),
        theta: Some(black.theta(spot, t_vol)?),
        theta_per_day: Some(black.theta_per_day(spot, t_vol)?),
        strike_sensitivity: Some(black.strike_sensitivity()),
        itm_cash_probability: Some(black.itm_cash_probability()),
        ..OptionResults::default()
    })
}

impl PricingEngine<VanillaOption> for AnalyticEuropeanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let discount_curve = self.discount_curve.as_ref().unwrap_or(risk_free);
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let maturity = exercise.last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let payoff = option.payoff();

        let black_vol = process.black_volatility();
        let dividend_yield = process.dividend_yield();
        let variance = black_vol.black_variance(maturity, payoff.strike(), false)?;
        let dividend_discount = dividend_yield.discount(maturity, false)?;
        let df = discount_curve.discount(maturity, false)?;
        let risk_free_discount = risk_free.discount(maturity, false)?;
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let forward = spot * dividend_discount / risk_free_discount;

        let black = BlackCalculator::with_payoff(payoff, forward, variance.sqrt(), df)?;

        let t_rho = discount_curve
            .day_counter()
            .year_fraction(risk_free.reference_date(), maturity);
        let t_div = dividend_yield
            .day_counter()
            .year_fraction(dividend_yield.reference_date(), maturity);
        let t_vol = black_vol
            .day_counter()
            .year_fraction(black_vol.reference_date(), maturity);
        // C++ catches a failing theta and reports it as missing
        let theta = black.theta(spot, t_vol).ok();
        let tte = black_vol.time_from_reference(maturity);

        let additional_results = [
            ("spot", spot),
            ("dividendDiscount", dividend_discount),
            ("riskFreeDiscount", risk_free_discount),
            ("forward", forward),
            ("strike", payoff.strike()),
            ("volatility", if tte > 0.0 { (variance / tte).sqrt() } else { 0.0 }),
            ("timeToExpiry", tte),
        ]
        .into_iter()
        .map(|(k, v)| (k.to_owned(), v))
        .collect();

        Ok(OptionResults {
            value: black.value(),
            error_estimate: None,
            delta: Some(black.delta(spot)?),
            delta_forward: Some(black.delta_forward()),
            elasticity: Some(black.elasticity(spot)?),
            gamma: Some(black.gamma(spot)?),
            theta,
            theta_per_day: theta.map(|t| t / 365.0),
            vega: Some(black.vega(t_vol)?),
            rho: Some(black.rho(t_rho)?),
            dividend_rho: Some(black.dividend_rho(t_div)?),
            strike_sensitivity: Some(black.strike_sensitivity()),
            itm_cash_probability: Some(black.itm_cash_probability()),
            additional_results,
            additional_labels: std::collections::BTreeMap::new(),
        })
    }
}
