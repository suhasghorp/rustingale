//! Analytic engine for European options with discrete dividends
//! (`ql/pricingengines/vanilla/analyticdividendeuropeanengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{Compounding, Result, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{ExerciseType, Frequency};

use super::analytic_european_engine::expired_results;
use crate::BlackCalculator;

/// Prices European options on a stock paying discrete cash dividends with the
/// escrowed-dividend Black-Scholes formula (`QuantLib::AnalyticDividendEuropeanEngine`).
///
/// The present value of the dividends paid between today and the exercise date,
/// discounted with the risk-free curve over the dividend curve, is taken off the
/// spot, and the Black formula is applied to the remainder. Provides value, delta,
/// gamma, vega, rho and theta (the latter two include the dividends' sensitivity).
#[derive(Clone)]
pub struct AnalyticDividendEuropeanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
}

impl std::fmt::Debug for AnalyticDividendEuropeanEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyticDividendEuropeanEngine")
            .field("process", &self.process)
            .field("dividends", &self.dividends.len())
            .finish()
    }
}

impl AnalyticDividendEuropeanEngine {
    /// Engine for `process` with the cash `dividends`.
    pub const fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        dividends: Vec<Arc<dyn Dividend>>,
    ) -> Self {
        Self { process, dividends }
    }

    /// The dividends.
    pub fn dividends(&self) -> &[Arc<dyn Dividend>] {
        &self.dividends
    }
}

impl PricingEngine<VanillaOption> for AnalyticDividendEuropeanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let process = self.process.as_ref();
        let risk_free = process.risk_free_rate();
        let dividend_yield = process.dividend_yield();
        let settlement = risk_free.reference_date();
        let maturity = exercise.last_date()?;
        if maturity < settlement {
            return Ok(expired_results());
        }
        let payoff = option.payoff();

        let paid: Vec<&Arc<dyn Dividend>> = self
            .dividends
            .iter()
            .filter(|d| (settlement..=maturity).contains(&d.date()))
            .collect();
        let mut riskless = 0.0;
        for d in &paid {
            let date = d.date();
            riskless += d.amount(date)? * risk_free.discount(date, false)?
                / dividend_yield.discount(date, false)?;
        }

        let spot = process.state_variable().value()? - riskless;
        ql_require!(
            spot > 0.0,
            "negative or null underlying after subtracting dividends"
        );
        let dividend_discount = dividend_yield.discount(maturity, false)?;
        let risk_free_discount = risk_free.discount(maturity, false)?;
        let forward = spot * dividend_discount / risk_free_discount;
        let variance =
            process
                .black_volatility()
                .black_variance(maturity, payoff.strike(), false)?;
        let black =
            BlackCalculator::with_payoff(payoff, forward, variance.sqrt(), risk_free_discount)?;

        let black_vol = process.black_volatility();
        let t_vol = black_vol
            .day_counter()
            .year_fraction(black_vol.reference_date(), maturity);

        let rfdc = risk_free.day_counter();
        let dydc = dividend_yield.day_counter();
        let (mut delta_theta, mut delta_rho) = (0.0, 0.0);
        for d in &paid {
            let date = d.date();
            let amount = d.amount(date)?;
            let growth = risk_free.discount(date, false)? / dividend_yield.discount(date, false)?;
            let r = risk_free
                .zero_rate(
                    date,
                    rfdc,
                    Compounding::Continuous,
                    Frequency::Annual,
                    false,
                )?
                .rate();
            let q = dividend_yield
                .zero_rate(
                    date,
                    dydc,
                    Compounding::Continuous,
                    Frequency::Annual,
                    false,
                )?
                .rate();
            delta_theta -= amount * (r - q) * growth;
            let t = process.time(date)?;
            delta_rho += amount * t * risk_free.discount_time(t, false)?
                / dividend_yield.discount_time(t, false)?;
        }
        let t = process.time(maturity)?;
        let delta = black.delta(spot)?;
        // C++ catches a failing theta and reports it as missing
        let theta = black
            .theta(spot, t)
            .ok()
            .map(|theta| theta + delta_theta * delta);

        Ok(OptionResults {
            delta: Some(delta),
            gamma: Some(black.gamma(spot)?),
            vega: Some(black.vega(t_vol)?),
            theta,
            rho: Some(black.rho(t)? + delta_rho * delta),
            ..OptionResults::from_value(black.value())
        })
    }
}
