//! Semi-analytic engine for European options with cash dividends
//! (`ql/pricingengines/vanilla/cashdividendeuropeanengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{
    OptionType, PlainVanillaPayoff, QL_EPSILON, QlError, Real, Result, SimpleQuote, StrikedPayoff,
    StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    BasketOption, BasketPayoff, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::Matrix;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{BlackConstantVol, BlackVolTermStructure};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::{Date, Exercise, ExerciseType};

use super::analytic_european_engine::expired_results;
use super::{AnalyticDividendEuropeanEngine, AnalyticEuropeanEngine, CashDividendModel};
use crate::basket::ChoiBasketEngine;

/// Prices European options on a stock paying cash dividends as an option on
/// a basket (`QuantLib::CashDividendEuropeanEngine`; J. Healy, "The pricing
/// of vanilla options with cash dividends as a classic vanilla basket option
/// problem", 2021).
///
/// With the [`Spot`](CashDividendModel::Spot) model the spot drops by each
/// dividend; the call is then a put, struck at the spot, on the basket of
/// the dividends paid up to maturity and the strike paid at maturity, each
/// an asset with its own forward and variance, priced by
/// [`ChoiBasketEngine`] (`lambda` 10, at most 2000 points, control variate);
/// the put follows by parity. Without dividends, this is the Black-Scholes
/// value. With the [`Escrowed`](CashDividendModel::Escrowed) model, or a
/// single dividend paid today, [`AnalyticDividendEuropeanEngine`] is used.
/// Only the value is given.
///
/// The dividends counted are the positive ones from the risk-free curve's
/// reference date to the exercise date; an option whose exercise date is
/// before that date is expired and worth nothing.
#[derive(Clone)]
pub struct CashDividendEuropeanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    dividends: Vec<Arc<dyn Dividend>>,
    model: CashDividendModel,
}

impl std::fmt::Debug for CashDividendEuropeanEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CashDividendEuropeanEngine")
            .field("process", &self.process)
            .field("dividends", &self.dividends.len())
            .field("model", &self.model)
            .finish()
    }
}

impl CashDividendEuropeanEngine {
    /// Engine for `process` with the cash `dividends`, under the spot model.
    pub const fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        dividends: Vec<Arc<dyn Dividend>>,
    ) -> Self {
        Self {
            process,
            dividends,
            model: CashDividendModel::Spot,
        }
    }

    /// The cash dividend model.
    #[must_use]
    pub const fn with_cash_dividend_model(mut self, model: CashDividendModel) -> Self {
        self.model = model;
        self
    }

    /// The value of the put, struck at the spot, on the basket of the
    /// `underlyings` (amounts and dates, more than one), forward to maturity.
    fn basket_put(
        &self,
        underlyings: &[(Real, Date)],
        strike: Real,
        maturity_date: Date,
    ) -> Result<Real> {
        let process = &self.process;
        let r_ts = process.risk_free_rate();
        let q_ts = process.dividend_yield();
        let vol_ts = process.black_volatility();
        let settlement = r_ts.reference_date();
        let maturity = process.time(maturity_date)?;
        let r_dc = r_ts.day_counter().clone();
        let zero_ts: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(settlement, 0.0, r_dc.clone())?);

        let variances = underlyings
            .iter()
            .map(|&(_, date)| vol_ts.black_variance(date, strike, false))
            .collect::<Result<Vec<Real>>>()?;
        let processes = underlyings
            .iter()
            .zip(&variances)
            .map(|(&(amount, date), &variance)| {
                let r_mod = r_ts.discount(date, false)?.ln() / maturity;
                let q_mod = q_ts.discount(date, false)?.ln() / maturity;
                let vol: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
                    vol_ts.reference_date(),
                    vol_ts.calendar().clone(),
                    (variance / maturity).sqrt(),
                    vol_ts.day_counter().clone(),
                ));
                Ok(Arc::new(GeneralizedBlackScholesProcess::new(
                    SimpleQuote::new(amount).into_arc(),
                    Arc::new(FlatForward::continuous(
                        settlement,
                        q_mod - r_mod,
                        r_dc.clone(),
                    )?),
                    Arc::clone(&zero_ts),
                    vol,
                )))
            })
            .collect::<Result<Vec<_>>>()?;

        let n = underlyings.len();
        let mut rho = Matrix::identity(n);
        for i in 0..n {
            for j in 0..i {
                let r = if variances[j] > QL_EPSILON {
                    variances[j] / (variances[i] * variances[j]).sqrt()
                } else {
                    QL_EPSILON
                };
                rho[(i, j)] = r;
                rho[(j, i)] = r;
            }
        }

        let basket = BasketOption::new(
            BasketPayoff::average(
                PlainVanillaPayoff::new(OptionType::Put, process.x0()),
                vec![1.0; n],
            ),
            Exercise::european(maturity_date),
        );
        let engine = ChoiBasketEngine::new(processes, rho)?
            .with_lambda(10.0)?
            .with_max_integration_steps(2000)
            .with_control_variate();
        Ok(engine.calculate(&basket)?.value)
    }
}

impl PricingEngine<VanillaOption> for CashDividendEuropeanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-striked payoff given".into()));
        };
        let strike = payoff.strike();
        let process = &self.process;
        let r_ts = process.risk_free_rate();
        let q_ts = process.dividend_yield();
        let settlement = r_ts.reference_date();
        let maturity_date = exercise.last_date()?;
        if maturity_date < settlement {
            return Ok(expired_results());
        }

        let mut dividends = Vec::with_capacity(self.dividends.len());
        for d in &self.dividends {
            let date = d.date();
            let amount = d.amount(date)?;
            if (settlement..=maturity_date).contains(&date) && amount > 0.0 {
                dividends.push((amount, date));
            }
        }
        dividends.sort_by_key(|&(_, date)| date);

        if self.model == CashDividendModel::Escrowed
            || (dividends.len() == 1 && dividends[0].1 == settlement)
        {
            return AnalyticDividendEuropeanEngine::new(
                Arc::clone(process),
                self.dividends.clone(),
            )
            .calculate(option)
            .map(|r| OptionResults::from_value(r.value));
        }

        // the dividends and the strike, paid at maturity
        let mut underlyings = dividends.clone();
        match underlyings.last_mut() {
            Some((amount, date)) if *date == maturity_date => *amount += strike,
            _ => underlyings.push((strike, maturity_date)),
        }

        if underlyings.len() == 1 {
            let vanilla = VanillaOption::new(
                PlainVanillaPayoff::new(payoff.option_type(), underlyings[0].0),
                exercise.clone(),
            );
            return AnalyticEuropeanEngine::new(Arc::clone(process))
                .calculate(&vanilla)
                .map(|r| OptionResults::from_value(r.value));
        }

        let q_discount = q_ts.discount(maturity_date, false)?;
        let call = self.basket_put(&underlyings, strike, maturity_date)? * q_discount;
        let value = match payoff.option_type() {
            OptionType::Call => call,
            OptionType::Put => {
                let mut discounted_dividends = 0.0;
                for &(amount, date) in &dividends {
                    discounted_dividends +=
                        amount * r_ts.discount(date, false)? / q_ts.discount(date, false)?;
                }
                let r_discount = r_ts.discount(maturity_date, false)?;
                let forward = (process.x0() - discounted_dividends) * q_discount / r_discount;
                call - (forward - strike) * r_discount
            }
        };
        Ok(OptionResults::from_value(value))
    }
}
