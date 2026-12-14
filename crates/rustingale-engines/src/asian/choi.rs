//! Choi engine for discrete arithmetic average-price Asian options
//! (`ql/pricingengines/asian/choiasianengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    AverageType, BasketOption, BasketPayoff, DiscreteAveragingAsianOption, OptionResults,
    PricingEngine,
};
use rustingale_math::Matrix;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::volatility::{BlackConstantVol, BlackVolTermStructure};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::{Date, Exercise, ExerciseType};

use crate::basket::ChoiBasketEngine;
use crate::vanilla::expired_results;

/// Prices European options on the arithmetic average of discrete fixings as
/// options on a basket of the fixings, with [`ChoiBasketEngine`]
/// (`QuantLib::ChoiAsianEngine`; J. Choi, "Sum of all Black-Scholes-Merton
/// models", 2018).
///
/// Each future fixing becomes an asset with zero rates, its forward as spot
/// and a constant volatility giving its Black variance to the fixing date;
/// the fixings' correlations come from their variances, as for one Brownian
/// motion. A fixing today counts as a past fixing at the spot. With one
/// future fixing the Black formula is used, with none the payoff of the
/// known average. Only the value is given.
///
/// As in C++, the effective strike (the strike less the accrued part of the
/// average) must not be negative, and every fixing date of an option built
/// with [`DiscreteAveragingAsianOption::seasoned`] counts as a future
/// fixing.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct ChoiAsianEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    lambda: Real,
    max_integration_steps: Size,
}

impl ChoiAsianEngine {
    /// Engine on `process`, with C++'s defaults: `lambda` 15 and at most
    /// `2 << 21` integration points.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            lambda: 15.0,
            max_integration_steps: 2 << 21,
        }
    }

    /// The basket engine's integration width `lambda`.
    ///
    /// # Errors
    /// Returns an error if `lambda` is not positive.
    pub fn with_lambda(mut self, lambda: Real) -> Result<Self> {
        ql_require!(lambda > 0.0, "lambda must be positive");
        self.lambda = lambda;
        Ok(self)
    }

    /// The basket engine's maximum number of integration points.
    #[must_use]
    pub const fn with_max_integration_steps(mut self, steps: Size) -> Self {
        self.max_integration_steps = steps;
        self
    }

    /// The value of the basket of `fixing_dates` (more than one), each
    /// weighted `weight`, at the effective `strike`.
    fn basket_value(
        &self,
        payoff: &PlainVanillaPayoff,
        strike: Real,
        fixing_dates: &[Date],
        weight: Real,
    ) -> Result<Real> {
        let process = &self.process;
        let r_ts = process.risk_free_rate();
        let q_ts = process.dividend_yield();
        let vol_ts = process.black_volatility();
        let vol_ref_date = vol_ts.reference_date();
        let vol_dc = vol_ts.day_counter().clone();

        let fixing_times: Vec<Real> = fixing_dates
            .iter()
            .map(|&d| vol_dc.year_fraction(vol_ref_date, d))
            .collect();
        let variances = fixing_dates
            .iter()
            .map(|&d| vol_ts.black_variance(d, strike, false))
            .collect::<Result<Vec<Real>>>()?;

        let n = fixing_dates.len();
        let mut rho = Matrix::zeros(n, n);
        for i in 0..n {
            for j in i..n {
                let r = variances[i] / (variances[i] * variances[j]).sqrt();
                rho[(i, j)] = r;
                rho[(j, i)] = r;
            }
        }

        let zero_ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
            r_ts.reference_date(),
            0.0,
            r_ts.day_counter().clone(),
        )?);
        let last_time = fixing_times[n - 1];
        let processes = fixing_dates
            .iter()
            .zip(&fixing_times)
            .map(|(&d, &t)| {
                // C++ reads the volatility at the option's strike
                let sig = vol_ts.black_vol(d, payoff.strike(), false)? * (t / last_time).sqrt();
                let forward = process.x0() * q_ts.discount(d, false)? / r_ts.discount(d, false)?;
                let vol: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
                    vol_ref_date,
                    vol_ts.calendar().clone(),
                    sig,
                    vol_dc.clone(),
                ));
                Ok(Arc::new(GeneralizedBlackScholesProcess::new(
                    rustingale_core::SimpleQuote::new(forward).into_arc(),
                    Arc::clone(&zero_ts),
                    Arc::clone(&zero_ts),
                    vol,
                )))
            })
            .collect::<Result<Vec<_>>>()?;

        let basket = BasketOption::new(
            BasketPayoff::average(
                PlainVanillaPayoff::new(payoff.option_type(), strike),
                vec![weight; n],
            ),
            Exercise::european(fixing_dates[n - 1]),
        );
        let engine = ChoiBasketEngine::new(processes, rho)?
            .with_lambda(self.lambda)?
            .with_max_integration_steps(self.max_integration_steps);
        Ok(engine.calculate(&basket)?.value)
    }
}

impl PricingEngine<DiscreteAveragingAsianOption> for ChoiAsianEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = &self.process;
        let r_ts = process.risk_free_rate();
        let exercise_date = option.exercise().last_date()?;
        if exercise_date < r_ts.reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            option.average_type() == AverageType::Arithmetic,
            "must be Average::Type Arithmetic"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not a European Option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(rustingale_core::QlError::InvalidArgument(
                "non plain vanilla payoff given".into(),
            ));
        };

        let averaging = option.averaging(r_ts.reference_date())?;
        let mut fixing_dates = averaging.fixing_dates;
        fixing_dates.sort_unstable();
        let mut past_fixings = averaging.past_fixings;
        let mut running_accumulator = averaging.running_accumulator;

        // a fixing today is a past one, at the spot
        if let Some(&first) = fixing_dates.first()
            && process.time(first)? == 0.0
        {
            fixing_dates.remove(0);
            past_fixings += 1;
            running_accumulator += process.x0();
        }
        let future_fixings = fixing_dates.len();
        let discount = r_ts.discount(exercise_date, false)?;

        let (Some(&first), Some(&last)) = (fixing_dates.first(), fixing_dates.last()) else {
            ql_require!(past_fixings > 0, "no past fixings given");
            let average = running_accumulator / past_fixings as Real;
            return Ok(OptionResults::from_value(payoff.value(average) * discount));
        };

        ql_require!(
            last <= exercise_date,
            "last fixing date must be before exercise date"
        );
        ql_require!(
            process.time(first)? >= 0.0,
            "first fixing date is in the past"
        );
        ql_require!(
            fixing_dates.windows(2).all(|w| w[0] != w[1]),
            "two fixing dates are the same"
        );

        let m = (past_fixings + future_fixings) as Real;
        let accrued_average = if past_fixings == 0 {
            0.0
        } else {
            running_accumulator / m
        };
        let strike = payoff.strike() - accrued_average;
        ql_require!(strike >= 0.0, "effective strike should to be positive");

        let value = if future_fixings > 1 {
            self.basket_value(payoff, strike, &fixing_dates, 1.0 / m)? * discount
        } else {
            let q_ts = process.dividend_yield();
            let forward =
                process.x0() / m * q_ts.discount(last, false)? / r_ts.discount(last, false)?;
            let variance = process
                .black_volatility()
                .black_variance(last, strike, false)?;
            black_formula(
                payoff.option_type(),
                strike,
                forward,
                variance.sqrt(),
                discount,
                0.0,
            )?
        };
        Ok(OptionResults::from_value(value))
    }
}
