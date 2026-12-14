//! Variance swaps priced by a replicating portfolio of options
//! (`ql/pricingengines/forward/replicatingvarianceswapengine.hpp`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, PlainVanillaPayoff, Real, Result, StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{PricingEngine, VanillaOption, VarianceSwap, VarianceSwapResults};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{Exercise, Frequency};

use crate::AnalyticEuropeanEngine;

/// Prices variance swaps by the cost of the options replicating the
/// log contract (`QuantLib::ReplicatingVarianceSwapEngine`; Demeterfi,
/// Derman, Kamal and Zou, 1999).
///
/// The log payoff is approximated piecewise linearly by calls at the call
/// strikes and puts at the put strikes, each side closed by a strike `dk`
/// beyond its last; the options are priced by [`AnalyticEuropeanEngine`]
/// on the process. As in C++, the rate is the zero rate to maturity
/// (extrapolated), and the replicating options and weights are returned.
/// A swap maturing on or before the risk-free curve's reference date is
/// expired: worth nothing, with no variance.
#[derive(Debug, Clone)]
pub struct ReplicatingVarianceSwapEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    dk: Real,
    call_strikes: Vec<Real>,
    put_strikes: Vec<Real>,
}

impl ReplicatingVarianceSwapEngine {
    /// Engine on `process` replicating with calls at `call_strikes` and puts
    /// at `put_strikes`, the end strikes `dk` beyond (C++'s default is 5).
    ///
    /// # Errors
    /// Returns an error if either strike list is empty, a put strike is not
    /// above `dk`, or the lowest call strike is not the highest put strike.
    /// C++ accepts put strikes down to zero and clamps the end strike below
    /// them to zero, where the log payoff and the value are infinite or NaN.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        dk: Real,
        call_strikes: Vec<Real>,
        put_strikes: Vec<Real>,
    ) -> Result<Self> {
        ql_require!(
            !call_strikes.is_empty() && !put_strikes.is_empty(),
            "no strike(s) given"
        );
        let min = |strikes: &[Real]| strikes.iter().copied().fold(Real::INFINITY, Real::min);
        let max_put = put_strikes
            .iter()
            .copied()
            .fold(Real::NEG_INFINITY, Real::max);
        ql_require!(min(&put_strikes) > 0.0, "min put strike must be positive");
        // C++ clamps the end strike to zero, where the log payoff is infinite
        ql_require!(
            min(&put_strikes) > dk,
            "min put strike must exceed dk: the end strike would be zero"
        );
        #[expect(clippy::float_cmp, reason = "C++ compares the strikes exactly")]
        let same = min(&call_strikes) == max_put;
        ql_require!(same, "min call and max put strikes differ");
        Ok(Self {
            process,
            dk,
            call_strikes,
            put_strikes,
        })
    }

    /// The options of `option_type` at `available` strikes and their weights,
    /// for a swap with `residual_time` to run.
    fn option_weights(
        &self,
        available: &[Real],
        option_type: OptionType,
        residual_time: Time,
    ) -> Vec<(PlainVanillaPayoff, Real)> {
        let mut strikes = available.to_vec();
        // the end strike of the piecewise approximation
        match option_type {
            OptionType::Call => {
                strikes.sort_by(Real::total_cmp);
                strikes.push(strikes[strikes.len() - 1] + self.dk);
            }
            OptionType::Put => {
                strikes.sort_by(|a, b| b.total_cmp(a));
                // positive: the constructor checks the lowest put strike
                strikes.push(strikes[strikes.len() - 1] - self.dk);
            }
        }
        strikes.dedup();
        let f = strikes[0];
        let log_payoff = |strike: Real| log_payoff(strike, f, residual_time);
        let mut previous_slope = 0.0;
        strikes
            .windows(2)
            .map(|pair| {
                let slope =
                    ((log_payoff(pair[1]) - log_payoff(pair[0])) / (pair[1] - pair[0])).abs();
                let weight = slope - previous_slope;
                previous_slope = slope;
                (PlainVanillaPayoff::new(option_type, pair[0]), weight)
            })
            .collect()
    }
}

/// The log contract's payoff at `strike` around the boundary `f`.
fn log_payoff(strike: Real, f: Real, residual_time: Time) -> Real {
    (2.0 / residual_time) * (((strike - f) / f) - (strike / f).ln())
}

impl PricingEngine<VarianceSwap> for ReplicatingVarianceSwapEngine {
    type Results = VarianceSwapResults;

    fn calculate(&self, swap: &VarianceSwap) -> Result<VarianceSwapResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = swap.maturity_date();
        if maturity <= risk_free.reference_date() {
            return Ok(VarianceSwapResults::default());
        }
        let residual_time = process.time(maturity)?;
        let mut option_weights =
            self.option_weights(&self.call_strikes, OptionType::Call, residual_time);
        option_weights.extend(self.option_weights(
            &self.put_strikes,
            OptionType::Put,
            residual_time,
        ));

        let exercise = Exercise::european(maturity);
        let engine = AnalyticEuropeanEngine::new(Arc::clone(process));
        let mut options_value = 0.0;
        for (payoff, weight) in &option_weights {
            let option = VanillaOption::new(*payoff, exercise.clone());
            options_value += engine.calculate(&option)?.value * weight;
        }
        let f = option_weights[0].0.strike();
        let rate = risk_free
            .zero_rate_time(
                residual_time,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let time_discount = risk_free.discount_time(residual_time, false)?;
        let underlying = process.x0();
        let variance = 2.0 * rate
            - 2.0 / residual_time
                * (((underlying / time_discount - f) / f) + (f / underlying).ln())
            + options_value / time_discount;

        let discount = risk_free.discount(maturity, false)?;
        let value =
            swap.position().sign() * discount * swap.notional() * (variance - swap.strike());
        Ok(VarianceSwapResults {
            value,
            error_estimate: None,
            variance: Some(variance),
            option_weights,
        })
    }
}
