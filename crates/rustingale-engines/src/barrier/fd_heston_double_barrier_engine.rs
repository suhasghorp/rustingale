//! Finite-difference Heston engine for double-barrier options
//! (`ql/pricingengines/barrier/fdhestondoublebarrierengine.{hpp,cpp}`).

use std::sync::{Arc, RwLock};

use rustingale_core::{Payoff, Real, Result, Size, ql_require};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine,
};
use rustingale_methods::finitedifferences::{FdmSchemeDesc, FdmStepConditionComposite};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::HestonModel;
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_time::ExerciseType;

use super::fd_heston_barrier_engine::{GridBarriers, HestonSettings, heston_builder};
use crate::vanilla::expired_results;

/// Prices European double knock-out options by solving the Heston PDE in
/// `ln S` and the variance on a grid whose spot direction runs from the
/// lower to the upper barrier, where the value is the rebate
/// (`QuantLib::FdHestonDoubleBarrierEngine`).
///
/// Only knock-out options are priced; other barrier types are an error, as
/// in C++. With a leverage function the model is Heston stochastic local
/// volatility. Gives the value, delta, gamma and theta.
///
/// The defaults are C++'s: 100 time steps, 100 spot and 50 variance points,
/// no damping steps, the Hundsdorfer scheme.
#[derive(Debug, Clone)]
pub struct FdHestonDoubleBarrierEngine {
    settings: HestonSettings,
}

heston_builder!(FdHestonDoubleBarrierEngine);

impl PricingEngine<DoubleBarrierOption> for FdHestonDoubleBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        ql_require!(
            option.barrier_type() == DoubleBarrierType::KnockOut,
            "only Knock-Out double barrier options are supported"
        );
        let settings = &self.settings;
        let process = settings.process()?;
        let last_date = option.exercise().last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let maturity = process.time(last_date)?;
        let payoff = *option.payoff();
        let payoff_fn: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(move |s| payoff.value(s));
        let barriers = GridBarriers {
            strike: option.strike(),
            rebate: option.rebate(),
            lower: Some(option.barrier_lo()),
            upper: Some(option.barrier_hi()),
        };
        settings.solve(&process, &barriers, maturity, payoff_fn, |_, _| {
            ql_require!(
                option.exercise().exercise_type() == ExerciseType::European,
                "only european style option are supported"
            );
            Ok(FdmStepConditionComposite::new(&[], Vec::new()))
        })
    }
}
