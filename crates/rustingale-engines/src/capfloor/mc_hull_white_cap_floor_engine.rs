//! Monte Carlo engine for caps and floors on the Hull-White model
//! (`ql/pricingengines/capfloor/mchullwhiteengine.{hpp,cpp}`).

use std::marker::PhantomData;
use std::sync::Arc;

use rustingale_core::{BigNatural, QlError, Rate, Real, Result, Time, ql_require};
use rustingale_instruments::{CapFloor, CapFloorResults, CapFloorType, Instrument, PricingEngine};
use rustingale_math::randomnumbers::{InverseCumulative, RngTraits};
use rustingale_methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::HullWhiteForwardProcess;
use rustingale_models::{HullWhite, OneFactorAffineModel, TermStructureConsistentModel};
use rustingale_time::{Date, TimeGrid};

use crate::mc_simulation::{McAccuracy, mc_value};

/// Prices caps, floors and collars by simulating the Hull-White short rate
/// in the forward measure of the last payment
/// (`QuantLib::MCHullWhiteCapFloorEngine<RNG, S>`).
///
/// The rate is drawn on the fixing dates still to come and on the last
/// payment. As in C++, a payment is carried to the last one at the rate
/// drawn on the next of these dates, rather than on its own.
///
/// C++ prices a collar as a floor; here it is the cap less the floor.
/// Built like [`McVarianceSwapEngine`](crate::McVarianceSwapEngine), with
/// C++'s `MakeMCHullWhiteCapFloorEngine` defaults (seed 0, no Brownian
/// bridge, no antithetic variate).
pub struct McHullWhiteCapFloorEngine<R> {
    model: Arc<HullWhite>,
    accuracy: McAccuracy,
    evaluation_date: Date,
    seed: BigNatural,
    brownian_bridge: bool,
    antithetic_variate: bool,
    _rng: PhantomData<fn() -> R>,
}

impl<R> Clone for McHullWhiteCapFloorEngine<R> {
    fn clone(&self) -> Self {
        Self {
            model: Arc::clone(&self.model),
            ..*self
        }
    }
}

impl<R> std::fmt::Debug for McHullWhiteCapFloorEngine<R> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("McHullWhiteCapFloorEngine")
            .field("accuracy", &self.accuracy)
            .field("evaluation_date", &self.evaluation_date)
            .field("seed", &self.seed)
            .field("brownian_bridge", &self.brownian_bridge)
            .field("antithetic_variate", &self.antithetic_variate)
            .finish_non_exhaustive()
    }
}

impl<R: RngTraits> McHullWhiteCapFloorEngine<R> {
    /// Engine sampling to `accuracy`, seed 0, no Brownian bridge, no
    /// antithetic variate.
    ///
    /// # Errors
    /// Returns an error if `accuracy` asks for a tolerance and `R` gives no
    /// error estimate.
    pub fn new(model: Arc<HullWhite>, accuracy: McAccuracy, evaluation_date: Date) -> Result<Self> {
        ql_require!(
            R::ALLOWS_ERROR_ESTIMATE || matches!(accuracy, McAccuracy::Samples(_)),
            "chosen random generator policy does not allow an error estimate"
        );
        Ok(Self {
            model,
            accuracy,
            evaluation_date,
            seed: 0,
            brownian_bridge: false,
            antithetic_variate: false,
            _rng: PhantomData,
        })
    }

    /// Seeds the path generator with `seed`.
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.seed = seed;
        self
    }

    /// Builds the paths with a Brownian bridge.
    #[must_use]
    pub const fn with_brownian_bridge(mut self, brownian_bridge: bool) -> Self {
        self.brownian_bridge = brownian_bridge;
        self
    }

    /// Averages each path with its antithetic one.
    #[must_use]
    pub const fn with_antithetic_variate(mut self, antithetic_variate: bool) -> Self {
        self.antithetic_variate = antithetic_variate;
        self
    }
}

impl<R> PricingEngine<CapFloor> for McHullWhiteCapFloorEngine<R>
where
    R: RngTraits,
    R::Ic: Default + InverseCumulative,
{
    type Results = CapFloorResults;

    fn calculate(&self, cap_floor: &CapFloor) -> Result<CapFloorResults> {
        if cap_floor.is_expired(self.evaluation_date)? {
            return Ok(CapFloorResults::default());
        }
        let curve = self.model.term_structure();
        let time = |d: Date| curve.time_from_reference(d);
        let optionlets = cap_floor.optionlets(self.evaluation_date)?;
        let horizon = optionlets
            .iter()
            .map(|o| time(o.end_date))
            .fold(0.0, Time::max);
        let grid = TimeGrid::from_mandatory_times(
            optionlets
                .iter()
                .map(|o| time(o.fixing_date))
                .filter(|&t| t > 0.0)
                .chain([horizon])
                .collect::<Vec<_>>(),
        )?;

        let floor_side = match cap_floor.cap_floor_type() {
            CapFloorType::Collar => -1.0,
            CapFloorType::Cap | CapFloorType::Floor => 1.0,
        };
        let mut simulated = Vec::with_capacity(optionlets.len());
        for o in &optionlets {
            let end = time(o.end_date);
            if end <= 0.0 {
                continue;
            }
            let fixing_time = time(o.fixing_date);
            let (rate, next_node) = if fixing_time <= 0.0 {
                let fixing = o.forward.ok_or_else(|| {
                    QlError::MissingData("no fixing for an optionlet still to be paid".into())
                })?;
                (OptionletRate::Fixed(fixing), 1)
            } else {
                let node = grid.index(fixing_time)?;
                (
                    OptionletRate::Simulated {
                        node,
                        fixing_time,
                        start: time(o.start_date),
                    },
                    node + 1,
                )
            };
            simulated.push(SimulatedOptionlet {
                rate,
                next_node: next_node.min(grid.len() - 1),
                end,
                accrual: o.accrual_time,
                notional: o.nominal * o.gearing,
                cap_rate: o.cap_rate,
                floor_rate: o.floor_rate.map(|k| (k, floor_side)),
            });
        }

        let process =
            HullWhiteForwardProcess::new(Arc::clone(curve), self.model.a(), self.model.sigma())?
                .with_forward_measure_time(horizon);
        let dimensions = grid.len() - 1;
        let paths = PathGenerator::new(
            Arc::new(process) as Arc<dyn StochasticProcess1D>,
            grid,
            R::make_sequence_generator(dimensions, self.seed)?,
            self.brownian_bridge,
        )?;
        let pricer = HullWhiteCapFloorPricer {
            model: Arc::clone(&self.model),
            optionlets: simulated,
            horizon,
            discount: curve.discount_time(horizon, false)?,
        };
        let mut model = MonteCarloModel::new(paths, pricer, self.antithetic_variate);
        let value = mc_value(&mut model, self.accuracy)?;
        let error_estimate = if R::ALLOWS_ERROR_ESTIMATE {
            Some(model.sample_accumulator().error_estimate()?)
        } else {
            None
        };
        Ok(CapFloorResults {
            value,
            error_estimate,
            ..CapFloorResults::default()
        })
    }
}

/// Where an optionlet's rate comes from.
#[derive(Debug, Clone, Copy)]
enum OptionletRate {
    /// It has fixed.
    Fixed(Rate),
    /// From the short rate at `node` of the path.
    Simulated {
        node: usize,
        fixing_time: Time,
        start: Time,
    },
}

#[derive(Debug, Clone, Copy)]
struct SimulatedOptionlet {
    rate: OptionletRate,
    /// The node whose rate carries the payment to the horizon.
    next_node: usize,
    end: Time,
    accrual: Time,
    /// Nominal times gearing.
    notional: Real,
    cap_rate: Option<Rate>,
    /// The floor strike, and the side the floorlet is on.
    floor_rate: Option<(Rate, Real)>,
}

/// The value of the optionlets on a path of the short rate
/// (`QuantLib::detail::HullWhiteCapFloorPricer`).
struct HullWhiteCapFloorPricer {
    model: Arc<HullWhite>,
    optionlets: Vec<SimulatedOptionlet>,
    horizon: Time,
    discount: Real,
}

impl PathPricer<Path> for HullWhiteCapFloorPricer {
    fn price(&self, path: &Path) -> Result<Real> {
        let mut value = 0.0;
        for o in &self.optionlets {
            let rate = match o.rate {
                OptionletRate::Fixed(rate) => rate,
                OptionletRate::Simulated {
                    node,
                    fixing_time,
                    start,
                } => {
                    let r = path.value(node);
                    let to_start = self.model.discount_bond_rate(fixing_time, start, r)?;
                    let to_end = self.model.discount_bond_rate(fixing_time, o.end, r)?;
                    (to_start / to_end - 1.0) / o.accrual
                }
            };
            let caplet = o.cap_rate.map_or(0.0, |k| (rate - k).max(0.0));
            let floorlet = o
                .floor_rate
                .map_or(0.0, |(k, side)| side * (k - rate).max(0.0));
            let payoff = caplet + floorlet;
            if payoff != 0.0 {
                let carry =
                    self.model
                        .discount_bond_rate(o.end, self.horizon, path.value(o.next_node))?;
                value += payoff * o.accrual * o.notional / carry;
            }
        }
        Ok(value * self.discount)
    }
}
