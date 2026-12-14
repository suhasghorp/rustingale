//! Binomial-tree engine for double-barrier options
//! (`ql/experimental/barrieroption/binomialdoublebarrierengine.hpp`,
//! `discretizeddoublebarrieroption.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, QlError, Real, Result, Size, StrikedPayoff, Time, ql_require};
use rustingale_engines::BarrierDiscretization;
use rustingale_engines::vanilla::{
    BinomialTreeType, ExerciseTimes, FlatMarket, TreeRunner, first_nodes_results, with_tree,
};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine,
};
use rustingale_math::Array;
use rustingale_methods::lattices::{BlackScholesLattice, Tree, TreeLatticeModel};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::TimeGrid;

/// Prices double-barrier options on a binomial tree
/// (`QuantLib::BinomialDoubleBarrierEngine<T, D>`).
///
/// European, American and Bermudan exercise, any striked payoff and all four
/// barrier types. A knocked-out option pays its rebate at the hit; a
/// knock-in never knocked in pays it at expiry. As in C++ the tree runs on
/// flat curves and a flat volatility taken at maturity (the volatility at the
/// spot).
///
/// [`BarrierDiscretization::DermanKani`] interpolates next to the barriers,
/// which is much closer for plain payoffs. It takes knock-ins and knock-outs
/// only, and isn't meant for binary payoffs.
#[derive(Debug, Clone)]
pub struct BinomialDoubleBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    tree: BinomialTreeType,
    time_steps: Size,
    discretization: BarrierDiscretization,
}

impl BinomialDoubleBarrierEngine {
    /// Engine on `time_steps` steps of a `tree`, with the plain
    /// discretization.
    ///
    /// # Errors
    /// Returns an error if `time_steps` is below two, the steps the
    /// sensitivities need.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        tree: BinomialTreeType,
        time_steps: Size,
    ) -> Result<Self> {
        ql_require!(
            time_steps >= 2,
            "at least 2 time steps required, {time_steps} provided"
        );
        Ok(Self {
            process,
            tree,
            time_steps,
            discretization: BarrierDiscretization::Plain,
        })
    }

    /// Handles the barriers with `discretization`.
    #[must_use]
    pub const fn with_discretization(mut self, discretization: BarrierDiscretization) -> Self {
        self.discretization = discretization;
        self
    }
}

impl PricingEngine<DoubleBarrierOption> for BinomialDoubleBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let maturity_date = option.exercise().last_date()?;
        if maturity_date < process.risk_free_rate().reference_date() {
            return Ok(OptionResults::expired());
        }
        let (low, high) = match option.barrier_type() {
            DoubleBarrierType::KnockIn => (Touch::In, Touch::In),
            DoubleBarrierType::KnockOut => (Touch::Out, Touch::Out),
            DoubleBarrierType::Kiko => (Touch::In, Touch::Out),
            DoubleBarrierType::Koki => (Touch::Out, Touch::In),
        };
        let derman_kani = self.discretization == BarrierDiscretization::DermanKani;
        if derman_kani && low != high {
            return Err(QlError::InvalidArgument(format!(
                "unsupported barrier type: {}",
                option.barrier_type()
            )));
        }
        let market = FlatMarket::new(process, maturity_date)?;
        let grid = TimeGrid::new(market.maturity, self.time_steps)?;
        let exercise_times = ExerciseTimes::new(option.exercise(), process, &grid)?;
        let run = Rollback {
            option,
            payoff: option.payoff(),
            low,
            high,
            derman_kani,
            exercise_times: &exercise_times,
            grid: &grid,
            market: &market,
        };
        with_tree(
            self.tree,
            &market.process,
            market.maturity,
            self.time_steps,
            option.strike(),
            &run,
        )
    }
}

/// What touching a barrier does.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Touch {
    /// The option becomes the plain one.
    In,
    /// The option becomes its rebate.
    Out,
}

/// The rollback of C++'s discretized assets: the plain option, the barrier
/// option and, for Derman-Kani, the interpolated one.
struct Rollback<'a> {
    option: &'a DoubleBarrierOption,
    payoff: &'a StrikedPayoff,
    low: Touch,
    high: Touch,
    derman_kani: bool,
    exercise_times: &'a ExerciseTimes,
    grid: &'a TimeGrid,
    market: &'a FlatMarket,
}

/// The values of the three assets at one time.
struct Values {
    vanilla: Array,
    barrier: Array,
    enhanced: Array,
}

/// What [`Rollback`] needs to know of one time.
struct Step {
    prices: Vec<Real>,
    exercise: bool,
    last: bool,
}

impl TreeRunner for Rollback<'_> {
    type Output = OptionResults;

    fn run<T: Tree>(&self, tree: T) -> Result<OptionResults> {
        let steps = self.grid.len() - 1;
        let lattice =
            BlackScholesLattice::new(tree, self.market.rate, self.market.maturity, steps)?;
        let zeros = || Array::new(lattice.size(steps));
        let mut values = Values {
            vanilla: zeros(),
            barrier: zeros(),
            enhanced: zeros(),
        };
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for i in (0..=steps).rev() {
            if i < steps {
                let back = |values: &Array| {
                    let mut next = Array::new(lattice.size(i));
                    lattice.stepback(i, values, &mut next).map(|()| next)
                };
                values = Values {
                    vanilla: back(&values.vanilla)?,
                    barrier: back(&values.barrier)?,
                    enhanced: back(&values.enhanced)?,
                };
            }
            self.adjust(&self.step(&lattice, i), &mut values);
            match i {
                2 => second = self.result(&values).to_vec(),
                1 => first = self.result(&values).to_vec(),
                _ => {}
            }
        }
        let value = self.result(&values)[0];
        first_nodes_results(&lattice, self.grid[2], value, &first, &second)
    }
}

impl Rollback<'_> {
    fn result<'v>(&self, values: &'v Values) -> &'v [Real] {
        if self.derman_kani {
            values.enhanced.as_slice()
        } else {
            values.barrier.as_slice()
        }
    }

    fn step<T: Tree>(&self, lattice: &BlackScholesLattice<T>, i: Size) -> Step {
        let now: Time = self.grid[i];
        Step {
            prices: (0..lattice.size(i))
                .map(|j| lattice.underlying(i, j))
                .collect(),
            exercise: self.exercise_times.can_exercise(now),
            last: self.exercise_times.is_last(now),
        }
    }

    /// Exercise, the barriers and the interpolation at one step.
    fn adjust(&self, step: &Step, values: &mut Values) {
        if step.exercise {
            for (v, &s) in values.vanilla.iter_mut().zip(&step.prices) {
                *v = v.max(self.payoff.value(s));
            }
        }
        self.check_barriers(step, &values.vanilla, &mut values.barrier);
        if self.derman_kani {
            self.check_barriers(step, &values.vanilla, &mut values.enhanced);
            self.interpolate(step, values);
        }
    }

    /// The value at a node on or beyond a barrier, `vanilla` being that of
    /// the plain option there.
    fn touched(&self, touch: Touch, vanilla: Real) -> Real {
        match touch {
            Touch::In => vanilla,
            Touch::Out => self.option.rebate(),
        }
    }

    /// C++ `DiscretizedDoubleBarrierOption::checkBarrier`.
    fn check_barriers(&self, step: &Step, vanilla: &Array, values: &mut Array) {
        // a knock-in has no value of its own, but its rebate, until touched
        let knock_out = self.low == Touch::Out && self.high == Touch::Out;
        for ((v, &s), &vanilla) in values.iter_mut().zip(&step.prices).zip(vanilla) {
            if s <= self.option.barrier_lo() {
                *v = self.touched(self.low, vanilla);
            } else if s >= self.option.barrier_hi() {
                *v = self.touched(self.high, vanilla);
            } else if knock_out {
                if step.exercise {
                    *v = v.max(self.payoff.value(s));
                }
            } else if step.last {
                *v = self.option.rebate();
            }
        }
    }

    /// C++ `DiscretizedDermanKaniDoubleBarrierOption::adjustBarrier`: the
    /// node inside next to each barrier gets the value between the untouched
    /// one and the touched one, by its distance to the barrier.
    fn interpolate(&self, step: &Step, values: &mut Values) {
        let Values {
            vanilla,
            barrier,
            enhanced,
        } = values;
        let (lo, hi) = (self.option.barrier_lo(), self.option.barrier_hi());
        for (j, pair) in step.prices.windows(2).enumerate() {
            let (below, above) = (pair[0], pair[1]);
            // the live node, the barrier, and what touching it does
            let (live, weight, touch) = if below <= lo && above > lo {
                (j + 1, (lo - below) / (above - below), self.low)
            } else if below < hi && above >= hi {
                (j, (above - hi) / (above - below), self.high)
            } else {
                continue;
            };
            let touched = self.touched(touch, vanilla[live]);
            enhanced[live] = (weight * touched + (1.0 - weight) * barrier[live]).max(0.0);
        }
    }
}
