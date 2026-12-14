//! Binomial-tree engine for barrier options
//! (`ql/pricingengines/barrier/binomialbarrierengine.hpp`,
//! `discretizedbarrieroption.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, Real, Result, Size, StrikedPayoff, Time, close, ql_require};
use rustingale_instruments::{BarrierOption, BarrierType, OptionResults, PricingEngine};
use rustingale_math::Array;
use rustingale_methods::lattices::{BlackScholesLattice, Tree, TreeLatticeModel};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::TimeGrid;

use crate::vanilla::{
    BinomialTreeType, ExerciseTimes, FlatMarket, TreeRunner, expired_results, first_nodes_results,
    with_tree,
};

/// How the tree handles the barrier falling between nodes (C++'s
/// `BinomialBarrierEngine` template parameter `D`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum BarrierDiscretization {
    /// Nodes on or beyond the barrier are knocked (C++
    /// `DiscretizedBarrierOption`).
    #[default]
    Plain,
    /// As `Plain`, with the value at the last node before the barrier
    /// interpolated between the knocked and unknocked values by its distance
    /// to the barrier (C++ `DiscretizedDermanKaniBarrierOption`).
    DermanKani,
}

/// Prices barrier options on a binomial tree
/// (`QuantLib::BinomialBarrierEngine<T, D>`).
///
/// European, American and Bermudan exercise. As in C++ the tree runs on flat
/// curves and a flat volatility taken at maturity (the volatility at the
/// spot). On a Cox-Ross-Rubinstein tree the number of steps is raised, after
/// Boyle and Lau, to the first count above `time_steps` that puts a layer of
/// nodes on the barrier, at most `max_time_steps` (default the larger of
/// 1000 and five times `time_steps`; equal to `time_steps` disables it).
///
/// Delta and gamma come from the nodes at the first two steps, theta from
/// the middle node at the second.
#[derive(Debug, Clone)]
pub struct BinomialBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    tree: BinomialTreeType,
    time_steps: Size,
    max_time_steps: Size,
    discretization: BarrierDiscretization,
}

impl BinomialBarrierEngine {
    /// Engine on `time_steps` steps of a `tree`, with the plain
    /// discretization.
    ///
    /// # Errors
    /// Returns an error if `time_steps` is zero.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        tree: BinomialTreeType,
        time_steps: Size,
    ) -> Result<Self> {
        ql_require!(
            time_steps > 0,
            "timeSteps must be positive, {time_steps} not allowed"
        );
        Ok(Self {
            process,
            tree,
            time_steps,
            max_time_steps: default_max_time_steps(time_steps),
            discretization: BarrierDiscretization::Plain,
        })
    }

    /// Caps the Boyle-Lau steps at `max_time_steps`; zero restores the
    /// default.
    ///
    /// # Errors
    /// Returns an error if `max_time_steps` is neither zero nor at least the
    /// number of time steps.
    pub fn with_max_time_steps(mut self, max_time_steps: Size) -> Result<Self> {
        ql_require!(
            max_time_steps == 0 || max_time_steps >= self.time_steps,
            "maxTimeSteps must be zero or greater than or equal to timeSteps, \
             {max_time_steps} not allowed"
        );
        self.max_time_steps = if max_time_steps == 0 {
            default_max_time_steps(self.time_steps)
        } else {
            max_time_steps
        };
        Ok(self)
    }

    /// Handles the barrier with `discretization`.
    #[must_use]
    pub const fn with_discretization(mut self, discretization: BarrierDiscretization) -> Self {
        self.discretization = discretization;
        self
    }
}

impl PricingEngine<BarrierOption> for BinomialBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let maturity_date = option.exercise().last_date()?;
        if maturity_date < reference_date {
            return Ok(expired_results());
        }
        ql_require!(option.strike() > 0.0, "strike must be positive");
        let s0 = process.state_variable().value()?;
        ql_require!(s0 > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(s0), "barrier touched");

        let FlatMarket {
            process: bs,
            rate: r,
            volatility: v,
            maturity,
        } = FlatMarket::new(process, maturity_date)?;

        let steps = if self.tree == BinomialTreeType::CoxRossRubinstein {
            boyle_lau_steps(
                self.time_steps,
                self.max_time_steps,
                s0,
                option.barrier(),
                v,
                maturity,
            )
        } else {
            self.time_steps
        };
        let grid = TimeGrid::new(maturity, steps)?;
        let exercise_times = ExerciseTimes::new(option.exercise(), process, &grid)?;
        let run = BarrierRollback {
            option,
            payoff: option.payoff(),
            discretization: self.discretization,
            exercise_times: &exercise_times,
            grid: &grid,
            r,
            maturity,
            steps,
        };
        with_tree(self.tree, &bs, maturity, steps, option.strike(), &run)
    }
}

/// C++'s default cap on the Boyle-Lau steps: the larger of 1000 and five
/// times `time_steps`.
fn default_max_time_steps(time_steps: Size) -> Size {
    1000.max(time_steps * 5)
}

/// C++'s Boyle-Lau step count: the first `n = i² σ² T / ln(S/H)²` above
/// `time_steps`, capped at `max_time_steps`.
fn boyle_lau_steps(
    time_steps: Size,
    max_time_steps: Size,
    s0: Real,
    barrier: Real,
    v: Real,
    maturity: Time,
) -> Size {
    if max_time_steps <= time_steps || barrier <= 0.0 {
        return time_steps;
    }
    // as C++, the ratio above one: ln(S/H) and -ln(H/S) can differ in the
    // last bit, and the step count truncates
    let divisor = if s0 > barrier {
        (s0 / barrier).ln().powi(2)
    } else {
        (barrier / s0).ln().powi(2)
    };
    let mut optimum_steps = time_steps;
    if !close(divisor, 0.0) {
        for i in 1..time_steps {
            #[expect(
                clippy::cast_precision_loss,
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "C++'s Size(...) truncation of a positive step count"
            )]
            let optimum = ((i * i) as Real * v * v * maturity / divisor) as Size;
            if time_steps < optimum {
                optimum_steps = optimum;
                break;
            }
        }
    }
    optimum_steps.min(max_time_steps)
}

/// The rollback of C++'s nested discretized assets: the vanilla option (the
/// knock-ins' value once knocked), the plain barrier option and, for
/// Derman-Kani, the enhanced one, all adjusted at every time.
struct BarrierRollback<'a> {
    option: &'a BarrierOption,
    payoff: &'a StrikedPayoff,
    discretization: BarrierDiscretization,
    exercise_times: &'a ExerciseTimes,
    grid: &'a TimeGrid,
    r: Real,
    maturity: Time,
    steps: Size,
}

impl TreeRunner for BarrierRollback<'_> {
    type Output = OptionResults;

    fn run<T: Tree>(&self, tree: T) -> Result<OptionResults> {
        let lattice = BlackScholesLattice::new(tree, self.r, self.maturity, self.steps)?;
        let n = self.steps;
        let mut state = Values {
            vanilla: Array::new(lattice.size(n)),
            plain: Array::new(lattice.size(n)),
            enhanced: Array::new(lattice.size(n)),
        };
        self.adjust(&lattice, n, &mut state);
        let (mut first, mut second) = (Vec::new(), Vec::new());
        for i in (0..n).rev() {
            state = Values {
                vanilla: step_back(&lattice, i, &state.vanilla)?,
                plain: step_back(&lattice, i, &state.plain)?,
                enhanced: step_back(&lattice, i, &state.enhanced)?,
            };
            self.adjust(&lattice, i, &mut state);
            match i {
                2 => second = self.result(&state).as_slice().to_vec(),
                1 => first = self.result(&state).as_slice().to_vec(),
                _ => {}
            }
        }
        // C++ reads the second step whatever the tree: one step fails
        ql_require!(!second.is_empty(), "Expect 3 nodes in grid at second step");
        let value = self.result(&state)[0];
        first_nodes_results(&lattice, self.grid[2], value, &first, &second)
    }
}

/// The values of the three assets at one time.
struct Values {
    vanilla: Array,
    plain: Array,
    enhanced: Array,
}

fn step_back<T: Tree>(lattice: &BlackScholesLattice<T>, i: Size, values: &Array) -> Result<Array> {
    let mut next = Array::new(lattice.size(i));
    lattice.stepback(i, values, &mut next)?;
    Ok(next)
}

impl BarrierRollback<'_> {
    fn result<'v>(&self, state: &'v Values) -> &'v Array {
        match self.discretization {
            BarrierDiscretization::Plain => &state.plain,
            BarrierDiscretization::DermanKani => &state.enhanced,
        }
    }

    /// The adjustments at step `i`: the vanilla's exercise, the barrier on
    /// the plain values and, for Derman-Kani, the interpolation and the
    /// barrier on the enhanced ones.
    fn adjust<T: Tree>(&self, lattice: &BlackScholesLattice<T>, i: Size, state: &mut Values) {
        // as C++, whose lattice starts the assets at the engine's maturity,
        // not at the grid's last time: when `n (T / n)` rounds below `T`
        // (412 steps over one year), an American option is not exercised at
        // maturity
        let now = if i == self.steps {
            self.maturity
        } else {
            self.grid[i]
        };
        let prices: Vec<Real> = (0..lattice.size(i))
            .map(|j| lattice.underlying(i, j))
            .collect();
        let exercise = self.exercise_times.can_exercise(now);
        let end_time = self.exercise_times.is_last(now);
        if exercise {
            for (v, &s) in state.vanilla.iter_mut().zip(&prices) {
                *v = v.max(self.payoff.value(s));
            }
        }
        self.check_barrier(
            &mut state.plain,
            &state.vanilla,
            &prices,
            exercise,
            end_time,
        );
        if self.discretization == BarrierDiscretization::DermanKani {
            self.adjust_barrier(&mut state.enhanced, &state.plain, &state.vanilla, &prices);
            self.check_barrier(
                &mut state.enhanced,
                &state.vanilla,
                &prices,
                exercise,
                end_time,
            );
        }
    }

    /// C++ `DiscretizedBarrierOption::checkBarrier`.
    fn check_barrier(
        &self,
        values: &mut Array,
        vanilla: &Array,
        prices: &[Real],
        exercise: bool,
        end_time: bool,
    ) {
        let barrier = self.option.barrier();
        let rebate = self.option.rebate();
        let barrier_type = self.option.barrier_type();
        for (j, &s) in prices.iter().enumerate() {
            let crossed = if barrier_type.is_down() {
                s <= barrier
            } else {
                s >= barrier
            };
            if barrier_type.is_knock_in() {
                if crossed {
                    values[j] = if exercise {
                        vanilla[j].max(self.payoff.value(s))
                    } else {
                        vanilla[j]
                    };
                } else if end_time {
                    values[j] = rebate;
                }
            } else if crossed {
                values[j] = rebate;
            } else if exercise {
                values[j] = values[j].max(self.payoff.value(s));
            }
        }
    }

    /// C++ `DiscretizedDermanKaniBarrierOption::adjustBarrier`: the node
    /// next to the barrier on the live side gets the value interpolated
    /// between the plain one and the knocked one (the vanilla for a
    /// knock-in, the rebate for a knock-out).
    fn adjust_barrier(&self, values: &mut Array, plain: &Array, vanilla: &Array, prices: &[Real]) {
        let barrier = self.option.barrier();
        let rebate = self.option.rebate();
        for j in 0..prices.len().saturating_sub(1) {
            let (low, high) = (prices[j], prices[j + 1]);
            let span = high - low;
            match self.option.barrier_type() {
                BarrierType::DownIn if low <= barrier && high > barrier => {
                    let knocked = (barrier - low) * vanilla[j + 1];
                    values[j + 1] = 0.0_f64.max((knocked + (high - barrier) * plain[j + 1]) / span);
                }
                BarrierType::DownOut if low <= barrier && high > barrier => {
                    let knocked = (barrier - low) * rebate;
                    values[j + 1] = 0.0_f64.max((knocked + (high - barrier) * plain[j + 1]) / span);
                }
                BarrierType::UpIn if low < barrier && high >= barrier => {
                    let knocked = (high - barrier) * vanilla[j];
                    values[j] = 0.0_f64.max(((barrier - low) * plain[j] + knocked) / span);
                }
                BarrierType::UpOut if low < barrier && high >= barrier => {
                    let knocked = (high - barrier) * rebate;
                    values[j] = 0.0_f64.max(((barrier - low) * plain[j] + knocked) / span);
                }
                _ => {}
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{boyle_lau_steps, default_max_time_steps};

    #[test]
    fn default_cap() {
        assert_eq!(default_max_time_steps(1), 1000);
        assert_eq!(default_max_time_steps(200), 1000);
        assert_eq!(default_max_time_steps(400), 2000);
    }

    /// `ln(100/90)² = 0.0111008`, so `i² 0.25² / 0.0111008 = 5.630 i²`:
    /// 360 at `i = 8`, 456 at `i = 9`, the first above 400.
    #[test]
    fn boyle_lau() {
        assert_eq!(boyle_lau_steps(400, 2000, 100.0, 90.0, 0.25, 1.0), 456);
        // the barrier above the spot gives the same distance
        assert_eq!(boyle_lau_steps(400, 2000, 90.0, 100.0, 0.25, 1.0), 456);
        // capped
        assert_eq!(boyle_lau_steps(400, 420, 100.0, 90.0, 0.25, 1.0), 420);
        // disabled
        assert_eq!(boyle_lau_steps(400, 400, 100.0, 90.0, 0.25, 1.0), 400);
        // spot on the barrier
        assert_eq!(boyle_lau_steps(400, 2000, 100.0, 100.0, 0.25, 1.0), 400);
        // no i below the step count reaches above it: unchanged
        assert_eq!(boyle_lau_steps(10, 2000, 100.0, 50.0, 0.1, 1.0), 10);
        // 5 steps: i = 1 gives 5, not above; i = 2 gives 22
        assert_eq!(boyle_lau_steps(5, 2000, 100.0, 90.0, 0.25, 1.0), 22);
        // the maturity scales it: 4.222 i² at 0.75, 422 at i = 10
        assert_eq!(boyle_lau_steps(400, 2000, 100.0, 90.0, 0.25, 0.75), 422);
    }
}
