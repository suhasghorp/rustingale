//! Binomial-tree engine for vanilla options
//! (`ql/pricingengines/vanilla/binomialengine.hpp`,
//! `discretizedvanillaoption.{hpp,cpp}`, `ql/pricingengines/greeks.cpp`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, Payoff, QlError, Rate, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, Time,
    Volatility, close_enough, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::Array;
use rustingale_methods::lattices::{
    AdditiveEQPBinomialTree, BlackScholesLattice, CoxRossRubinstein, JarrowRudd, Joshi4,
    LeisenReimer, Tian, Tree, TreeLatticeModel, Trigeorgis,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::{Date, Exercise, ExerciseType, Frequency, TimeGrid};

use super::analytic_european_engine::expired_results;

/// The binomial trees a [`BinomialVanillaEngine`] can use (the C++ template
/// parameter of `BinomialVanillaEngine<T>`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum BinomialTreeType {
    /// [`JarrowRudd`]: equal probabilities, multiplicative.
    JarrowRudd,
    /// [`CoxRossRubinstein`].
    CoxRossRubinstein,
    /// [`AdditiveEQPBinomialTree`]: equal probabilities, additive.
    AdditiveEqp,
    /// [`Trigeorgis`].
    Trigeorgis,
    /// [`Tian`].
    Tian,
    /// [`LeisenReimer`] (strike-centred, odd step count).
    LeisenReimer,
    /// [`Joshi4`] (strike-centred, odd step count).
    Joshi4,
}

/// Prices vanilla options on a binomial tree (`QuantLib::BinomialVanillaEngine<T>`).
///
/// The market is flattened to the zero rates and Black vol at maturity, the tree is
/// built on that constant-coefficient process, and the option is rolled back with
/// early exercise applied at the exercise times (snapped to the tree's time grid).
/// Delta and gamma come from the first two tree steps (Hull, "Options, Futures and
/// other derivatives", 6th ed., pp. 397-398) and theta from the Black-Scholes PDE.
/// When the tree's up and down prices round to the same double those three Greeks
/// are not provided.
#[derive(Debug, Clone)]
pub struct BinomialVanillaEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    tree: BinomialTreeType,
    time_steps: Size,
}

impl BinomialVanillaEngine {
    /// Engine using `tree` with `time_steps` steps.
    ///
    /// # Errors
    /// Returns an error if `time_steps < 2`.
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
        })
    }
}

impl PricingEngine<VanillaOption> for BinomialVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let reference_date = risk_free.reference_date();
        let maturity_date = option.exercise().last_date()?;
        if maturity_date < reference_date {
            return Ok(expired_results());
        }
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };

        let FlatMarket {
            process: bs,
            rate: r,
            maturity,
            ..
        } = FlatMarket::new(process, maturity_date)?;
        let grid = TimeGrid::new(maturity, self.time_steps)?;
        let exercise_times = ExerciseTimes::new(option.exercise(), process, &grid)?;
        let rollback = Rollback {
            payoff: &payoff,
            exercise_times: &exercise_times,
            grid: &grid,
        };

        let nodes = with_tree(
            self.tree,
            &bs,
            maturity,
            self.time_steps,
            payoff.strike(),
            &TreeRun {
                rollback: &rollback,
                r,
                maturity,
                steps: self.time_steps,
            },
        )?;

        let theta = match (nodes.delta, nodes.gamma) {
            (Some(delta), Some(gamma)) => {
                Some(black_scholes_theta(process, nodes.value, delta, gamma)?)
            }
            _ => None,
        };
        Ok(OptionResults {
            value: nodes.value,
            delta: nodes.delta,
            gamma: nodes.gamma,
            theta,
            ..OptionResults::default()
        })
    }
}

/// The constant-coefficient market a binomial tree is built on: flat curves
/// and volatility, with the rates and the volatility at the spot to one date.
#[derive(Debug, Clone)]
pub struct FlatMarket {
    /// The process on the flat curves and volatility.
    pub process: GeneralizedBlackScholesProcess,
    /// The continuous risk-free rate.
    pub rate: Rate,
    /// The volatility.
    pub volatility: Volatility,
    /// Time to the date, by the risk-free curve's day counter.
    pub maturity: Time,
}

impl FlatMarket {
    /// Flattens `process` to `maturity_date`.
    ///
    /// # Errors
    /// Returns an error if the spot isn't positive or a curve fails at the
    /// date.
    pub fn new(process: &GeneralizedBlackScholesProcess, maturity_date: Date) -> Result<Self> {
        let risk_free = process.risk_free_rate();
        let dividends = process.dividend_yield();
        let black_vol = process.black_volatility();
        let reference_date = risk_free.reference_date();
        let s0 = process.state_variable().value()?;
        ql_require!(s0 > 0.0, "negative or null underlying given");
        let volatility = black_vol.black_vol(maturity_date, s0, false)?;
        let flat = |curve: &dyn YieldTermStructure| {
            let day_counter = curve.day_counter().clone();
            let rate = curve
                .zero_rate(
                    maturity_date,
                    &day_counter,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    false,
                )?
                .rate();
            let curve = FlatForward::continuous(reference_date, rate, day_counter)?;
            Ok::<_, QlError>((rate, Arc::new(curve)))
        };
        let (rate, flat_risk_free) = flat(risk_free.as_ref())?;
        let (_, flat_dividends) = flat(dividends.as_ref())?;
        let flat_vol = Arc::new(BlackConstantVol::new(
            reference_date,
            black_vol.calendar().clone(),
            volatility,
            black_vol.day_counter().clone(),
        ));
        Ok(Self {
            process: GeneralizedBlackScholesProcess::with_constant_vol(
                Arc::clone(process.state_variable()),
                flat_dividends,
                flat_risk_free,
                flat_vol,
            )?,
            rate,
            volatility,
            maturity: risk_free
                .day_counter()
                .year_fraction(reference_date, maturity_date),
        })
    }
}

/// The exercise dates of an option as times on a tree's grid (the
/// `stoppingTimes_` of C++'s discretized options).
#[derive(Debug, Clone)]
pub struct ExerciseTimes {
    exercise_type: ExerciseType,
    times: Vec<Time>,
}

impl ExerciseTimes {
    /// The dates of `exercise` as times of `process`, each moved to the
    /// closest on `grid`.
    ///
    /// # Errors
    /// Returns an error if a date has no time or there are too few dates.
    pub fn new(
        exercise: &Exercise,
        process: &GeneralizedBlackScholesProcess,
        grid: &TimeGrid,
    ) -> Result<Self> {
        let exercise_type = exercise.exercise_type();
        let times = exercise
            .dates()
            .iter()
            .map(|&d| Ok(grid.closest_time(process.time(d)?)))
            .collect::<Result<Vec<Time>>>()?;
        let needed = if exercise_type == ExerciseType::American {
            2
        } else {
            1
        };
        ql_require!(
            times.len() >= needed,
            "specify at least {needed} exercise date(s)"
        );
        Ok(Self {
            exercise_type,
            times,
        })
    }

    /// Whether the option can be exercised at `now`.
    pub fn can_exercise(&self, now: Time) -> bool {
        match self.exercise_type {
            ExerciseType::American => (self.times[0]..=self.times[1]).contains(&now),
            ExerciseType::European => close_enough(self.times[0], now),
            ExerciseType::Bermudan => self.times.iter().any(|&t| close_enough(t, now)),
            _ => false,
        }
    }

    /// Whether `now` is the last exercise time.
    pub fn is_last(&self, now: Time) -> bool {
        self.times.last().is_some_and(|&t| close_enough(t, now))
    }
}

/// Something run on whichever binomial tree a [`BinomialTreeType`] names
/// (the C++ engines' tree template parameter).
pub trait TreeRunner {
    /// What the run gives.
    type Output;

    /// Runs on `tree`.
    ///
    /// # Errors
    /// Returns an error if the run fails.
    fn run<T: Tree>(&self, tree: T) -> Result<Self::Output>;
}

/// Builds the `tree_type` tree on `process` over `[0, end]` in `steps`
/// steps and gives it to `runner`.
///
/// # Errors
/// Returns an error if the tree can't be built or the run fails.
pub fn with_tree<R: TreeRunner>(
    tree_type: BinomialTreeType,
    process: &GeneralizedBlackScholesProcess,
    end: Time,
    steps: Size,
    strike: Real,
    runner: &R,
) -> Result<R::Output> {
    let p = process as &dyn StochasticProcess1D;
    match tree_type {
        BinomialTreeType::JarrowRudd => runner.run(JarrowRudd::new(p, end, steps, strike)?),
        BinomialTreeType::CoxRossRubinstein => {
            runner.run(CoxRossRubinstein::new(p, end, steps, strike)?)
        }
        BinomialTreeType::AdditiveEqp => {
            runner.run(AdditiveEQPBinomialTree::new(p, end, steps, strike)?)
        }
        BinomialTreeType::Trigeorgis => runner.run(Trigeorgis::new(p, end, steps, strike)?),
        BinomialTreeType::Tian => runner.run(Tian::new(p, end, steps, strike)?),
        BinomialTreeType::LeisenReimer => runner.run(LeisenReimer::new(p, end, steps, strike)?),
        BinomialTreeType::Joshi4 => runner.run(Joshi4::new(p, end, steps, strike)?),
    }
}

/// Value, delta, gamma and theta off the first nodes of a recombining
/// binomial tree, as C++'s barrier engines take them (J. C. Hull, *Options,
/// Futures and Other Derivatives*, 6th ed., p. 397): `value` at the root,
/// `first` and `second` the values at the first two steps from the lowest
/// node up, `time` that of the second step.
///
/// # Errors
/// Returns an error if the steps don't have two and three nodes.
pub fn first_nodes_results<T: Tree>(
    lattice: &BlackScholesLattice<T>,
    time: Time,
    value: Real,
    first: &[Real],
    second: &[Real],
) -> Result<OptionResults> {
    let &[p2d, p2m, p2u] = second else {
        return Err(QlError::InvalidOperation(
            "Expect 3 nodes in grid at second step".into(),
        ));
    };
    let &[p1d, p1u] = first else {
        return Err(QlError::InvalidOperation(
            "Expect 2 nodes in grid at first step".into(),
        ));
    };
    let s1u = lattice.underlying(1, 1);
    let s1d = lattice.underlying(1, 0);
    let s2u = lattice.underlying(2, 2);
    let s2m = lattice.underlying(2, 1);
    let s2d = lattice.underlying(2, 0);
    let delta2u = (p2u - p2m) / (s2u - s2m);
    let delta2d = (p2m - p2d) / (s2m - s2d);
    Ok(OptionResults {
        delta: Some((p1u - p1d) / (s1u - s1d)),
        gamma: Some((delta2u - delta2d) / ((s2u - s2d) / 2.0)),
        theta: Some((p2m - value) / time),
        ..OptionResults::from_value(value)
    })
}

/// The vanilla rollback on a Black-Scholes lattice around a tree.
struct TreeRun<'a, 'b> {
    rollback: &'a Rollback<'b>,
    r: Real,
    maturity: Time,
    steps: Size,
}

impl TreeRunner for TreeRun<'_, '_> {
    type Output = TreeGreeks;

    fn run<T: Tree>(&self, tree: T) -> Result<TreeGreeks> {
        self.rollback
            .run_lattice(tree, self.r, self.maturity, self.steps)
    }
}

/// Value, delta and gamma read off the tree.
struct TreeGreeks {
    value: Real,
    delta: Option<Real>,
    gamma: Option<Real>,
}

/// Backward induction of a vanilla option on a Black-Scholes lattice
/// (`QuantLib::DiscretizedVanillaOption` rolled back by the engine).
struct Rollback<'a> {
    payoff: &'a dyn Payoff,
    exercise_times: &'a ExerciseTimes,
    grid: &'a TimeGrid,
}

impl Rollback<'_> {
    /// Applies the exercise condition at column `i` if exercise is possible there.
    fn adjust<T: Tree>(&self, lattice: &BlackScholesLattice<T>, i: Size, values: &mut Array) {
        if self.exercise_times.can_exercise(self.grid[i]) {
            for (j, v) in values.iter_mut().enumerate() {
                *v = v.max(self.payoff.value(lattice.underlying(i, j)));
            }
        }
    }

    fn run_lattice<T: Tree>(
        &self,
        tree: T,
        r: Real,
        maturity: Time,
        steps: Size,
    ) -> Result<TreeGreeks> {
        let lattice = BlackScholesLattice::new(tree, r, maturity, steps)?;
        let mut values = Array::new(lattice.size(steps));
        self.adjust(&lattice, steps, &mut values);
        let mut gamma = None;
        let mut delta = None;
        for i in (0..steps).rev() {
            let mut next = Array::new(lattice.size(i));
            lattice.stepback(i, &values, &mut next)?;
            values = next;
            self.adjust(&lattice, i, &mut values);
            match i {
                2 => {
                    ql_require!(values.len() == 3, "Expect 3 nodes in grid at second step");
                    let (p2d, p2m, p2u) = (values[0], values[1], values[2]);
                    let s2u = lattice.underlying(2, 2);
                    let s2m = lattice.underlying(2, 1);
                    let s2d = lattice.underlying(2, 0);
                    // coincident nodes make these ratios not numbers
                    if s2u > s2m && s2m > s2d {
                        let delta2u = (p2u - p2m) / (s2u - s2m);
                        let delta2d = (p2m - p2d) / (s2m - s2d);
                        gamma = Some((delta2u - delta2d) / ((s2u - s2d) / 2.0));
                    }
                }
                1 => {
                    ql_require!(values.len() == 2, "Expect 2 nodes in grid at first step");
                    let s1u = lattice.underlying(1, 1);
                    let s1d = lattice.underlying(1, 0);
                    if s1u > s1d {
                        delta = Some((values[1] - values[0]) / (s1u - s1d));
                    }
                }
                _ => {}
            }
        }
        Ok(TreeGreeks {
            value: values[0],
            delta,
            gamma,
        })
    }
}

/// Theta from the Black-Scholes PDE, `rV - (r-q)SΔ - ½σ²S²Γ`
/// (`QuantLib::blackScholesTheta`).
///
/// # Errors
/// Returns an error if the curves or the local vol cannot be evaluated.
pub fn black_scholes_theta(
    process: &GeneralizedBlackScholesProcess,
    value: Real,
    delta: Real,
    gamma: Real,
) -> Result<Real> {
    let u = process.state_variable().value()?;
    let r = process
        .risk_free_rate()
        .zero_rate_time(0.0, Compounding::Continuous, Frequency::NoFrequency, false)?
        .rate();
    let q = process
        .dividend_yield()
        .zero_rate_time(0.0, Compounding::Continuous, Frequency::NoFrequency, false)?
        .rate();
    let v = process.local_volatility().local_vol_time(0.0, u, false)?;
    Ok(r * value - (r - q) * u * delta - 0.5 * v * v * u * u * gamma)
}
