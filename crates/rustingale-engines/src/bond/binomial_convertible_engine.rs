//! Binomial Tsiveriotis-Fernandes engine for convertible bonds
//! (`ql/pricingengines/bond/binomialconvertibleengine.hpp`,
//! `discretizedconvertible.{hpp,cpp}` and
//! `ql/methods/lattices/tflattice.hpp`).
//!
//! C++ rolls a `DiscretizedAsset` back on a lattice that downcasts it to a
//! `DiscretizedConvertible`; here the lattice rolls the convertible
//! directly, and the convertible reads the stock prices it needs from the
//! lattice it is rolled on.

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{
    Compounding, Quote, Rate, Real, Result, Size, Spread, Time, close, close_enough, ql_require,
};
use rustingale_instruments::{
    BondResults, CallabilityType, ConvertibleBond, ConvertibleBondArguments, Instrument,
    PricingEngine,
};
use rustingale_math::Array;
use rustingale_methods::lattices::{BlackScholesLattice, Tree, TreeLatticeModel};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::{Date, ExerciseType, Frequency, TimeGrid};

use crate::vanilla::{BinomialTreeType, TreeRunner, with_tree};

/// A binomial lattice approximating the Tsiveriotis-Fernandes model
/// (`QuantLib::TsiveriotisFernandesLattice`): values are discounted at a
/// rate blending the risk-free rate, for the part expected to convert, and
/// the risk-free rate plus the credit spread, for the rest.
#[derive(Debug, Clone)]
pub struct TsiveriotisFernandesLattice<T: Tree> {
    lattice: BlackScholesLattice<T>,
    pu: Real,
    pd: Real,
    credit_spread: Spread,
}

impl<T: Tree> TsiveriotisFernandesLattice<T> {
    /// The lattice on `tree` over `[0, end]` in `steps` steps.
    ///
    /// # Errors
    /// Returns an error if the tree's up probability is outside `[0, 1]`
    /// or the lattice cannot be built.
    pub fn new(
        tree: T,
        risk_free_rate: Rate,
        end: Time,
        steps: Size,
        credit_spread: Spread,
    ) -> Result<Self> {
        let pd = tree.probability(0, 0, 0);
        let pu = tree.probability(0, 0, 1);
        ql_require!(pu <= 1.0, "probability ({pu}) higher than one");
        ql_require!(pu >= 0.0, "negative ({pu}) probability");
        Ok(Self {
            lattice: BlackScholesLattice::new(tree, risk_free_rate, end, steps)?,
            pu,
            pd,
            credit_spread,
        })
    }

    /// The credit spread.
    pub const fn credit_spread(&self) -> Spread {
        self.credit_spread
    }

    /// The lattice's time grid.
    pub fn time_grid(&self) -> &TimeGrid {
        self.lattice.time_grid()
    }

    /// The stock prices at time `t`.
    ///
    /// # Errors
    /// Returns an error if `t` is not on the grid.
    pub fn grid(&self, t: Time) -> Result<Array> {
        let i = self.time_grid().index(t)?;
        Ok(Array::from_iter(
            (0..self.lattice.size(i)).map(|j| self.lattice.underlying(i, j)),
        ))
    }

    /// One step back from column `i + 1` to `i`: values discounted at
    /// each node's blended rate, conversion probabilities averaged, and
    /// the new blended rates.
    fn stepback(&self, i: Size, asset: &mut DiscretizedConvertible) {
        let n = self.lattice.size(i);
        let r = self.lattice.risk_free_rate();
        let dt = self.lattice.dt();
        let (pu, pd) = (self.pu, self.pd);
        let values = &asset.values;
        let probability = &asset.conversion_probability;
        let rate = &asset.spread_adjusted_rate;
        let mut new_values = Array::new(n);
        let mut new_probability = Array::new(n);
        let mut new_rate = Array::new(n);
        for j in 0..n {
            new_probability[j] = pd * probability[j] + pu * probability[j + 1];
            new_rate[j] =
                new_probability[j] * r + (1.0 - new_probability[j]) * (r + self.credit_spread);
            new_values[j] = pd * values[j] / (1.0 + rate[j] * dt)
                + pu * values[j + 1] / (1.0 + rate[j + 1] * dt);
        }
        asset.values = new_values;
        asset.conversion_probability = new_probability;
        asset.spread_adjusted_rate = new_rate;
    }

    /// Sets `asset` at time `t` with values for the lattice's nodes there.
    ///
    /// # Errors
    /// Returns an error if `t` is not on the grid or the asset cannot be
    /// reset.
    pub fn initialize(&self, asset: &mut DiscretizedConvertible, t: Time) -> Result<()> {
        let i = self.time_grid().index(t)?;
        asset.time = t;
        asset.reset(self.lattice.size(i), self)
    }

    /// Rolls `asset` back to `to` and adjusts it there.
    ///
    /// # Errors
    /// Returns an error if `to` is after the asset's time or off the grid.
    pub fn rollback(&self, asset: &mut DiscretizedConvertible, to: Time) -> Result<()> {
        self.partial_rollback(asset, to)?;
        asset.adjust_values(self)
    }

    /// Rolls `asset` back to `to`, adjusting it on every step but the last.
    ///
    /// # Errors
    /// Returns an error if `to` is after the asset's time or off the grid.
    pub fn partial_rollback(&self, asset: &mut DiscretizedConvertible, to: Time) -> Result<()> {
        let from = asset.time;
        if close(from, to) {
            return Ok(());
        }
        ql_require!(
            from > to,
            "cannot roll the asset back to {to} (it is already at t = {from})"
        );
        let grid = self.time_grid();
        let i_from = grid.index(from)?;
        let i_to = grid.index(to)?;
        for i in (i_to..i_from).rev() {
            self.stepback(i, asset);
            asset.time = grid[i];
            // skip the very last adjustment
            if i != i_to {
                asset.adjust_values(self)?;
            }
        }
        Ok(())
    }

    /// The asset's value at time 0 from its values at its current time,
    /// through the lattice's state prices.
    ///
    /// # Errors
    /// Returns an error if the asset's time is off the grid.
    pub fn present_value(&self, asset: &DiscretizedConvertible) -> Result<Real> {
        let i = self.time_grid().index(asset.time)?;
        let lattice = &self.lattice;
        let mut prices = vec![1.0];
        for k in 0..i {
            let mut next = vec![0.0; lattice.size(k + 1)];
            for (j, price) in prices.iter().enumerate() {
                for branch in 0..lattice.branches() {
                    next[lattice.descendant(k, j, branch)] +=
                        price * lattice.discount(k, j) * lattice.probability(k, j, branch);
                }
            }
            prices = next;
        }
        Ok(prices
            .iter()
            .zip(asset.values.iter())
            .map(|(p, v)| p * v)
            .sum())
    }
}

/// A convertible bond on a lattice (`QuantLib::DiscretizedConvertible`):
/// its values, the probability of conversion and the blended discount
/// rate at each node.
#[derive(Clone)]
pub struct DiscretizedConvertible {
    arguments: ConvertibleBondArguments,
    process: Arc<GeneralizedBlackScholesProcess>,
    credit_spread: Arc<dyn Quote>,
    dividends: Vec<Arc<dyn Dividend>>,
    dividend_values: Array,
    dividend_times: Vec<Time>,
    stopping_times: Vec<Time>,
    callability_times: Vec<Time>,
    coupon_times: Vec<Time>,
    coupon_amounts: Vec<Real>,
    time: Time,
    values: Array,
    conversion_probability: Array,
    spread_adjusted_rate: Array,
    latest_adjustment: Option<Time>,
}

impl std::fmt::Debug for DiscretizedConvertible {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscretizedConvertible")
            .field("arguments", &self.arguments)
            .field("dividend_values", &self.dividend_values)
            .field("stopping_times", &self.stopping_times)
            .field("callability_times", &self.callability_times)
            .field("coupon_times", &self.coupon_times)
            .field("time", &self.time)
            .field("values", &self.values)
            .finish_non_exhaustive()
    }
}

impl DiscretizedConvertible {
    /// The convertible described by `arguments`, with the dividends paid
    /// after its settlement date. Times are measured from the settlement
    /// date on the risk-free curve's day counter and, given a `grid`,
    /// moved to its closest points. Coupon amounts are taken as of
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if a discount factor or coupon amount cannot be
    /// computed.
    pub fn new(
        arguments: ConvertibleBondArguments,
        process: Arc<GeneralizedBlackScholesProcess>,
        dividends: &[Arc<dyn Dividend>],
        credit_spread: Arc<dyn Quote>,
        grid: Option<&TimeGrid>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let settlement = arguments.settlement_date;
        let dividends: Vec<_> = dividends
            .iter()
            .filter(|d| !d.has_occurred(settlement, Some(false), None))
            .cloned()
            .collect();
        let risk_free = process.risk_free_rate();
        let dividend_values = dividends
            .iter()
            .map(|d| Ok(d.amount(evaluation_date)? * risk_free.discount(d.date(), false)?))
            .collect::<Result<Vec<_>>>()?;
        let day_counter = risk_free.day_counter().clone();
        let snap = |t: Time| grid.map_or(t, |g| g.closest_time(t));
        let time = |d: Date| snap(day_counter.year_fraction(settlement, d));
        let stopping_times = arguments
            .exercise
            .dates()
            .iter()
            .map(|&d| time(d))
            .collect();
        let callability_times = arguments
            .callabilities
            .iter()
            .map(|c| time(c.date()))
            .collect();
        let mut coupon_times = Vec::new();
        let mut coupon_amounts = Vec::new();
        // every flow but the redemption, the last one
        let n = arguments.cashflows.len();
        for flow in &arguments.cashflows[..n.saturating_sub(1)] {
            if arguments.is_alive(flow.as_ref()) {
                coupon_times.push(time(flow.date()));
                coupon_amounts.push(flow.amount(evaluation_date)?);
            }
        }
        let dividend_times = dividends.iter().map(|d| time(d.date())).collect();
        Ok(Self {
            arguments,
            process,
            credit_spread,
            dividends,
            dividend_values: Array::from_vec(dividend_values),
            dividend_times,
            stopping_times,
            callability_times,
            coupon_times,
            coupon_amounts,
            time: 0.0,
            values: Array::new(0),
            conversion_probability: Array::new(0),
            spread_adjusted_rate: Array::new(0),
            latest_adjustment: None,
        })
    }

    /// The present values of the dividends paid after settlement.
    pub const fn dividend_values(&self) -> &Array {
        &self.dividend_values
    }

    /// The node values at the current time.
    pub const fn values(&self) -> &Array {
        &self.values
    }

    /// The probability of conversion at each node.
    pub const fn conversion_probability(&self) -> &Array {
        &self.conversion_probability
    }

    /// The blended discount rate at each node.
    pub const fn spread_adjusted_rate(&self) -> &Array {
        &self.spread_adjusted_rate
    }

    /// The current time.
    pub const fn time(&self) -> Time {
        self.time
    }

    /// The times the lattice must stop at: conversion, callability and
    /// coupon times.
    pub fn mandatory_times(&self) -> Vec<Time> {
        self.stopping_times
            .iter()
            .chain(&self.callability_times)
            .chain(&self.coupon_times)
            .copied()
            .collect()
    }

    /// Redemption values on `size` nodes, adjusted at the current time,
    /// with blended rates from the conversion probabilities.
    fn reset<T: Tree>(
        &mut self,
        size: Size,
        lattice: &TsiveriotisFernandesLattice<T>,
    ) -> Result<()> {
        self.values = Array::from_elem(size, self.arguments.redemption);
        self.conversion_probability = Array::new(size);
        self.spread_adjusted_rate = Array::new(size);
        // this takes care of convertibility and conversion probabilities
        self.adjust_values(lattice)?;
        let credit_spread = self.credit_spread.value()?;
        let risk_free = self.process.risk_free_rate();
        let exercise = self.arguments.exercise.last_date()?;
        let r = risk_free
            .zero_rate(
                exercise,
                risk_free.day_counter(),
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate();
        for (rate, &p) in self
            .spread_adjusted_rate
            .iter_mut()
            .zip(self.conversion_probability.iter())
        {
            *rate = p * r + (1.0 - p) * (r + credit_spread);
        }
        Ok(())
    }

    /// Applies callability, coupons and conversion once per time.
    fn adjust_values<T: Tree>(&mut self, lattice: &TsiveriotisFernandesLattice<T>) -> Result<()> {
        if self
            .latest_adjustment
            .is_some_and(|t| close_enough(t, self.time))
        {
            return Ok(());
        }
        self.post_adjust_values(lattice)?;
        self.latest_adjustment = Some(self.time);
        Ok(())
    }

    fn is_on_time(&self, t: Time, grid: &TimeGrid) -> Result<bool> {
        Ok(close_enough(grid[grid.index(t)?], self.time))
    }

    fn post_adjust_values<T: Tree>(
        &mut self,
        lattice: &TsiveriotisFernandesLattice<T>,
    ) -> Result<()> {
        let grid = lattice.time_grid();
        let stopping = &self.stopping_times;
        let convertible = match self.arguments.exercise.exercise_type() {
            ExerciseType::American => self.time <= stopping[1] && self.time >= stopping[0],
            ExerciseType::European => self.is_on_time(stopping[0], grid)?,
            ExerciseType::Bermudan => {
                let mut any = false;
                for &t in stopping {
                    any |= self.is_on_time(t, grid)?;
                }
                any
            }
            _ => {
                return Err(rustingale_core::QlError::InvalidArgument(format!(
                    "unsupported exercise type: {:?}",
                    self.arguments.exercise.exercise_type()
                )));
            }
        };
        for i in 0..self.callability_times.len() {
            if self.is_on_time(self.callability_times[i], grid)? {
                self.apply_callability(i, convertible, lattice)?;
            }
        }
        for i in 0..self.coupon_times.len() {
            if self.is_on_time(self.coupon_times[i], grid)? {
                self.values += self.coupon_amounts[i];
            }
        }
        if convertible {
            self.apply_convertibility(lattice)?;
        }
        Ok(())
    }

    fn apply_convertibility<T: Tree>(
        &mut self,
        lattice: &TsiveriotisFernandesLattice<T>,
    ) -> Result<()> {
        let grid = self.adjusted_grid(lattice)?;
        let ratio = self.arguments.conversion_ratio;
        for j in 0..self.values.len() {
            let payoff = ratio * grid[j];
            if self.values[j] <= payoff {
                self.values[j] = payoff;
                self.conversion_probability[j] = 1.0;
            }
        }
        Ok(())
    }

    fn apply_callability<T: Tree>(
        &mut self,
        i: Size,
        convertible: bool,
        lattice: &TsiveriotisFernandesLattice<T>,
    ) -> Result<()> {
        let grid = self.adjusted_grid(lattice)?;
        let callability = self.arguments.callabilities[i];
        let price = callability.price().amount;
        let ratio = self.arguments.conversion_ratio;
        match (callability.callability_type(), callability.trigger()) {
            (CallabilityType::Call, Some(trigger)) => {
                let trigger = self.arguments.redemption / ratio * trigger;
                for (value, &s) in self.values.iter_mut().zip(grid.iter()) {
                    // the callability is conditioned by the trigger, and
                    // might trigger conversion
                    if s >= trigger {
                        *value = price.max(ratio * s).min(*value);
                    }
                }
            }
            (CallabilityType::Call, None) if convertible => {
                for (value, &s) in self.values.iter_mut().zip(grid.iter()) {
                    // exercising the callability might trigger conversion
                    *value = price.max(ratio * s).min(*value);
                }
            }
            (CallabilityType::Call, None) => {
                for value in &mut self.values {
                    *value = price.min(*value);
                }
            }
            (CallabilityType::Put, _) => {
                for value in &mut self.values {
                    *value = value.max(price);
                }
            }
        }
        Ok(())
    }

    /// The stock prices at the current time with the dividends still to
    /// be paid added back.
    fn adjusted_grid<T: Tree>(&self, lattice: &TsiveriotisFernandesLattice<T>) -> Result<Array> {
        let t = self.time;
        let mut grid = lattice.grid(t)?;
        let risk_free = self.process.risk_free_rate();
        for (dividend, &dividend_time) in self.dividends.iter().zip(&self.dividend_times) {
            if dividend_time >= t || close(dividend_time, t) {
                let discount = risk_free.discount_time(dividend_time, false)?
                    / risk_free.discount_time(t, false)?;
                for s in &mut grid {
                    *s += dividend.amount_for_underlying(*s)? * discount;
                }
            }
        }
        Ok(grid)
    }
}

/// Prices convertible bonds on a binomial Tsiveriotis-Fernandes lattice
/// (`QuantLib::BinomialConvertibleEngine<T>`).
///
/// As in C++, the market is flattened to the zero rates and Black vol at
/// the last conversion date, and the stock price is reduced by the present
/// value of the dividends from the curve's reference date on. The tree
/// spans the settlement date to the last conversion date; the value is
/// also the settlement value, and its valuation date the settlement date.
#[derive(Clone)]
pub struct BinomialConvertibleEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    tree: BinomialTreeType,
    time_steps: Size,
    credit_spread: Arc<dyn Quote>,
    dividends: Vec<Arc<dyn Dividend>>,
    evaluation_date: Date,
}

impl std::fmt::Debug for BinomialConvertibleEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BinomialConvertibleEngine")
            .field("tree", &self.tree)
            .field("time_steps", &self.time_steps)
            .field("dividends", &self.dividends.len())
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BinomialConvertibleEngine {
    /// The engine on `process` with `time_steps` steps of `tree`, the
    /// issuer's `credit_spread` and no dividends, as of `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if `time_steps` is 0.
    pub fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        tree: BinomialTreeType,
        time_steps: Size,
        credit_spread: Arc<dyn Quote>,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            time_steps > 0,
            "timeSteps must be positive, {time_steps} not allowed"
        );
        Ok(Self {
            process,
            tree,
            time_steps,
            credit_spread,
            dividends: Vec::new(),
            evaluation_date,
        })
    }

    /// The stock's discrete dividends.
    #[must_use]
    pub fn with_dividends(mut self, dividends: Vec<Arc<dyn Dividend>>) -> Self {
        self.dividends = dividends;
        self
    }

    /// The credit spread.
    pub const fn credit_spread(&self) -> &Arc<dyn Quote> {
        &self.credit_spread
    }

    /// The dividends.
    pub fn dividends(&self) -> &[Arc<dyn Dividend>] {
        &self.dividends
    }
}

/// The rollback on whichever tree the engine uses.
struct ConvertibleRun {
    convertible: DiscretizedConvertible,
    r: Rate,
    maturity: Time,
    steps: Size,
    credit_spread: Spread,
}

impl TreeRunner for ConvertibleRun {
    type Output = Real;

    fn run<T: Tree>(&self, tree: T) -> Result<Real> {
        let lattice = TsiveriotisFernandesLattice::new(
            tree,
            self.r,
            self.maturity,
            self.steps,
            self.credit_spread,
        )?;
        let mut convertible = self.convertible.clone();
        lattice.initialize(&mut convertible, self.maturity)?;
        lattice.rollback(&mut convertible, 0.0)?;
        lattice.present_value(&convertible)
    }
}

impl PricingEngine<ConvertibleBond> for BinomialConvertibleEngine {
    type Results = BondResults;

    fn calculate(&self, bond: &ConvertibleBond) -> Result<BondResults> {
        let arguments = bond.arguments(self.evaluation_date)?;
        let settlement = arguments.settlement_date;
        if bond.is_expired(self.evaluation_date)? {
            return Ok(BondResults {
                value: 0.0,
                settlement_value: 0.0,
                valuation_date: settlement,
            });
        }
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let dividend_yield = process.dividend_yield();
        let black_vol = process.black_volatility();
        let rfdc = risk_free.day_counter().clone();
        let divdc = dividend_yield.day_counter().clone();

        let mut s0 = process.state_variable().value()?;
        ql_require!(s0 > 0.0, "negative or null underlying");
        let maturity_date = arguments.exercise.last_date()?;
        let v = black_vol.black_vol(maturity_date, s0, false)?;
        let continuous = |curve: &dyn rustingale_termstructures::yields::YieldTermStructure, dc| {
            Ok::<_, rustingale_core::QlError>(
                curve
                    .zero_rate(
                        maturity_date,
                        dc,
                        Compounding::Continuous,
                        Frequency::NoFrequency,
                        false,
                    )?
                    .rate(),
            )
        };
        let r = continuous(risk_free.as_ref(), &rfdc)?;
        let q = continuous(dividend_yield.as_ref(), &divdc)?;
        let reference_date = risk_free.reference_date();

        // subtract dividends
        for dividend in &self.dividends {
            if dividend.date() >= reference_date {
                s0 -= dividend.amount(self.evaluation_date)?
                    * risk_free.discount(dividend.date(), false)?;
            }
        }
        ql_require!(s0 > 0.0, "negative value after subtracting dividends");

        // binomial trees with constant coefficients
        let flat_vol = Arc::new(BlackConstantVol::new(
            reference_date,
            black_vol.calendar().clone(),
            v,
            black_vol.day_counter().clone(),
        ));
        let bs = Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
            Arc::new(rustingale_core::SimpleQuote::new(s0)),
            Arc::new(FlatForward::continuous(reference_date, q, divdc)?),
            Arc::new(FlatForward::continuous(reference_date, r, rfdc.clone())?),
            flat_vol,
        )?);
        let maturity = rfdc.year_fraction(settlement, maturity_date);
        let strike = arguments.redemption / arguments.conversion_ratio;
        let credit_spread = self.credit_spread.value()?;
        let grid = TimeGrid::new(maturity, self.time_steps)?;
        let convertible = DiscretizedConvertible::new(
            arguments,
            Arc::clone(&bs),
            &self.dividends,
            Arc::clone(&self.credit_spread),
            Some(&grid),
            self.evaluation_date,
        )?;
        let value = with_tree(
            self.tree,
            &bs,
            maturity,
            self.time_steps,
            strike,
            &ConvertibleRun {
                convertible,
                r,
                maturity,
                steps: self.time_steps,
                credit_spread,
            },
        )?;
        ql_require!(value < Real::MAX, "floating-point overflow on tree grid");
        Ok(BondResults {
            value,
            settlement_value: value,
            valuation_date: settlement,
        })
    }
}
