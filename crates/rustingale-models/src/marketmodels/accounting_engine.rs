//! Path-wise numeraire accounting of market-model products
//! (`ql/models/marketmodels/discounter.{hpp,cpp}` and `accountingengine.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::statistics::SequenceStatisticsInc;

use super::curve_state::CurveState;
use super::evolvers::MarketModelEvolver;
use super::products::{MarketModelCashFlow, MarketModelMultiProduct};
use super::utilities::check_increasing_times;

/// Values a unit paid at `payment_time` in numeraire bonds, log-linearly interpolating
/// between the surrounding rate times (`QuantLib::MarketModelDiscounter`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MarketModelDiscounter {
    before: Size,
    before_weight: Real,
}

impl MarketModelDiscounter {
    /// Creates a discounter for `payment_time` on `rate_times`.
    ///
    /// # Errors
    /// Returns an error if `rate_times` has fewer than two points or is not strictly
    /// increasing and positive.
    pub fn new(payment_time: Time, rate_times: &[Time]) -> Result<Self> {
        check_increasing_times(rate_times)?;
        ql_require!(rate_times.len() > 1, "at least two rate times are required");
        let before = rate_times
            .partition_point(|&t| t < payment_time)
            .min(rate_times.len() - 2);
        let before_weight = 1.0
            - (payment_time - rate_times[before]) / (rate_times[before + 1] - rate_times[before]);
        Ok(Self {
            before,
            before_weight,
        })
    }

    /// Value of the payment in units of bond `numeraire`.
    #[expect(
        clippy::float_cmp,
        reason = "exact 0/1 weights mark payments on rate times, as in C++"
    )]
    pub fn numeraire_bonds(&self, cs: &dyn CurveState, numeraire: Size) -> Real {
        let pre = cs.discount_ratio(self.before, numeraire);
        if self.before_weight == 1.0 {
            return pre;
        }
        let post = cs.discount_ratio(self.before + 1, numeraire);
        if self.before_weight == 0.0 {
            return post;
        }
        pre.powf(self.before_weight) * post.powf(1.0 - self.before_weight)
    }
}

/// Discounters and cash-flow buffers for accounting a product's cash flows along one
/// path in a rolling numeraire portfolio; shared by [`AccountingEngine`] and the nested
/// simulations of the upper-bound engine.
#[derive(Debug, Clone)]
pub(super) struct PathAccounting {
    discounters: Vec<MarketModelDiscounter>,
    numeraires_held: Vec<Real>,
    number_cash_flows_this_step: Vec<Size>,
    cash_flows_generated: Vec<Vec<MarketModelCashFlow>>,
}

impl PathAccounting {
    /// Buffers sized for `product`.
    pub(super) fn new(product: &dyn MarketModelMultiProduct) -> Result<Self> {
        let products = product.number_of_products();
        let max_flows = product.max_number_of_cash_flows_per_product_per_step();
        let rate_times = product.evolution().rate_times();
        let discounters = product
            .possible_cash_flow_times()
            .into_iter()
            .map(|t| MarketModelDiscounter::new(t, rate_times))
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            discounters,
            numeraires_held: vec![0.0; products],
            number_cash_flows_this_step: vec![0; products],
            cash_flows_generated: vec![vec![MarketModelCashFlow::default(); max_flows]; products],
        })
    }

    /// Simulates one path from the evolver's current start, writing each product's value
    /// (times `initial_numeraire_value`) into `values`; returns the path weight.
    pub(super) fn single_path_values(
        &mut self,
        evolver: &mut dyn MarketModelEvolver,
        product: &mut dyn MarketModelMultiProduct,
        initial_numeraire_value: Real,
        values: &mut [Real],
    ) -> Result<Real> {
        self.numeraires_held.fill(0.0);
        let mut weight = evolver.start_new_path()?;
        product.reset();
        let mut principal_in_numeraire_portfolio = 1.0;
        loop {
            let this_step = evolver.current_step();
            weight *= evolver.advance_step()?;
            let state = evolver.current_state();
            let done = product.next_time_step(
                state,
                &mut self.number_cash_flows_this_step,
                &mut self.cash_flows_generated,
            );
            let numeraire = evolver.numeraires()[this_step];
            for (i, held) in self.numeraires_held.iter_mut().enumerate() {
                for cf in &self.cash_flows_generated[i][..self.number_cash_flows_this_step[i]] {
                    let bonds = cf.amount
                        * self.discounters[cf.time_index].numeraire_bonds(state, numeraire);
                    *held += bonds / principal_in_numeraire_portfolio;
                }
            }
            if done {
                break;
            }
            let next_numeraire = evolver.numeraires()[this_step + 1];
            principal_in_numeraire_portfolio *= state.discount_ratio(numeraire, next_numeraire);
        }
        for (v, held) in values.iter_mut().zip(&self.numeraires_held) {
            *v = held * initial_numeraire_value;
        }
        Ok(weight)
    }

    /// Simulates `number_of_paths` paths, adding each weighted sample to `stats`.
    pub(super) fn multiple_path_values(
        &mut self,
        evolver: &mut dyn MarketModelEvolver,
        product: &mut dyn MarketModelMultiProduct,
        initial_numeraire_value: Real,
        stats: &mut SequenceStatisticsInc,
        number_of_paths: Size,
    ) -> Result<()> {
        let mut values = vec![0.0; product.number_of_products()];
        for _ in 0..number_of_paths {
            let weight =
                self.single_path_values(evolver, product, initial_numeraire_value, &mut values)?;
            stats.add_weighted(&values, weight)?;
        }
        Ok(())
    }
}

/// Prices a product by simulating paths with an evolver and accumulating its cash flows in
/// a rolling numeraire portfolio (`QuantLib::AccountingEngine`).
#[derive(Debug)]
pub struct AccountingEngine {
    evolver: Box<dyn MarketModelEvolver>,
    product: Box<dyn MarketModelMultiProduct>,
    initial_numeraire_value: Real,
    accounting: PathAccounting,
}

impl AccountingEngine {
    /// Creates the engine. `initial_numeraire_value` is today's price of the first-step
    /// numeraire bond.
    ///
    /// # Errors
    /// Returns an error if a cash-flow discounter cannot be built.
    pub fn new(
        evolver: Box<dyn MarketModelEvolver>,
        product: Box<dyn MarketModelMultiProduct>,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        Ok(Self {
            accounting: PathAccounting::new(product.as_ref())?,
            evolver,
            product,
            initial_numeraire_value,
        })
    }

    /// Simulates one path, writing each product's value into `values`; returns the path
    /// weight.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn single_path_values(&mut self, values: &mut [Real]) -> Result<Real> {
        self.accounting.single_path_values(
            self.evolver.as_mut(),
            self.product.as_mut(),
            self.initial_numeraire_value,
            values,
        )
    }

    /// Simulates `number_of_paths` paths, adding each weighted sample to `stats`.
    ///
    /// # Errors
    /// Propagates evolver or statistics failures.
    pub fn multiple_path_values(
        &mut self,
        stats: &mut SequenceStatisticsInc,
        number_of_paths: Size,
    ) -> Result<()> {
        self.accounting.multiple_path_values(
            self.evolver.as_mut(),
            self.product.as_mut(),
            self.initial_numeraire_value,
            stats,
            number_of_paths,
        )
    }
}
