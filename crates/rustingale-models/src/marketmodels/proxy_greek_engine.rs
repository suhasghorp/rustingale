//! Fries–Joshi proxy-simulation Greeks (`ql/models/marketmodels/proxygreekengine.{hpp,cpp}`).

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::statistics::SequenceStatisticsInc;

use super::accounting_engine::MarketModelDiscounter;
use super::evolvers::{ConstrainedEvolver, MarketModelEvolver};
use super::products::{MarketModelCashFlow, MarketModelMultiProduct};

/// Prices a product on an original evolver and, on the same paths, on constrained
/// evolvers of bumped models whose rates are forced onto the original path; finite
/// differences of the weighted values give the Greeks (`QuantLib::ProxyGreekEngine`).
#[derive(Debug)]
pub struct ProxyGreekEngine {
    original_evolver: Box<dyn MarketModelEvolver>,
    constrained_evolvers: Vec<Vec<Box<dyn ConstrainedEvolver>>>,
    diff_weights: Vec<Vec<Vec<Real>>>,
    accounts: PathAccounts,
}

/// Product, discounters and per-path buffers, kept apart from the evolvers so a path can
/// borrow both.
#[derive(Debug)]
struct PathAccounts {
    start_index_of_constraint: Vec<Size>,
    end_index_of_constraint: Vec<Size>,
    product: Box<dyn MarketModelMultiProduct>,
    initial_numeraire_value: Real,
    discounters: Vec<MarketModelDiscounter>,
    numeraires_held: Vec<Real>,
    number_cash_flows_this_step: Vec<Size>,
    cash_flows_generated: Vec<Vec<MarketModelCashFlow>>,
    constraints: Vec<Real>,
    constraints_active: Vec<bool>,
}

impl ProxyGreekEngine {
    /// Creates the engine. `constrained_evolvers[i]` are the bumped evolvers of Greek
    /// group `i`; `diff_weights[i][k]` combines the original value (weight 0) and the
    /// bumped values (weights 1..) into the `k`-th Greek of the group.
    ///
    /// # Errors
    /// Returns an error if a cash-flow time is off the rate grid or the weights do not
    /// match the evolvers.
    pub fn new(
        evolver: Box<dyn MarketModelEvolver>,
        constrained_evolvers: Vec<Vec<Box<dyn ConstrainedEvolver>>>,
        diff_weights: Vec<Vec<Vec<Real>>>,
        start_index_of_constraint: Vec<Size>,
        end_index_of_constraint: Vec<Size>,
        product: Box<dyn MarketModelMultiProduct>,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        ql_require!(
            diff_weights.len() == constrained_evolvers.len(),
            "one set of weights per group of constrained evolvers is required"
        );
        for (weights, evolvers) in diff_weights.iter().zip(&constrained_evolvers) {
            for w in weights {
                ql_require!(
                    w.len() == evolvers.len() + 1,
                    "weights must cover the original and each constrained evolver"
                );
            }
        }
        let products = product.number_of_products();
        let rate_times = product.evolution().rate_times();
        let discounters = product
            .possible_cash_flow_times()
            .into_iter()
            .map(|t| MarketModelDiscounter::new(t, rate_times))
            .collect::<Result<Vec<_>>>()?;
        let steps = product.evolution().number_of_steps();
        let accounts = PathAccounts {
            numeraires_held: vec![0.0; products],
            number_cash_flows_this_step: vec![0; products],
            cash_flows_generated: vec![
                vec![
                    MarketModelCashFlow::default();
                    product.max_number_of_cash_flows_per_product_per_step()
                ];
                products
            ],
            constraints: vec![0.0; steps],
            constraints_active: vec![false; steps],
            start_index_of_constraint,
            end_index_of_constraint,
            product,
            initial_numeraire_value,
            discounters,
        };
        Ok(Self {
            original_evolver: evolver,
            constrained_evolvers,
            diff_weights,
            accounts,
        })
    }

    /// Simulates `number_of_paths` paths, adding the values to `stats` and the Greeks
    /// to `modified_stats[group][greek]`.
    ///
    /// # Errors
    /// Propagates evolver and statistics failures.
    pub fn multiple_path_values(
        &mut self,
        stats: &mut SequenceStatisticsInc,
        modified_stats: &mut [Vec<SequenceStatisticsInc>],
        number_of_paths: Size,
    ) -> Result<()> {
        let n = self.accounts.product.number_of_products();
        let mut values = vec![0.0; n];
        let mut modified_values: Vec<Vec<Vec<Real>>> = self
            .constrained_evolvers
            .iter()
            .map(|g| vec![vec![0.0; n]; g.len()])
            .collect();
        let mut results = vec![0.0; n];
        for _ in 0..number_of_paths {
            self.single_path_values(&mut values, &mut modified_values)?;
            stats.add(&values)?;
            for (j, group) in self.diff_weights.iter().enumerate() {
                for (k, weights) in group.iter().enumerate() {
                    for (l, r) in results.iter_mut().enumerate() {
                        *r = weights[0] * values[l]
                            + weights[1..]
                                .iter()
                                .zip(&modified_values[j])
                                .map(|(w, v)| w * v[l])
                                .sum::<Real>();
                    }
                    modified_stats[j][k].add(&results)?;
                }
            }
        }
        Ok(())
    }

    /// Simulates one path on the original evolver, then on every constrained evolver
    /// forced onto it.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn single_path_values(
        &mut self,
        values: &mut [Real],
        modified_values: &mut [Vec<Vec<Real>>],
    ) -> Result<()> {
        let accounts = &mut self.accounts;
        accounts.single_evolver_values(self.original_evolver.as_mut(), values, true)?;
        for (group, group_values) in self
            .constrained_evolvers
            .iter_mut()
            .zip(modified_values.iter_mut())
        {
            for (evolver, v) in group.iter_mut().zip(group_values.iter_mut()) {
                evolver.set_this_constraint(&accounts.constraints, &accounts.constraints_active)?;
                accounts.single_evolver_values(evolver.as_mut(), v, false)?;
            }
        }
        Ok(())
    }
}

impl PathAccounts {
    fn single_evolver_values(
        &mut self,
        evolver: &mut dyn MarketModelEvolver,
        values: &mut [Real],
        store_rates: bool,
    ) -> Result<()> {
        self.numeraires_held.fill(0.0);
        let mut weight = evolver.start_new_path()?;
        self.product.reset();
        let mut principal = 1.0;
        if store_rates {
            self.constraints_active.fill(false);
        }
        loop {
            let this_step = evolver.current_step();
            weight *= evolver.advance_step()?;
            let state = evolver.current_state();
            let done = self.product.next_time_step(
                state,
                &mut self.number_cash_flows_this_step,
                &mut self.cash_flows_generated,
            );
            if store_rates {
                self.constraints[this_step] = state.swap_rate(
                    self.start_index_of_constraint[this_step],
                    self.end_index_of_constraint[this_step],
                );
                self.constraints_active[this_step] = true;
            }
            let numeraire = evolver.numeraires()[this_step];
            for (i, held) in self.numeraires_held.iter_mut().enumerate() {
                for cf in &self.cash_flows_generated[i][..self.number_cash_flows_this_step[i]] {
                    let bonds = cf.amount
                        * self.discounters[cf.time_index].numeraire_bonds(state, numeraire);
                    *held += weight * bonds / principal;
                }
            }
            if done {
                break;
            }
            let next_numeraire = evolver.numeraires()[this_step + 1];
            principal *= state.discount_ratio(numeraire, next_numeraire);
        }
        for (v, held) in values.iter_mut().zip(&self.numeraires_held) {
            *v = held * self.initial_numeraire_value;
        }
        Ok(())
    }
}
