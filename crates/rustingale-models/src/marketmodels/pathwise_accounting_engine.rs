//! Pathwise (adjoint) deltas of an LMM Euler simulation
//! (`ql/models/marketmodels/pathwiseaccountingengine.{hpp,cpp}` and
//! `pathwisediscounter.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Matrix;
use rustingale_math::statistics::SequenceStatisticsInc;

use super::evolution_description::money_market_measure;
use super::evolvers::{LogNormalFwdRateEvolver, LogNormalScheme, MarketModelEvolver};
use super::market_model::MarketModel;
use super::pathwise_greeks::{RatePseudoRootJacobian, RatePseudoRootJacobianAllElements};
use super::pathwise_products::{MarketModelPathwiseMultiProduct, PathwiseCashFlow};
use super::utilities::check_increasing_times;

/// Discount factor to a payment time, log-linearly interpolated between rate times, and
/// its derivatives in the rates (`QuantLib::MarketModelPathwiseDiscounter`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseDiscounter {
    before: Size,
    post_weight: Real,
    taus: Vec<Time>,
}

impl MarketModelPathwiseDiscounter {
    /// Creates the discounter for `payment_time` on the `rate_times` grid.
    ///
    /// # Errors
    /// Returns an error if `rate_times` is not increasing or has fewer than two times.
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
            post_weight: 1.0 - before_weight,
            taus: rate_times.windows(2).map(|w| w[1] - w[0]).collect(),
        })
    }

    /// Fills `factors[0]` with the discount factor at step `current_step` and
    /// `factors[1 + i]` with its derivative in rate `i`; `discounts` holds `P(t_0, t_j)`
    /// per step.
    pub fn get_factors(&self, discounts: &Matrix, current_step: Size, factors: &mut [Real]) {
        let n = self.taus.len();
        let d = |j: Size| discounts[(current_step, j)];
        let before = self.before;
        let (pre_df, post_df) = (d(before), d(before + 1));
        factors[before + 2..=n].fill(0.0);
        let (df, last) = if self.post_weight == 0.0 {
            (pre_df, before)
        } else {
            (
                pre_df * (post_df / pre_df).powf(self.post_weight),
                before + 1,
            )
        };
        factors[0] = df;
        for i in 0..last {
            factors[i + 1] = -df * self.taus[i] * d(i + 1) / d(i);
        }
        if self.post_weight == 0.0 {
            factors[before + 1] = 0.0;
        } else {
            factors[before + 1] *= self.post_weight;
        }
    }
}

/// Callbacks letting the vega engines extend the pathwise delta computation.
trait PathwiseHooks {
    /// Called after each evolution step with the rates before and after it, the
    /// one-period discount ratios (index 0 is one) and the step's Gaussians.
    fn after_step(
        &mut self,
        _step: Size,
        _old_rates: &[Real],
        _discount_ratios: &[Real],
        _new_rates: &[Real],
        _gaussians: &[Real],
    ) -> Result<()> {
        Ok(())
    }
    /// Called with the full rate derivatives of `product`'s flows discounted at
    /// `step_to_use`.
    fn on_flow(&mut self, _product: Size, _step_to_use: Size, _derivatives: &[Real]) {}
    /// Called after `product`'s delta vector `v` has been propagated back to row
    /// `next_index`.
    fn on_propagate(&mut self, _product: Size, _next_index: Size, _v: &Matrix) {}
}

/// Plain deltas: no extra work.
impl PathwiseHooks for () {}

/// Forward simulation and backward delta propagation shared by the pathwise engines.
#[derive(Debug)]
struct PathwiseCore {
    evolver: LogNormalFwdRateEvolver,
    product: Box<dyn MarketModelPathwiseMultiProduct>,
    model: Arc<dyn MarketModel>,
    initial_numeraire_value: Real,
    do_deflation: bool,
    discounters: Vec<MarketModelPathwiseDiscounter>,
    cash_flow_indices_this_step: Vec<Vec<Size>>,
    number_cash_flows_this_step: Vec<Size>,
    cash_flows_generated: Vec<Vec<PathwiseCashFlow>>,
    numeraires_held: Vec<Real>,
    number_cash_flows_this_index: Vec<Vec<Size>>,
    total_cash_flows_this_index: Vec<Matrix>,
    deflator_and_derivatives: Vec<Real>,
    full_derivatives: Vec<Real>,
    v: Vec<Matrix>,
    libor_ratios: Matrix,
    steps_discounts_squared: Matrix,
    libor_rates: Matrix,
    discounts: Matrix,
    steps_discounts: Vec<Real>,
    partials: Matrix,
    last_forwards: Vec<Real>,
}

impl PathwiseCore {
    fn new(
        evolver: LogNormalFwdRateEvolver,
        product: Box<dyn MarketModelPathwiseMultiProduct>,
        model: Arc<dyn MarketModel>,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        ql_require!(
            evolver.scheme() == LogNormalScheme::Euler,
            "the pathwise accounting engines rely on the LMM Euler scheme"
        );
        let n = model.number_of_rates();
        let steps = model.number_of_steps();
        let products = product.number_of_products();
        let cash_flow_times = product.possible_cash_flow_times();
        let rate_times = product.evolution().rate_times();
        let evolution_times = product.evolution().evolution_times();
        let discounters = cash_flow_times
            .iter()
            .map(|&t| MarketModelPathwiseDiscounter::new(t, rate_times))
            .collect::<Result<Vec<_>>>()?;
        let mut cash_flow_indices_this_step = vec![Vec::new(); steps];
        for (i, &t) in cash_flow_times.iter().enumerate() {
            let index = evolution_times
                .partition_point(|&e| e <= t)
                .saturating_sub(1);
            cash_flow_indices_this_step[index].push(i);
        }
        let flow = PathwiseCashFlow {
            time_index: 0,
            amount: vec![0.0; n + 1],
        };
        let mut discounts = Matrix::zeros(steps + 1, n + 1);
        for i in 0..=steps {
            discounts[(i, 0)] = 1.0;
        }
        let mut steps_discounts = vec![0.0; n + 1];
        steps_discounts[0] = 1.0;
        Ok(Self {
            do_deflation: !product.already_deflated(),
            number_cash_flows_this_step: vec![0; products],
            cash_flows_generated: vec![
                vec![
                    flow;
                    product.max_number_of_cash_flows_per_product_per_step()
                ];
                products
            ],
            numeraires_held: vec![0.0; products],
            number_cash_flows_this_index: vec![vec![0; cash_flow_times.len()]; products],
            total_cash_flows_this_index: vec![
                Matrix::zeros(cash_flow_times.len(), n + 1);
                products
            ],
            deflator_and_derivatives: vec![0.0; n + 1],
            full_derivatives: vec![0.0; n],
            v: vec![Matrix::zeros(steps + 1, n); products],
            libor_ratios: Matrix::zeros(steps + 1, n),
            steps_discounts_squared: Matrix::zeros(steps + 1, n),
            libor_rates: Matrix::zeros(steps + 1, n),
            discounts,
            steps_discounts,
            partials: Matrix::zeros(model.number_of_factors(), n),
            last_forwards: vec![0.0; n],
            discounters,
            cash_flow_indices_this_step,
            evolver,
            product,
            model,
            initial_numeraire_value,
        })
    }

    fn number_of_products(&self) -> Size {
        self.numeraires_held.len()
    }

    fn number_of_rates(&self) -> Size {
        self.model.number_of_rates()
    }

    /// Simulates one path, leaving the value of each product in `numeraires_held` and
    /// its deltas in row 0 of `v`.
    fn run_path(&mut self, hooks: &mut impl PathwiseHooks) -> Result<()> {
        let final_step = self.forward_pass(hooks)?;
        self.backward_pass(final_step, hooks);
        Ok(())
    }

    /// Writes product `i`'s value at `values[0]` and deltas at `values[1..=n]`.
    fn write_values(&self, i: Size, values: &mut [Real]) {
        values[0] = self.numeraires_held[i] * self.initial_numeraire_value;
        for (j, v) in values[1..=self.number_of_rates()].iter_mut().enumerate() {
            *v = self.v[i][(0, j)] * self.initial_numeraire_value;
        }
    }

    /// Evolves the path, recording rates and discount ratios and summing the weighted
    /// flows per payment time; returns the last step done.
    fn forward_pass(&mut self, hooks: &mut impl PathwiseHooks) -> Result<Size> {
        let n = self.number_of_rates();
        self.numeraires_held.fill(0.0);
        for i in 0..self.numeraires_held.len() {
            self.number_cash_flows_this_index[i].fill(0);
            self.total_cash_flows_this_index[i]
                .as_dmatrix_mut()
                .fill(0.0);
            self.v[i].as_dmatrix_mut().fill(0.0);
        }
        self.last_forwards
            .copy_from_slice(self.model.initial_rates());
        let mut weight = self.evolver.start_new_path()?;
        self.product.reset();
        loop {
            let this_step = self.evolver.current_step();
            let store_step = this_step + 1;
            weight *= self.evolver.advance_step()?;
            let state = self.evolver.current_state();
            let done = self.product.next_time_step(
                state,
                &mut self.number_cash_flows_this_step,
                &mut self.cash_flows_generated,
            );
            let forwards = state.forward_rates();
            for i in 0..n {
                let x = state.discount_ratio(i + 1, i);
                self.steps_discounts[i + 1] = x;
                self.steps_discounts_squared[(store_step, i)] = x * x;
                self.libor_ratios[(store_step, i)] = forwards[i] / self.last_forwards[i];
                self.libor_rates[(store_step, i)] = forwards[i];
                self.discounts[(store_step, i + 1)] = state.discount_ratio(i + 1, 0);
            }
            hooks.after_step(
                this_step,
                &self.last_forwards,
                &self.steps_discounts,
                forwards,
                self.evolver.brownians_this_step(),
            )?;
            self.last_forwards.copy_from_slice(forwards);
            for (i, flows) in self.cash_flows_generated.iter().enumerate() {
                for flow in &flows[..self.number_cash_flows_this_step[i]] {
                    let k = flow.time_index;
                    self.number_cash_flows_this_index[i][k] += 1;
                    for (l, a) in flow.amount.iter().enumerate() {
                        self.total_cash_flows_this_index[i][(k, l)] += a * weight;
                    }
                }
            }
            if done {
                return Ok(this_step);
            }
        }
    }

    /// Discounts the flows and propagates the delta vectors `V` back to time zero.
    fn backward_pass(&mut self, final_step: Size, hooks: &mut impl PathwiseHooks) {
        let steps = self.model.number_of_steps();
        let mut flows_found = false;
        for current_step in (0..steps).rev() {
            let step_to_use = current_step.min(final_step) + 1;
            for k in 0..self.cash_flow_indices_this_step[current_step].len() {
                let cf_index = self.cash_flow_indices_this_step[current_step][k];
                flows_found |= self.discount_flows(cf_index, step_to_use, hooks);
            }
            // Signed: the step before step 0 maps to V's row 0.
            let next_step_index = (current_step as isize - 1).min(final_step as isize) + 1;
            if flows_found && next_step_index != step_to_use as isize {
                #[expect(clippy::cast_sign_loss, reason = "non-negative by construction")]
                self.propagate(current_step, step_to_use, next_step_index as Size, hooks);
            }
        }
    }

    /// Adds the flows paid at payment time `cf_index` to the values and to row
    /// `step_to_use` of `V`; returns whether any product paid there.
    fn discount_flows(
        &mut self,
        cf_index: Size,
        step_to_use: Size,
        hooks: &mut impl PathwiseHooks,
    ) -> bool {
        let n = self.number_of_rates();
        let products = self.number_of_products();
        if (0..products).all(|l| self.number_cash_flows_this_index[l][cf_index] == 0) {
            return false;
        }
        if self.do_deflation {
            self.discounters[cf_index].get_factors(
                &self.discounts,
                step_to_use,
                &mut self.deflator_and_derivatives,
            );
        }
        let dd = &self.deflator_and_derivatives;
        for j in 0..products {
            if self.number_cash_flows_this_index[j][cf_index] == 0 {
                continue;
            }
            let total = &self.total_cash_flows_this_index[j];
            let amount = total[(cf_index, 0)];
            self.numeraires_held[j] += if self.do_deflation {
                amount * dd[0]
            } else {
                amount
            };
            for i in 1..=n {
                let mut derivative = total[(cf_index, i)];
                if self.do_deflation {
                    derivative = derivative * dd[0] + amount * dd[i];
                }
                self.full_derivatives[i - 1] = derivative;
                // Row 0 of V is t = 0, not t_0.
                self.v[j][(step_to_use, i - 1)] += derivative;
            }
            hooks.on_flow(j, step_to_use, &self.full_derivatives);
        }
        true
    }

    /// Carries each product's `V` from row `step_to_use` back to row `next` through the
    /// Euler step `current_step`.
    fn propagate(
        &mut self,
        current_step: Size,
        step_to_use: Size,
        next: Size,
        hooks: &mut impl PathwiseHooks,
    ) {
        let n = self.number_of_rates();
        let factors = self.model.number_of_factors();
        let model = Arc::clone(&self.model);
        let taus = model.evolution().rate_taus();
        let a = model.pseudo_root(current_step);
        for (i, v) in self.v.iter_mut().enumerate() {
            for f in 0..factors {
                let mut partial = 0.0;
                for r in (0..n).rev() {
                    partial += self.libor_rates[(step_to_use, r)] * v[(step_to_use, r)] * a[(r, f)];
                    self.partials[(f, r)] = partial;
                }
            }
            for j in 0..n {
                let summand: Real = (0..factors)
                    .map(|f| a[(j, f)] * self.partials[(f, j)])
                    .sum::<Real>()
                    * taus[j]
                    * self.steps_discounts_squared[(step_to_use, j)];
                v[(next, j)] = v[(step_to_use, j)] * self.libor_ratios[(step_to_use, j)] + summand;
            }
            hooks.on_propagate(i, next, v);
        }
    }
}

/// Values a pathwise product and its deltas to every initial forward by propagating the
/// pathwise derivatives backwards through an Euler-discretised lognormal LMM
/// (`QuantLib::PathwiseAccountingEngine`).
///
/// Results are laid out as in QuantLib: the `p` values first, then for product `i` its
/// `n` deltas starting at `(i + 1) · p`.
#[derive(Debug)]
pub struct PathwiseAccountingEngine {
    core: PathwiseCore,
}

impl PathwiseAccountingEngine {
    /// Creates the engine; `model` supplies the pseudo-roots and is normally the
    /// evolver's own model.
    ///
    /// # Errors
    /// Returns an error if the evolver is not an Euler evolver or a cash-flow time is
    /// off the rate grid.
    pub fn new(
        evolver: LogNormalFwdRateEvolver,
        product: Box<dyn MarketModelPathwiseMultiProduct>,
        model: Arc<dyn MarketModel>,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        PathwiseCore::new(evolver, product, model, initial_numeraire_value)
            .map(|core| Self { core })
    }

    /// Simulates `number_of_paths` paths, adding values and deltas to `stats`.
    ///
    /// # Errors
    /// Propagates evolver and statistics failures.
    pub fn multiple_path_values(
        &mut self,
        stats: &mut SequenceStatisticsInc,
        number_of_paths: Size,
    ) -> Result<()> {
        let mut values =
            vec![0.0; self.core.number_of_products() * (self.core.number_of_rates() + 1)];
        for _ in 0..number_of_paths {
            let weight = self.single_path_values(&mut values)?;
            stats.add_weighted(&values, weight)?;
        }
        Ok(())
    }

    /// Simulates one path into `values` (see the type docs for the layout) and returns
    /// its weight, which is always one: as in QuantLib, the evolver weights are already
    /// folded into the cash flows.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn single_path_values(&mut self, values: &mut [Real]) -> Result<Real> {
        self.core.run_path(&mut ())?;
        let p = self.core.number_of_products();
        let n = self.core.number_of_rates();
        let mut entry = vec![0.0; n + 1];
        for i in 0..p {
            self.core.write_values(i, &mut entry);
            values[i] = entry[0];
            for j in 0..n {
                values[(i + 1) * p + j] = entry[1 + j];
            }
        }
        Ok(1.0)
    }
}

/// Means and standard errors of plain (unweighted) path samples, as the QuantLib vega
/// engines compute them: `errors[j] = sqrt((E[x²] − E[x]²) / paths)`.
fn sample_moments(
    number_of_paths: Size,
    size: Size,
    mut path: impl FnMut(&mut [Real]) -> Result<()>,
) -> Result<(Vec<Real>, Vec<Real>)> {
    let mut values = vec![0.0; size];
    let mut sums = vec![0.0; size];
    let mut sums_sq = vec![0.0; size];
    for _ in 0..number_of_paths {
        path(&mut values)?;
        for ((s, q), v) in sums.iter_mut().zip(&mut sums_sq).zip(&values) {
            *s += v;
            *q += v * v;
        }
    }
    let paths = number_of_paths as Real;
    let means: Vec<Real> = sums.iter().map(|s| s / paths).collect();
    let errors = sums_sq
        .iter()
        .zip(&means)
        .map(|(q, m)| ((q / paths - m * m) / paths).sqrt())
        .collect();
    Ok((means, errors))
}

fn check_vega_bumps(vega_bumps: &[Vec<Matrix>], steps: Size) -> Result<Size> {
    ql_require!(
        vega_bumps.len() == steps,
        "we need one vector of vega bumps for each step."
    );
    let number_bumps = vega_bumps[0].len();
    ql_require!(
        vega_bumps.iter().all(|b| b.len() == number_bumps),
        "We must have precisely the same number of bumps for each step."
    );
    Ok(number_bumps)
}

/// Vegas along given pseudo-root bumps, accumulated through the per-step rate Jacobians.
#[derive(Debug)]
struct BumpedVegas {
    computers: Vec<RatePseudoRootJacobian>,
    jacobians: Vec<Matrix>,
    vegas: Matrix,
}

impl PathwiseHooks for BumpedVegas {
    fn after_step(
        &mut self,
        step: Size,
        old_rates: &[Real],
        discount_ratios: &[Real],
        new_rates: &[Real],
        gaussians: &[Real],
    ) -> Result<()> {
        self.computers[step].get_bumps(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            &mut self.jacobians[step],
        )
    }

    fn on_flow(&mut self, product: Size, step_to_use: Size, derivatives: &[Real]) {
        let jacobian = &self.jacobians[step_to_use - 1];
        for k in 0..self.vegas.columns() {
            self.vegas[(product, k)] += derivatives
                .iter()
                .enumerate()
                .map(|(i, d)| d * jacobian[(k, i)])
                .sum::<Real>();
        }
    }

    fn on_propagate(&mut self, product: Size, next_index: Size, v: &Matrix) {
        if next_index == 0 {
            return;
        }
        let jacobian = &self.jacobians[next_index - 1];
        for l in 0..self.vegas.columns() {
            self.vegas[(product, l)] += (0..v.columns())
                .map(|j| v[(next_index, j)] * jacobian[(l, j)])
                .sum::<Real>();
        }
    }
}

/// Pathwise values, deltas and vegas along user-given pseudo-root bumps
/// (`QuantLib::PathwiseVegasAccountingEngine`).
///
/// Each product has `1 + n + bumps` entries: value, deltas, then one vega per bump.
/// The Jacobians use the discretely compounding money-market measure, which the
/// evolver must also use.
#[derive(Debug)]
pub struct PathwiseVegasAccountingEngine {
    core: PathwiseCore,
    vegas: BumpedVegas,
}

impl PathwiseVegasAccountingEngine {
    /// Creates the engine; `vega_bumps[step][bump]` is the change in the pseudo-root of
    /// `step` along `bump`.
    ///
    /// # Errors
    /// Returns an error if the evolver is not Euler, or the bumps do not cover every
    /// step with the same number of bumps of the right shape.
    pub fn new(
        evolver: LogNormalFwdRateEvolver,
        product: Box<dyn MarketModelPathwiseMultiProduct>,
        model: Arc<dyn MarketModel>,
        vega_bumps: &[Vec<Matrix>],
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        let core = PathwiseCore::new(evolver, product, model, initial_numeraire_value)?;
        let model = &core.model;
        let steps = model.number_of_steps();
        let number_bumps = check_vega_bumps(vega_bumps, steps)?;
        let evolution = model.evolution();
        let numeraires = money_market_measure(evolution);
        let computers = (0..steps)
            .map(|i| {
                RatePseudoRootJacobian::new(
                    model.pseudo_root(i),
                    evolution.first_alive_rate()[i],
                    numeraires[i],
                    evolution.rate_taus(),
                    &vega_bumps[i],
                    model.displacements(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let vegas = BumpedVegas {
            computers,
            jacobians: vec![Matrix::zeros(number_bumps, model.number_of_rates()); steps],
            vegas: Matrix::zeros(core.number_of_products(), number_bumps),
        };
        Ok(Self { core, vegas })
    }

    fn entries_per_product(&self) -> Size {
        1 + self.core.number_of_rates() + self.vegas.vegas.columns()
    }

    /// Simulates one path into `values`, laid out per product as in the type docs.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn single_path_values(&mut self, values: &mut [Real]) -> Result<()> {
        self.vegas.vegas.as_dmatrix_mut().fill(0.0);
        self.core.run_path(&mut self.vegas)?;
        let entries = self.entries_per_product();
        let n = self.core.number_of_rates();
        for (i, chunk) in values.chunks_exact_mut(entries).enumerate() {
            self.core.write_values(i, chunk);
            for (k, v) in chunk[n + 1..].iter_mut().enumerate() {
                *v = self.vegas.vegas[(i, k)] * self.core.initial_numeraire_value;
            }
        }
        Ok(())
    }

    /// Simulates `number_of_paths` paths and returns the means and standard errors of
    /// every entry.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn multiple_path_values(
        &mut self,
        number_of_paths: Size,
    ) -> Result<(Vec<Real>, Vec<Real>)> {
        let size = self.core.number_of_products() * self.entries_per_product();
        sample_moments(number_of_paths, size, |values| {
            self.single_path_values(values)
        })
    }
}

/// Per-step Jacobians of every rate in every pseudo-root element.
#[derive(Debug)]
struct ElementaryJacobians {
    computers: Vec<RatePseudoRootJacobianAllElements>,
    /// Per-step contiguous buffers of length `n * n * factors` laid out as `(r, k, f)`.
    jacobians: Vec<Vec<Real>>,
    alive_indices: Vec<Size>,
}

impl PathwiseHooks for ElementaryJacobians {
    fn after_step(
        &mut self,
        step: Size,
        old_rates: &[Real],
        discount_ratios: &[Real],
        new_rates: &[Real],
        gaussians: &[Real],
    ) -> Result<()> {
        self.computers[step].get_bumps_flat(
            old_rates,
            discount_ratios,
            new_rates,
            gaussians,
            &mut self.jacobians[step],
        )
    }
}

/// Pathwise vegas computed for every pseudo-root element and then combined into the
/// given bumps (`QuantLib::PathwiseVegasOuterAccountingEngine`); same layout as
/// [`PathwiseVegasAccountingEngine`].
#[derive(Debug)]
pub struct PathwiseVegasOuterAccountingEngine {
    core: PathwiseCore,
    jacobians: ElementaryJacobians,
    vega_bumps: Vec<Vec<Matrix>>,
}

impl PathwiseVegasOuterAccountingEngine {
    /// Creates the engine; see [`PathwiseVegasAccountingEngine::new`].
    ///
    /// # Errors
    /// As [`PathwiseVegasAccountingEngine::new`].
    pub fn new(
        evolver: LogNormalFwdRateEvolver,
        product: Box<dyn MarketModelPathwiseMultiProduct>,
        model: Arc<dyn MarketModel>,
        vega_bumps: Vec<Vec<Matrix>>,
        initial_numeraire_value: Real,
    ) -> Result<Self> {
        let core = PathwiseCore::new(evolver, product, model, initial_numeraire_value)?;
        let model = &core.model;
        let steps = model.number_of_steps();
        check_vega_bumps(&vega_bumps, steps)?;
        let (n, factors) = (model.number_of_rates(), model.number_of_factors());
        let evolution = model.evolution();
        let numeraires = money_market_measure(evolution);
        let computers = (0..steps)
            .map(|i| {
                RatePseudoRootJacobianAllElements::new(
                    model.pseudo_root(i),
                    evolution.first_alive_rate()[i],
                    numeraires[i],
                    evolution.rate_taus(),
                    model.displacements(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let jacobians = ElementaryJacobians {
            computers,
            jacobians: vec![vec![0.0; n * n * factors]; steps],
            alive_indices: evolution.first_alive_rate().to_vec(),
        };
        Ok(Self {
            core,
            jacobians,
            vega_bumps,
        })
    }

    fn number_of_elementary_vegas(&self) -> Size {
        self.core.model.number_of_steps()
            * self.core.number_of_rates()
            * self.core.model.number_of_factors()
    }

    /// Simulates one path into `values`: per product, value, deltas, then the vega of
    /// every pseudo-root element `(step, rate, factor)` in row-major order.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn single_path_values(&mut self, values: &mut [Real]) -> Result<()> {
        self.core.run_path(&mut self.jacobians)?;
        let n = self.core.number_of_rates();
        let factors = self.core.model.number_of_factors();
        let entries = 1 + n + self.number_of_elementary_vegas();
        let scale = self.core.initial_numeraire_value;
        let step_stride = n * factors;
        for (i, chunk) in values.chunks_exact_mut(entries).enumerate() {
            self.core.write_values(i, chunk);
            let v = &self.core.v[i];
            let vegas_out = &mut chunk[n + 1..];
            vegas_out.fill(0.0);
            for (step, (jac_step, &alive)) in self
                .jacobians
                .jacobians
                .iter()
                .zip(&self.jacobians.alive_indices)
                .enumerate()
            {
                let step_out = &mut vegas_out[step * step_stride..(step + 1) * step_stride];
                for r in alive..n {
                    let vr = v[(step + 1, r)] * scale;
                    if vr == 0.0 {
                        continue;
                    }
                    let jac_r = &jac_step[r * step_stride..(r + 1) * step_stride];
                    let start = alive * factors;
                    let end = (r + 1) * factors;
                    for (dst, &src) in step_out[start..end].iter_mut().zip(&jac_r[start..end]) {
                        *dst += vr * src;
                    }
                }
            }
        }
        Ok(())
    }

    /// Means and standard errors of the elementary vegas (layout as
    /// [`Self::single_path_values`]).
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn multiple_path_values_elementary(
        &mut self,
        number_of_paths: Size,
    ) -> Result<(Vec<Real>, Vec<Real>)> {
        let size = self.core.number_of_products()
            * (1 + self.core.number_of_rates() + self.number_of_elementary_vegas());
        sample_moments(number_of_paths, size, |values| {
            self.single_path_values(values)
        })
    }

    /// Means and standard errors in the [`PathwiseVegasAccountingEngine`] layout. As in
    /// QuantLib, the vegas are linear combinations of the elementary means and their
    /// standard errors are reported as zero.
    ///
    /// # Errors
    /// Propagates evolver failures.
    pub fn multiple_path_values(
        &mut self,
        number_of_paths: Size,
    ) -> Result<(Vec<Real>, Vec<Real>)> {
        let (all_means, all_errors) = self.multiple_path_values_elementary(number_of_paths)?;
        let n = self.core.number_of_rates();
        let factors = self.core.model.number_of_factors();
        let bumps = self.vega_bumps[0].len();
        let products = self.core.number_of_products();
        let inner = 1 + n + self.number_of_elementary_vegas();
        let outer = 1 + n + bumps;
        let mut means = vec![0.0; outer * products];
        let mut errors = vec![0.0; outer * products];
        for p in 0..products {
            means[p * outer..=p * outer + n].copy_from_slice(&all_means[p * inner..=p * inner + n]);
            errors[p * outer..=p * outer + n]
                .copy_from_slice(&all_errors[p * inner..=p * inner + n]);
            let elementary = &all_means[p * inner + 1 + n..(p + 1) * inner];
            for bump in 0..bumps {
                let mut vega = 0.0;
                for (t, step_bumps) in self.vega_bumps.iter().enumerate() {
                    let b = &step_bumps[bump];
                    for r in 0..n {
                        for f in 0..factors {
                            vega += b[(r, f)] * elementary[t * n * factors + r * factors + f];
                        }
                    }
                }
                means[p * outer + 1 + n + bump] = vega;
            }
        }
        Ok((means, errors))
    }
}
