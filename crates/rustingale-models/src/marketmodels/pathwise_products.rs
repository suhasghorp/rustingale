//! Products that also report the derivative of each cash flow with respect to the rates
//! (`ql/models/marketmodels/pathwisemultiproduct.hpp`, `products/pathwise/` and
//! `products/multistep/multisteppathwisewrapper.{hpp,cpp}`).

use std::fmt;

use rustingale_core::{Rate, Real, Result, Size, Time, ql_require};

use super::curve_state::{CurveState, LmmCurveState};
use super::evolution_description::EvolutionDescription;
use super::multistep_products::{InverseFloaterTerms, MarketModelCashRebate};
use super::products::{MarketModelCashFlow, MarketModelMultiProduct};
use super::utilities::check_increasing_times;

/// Cash flow with its sensitivities (`MarketModelPathwiseMultiProduct::CashFlow`).
///
/// `amount[0]` is the amount; `amount[1 + i]` its derivative with respect to rate `i`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct PathwiseCashFlow {
    /// Index into [`MarketModelPathwiseMultiProduct::possible_cash_flow_times`].
    pub time_index: Size,
    /// Amount followed by its rate derivatives.
    pub amount: Vec<Real>,
}

/// Product whose cash flows carry their pathwise rate derivatives
/// (`QuantLib::MarketModelPathwiseMultiProduct`).
pub trait MarketModelPathwiseMultiProduct: Send + Sync + fmt::Debug {
    /// Numeraires the product is most naturally priced under.
    fn suggested_numeraires(&self) -> Vec<Size>;
    /// Rate/evolution grid the product needs.
    fn evolution(&self) -> &EvolutionDescription;
    /// All times at which cash flows may be paid.
    fn possible_cash_flow_times(&self) -> Vec<Time>;
    /// Number of products in the bundle.
    fn number_of_products(&self) -> Size;
    /// Upper bound on the cash flows any product pays in one step.
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size;
    /// Whether amounts are already expressed in numeraire units.
    fn already_deflated(&self) -> bool;
    /// Resets the path state before a new path.
    fn reset(&mut self);
    /// Like [`MarketModelMultiProduct::next_time_step`]; each flow's `amount` must have
    /// room for `1 + number_of_rates` entries.
    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool;
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct>;
}

impl Clone for Box<dyn MarketModelPathwiseMultiProduct> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

/// Pathwise inverse floater (`QuantLib::MarketModelPathwiseInverseFloater`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseInverseFloater {
    evolution: EvolutionDescription,
    terms: InverseFloaterTerms,
    last_index: Size,
    current_index: Size,
}

impl MarketModelPathwiseInverseFloater {
    /// Creates the inverse floater, evolving at every rate time but the last.
    ///
    /// # Errors
    /// Returns an error on invalid times or if a term vector has the wrong length.
    pub fn new(rate_times: &[Time], terms: InverseFloaterTerms) -> Result<Self> {
        terms.validate(rate_times)?;
        let last_index = rate_times.len() - 1;
        Ok(Self {
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                rate_times[..last_index].to_vec(),
            )?,
            terms,
            last_index,
            current_index: 0,
        })
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseInverseFloater {
    fn suggested_numeraires(&self) -> Vec<Size> {
        (0..self.last_index).collect()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.terms.payment_times.clone()
    }
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn already_deflated(&self) -> bool {
        false
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let t = &self.terms;
        let sign = t.sign();
        let (inverse, floating) = t.coupons(k, cs.forward_rate(k));
        let flow = &mut flows[0][0];
        flow.amount[1..=self.last_index].fill(0.0);
        flow.time_index = k;
        flow.amount[0] = sign * (inverse - floating);
        flow.amount[k + 1] = if inverse > 0.0 {
            sign * (-t.fixed_multipliers[k] * t.fixed_accruals[k] - t.floating_accruals[k])
        } else {
            -sign * t.floating_accruals[k]
        };
        number[0] = 1;
        self.current_index += 1;
        self.current_index == self.last_index
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
        Box::new(self.clone())
    }
}

/// Swap exchanging each period's rate for a fixed one, both paid at the end of the period
/// (`QuantLib::MarketModelPathwiseSwap`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseSwap {
    evolution: EvolutionDescription,
    accruals: Vec<Real>,
    strikes: Vec<Rate>,
    multiplier: Real,
    current_index: Size,
}

impl MarketModelPathwiseSwap {
    /// Pays `multiplier · (L − strike) · accrual` for each period: 1 for a payer swap, -1
    /// for a receiver one. `accruals` and `strikes` hold one entry per period, or a single
    /// one for all (C++ refuses a single strike).
    ///
    /// # Errors
    /// Returns an error on invalid rate times or if a vector has the wrong length.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        strikes: Vec<Rate>,
        multiplier: Real,
    ) -> Result<Self> {
        check_increasing_times(rate_times)?;
        ql_require!(
            rate_times.len() > 1,
            "Rate times must contain at least two values"
        );
        let n = rate_times.len() - 1;
        let one_per_rate = |values: Vec<Real>, what: &str| {
            let given = values.len();
            ql_require!(
                given == n || given == 1,
                "{given} {what} given, {n} or 1 needed"
            );
            Ok(if given == n {
                values
            } else {
                vec![values[0]; n]
            })
        };
        Ok(Self {
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                rate_times[..n].to_vec(),
            )?,
            accruals: one_per_rate(accruals, "accruals")?,
            strikes: one_per_rate(strikes, "strikes")?,
            multiplier,
            current_index: 0,
        })
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseSwap {
    fn suggested_numeraires(&self) -> Vec<Size> {
        (0..self.strikes.len()).collect()
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    /// All rate times; nothing is paid at the first.
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.evolution.rate_times().to_vec()
    }
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn already_deflated(&self) -> bool {
        false
    }
    fn reset(&mut self) {
        self.current_index = 0;
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let scale = self.accruals[k] * self.multiplier;
        let flow = &mut flows[0][0];
        flow.time_index = k + 1;
        flow.amount[1..].fill(0.0);
        flow.amount[0] = (cs.forward_rate(k) - self.strikes[k]) * scale;
        flow.amount[k + 1] = scale;
        number[0] = 1;
        self.current_index += 1;
        self.current_index == self.strikes.len()
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
        Box::new(self.clone())
    }
}

/// A [`MarketModelCashRebate`] as a pathwise product; its derivatives are zero
/// (`QuantLib::MarketModelPathwiseCashRebate`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseCashRebate(MarketModelCashRebate);

impl MarketModelPathwiseCashRebate {
    /// Pays what `rebate` does.
    pub const fn new(rebate: MarketModelCashRebate) -> Self {
        Self(rebate)
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseCashRebate {
    fn suggested_numeraires(&self) -> Vec<Size> {
        self.0.suggested_numeraires()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.0.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.0.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.0.number_of_products()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn already_deflated(&self) -> bool {
        false
    }
    fn reset(&mut self) {
        self.0.reset();
    }
    fn next_time_step(
        &mut self,
        _cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let step = self.0.advance();
        for (i, flow) in flows.iter_mut().enumerate().take(self.number_of_products()) {
            number[i] = 1;
            flow[0].time_index = step;
            flow[0].amount.fill(0.0);
            flow[0].amount[0] = self.0.amount(i, step);
        }
        true
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
        Box::new(self.clone())
    }
}

/// Prices a pathwise product as an ordinary one by dropping its derivatives
/// (`QuantLib::MultiProductPathwiseWrapper`).
#[derive(Debug, Clone)]
pub struct MultiProductPathwiseWrapper {
    inner: Box<dyn MarketModelPathwiseMultiProduct>,
    flows: Vec<Vec<PathwiseCashFlow>>,
}

impl MultiProductPathwiseWrapper {
    /// Wraps `inner`.
    pub fn new(inner: Box<dyn MarketModelPathwiseMultiProduct>) -> Self {
        let flow = PathwiseCashFlow {
            time_index: 0,
            amount: vec![0.0; 1 + inner.evolution().number_of_rates()],
        };
        let flows = vec![
            vec![flow; inner.max_number_of_cash_flows_per_product_per_step()];
            inner.number_of_products()
        ];
        Self { inner, flows }
    }
}

impl MarketModelMultiProduct for MultiProductPathwiseWrapper {
    fn suggested_numeraires(&self) -> Vec<Size> {
        self.inner.suggested_numeraires()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.inner.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.inner.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.inner.number_of_products()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        self.inner.max_number_of_cash_flows_per_product_per_step()
    }
    fn reset(&mut self) {
        self.inner.reset();
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let done = self.inner.next_time_step(cs, number, &mut self.flows);
        for ((out, inner), &count) in flows.iter_mut().zip(&self.flows).zip(number.iter()) {
            for (o, f) in out.iter_mut().zip(&inner[..count]) {
                *o = MarketModelCashFlow {
                    time_index: f.time_index,
                    amount: f.amount[0],
                };
            }
        }
        done
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
        Box::new(self.clone())
    }
}

/// Terms shared by the pathwise caplet strips: one caplet per rate, fixing at the
/// rate's start and paying at `payment_times[i]`.
#[derive(Debug, Clone)]
struct CapletStrip {
    evolution: EvolutionDescription,
    accruals: Vec<Real>,
    payment_times: Vec<Time>,
    strikes: Vec<Rate>,
    current_index: Size,
}

impl CapletStrip {
    fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strikes: Vec<Rate>,
    ) -> Result<Self> {
        check_increasing_times(rate_times)?;
        check_increasing_times(&payment_times)?;
        let n = accruals.len();
        ql_require!(
            rate_times.len() == n + 1,
            "rateTimes.size()<> numberOfRates+1"
        );
        ql_require!(
            payment_times.len() == n,
            "paymentTimes.size()<> numberOfRates"
        );
        ql_require!(strikes.len() == n, "strikes.size()<> numberOfRates");
        let evolution = EvolutionDescription::with_evolution_times(
            rate_times.to_vec(),
            rate_times[..n].to_vec(),
        )?;
        Ok(Self {
            evolution,
            accruals,
            payment_times,
            strikes,
            current_index: 0,
        })
    }

    fn n(&self) -> Size {
        self.accruals.len()
    }

    /// Writes this step's caplet flow when in the money: `amount[0]` is the payoff times
    /// `scale`, and its derivative in the fixing rate is the accrual times `scale`.
    /// Returns the index of the caplet that fixed and whether it paid.
    fn fix(
        &mut self,
        state: &dyn CurveState,
        scale: Real,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> (Size, bool) {
        let i = self.current_index;
        let flow = &mut cash_flows_generated[i][0];
        flow.time_index = i;
        flow.amount[0] = (state.forward_rate(i) - self.strikes[i]) * self.accruals[i] * scale;
        number_cash_flows_this_step.fill(0);
        let paid = flow.amount[0] > 0.0;
        if paid {
            number_cash_flows_this_step[i] = 1;
            flow.amount[1..].fill(0.0);
            flow.amount[i + 1] = self.accruals[i] * scale;
        }
        self.current_index += 1;
        (i, paid)
    }

    fn done(&self) -> bool {
        self.current_index == self.strikes.len()
    }
}

/// Implements the bookkeeping methods common to the caplet-strip products.
macro_rules! caplet_strip_common {
    ($deflated:expr, $first_numeraire:expr) => {
        fn suggested_numeraires(&self) -> Vec<Size> {
            ($first_numeraire..$first_numeraire + self.0.n()).collect()
        }
        fn evolution(&self) -> &EvolutionDescription {
            &self.0.evolution
        }
        fn possible_cash_flow_times(&self) -> Vec<Time> {
            self.0.payment_times.clone()
        }
        fn number_of_products(&self) -> Size {
            self.0.n()
        }
        fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
            1
        }
        fn already_deflated(&self) -> bool {
            $deflated
        }
        fn reset(&mut self) {
            self.0.current_index = 0;
        }
        fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
            Box::new(self.clone())
        }
    };
}

/// One pathwise caplet per rate, paid undeflated (`QuantLib::MarketModelPathwiseMultiCaplet`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseMultiCaplet(CapletStrip);

impl MarketModelPathwiseMultiCaplet {
    /// Creates the caplets with per-rate `strikes`.
    ///
    /// # Errors
    /// Returns an error if the times are not increasing or the sizes are inconsistent.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strikes: Vec<Rate>,
    ) -> Result<Self> {
        CapletStrip::new(rate_times, accruals, payment_times, strikes).map(Self)
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseMultiCaplet {
    caplet_strip_common!(false, 1);

    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        self.0.fix(
            current_state,
            1.0,
            number_cash_flows_this_step,
            cash_flows_generated,
        );
        self.0.done()
    }
}

/// One pathwise caplet per rate, paid already deflated by the discount bond to the
/// first rate time (`QuantLib::MarketModelPathwiseMultiDeflatedCaplet`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseMultiDeflatedCaplet(CapletStrip);

impl MarketModelPathwiseMultiDeflatedCaplet {
    /// Creates the caplets with per-rate `strikes`.
    ///
    /// # Errors
    /// Returns an error if the times are not increasing or the sizes are inconsistent.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strikes: Vec<Rate>,
    ) -> Result<Self> {
        CapletStrip::new(rate_times, accruals, payment_times, strikes).map(Self)
    }

    /// Creates the caplets all struck at `strike`.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_strike(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strike: Rate,
    ) -> Result<Self> {
        let strikes = vec![strike; accruals.len()];
        Self::new(rate_times, accruals, payment_times, strikes)
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseMultiDeflatedCaplet {
    caplet_strip_common!(true, 0);

    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let i = self.0.current_index;
        let deflator = current_state.discount_ratio(i + 1, 0);
        let (i, paid) = self.0.fix(
            current_state,
            deflator,
            number_cash_flows_this_step,
            cash_flows_generated,
        );
        if paid {
            // Derivative of the deflator P(t_0, t_{i+1}) in the earlier rates.
            let amount = &mut cash_flows_generated[i][0].amount;
            let value = amount[0];
            for r in 0..=i {
                amount[r + 1] -=
                    self.0.accruals[r] * current_state.discount_ratio(r + 1, r) * value;
            }
        }
        self.0.done()
    }
}

/// Caps made of consecutive deflated pathwise caplets, all at one strike
/// (`QuantLib::MarketModelPathwiseMultiDeflatedCap`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseMultiDeflatedCap {
    underlying: MarketModelPathwiseMultiDeflatedCaplet,
    starts_and_ends: Vec<(Size, Size)>,
    inner_sizes: Vec<Size>,
    inner_flows: Vec<Vec<PathwiseCashFlow>>,
}

impl MarketModelPathwiseMultiDeflatedCap {
    /// Creates one cap per `(start, end)` pair, covering caplets `start..end`.
    ///
    /// # Errors
    /// Returns an error if a cap is empty or runs past the last caplet, or the caplets
    /// are invalid.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strike: Rate,
        starts_and_ends: Vec<(Size, Size)>,
    ) -> Result<Self> {
        let n = accruals.len();
        for (j, &(start, end)) in starts_and_ends.iter().enumerate() {
            ql_require!(
                start < end,
                "a cap must start before it ends: {j} {start} {end}"
            );
            ql_require!(
                end <= n,
                "a cap must end when the underlying caplets: {j} {start} {end}"
            );
        }
        let underlying = MarketModelPathwiseMultiDeflatedCaplet::with_strike(
            rate_times,
            accruals,
            payment_times,
            strike,
        )?;
        let flow = PathwiseCashFlow {
            time_index: 0,
            amount: vec![0.0; n + 1],
        };
        let per_step = underlying.max_number_of_cash_flows_per_product_per_step();
        Ok(Self {
            underlying,
            starts_and_ends,
            inner_sizes: vec![0; n],
            inner_flows: vec![vec![flow; per_step]; n],
        })
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseMultiDeflatedCap {
    fn suggested_numeraires(&self) -> Vec<Size> {
        self.underlying.suggested_numeraires()
    }
    fn evolution(&self) -> &EvolutionDescription {
        self.underlying.evolution()
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.underlying.possible_cash_flow_times()
    }
    fn number_of_products(&self) -> Size {
        self.starts_and_ends.len()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        self.underlying
            .max_number_of_cash_flows_per_product_per_step()
    }
    fn already_deflated(&self) -> bool {
        self.underlying.already_deflated()
    }
    fn reset(&mut self) {
        self.underlying.reset();
    }

    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let done = self.underlying.next_time_step(
            current_state,
            &mut self.inner_sizes,
            &mut self.inner_flows,
        );
        number_cash_flows_this_step.fill(0);
        for (j, (&size, flows)) in self.inner_sizes.iter().zip(&self.inner_flows).enumerate() {
            for (k, &(start, end)) in self.starts_and_ends.iter().enumerate() {
                if (start..end).contains(&j) {
                    for flow in &flows[..size] {
                        cash_flows_generated[k][number_cash_flows_this_step[k]].clone_from(flow);
                        number_cash_flows_this_step[k] += 1;
                    }
                }
            }
        }
        done
    }

    fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
        Box::new(self.clone())
    }
}

/// Invariant message: bumped forwards keep the length of the curve state they came from.
const SAME_GRID: &str = "forwards come from a curve state on the same rate grid";

/// Terms shared by the pathwise coterminal swaptions: swaption `i` expires at rate time
/// `i` into the swap to the last rate time.
#[derive(Debug, Clone)]
struct CoterminalSwaptionStrip {
    evolution: EvolutionDescription,
    rate_times: Vec<Time>,
    strikes: Vec<Rate>,
    current_index: Size,
}

impl CoterminalSwaptionStrip {
    fn new(rate_times: &[Time], strikes: Vec<Rate>) -> Result<Self> {
        check_increasing_times(rate_times)?;
        let n = rate_times.len() - 1;
        ql_require!(strikes.len() == n, "strikes.size()<> numberOfRates");
        Ok(Self {
            evolution: EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                rate_times[..n].to_vec(),
            )?,
            rate_times: rate_times.to_vec(),
            strikes,
            current_index: 0,
        })
    }

    fn n(&self) -> Size {
        self.strikes.len()
    }

    /// Payoff of swaption `i` in units of the bond maturing at its expiry.
    fn payoff(&self, state: &dyn CurveState, i: Size) -> Real {
        (state.coterminal_swap_rate(i) - self.strikes[i]) * state.coterminal_swap_annuity(i, i)
    }

    /// Exercises the expiring swaption if in the money, filling its derivatives with
    /// `derivatives(state, index, amount)`; returns whether the strip is done.
    fn fix(
        &mut self,
        state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
        derivatives: impl FnOnce(&Self, &dyn CurveState, Size, &mut [Real]),
    ) -> bool {
        let i = self.current_index;
        let flow = &mut cash_flows_generated[i][0];
        flow.time_index = i;
        flow.amount[0] = self.payoff(state, i);
        number_cash_flows_this_step.fill(0);
        if flow.amount[0] > 0.0 {
            number_cash_flows_this_step[i] = 1;
            flow.amount[1..].fill(0.0);
            derivatives(self, state, i, &mut flow.amount);
        }
        self.current_index += 1;
        self.current_index == self.n()
    }
}

/// Implements the bookkeeping methods common to the coterminal swaption strips.
macro_rules! coterminal_swaption_common {
    () => {
        fn suggested_numeraires(&self) -> Vec<Size> {
            (0..self.strip.n()).collect()
        }
        fn evolution(&self) -> &EvolutionDescription {
            &self.strip.evolution
        }
        fn possible_cash_flow_times(&self) -> Vec<Time> {
            self.strip.rate_times.clone()
        }
        fn number_of_products(&self) -> Size {
            self.strip.n()
        }
        fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
            1
        }
        fn already_deflated(&self) -> bool {
            false
        }
        fn reset(&mut self) {
            self.strip.current_index = 0;
        }
        fn boxed_clone(&self) -> Box<dyn MarketModelPathwiseMultiProduct> {
            Box::new(self.clone())
        }
    };
}

/// Coterminal swaptions paying in units of the bond maturing at expiry, with analytic
/// rate derivatives (`QuantLib::MarketModelPathwiseCoterminalSwaptionsDeflated`).
///
/// As in QuantLib, [`MarketModelPathwiseMultiProduct::already_deflated`] is `false`.
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseCoterminalSwaptionsDeflated {
    strip: CoterminalSwaptionStrip,
}

impl MarketModelPathwiseCoterminalSwaptionsDeflated {
    /// Creates the swaptions struck at `strikes`.
    ///
    /// # Errors
    /// Returns an error if the times are not increasing or the sizes are inconsistent.
    pub fn new(rate_times: &[Time], strikes: Vec<Rate>) -> Result<Self> {
        CoterminalSwaptionStrip::new(rate_times, strikes).map(|strip| Self { strip })
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseCoterminalSwaptionsDeflated {
    coterminal_swaption_common!();

    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        self.strip.fix(
            current_state,
            number_cash_flows_this_step,
            cash_flows_generated,
            |strip, cs, i, amount| {
                let tau = |k: Size| strip.rate_times[k + 1] - strip.rate_times[k];
                for k in i..strip.n() {
                    let multiplier = -tau(k) * cs.discount_ratio(k + 1, k);
                    amount[k + 1] = tau(k) * cs.discount_ratio(k + 1, i)
                        + (k..strip.n())
                            .map(|l| {
                                (cs.forward_rate(l) - strip.strikes[i])
                                    * tau(l)
                                    * multiplier
                                    * cs.discount_ratio(l + 1, i)
                            })
                            .sum::<Real>();
                }
            },
        )
    }
}

/// [`MarketModelPathwiseCoterminalSwaptionsDeflated`] with central-difference rate
/// derivatives (`QuantLib::MarketModelPathwiseCoterminalSwaptionsNumericalDeflated`).
#[derive(Debug, Clone)]
pub struct MarketModelPathwiseCoterminalSwaptionsNumericalDeflated {
    strip: CoterminalSwaptionStrip,
    bump_size: Real,
    up: LmmCurveState,
    down: LmmCurveState,
}

impl MarketModelPathwiseCoterminalSwaptionsNumericalDeflated {
    /// Creates the swaptions struck at `strikes`, differentiating with `bump_size`.
    ///
    /// # Errors
    /// Returns an error if the times are not increasing or the sizes are inconsistent.
    pub fn new(rate_times: &[Time], strikes: Vec<Rate>, bump_size: Real) -> Result<Self> {
        Ok(Self {
            strip: CoterminalSwaptionStrip::new(rate_times, strikes)?,
            bump_size,
            up: LmmCurveState::new(rate_times.to_vec())?,
            down: LmmCurveState::new(rate_times.to_vec())?,
        })
    }
}

impl MarketModelPathwiseMultiProduct for MarketModelPathwiseCoterminalSwaptionsNumericalDeflated {
    coterminal_swaption_common!();

    fn next_time_step(
        &mut self,
        current_state: &dyn CurveState,
        number_cash_flows_this_step: &mut [Size],
        cash_flows_generated: &mut [Vec<PathwiseCashFlow>],
    ) -> bool {
        let (up, down, h) = (&mut self.up, &mut self.down, self.bump_size);
        self.strip.fix(
            current_state,
            number_cash_flows_this_step,
            cash_flows_generated,
            |strip, cs, i, amount| {
                let mut forwards = cs.forward_rates().to_vec();
                for k in i..strip.n() {
                    let base = forwards[k];
                    forwards[k] = base + h;
                    up.set_on_forward_rates(&forwards).expect(SAME_GRID);
                    forwards[k] = base - h;
                    down.set_on_forward_rates(&forwards).expect(SAME_GRID);
                    forwards[k] = base;
                    amount[k + 1] = (strip.payoff(up, i) - strip.payoff(down, i)) / (2.0 * h);
                }
            },
        )
    }
}
