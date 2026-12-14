//! Multi-step market-model products evolving at every rate fixing
//! (`ql/models/marketmodels/products/multistep/`).

use std::ops::Range;
use std::sync::Arc;

use rustingale_core::{
    Payoff, Rate, Real, Result, Size, Spread, StrikedTypePayoff, Time, ql_require,
};
use rustingale_math::Matrix;

use super::curve_state::CurveState;
use super::evolution_description::EvolutionDescription;
use super::products::{MarketModelCashFlow, MarketModelMultiProduct, multi_step_evolution};
use super::utilities::check_increasing_times;

/// Numeraires suggested by every product evolving at each fixing: the bond maturing at the
/// end of the current period (`MultiProductMultiStep::suggestedNumeraires`).
fn multi_step_numeraires(evolution: &EvolutionDescription) -> Vec<Size> {
    (1..=evolution.number_of_rates()).collect()
}

/// Requires `values` to hold one entry per rate period.
fn require_len(values: &[Real], expected: Size, what: &str) -> Result<()> {
    ql_require!(
        values.len() == expected,
        "Incorrect number of {what} given, should be {expected} not {}",
        values.len()
    );
    Ok(())
}

/// Implements the [`MarketModelMultiProduct`] items that every multi-step product shares:
/// `evolution`, `suggested_numeraires`, `possible_cash_flow_times`, `reset` and
/// `boxed_clone`.
macro_rules! multi_step_common {
    () => {
        fn suggested_numeraires(&self) -> Vec<Size> {
            multi_step_numeraires(&self.evolution)
        }
        fn evolution(&self) -> &EvolutionDescription {
            &self.evolution
        }
        fn possible_cash_flow_times(&self) -> Vec<Time> {
            self.payment_times.clone()
        }
        fn reset(&mut self) {
            self.current_index = 0;
        }
        fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
            Box::new(self.clone())
        }
    };
}

/// Forward-rate agreements, each paid at the end of its period
/// (`QuantLib::MultiStepForwards`).
#[derive(Debug, Clone)]
pub struct MultiStepForwards {
    evolution: EvolutionDescription,
    accruals: Vec<Real>,
    payment_times: Vec<Time>,
    strikes: Vec<Rate>,
    current_index: Size,
}

impl MultiStepForwards {
    /// Creates one forward per strike.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        strikes: Vec<Rate>,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            accruals,
            payment_times,
            strikes,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepForwards {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.strikes.len()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let i = self.current_index;
        flows[i][0] = MarketModelCashFlow {
            time_index: i,
            amount: (cs.forward_rate(i) - self.strikes[i]) * self.accruals[i],
        };
        number.fill(0);
        number[i] = 1;
        self.current_index += 1;
        self.current_index == self.strikes.len()
    }
}

/// Caplets/floorlets, each fixed at the start and paid at the end of its period
/// (`QuantLib::MultiStepOptionlets`).
#[derive(Debug, Clone)]
pub struct MultiStepOptionlets {
    evolution: EvolutionDescription,
    accruals: Vec<Real>,
    payment_times: Vec<Time>,
    payoffs: Vec<Arc<dyn Payoff>>,
    current_index: Size,
}

impl MultiStepOptionlets {
    /// Creates one optionlet per payoff.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        payoffs: Vec<Arc<dyn Payoff>>,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            accruals,
            payment_times,
            payoffs,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepOptionlets {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.payoffs.len()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let i = self.current_index;
        flows[i][0] = MarketModelCashFlow {
            time_index: i,
            amount: self.payoffs[i].value(cs.forward_rate(i)) * self.accruals[i],
        };
        number.fill(0);
        number[i] = 1;
        self.current_index += 1;
        self.current_index == self.payoffs.len()
    }
}

/// Which swaps of a strip are alive when period `k` fixes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum SwapStrip {
    /// Swap `i` covers periods `0..=i`, so periods `k..` pay into swaps `k..`.
    Coinitial,
    /// Swap `i` covers periods `i..`, so period `k` pays into swaps `0..=k`.
    Coterminal,
}

impl SwapStrip {
    /// The swaps, out of `swaps`, to which period `k` pays.
    pub(super) fn alive(self, k: Size, swaps: Size) -> Range<Size> {
        match self {
            Self::Coinitial => k..swaps,
            Self::Coterminal => 0..k + 1,
        }
    }
}

/// Payer swaps (receive floating, pay `fixed_rate`), one per rate period, all starting
/// together ([`Self::coinitial`], `QuantLib::MultiStepCoinitialSwaps`) or all ending
/// together ([`Self::coterminal`], `QuantLib::MultiStepCoterminalSwaps`).
#[derive(Debug, Clone)]
#[doc(alias = "MultiStepCoinitialSwaps", alias = "MultiStepCoterminalSwaps")]
pub struct MultiStepSwapStrip {
    strip: SwapStrip,
    evolution: EvolutionDescription,
    fixed_accruals: Vec<Real>,
    floating_accruals: Vec<Real>,
    payment_times: Vec<Time>,
    fixed_rate: Rate,
    last_index: Size,
    current_index: Size,
}

impl MultiStepSwapStrip {
    fn new(
        strip: SwapStrip,
        rate_times: &[Time],
        fixed_accruals: Vec<Real>,
        floating_accruals: Vec<Real>,
        payment_times: Vec<Time>,
        fixed_rate: Rate,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        Ok(Self {
            strip,
            evolution: multi_step_evolution(rate_times)?,
            fixed_accruals,
            floating_accruals,
            payment_times,
            fixed_rate,
            last_index: rate_times.len() - 1,
            current_index: 0,
        })
    }

    /// Coinitial swaps (`QuantLib::MultiStepCoinitialSwaps`).
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn coinitial(
        rate_times: &[Time],
        fixed_accruals: Vec<Real>,
        floating_accruals: Vec<Real>,
        payment_times: Vec<Time>,
        fixed_rate: Rate,
    ) -> Result<Self> {
        Self::new(
            SwapStrip::Coinitial,
            rate_times,
            fixed_accruals,
            floating_accruals,
            payment_times,
            fixed_rate,
        )
    }

    /// Coterminal swaps (`QuantLib::MultiStepCoterminalSwaps`).
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn coterminal(
        rate_times: &[Time],
        fixed_accruals: Vec<Real>,
        floating_accruals: Vec<Real>,
        payment_times: Vec<Time>,
        fixed_rate: Rate,
    ) -> Result<Self> {
        Self::new(
            SwapStrip::Coterminal,
            rate_times,
            fixed_accruals,
            floating_accruals,
            payment_times,
            fixed_rate,
        )
    }
}

impl MarketModelMultiProduct for MultiStepSwapStrip {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.last_index
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        2
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let fixed = -self.fixed_rate * self.fixed_accruals[k];
        let floating = cs.forward_rate(k) * self.floating_accruals[k];
        number.fill(0);
        for i in self.strip.alive(k, self.last_index) {
            flows[i][0] = MarketModelCashFlow {
                time_index: k,
                amount: fixed,
            };
            flows[i][1] = MarketModelCashFlow {
                time_index: k,
                amount: floating,
            };
            number[i] = 2;
        }
        self.current_index += 1;
        self.current_index == self.last_index
    }
}

/// Swaptions into the coterminal swaps, each exercised when its swap starts and valued
/// by its annuity (`QuantLib::MultiStepCoterminalSwaptions`).
#[derive(Debug, Clone)]
pub struct MultiStepCoterminalSwaptions {
    evolution: EvolutionDescription,
    payment_times: Vec<Time>,
    payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
    last_index: Size,
    current_index: Size,
}

impl MultiStepCoterminalSwaptions {
    /// Creates one swaption per period.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn new(
        rate_times: &[Time],
        payment_times: Vec<Time>,
        payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            payment_times,
            payoffs,
            last_index: rate_times.len() - 1,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepCoterminalSwaptions {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.last_index
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let i = self.current_index;
        let swap_rate = cs.coterminal_swap_rate(i);
        let annuity = cs.coterminal_swap_annuity(i, i);
        flows[i][0] = MarketModelCashFlow {
            time_index: i,
            amount: self.payoffs[i].value(swap_rate) * annuity,
        };
        number.fill(0);
        number[i] = 1;
        self.current_index += 1;
        self.current_index == self.last_index
    }
}

/// Coterminal payer swaps: swap `i` pays fixed and receives floating from period `i`
/// to the end of the curve (`QuantLib::MultiStepCoterminalSwaps`).
///
/// At each fixing every swap that has started exchanges the period's fixed and
/// floating coupons, both paid at the period's payment time.
#[derive(Debug, Clone)]
pub struct MultiStepCoterminalSwaps {
    evolution: EvolutionDescription,
    fixed_accruals: Vec<Real>,
    floating_accruals: Vec<Real>,
    payment_times: Vec<Time>,
    fixed_rate: Rate,
    last_index: Size,
    current_index: Size,
}

impl MultiStepCoterminalSwaps {
    /// Creates one swap per period.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times, or if the accruals or payment
    /// times do not hold one entry per period.
    pub fn new(
        rate_times: &[Time],
        fixed_accruals: Vec<Real>,
        floating_accruals: Vec<Real>,
        payment_times: Vec<Time>,
        fixed_rate: Rate,
    ) -> Result<Self> {
        let evolution = multi_step_evolution(rate_times)?;
        check_increasing_times(&payment_times)?;
        let periods = evolution.number_of_rates();
        require_len(&fixed_accruals, periods, "fixed accruals")?;
        require_len(&floating_accruals, periods, "floating accruals")?;
        require_len(&payment_times, periods, "payment times")?;
        Ok(Self {
            evolution,
            fixed_accruals,
            floating_accruals,
            payment_times,
            fixed_rate,
            last_index: periods,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepCoterminalSwaps {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.last_index
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        2
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let i = self.current_index;
        let fixed = MarketModelCashFlow {
            time_index: i,
            amount: -self.fixed_rate * self.fixed_accruals[i],
        };
        let floating = MarketModelCashFlow {
            time_index: i,
            amount: cs.forward_rate(i) * self.floating_accruals[i],
        };
        number.fill(0);
        for (swap_flows, n) in flows.iter_mut().zip(number.iter_mut()).take(i + 1) {
            swap_flows[0] = fixed;
            swap_flows[1] = floating;
            *n = 2;
        }
        self.current_index += 1;
        self.current_index == self.last_index
    }
}

/// A single fixed-for-floating swap over all periods (`QuantLib::MultiStepSwap`).
#[derive(Debug, Clone)]
pub struct MultiStepSwap {
    evolution: EvolutionDescription,
    fixed_accruals: Vec<Real>,
    floating_accruals: Vec<Real>,
    payment_times: Vec<Time>,
    fixed_rate: Rate,
    multiplier: Real,
    last_index: Size,
    current_index: Size,
}

impl MultiStepSwap {
    /// Creates the swap; `payer` pays fixed.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times.
    pub fn new(
        rate_times: &[Time],
        fixed_accruals: Vec<Real>,
        floating_accruals: Vec<Real>,
        payment_times: Vec<Time>,
        fixed_rate: Rate,
        payer: bool,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            fixed_accruals,
            floating_accruals,
            payment_times,
            fixed_rate,
            multiplier: if payer { 1.0 } else { -1.0 },
            last_index: rate_times.len() - 1,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepSwap {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        2
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let k = self.current_index;
        flows[0][0] = MarketModelCashFlow {
            time_index: k,
            amount: -self.multiplier * self.fixed_rate * self.fixed_accruals[k],
        };
        flows[0][1] = MarketModelCashFlow {
            time_index: k,
            amount: self.multiplier * cs.forward_rate(k) * self.floating_accruals[k],
        };
        number[0] = 2;
        self.current_index += 1;
        self.current_index == self.last_index
    }
}

/// Products paying nothing, finishing after `done_index` steps; used as a placeholder
/// (`QuantLib::MultiStepNothing`).
#[derive(Debug, Clone)]
pub struct MultiStepNothing {
    evolution: EvolutionDescription,
    number_of_products: Size,
    done_index: Size,
    payment_times: Vec<Time>,
    current_index: Size,
}

impl MultiStepNothing {
    /// Creates `number_of_products` empty products on `evolution`'s rate times, finished
    /// after `done_index` steps (or one step, if that is zero, C++'s default).
    ///
    /// For the underlying of a [`CallSpecifiedMultiProduct`](super::CallSpecifiedMultiProduct),
    /// `done_index` must be the number of steps: there is nothing to call once the
    /// underlying is finished.
    ///
    /// # Errors
    /// Returns an error if the rate times are invalid.
    pub fn new(
        evolution: &EvolutionDescription,
        number_of_products: Size,
        done_index: Size,
    ) -> Result<Self> {
        Ok(Self {
            evolution: multi_step_evolution(evolution.rate_times())?,
            number_of_products,
            done_index,
            payment_times: Vec::new(),
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepNothing {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.number_of_products
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        0
    }
    fn next_time_step(
        &mut self,
        _cs: &dyn CurveState,
        number: &mut [Size],
        _flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        number.fill(0);
        self.current_index += 1;
        self.current_index >= self.done_index
    }
}

/// Terms of an inverse floater: per period, receive
/// `max(strike − multiplier·L, 0)·fixed_accrual` and pay `(L + spread)·floating_accrual`.
#[derive(Debug, Clone, PartialEq)]
pub struct InverseFloaterTerms {
    /// Accruals of the inverse-floating leg.
    pub fixed_accruals: Vec<Real>,
    /// Accruals of the floating leg.
    pub floating_accruals: Vec<Real>,
    /// Strikes of the inverse-floating coupons.
    pub fixed_strikes: Vec<Real>,
    /// Multipliers of the rate in the inverse-floating coupons.
    pub fixed_multipliers: Vec<Real>,
    /// Spreads over the rate on the floating leg.
    pub floating_spreads: Vec<Real>,
    /// Payment time of each period.
    pub payment_times: Vec<Time>,
    /// `true` to pay the inverse-floating leg and receive floating.
    pub payer: bool,
}

impl InverseFloaterTerms {
    /// Checks every vector has one entry per period of `rate_times`.
    pub(super) fn validate(&self, rate_times: &[Time]) -> Result<()> {
        check_increasing_times(&self.payment_times)?;
        ql_require!(
            rate_times.len() > 1,
            "Rate times must contain at least two values"
        );
        let n = rate_times.len() - 1;
        require_len(&self.fixed_accruals, n, "fixedAccruals")?;
        require_len(&self.floating_accruals, n, "floatingAccruals")?;
        require_len(&self.fixed_strikes, n, "fixedStrikes")?;
        require_len(&self.fixed_multipliers, n, "fixedMultipliers")?;
        require_len(&self.floating_spreads, n, "floatingSpreads")?;
        require_len(&self.payment_times, n, "paymentTimes")
    }

    /// Sign applied to (inverse-floating − floating) coupons.
    pub(super) fn sign(&self) -> Real {
        if self.payer { -1.0 } else { 1.0 }
    }

    /// Inverse-floating and floating coupons of period `k` given its rate.
    pub(super) fn coupons(&self, k: Size, libor: Rate) -> (Real, Real) {
        let inverse = (self.fixed_strikes[k] - self.fixed_multipliers[k] * libor).max(0.0)
            * self.fixed_accruals[k];
        let floating = (libor + self.floating_spreads[k]) * self.floating_accruals[k];
        (inverse, floating)
    }
}

/// Inverse floater swap (`QuantLib::MultiStepInverseFloater`).
#[derive(Debug, Clone)]
pub struct MultiStepInverseFloater {
    evolution: EvolutionDescription,
    terms: InverseFloaterTerms,
    payment_times: Vec<Time>,
    last_index: Size,
    current_index: Size,
}

impl MultiStepInverseFloater {
    /// Creates the inverse floater.
    ///
    /// # Errors
    /// Returns an error on invalid times or if a term vector has the wrong length.
    pub fn new(rate_times: &[Time], terms: InverseFloaterTerms) -> Result<Self> {
        terms.validate(rate_times)?;
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            payment_times: terms.payment_times.clone(),
            terms,
            last_index: rate_times.len() - 1,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepInverseFloater {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let (inverse, floating) = self.terms.coupons(k, cs.forward_rate(k));
        flows[0][0] = MarketModelCashFlow {
            time_index: k,
            amount: self.terms.sign() * (inverse - floating),
        };
        number[0] = 1;
        self.current_index += 1;
        self.current_index == self.last_index
    }
}

/// Caplets and coterminal swaptions on longer periods, each spanning `period` of the
/// underlying rates starting at `offset` (`QuantLib::MultiStepPeriodCapletSwaptions`).
///
/// Products `0..k` are the caplets and `k..2k` the swaptions, `k` being the number of
/// long periods.
#[derive(Debug, Clone)]
pub struct MultiStepPeriodCapletSwaptions {
    evolution: EvolutionDescription,
    payment_times: Vec<Time>,
    forward_payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
    swap_payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
    period: Size,
    offset: Size,
    number_big_fras: Size,
    current_index: Size,
    product_index: Size,
}

impl MultiStepPeriodCapletSwaptions {
    /// Creates the bundle.
    ///
    /// # Errors
    /// Returns an error on invalid times, unless `offset < period` and at least one long
    /// period fits, or if a payment-time or payoff vector does not have one entry per long
    /// period.
    pub fn new(
        rate_times: &[Time],
        forward_option_payment_times: &[Time],
        swaption_payment_times: &[Time],
        forward_payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
        swap_payoffs: Vec<Arc<dyn StrikedTypePayoff>>,
        period: Size,
        offset: Size,
    ) -> Result<Self> {
        ql_require!(
            rate_times.len() >= 2,
            "we need at least two rate times in MultiStepPeriodCapletSwaptions "
        );
        check_increasing_times(forward_option_payment_times)?;
        check_increasing_times(swaption_payment_times)?;
        ql_require!(
            offset < period,
            "the offset must be less then the period in MultiStepPeriodCapletSwaptions "
        );
        let number_big_fras = (rate_times.len() - 1 - offset) / period;
        ql_require!(
            number_big_fras > 0,
            "we must have at least one FRA after the periodizing in  MultiStepPeriodCapletSwaptions "
        );
        for (len, what) in [
            (
                forward_option_payment_times.len(),
                "payment time for each forward option",
            ),
            (forward_payoffs.len(), "payoff  for each forward option"),
            (
                swaption_payment_times.len(),
                "payment time for each swaption",
            ),
            (swap_payoffs.len(), "payoff  for each swaption"),
        ] {
            ql_require!(
                len == number_big_fras,
                "we must have precisely one {what} in MultiStepPeriodCapletSwaptions "
            );
        }
        Ok(Self {
            evolution: multi_step_evolution(rate_times)?,
            payment_times: [forward_option_payment_times, swaption_payment_times].concat(),
            forward_payoffs,
            swap_payoffs,
            period,
            offset,
            number_big_fras,
            current_index: 0,
            product_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepPeriodCapletSwaptions {
    fn suggested_numeraires(&self) -> Vec<Size> {
        multi_step_numeraires(&self.evolution)
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn possible_cash_flow_times(&self) -> Vec<Time> {
        self.payment_times.clone()
    }
    fn number_of_products(&self) -> Size {
        2 * self.number_big_fras
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn reset(&mut self) {
        self.current_index = 0;
        self.product_index = 0;
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        number.fill(0);
        let c = self.current_index;
        if c >= self.offset && (c - self.offset) % self.period == 0 {
            let p = self.product_index;
            let k = self.number_big_fras;
            let times = self.evolution.rate_times();
            let at = |i: Size| c + i * self.period;

            let df = cs.discount_ratio(at(1), c);
            let tau = times[at(1)] - times[c];
            let forward = (1.0 / df - 1.0) / tau;
            let caplet = self.forward_payoffs[p].value(forward) * tau * df;
            if caplet > 0.0 {
                number[p] = 1;
                flows[p][0] = MarketModelCashFlow {
                    time_index: p,
                    amount: caplet,
                };
            }

            let periods = k - p;
            let pn = cs.discount_ratio(at(periods), c);
            let annuity: Real = (0..periods)
                .map(|i| (times[at(i + 1)] - times[at(i)]) * cs.discount_ratio(at(i + 1), c))
                .sum();
            let swap_rate = (1.0 - pn) / annuity;
            let swaption = self.swap_payoffs[p].value(swap_rate) * annuity;
            if swaption > 0.0 {
                number[p + k] = 1;
                flows[p + k][0] = MarketModelCashFlow {
                    time_index: p + k,
                    amount: swaption,
                };
            }
            self.product_index += 1;
        }
        self.current_index += 1;
        self.product_index >= self.number_big_fras
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelMultiProduct> {
        Box::new(self.clone())
    }
}

/// Terms of a [`MultiStepRatchet`], whose coupon rate is
/// `max(floor_gearing · previous coupon + floor_spread, fixing_gearing · L + fixing_spread)`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RatchetTerms {
    /// Multiplier of the previous coupon rate in the floor.
    pub floor_gearing: Real,
    /// Multiplier of the fixing.
    pub fixing_gearing: Real,
    /// Spread over the previous coupon rate in the floor.
    pub floor_spread: Spread,
    /// Spread over the fixing.
    pub fixing_spread: Spread,
    /// Takes the place of the previous coupon rate in the first period.
    pub initial_floor: Rate,
    /// `true` for coupons received, `false` for coupons paid.
    pub payer: bool,
}

/// Floating coupons floored by the coupon before them
/// (`QuantLib::MultiStepRatchet`, a "full ratchet").
#[derive(Debug, Clone)]
pub struct MultiStepRatchet {
    evolution: EvolutionDescription,
    accruals: Vec<Real>,
    payment_times: Vec<Time>,
    terms: RatchetTerms,
    floor: Rate,
    current_index: Size,
}

impl MultiStepRatchet {
    /// Creates the coupons, one per period.
    ///
    /// # Errors
    /// Returns an error on invalid rate or payment times, or if the accruals or payment
    /// times do not hold one entry per period.
    pub fn new(
        rate_times: &[Time],
        accruals: Vec<Real>,
        payment_times: Vec<Time>,
        terms: RatchetTerms,
    ) -> Result<Self> {
        let evolution = multi_step_evolution(rate_times)?;
        check_increasing_times(&payment_times)?;
        require_len(&accruals, evolution.number_of_rates(), "accruals")?;
        require_len(&payment_times, evolution.number_of_rates(), "payment times")?;
        Ok(Self {
            evolution,
            accruals,
            payment_times,
            floor: terms.initial_floor,
            terms,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepRatchet {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let t = &self.terms;
        let previous = if k == 0 { t.initial_floor } else { self.floor };
        let coupon = (t.floor_gearing * previous + t.floor_spread)
            .max(t.fixing_gearing * cs.forward_rate(k) + t.fixing_spread);
        let sign = if t.payer { 1.0 } else { -1.0 };
        flows[0][0] = MarketModelCashFlow {
            time_index: k,
            amount: sign * self.accruals[k] * coupon,
        };
        number[0] = 1;
        self.floor = coupon;
        self.current_index += 1;
        self.current_index == self.accruals.len()
    }
}

/// Terms of a [`MultiStepTarn`]; each vector has one entry per period.
#[derive(Debug, Clone, PartialEq)]
pub struct TarnTerms {
    /// Accruals of the structured coupons.
    pub accruals: Vec<Real>,
    /// Accruals of the floating leg.
    pub floating_accruals: Vec<Real>,
    /// Payment times of the structured coupons.
    pub payment_times: Vec<Time>,
    /// Payment times of the floating leg.
    pub floating_payment_times: Vec<Time>,
    /// Sum of the structured coupons at which the swap ends.
    pub total_coupon: Real,
    /// Strikes of the structured coupons.
    pub strikes: Vec<Real>,
    /// Multipliers of the rate in the structured coupons.
    pub multipliers: Vec<Real>,
    /// Spreads over the rate on the floating leg.
    pub floating_spreads: Vec<Spread>,
}

/// Target-accrual redemption note swap (`QuantLib::MultiStepTarn`): pays inverse-floating
/// coupons `max(strike − multiplier·L, 0)` and receives floating ones, until the former
/// add up to a total. The last coupon, whenever it comes, makes up that total exactly.
///
/// C++ pays the floating leg at the times of the other one, whatever its own
/// payment times.
#[derive(Debug, Clone)]
pub struct MultiStepTarn {
    evolution: EvolutionDescription,
    terms: TarnTerms,
    /// Times of the structured coupons, followed by those of the floating leg.
    payment_times: Vec<Time>,
    coupon_paid: Real,
    current_index: Size,
}

impl MultiStepTarn {
    /// Creates the swap.
    ///
    /// # Errors
    /// Returns an error on invalid rate times or if a term vector has the wrong length.
    pub fn new(rate_times: &[Time], terms: TarnTerms) -> Result<Self> {
        let evolution = multi_step_evolution(rate_times)?;
        let n = evolution.number_of_rates();
        require_len(&terms.accruals, n, "accruals")?;
        require_len(&terms.floating_accruals, n, "floating accruals")?;
        require_len(&terms.payment_times, n, "payment times")?;
        require_len(&terms.floating_payment_times, n, "floating payment times")?;
        require_len(&terms.strikes, n, "strikes")?;
        require_len(&terms.multipliers, n, "multipliers")?;
        require_len(&terms.floating_spreads, n, "floating spreads")?;
        let payment_times = [
            terms.payment_times.as_slice(),
            terms.floating_payment_times.as_slice(),
        ]
        .concat();
        Ok(Self {
            evolution,
            terms,
            payment_times,
            coupon_paid: 0.0,
            current_index: 0,
        })
    }
}

impl MarketModelMultiProduct for MultiStepTarn {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        1
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        2
    }
    fn next_time_step(
        &mut self,
        cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let k = self.current_index;
        let t = &self.terms;
        let periods = t.accruals.len();
        let paid_before = if k == 0 { 0.0 } else { self.coupon_paid };
        let libor = cs.forward_rate(k);
        let full_coupon = (t.strikes[k] - t.multipliers[k] * libor).max(0.0) * t.accruals[k];
        self.coupon_paid = paid_before + full_coupon;
        self.current_index += 1;
        let done = self.coupon_paid >= t.total_coupon || self.current_index == periods;
        let coupon = if done {
            t.total_coupon - paid_before
        } else {
            full_coupon
        };
        flows[0][0] = MarketModelCashFlow {
            time_index: periods + k,
            amount: (libor + t.floating_spreads[k]) * t.floating_accruals[k],
        };
        flows[0][1] = MarketModelCashFlow {
            time_index: k,
            amount: -coupon,
        };
        number[0] = 2;
        done
    }
}

/// Cash paid on the first step it is asked for (`QuantLib::MarketModelCashRebate`): the
/// rebate of a [`CallSpecifiedMultiProduct`](super::CallSpecifiedMultiProduct), whose
/// amount depends on the product and on when it is called.
#[derive(Debug, Clone)]
pub struct MarketModelCashRebate {
    evolution: EvolutionDescription,
    payment_times: Vec<Time>,
    amounts: Matrix,
    current_index: Size,
}

impl MarketModelCashRebate {
    /// Pays `amounts[(product, step)]` at `payment_times[step]` when called at the given
    /// step of `evolution`.
    ///
    /// # Errors
    /// Returns an error if the payment times are not increasing, or if there isn't one
    /// and a column of `amounts` for each evolution time.
    pub fn new(
        evolution: EvolutionDescription,
        payment_times: Vec<Time>,
        amounts: Matrix,
    ) -> Result<Self> {
        check_increasing_times(&payment_times)?;
        ql_require!(
            amounts.columns() == payment_times.len(),
            "the number of columns in the matrix must equal the number of payment times"
        );
        ql_require!(
            evolution.number_of_steps() == payment_times.len(),
            "the number of evolution times must equal the number of payment times"
        );
        Ok(Self {
            evolution,
            payment_times,
            amounts,
            current_index: 0,
        })
    }

    /// No cash for any of `number_of_products` products, whichever of `exercise_times`
    /// they are called at.
    ///
    /// # Errors
    /// Returns an error on invalid rate or exercise times.
    pub fn nothing(
        rate_times: &[Time],
        exercise_times: Vec<Time>,
        number_of_products: Size,
    ) -> Result<Self> {
        let amounts = Matrix::zeros(number_of_products, exercise_times.len());
        Self::new(
            EvolutionDescription::with_evolution_times(
                rate_times.to_vec(),
                exercise_times.clone(),
            )?,
            exercise_times,
            amounts,
        )
    }

    /// Moves to the next step, returning the index of this one.
    pub(super) fn advance(&mut self) -> Size {
        self.current_index += 1;
        self.current_index - 1
    }

    /// Cash paid by product `i` at `step`.
    pub(super) fn amount(&self, i: Size, step: Size) -> Real {
        self.amounts[(i, step)]
    }
}

impl MarketModelMultiProduct for MarketModelCashRebate {
    multi_step_common!();
    fn number_of_products(&self) -> Size {
        self.amounts.rows()
    }
    fn max_number_of_cash_flows_per_product_per_step(&self) -> Size {
        1
    }
    fn next_time_step(
        &mut self,
        _cs: &dyn CurveState,
        number: &mut [Size],
        flows: &mut [Vec<MarketModelCashFlow>],
    ) -> bool {
        let step = self.advance();
        for (i, flow) in flows.iter_mut().enumerate().take(self.amounts.rows()) {
            number[i] = 1;
            flow[0] = MarketModelCashFlow {
                time_index: step,
                amount: self.amount(i, step),
            };
        }
        true
    }
}
