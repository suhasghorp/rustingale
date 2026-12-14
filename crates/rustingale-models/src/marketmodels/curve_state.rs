//! Yield-curve state on the rate-time grid of a market-model simulation
//! (`ql/models/marketmodels/curvestate.{hpp,cpp}` and `curvestates/`).
//!
//! Unlike the C++ classes, which cache derived quantities lazily behind `mutable`
//! members, every Rust curve state derives forwards, coterminal swap rates and
//! annuities eagerly inside its `&mut self` setter. Readers are therefore plain `&self`
//! accessors with no interior mutability, and every state is `Send + Sync`.
//!
//! Index-taking accessors follow slice semantics: they panic on an out-of-range index
//! or when called before the state has been set, like `QL_REQUIRE` would throw.

use std::borrow::Cow;
use std::fmt;

use rustingale_core::{DiscountFactor, Rate, Real, Result, Size, Time, ql_require};

use super::utilities::check_increasing_times_and_calculate_taus;

/// Yield-curve state at the fixed rate times of a simulation (`QuantLib::CurveState`).
///
/// For `n` rates there are `n + 1` rate times, `n` forwards, `n + 1` discount bonds
/// and `n` coterminal swap rates:
///
/// ```text
///   |-----|-----|-----|-----|-----|      (n = 5)
///   t0    t1    t2    t3    t4    t5     rate times
///   f0    f1    f2    f3    f4           forward rates
///   d0    d1    d2    d3    d4    d5     discount bonds
///   sr0   sr1   sr2   sr3   sr4          coterminal swap rates
/// ```
pub trait CurveState: Send + Sync + fmt::Debug {
    /// Number of rates `n`.
    fn number_of_rates(&self) -> Size;
    /// The `n + 1` rate times.
    fn rate_times(&self) -> &[Time];
    /// The `n` accrual periods.
    fn rate_taus(&self) -> &[Time];
    /// Ratio `P(t_i) / P(t_j)` of discount bonds.
    fn discount_ratio(&self, i: Size, j: Size) -> Real;
    /// Forward rate `f_i`.
    fn forward_rate(&self, i: Size) -> Rate;
    /// Annuity of the coterminal swap starting at `t_i`, in units of bond `numeraire`.
    fn coterminal_swap_annuity(&self, numeraire: Size, i: Size) -> Real;
    /// Coterminal swap rate starting at `t_i`.
    fn coterminal_swap_rate(&self, i: Size) -> Rate;
    /// Annuity of the swap starting at `t_i` spanning `spanning_forwards` periods (capped
    /// at the last rate time), in units of bond `numeraire`.
    fn cm_swap_annuity(&self, numeraire: Size, i: Size, spanning_forwards: Size) -> Real;
    /// Rate of the swap starting at `t_i` spanning `spanning_forwards` periods.
    fn cm_swap_rate(&self, i: Size, spanning_forwards: Size) -> Rate;
    /// All forward rates (entries before the first valid index are stale).
    fn forward_rates(&self) -> &[Rate];
    /// All coterminal swap rates (entries before the first valid index are stale).
    fn coterminal_swap_rates(&self) -> &[Rate];
    /// All constant-maturity swap rates for `spanning_forwards`.
    fn cm_swap_rates(&self, spanning_forwards: Size) -> Cow<'_, [Rate]>;
    /// Boxed copy of this state (`CurveState::clone`).
    fn boxed_clone(&self) -> Box<dyn CurveState>;

    /// Par rate of the swap over `[t_begin, t_end]` (`CurveState::swapRate`).
    ///
    /// # Panics
    /// Panics if `end <= begin` or `end > n`.
    fn swap_rate(&self, begin: Size, end: Size) -> Rate {
        let n = self.number_of_rates();
        assert!(end > begin, "empty range specified");
        assert!(end <= n, "taus/end mismatch");
        let taus = self.rate_taus();
        let sum: Real = (begin..end)
            .map(|i| taus[i] * self.discount_ratio(i + 1, n))
            .sum();
        (self.discount_ratio(begin, n) - self.discount_ratio(end, n)) / sum
    }
}

impl Clone for Box<dyn CurveState> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

// ---------------------------------------------------------------------------------------
// Free conversion functions
// ---------------------------------------------------------------------------------------

/// Forward rates from discount ratios, from `first_valid_index` on
/// (`QuantLib::forwardsFromDiscountRatios`).
///
/// # Errors
/// Returns an error if `taus.len() != fwds.len()` or `ds.len() != fwds.len() + 1`.
pub fn forwards_from_discount_ratios(
    first_valid_index: Size,
    ds: &[DiscountFactor],
    taus: &[Time],
    fwds: &mut [Rate],
) -> Result<()> {
    ql_require!(taus.len() == fwds.len(), "taus.size()!=fwds.size()");
    ql_require!(ds.len() == fwds.len() + 1, "ds.size()!=fwds.size()+1");
    fill_forwards(first_valid_index, ds, taus, fwds);
    Ok(())
}

/// Coterminal swap rates and annuities from discount ratios
/// (`QuantLib::coterminalFromDiscountRatios`).
///
/// # Errors
/// Returns an error on inconsistent slice lengths.
pub fn coterminal_from_discount_ratios(
    first_valid_index: Size,
    ds: &[DiscountFactor],
    taus: &[Time],
    cot_swap_rates: &mut [Rate],
    cot_swap_annuities: &mut [Real],
) -> Result<()> {
    let n = cot_swap_rates.len();
    ql_require!(n > 0, "cotSwapRates must be non-empty");
    ql_require!(
        first_valid_index < n,
        "firstValidIndex ({first_valid_index}) out of range ({n})"
    );
    ql_require!(taus.len() == n, "taus.size()!=cotSwapRates.size()");
    ql_require!(
        cot_swap_annuities.len() == n,
        "cotSwapAnnuities.size()!=cotSwapRates.size()"
    );
    ql_require!(
        ds.len() == n + 1,
        "discountFactors.size()!=cotSwapRates.size()+1"
    );
    fill_coterminal(
        first_valid_index,
        ds,
        taus,
        cot_swap_rates,
        cot_swap_annuities,
    );
    Ok(())
}

/// Constant-maturity swap rates and annuities from discount ratios
/// (`QuantLib::constantMaturityFromDiscountRatios`).
///
/// # Errors
/// Returns an error on inconsistent slice lengths or `spanning_forwards == 0`.
pub fn constant_maturity_from_discount_ratios(
    spanning_forwards: Size,
    first_valid_index: Size,
    ds: &[DiscountFactor],
    taus: &[Time],
    cm_swap_rates: &mut [Rate],
    cm_swap_annuities: &mut [Real],
) -> Result<()> {
    let n = cm_swap_rates.len();
    ql_require!(n > 0, "constMatSwapRates must be non-empty");
    ql_require!(
        first_valid_index < n,
        "firstValidIndex ({first_valid_index}) out of range ({n})"
    );
    ql_require!(spanning_forwards > 0, "spanning forwards must be positive");
    ql_require!(taus.len() == n, "taus.size()!=nConstMatSwapRates");
    ql_require!(
        cm_swap_annuities.len() == n,
        "constMatSwapAnnuities.size()!=nConstMatSwapRates"
    );
    ql_require!(ds.len() == n + 1, "ds.size()!=nConstMatSwapRates+1");
    fill_constant_maturity(
        spanning_forwards,
        first_valid_index,
        ds,
        taus,
        cm_swap_rates,
        cm_swap_annuities,
    );
    Ok(())
}

fn fill_forwards(first: Size, ds: &[DiscountFactor], taus: &[Time], fwds: &mut [Rate]) {
    for i in first..fwds.len() {
        fwds[i] = (ds[i] - ds[i + 1]) / (ds[i + 1] * taus[i]);
    }
}

fn fill_coterminal(
    first: Size,
    ds: &[DiscountFactor],
    taus: &[Time],
    rates: &mut [Rate],
    annuities: &mut [Real],
) {
    let n = rates.len();
    annuities[n - 1] = taus[n - 1] * ds[n];
    rates[n - 1] = (ds[n - 1] - ds[n]) / annuities[n - 1];
    for i in (first + 1..n).rev() {
        annuities[i - 1] = annuities[i] + taus[i - 1] * ds[i];
        rates[i - 1] = (ds[i - 1] - ds[n]) / annuities[i - 1];
    }
}

fn fill_constant_maturity(
    spanning: Size,
    first: Size,
    ds: &[DiscountFactor],
    taus: &[Time],
    rates: &mut [Rate],
    annuities: &mut [Real],
) {
    let n = rates.len();
    let mut last = (first + spanning).min(n);
    annuities[first] = (first..last).map(|i| taus[i] * ds[i + 1]).sum();
    rates[first] = (ds[first] - ds[last]) / annuities[first];
    for i in first + 1..n {
        let new_last = (i + spanning).min(n);
        annuities[i] = annuities[i - 1] - taus[i - 1] * ds[i];
        if new_last != last {
            annuities[i] += taus[new_last - 1] * ds[new_last];
        }
        rates[i] = (ds[i] - ds[new_last]) / annuities[i];
        last = new_last;
    }
}

// ---------------------------------------------------------------------------------------
// Shared state
// ---------------------------------------------------------------------------------------

/// Data common to every curve state: discount ratios plus their eagerly derived
/// forwards and coterminal swaps.
#[derive(Debug, Clone)]
struct Core {
    rate_times: Vec<Time>,
    taus: Vec<Time>,
    /// First valid index; `== n` until the state is set.
    first: Size,
    disc_ratios: Vec<DiscountFactor>,
    forwards: Vec<Rate>,
    cot_rates: Vec<Rate>,
    cot_annuities: Vec<Real>,
}

impl Core {
    fn new(rate_times: Vec<Time>) -> Result<Self> {
        let taus = check_increasing_times_and_calculate_taus(&rate_times)?;
        let n = taus.len();
        Ok(Self {
            rate_times,
            first: n,
            disc_ratios: vec![1.0; n + 1],
            forwards: vec![0.0; n],
            cot_rates: vec![0.0; n],
            cot_annuities: vec![taus[n - 1]; n],
            taus,
        })
    }

    fn n(&self) -> Size {
        self.taus.len()
    }

    fn check_input(&self, len: Size, expected: Size, first_valid_index: Size) -> Result<()> {
        ql_require!(
            len == expected,
            "rates mismatch: {expected} required, {len} provided"
        );
        ql_require!(
            first_valid_index < self.n(),
            "first valid index must be less than {}: {first_valid_index} not allowed",
            self.n()
        );
        Ok(())
    }

    #[inline]
    fn check_index(&self, i: Size) {
        assert!(self.first < self.n(), "curve state not initialized yet");
        assert!(i >= self.first && i <= self.n(), "invalid index {i}");
    }

    fn discount_ratio(&self, i: Size, j: Size) -> Real {
        self.check_index(i.min(j));
        self.check_index(i.max(j));
        self.disc_ratios[i] / self.disc_ratios[j]
    }

    fn update_forwards(&mut self) {
        fill_forwards(
            self.first,
            &self.disc_ratios,
            &self.taus,
            &mut self.forwards,
        );
    }

    fn update_coterminal(&mut self) {
        fill_coterminal(
            self.first,
            &self.disc_ratios,
            &self.taus,
            &mut self.cot_rates,
            &mut self.cot_annuities,
        );
    }

    /// Rate and un-normalised annuity of the swap from `t_i` over `spanning` periods.
    fn cm_swap(&self, i: Size, spanning: Size) -> (Rate, Real) {
        let last = (i + spanning).min(self.n());
        let annuity: Real = (i..last)
            .map(|k| self.taus[k] * self.disc_ratios[k + 1])
            .sum();
        (
            (self.disc_ratios[i] - self.disc_ratios[last]) / annuity,
            annuity,
        )
    }

    fn cm_swap_rate(&self, i: Size, spanning: Size) -> Rate {
        self.check_index(i);
        self.cm_swap(i, spanning).0
    }

    fn cm_swap_annuity(&self, numeraire: Size, i: Size, spanning: Size) -> Real {
        self.check_index(numeraire);
        self.check_index(i);
        self.cm_swap(i, spanning).1 / self.disc_ratios[numeraire]
    }

    fn cm_swap_rates(&self, spanning: Size) -> Vec<Rate> {
        assert!(self.first < self.n(), "curve state not initialized yet");
        let n = self.n();
        let mut rates = vec![0.0; n];
        let mut annuities = vec![0.0; n];
        fill_constant_maturity(
            spanning,
            self.first,
            &self.disc_ratios,
            &self.taus,
            &mut rates,
            &mut annuities,
        );
        rates
    }
}

/// Implements the [`CurveState`] items that only read [`Core`].
macro_rules! delegate_core {
    () => {
        fn number_of_rates(&self) -> Size {
            self.core.n()
        }
        fn rate_times(&self) -> &[Time] {
            &self.core.rate_times
        }
        fn rate_taus(&self) -> &[Time] {
            &self.core.taus
        }
        fn discount_ratio(&self, i: Size, j: Size) -> Real {
            self.core.discount_ratio(i, j)
        }
        fn forward_rate(&self, i: Size) -> Rate {
            self.core.check_index(i);
            self.core.forwards[i]
        }
        fn coterminal_swap_annuity(&self, numeraire: Size, i: Size) -> Real {
            self.core.check_index(numeraire);
            self.core.check_index(i);
            self.core.cot_annuities[i] / self.core.disc_ratios[numeraire]
        }
        fn coterminal_swap_rate(&self, i: Size) -> Rate {
            self.core.check_index(i);
            self.core.cot_rates[i]
        }
        fn forward_rates(&self) -> &[Rate] {
            assert!(
                self.core.first < self.core.n(),
                "curve state not initialized yet"
            );
            &self.core.forwards
        }
        fn coterminal_swap_rates(&self) -> &[Rate] {
            assert!(
                self.core.first < self.core.n(),
                "curve state not initialized yet"
            );
            &self.core.cot_rates
        }
        fn boxed_clone(&self) -> Box<dyn CurveState> {
            Box::new(self.clone())
        }
    };
}

// ---------------------------------------------------------------------------------------
// LMM
// ---------------------------------------------------------------------------------------

/// Curve state set on forward rates or discount ratios (`QuantLib::LMMCurveState`).
#[derive(Debug, Clone)]
pub struct LmmCurveState {
    core: Core,
}

impl LmmCurveState {
    /// Creates an unset state on `rate_times`.
    ///
    /// # Errors
    /// Returns an error if fewer than two rate times are given or they are not strictly
    /// increasing and positive.
    pub fn new(rate_times: Vec<Time>) -> Result<Self> {
        Ok(Self {
            core: Core::new(rate_times)?,
        })
    }

    /// Sets the state from all forward rates (`setOnForwardRates(rates, 0)`).
    ///
    /// # Errors
    /// See [`Self::set_on_forward_rates_from`].
    pub fn set_on_forward_rates(&mut self, rates: &[Rate]) -> Result<()> {
        self.set_on_forward_rates_from(rates, 0)
    }

    /// Sets the state from forward rates valid from `first_valid_index` on.
    ///
    /// # Errors
    /// Returns an error if `rates.len() != n` or `first_valid_index >= n`.
    pub fn set_on_forward_rates_from(
        &mut self,
        rates: &[Rate],
        first_valid_index: Size,
    ) -> Result<()> {
        let c = &mut self.core;
        c.check_input(rates.len(), c.n(), first_valid_index)?;
        c.first = first_valid_index;
        c.forwards[c.first..].copy_from_slice(&rates[c.first..]);
        for i in c.first..c.n() {
            c.disc_ratios[i + 1] = c.disc_ratios[i] / (1.0 + c.forwards[i] * c.taus[i]);
        }
        c.update_coterminal();
        Ok(())
    }

    /// Sets the state from discount ratios valid from `first_valid_index` on.
    ///
    /// # Errors
    /// Returns an error if `disc_ratios.len() != n + 1` or `first_valid_index >= n`.
    pub fn set_on_discount_ratios(
        &mut self,
        disc_ratios: &[DiscountFactor],
        first_valid_index: Size,
    ) -> Result<()> {
        let c = &mut self.core;
        c.check_input(disc_ratios.len(), c.n() + 1, first_valid_index)?;
        c.first = first_valid_index;
        c.disc_ratios[c.first..].copy_from_slice(&disc_ratios[c.first..]);
        c.update_forwards();
        c.update_coterminal();
        Ok(())
    }
}

impl CurveState for LmmCurveState {
    delegate_core!();

    fn cm_swap_annuity(&self, numeraire: Size, i: Size, spanning_forwards: Size) -> Real {
        self.core.cm_swap_annuity(numeraire, i, spanning_forwards)
    }
    fn cm_swap_rate(&self, i: Size, spanning_forwards: Size) -> Rate {
        self.core.cm_swap_rate(i, spanning_forwards)
    }
    fn cm_swap_rates(&self, spanning_forwards: Size) -> Cow<'_, [Rate]> {
        Cow::Owned(self.core.cm_swap_rates(spanning_forwards))
    }
}

// ---------------------------------------------------------------------------------------
// Coterminal swap
// ---------------------------------------------------------------------------------------

/// Curve state set on coterminal swap rates (`QuantLib::CoterminalSwapCurveState`).
#[derive(Debug, Clone)]
pub struct CoterminalSwapCurveState {
    core: Core,
}

impl CoterminalSwapCurveState {
    /// Creates an unset state on `rate_times`.
    ///
    /// # Errors
    /// Returns an error if fewer than two rate times are given or they are not strictly
    /// increasing and positive.
    pub fn new(rate_times: Vec<Time>) -> Result<Self> {
        Ok(Self {
            core: Core::new(rate_times)?,
        })
    }

    /// Sets the state from all coterminal swap rates.
    ///
    /// # Errors
    /// See [`Self::set_on_coterminal_swap_rates_from`].
    pub fn set_on_coterminal_swap_rates(&mut self, rates: &[Rate]) -> Result<()> {
        self.set_on_coterminal_swap_rates_from(rates, 0)
    }

    /// Sets the state from coterminal swap rates valid from `first_valid_index` on.
    ///
    /// # Errors
    /// Returns an error if `rates.len() != n` or `first_valid_index >= n`.
    pub fn set_on_coterminal_swap_rates_from(
        &mut self,
        rates: &[Rate],
        first_valid_index: Size,
    ) -> Result<()> {
        let c = &mut self.core;
        let n = c.n();
        c.check_input(rates.len(), n, first_valid_index)?;
        let first = first_valid_index;
        c.first = first;
        c.cot_rates[first..].copy_from_slice(&rates[first..]);
        c.cot_annuities[n - 1] = c.taus[n - 1];
        for i in (first + 1..n).rev() {
            c.disc_ratios[i] = 1.0 + c.cot_rates[i] * c.cot_annuities[i];
            c.cot_annuities[i - 1] = c.cot_annuities[i] + c.taus[i - 1] * c.disc_ratios[i];
        }
        c.disc_ratios[first] = 1.0 + c.cot_rates[first] * c.cot_annuities[first];
        c.update_forwards();
        Ok(())
    }
}

impl CurveState for CoterminalSwapCurveState {
    delegate_core!();

    fn cm_swap_annuity(&self, numeraire: Size, i: Size, spanning_forwards: Size) -> Real {
        self.core.cm_swap_annuity(numeraire, i, spanning_forwards)
    }
    fn cm_swap_rate(&self, i: Size, spanning_forwards: Size) -> Rate {
        self.core.cm_swap_rate(i, spanning_forwards)
    }
    fn cm_swap_rates(&self, spanning_forwards: Size) -> Cow<'_, [Rate]> {
        Cow::Owned(self.core.cm_swap_rates(spanning_forwards))
    }
}

// ---------------------------------------------------------------------------------------
// Constant-maturity swap
// ---------------------------------------------------------------------------------------

/// Curve state set on constant-maturity swap rates of a fixed tenor
/// (`QuantLib::CMSwapCurveState`).
#[derive(Debug, Clone)]
pub struct CmSwapCurveState {
    core: Core,
    spanning_forwards: Size,
    cm_rates: Vec<Rate>,
    /// Annuities in units of the terminal bond (`disc_ratios[n] == 1`).
    cm_annuities: Vec<Real>,
}

impl CmSwapCurveState {
    /// Creates an unset state on `rate_times` for swaps spanning `spanning_forwards` periods.
    ///
    /// # Errors
    /// Returns an error on invalid rate times or `spanning_forwards == 0`.
    pub fn new(rate_times: Vec<Time>, spanning_forwards: Size) -> Result<Self> {
        ql_require!(spanning_forwards > 0, "spanning forwards must be positive");
        let core = Core::new(rate_times)?;
        let n = core.n();
        Ok(Self {
            cm_rates: vec![0.0; n],
            cm_annuities: vec![core.taus[n - 1]; n],
            core,
            spanning_forwards,
        })
    }

    /// Tenor (in periods) of the swaps this state is set on.
    pub fn spanning_forwards(&self) -> Size {
        self.spanning_forwards
    }

    /// Sets the state from all constant-maturity swap rates.
    ///
    /// # Errors
    /// See [`Self::set_on_cm_swap_rates_from`].
    pub fn set_on_cm_swap_rates(&mut self, rates: &[Rate]) -> Result<()> {
        self.set_on_cm_swap_rates_from(rates, 0)
    }

    /// Sets the state from constant-maturity swap rates valid from `first_valid_index` on.
    ///
    /// # Errors
    /// Returns an error if `rates.len() != n` or `first_valid_index >= n`.
    pub fn set_on_cm_swap_rates_from(
        &mut self,
        rates: &[Rate],
        first_valid_index: Size,
    ) -> Result<()> {
        let n = self.core.n();
        self.core.check_input(rates.len(), n, first_valid_index)?;
        let first = first_valid_index;
        let span = self.spanning_forwards;
        self.core.first = first;
        self.cm_rates[first..].copy_from_slice(&rates[first..]);

        let d = &mut self.core.disc_ratios;
        let taus = &self.core.taus;
        let ann = &mut self.cm_annuities;
        let mut old_annuity_end = n;
        for i in (first + 1..n).rev() {
            let end = (i + span).min(n);
            let annuity_end = (i + span - 1).min(n);
            d[i] = d[end] + self.cm_rates[i] * ann[i];
            ann[i - 1] = ann[i] + d[i] * taus[i - 1];
            if annuity_end < old_annuity_end {
                ann[i - 1] -= d[old_annuity_end] * taus[old_annuity_end - 1];
            }
            old_annuity_end = annuity_end;
        }
        let end = (first + span).min(n);
        d[first] = d[end] + self.cm_rates[first] * ann[first];

        self.core.update_forwards();
        self.core.update_coterminal();
        Ok(())
    }
}

impl CurveState for CmSwapCurveState {
    delegate_core!();

    fn cm_swap_annuity(&self, numeraire: Size, i: Size, spanning_forwards: Size) -> Real {
        if spanning_forwards == self.spanning_forwards {
            self.core.check_index(numeraire);
            self.core.check_index(i);
            self.cm_annuities[i] / self.core.disc_ratios[numeraire]
        } else {
            self.core.cm_swap_annuity(numeraire, i, spanning_forwards)
        }
    }
    fn cm_swap_rate(&self, i: Size, spanning_forwards: Size) -> Rate {
        if spanning_forwards == self.spanning_forwards {
            self.core.check_index(i);
            self.cm_rates[i]
        } else {
            self.core.cm_swap_rate(i, spanning_forwards)
        }
    }
    fn cm_swap_rates(&self, spanning_forwards: Size) -> Cow<'_, [Rate]> {
        if spanning_forwards == self.spanning_forwards {
            assert!(
                self.core.first < self.core.n(),
                "curve state not initialized yet"
            );
            Cow::Borrowed(&self.cm_rates)
        } else {
            Cow::Owned(self.core.cm_swap_rates(spanning_forwards))
        }
    }
}
