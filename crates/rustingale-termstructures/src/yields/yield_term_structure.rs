//! Yield term-structure traits and jump-date adjustment helper matching
//! `ql/termstructures/yieldtermstructure.{hpp,cpp}` and
//! `ql/termstructures/yield/zeroyieldstructure.{hpp,cpp}`.

use crate::termstructure::TermStructure;
use rustingale_core::{Compounding, DiscountFactor, Quote, Rate, Result, Time, ql_require};
use rustingale_time::{Date, DayCounter, Frequency, InterestRate, Month, Period};
use std::sync::Arc;

/// Finite-difference step used for instantaneous zero/forward rates at `t == 0` or `t1 == t2`.
const FINITE_DIFF_DT: Time = 0.0001;

/// Shared jump-date adjustment storage for yield term structures.
#[derive(Clone, Default)]
pub(crate) struct JumpData {
    jumps: Vec<Arc<dyn Quote>>,
    jump_dates: Vec<Date>,
    jump_times: Vec<Time>,
}

impl std::fmt::Debug for JumpData {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("JumpData")
            .field("n_jumps", &self.jumps.len())
            .field("jump_dates", &self.jump_dates)
            .field("jump_times", &self.jump_times)
            .finish()
    }
}

impl JumpData {
    /// Constructs `JumpData`, generating turn-of-year dates when `jump_dates` is empty
    /// and `jumps` is non-empty, matching `YieldTermStructure::setJumps`.
    pub(crate) fn new(
        jumps: Vec<Arc<dyn Quote>>,
        mut jump_dates: Vec<Date>,
        reference_date: Date,
        day_counter: &DayCounter,
    ) -> Result<Self> {
        let n_jumps = jumps.len();
        if jump_dates.is_empty() && n_jumps > 0 {
            let y = reference_date.year();
            jump_dates.reserve(n_jumps);
            for i in 0..n_jumps {
                jump_dates.push(Date::new(31, Month::December, y + i as i32)?);
            }
        } else {
            ql_require!(
                jump_dates.len() == n_jumps,
                "mismatch between number of jumps ({n_jumps}) and jump dates ({})",
                jump_dates.len()
            );
        }
        let jump_times = jump_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();
        Ok(Self {
            jumps,
            jump_dates,
            jump_times,
        })
    }

    #[inline]
    pub(crate) fn jump_dates(&self) -> &[Date] {
        &self.jump_dates
    }

    #[inline]
    pub(crate) fn jump_times(&self) -> &[Time] {
        &self.jump_times
    }

    /// Evaluates the multiplicative jump discount adjustment at time `t`.
    pub(crate) fn jump_effect(&self, t: Time) -> Result<DiscountFactor> {
        if self.jumps.is_empty() {
            return Ok(1.0);
        }
        let mut effect = 1.0;
        for (i, (&jt, q)) in self.jump_times.iter().zip(self.jumps.iter()).enumerate() {
            if jt > 0.0 && jt < t {
                let this_jump = q.value()?;
                ql_require!(
                    this_jump > 0.0,
                    "invalid jump #{} value: {this_jump}",
                    i + 1
                );
                effect *= this_jump;
            }
        }
        Ok(effect)
    }
}

/// Interest-rate term structure (`QuantLib::YieldTermStructure`).
pub trait YieldTermStructure: TermStructure {
    /// The dates between which the instantaneous forward rate is constant,
    /// for curves built that way (a flat forward: none; log-linear discount
    /// factors or flat forward rates: the pillars); `None` for other curves.
    /// C++'s `IsdaCdsEngine` finds them by downcasting to the curve types it
    /// accepts.
    fn flat_forward_nodes(&self) -> Option<Vec<Date>> {
        None
    }

    /// Calculates the unadjusted discount factor at year fraction `t`.
    ///
    /// Range checking has already been performed by [`Self::discount_time`];
    /// implementations should assume extrapolation is required when `t > max_time`.
    fn discount_impl(&self, t: Time) -> Result<DiscountFactor>;

    /// An owned copy of this curve as it stands, for rate helpers that
    /// forecast through an index and so need the curve behind an `Arc`
    /// while it is being bootstrapped (C++ links a handle to the curve
    /// itself instead). `None` (the default) when the curve cannot be
    /// copied; bootstrapped curves return their current nodes.
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        None
    }
    /// Returns jump dates configured on this curve (empty by default).
    fn jump_dates(&self) -> &[Date] {
        &[]
    }

    /// Returns jump times configured on this curve (empty by default).
    fn jump_times(&self) -> &[Time] {
        &[]
    }

    /// Returns the multiplicative jump factor at time `t` (`1.0` by default).
    fn jump_effect(&self, _t: Time) -> Result<DiscountFactor> {
        Ok(1.0)
    }

    /// Returns the discount factor for date `d`.
    fn discount(&self, d: Date, extrapolate: bool) -> Result<DiscountFactor> {
        self.discount_time(self.time_from_reference(d), extrapolate)
    }

    /// Returns the discount factor for year fraction `t` from reference date.
    fn discount_time(&self, t: Time, extrapolate: bool) -> Result<DiscountFactor> {
        self.check_range_time(t, extrapolate)?;
        let effect = self.jump_effect(t)?;
        Ok(effect * self.discount_impl(t)?)
    }

    /// Returns the implied zero-yield rate for date `d` under `result_dc`, `comp`, and `freq`.
    fn zero_rate(
        &self,
        d: Date,
        result_dc: &DayCounter,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        let t = self.time_from_reference(d);
        if t == 0.0 {
            let compound = 1.0 / self.discount_time(FINITE_DIFF_DT, extrapolate)?;
            return InterestRate::implied_rate(
                compound,
                result_dc.clone(),
                comp,
                freq,
                FINITE_DIFF_DT,
            );
        }
        let compound = 1.0 / self.discount_time(t, extrapolate)?;
        InterestRate::implied_rate_dates(
            compound,
            result_dc.clone(),
            comp,
            freq,
            self.reference_date(),
            d,
            None,
            None,
        )
    }

    /// Returns the implied zero-yield rate for year fraction `t` using the curve's own day counter.
    fn zero_rate_time(
        &self,
        t: Time,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        let t_eval = if t == 0.0 { FINITE_DIFF_DT } else { t };
        let compound = 1.0 / self.discount_time(t_eval, extrapolate)?;
        InterestRate::implied_rate(compound, self.day_counter().clone(), comp, freq, t_eval)
    }

    /// Returns the forward interest rate between `d1` and `d2` under `result_dc`, `comp`, and `freq`.
    ///
    /// If `d1 == d2`, returns the instantaneous forward rate approximated with `dt = 0.0001`.
    fn forward_rate(
        &self,
        d1: Date,
        d2: Date,
        result_dc: &DayCounter,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        if d1 == d2 {
            self.check_range(d1, extrapolate)?;
            let t1 = (self.time_from_reference(d1) - FINITE_DIFF_DT / 2.0).max(0.0);
            let t2 = t1 + FINITE_DIFF_DT;
            let compound = self.discount_time(t1, true)? / self.discount_time(t2, true)?;
            return InterestRate::implied_rate(
                compound,
                result_dc.clone(),
                comp,
                freq,
                FINITE_DIFF_DT,
            );
        }
        ql_require!(d1 < d2, "{d1} later than {d2}");
        let compound = self.discount(d1, extrapolate)? / self.discount(d2, extrapolate)?;
        InterestRate::implied_rate_dates(
            compound,
            result_dc.clone(),
            comp,
            freq,
            d1,
            d2,
            None,
            None,
        )
    }

    /// Returns the forward interest rate between `d` and `d + p` (unadjusted).
    fn forward_rate_period(
        &self,
        d: Date,
        p: Period,
        result_dc: &DayCounter,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        let d2 = d.checked_add_period(p)?;
        self.forward_rate(d, d2, result_dc, comp, freq, extrapolate)
    }

    /// Returns the forward interest rate between times `t1` and `t2` using the curve's day counter.
    ///
    /// If `t1 == t2`, returns the instantaneous forward rate approximated with `dt = 0.0001`.
    fn forward_rate_time(
        &self,
        t1: Time,
        t2: Time,
        comp: Compounding,
        freq: Frequency,
        extrapolate: bool,
    ) -> Result<InterestRate> {
        default_forward_rate_time(self, t1, t2, comp, freq, extrapolate)
    }
}

/// Shared default [`YieldTermStructure::forward_rate_time`] implementation.
#[expect(
    clippy::float_cmp,
    reason = "exact t1 == t2 guard matching QuantLib C++"
)]
pub(crate) fn default_forward_rate_time<T: YieldTermStructure + ?Sized>(
    curve: &T,
    t1: Time,
    t2: Time,
    comp: Compounding,
    freq: Frequency,
    extrapolate: bool,
) -> Result<InterestRate> {
    if t1 == t2 {
        curve.check_range_time(t1, extrapolate)?;
        let t1_adj = (t1 - FINITE_DIFF_DT / 2.0).max(0.0);
        let t2_adj = t1_adj + FINITE_DIFF_DT;
        let compound = curve.discount_time(t1_adj, true)? / curve.discount_time(t2_adj, true)?;
        InterestRate::implied_rate(
            compound,
            curve.day_counter().clone(),
            comp,
            freq,
            FINITE_DIFF_DT,
        )
    } else {
        ql_require!(t2 > t1, "t1 ({t1}) >= t2 ({t2})");
        let compound =
            curve.discount_time(t1, extrapolate)? / curve.discount_time(t2, extrapolate)?;
        InterestRate::implied_rate(compound, curve.day_counter().clone(), comp, freq, t2 - t1)
    }
}

/// Zero-yield adapter trait (`QuantLib::ZeroYieldStructure`).
///
/// Curves implementing `zero_yield_impl` (continuous annual compounding) automatically
/// obtain discount factors via `exp(-r * t)`.
pub trait ZeroYieldStructure: YieldTermStructure {
    /// Calculates the continuously compounded zero yield at time `t`.
    fn zero_yield_impl(&self, t: Time) -> Result<Rate>;
}

/// Shared discount-factor implementation for [`ZeroYieldStructure`] implementors.
#[inline]
pub(crate) fn zero_yield_discount_impl<T: ZeroYieldStructure + ?Sized>(
    curve: &T,
    t: Time,
) -> Result<DiscountFactor> {
    if t == 0.0 {
        return Ok(1.0);
    }
    let r = curve.zero_yield_impl(t)?;
    Ok((-r * t).exp())
}
