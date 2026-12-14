//! Dutch DNB regulatory Ultimate Forward Rate (UFR) term structure matching
//! `ql/termstructures/yield/ultimateforwardtermstructure.hpp`.

use crate::termstructure::TermStructure;
use crate::yields::yield_term_structure::{
    YieldTermStructure, ZeroYieldStructure, zero_yield_discount_impl,
};
use rustingale_core::{
    Compounding, DiscountFactor, Integer, Natural, Quote, Rate, Real, Result, Rounding, Time,
    ql_require,
};
use rustingale_math::interpolations::Extrapolator;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate, Period};
use std::sync::Arc;

/// Ultimate Forward Rate (UFR) regulatory yield term structure
/// (`QuantLib::UltimateForwardTermStructure`).
///
/// Matches the underlying curve up to the first smoothing point $T_c$, and
/// extrapolates forward rates beyond $T_c$ towards `ultimate_forward_rate`
/// from `last_liquid_forward_rate` with Smith-Wilson/DNB decay factor `alpha`.
#[derive(Clone)]
pub struct UltimateForwardTermStructure {
    original: Arc<dyn YieldTermStructure>,
    llfr: Arc<dyn Quote>,
    ufr: Arc<dyn Quote>,
    fsp: Period,
    alpha: Real,
    rounding_digits: Option<Integer>,
    compounding: Compounding,
    frequency: Frequency,
    extrapolate: bool,
}

impl std::fmt::Debug for UltimateForwardTermStructure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("UltimateForwardTermStructure")
            .field("fsp", &self.fsp)
            .field("alpha", &self.alpha)
            .field("rounding_digits", &self.rounding_digits)
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl UltimateForwardTermStructure {
    /// Creates an `UltimateForwardTermStructure` with default rounding (`None`) and
    /// annual compounded rounding convention (`Compounded`, `Annual`).
    pub fn new(
        original: Arc<dyn YieldTermStructure>,
        last_liquid_forward_rate: Arc<dyn Quote>,
        ultimate_forward_rate: Arc<dyn Quote>,
        first_smoothing_point: Period,
        alpha: Real,
    ) -> Result<Self> {
        Self::with_rounding(
            original,
            last_liquid_forward_rate,
            ultimate_forward_rate,
            first_smoothing_point,
            alpha,
            None,
            Compounding::Compounded,
            Frequency::Annual,
        )
    }

    /// Creates an `UltimateForwardTermStructure` with optional output rate rounding.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_rounding(
        original: Arc<dyn YieldTermStructure>,
        last_liquid_forward_rate: Arc<dyn Quote>,
        ultimate_forward_rate: Arc<dyn Quote>,
        first_smoothing_point: Period,
        alpha: Real,
        rounding_digits: Option<Integer>,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Result<Self> {
        ql_require!(
            first_smoothing_point.length() > 0,
            "first smoothing point must be a period with positive length"
        );
        Ok(Self {
            original,
            llfr: last_liquid_forward_rate,
            ufr: ultimate_forward_rate,
            fsp: first_smoothing_point,
            alpha,
            rounding_digits,
            compounding,
            frequency,
            extrapolate: false,
        })
    }

    /// Returns a reference to the underlying curve.
    #[inline]
    pub fn original_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.original
    }

    fn apply_rounding(&self, r: Rate, t: Time) -> Result<Rate> {
        let Some(digits) = self.rounding_digits else {
            return Ok(r);
        };
        let dc = self.day_counter();
        let equiv = if self.compounding == Compounding::Continuous {
            r
        } else {
            InterestRate::new(
                r,
                dc.clone(),
                Compounding::Continuous,
                Frequency::NoFrequency,
            )?
            .equivalent_rate(self.compounding, self.frequency, t)?
            .rate()
        };
        let rounded = Rounding::closest(digits).round(equiv);
        if self.compounding == Compounding::Continuous {
            Ok(rounded)
        } else {
            Ok(
                InterestRate::new(rounded, dc.clone(), self.compounding, self.frequency)?
                    .equivalent_rate(Compounding::Continuous, Frequency::NoFrequency, t)?
                    .rate(),
            )
        }
    }
}

impl Extrapolator for UltimateForwardTermStructure {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for UltimateForwardTermStructure {
    fn day_counter(&self) -> &DayCounter {
        self.original.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.original.reference_date()
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.original.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.original.settlement_days()
    }
}

impl ZeroYieldStructure for UltimateForwardTermStructure {
    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let cut_off_date = self.reference_date().checked_add_period(self.fsp)?;
        let cut_off_time = self.original.time_from_reference(cut_off_date);
        let delta_t = t - cut_off_time;

        if delta_t > 0.0 {
            let base_rate = self
                .original
                .zero_rate_time(
                    cut_off_time,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    false,
                )?
                .rate();
            let beta = (1.0 - (-self.alpha * delta_t).exp()) / (self.alpha * delta_t);
            let ufr_val = self.ufr.value()?;
            let llfr_val = self.llfr.value()?;
            let extrap_forward = ufr_val + (llfr_val - ufr_val) * beta;
            self.apply_rounding((cut_off_time * base_rate + delta_t * extrap_forward) / t, t)
        } else {
            let base_zero = self
                .original
                .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, false)?
                .rate();
            self.apply_rounding(base_zero, t)
        }
    }
}

impl YieldTermStructure for UltimateForwardTermStructure {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        zero_yield_discount_impl(self, t)
    }
}
