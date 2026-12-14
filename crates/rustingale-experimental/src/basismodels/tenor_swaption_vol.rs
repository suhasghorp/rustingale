//! Swaption volatilities for another index tenor
//! (`ql/experimental/basismodels/tenorswaptionvts.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Integer, Rate, Real, Result, Time, Volatility, ql_require};
use rustingale_engines::swap::DiscountingSwapEngine;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{PricingEngine, SwapType, VanillaSwap, VanillaSwapTerms};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::{
    SmileSection, SwaptionVolatilityStructure, TermStructure, VolatilityTermStructure,
    VolatilityType, YieldTermStructure, date_from_time,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
    TimeUnit,
};

use super::{SwapCashFlows, TenorSpreadCompounding};

/// The fixed leg of the swaps a volatility is quoted for.
#[derive(Debug, Clone)]
pub struct SwapFixedLegConvention {
    /// The period between payments.
    pub tenor: Period,
    /// The day counter of the coupons.
    pub day_counter: DayCounter,
}

/// Normal swaption volatilities for swaps on an index, from those for swaps
/// on an index of another tenor (`QuantLib::TenorSwaptionVTS`).
///
/// An affine terminal swap rate model gives the sensitivity of one swap rate
/// to the other.
///
/// Swap rates are forecast as of the base structure's reference date.
///
/// Deviations:
/// - When the two swaps have different fixed legs, C++ divides by the ratio
///   of the annuities after removing the difference between the rates rather
///   than before, so that an at-the-money strike is not mapped to the
///   at-the-money strike of the base swap.
/// - C++ truncates the swap length to whole years; here it is rounded to
///   whole months.
/// - The strike range of a smile section is that of the base section, mapped
///   as strikes are; C++ shifts it by the difference in rates.
#[derive(Clone)]
pub struct TenorSwaptionVolatility {
    base_vol: Arc<dyn SwaptionVolatilityStructure>,
    discount_curve: Arc<dyn YieldTermStructure>,
    base_index: Arc<IborIndex>,
    target_index: Arc<IborIndex>,
    base_fixed_leg: SwapFixedLegConvention,
    target_fixed_leg: SwapFixedLegConvention,
    extrapolate: bool,
}

impl std::fmt::Debug for TenorSwaptionVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenorSwaptionVolatility")
            .field("reference_date", &self.base_vol.reference_date())
            .field("base_index", &self.base_index.name())
            .field("target_index", &self.target_index.name())
            .field("base_fixed_leg", &self.base_fixed_leg)
            .field("target_fixed_leg", &self.target_fixed_leg)
            .finish_non_exhaustive()
    }
}

impl TenorSwaptionVolatility {
    /// The volatilities for swaps on `target_index`, given those for swaps
    /// on `base_index`.
    pub fn new(
        base_vol: Arc<dyn SwaptionVolatilityStructure>,
        discount_curve: Arc<dyn YieldTermStructure>,
        base_index: Arc<IborIndex>,
        target_index: Arc<IborIndex>,
        base_fixed_leg: SwapFixedLegConvention,
        target_fixed_leg: SwapFixedLegConvention,
    ) -> Self {
        Self {
            base_vol,
            discount_curve,
            base_index,
            target_index,
            base_fixed_leg,
            target_fixed_leg,
            extrapolate: false,
        }
    }

    /// A payer swap at a rate of 1 between the two dates.
    fn swap(
        &self,
        (start, end): (Date, Date),
        fixed_leg: &SwapFixedLegConvention,
        fixed_calendar: Calendar,
        index: &Arc<IborIndex>,
    ) -> Result<VanillaSwap> {
        let schedule = |tenor: Period, calendar: Calendar| {
            Schedule::new(
                start,
                end,
                tenor,
                calendar,
                BusinessDayConvention::ModifiedFollowing,
                BusinessDayConvention::Unadjusted,
                DateGenerationRule::Backward,
                false,
                None,
                None,
            )
        };
        VanillaSwap::new(VanillaSwapTerms {
            swap_type: SwapType::Payer,
            nominal: 1.0,
            fixed_schedule: schedule(fixed_leg.tenor, fixed_calendar)?,
            fixed_rate: 1.0,
            fixed_day_count: fixed_leg.day_counter.clone(),
            floating_schedule: schedule(index.tenor(), self.base_index.fixing_calendar())?,
            ibor_index: Arc::clone(index),
            spread: 0.0,
            floating_day_count: index.day_counter().clone(),
            payment_convention: None,
            use_indexed_coupons: None,
        })
    }

    /// The fair rate and the fixed-leg BPS of `swap`.
    fn rate_and_bps(&self, swap: &VanillaSwap) -> Result<(Rate, Real)> {
        let engine =
            DiscountingSwapEngine::new(Arc::clone(&self.discount_curve), self.reference_date());
        let results = engine.calculate(swap)?;
        Ok((swap.fair_rate(&results)?, results.leg_bps(0)?))
    }

    fn section(
        &self,
        exercise_date: Date,
        option_time: Time,
        swap_length: Time,
    ) -> Result<TenorSwaptionSection> {
        let calendar = self.base_index.fixing_calendar();
        let start = calendar.advance(
            exercise_date,
            self.base_index.fixing_days() as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let months = (swap_length * 12.0).round() as Integer;
        let end = calendar.advance(
            start,
            months,
            TimeUnit::Months,
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let period = (start, end);
        let base_swap = self.swap(
            period,
            &self.base_fixed_leg,
            calendar.clone(),
            &self.base_index,
        )?;
        // the target index against the base swap's fixed leg
        let mixed_swap = self.swap(period, &self.base_fixed_leg, calendar, &self.target_index)?;
        let target_swap = self.swap(
            period,
            &self.target_fixed_leg,
            self.target_index.fixing_calendar(),
            &self.target_index,
        )?;
        let (base_rate, _) = self.rate_and_bps(&base_swap)?;
        let (mixed_rate, mixed_bps) = self.rate_and_bps(&mixed_swap)?;
        let (target_rate, target_bps) = self.rate_and_bps(&target_swap)?;

        let base_flows = self.cash_flows(&base_swap)?;
        let mixed_flows = self.cash_flows(&mixed_swap)?;
        let slope = 1.0 + basis_sensitivity(&base_flows, &mixed_flows)?;
        ql_require!(
            slope > 0.0,
            "non-positive sensitivity ({slope}) of the target swap rate to the base one"
        );
        Ok(TenorSwaptionSection {
            exercise_time: option_time,
            base: self
                .base_vol
                .smile_section_time_length(option_time, swap_length, true)?,
            day_counter: self.day_counter().clone(),
            target_rate,
            intercept: mixed_rate - slope * base_rate,
            slope,
            annuity_ratio: mixed_bps / target_bps,
        })
    }

    fn cash_flows(&self, swap: &VanillaSwap) -> Result<SwapCashFlows> {
        SwapCashFlows::new(
            swap.fixed_vs_floating(),
            &*self.discount_curve,
            TenorSpreadCompounding::Continuous,
        )
    }
}

/// The sum of the weights, and that of the weights times the time left.
fn moments(weights: &[Real], times: &[Time], last: Time) -> (Real, Real) {
    weights
        .iter()
        .zip(times)
        .fold((0.0, 0.0), |(m0, m1), (w, t)| {
            (m0 + w, w.mul_add(last - t, m1))
        })
}

/// The change in the difference between the swap rates per unit change of
/// the base one (C++'s `lambda`), in the affine model whose discount factors
/// over the annuity are `a(T) S + b(T)` with `a(T) = u (T_N - T) + v`.
fn basis_sensitivity(base: &SwapCashFlows, target: &SwapCashFlows) -> Result<Real> {
    let last = |times: &[Time]| times.last().copied().unwrap_or(0.0);
    let last_fixed = last(base.fixed_times());
    let (tau, tau_time) = moments(base.annuity_weights(), base.fixed_times(), last_fixed);
    let float = base.float();
    let (w, w_time) = moments(float.weights(), float.times(), last(float.times()));
    let determinant = tau_time * w - w_time * tau;
    ql_require!(
        determinant != 0.0,
        "the terminal swap rate model has no solution"
    );
    let u = -tau / determinant;
    let v = tau_time / determinant;
    // the first and last flows are the notional
    let spread_sensitivity = |flows: &SwapCashFlows| -> Real {
        let (weights, times) = (flows.float().weights(), flows.float().times());
        let spreads = 1..weights.len().saturating_sub(1).max(1);
        let (m0, m1) = moments(
            weights.get(spreads.clone()).unwrap_or(&[]),
            times.get(spreads).unwrap_or(&[]),
            last_fixed,
        );
        u.mul_add(m1, v * m0)
    };
    Ok(spread_sensitivity(target) - spread_sensitivity(base))
}

impl Extrapolator for TenorSwaptionVolatility {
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

impl TermStructure for TenorSwaptionVolatility {
    fn day_counter(&self) -> &DayCounter {
        self.base_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_vol.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.base_vol.calendar()
    }
}

impl VolatilityTermStructure for TenorSwaptionVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.base_vol.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.base_vol.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.base_vol.max_strike()
    }
}

impl SwaptionVolatilityStructure for TenorSwaptionVolatility {
    fn max_swap_tenor(&self) -> Period {
        self.base_vol.max_swap_tenor()
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let date = date_from_time(self, option_time)?;
        Ok(Arc::new(self.section(date, option_time, swap_length)?))
    }

    fn smile_section_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        Ok(Arc::new(self.section(
            option_date,
            self.time_from_reference(option_date),
            self.swap_length(swap_tenor)?,
        )?))
    }

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_impl(option_time, swap_length)?
            .volatility(strike)
    }

    fn volatility_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_date_impl(option_date, swap_tenor)?
            .volatility(strike)
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }
}

/// The smile of a target swap rate
/// `annuity_ratio * (slope * base rate + intercept)`.
struct TenorSwaptionSection {
    exercise_time: Time,
    base: Arc<dyn SmileSection>,
    day_counter: DayCounter,
    target_rate: Rate,
    slope: Real,
    intercept: Rate,
    annuity_ratio: Real,
}

impl TenorSwaptionSection {
    fn target_strike(&self, base_strike: Rate) -> Rate {
        self.annuity_ratio * self.slope.mul_add(base_strike, self.intercept)
    }
}

impl SmileSection for TenorSwaptionSection {
    fn min_strike(&self) -> Rate {
        self.target_strike(self.base.min_strike())
    }

    fn max_strike(&self) -> Rate {
        self.target_strike(self.base.max_strike())
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.target_rate)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let base_strike = (strike / self.annuity_ratio - self.intercept) / self.slope;
        let base_vol = self
            .base
            .volatility_for_type(base_strike, VolatilityType::Normal, 0.0)?;
        Ok(self.annuity_ratio * self.slope * base_vol)
    }
}
