//! Interest-rate swaps (`ql/instruments/swap.hpp`, `fixedvsfloatingswap.hpp`,
//! `vanillaswap.hpp`).
//!
//! A [`Swap`] is a set of legs, each paid or received. [`VanillaSwap`] is the
//! fixed-vs-Ibor swap; its fixed side and the fair-rate and fair-spread
//! results live in [`FixedVsFloatingSwap`], which other fixed-vs-floating
//! swaps (overnight-indexed) share.

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, FixedRateLeg, IborLeg, Leg};
use rustingale_core::{
    Compounding, DiscountFactor, Integer, QlError, Rate, Real, Result, Size, Spread, ql_require,
};
use rustingale_indexes::IborIndex;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Schedule};

use crate::instrument::{Instrument, InstrumentResults};

const BASIS_POINT: Real = 1.0e-4;

/// Whether a swap pays or receives its fixed leg (C++ `Swap::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SwapType {
    /// Receives the fixed leg.
    Receiver,
    /// Pays the fixed leg.
    Payer,
}

impl SwapType {
    /// `-1` on a paid leg, `+1` on a received one, for the fixed leg.
    const fn fixed_sign(self) -> Real {
        match self {
            Self::Payer => -1.0,
            Self::Receiver => 1.0,
        }
    }
}

impl std::fmt::Display for SwapType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Payer => "Payer",
            Self::Receiver => "Receiver",
        })
    }
}

/// A set of cash-flow legs, each paid or received (`QuantLib::Swap`).
#[derive(Clone)]
pub struct Swap {
    legs: Vec<Leg>,
    /// `-1` for a paid leg, `+1` for a received one.
    payer: Vec<Real>,
}

impl std::fmt::Debug for Swap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Swap")
            .field("legs", &self.legs.iter().map(Vec::len).collect::<Vec<_>>())
            .field("payer", &self.payer)
            .finish()
    }
}

impl Swap {
    /// Swap paying `first_leg` and receiving `second_leg`.
    pub fn new(first_leg: Leg, second_leg: Leg) -> Self {
        Self {
            legs: vec![first_leg, second_leg],
            payer: vec![-1.0, 1.0],
        }
    }

    /// Swap with any number of legs; `payer[i]` says whether leg `i` is paid.
    ///
    /// # Errors
    /// Returns an error if `legs` and `payer` differ in length.
    pub fn from_legs(legs: Vec<Leg>, payer: &[bool]) -> Result<Self> {
        ql_require!(
            payer.len() == legs.len(),
            "size mismatch between payer ({}) and legs ({})",
            payer.len(),
            legs.len()
        );
        Ok(Self {
            legs,
            payer: payer.iter().map(|&p| if p { -1.0 } else { 1.0 }).collect(),
        })
    }

    /// The number of legs.
    pub fn number_of_legs(&self) -> Size {
        self.legs.len()
    }

    /// The legs.
    pub fn legs(&self) -> &[Leg] {
        &self.legs
    }

    /// Leg `i`.
    ///
    /// # Errors
    /// Returns an error if there is no leg `i`.
    pub fn leg(&self, i: Size) -> Result<&Leg> {
        self.legs
            .get(i)
            .ok_or_else(|| QlError::InvalidArgument(format!("leg #{i} doesn't exist!")))
    }

    /// The sign each leg's value is taken with: `-1` if paid, `+1` if received.
    pub fn payer_signs(&self) -> &[Real] {
        &self.payer
    }

    /// Whether leg `i` is paid.
    ///
    /// # Errors
    /// Returns an error if there is no leg `i`.
    pub fn payer(&self, i: Size) -> Result<bool> {
        self.leg(i)?;
        Ok(self.payer[i] < 0.0)
    }

    /// The earliest start date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn start_date(&self) -> Result<Date> {
        self.legs
            .iter()
            .filter_map(|leg| CashFlows::start_date(leg))
            .min()
            .ok_or_else(|| QlError::InvalidArgument("no legs given".into()))
    }

    /// The latest maturity date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn maturity_date(&self) -> Result<Date> {
        self.legs
            .iter()
            .filter_map(|leg| CashFlows::maturity_date(leg))
            .max()
            .ok_or_else(|| QlError::InvalidArgument("no legs given".into()))
    }
}

impl AsRef<Self> for Swap {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Instrument for Swap {
    /// Expired once every cash flow has occurred; a flow paid on
    /// `evaluation_date` counts as occurred (C++ without
    /// `includeReferenceDateEvents`).
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .legs
            .iter()
            .flatten()
            .all(|cf| cf.has_occurred(evaluation_date, Some(false), None)))
    }
}

/// Results of a swap engine (`QuantLib::Swap::results`).
///
/// Leg values and BPS are signed: a paid leg's are negative.
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SwapResults {
    /// Net present value, the sum of the leg values.
    pub value: Real,
    /// The date values are discounted to.
    pub valuation_date: Option<Date>,
    /// Discount factor to the valuation date.
    pub npv_date_discount: Option<DiscountFactor>,
    /// Value of each leg.
    pub leg_npv: Vec<Real>,
    /// Value of one basis point on each leg's coupons.
    pub leg_bps: Vec<Real>,
    /// Discount factor to each leg's start, if not before the curve's
    /// reference date.
    pub start_discounts: Vec<Option<DiscountFactor>>,
    /// Discount factor to each leg's maturity, if not before the curve's
    /// reference date.
    pub end_discounts: Vec<Option<DiscountFactor>>,
}

impl SwapResults {
    /// The results of an expired swap with `legs` legs: all zero
    /// (C++ `Swap::setupExpired`).
    pub fn expired(legs: Size) -> Self {
        Self {
            leg_npv: vec![0.0; legs],
            leg_bps: vec![0.0; legs],
            start_discounts: vec![Some(0.0); legs],
            end_discounts: vec![Some(0.0); legs],
            npv_date_discount: Some(0.0),
            ..Self::default()
        }
    }

    /// The value of leg `i`.
    ///
    /// # Errors
    /// Returns an error if there is no leg `i`.
    pub fn leg_npv(&self, i: Size) -> Result<Real> {
        self.leg_npv
            .get(i)
            .copied()
            .ok_or_else(|| QlError::InvalidArgument(format!("leg #{i} doesn't exist!")))
    }

    /// The BPS of leg `i`.
    ///
    /// # Errors
    /// Returns an error if there is no leg `i`.
    pub fn leg_bps(&self, i: Size) -> Result<Real> {
        self.leg_bps
            .get(i)
            .copied()
            .ok_or_else(|| QlError::InvalidArgument(format!("leg #{i} doesn't exist!")))
    }
}

impl InstrumentResults for SwapResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// The fixed leg of a fixed-vs-floating swap, and the parts of the floating
/// leg's terms the swap records (the arguments of C++ `FixedVsFloatingSwap`'s
/// constructor).
#[derive(Debug, Clone)]
pub struct FixedVsFloatingTerms {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// Fixed-leg notionals, one per coupon (the last one repeats).
    pub fixed_nominals: Vec<Real>,
    /// Fixed-leg schedule.
    pub fixed_schedule: Schedule,
    /// Fixed rate.
    pub fixed_rate: Rate,
    /// Fixed-leg day counter.
    pub fixed_day_count: DayCounter,
    /// Floating-leg notionals.
    pub floating_nominals: Vec<Real>,
    /// Floating-leg schedule.
    pub floating_schedule: Schedule,
    /// Floating-leg spread.
    pub spread: Spread,
    /// Floating-leg day counter.
    pub floating_day_count: DayCounter,
    /// Payment convention; `None` takes the floating schedule's.
    pub payment_convention: Option<BusinessDayConvention>,
    /// Payment lag in business days.
    pub payment_lag: Integer,
    /// Payment calendar; `None` takes each schedule's calendar.
    pub payment_calendar: Option<Calendar>,
}

/// A swap exchanging a fixed leg for a floating one
/// (`QuantLib::FixedVsFloatingSwap`).
///
/// Leg 0 is the fixed leg, leg 1 the floating one.
#[derive(Debug, Clone)]
pub struct FixedVsFloatingSwap {
    swap: Swap,
    terms: FixedVsFloatingTerms,
    payment_convention: BusinessDayConvention,
}

impl FixedVsFloatingSwap {
    /// Swap with the fixed leg built from `terms` and the given
    /// `floating_leg`, built by the caller from the same terms.
    ///
    /// # Errors
    /// Returns an error if the fixed leg cannot be built.
    pub fn new(terms: FixedVsFloatingTerms, floating_leg: Leg) -> Result<Self> {
        let payment_convention = terms
            .payment_convention
            .unwrap_or_else(|| terms.floating_schedule.business_day_convention());
        let fixed_leg = FixedRateLeg::new(terms.fixed_schedule.clone())
            .with_notionals(terms.fixed_nominals.clone())
            .with_coupon_rate(
                terms.fixed_rate,
                terms.fixed_day_count.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(payment_convention)
            .with_payment_lag(terms.payment_lag)
            .with_payment_calendar(
                terms
                    .payment_calendar
                    .clone()
                    .unwrap_or_else(|| terms.fixed_schedule.calendar().clone()),
            )
            .build()?;
        let sign = terms.swap_type.fixed_sign();
        Ok(Self {
            swap: Swap {
                legs: vec![fixed_leg, floating_leg],
                payer: vec![sign, -sign],
            },
            terms,
            payment_convention,
        })
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// Payer or receiver.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The notional, if the same and constant on both legs.
    ///
    /// # Errors
    /// Returns "nominal is not constant" otherwise.
    pub fn nominal(&self) -> Result<Real> {
        let fixed = &self.terms.fixed_nominals;
        let front = fixed.first().copied();
        ql_require!(
            *fixed == self.terms.floating_nominals && fixed.iter().all(|&n| Some(n) == front),
            "nominal is not constant"
        );
        front.ok_or_else(|| QlError::InvalidArgument("no nominal given".into()))
    }

    /// The notionals, if the same on both legs.
    ///
    /// # Errors
    /// Returns "different nominals on fixed and floating leg" otherwise.
    pub fn nominals(&self) -> Result<&[Real]> {
        ql_require!(
            self.terms.fixed_nominals == self.terms.floating_nominals,
            "different nominals on fixed and floating leg"
        );
        Ok(&self.terms.fixed_nominals)
    }

    /// The fixed-leg notionals.
    pub fn fixed_nominals(&self) -> &[Real] {
        &self.terms.fixed_nominals
    }

    /// The floating-leg notionals.
    pub fn floating_nominals(&self) -> &[Real] {
        &self.terms.floating_nominals
    }

    /// The fixed-leg schedule.
    pub const fn fixed_schedule(&self) -> &Schedule {
        &self.terms.fixed_schedule
    }

    /// The fixed rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.terms.fixed_rate
    }

    /// The fixed-leg day counter.
    pub const fn fixed_day_count(&self) -> &DayCounter {
        &self.terms.fixed_day_count
    }

    /// The floating-leg schedule.
    pub const fn floating_schedule(&self) -> &Schedule {
        &self.terms.floating_schedule
    }

    /// The floating-leg spread.
    pub const fn spread(&self) -> Spread {
        self.terms.spread
    }

    /// The floating-leg day counter.
    pub const fn floating_day_count(&self) -> &DayCounter {
        &self.terms.floating_day_count
    }

    /// The payment convention.
    pub const fn payment_convention(&self) -> BusinessDayConvention {
        self.payment_convention
    }

    /// The payment calendar, if one was given; otherwise each leg pays on
    /// its schedule's calendar.
    pub const fn payment_calendar(&self) -> Option<&Calendar> {
        self.terms.payment_calendar.as_ref()
    }

    /// Payment lag in business days.
    pub const fn payment_lag(&self) -> Integer {
        self.terms.payment_lag
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs[0]
    }

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        &self.swap.legs[1]
    }

    /// The earliest start date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn start_date(&self) -> Result<Date> {
        self.swap.start_date()
    }

    /// The latest maturity date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn maturity_date(&self) -> Result<Date> {
        self.swap.maturity_date()
    }

    /// The fixed rate making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the fixed leg's BPS vanishes, as
    /// for an expired swap or a zero notional.
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        let bps = results.leg_bps(0)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.fixed_rate - results.value / (bps / BASIS_POINT))
    }

    /// The floating spread making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the floating leg's BPS vanishes.
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        let bps = results.leg_bps(1)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.spread - results.value / (bps / BASIS_POINT))
    }
}

impl AsRef<Swap> for FixedVsFloatingSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for FixedVsFloatingSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}

/// The terms of a [`VanillaSwap`] (the arguments of C++
/// `VanillaSwap`'s constructor).
#[derive(Debug, Clone)]
pub struct VanillaSwapTerms {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// Notional of both legs.
    pub nominal: Real,
    /// Fixed-leg schedule.
    pub fixed_schedule: Schedule,
    /// Fixed rate.
    pub fixed_rate: Rate,
    /// Fixed-leg day counter.
    pub fixed_day_count: DayCounter,
    /// Floating-leg schedule.
    pub floating_schedule: Schedule,
    /// The Ibor index of the floating leg.
    pub ibor_index: Arc<IborIndex>,
    /// Floating-leg spread.
    pub spread: Spread,
    /// Floating-leg day counter.
    pub floating_day_count: DayCounter,
    /// Payment convention; `None` takes the floating schedule's.
    pub payment_convention: Option<BusinessDayConvention>,
    /// Whether the floating coupons are indexed (fixing over the index tenor)
    /// rather than at par; `None` takes the global default.
    pub use_indexed_coupons: Option<bool>,
}

/// A plain fixed-vs-Ibor swap (`QuantLib::VanillaSwap`).
#[derive(Debug, Clone)]
pub struct VanillaSwap {
    base: FixedVsFloatingSwap,
    ibor_index: Arc<IborIndex>,
    use_indexed_coupons: Option<bool>,
}

impl VanillaSwap {
    /// Swap with the given terms.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn new(terms: VanillaSwapTerms) -> Result<Self> {
        let payment_convention = terms
            .payment_convention
            .unwrap_or_else(|| terms.floating_schedule.business_day_convention());
        let floating_leg = IborLeg::new(
            terms.floating_schedule.clone(),
            Arc::clone(&terms.ibor_index),
        )
        .with_notionals(vec![terms.nominal])
        .with_payment_day_counter(terms.floating_day_count.clone())
        .with_payment_adjustment(payment_convention)
        .with_spreads(vec![terms.spread])
        .with_indexed_coupons(terms.use_indexed_coupons)
        .build()?;
        let base = FixedVsFloatingSwap::new(
            FixedVsFloatingTerms {
                swap_type: terms.swap_type,
                fixed_nominals: vec![terms.nominal],
                fixed_schedule: terms.fixed_schedule,
                fixed_rate: terms.fixed_rate,
                fixed_day_count: terms.fixed_day_count,
                floating_nominals: vec![terms.nominal],
                floating_schedule: terms.floating_schedule,
                spread: terms.spread,
                floating_day_count: terms.floating_day_count,
                payment_convention: Some(payment_convention),
                payment_lag: 0,
                payment_calendar: None,
            },
            floating_leg,
        )?;
        Ok(Self {
            base,
            ibor_index: terms.ibor_index,
            use_indexed_coupons: terms.use_indexed_coupons,
        })
    }

    /// The same swap with its index forecasting on `forwarding`.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn with_forwarding(&self, forwarding: Arc<dyn YieldTermStructure>) -> Result<Self> {
        let base = &self.base;
        Self::new(VanillaSwapTerms {
            swap_type: base.swap_type(),
            nominal: base.nominal()?,
            fixed_schedule: base.fixed_schedule().clone(),
            fixed_rate: base.fixed_rate(),
            fixed_day_count: base.fixed_day_count().clone(),
            floating_schedule: base.floating_schedule().clone(),
            ibor_index: Arc::new(self.ibor_index.clone_with_forwarding(Some(forwarding))),
            spread: base.spread(),
            floating_day_count: base.floating_day_count().clone(),
            payment_convention: Some(base.payment_convention()),
            use_indexed_coupons: self.use_indexed_coupons,
        })
    }

    /// The fixed-vs-floating part: schedules, legs, fair rate and spread.
    pub const fn fixed_vs_floating(&self) -> &FixedVsFloatingSwap {
        &self.base
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        self.base.swap()
    }

    /// The Ibor index.
    pub const fn ibor_index(&self) -> &Arc<IborIndex> {
        &self.ibor_index
    }

    /// Payer or receiver.
    pub const fn swap_type(&self) -> SwapType {
        self.base.swap_type()
    }

    /// The fixed-leg schedule.
    pub const fn fixed_schedule(&self) -> &Schedule {
        self.base.fixed_schedule()
    }

    /// The floating-leg schedule.
    pub const fn floating_schedule(&self) -> &Schedule {
        self.base.floating_schedule()
    }

    /// The fixed rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.base.fixed_rate()
    }

    /// The floating spread.
    pub const fn spread(&self) -> Spread {
        self.base.spread()
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        self.base.fixed_leg()
    }

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        self.base.floating_leg()
    }

    /// The earliest start date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn start_date(&self) -> Result<Date> {
        self.base.start_date()
    }

    /// The latest maturity date over the legs.
    ///
    /// # Errors
    /// Returns an error if the swap has no cash flow.
    pub fn maturity_date(&self) -> Result<Date> {
        self.base.maturity_date()
    }

    /// The fixed rate making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// See [`FixedVsFloatingSwap::fair_rate`].
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        self.base.fair_rate(results)
    }

    /// The floating spread making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// See [`FixedVsFloatingSwap::fair_spread`].
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        self.base.fair_spread(results)
    }
}

impl AsRef<Swap> for VanillaSwap {
    fn as_ref(&self) -> &Swap {
        self.base.swap()
    }
}

impl Instrument for VanillaSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.base.is_expired(evaluation_date)
    }
}

#[cfg(test)]
mod tests {
    use rustingale_cashflows::{CashFlow, SimpleCashFlow};
    use rustingale_time::Month;

    use super::*;

    fn flows(days: &[i32]) -> Leg {
        days.iter()
            .map(|&d| {
                Arc::new(
                    SimpleCashFlow::new(1.0, Date::new(d, Month::March, 2030).unwrap()).unwrap(),
                ) as Arc<dyn CashFlow>
            })
            .collect()
    }

    #[test]
    fn dates_span_all_legs() {
        let swap = Swap::new(flows(&[5, 20]), flows(&[2, 10, 25]));
        assert_eq!(
            swap.start_date().unwrap(),
            Date::new(2, Month::March, 2030).unwrap()
        );
        assert_eq!(
            swap.maturity_date().unwrap(),
            Date::new(25, Month::March, 2030).unwrap()
        );
        // alive while any flow is to come; a flow on the date has occurred
        assert!(
            !swap
                .is_expired(Date::new(24, Month::March, 2030).unwrap())
                .unwrap()
        );
        assert!(
            swap.is_expired(Date::new(25, Month::March, 2030).unwrap())
                .unwrap()
        );
        assert!(swap.payer(0).unwrap());
        assert!(!swap.payer(1).unwrap());
        assert!(swap.leg(2).is_err());
    }
}
