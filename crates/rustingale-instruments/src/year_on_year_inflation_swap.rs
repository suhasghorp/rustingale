//! Year-on-year inflation-indexed swap
//! (`ql/instruments/yearonyearinflationswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{FixedRateLeg, Leg, YoYInflationLeg};
use rustingale_core::{Compounding, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{CpiInterpolationType, YoYInflationIndex};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, Schedule,
};

use crate::{Instrument, Swap, SwapResults, SwapType};

/// Basis point.
const BASIS_POINT: Real = 1.0e-4;

/// The terms of a [`YearOnYearInflationSwap`] (C++'s constructor
/// arguments).
#[derive(Debug, Clone)]
pub struct YearOnYearInflationSwapTerms {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// The nominal.
    pub nominal: Real,
    /// The fixed leg's schedule.
    pub fixed_schedule: Schedule,
    /// The fixed rate.
    pub fixed_rate: Rate,
    /// The fixed leg's day counter.
    pub fixed_day_count: DayCounter,
    /// The year-on-year leg's schedule.
    pub yoy_schedule: Schedule,
    /// The year-on-year index.
    pub yoy_index: Arc<YoYInflationIndex>,
    /// The observation lag.
    pub observation_lag: Period,
    /// How the index is observed.
    pub interpolation: CpiInterpolationType,
    /// The spread on the index.
    pub spread: Spread,
    /// The year-on-year leg's day counter.
    pub yoy_day_count: DayCounter,
    /// The year-on-year leg's payment calendar.
    pub payment_calendar: Calendar,
    /// The payment convention of both legs (C++'s default: modified
    /// following).
    pub payment_convention: BusinessDayConvention,
}

/// A year-on-year inflation-indexed swap
/// (`QuantLib::YearOnYearInflationSwap`): fixed coupons against
/// year-on-year inflation coupons plus a spread.
///
/// Leg 0 is the fixed leg, leg 1 the year-on-year leg; a payer pays the
/// fixed leg.
#[derive(Debug, Clone)]
pub struct YearOnYearInflationSwap {
    swap: Swap,
    terms: YearOnYearInflationSwapTerms,
}

impl YearOnYearInflationSwap {
    /// The swap on `terms`.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn new(terms: YearOnYearInflationSwapTerms) -> Result<Self> {
        let fixed_leg = FixedRateLeg::new(terms.fixed_schedule.clone())
            .with_notional(terms.nominal)
            .with_coupon_rate(
                terms.fixed_rate,
                terms.fixed_day_count.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(terms.payment_convention)
            .build()?;
        let yoy_leg = YoYInflationLeg::new(
            terms.yoy_schedule.clone(),
            terms.payment_calendar.clone(),
            Arc::clone(&terms.yoy_index),
            terms.observation_lag,
            terms.interpolation,
        )
        .with_notional(terms.nominal)
        .with_payment_day_counter(terms.yoy_day_count.clone())
        .with_payment_adjustment(terms.payment_convention)
        .with_spread(terms.spread)
        .build()?;
        let swap = Swap::from_legs(
            vec![fixed_leg, yoy_leg],
            &[
                terms.swap_type == SwapType::Payer,
                terms.swap_type == SwapType::Receiver,
            ],
        )?;
        Ok(Self { swap, terms })
    }

    /// The swap's terms.
    pub const fn terms(&self) -> &YearOnYearInflationSwapTerms {
        &self.terms
    }

    /// Payer or receiver of the fixed leg.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The nominal.
    pub const fn nominal(&self) -> Real {
        self.terms.nominal
    }

    /// The fixed rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.terms.fixed_rate
    }

    /// The spread on the index.
    pub const fn spread(&self) -> Spread {
        self.terms.spread
    }

    /// The payment convention.
    pub const fn payment_convention(&self) -> BusinessDayConvention {
        self.terms.payment_convention
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The year-on-year leg.
    pub fn yoy_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The fixed leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn fixed_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(0)
    }

    /// The year-on-year leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn yoy_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(1)
    }

    /// The fixed rate making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the fixed leg's BPS vanishes
    /// (a zero nominal, or an expired swap).
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        let bps = results.leg_bps(0)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.fixed_rate - results.value / (bps / BASIS_POINT))
    }

    /// The spread making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the year-on-year leg's BPS
    /// vanishes.
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        let bps = results.leg_bps(1)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.spread - results.value / (bps / BASIS_POINT))
    }
}

impl AsRef<Swap> for YearOnYearInflationSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for YearOnYearInflationSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
