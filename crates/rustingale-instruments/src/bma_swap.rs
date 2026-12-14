//! Swap of a fraction of Libor for the averaged BMA index
//! (`ql/instruments/bmaswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{AverageBMALeg, IborLeg, Leg};
use rustingale_core::{Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{BMAIndex, IborIndex, InterestRateIndex};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, DayCounter, Schedule};

use crate::{Instrument, Swap, SwapResults, SwapType};

const BASIS_POINT: Real = 1.0e-4;

/// The terms of a [`BMASwap`] (C++'s constructor arguments).
#[derive(Debug, Clone)]
pub struct BMASwapTerms {
    /// Payer or receiver of the BMA leg.
    pub swap_type: SwapType,
    /// Notional of both legs.
    pub nominal: Real,
    /// Libor-leg schedule.
    pub libor_schedule: Schedule,
    /// The fraction of Libor paid.
    pub libor_fraction: Rate,
    /// Spread over the fraction of Libor.
    pub libor_spread: Spread,
    /// The Libor index.
    pub libor_index: Arc<IborIndex>,
    /// Libor-leg day counter.
    pub libor_day_count: DayCounter,
    /// BMA-leg schedule.
    pub bma_schedule: Schedule,
    /// The BMA index.
    pub bma_index: Arc<BMAIndex>,
    /// BMA-leg day counter.
    pub bma_day_count: DayCounter,
}

/// A swap exchanging a fraction of Libor, plus a spread, for the average of
/// the BMA index over each period (`QuantLib::BMASwap`).
///
/// Leg 0 is the Libor leg, leg 1 the BMA one; a payer pays the BMA leg.
#[derive(Debug, Clone)]
pub struct BMASwap {
    swap: Swap,
    terms: BMASwapTerms,
}

impl BMASwap {
    /// Swap with the given terms; each leg pays on its schedule's convention.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn new(terms: BMASwapTerms) -> Result<Self> {
        let libor_leg = IborLeg::new(terms.libor_schedule.clone(), Arc::clone(&terms.libor_index))
            .with_notional(terms.nominal)
            .with_payment_day_counter(terms.libor_day_count.clone())
            .with_payment_adjustment(terms.libor_schedule.business_day_convention())
            .with_fixing_days(terms.libor_index.fixing_days())
            .with_gearing(terms.libor_fraction)
            .with_spread(terms.libor_spread)
            .build()?;
        let bma_leg = AverageBMALeg::new(terms.bma_schedule.clone(), Arc::clone(&terms.bma_index))
            .with_notional(terms.nominal)
            .with_payment_day_counter(terms.bma_day_count.clone())
            .with_payment_adjustment(terms.bma_schedule.business_day_convention())
            .build()?;
        let pays_bma = terms.swap_type == SwapType::Payer;
        Ok(Self {
            swap: Swap::from_legs(vec![libor_leg, bma_leg], &[!pays_bma, pays_bma])?,
            terms,
        })
    }

    /// The same swap with its BMA index forecasting on `forwarding`.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn with_bma_forwarding(&self, forwarding: Arc<dyn YieldTermStructure>) -> Result<Self> {
        let mut terms = self.terms.clone();
        terms.bma_index = Arc::new(terms.bma_index.clone_with_forwarding(Some(forwarding)));
        Self::new(terms)
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &BMASwapTerms {
        &self.terms
    }

    /// The Libor leg.
    pub fn libor_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The BMA leg.
    pub fn bma_leg(&self) -> &Leg {
        &self.swap.legs()[1]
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

    /// The fraction of Libor making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" if the Libor leg without its spread is
    /// worth nothing, as for an expired swap.
    pub fn fair_libor_fraction(&self, results: &SwapResults) -> Result<Rate> {
        let spread_npv = self.terms.libor_spread / BASIS_POINT * results.leg_bps(0)?;
        let pure_libor_npv = results.leg_npv(0)? - spread_npv;
        ql_require!(
            pure_libor_npv != 0.0,
            "result not available (null libor NPV)"
        );
        Ok(-self.terms.libor_fraction * (results.leg_npv(1)? + spread_npv) / pure_libor_npv)
    }

    /// The spread over Libor making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the Libor leg's BPS vanishes.
    pub fn fair_libor_spread(&self, results: &SwapResults) -> Result<Spread> {
        let bps = results.leg_bps(0)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.libor_spread - results.value / (bps / BASIS_POINT))
    }
}

impl AsRef<Swap> for BMASwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for BMASwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
