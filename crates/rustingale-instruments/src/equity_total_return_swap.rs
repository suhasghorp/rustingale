//! Equity total return swap (`ql/instruments/equitytotalreturnswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, EquityCashFlow, IborLeg, Leg, OvernightLeg};
use rustingale_core::{Rate, Real, Result, ql_require};
use rustingale_indexes::{EquityIndex, IborIndex, OvernightIndex};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Schedule, TimeUnit};

use crate::{Instrument, Swap, SwapResults, SwapType};

/// Basis point.
const BASIS_POINT: Real = 1.0e-4;

/// The interest rate index of a total return swap's interest leg: an Ibor
/// leg or an overnight-indexed one (C++'s two constructors).
#[derive(Debug, Clone)]
pub enum TotalReturnInterestIndex {
    /// An Ibor index: an Ibor leg.
    Ibor(Arc<IborIndex>),
    /// An overnight index: a compounded overnight leg.
    Overnight(Arc<OvernightIndex>),
}

impl TotalReturnInterestIndex {
    /// The index's name.
    pub fn name(&self) -> String {
        use rustingale_indexes::Index;
        match self {
            Self::Ibor(index) => index.name(),
            Self::Overnight(index) => index.name(),
        }
    }
}

/// A swap exchanging an equity index's total return for an interest rate
/// leg with a margin (`QuantLib::EquityTotalReturnSwap`).
///
/// Leg 0 is the equity leg, a single [`EquityCashFlow`] over the schedule;
/// leg 1 is the interest leg. A receiver receives the equity leg.
#[derive(Debug, Clone)]
pub struct EquityTotalReturnSwap {
    swap: Swap,
    swap_type: SwapType,
    nominal: Real,
    schedule: Schedule,
    equity_index: Arc<EquityIndex>,
    interest_rate_index: TotalReturnInterestIndex,
    day_counter: DayCounter,
    margin: Rate,
    gearing: Real,
    payment_calendar: Option<Calendar>,
    payment_convention: BusinessDayConvention,
    payment_delay: u32,
}

/// Builder for [`EquityTotalReturnSwap`], with C++'s defaults: gearing 1,
/// the schedule's calendar for payments, unadjusted, no payment delay.
#[derive(Debug, Clone)]
#[must_use = "call .build() to construct the swap"]
pub struct EquityTotalReturnSwapBuilder {
    swap_type: SwapType,
    nominal: Real,
    schedule: Schedule,
    equity_index: Arc<EquityIndex>,
    interest_rate_index: TotalReturnInterestIndex,
    day_counter: DayCounter,
    margin: Rate,
    gearing: Real,
    payment_calendar: Option<Calendar>,
    payment_convention: BusinessDayConvention,
    payment_delay: u32,
}

impl EquityTotalReturnSwapBuilder {
    /// The interest leg's gearing.
    pub const fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearing = gearing;
        self
    }

    /// The payment calendar (default: the schedule's).
    pub fn with_payment_calendar(mut self, calendar: Calendar) -> Self {
        self.payment_calendar = Some(calendar);
        self
    }

    /// The payment convention (default: unadjusted).
    pub const fn with_payment_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_convention = convention;
        self
    }

    /// The payment delay in business days.
    pub const fn with_payment_delay(mut self, delay: u32) -> Self {
        self.payment_delay = delay;
        self
    }

    /// The swap.
    ///
    /// # Errors
    /// Returns an error if the nominal is negative or a leg cannot be built.
    pub fn build(self) -> Result<EquityTotalReturnSwap> {
        // C++'s `!(nominal < 0)`: NaN passes
        ql_require!(
            self.nominal.partial_cmp(&0.0) != Some(std::cmp::Ordering::Less),
            "Nominal cannot be negative"
        );
        let calendar = self
            .payment_calendar
            .clone()
            .unwrap_or_else(|| self.schedule.calendar().clone());
        let delay = i32::try_from(self.payment_delay).map_err(|_| {
            rustingale_core::QlError::InvalidArgument("payment delay too large".into())
        })?;

        // the equity leg
        let start = self.schedule.start_date()?;
        let end = self.schedule.end_date()?;
        let payment_date = calendar.advance(
            end,
            delay,
            TimeUnit::Days,
            self.payment_convention,
            self.schedule.end_of_month().unwrap_or(false),
        )?;
        let equity_flow: Arc<dyn CashFlow> = Arc::new(EquityCashFlow::new(
            self.nominal,
            Arc::clone(&self.equity_index),
            start,
            end,
            payment_date,
            // the return, not the index's growth factor (C++'s default)
            true,
        )?);
        let equity_leg: Leg = vec![equity_flow];

        // the interest leg
        let interest_leg = match &self.interest_rate_index {
            TotalReturnInterestIndex::Ibor(index) => {
                IborLeg::new(self.schedule.clone(), Arc::clone(index))
                    .with_notional(self.nominal)
                    .with_payment_day_counter(self.day_counter.clone())
                    .with_spread(self.margin)
                    .with_gearing(self.gearing)
                    .with_payment_calendar(calendar)
                    .with_payment_adjustment(self.payment_convention)
                    .with_payment_lag(delay)
                    .build()?
            }
            TotalReturnInterestIndex::Overnight(index) => {
                OvernightLeg::new(self.schedule.clone(), Arc::clone(index))
                    .with_notional(self.nominal)
                    .with_payment_day_counter(self.day_counter.clone())
                    .with_spread(self.margin)
                    .with_gearing(self.gearing)
                    .with_payment_calendar(calendar)
                    .with_payment_adjustment(self.payment_convention)
                    .with_payment_lag(delay)
                    .build(None)?
            }
        };

        // a receiver receives the equity leg
        let swap = Swap::from_legs(
            vec![equity_leg, interest_leg],
            &[
                self.swap_type == SwapType::Payer,
                self.swap_type == SwapType::Receiver,
            ],
        )?;
        Ok(EquityTotalReturnSwap {
            swap,
            swap_type: self.swap_type,
            nominal: self.nominal,
            schedule: self.schedule,
            equity_index: self.equity_index,
            interest_rate_index: self.interest_rate_index,
            day_counter: self.day_counter,
            margin: self.margin,
            gearing: self.gearing,
            payment_calendar: self.payment_calendar,
            payment_convention: self.payment_convention,
            payment_delay: self.payment_delay,
        })
    }
}

impl EquityTotalReturnSwap {
    /// Builder for a swap of `swap_type` on `nominal` over `schedule`,
    /// exchanging `equity_index`'s return for `interest_rate_index` plus
    /// `margin`, accruing on `day_counter`.
    pub fn builder(
        swap_type: SwapType,
        nominal: Real,
        schedule: Schedule,
        equity_index: Arc<EquityIndex>,
        interest_rate_index: TotalReturnInterestIndex,
        day_counter: DayCounter,
        margin: Rate,
    ) -> EquityTotalReturnSwapBuilder {
        EquityTotalReturnSwapBuilder {
            swap_type,
            nominal,
            schedule,
            equity_index,
            interest_rate_index,
            day_counter,
            margin,
            gearing: 1.0,
            payment_calendar: None,
            payment_convention: BusinessDayConvention::Unadjusted,
            payment_delay: 0,
        }
    }

    /// Payer or receiver of the equity leg.
    pub const fn swap_type(&self) -> SwapType {
        self.swap_type
    }

    /// The nominal.
    pub const fn nominal(&self) -> Real {
        self.nominal
    }

    /// The schedule.
    pub const fn schedule(&self) -> &Schedule {
        &self.schedule
    }

    /// The equity index.
    pub const fn equity_index(&self) -> &Arc<EquityIndex> {
        &self.equity_index
    }

    /// The interest rate index.
    pub const fn interest_rate_index(&self) -> &TotalReturnInterestIndex {
        &self.interest_rate_index
    }

    /// The interest leg's day counter.
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    /// The interest leg's margin.
    pub const fn margin(&self) -> Rate {
        self.margin
    }

    /// The interest leg's gearing.
    pub const fn gearing(&self) -> Real {
        self.gearing
    }

    /// The payment calendar; `None` is the schedule's.
    pub const fn payment_calendar(&self) -> Option<&Calendar> {
        self.payment_calendar.as_ref()
    }

    /// The payment convention.
    pub const fn payment_convention(&self) -> BusinessDayConvention {
        self.payment_convention
    }

    /// The payment delay in business days.
    pub const fn payment_delay(&self) -> u32 {
        self.payment_delay
    }

    /// The equity leg.
    pub fn equity_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The interest leg.
    pub fn interest_rate_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The equity leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn equity_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(0)
    }

    /// The interest leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn interest_rate_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(1)
    }

    /// The margin making the swap worth zero, from `results`: the margin
    /// moves the interest leg's value by its BPS per basis point.
    ///
    /// # Errors
    /// Returns an error if the results have no legs or the interest leg's
    /// BPS vanishes.
    pub fn fair_margin(&self, results: &SwapResults) -> Result<Rate> {
        let interest_leg_bps = results.leg_bps(1)? / BASIS_POINT;
        ql_require!(interest_leg_bps != 0.0, "result not available");
        let ex_margin_interest_leg_npv = results.leg_npv(1)? - self.margin * interest_leg_bps;
        Ok(-(results.leg_npv(0)? + ex_margin_interest_leg_npv) / interest_leg_bps)
    }
}

impl AsRef<Swap> for EquityTotalReturnSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for EquityTotalReturnSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
