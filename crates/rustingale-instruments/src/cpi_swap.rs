//! Zero-inflation (CPI) swap (`ql/instruments/cpiswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CPILeg, CashFlow, IborLeg, Leg, SimpleCashFlow};
use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{CpiInterpolationType, IborIndex, ZeroInflationIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Period, Schedule};

use crate::{Instrument, Swap, SwapResults, SwapType};

/// Basis point.
const BASIS_POINT: Real = 1.0e-4;

/// The terms of a [`CPISwap`] (C++'s constructor arguments).
#[derive(Debug, Clone)]
pub struct CPISwapTerms {
    /// Payer or receiver of the floating leg.
    pub swap_type: SwapType,
    /// The floating leg's nominal.
    pub nominal: Real,
    /// Whether the CPI leg's final flow pays only the inflation growth on
    /// the notional, the floating leg then paying back no notional.
    pub subtract_inflation_nominal: bool,
    /// The floating leg's spread.
    pub spread: Spread,
    /// The floating leg's day counter.
    pub float_day_count: DayCounter,
    /// The floating leg's schedule; a single date makes a leg of just the
    /// notional flow.
    pub float_schedule: Schedule,
    /// The floating leg's payment adjustment.
    pub float_payment_roll: BusinessDayConvention,
    /// The floating leg's fixing days.
    pub fixing_days: Natural,
    /// The floating leg's index; needed unless the schedule is a single
    /// date.
    pub float_index: Option<Arc<IborIndex>>,
    /// The CPI leg's real rate.
    pub fixed_rate: Rate,
    /// The CPI leg's base CPI.
    pub base_cpi: Option<Real>,
    /// The CPI leg's day counter.
    pub fixed_day_count: DayCounter,
    /// The CPI leg's schedule.
    pub fixed_schedule: Schedule,
    /// The CPI leg's payment adjustment.
    pub fixed_payment_roll: BusinessDayConvention,
    /// The CPI leg's observation lag.
    pub observation_lag: Period,
    /// The CPI index.
    pub fixed_index: Arc<ZeroInflationIndex>,
    /// How the index is observed.
    pub observation_interpolation: CpiInterpolationType,
    /// The CPI leg's notional; `None` takes `nominal`.
    pub inflation_nominal: Option<Real>,
}

/// A swap of a floating leg (Ibor plus spread, with a notional flow) for a
/// leg of real coupons on a CPI-grown notional (`QuantLib::CPISwap`).
///
/// Leg 0 is the CPI leg, leg 1 the floating one; a payer pays the floating
/// leg.
#[derive(Debug, Clone)]
pub struct CPISwap {
    swap: Swap,
    terms: CPISwapTerms,
}

impl CPISwap {
    /// The swap on `terms`.
    ///
    /// # Errors
    /// Returns an error if a schedule is empty, the floating index is
    /// missing for a floating leg with coupons, or a leg cannot be built.
    pub fn new(terms: CPISwapTerms) -> Result<Self> {
        ql_require!(!terms.float_schedule.is_empty(), "empty float schedule");
        ql_require!(!terms.fixed_schedule.is_empty(), "empty fixed schedule");
        let inflation_nominal = terms.inflation_nominal.unwrap_or(terms.nominal);
        let single_date = terms.float_schedule.len() == 1;

        let mut floating_leg: Leg = if single_date {
            Leg::new()
        } else {
            let index = terms
                .float_index
                .clone()
                .ok_or_else(|| QlError::InvalidArgument("no floating index given".into()))?;
            IborLeg::new(terms.float_schedule.clone(), index)
                .with_notionals(vec![terms.nominal])
                .with_spreads(vec![terms.spread])
                .with_payment_day_counter(terms.float_day_count.clone())
                .with_payment_adjustment(terms.float_payment_roll)
                .with_fixing_days(terms.fixing_days)
                .build()?
        };
        if single_date
            || !terms.subtract_inflation_nominal
            || (terms.nominal - inflation_nominal).abs() > 0.00001
        {
            let pay_notional = match floating_leg.last() {
                Some(last) => last.date(),
                None => terms
                    .float_schedule
                    .calendar()
                    .adjust(terms.float_schedule.date(0)?, terms.float_payment_roll),
            };
            let float_amount = if terms.subtract_inflation_nominal {
                terms.nominal - inflation_nominal
            } else {
                terms.nominal
            };
            let notional: Arc<dyn CashFlow> =
                Arc::new(SimpleCashFlow::new(float_amount, pay_notional)?);
            floating_leg.push(notional);
        }

        let cpi_leg = CPILeg::new(
            terms.fixed_schedule.clone(),
            Arc::clone(&terms.fixed_index),
            terms.base_cpi,
            terms.observation_lag,
        )
        .with_notional(inflation_nominal)
        .with_fixed_rate(terms.fixed_rate)
        .with_payment_day_counter(terms.fixed_day_count.clone())
        .with_payment_adjustment(terms.fixed_payment_roll)
        .with_observation_interpolation(terms.observation_interpolation)
        .with_subtract_inflation_nominal(terms.subtract_inflation_nominal)
        .build()?;

        // C++'s payer receives the CPI leg and pays the floating one
        let payer = terms.swap_type == SwapType::Payer;
        let swap = Swap::from_legs(vec![cpi_leg, floating_leg], &[!payer, payer])?;
        Ok(Self { swap, terms })
    }

    /// The terms.
    pub const fn terms(&self) -> &CPISwapTerms {
        &self.terms
    }

    /// The swap type.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The floating leg's nominal.
    pub const fn nominal(&self) -> Real {
        self.terms.nominal
    }

    /// The CPI leg's notional.
    pub fn inflation_nominal(&self) -> Real {
        self.terms.inflation_nominal.unwrap_or(self.terms.nominal)
    }

    /// Whether the CPI leg pays only the growth on its notional.
    pub const fn subtract_inflation_nominal(&self) -> bool {
        self.terms.subtract_inflation_nominal
    }

    /// The CPI leg's real rate.
    pub const fn fixed_rate(&self) -> Rate {
        self.terms.fixed_rate
    }

    /// The floating leg's spread.
    pub const fn spread(&self) -> Spread {
        self.terms.spread
    }

    /// The base CPI, if given.
    pub const fn base_cpi(&self) -> Option<Real> {
        self.terms.base_cpi
    }

    /// The CPI index.
    pub const fn fixed_index(&self) -> &Arc<ZeroInflationIndex> {
        &self.terms.fixed_index
    }

    /// The observation lag.
    pub const fn observation_lag(&self) -> Period {
        self.terms.observation_lag
    }

    /// The CPI leg.
    pub fn cpi_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The floating leg.
    pub fn float_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The CPI leg's value in `results` (C++'s `fixedLegNPV`).
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn fixed_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(0)
    }

    /// The floating leg's value in `results`.
    ///
    /// # Errors
    /// Returns an error if the results have no legs.
    pub fn float_leg_npv(results: &SwapResults) -> Result<Real> {
        results.leg_npv(1)
    }

    /// The real rate making the swap worth zero.
    ///
    /// # Errors
    /// Returns "result not available" when the CPI leg's BPS is zero.
    pub fn fair_rate(&self, results: &SwapResults) -> Result<Rate> {
        let bps = results.leg_bps(0)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.fixed_rate - results.value / (bps / BASIS_POINT))
    }

    /// The floating spread making the swap worth zero.
    ///
    /// # Errors
    /// Returns "result not available" when the floating leg's BPS is zero.
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        let bps = results.leg_bps(1)?;
        ql_require!(bps != 0.0, "result not available");
        Ok(self.terms.spread - results.value / (bps / BASIS_POINT))
    }
}

impl AsRef<Swap> for CPISwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for CPISwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
