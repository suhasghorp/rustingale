//! Swap of fixed coupons against coupons compounding or averaging several
//! Ibor resets (`ql/instruments/multipleresetsswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Leg, MultipleResetsLeg};
use rustingale_core::{Integer, Rate, Real, Result, Size, Spread, ql_require};
use rustingale_indexes::{IborIndex, InterestRateIndex, RateAveragingType};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Schedule};

use crate::instrument::Instrument;
use crate::swap::{FixedVsFloatingSwap, FixedVsFloatingTerms, Swap, SwapResults, SwapType};

/// The terms of a [`MultipleResetsSwap`] (the arguments of C++
/// `MultipleResetsSwap`'s constructor).
#[derive(Debug, Clone)]
pub struct MultipleResetsSwapTerms {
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
    /// Schedule of every reset; each coupon spans `resets_per_coupon` of
    /// its periods.
    pub full_reset_schedule: Schedule,
    /// The Ibor index reset.
    pub ibor_index: Arc<IborIndex>,
    /// Resets per floating coupon.
    pub resets_per_coupon: Size,
    /// Spread over each reset rate.
    pub spread: Spread,
    /// Compounded or averaged resets.
    pub averaging_method: RateAveragingType,
    /// Payment convention of both legs; `None` takes the coupon schedule's,
    /// which is unadjusted.
    pub payment_convention: Option<BusinessDayConvention>,
    /// Payment lag in business days.
    pub payment_lag: Integer,
    /// Payment calendar; `None` takes each schedule's.
    pub payment_calendar: Option<Calendar>,
}

impl MultipleResetsSwapTerms {
    /// The terms with C++'s defaults: no spread, compounded resets,
    /// payments on the coupon dates.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        swap_type: SwapType,
        nominal: Real,
        fixed_schedule: Schedule,
        fixed_rate: Rate,
        fixed_day_count: DayCounter,
        full_reset_schedule: Schedule,
        ibor_index: Arc<IborIndex>,
        resets_per_coupon: Size,
    ) -> Self {
        Self {
            swap_type,
            nominal,
            fixed_schedule,
            fixed_rate,
            fixed_day_count,
            full_reset_schedule,
            ibor_index,
            resets_per_coupon,
            spread: 0.0,
            averaging_method: RateAveragingType::Compound,
            payment_convention: None,
            payment_lag: 0,
            payment_calendar: None,
        }
    }
}

/// A swap of fixed coupons against coupons compounding (or averaging)
/// several Ibor resets (`QuantLib::MultipleResetsSwap`).
#[derive(Debug, Clone)]
pub struct MultipleResetsSwap {
    base: FixedVsFloatingSwap,
    terms: MultipleResetsSwapTerms,
}

impl MultipleResetsSwap {
    /// Swap with the given terms.
    ///
    /// # Errors
    /// Returns an error if the reset periods are not a multiple of the
    /// resets per coupon, or if a leg cannot be built.
    pub fn new(terms: MultipleResetsSwapTerms) -> Result<Self> {
        let resets = terms.full_reset_schedule.len().saturating_sub(1);
        ql_require!(
            terms.resets_per_coupon > 0,
            "resets per coupon must be positive"
        );
        ql_require!(
            resets % terms.resets_per_coupon == 0,
            "number of reset periods ({resets}) is not a multiple of resetsPerCoupon ({})",
            terms.resets_per_coupon
        );
        let coupons = resets / terms.resets_per_coupon;
        // C++ `Schedule(dates)`: null calendar, unadjusted
        let coupon_schedule = Schedule::from_dates(
            (0..=coupons)
                .map(|i| terms.full_reset_schedule.dates()[i * terms.resets_per_coupon])
                .collect(),
            Calendar::new(NullCalendar::new()),
            BusinessDayConvention::Unadjusted,
            None,
            None,
            None,
            None,
            Vec::new(),
        )?;
        let fixed_nominals = vec![terms.nominal; terms.fixed_schedule.len().saturating_sub(1)];
        let floating_nominals = vec![terms.nominal; coupons];
        let fixed_vs_floating = FixedVsFloatingTerms {
            swap_type: terms.swap_type,
            fixed_nominals,
            fixed_schedule: terms.fixed_schedule.clone(),
            fixed_rate: terms.fixed_rate,
            fixed_day_count: terms.fixed_day_count.clone(),
            floating_nominals: floating_nominals.clone(),
            floating_schedule: coupon_schedule,
            spread: terms.spread,
            floating_day_count: terms.ibor_index.day_counter().clone(),
            payment_convention: terms.payment_convention,
            payment_lag: terms.payment_lag,
            payment_calendar: terms.payment_calendar.clone(),
        };
        let payment_convention = terms
            .payment_convention
            .unwrap_or(BusinessDayConvention::Unadjusted);
        let floating_leg = MultipleResetsLeg::new(
            terms.full_reset_schedule.clone(),
            Arc::clone(&terms.ibor_index),
            terms.resets_per_coupon,
        )?
        .with_notionals(floating_nominals)
        .with_rate_spread(terms.spread)
        .with_averaging_method(terms.averaging_method)
        .with_payment_adjustment(payment_convention)
        .with_payment_lag(terms.payment_lag)
        .with_payment_calendar(
            terms
                .payment_calendar
                .clone()
                .unwrap_or_else(|| terms.full_reset_schedule.calendar().clone()),
        )
        .build()?;
        let base = FixedVsFloatingSwap::new(fixed_vs_floating, floating_leg)?;
        Ok(Self { base, terms })
    }

    /// The terms.
    pub const fn terms(&self) -> &MultipleResetsSwapTerms {
        &self.terms
    }

    /// The fixed-vs-floating part: schedules, legs, fair rate and spread.
    pub const fn fixed_vs_floating(&self) -> &FixedVsFloatingSwap {
        &self.base
    }

    /// The fixed-leg schedule.
    pub const fn fixed_schedule(&self) -> &Schedule {
        &self.terms.fixed_schedule
    }

    /// The floating coupons' schedule (every `resets_per_coupon`-th reset
    /// date).
    pub fn floating_schedule(&self) -> &Schedule {
        self.base.floating_schedule()
    }

    /// The schedule of every reset.
    pub const fn full_reset_schedule(&self) -> &Schedule {
        &self.terms.full_reset_schedule
    }

    /// Resets per floating coupon.
    pub const fn resets_per_coupon(&self) -> Size {
        self.terms.resets_per_coupon
    }

    /// Compounded or averaged resets.
    pub const fn averaging_method(&self) -> RateAveragingType {
        self.terms.averaging_method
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

    /// The spread making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// See [`FixedVsFloatingSwap::fair_spread`].
    pub fn fair_spread(&self, results: &SwapResults) -> Result<Spread> {
        self.base.fair_spread(results)
    }
}

impl AsRef<Swap> for MultipleResetsSwap {
    fn as_ref(&self) -> &Swap {
        self.base.swap()
    }
}

impl Instrument for MultipleResetsSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.base.is_expired(evaluation_date)
    }
}
