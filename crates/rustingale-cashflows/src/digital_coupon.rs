//! Digital floating-rate coupons (`DigitalCoupon`, `DigitalIborCoupon`, `DigitalCmsCoupon`)
//! and leg builders (`DigitalIborLeg`, `DigitalCmsLeg`) matching
//! `ql/cashflows/digitalcoupon.{hpp,cpp}`, `digitaliborcoupon.{hpp,cpp}`, `digitalcmscoupon.{hpp,cpp}`.

use crate::cap_floored_coupon::CappedFlooredCoupon;
use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{schedule_ref_dates, vec_get, vec_get_opt};
use crate::cms_coupon::CmsCoupon;
use crate::coupon::Coupon;
use crate::fixed_rate_coupon::FixedRateCoupon;
use crate::floating_rate_coupon::{FloatingRateCoupon, FloatingRateCouponPricer};
use crate::ibor_coupon::IborCoupon;
use crate::replication::{DigitalReplication, ReplicationType};
use rustingale_core::{Natural, Position, QlError, Rate, Real, Result, Spread, close, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};
use std::any::Any;
use std::sync::Arc;

/// Floating-rate coupon with embedded digital call and/or put options (`QuantLib::DigitalCoupon`).
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ DigitalCoupon boolean flags"
)]
pub struct DigitalCoupon {
    underlying: Arc<dyn FloatingRateCoupon>,
    call_strike: Option<Rate>,
    put_strike: Option<Rate>,
    call_csi: Real,
    put_csi: Real,
    is_call_atm_included: bool,
    is_put_atm_included: bool,
    call_digital_payoff: Option<Rate>,
    put_digital_payoff: Option<Rate>,
    call_left_eps: Real,
    call_right_eps: Real,
    put_left_eps: Real,
    put_right_eps: Real,
    replication_type: ReplicationType,
    naked_option: bool,
    enforce_todays_historic_fixings: bool,
}

impl std::fmt::Debug for DigitalCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DigitalCoupon")
            .field("call_strike", &self.call_strike)
            .field("put_strike", &self.put_strike)
            .field("replication_type", &self.replication_type)
            .field("naked_option", &self.naked_option)
            .finish_non_exhaustive()
    }
}

impl DigitalCoupon {
    /// Creates a `DigitalCoupon` wrapping `underlying`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib C++ DigitalCoupon constructor validation"
    )]
    pub fn new(
        underlying: Arc<dyn FloatingRateCoupon>,
        call_strike: Option<Rate>,
        call_position: Position,
        is_call_atm_included: bool,
        call_digital_payoff: Option<Rate>,
        put_strike: Option<Rate>,
        put_position: Position,
        is_put_atm_included: bool,
        put_digital_payoff: Option<Rate>,
        replication: DigitalReplication,
        naked_option: bool,
    ) -> Result<Self> {
        ql_require!(replication.gap() > 0.0, "Non positive epsilon not allowed");
        if put_strike.is_none() {
            ql_require!(
                put_digital_payoff.is_none(),
                "Put Cash rate non allowed if put strike is null"
            );
        }
        if call_strike.is_none() {
            ql_require!(
                call_digital_payoff.is_none(),
                "Call Cash rate non allowed if call strike is null"
            );
        }

        let half_gap = replication.gap() / 2.0;
        let mut call_left_eps = half_gap;
        let mut call_right_eps = half_gap;
        let mut put_left_eps = half_gap;
        let mut put_right_eps = half_gap;

        let call_csi = if call_strike.is_some() {
            match call_position {
                Position::Long => 1.0,
                Position::Short => -1.0,
            }
        } else {
            0.0
        };
        let put_csi = if put_strike.is_some() {
            match put_position {
                Position::Long => 1.0,
                Position::Short => -1.0,
            }
        } else {
            0.0
        };

        let gap = replication.gap();
        match replication.replication_type() {
            ReplicationType::Central => {}
            ReplicationType::Sub => {
                if call_strike.is_some() {
                    match call_position {
                        Position::Long => {
                            call_left_eps = 0.0;
                            call_right_eps = gap;
                        }
                        Position::Short => {
                            call_left_eps = gap;
                            call_right_eps = 0.0;
                        }
                    }
                }
                if put_strike.is_some() {
                    match put_position {
                        Position::Long => {
                            put_left_eps = gap;
                            put_right_eps = 0.0;
                        }
                        Position::Short => {
                            put_left_eps = 0.0;
                            put_right_eps = gap;
                        }
                    }
                }
            }
            ReplicationType::Super => {
                if call_strike.is_some() {
                    match call_position {
                        Position::Long => {
                            call_left_eps = gap;
                            call_right_eps = 0.0;
                        }
                        Position::Short => {
                            call_left_eps = 0.0;
                            call_right_eps = gap;
                        }
                    }
                }
                if put_strike.is_some() {
                    match put_position {
                        Position::Long => {
                            put_left_eps = 0.0;
                            put_right_eps = gap;
                        }
                        Position::Short => {
                            put_left_eps = gap;
                            put_right_eps = 0.0;
                        }
                    }
                }
            }
        }

        Ok(Self {
            underlying,
            call_strike,
            put_strike,
            call_csi,
            put_csi,
            is_call_atm_included,
            is_put_atm_included,
            call_digital_payoff,
            put_digital_payoff,
            call_left_eps,
            call_right_eps,
            put_left_eps,
            put_right_eps,
            replication_type: replication.replication_type(),
            naked_option,
            enforce_todays_historic_fixings: false,
        })
    }

    /// Configures whether historic fixings are enforced on `eval_date`.
    #[must_use]
    pub const fn with_enforce_todays_historic_fixings(mut self, flag: bool) -> Self {
        self.enforce_todays_historic_fixings = flag;
        self
    }

    /// Returns the call strike, if set.
    #[inline]
    pub const fn call_strike(&self) -> Option<Rate> {
        self.call_strike
    }

    /// Returns the put strike, if set.
    #[inline]
    pub const fn put_strike(&self) -> Option<Rate> {
        self.put_strike
    }

    /// Returns the call digital payoff, if cash-or-nothing.
    #[inline]
    pub const fn call_digital_payoff(&self) -> Option<Rate> {
        self.call_digital_payoff
    }

    /// Returns the put digital payoff, if cash-or-nothing.
    #[inline]
    pub const fn put_digital_payoff(&self) -> Option<Rate> {
        self.put_digital_payoff
    }

    /// Returns `true` if a put option is present.
    #[inline]
    pub const fn has_put(&self) -> bool {
        self.put_strike.is_some()
    }

    /// Returns `true` if a call option is present.
    #[inline]
    pub const fn has_call(&self) -> bool {
        self.call_strike.is_some()
    }

    /// Returns `true` if both call and put options are present.
    #[inline]
    pub const fn has_collar(&self) -> bool {
        self.call_strike.is_some() && self.put_strike.is_some()
    }

    /// Returns `true` if the put position is long.
    #[inline]
    pub fn is_long_put(&self) -> bool {
        close(self.put_csi, 1.0)
    }

    /// Returns `true` if the call position is long.
    #[inline]
    pub fn is_long_call(&self) -> bool {
        close(self.call_csi, 1.0)
    }

    /// Returns the replication strategy.
    #[inline]
    pub const fn replication_type(&self) -> ReplicationType {
        self.replication_type
    }

    /// Returns `true` if the underlying coupon rate is excluded (`nakedOption`).
    #[inline]
    pub const fn naked_option(&self) -> bool {
        self.naked_option
    }

    /// Returns the underlying floating-rate coupon.
    #[inline]
    pub fn underlying(&self) -> &Arc<dyn FloatingRateCoupon> {
        &self.underlying
    }

    /// Returns the replicated call option rate.
    pub fn call_option_rate(&self, eval_date: Date) -> Result<Rate> {
        let Some(strike) = self.call_strike else {
            return Ok(0.0);
        };
        let mult = self.call_digital_payoff.unwrap_or(strike);
        let next = CappedFlooredCoupon::new(
            self.underlying.clone(),
            Some(strike + self.call_right_eps),
            None,
        )?;
        let previous = CappedFlooredCoupon::new(
            self.underlying.clone(),
            Some(strike - self.call_left_eps),
            None,
        )?;
        let mut call_opt = mult * (next.rate(eval_date)? - previous.rate(eval_date)?)
            / (self.call_left_eps + self.call_right_eps);
        if self.call_digital_payoff.is_none() {
            let at_strike = CappedFlooredCoupon::new(self.underlying.clone(), Some(strike), None)?;
            let call = self.underlying.rate(eval_date)? - at_strike.rate(eval_date)?;
            call_opt += call;
        }
        Ok(call_opt)
    }

    /// Returns the replicated put option rate.
    pub fn put_option_rate(&self, eval_date: Date) -> Result<Rate> {
        let Some(strike) = self.put_strike else {
            return Ok(0.0);
        };
        let mult = self.put_digital_payoff.unwrap_or(strike);
        let next = CappedFlooredCoupon::new(
            self.underlying.clone(),
            None,
            Some(strike + self.put_right_eps),
        )?;
        let previous = CappedFlooredCoupon::new(
            self.underlying.clone(),
            None,
            Some(strike - self.put_left_eps),
        )?;
        let mut put_opt = mult * (next.rate(eval_date)? - previous.rate(eval_date)?)
            / (self.put_left_eps + self.put_right_eps);
        if self.put_digital_payoff.is_none() {
            let at_strike = CappedFlooredCoupon::new(self.underlying.clone(), None, Some(strike))?;
            let put = -self.underlying.rate(eval_date)? + at_strike.rate(eval_date)?;
            put_opt -= put;
        }
        Ok(put_opt)
    }

    fn call_payoff(&self, eval_date: Date) -> Result<Rate> {
        let Some(strike) = self.call_strike else {
            return Ok(0.0);
        };
        let underlying_rate = self.underlying.rate(eval_date)?;
        if (underlying_rate - strike) > 1.0e-16
            || (self.is_call_atm_included && (strike - underlying_rate).abs() <= 1.0e-16)
        {
            Ok(self.call_digital_payoff.unwrap_or(underlying_rate))
        } else {
            Ok(0.0)
        }
    }

    fn put_payoff(&self, eval_date: Date) -> Result<Rate> {
        let Some(strike) = self.put_strike else {
            return Ok(0.0);
        };
        let underlying_rate = self.underlying.rate(eval_date)?;
        if (strike - underlying_rate) > 1.0e-16
            || (self.is_put_atm_included && (strike - underlying_rate).abs() <= 1.0e-16)
        {
            Ok(self.put_digital_payoff.unwrap_or(underlying_rate))
        } else {
            Ok(0.0)
        }
    }

    /// Evaluates the digital coupon rate with explicit `enforce_todays_historic_fixings`.
    pub fn rate_with_settings(
        &self,
        eval_date: Date,
        enforce_todays_historic_fixings: bool,
    ) -> Result<Rate> {
        let _ = self
            .underlying
            .pricer()
            .ok_or_else(|| QlError::MissingData("pricer not set".into()))?;
        let fixing_date = self.underlying.fixing_date()?;
        let underlying_rate = if self.naked_option {
            0.0
        } else {
            self.underlying.rate(eval_date)?
        };
        let is_fixed = fixing_date < eval_date
            || (fixing_date == eval_date && enforce_todays_historic_fixings)
            || (fixing_date == eval_date
                && self.underlying.index().has_historical_fixing(fixing_date));
        if is_fixed {
            Ok(underlying_rate
                + self.call_csi * self.call_payoff(eval_date)?
                + self.put_csi * self.put_payoff(eval_date)?)
        } else {
            Ok(underlying_rate
                + self.call_csi * self.call_option_rate(eval_date)?
                + self.put_csi * self.put_option_rate(eval_date)?)
        }
    }
}

impl CashFlow for DigitalCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.underlying.ex_coupon_date()
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for DigitalCoupon {
    fn nominal(&self) -> Real {
        self.underlying.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.underlying.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.underlying.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.underlying.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.underlying.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.rate_with_settings(eval_date, self.enforce_todays_historic_fixings)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for DigitalCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.underlying.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.underlying.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.underlying.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.underlying.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.underlying.gearing()
    }

    fn spread(&self) -> Spread {
        self.underlying.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.underlying.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.underlying.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.underlying.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.underlying.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.underlying.pricer()
    }
}

/// Digital IBOR coupon (`QuantLib::DigitalIborCoupon`).
#[derive(Debug)]
pub struct DigitalIborCoupon(DigitalCoupon);

impl DigitalIborCoupon {
    /// Creates a `DigitalIborCoupon` wrapping an [`IborCoupon`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        underlying: Arc<IborCoupon>,
        call_strike: Option<Rate>,
        call_position: Position,
        is_call_atm_included: bool,
        call_digital_payoff: Option<Rate>,
        put_strike: Option<Rate>,
        put_position: Position,
        is_put_atm_included: bool,
        put_digital_payoff: Option<Rate>,
        replication: DigitalReplication,
        naked_option: bool,
    ) -> Result<Self> {
        Ok(Self(DigitalCoupon::new(
            underlying,
            call_strike,
            call_position,
            is_call_atm_included,
            call_digital_payoff,
            put_strike,
            put_position,
            is_put_atm_included,
            put_digital_payoff,
            replication,
            naked_option,
        )?))
    }

    /// Borrows the inner [`DigitalCoupon`].
    #[inline]
    pub const fn inner(&self) -> &DigitalCoupon {
        &self.0
    }
}

impl std::ops::Deref for DigitalIborCoupon {
    type Target = DigitalCoupon;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl CashFlow for DigitalIborCoupon {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.0.ex_coupon_date()
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for DigitalIborCoupon {
    fn nominal(&self) -> Real {
        self.0.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.0.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.0.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.0.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.0.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.0.rate(eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        self.0.accrued_amount(d, eval_date)
    }
}

impl FloatingRateCoupon for DigitalIborCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.0.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.0.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.0.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.0.gearing()
    }

    fn spread(&self) -> Spread {
        self.0.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.0.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.0.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.0.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.0.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.0.pricer()
    }
}

/// Digital CMS coupon (`QuantLib::DigitalCmsCoupon`).
#[derive(Debug)]
pub struct DigitalCmsCoupon(DigitalCoupon);

impl DigitalCmsCoupon {
    /// Creates a `DigitalCmsCoupon` wrapping a [`CmsCoupon`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        underlying: Arc<CmsCoupon>,
        call_strike: Option<Rate>,
        call_position: Position,
        is_call_atm_included: bool,
        call_digital_payoff: Option<Rate>,
        put_strike: Option<Rate>,
        put_position: Position,
        is_put_atm_included: bool,
        put_digital_payoff: Option<Rate>,
        replication: DigitalReplication,
        naked_option: bool,
    ) -> Result<Self> {
        Ok(Self(DigitalCoupon::new(
            underlying,
            call_strike,
            call_position,
            is_call_atm_included,
            call_digital_payoff,
            put_strike,
            put_position,
            is_put_atm_included,
            put_digital_payoff,
            replication,
            naked_option,
        )?))
    }

    /// Borrows the inner [`DigitalCoupon`].
    #[inline]
    pub const fn inner(&self) -> &DigitalCoupon {
        &self.0
    }
}

impl std::ops::Deref for DigitalCmsCoupon {
    type Target = DigitalCoupon;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl CashFlow for DigitalCmsCoupon {
    fn date(&self) -> Date {
        self.0.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        self.0.amount(eval_date)
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.0.ex_coupon_date()
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for DigitalCmsCoupon {
    fn nominal(&self) -> Real {
        self.0.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.0.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.0.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.0.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.0.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.0.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        self.0.rate(eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        self.0.accrued_amount(d, eval_date)
    }
}

impl FloatingRateCoupon for DigitalCmsCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        self.0.index()
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.0.index_arc()
    }

    fn fixing_days(&self) -> Natural {
        self.0.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.0.fixing_date()
    }

    fn gearing(&self) -> Real {
        self.0.gearing()
    }

    fn spread(&self) -> Spread {
        self.0.spread()
    }

    fn is_in_arrears(&self) -> bool {
        self.0.is_in_arrears()
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.0.fixing_convention()
    }

    fn convexity_adjustment(&self, eval_date: Date) -> Result<Rate> {
        self.0.convexity_adjustment(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        self.0.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.0.pricer()
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "mirrors QuantLib C++ FloatingDigitalLeg"
)]
pub(crate) fn build_digital_leg<FMake>(
    schedule: &Schedule,
    notionals: &[Real],
    default_fixing_days: Natural,
    payment_day_counter: &DayCounter,
    payment_adjustment: BusinessDayConvention,
    fixing_days: &[Option<Natural>],
    gearings: &[Real],
    spreads: &[Spread],
    call_strikes: &[Option<Rate>],
    put_strikes: &[Option<Rate>],
    mut make_digital: FMake,
) -> Result<Leg>
where
    FMake: FnMut(
        usize,
        Date,
        Real,
        Date,
        Date,
        Natural,
        Real,
        Spread,
        Date,
        Date,
    ) -> Result<Arc<dyn CashFlow>>,
{
    ql_require!(schedule.len() >= 2, "schedule has fewer than 2 dates");
    let n = schedule.len() - 1;
    ql_require!(!notionals.is_empty(), "no notional given");
    ql_require!(
        notionals.len() <= n,
        "too many nominals ({}), only {} required",
        notionals.len(),
        n
    );
    ql_require!(
        gearings.len() <= n,
        "too many gearings ({}), only {} required",
        gearings.len(),
        n
    );
    ql_require!(
        spreads.len() <= n,
        "too many spreads ({}), only {} required",
        spreads.len(),
        n
    );
    ql_require!(
        call_strikes.len() <= n,
        "too many call rates ({}), only {} required",
        call_strikes.len(),
        n
    );
    ql_require!(
        put_strikes.len() <= n,
        "too many put rates ({}), only {} required",
        put_strikes.len(),
        n
    );

    let mut leg = Vec::with_capacity(n);
    let calendar = schedule.calendar();
    for i in 0..n {
        let start = schedule.date(i)?;
        let end = schedule.date(i + 1)?;
        let payment_date = calendar.adjust(end, payment_adjustment);
        let (ref_start, ref_end) = schedule_ref_dates(schedule, i, n, start, end)?;
        let gearing = vec_get(gearings, i, 1.0);
        let nominal = vec_get(notionals, i, 1.0);
        if gearing == 0.0 {
            leg.push(Arc::new(FixedRateCoupon::new(
                payment_date,
                nominal,
                vec_get(spreads, i, 1.0),
                payment_day_counter.clone(),
                start,
                end,
                Some(ref_start),
                Some(ref_end),
                None,
            )?) as Arc<dyn CashFlow>);
        } else {
            let f_days = vec_get_opt(fixing_days, i).unwrap_or(default_fixing_days);
            let spread = vec_get(spreads, i, 0.0);
            leg.push(make_digital(
                i,
                payment_date,
                nominal,
                start,
                end,
                f_days,
                gearing,
                spread,
                ref_start,
                ref_end,
            )?);
        }
    }
    Ok(leg)
}

/// Builder for a sequence of [`DigitalIborCoupon`]s (`QuantLib::DigitalIborLeg`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ DigitalIborLeg builder flags"
)]
pub struct DigitalIborLeg {
    schedule: Schedule,
    index: Arc<IborIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    in_arrears: bool,
    call_strikes: Vec<Option<Rate>>,
    call_payoffs: Vec<Option<Rate>>,
    long_call_option: Position,
    call_atm: bool,
    put_strikes: Vec<Option<Rate>>,
    put_payoffs: Vec<Option<Rate>>,
    long_put_option: Position,
    put_atm: bool,
    replication: DigitalReplication,
    naked_option: bool,
}

impl std::fmt::Debug for DigitalIborLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DigitalIborLeg")
            .field("index", &self.index.name())
            .field("in_arrears", &self.in_arrears)
            .field("naked_option", &self.naked_option)
            .finish_non_exhaustive()
    }
}

impl DigitalIborLeg {
    /// Creates a `DigitalIborLeg` builder.
    pub fn new(schedule: Schedule, index: Arc<IborIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            in_arrears: false,
            call_strikes: Vec::new(),
            call_payoffs: Vec::new(),
            long_call_option: Position::Long,
            call_atm: false,
            put_strikes: Vec::new(),
            put_payoffs: Vec::new(),
            long_put_option: Position::Long,
            put_atm: false,
            replication: DigitalReplication::default(),
            naked_option: false,
        }
    }

    /// Sets a uniform notional.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-period notionals.
    #[must_use]
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Sets the payment day counter.
    #[must_use]
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = Some(dc);
        self
    }

    /// Sets the payment adjustment convention.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, conv: BusinessDayConvention) -> Self {
        self.payment_adjustment = conv;
        self
    }

    /// Sets uniform fixing days.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![Some(fixing_days)];
        self
    }

    /// Sets per-period fixing days.
    #[must_use]
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform gearing.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Sets per-period gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Sets a uniform spread.
    #[must_use]
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread];
        self
    }

    /// Sets per-period spreads.
    #[must_use]
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// Sets whether coupons fix in arrears.
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets a uniform call strike.
    #[must_use]
    pub fn with_call_strike(mut self, strike: Rate) -> Self {
        self.call_strikes = vec![Some(strike)];
        self
    }

    /// Sets per-period call strikes.
    #[must_use]
    pub fn with_call_strikes(mut self, strikes: Vec<Rate>) -> Self {
        self.call_strikes = strikes.into_iter().map(Some).collect();
        self
    }

    /// Sets the call option position.
    #[must_use]
    pub const fn with_long_call_option(mut self, pos: Position) -> Self {
        self.long_call_option = pos;
        self
    }

    /// Sets whether ATM call payoff is included.
    #[must_use]
    pub const fn with_call_atm(mut self, flag: bool) -> Self {
        self.call_atm = flag;
        self
    }

    /// Sets a uniform cash-or-nothing call payoff.
    #[must_use]
    pub fn with_call_payoff(mut self, payoff: Rate) -> Self {
        self.call_payoffs = vec![Some(payoff)];
        self
    }

    /// Sets per-period cash-or-nothing call payoffs.
    #[must_use]
    pub fn with_call_payoffs(mut self, payoffs: Vec<Rate>) -> Self {
        self.call_payoffs = payoffs.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform put strike.
    #[must_use]
    pub fn with_put_strike(mut self, strike: Rate) -> Self {
        self.put_strikes = vec![Some(strike)];
        self
    }

    /// Sets per-period put strikes.
    #[must_use]
    pub fn with_put_strikes(mut self, strikes: Vec<Rate>) -> Self {
        self.put_strikes = strikes.into_iter().map(Some).collect();
        self
    }

    /// Sets the put option position.
    #[must_use]
    pub const fn with_long_put_option(mut self, pos: Position) -> Self {
        self.long_put_option = pos;
        self
    }

    /// Sets whether ATM put payoff is included.
    #[must_use]
    pub const fn with_put_atm(mut self, flag: bool) -> Self {
        self.put_atm = flag;
        self
    }

    /// Sets a uniform cash-or-nothing put payoff.
    #[must_use]
    pub fn with_put_payoff(mut self, payoff: Rate) -> Self {
        self.put_payoffs = vec![Some(payoff)];
        self
    }

    /// Sets per-period cash-or-nothing put payoffs.
    #[must_use]
    pub fn with_put_payoffs(mut self, payoffs: Vec<Rate>) -> Self {
        self.put_payoffs = payoffs.into_iter().map(Some).collect();
        self
    }

    /// Sets the digital option replication specification.
    #[must_use]
    pub const fn with_replication(mut self, replication: DigitalReplication) -> Self {
        self.replication = replication;
        self
    }

    /// Sets whether the underlying coupon rate is excluded (`nakedOption`).
    #[must_use]
    pub const fn with_naked_option(mut self, naked: bool) -> Self {
        self.naked_option = naked;
        self
    }

    /// Builds the digital IBOR [`Leg`].
    pub fn build(self) -> Result<Leg> {
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());
        build_digital_leg(
            &self.schedule,
            &self.notionals,
            self.index.fixing_days(),
            &pay_dc,
            self.payment_adjustment,
            &self.fixing_days,
            &self.gearings,
            &self.spreads,
            &self.call_strikes,
            &self.put_strikes,
            |i, pay_date, nom, start, end, f_days, gearing, spread, ref_start, ref_end| {
                let underlying = Arc::new(IborCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.index.clone(),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    None,
                    BusinessDayConvention::Preceding,
                )?);
                let cpn = DigitalIborCoupon::new(
                    underlying,
                    vec_get_opt(&self.call_strikes, i),
                    self.long_call_option,
                    self.call_atm,
                    vec_get_opt(&self.call_payoffs, i),
                    vec_get_opt(&self.put_strikes, i),
                    self.long_put_option,
                    self.put_atm,
                    vec_get_opt(&self.put_payoffs, i),
                    self.replication,
                    self.naked_option,
                )?;
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
        )
    }
}

/// Builder for a sequence of [`DigitalCmsCoupon`]s (`QuantLib::DigitalCmsLeg`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ DigitalCmsLeg builder flags"
)]
pub struct DigitalCmsLeg {
    schedule: Schedule,
    index: Arc<SwapIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    in_arrears: bool,
    call_strikes: Vec<Option<Rate>>,
    call_payoffs: Vec<Option<Rate>>,
    long_call_option: Position,
    call_atm: bool,
    put_strikes: Vec<Option<Rate>>,
    put_payoffs: Vec<Option<Rate>>,
    long_put_option: Position,
    put_atm: bool,
    replication: DigitalReplication,
    naked_option: bool,
}

impl std::fmt::Debug for DigitalCmsLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DigitalCmsLeg")
            .field("index", &self.index.name())
            .field("in_arrears", &self.in_arrears)
            .field("naked_option", &self.naked_option)
            .finish_non_exhaustive()
    }
}

impl DigitalCmsLeg {
    /// Creates a `DigitalCmsLeg` builder.
    pub fn new(schedule: Schedule, index: Arc<SwapIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            in_arrears: false,
            call_strikes: Vec::new(),
            call_payoffs: Vec::new(),
            long_call_option: Position::Long,
            call_atm: false,
            put_strikes: Vec::new(),
            put_payoffs: Vec::new(),
            long_put_option: Position::Long,
            put_atm: false,
            replication: DigitalReplication::default(),
            naked_option: false,
        }
    }

    /// Sets a uniform notional.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-period notionals.
    #[must_use]
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Sets the payment day counter.
    #[must_use]
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = Some(dc);
        self
    }

    /// Sets the payment adjustment convention.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, conv: BusinessDayConvention) -> Self {
        self.payment_adjustment = conv;
        self
    }

    /// Sets uniform fixing days.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![Some(fixing_days)];
        self
    }

    /// Sets per-period fixing days.
    #[must_use]
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform gearing.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Sets per-period gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Sets a uniform spread.
    #[must_use]
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread];
        self
    }

    /// Sets per-period spreads.
    #[must_use]
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// Sets whether coupons fix in arrears.
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets a uniform call strike.
    #[must_use]
    pub fn with_call_strike(mut self, strike: Rate) -> Self {
        self.call_strikes = vec![Some(strike)];
        self
    }

    /// Sets per-period call strikes.
    #[must_use]
    pub fn with_call_strikes(mut self, strikes: Vec<Rate>) -> Self {
        self.call_strikes = strikes.into_iter().map(Some).collect();
        self
    }

    /// Sets the call option position.
    #[must_use]
    pub const fn with_long_call_option(mut self, pos: Position) -> Self {
        self.long_call_option = pos;
        self
    }

    /// Sets whether ATM call payoff is included.
    #[must_use]
    pub const fn with_call_atm(mut self, flag: bool) -> Self {
        self.call_atm = flag;
        self
    }

    /// Sets a uniform cash-or-nothing call payoff.
    #[must_use]
    pub fn with_call_payoff(mut self, payoff: Rate) -> Self {
        self.call_payoffs = vec![Some(payoff)];
        self
    }

    /// Sets per-period cash-or-nothing call payoffs.
    #[must_use]
    pub fn with_call_payoffs(mut self, payoffs: Vec<Rate>) -> Self {
        self.call_payoffs = payoffs.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform put strike.
    #[must_use]
    pub fn with_put_strike(mut self, strike: Rate) -> Self {
        self.put_strikes = vec![Some(strike)];
        self
    }

    /// Sets per-period put strikes.
    #[must_use]
    pub fn with_put_strikes(mut self, strikes: Vec<Rate>) -> Self {
        self.put_strikes = strikes.into_iter().map(Some).collect();
        self
    }

    /// Sets the put option position.
    #[must_use]
    pub const fn with_long_put_option(mut self, pos: Position) -> Self {
        self.long_put_option = pos;
        self
    }

    /// Sets whether ATM put payoff is included.
    #[must_use]
    pub const fn with_put_atm(mut self, flag: bool) -> Self {
        self.put_atm = flag;
        self
    }

    /// Sets a uniform cash-or-nothing put payoff.
    #[must_use]
    pub fn with_put_payoff(mut self, payoff: Rate) -> Self {
        self.put_payoffs = vec![Some(payoff)];
        self
    }

    /// Sets per-period cash-or-nothing put payoffs.
    #[must_use]
    pub fn with_put_payoffs(mut self, payoffs: Vec<Rate>) -> Self {
        self.put_payoffs = payoffs.into_iter().map(Some).collect();
        self
    }

    /// Sets the digital option replication specification.
    #[must_use]
    pub const fn with_replication(mut self, replication: DigitalReplication) -> Self {
        self.replication = replication;
        self
    }

    /// Sets whether the underlying coupon rate is excluded (`nakedOption`).
    #[must_use]
    pub const fn with_naked_option(mut self, naked: bool) -> Self {
        self.naked_option = naked;
        self
    }

    /// Builds the digital CMS [`Leg`].
    pub fn build(self) -> Result<Leg> {
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());
        build_digital_leg(
            &self.schedule,
            &self.notionals,
            self.index.fixing_days(),
            &pay_dc,
            self.payment_adjustment,
            &self.fixing_days,
            &self.gearings,
            &self.spreads,
            &self.call_strikes,
            &self.put_strikes,
            |i, pay_date, nom, start, end, f_days, gearing, spread, ref_start, ref_end| {
                let underlying = Arc::new(CmsCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.index.clone(),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    None,
                    BusinessDayConvention::Preceding,
                )?);
                let cpn = DigitalCmsCoupon::new(
                    underlying,
                    vec_get_opt(&self.call_strikes, i),
                    self.long_call_option,
                    self.call_atm,
                    vec_get_opt(&self.call_payoffs, i),
                    vec_get_opt(&self.put_strikes, i),
                    self.long_put_option,
                    self.put_atm,
                    vec_get_opt(&self.put_payoffs, i),
                    self.replication,
                    self.naked_option,
                )?;
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
        )
    }
}
