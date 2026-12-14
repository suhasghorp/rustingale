//! Legs of digital options on CMS spreads, matching
//! `ql/experimental/coupons/digitalcmsspreadcoupon.{hpp,cpp}`.

use super::CmsSpreadCoupon;
use crate::cashflow_vectors::vec_get_opt;
use crate::digital_coupon::build_digital_leg;
use crate::{CashFlow, DigitalCoupon, DigitalReplication, Leg};
use rustingale_core::{Natural, Position, Rate, Real, Result, Spread};
use rustingale_indexes::{Index, InterestRateIndex, SwapSpreadIndex};
use rustingale_time::{BusinessDayConvention, DayCounter, Schedule};
use std::fmt;
use std::sync::Arc;

/// The call or the put of a leg of digital coupons.
#[derive(Debug, Clone)]
struct DigitalOptions {
    strikes: Vec<Option<Rate>>,
    payoffs: Vec<Option<Rate>>,
    position: Position,
    pays_at_the_money: bool,
}

impl DigitalOptions {
    const NONE: Self = Self {
        strikes: Vec::new(),
        payoffs: Vec::new(),
        position: Position::Long,
        pays_at_the_money: false,
    };
}

/// Builder of a sequence of CMS-spread coupons with digital options
/// (`QuantLib::DigitalCmsSpreadLeg`).
///
/// Its coupons are [`DigitalCoupon`]s on [`CmsSpreadCoupon`]s; the C++ class
/// `DigitalCmsSpreadCoupon` adds nothing to them. Lists shorter than the
/// schedule are extended with their last value.
#[derive(Clone)]
pub struct DigitalCmsSpreadLeg {
    schedule: Schedule,
    index: Arc<SwapSpreadIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    in_arrears: bool,
    call: DigitalOptions,
    put: DigitalOptions,
    replication: DigitalReplication,
    naked_option: bool,
}

impl fmt::Debug for DigitalCmsSpreadLeg {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("DigitalCmsSpreadLeg")
            .field("index", &self.index.name())
            .field("call", &self.call)
            .field("put", &self.put)
            .field("naked_option", &self.naked_option)
            .finish_non_exhaustive()
    }
}

impl DigitalCmsSpreadLeg {
    /// Starts a leg on `schedule`; a notional must be given before building.
    #[must_use]
    pub fn new(schedule: Schedule, index: Arc<SwapSpreadIndex>) -> Self {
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
            call: DigitalOptions::NONE,
            put: DigitalOptions::NONE,
            replication: DigitalReplication::default(),
            naked_option: false,
        }
    }

    /// Sets the notionals, one per period.
    #[must_use]
    pub fn with_notionals(mut self, notionals: impl Into<Vec<Real>>) -> Self {
        self.notionals = notionals.into();
        self
    }

    /// Sets the day counter of the coupons; by default, that of the index.
    #[must_use]
    pub fn with_payment_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.payment_day_counter = Some(day_counter);
        self
    }

    /// Sets the convention adjusting the payment dates.
    #[must_use]
    pub const fn with_payment_adjustment(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_adjustment = convention;
        self
    }

    /// Sets the fixing days, one per period; by default, those of the index.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: impl Into<Vec<Natural>>) -> Self {
        self.fixing_days = fixing_days.into().into_iter().map(Some).collect();
        self
    }

    /// Sets the gearings, one per period.
    #[must_use]
    pub fn with_gearings(mut self, gearings: impl Into<Vec<Real>>) -> Self {
        self.gearings = gearings.into();
        self
    }

    /// Sets the spreads, one per period.
    #[must_use]
    pub fn with_spreads(mut self, spreads: impl Into<Vec<Spread>>) -> Self {
        self.spreads = spreads.into();
        self
    }

    /// Sets whether the coupons fix at the end of their period.
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Adds digital calls with these strikes, one per period.
    #[must_use]
    pub fn with_call_strikes(mut self, strikes: impl Into<Vec<Rate>>) -> Self {
        self.call.strikes = strikes.into().into_iter().map(Some).collect();
        self
    }

    /// Sets whether the calls are added to the coupon (long, the default) or
    /// subtracted.
    #[must_use]
    pub const fn with_call_position(mut self, position: Position) -> Self {
        self.call.position = position;
        self
    }

    /// Sets whether the calls pay when the rate fixes at the strike.
    #[must_use]
    pub const fn with_call_atm(mut self, flag: bool) -> Self {
        self.call.pays_at_the_money = flag;
        self
    }

    /// Sets the rates paid by the calls, one per period; by default they pay
    /// the coupon's own rate.
    #[must_use]
    pub fn with_call_payoffs(mut self, payoffs: impl Into<Vec<Rate>>) -> Self {
        self.call.payoffs = payoffs.into().into_iter().map(Some).collect();
        self
    }

    /// Adds digital puts with these strikes, one per period.
    #[must_use]
    pub fn with_put_strikes(mut self, strikes: impl Into<Vec<Rate>>) -> Self {
        self.put.strikes = strikes.into().into_iter().map(Some).collect();
        self
    }

    /// Sets whether the puts are added to the coupon (long, the default) or
    /// subtracted.
    #[must_use]
    pub const fn with_put_position(mut self, position: Position) -> Self {
        self.put.position = position;
        self
    }

    /// Sets whether the puts pay when the rate fixes at the strike.
    #[must_use]
    pub const fn with_put_atm(mut self, flag: bool) -> Self {
        self.put.pays_at_the_money = flag;
        self
    }

    /// Sets the rates paid by the puts, one per period; by default they pay
    /// the coupon's own rate.
    #[must_use]
    pub fn with_put_payoffs(mut self, payoffs: impl Into<Vec<Rate>>) -> Self {
        self.put.payoffs = payoffs.into().into_iter().map(Some).collect();
        self
    }

    /// Sets how call or put spreads replicate the digital options.
    #[must_use]
    pub const fn with_replication(mut self, replication: DigitalReplication) -> Self {
        self.replication = replication;
        self
    }

    /// Sets whether only the options are paid, without the coupon. They are
    /// paid with it unless asked: in C++ the flag has no initial value.
    #[must_use]
    pub const fn with_naked_option(mut self, flag: bool) -> Self {
        self.naked_option = flag;
        self
    }

    /// Builds the leg; its coupons have no pricer yet.
    ///
    /// # Errors
    ///
    /// Returns an error if no notional was given, a list is longer than the
    /// number of periods, or payoffs are given without strikes.
    pub fn build(self) -> Result<Leg> {
        let day_counter = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());
        build_digital_leg(
            &self.schedule,
            &self.notionals,
            self.index.fixing_days(),
            &day_counter,
            self.payment_adjustment,
            &self.fixing_days,
            &self.gearings,
            &self.spreads,
            &self.call.strikes,
            &self.put.strikes,
            |i, pay, nominal, start, end, days, gearing, spread, ref_start, ref_end| {
                let underlying = CmsSpreadCoupon::new(
                    pay,
                    nominal,
                    start,
                    end,
                    Some(days),
                    Arc::clone(&self.index),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(day_counter.clone()),
                    self.in_arrears,
                    None,
                    BusinessDayConvention::Preceding,
                )?;
                let coupon = DigitalCoupon::new(
                    Arc::new(underlying),
                    vec_get_opt(&self.call.strikes, i),
                    self.call.position,
                    self.call.pays_at_the_money,
                    vec_get_opt(&self.call.payoffs, i),
                    vec_get_opt(&self.put.strikes, i),
                    self.put.position,
                    self.put.pays_at_the_money,
                    vec_get_opt(&self.put.payoffs, i),
                    self.replication,
                    self.naked_option,
                )?;
                Ok(Arc::new(coupon) as Arc<dyn CashFlow>)
            },
        )
    }
}
