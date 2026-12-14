//! Callable bonds (`ql/experimental/callablebonds/callablebond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlow;
use rustingale_core::{Real, Result, SimpleQuote, Size, Volatility, ql_require};
use rustingale_instruments::{
    Bond, BondPrice, Callability, CallabilityType, FixedRateBond, Instrument, PricingEngine,
    ZeroCouponBond, implied_volatility,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::yields::BondPriceType;
use rustingale_time::{Date, DayCounter, Frequency};

use super::black_callable_bond_engine::BlackCallableBondEngine;

/// A bond its issuer may call, or its holder may put back, on given dates
/// (`QuantLib::CallableBond`).
///
/// C++'s `CallableFixedRateBond` and `CallableZeroCouponBond` differ only
/// in how they are built: here [`Self::fixed_rate`] and
/// [`Self::zero_coupon`] add the calls and puts to a plain bond.
#[derive(Debug, Clone)]
pub struct CallableBond {
    bond: Bond,
    face_amount: Real,
    payment_day_counter: DayCounter,
    frequency: Frequency,
    callability: Vec<Callability>,
}

impl CallableBond {
    /// `bond` with the calls and puts in `callability`
    /// (`QuantLib::CallableFixedRateBond`).
    ///
    /// # Errors
    /// Returns an error if a call or put is after maturity or has a
    /// trigger.
    pub fn fixed_rate(bond: &FixedRateBond, callability: Vec<Callability>) -> Result<Self> {
        Self::new(
            bond.bond().clone(),
            bond.day_counter().clone(),
            bond.frequency(),
            callability,
        )
    }

    /// `bond` with the calls and puts in `callability`
    /// (`QuantLib::CallableZeroCouponBond`); `day_counter` measures its
    /// yield.
    ///
    /// # Errors
    /// Returns an error if a call or put is after maturity or has a
    /// trigger.
    pub fn zero_coupon(
        bond: &ZeroCouponBond,
        day_counter: DayCounter,
        callability: Vec<Callability>,
    ) -> Result<Self> {
        Self::new(
            bond.bond().clone(),
            day_counter,
            Frequency::Once,
            callability,
        )
    }

    fn new(
        bond: Bond,
        payment_day_counter: DayCounter,
        frequency: Frequency,
        callability: Vec<Callability>,
    ) -> Result<Self> {
        let last_option = callability.iter().map(Callability::date).max();
        ql_require!(
            last_option <= bond.maturity_date(),
            "bond cannot mature before last call/put date"
        );
        ql_require!(
            callability.iter().all(|c| c.trigger().is_none()),
            "callable bonds do not support soft calls"
        );
        let redemption = bond.redemption()?.amount(bond.redemption()?.date())?;
        ql_require!(
            redemption >= 0.0,
            "positive redemption required: {redemption} not allowed"
        );
        let face_amount = bond.notionals().first().copied().unwrap_or(0.0);
        Ok(Self {
            bond,
            face_amount,
            payment_day_counter,
            frequency,
            callability,
        })
    }

    /// The bond without its calls and puts.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// The face amount.
    pub const fn face_amount(&self) -> Real {
        self.face_amount
    }

    /// The day counter of the bond's yield.
    pub const fn payment_day_counter(&self) -> &DayCounter {
        &self.payment_day_counter
    }

    /// The coupon frequency; `Once` without coupons and `NoFrequency` for
    /// an arbitrary schedule.
    pub const fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// The calls and puts.
    pub fn callability(&self) -> &[Callability] {
        &self.callability
    }

    /// The volatility of the forward yield with which the Black engine on
    /// `discount_curve` matches `target_price`
    /// (`QuantLib::CallableBond::impliedVolatility`).
    ///
    /// # Errors
    /// Returns an error if the bond has expired, if the Black engine cannot
    /// price it or if no volatility between `min_vol` and `max_vol` matches.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ method")]
    pub fn implied_volatility(
        &self,
        target_price: BondPrice,
        discount_curve: &Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        ql_require!(!self.is_expired(evaluation_date)?, "instrument expired");
        let dirty = match target_price.price_type {
            BondPriceType::Dirty => target_price.amount,
            _ => target_price.amount + self.bond.accrued_amount(None, evaluation_date)?,
        };
        implied_volatility(
            dirty * self.face_amount / 100.0,
            accuracy,
            max_evaluations,
            min_vol,
            max_vol,
            |volatility| {
                let engine = BlackCallableBondEngine::with_constant_volatility(
                    Arc::new(SimpleQuote::new(volatility)),
                    Arc::clone(discount_curve),
                    evaluation_date,
                );
                Ok(engine.calculate(self)?.settlement_value)
            },
        )
    }
}

impl AsRef<Bond> for CallableBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for CallableBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}

/// A call or put still to come, at a dirty price.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DirtyCallability {
    /// The date.
    pub date: Date,
    /// The dirty price per 100 of face.
    pub price: Real,
    /// Call or put.
    pub callability_type: CallabilityType,
}

/// What an engine needs of a [`CallableBond`] at a settlement date
/// (`QuantLib::CallableBond::arguments`).
///
/// Each call or put keeps its own type. C++ looks the type up by position
/// in the full schedule, past dates included, while the prices cover only
/// the future dates: once a put has expired, the next call is priced as a
/// put.
#[derive(Debug, Clone, PartialEq)]
pub struct CallableBondArguments {
    /// The settlement date.
    pub settlement_date: Date,
    /// Dates of the coupons the buyer receives.
    pub coupon_dates: Vec<Date>,
    /// Amounts of the coupons the buyer receives.
    pub coupon_amounts: Vec<Real>,
    /// The face amount.
    pub face_amount: Real,
    /// The amount redeemed.
    pub redemption: Real,
    /// The date of the redemption.
    pub redemption_date: Date,
    /// The calls and puts after settlement.
    pub callability: Vec<DirtyCallability>,
}

impl CallableBondArguments {
    /// The arguments for pricing `bond` on `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the settlement date or an amount cannot be
    /// computed.
    pub fn new(bond: &CallableBond, evaluation_date: Date) -> Result<Self> {
        let plain = bond.bond();
        let settlement_date = plain.settlement_date(evaluation_date)?;
        let redemption = plain.redemption()?;
        let coupons = plain
            .cashflows()
            .split_last()
            .map_or(&[][..], |(_, rest)| rest);

        let mut coupon_dates = Vec::with_capacity(coupons.len());
        let mut coupon_amounts = Vec::with_capacity(coupons.len());
        for coupon in coupons {
            if is_received(&**coupon, settlement_date) {
                coupon_dates.push(coupon.date());
                coupon_amounts.push(coupon.amount(evaluation_date)?);
            }
        }

        let callability = bond
            .callability()
            .iter()
            .filter(|c| c.date() > settlement_date)
            .map(|c| {
                let price = c.price();
                let accrued = match price.price_type {
                    BondPriceType::Dirty => 0.0,
                    _ => contractual_accrued(plain, c.date(), evaluation_date)?,
                };
                Ok(DirtyCallability {
                    date: c.date(),
                    price: price.amount + accrued,
                    callability_type: c.callability_type(),
                })
            })
            .collect::<Result<_>>()?;

        Ok(Self {
            settlement_date,
            coupon_dates,
            coupon_amounts,
            face_amount: bond.face_amount(),
            redemption: redemption.amount(evaluation_date)?,
            redemption_date: redemption.date(),
            callability,
        })
    }
}

/// Whether a buyer settling on `settlement_date` receives `cash_flow`.
pub(super) fn is_received(cash_flow: &dyn CashFlow, settlement_date: Date) -> bool {
    cash_flow.date() > settlement_date && !cash_flow.trading_ex_coupon(settlement_date)
}

/// The accrued amount, per 100 of notional, paid on top of a clean call or
/// put price: from the last payment to `date` whether or not the coupon
/// trades ex, as the exercise follows the bond's terms and not the market's
/// convention.
fn contractual_accrued(bond: &Bond, date: Date, evaluation_date: Date) -> Result<Real> {
    let next = bond.cashflows().iter().find(|cf| cf.date() > date);
    let Some(coupon) = next.and_then(|cf| cf.as_coupon()) else {
        return Ok(0.0);
    };
    let mut accrued = coupon.accrued_amount(date, evaluation_date)?;
    if coupon.trading_ex_coupon(date) {
        accrued += coupon.amount(evaluation_date)?;
    }
    Ok(accrued / bond.notional(date) * 100.0)
}
