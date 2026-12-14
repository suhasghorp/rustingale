//! Convertible bonds (`ql/instruments/bonds/convertiblebonds.{hpp,cpp}`)
//! and their callability schedule (`ql/instruments/callabilityschedule.hpp`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FixedRateLeg, IborLeg, Leg};
use rustingale_core::{Compounding, Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::IborIndex;
use rustingale_time::{Date, DayCounter, Exercise, Frequency, Schedule};

use rustingale_termstructures::yields::BondPriceType;

use super::bond::{Bond, BondPrice};
use super::ex_coupon::ExCoupon;
use crate::instrument::Instrument;

/// Whether the issuer may call the bond or the holder may put it
/// (`QuantLib::Callability::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CallabilityType {
    /// The issuer may redeem the bond at the price.
    Call,
    /// The holder may sell the bond back at the price.
    Put,
}

/// A call or put of a bond at a price on a date (`QuantLib::Callability`),
/// or a call conditioned on a trigger (`QuantLib::SoftCallability`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Callability {
    price: BondPrice,
    kind: CallabilityType,
    date: Date,
    trigger: Option<Real>,
}

impl Callability {
    /// A call or put at `price` on `date`.
    pub const fn new(price: BondPrice, callability_type: CallabilityType, date: Date) -> Self {
        Self {
            price,
            kind: callability_type,
            date,
            trigger: None,
        }
    }

    /// A call at `price` on `date` that the issuer may exercise only while
    /// the stock trades at or above `trigger` times the conversion price
    /// (`QuantLib::SoftCallability`).
    pub const fn soft(price: BondPrice, date: Date, trigger: Real) -> Self {
        Self {
            price,
            kind: CallabilityType::Call,
            date,
            trigger: Some(trigger),
        }
    }

    /// The call or put price.
    pub const fn price(&self) -> BondPrice {
        self.price
    }

    /// Call or put.
    pub const fn callability_type(&self) -> CallabilityType {
        self.kind
    }

    /// The date.
    pub const fn date(&self) -> Date {
        self.date
    }

    /// The trigger of a soft call.
    pub const fn trigger(&self) -> Option<Real> {
        self.trigger
    }
}

/// What every convertible bond is built from.
#[derive(Debug, Clone)]
pub struct ConvertibleBondTerms {
    /// When the holder may convert.
    pub exercise: Exercise,
    /// Shares received per bond on conversion.
    pub conversion_ratio: Real,
    /// Calls and puts, in date order.
    pub callability: Vec<Callability>,
    /// The issue date.
    pub issue_date: Date,
    /// Settlement days.
    pub settlement_days: Natural,
    /// The coupon schedule; its end is the maturity.
    pub schedule: Schedule,
    /// The redemption, per 100 of notional.
    pub redemption: Real,
}

impl ConvertibleBondTerms {
    /// Terms redeeming at 100 (C++'s default).
    pub const fn new(
        exercise: Exercise,
        conversion_ratio: Real,
        callability: Vec<Callability>,
        issue_date: Date,
        settlement_days: Natural,
        schedule: Schedule,
    ) -> Self {
        Self {
            exercise,
            conversion_ratio,
            callability,
            issue_date,
            settlement_days,
            schedule,
            redemption: 100.0,
        }
    }
}

/// A bond the holder may convert into shares, possibly callable or
/// puttable (`QuantLib::ConvertibleBond` and its zero-coupon, fixed-coupon
/// and floating-rate subclasses).
///
/// The notional is 100, as in C++. The [`Bond`] it holds is the
/// underlying plain-vanilla bond: its yields and prices ignore conversion
/// and callability.
#[derive(Debug, Clone)]
pub struct ConvertibleBond {
    bond: Bond,
    exercise: Exercise,
    conversion_ratio: Real,
    callability: Vec<Callability>,
    redemption: Real,
}

/// What a convertible-bond engine prices (`ConvertibleBond::arguments`):
/// the callabilities after settlement, with clean prices made dirty.
#[derive(Clone)]
pub struct ConvertibleBondArguments {
    /// When the holder may convert.
    pub exercise: Exercise,
    /// Shares received per bond on conversion.
    pub conversion_ratio: Real,
    /// The calls and puts after settlement, at dirty prices.
    pub callabilities: Vec<Callability>,
    /// All cash flows, the redemption last.
    pub cashflows: Leg,
    /// The issue date.
    pub issue_date: Date,
    /// The settlement date.
    pub settlement_date: Date,
    /// Settlement days.
    pub settlement_days: Natural,
    /// The redemption, per 100 of notional.
    pub redemption: Real,
}

/// The notional C++ forces on every convertible bond.
const NOTIONAL: Real = 100.0;

impl ConvertibleBond {
    fn with_bond(terms: ConvertibleBondTerms, bond: Bond) -> Result<Self> {
        ql_require!(
            terms.conversion_ratio > 0.0,
            "positive conversion ratio required: {} not allowed",
            terms.conversion_ratio
        );
        ql_require!(
            terms.redemption >= 0.0,
            "positive redemption required: {} not allowed",
            terms.redemption
        );
        Ok(Self {
            bond,
            exercise: terms.exercise,
            conversion_ratio: terms.conversion_ratio,
            callability: terms.callability,
            redemption: terms.redemption,
        })
    }

    /// The maturity, after checking that no callability follows it.
    fn maturity(terms: &ConvertibleBondTerms) -> Result<Date> {
        let maturity = terms.schedule.end_date()?;
        if let Some(last) = terms.callability.last() {
            ql_require!(
                last.date() <= maturity,
                "last callability date ({}) later than maturity ({maturity})",
                last.date()
            );
        }
        Ok(maturity)
    }

    /// A convertible paying only its redemption at maturity
    /// (`QuantLib::ConvertibleZeroCouponBond`).
    ///
    /// # Errors
    /// Returns an error if a callability follows the maturity, or the
    /// conversion ratio or redemption is out of range.
    pub fn zero_coupon(terms: ConvertibleBondTerms) -> Result<Self> {
        let maturity = Self::maturity(&terms)?;
        let bond = Bond::single_redemption(
            terms.settlement_days,
            terms.schedule.calendar().clone(),
            Some(terms.issue_date),
            maturity,
            NOTIONAL,
            terms.redemption,
            maturity,
        )?;
        Self::with_bond(terms, bond)
    }

    /// A convertible paying fixed coupons
    /// (`QuantLib::ConvertibleFixedCouponBond`); payments follow the
    /// schedule's convention.
    ///
    /// # Errors
    /// Returns an error if a callability follows the maturity, the
    /// conversion ratio or redemption is out of range, or the coupons
    /// cannot be built (a fixed-rate ex-coupon period needs a calendar).
    pub fn fixed_coupon(
        terms: ConvertibleBondTerms,
        coupons: &[Rate],
        day_counter: DayCounter,
        ex_coupon: Option<ExCoupon>,
    ) -> Result<Self> {
        let maturity = Self::maturity(&terms)?;
        let mut leg = FixedRateLeg::new(terms.schedule.clone())
            .with_notionals(vec![NOTIONAL])
            .with_coupon_rates(coupons, day_counter, Compounding::Simple, Frequency::Annual)?
            .with_payment_adjustment(terms.schedule.business_day_convention());
        if let Some(ex) = ex_coupon {
            let calendar = ex
                .calendar
                .ok_or_else(|| QlError::InvalidArgument("no ex-coupon calendar given".into()))?;
            leg = leg.with_ex_coupon_period(ex.period, calendar, ex.convention, ex.end_of_month);
        }
        let bond = Self::coupon_bond(&terms, maturity, leg.build()?)?;
        Self::with_bond(terms, bond)
    }

    /// A convertible paying Ibor coupons
    /// (`QuantLib::ConvertibleFloatingRateBond`); payments follow the
    /// schedule's convention, and `day_counter` is the coupons' payment day
    /// counter.
    ///
    /// # Errors
    /// Returns an error if a callability follows the maturity, the
    /// conversion ratio or redemption is out of range, or the coupons
    /// cannot be built.
    pub fn floating_rate(
        terms: ConvertibleBondTerms,
        index: Arc<IborIndex>,
        fixing_days: Natural,
        spreads: Vec<Spread>,
        day_counter: DayCounter,
        ex_coupon: Option<ExCoupon>,
    ) -> Result<Self> {
        let maturity = Self::maturity(&terms)?;
        let mut leg = IborLeg::new(terms.schedule.clone(), index)
            .with_payment_day_counter(day_counter)
            .with_notionals(vec![NOTIONAL])
            .with_payment_adjustment(terms.schedule.business_day_convention())
            .with_fixing_days(fixing_days)
            .with_spreads(spreads);
        if let Some(ex) = ex_coupon {
            // C++'s empty calendar: the schedule's
            let calendar = ex
                .calendar
                .unwrap_or_else(|| terms.schedule.calendar().clone());
            leg = leg.with_ex_coupon_period(ex.period, calendar, ex.convention, ex.end_of_month);
        }
        let bond = Self::coupon_bond(&terms, maturity, leg.build()?)?;
        Self::with_bond(terms, bond)
    }

    fn coupon_bond(terms: &ConvertibleBondTerms, maturity: Date, coupons: Leg) -> Result<Bond> {
        let bond = Bond::from_coupons(
            terms.settlement_days,
            terms.schedule.calendar().clone(),
            Some(terms.issue_date),
            maturity,
            coupons,
            &[terms.redemption],
        )?;
        ql_require!(
            bond.redemptions().len() == 1,
            "multiple redemptions created"
        );
        Ok(bond)
    }

    /// The underlying plain-vanilla bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// When the holder may convert.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Shares received per bond on conversion.
    pub const fn conversion_ratio(&self) -> Real {
        self.conversion_ratio
    }

    /// The calls and puts.
    pub fn callability(&self) -> &[Callability] {
        &self.callability
    }

    /// The redemption, per 100 of notional.
    pub const fn redemption(&self) -> Real {
        self.redemption
    }

    /// What an engine prices as of `evaluation_date`
    /// (`ConvertibleBond::setupArguments`): the callabilities after the
    /// settlement date, clean prices turned dirty with the accrued amount
    /// on the callability date.
    ///
    /// # Errors
    /// Returns an error if the settlement date or an accrued amount cannot
    /// be computed.
    pub fn arguments(&self, evaluation_date: Date) -> Result<ConvertibleBondArguments> {
        let settlement_date = self.bond.settlement_date(evaluation_date)?;
        let mut callabilities = Vec::with_capacity(self.callability.len());
        for callability in &self.callability {
            if callability.date() <= settlement_date {
                continue;
            }
            let mut price = callability.price();
            if price.price_type == BondPriceType::Clean {
                price = BondPrice::dirty(
                    price.amount
                        + self
                            .bond
                            .accrued_amount(Some(callability.date()), evaluation_date)?,
                );
            }
            callabilities.push(Callability {
                price,
                ..*callability
            });
        }
        let cashflows = self.bond.cashflows().clone();
        ql_require!(!cashflows.is_empty(), "no cashflows given");
        Ok(ConvertibleBondArguments {
            exercise: self.exercise.clone(),
            conversion_ratio: self.conversion_ratio,
            callabilities,
            cashflows,
            issue_date: self
                .bond
                .issue_date()
                .ok_or_else(|| QlError::InvalidArgument("no issue date given".into()))?,
            settlement_date,
            settlement_days: self.bond.settlement_days(),
            redemption: self.redemption,
        })
    }
}

impl std::fmt::Debug for ConvertibleBondArguments {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ConvertibleBondArguments")
            .field("exercise", &self.exercise)
            .field("conversion_ratio", &self.conversion_ratio)
            .field("callabilities", &self.callabilities)
            .field("cashflows", &self.cashflows.len())
            .field("issue_date", &self.issue_date)
            .field("settlement_date", &self.settlement_date)
            .field("settlement_days", &self.settlement_days)
            .field("redemption", &self.redemption)
            .finish()
    }
}

impl ConvertibleBondArguments {
    /// Whether `flow` is paid after the settlement date
    /// (`hasOccurred(settlementDate, false)` negated).
    pub fn is_alive(&self, flow: &dyn CashFlow) -> bool {
        !flow.has_occurred(self.settlement_date, Some(false), None)
    }
}

impl AsRef<Bond> for ConvertibleBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Self> for ConvertibleBond {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Instrument for ConvertibleBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
