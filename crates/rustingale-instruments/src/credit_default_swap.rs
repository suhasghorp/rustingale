//! Credit default swap (`ql/instruments/creditdefaultswap.{hpp,cpp}`,
//! `ql/instruments/claim.{hpp,cpp}` and `ql/instruments/makecds.{hpp,cpp}`).

use std::any::Any;
use std::fmt::Debug;
use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon, FixedRateCoupon, FixedRateLeg, SimpleCashFlow};
use rustingale_core::{Compounding, Natural, QlError, Rate, Real, Result, ql_require};
use rustingale_time::calendars::weekends_only::WeekendsOnly;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Period,
    Schedule, TimeUnit, cds_maturity,
};

use crate::bonds::Bond;
use crate::instrument::{Instrument, InstrumentResults};

/// CDS protection buyer/seller side (`QuantLib::Protection::Side`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum ProtectionSide {
    /// Protection buyer (pays running/upfront premium, receives default protection).
    Buyer,
    /// Protection seller (receives running/upfront premium, pays default protection).
    Seller,
}

/// Engine used by CDS bootstrap helpers and implied rates (`QuantLib::CreditDefaultSwap::PricingModel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CdsPricingModel {
    /// Mid-point default approximation engine (`MidPointCdsEngine`).
    #[default]
    Midpoint,
    /// ISDA standard CDS engine (`IsdaCdsEngine`).
    Isda,
}

/// The amount paid on default (`QuantLib::Claim`).
pub trait Claim: Debug + Send + Sync {
    /// The amount paid if default happens on `default_date`, for `notional`
    /// and `recovery_rate`.
    ///
    /// # Errors
    /// Returns an error if the amount cannot be computed.
    fn amount(&self, default_date: Date, notional: Real, recovery_rate: Real) -> Result<Real>;

    /// The claim as [`Any`], for engines that accept some claims only.
    fn as_any(&self) -> &dyn Any;
}

/// The notional less the recovery (`QuantLib::FaceValueClaim`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FaceValueClaim;

impl Claim for FaceValueClaim {
    fn amount(&self, _default_date: Date, notional: Real, recovery_rate: Real) -> Result<Real> {
        Ok(notional * (1.0 - recovery_rate))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// The notional less the recovery and the reference bond's accrual
/// (`QuantLib::FaceValueAccrualClaim`).
#[derive(Debug, Clone)]
pub struct FaceValueAccrualClaim {
    reference_security: Arc<Bond>,
}

impl FaceValueAccrualClaim {
    /// Claim on `reference_security`.
    pub const fn new(reference_security: Arc<Bond>) -> Self {
        Self { reference_security }
    }
}

impl Claim for FaceValueAccrualClaim {
    fn amount(&self, default_date: Date, notional: Real, recovery_rate: Real) -> Result<Real> {
        let bond = &self.reference_security;
        let accrual =
            bond.accrued_amount(Some(default_date), default_date)? / bond.notional(default_date);
        Ok(notional * (1.0 - recovery_rate - accrual))
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// A credit default swap: a running premium (and possibly an upfront) paid
/// against the claim on default (`QuantLib::CreditDefaultSwap`).
///
/// Built with [`CreditDefaultSwap::builder`] from a premium schedule, or
/// with [`MakeCreditDefaultSwap`] on standard conventions. The premium leg
/// is fixed-rate coupons on the running spread; the upfront and, if
/// rebated, the accrued premium are paid on the cash settlement date.
#[derive(Debug, Clone)]
pub struct CreditDefaultSwap {
    side: ProtectionSide,
    notional: Real,
    upfront: Option<Rate>,
    running_spread: Rate,
    settles_accrual: bool,
    pays_at_default_time: bool,
    claim: Arc<dyn Claim>,
    protection_start: Date,
    trade_date: Date,
    cash_settlement_days: Natural,
    coupons: Vec<Arc<FixedRateCoupon>>,
    upfront_payment: SimpleCashFlow,
    accrual_rebate: Option<SimpleCashFlow>,
    maturity: Date,
}

/// Builds a [`CreditDefaultSwap`] (C++'s constructors and their defaults).
#[derive(Debug, Clone)]
#[must_use]
pub struct CreditDefaultSwapBuilder {
    side: ProtectionSide,
    notional: Real,
    upfront: Option<Rate>,
    running_spread: Rate,
    schedule: Schedule,
    payment_convention: BusinessDayConvention,
    day_counter: DayCounter,
    settles_accrual: bool,
    pays_at_default_time: bool,
    protection_start: Option<Date>,
    upfront_date: Option<Date>,
    claim: Option<Arc<dyn Claim>>,
    last_period_day_counter: Option<DayCounter>,
    rebates_accrual: bool,
    trade_date: Option<Date>,
    cash_settlement_days: Natural,
}

impl CreditDefaultSwapBuilder {
    /// An upfront of `upfront` (a fraction of the notional); without one
    /// the swap has no upfront (C++'s constructor without it).
    pub const fn with_upfront(mut self, upfront: Rate) -> Self {
        self.upfront = Some(upfront);
        self
    }

    /// Whether the accrued premium is paid on default (default true).
    pub const fn settles_accrual(mut self, settles_accrual: bool) -> Self {
        self.settles_accrual = settles_accrual;
        self
    }

    /// Whether default payments are due at default rather than at the end
    /// of the period (default true).
    pub const fn pays_at_default_time(mut self, pays_at_default_time: bool) -> Self {
        self.pays_at_default_time = pays_at_default_time;
        self
    }

    /// The first date on which a default triggers the protection (default
    /// the first schedule date).
    pub const fn with_protection_start(mut self, date: Date) -> Self {
        self.protection_start = Some(date);
        self
    }

    /// The date the upfront and the accrual rebate are paid (default the
    /// trade date plus the cash settlement days); only with an upfront, as
    /// in C++.
    pub const fn with_upfront_date(mut self, date: Date) -> Self {
        self.upfront_date = Some(date);
        self
    }

    /// The claim (default [`FaceValueClaim`]).
    pub fn with_claim(mut self, claim: Arc<dyn Claim>) -> Self {
        self.claim = Some(claim);
        self
    }

    /// The day counter of the last coupon (default the coupons' one).
    pub fn with_last_period_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.last_period_day_counter = Some(day_counter);
        self
    }

    /// Whether the seller rebates the premium accrued before the trade
    /// (default true).
    pub const fn rebates_accrual(mut self, rebates_accrual: bool) -> Self {
        self.rebates_accrual = rebates_accrual;
        self
    }

    /// The trade date (default deduced from the protection start and the
    /// schedule's rule).
    pub const fn with_trade_date(mut self, date: Date) -> Self {
        self.trade_date = Some(date);
        self
    }

    /// The business days from the trade date to cash settlement (default 3).
    pub const fn with_cash_settlement_days(mut self, days: Natural) -> Self {
        self.cash_settlement_days = days;
        self
    }

    /// The swap (C++'s constructor and `init`).
    ///
    /// # Errors
    /// Returns an error if the schedule is empty, the protection starts
    /// after the first accrual date (before the CDS Big Bang rules), or the
    /// cash settlement date is before the protection start.
    #[expect(clippy::too_many_lines, reason = "C++'s init, step by step")]
    pub fn build(self) -> Result<CreditDefaultSwap> {
        let schedule = &self.schedule;
        ql_require!(
            !schedule.is_empty(),
            "CreditDefaultSwap needs a non-empty schedule."
        );
        let first = schedule.date(0)?;
        let protection_start = self.protection_start.unwrap_or(first);
        let post_big_bang = matches!(
            schedule.rule(),
            Some(DateGenerationRule::CDS | DateGenerationRule::CDS2015)
        );
        if !post_big_bang {
            ql_require!(
                protection_start <= first,
                "protection can not start after accrual"
            );
        }

        let mut leg = FixedRateLeg::new(schedule.clone())
            .with_notional(self.notional)
            .with_coupon_rate(
                self.running_spread,
                self.day_counter.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(self.payment_convention);
        if let Some(dc) = self.last_period_day_counter {
            leg = leg.with_last_period_day_counter(dc);
        }
        let coupons = leg
            .build()?
            .into_iter()
            .map(|cf| {
                cf.as_any()
                    .downcast_ref::<FixedRateCoupon>()
                    .cloned()
                    .map(Arc::new)
                    .ok_or_else(|| QlError::InvalidArgument("fixed-rate coupon expected".into()))
            })
            .collect::<Result<Vec<_>>>()?;

        // the trade date, if not given
        let trade_date = self.trade_date.unwrap_or_else(|| {
            if post_big_bang {
                protection_start
            } else {
                protection_start - 1
            }
        });

        // the cash settlement date, if not given
        let upfront_date = match self.upfront_date {
            Some(d) => d,
            None => schedule.calendar().advance(
                trade_date,
                signed_days(self.cash_settlement_days)?,
                TimeUnit::Days,
                self.payment_convention,
                false,
            )?,
        };
        ql_require!(
            upfront_date >= protection_start,
            "The cash settlement date must not be before the protection start date."
        );
        let upfront_amount = self.upfront.map_or(0.0, |u| u * self.notional);
        let upfront_payment = SimpleCashFlow::new(upfront_amount, upfront_date)?;
        let maturity = schedule.dates()[schedule.len() - 1];

        // the accrual rebate, on the CDS Big Bang conventions
        let accrual_rebate = if self.rebates_accrual {
            let mut rebate = 0.0;
            let ref_date = trade_date + 1;
            if trade_date >= first {
                for (i, coupon) in coupons.iter().enumerate() {
                    let payment = coupon.date();
                    if ref_date > payment {
                        continue;
                    }
                    if ref_date == payment {
                        // the accrual is zero unless on the last coupon
                        rebate = if i < coupons.len() - 1 {
                            0.0
                        } else {
                            coupon.amount(ref_date)?
                        };
                    } else {
                        rebate = coupon.accrued_amount(ref_date, ref_date)?;
                    }
                    break;
                }
            }
            Some(SimpleCashFlow::new(rebate, upfront_date)?)
        } else {
            None
        };

        Ok(CreditDefaultSwap {
            side: self.side,
            notional: self.notional,
            upfront: self.upfront,
            running_spread: self.running_spread,
            settles_accrual: self.settles_accrual,
            pays_at_default_time: self.pays_at_default_time,
            claim: self.claim.unwrap_or_else(|| Arc::new(FaceValueClaim)),
            protection_start,
            trade_date,
            cash_settlement_days: self.cash_settlement_days,
            coupons,
            upfront_payment,
            accrual_rebate,
            maturity,
        })
    }
}

/// The settlement days as a signed count.
fn signed_days(days: Natural) -> Result<i32> {
    i32::try_from(days).map_err(|_| QlError::InvalidArgument("too many settlement days".into()))
}

impl CreditDefaultSwap {
    /// A builder for the swap of `side`, `notional` and running `spread`
    /// paid on `schedule`, with payments adjusted by `payment_convention`
    /// and accrual on `day_counter`.
    pub const fn builder(
        side: ProtectionSide,
        notional: Real,
        spread: Rate,
        schedule: Schedule,
        payment_convention: BusinessDayConvention,
        day_counter: DayCounter,
    ) -> CreditDefaultSwapBuilder {
        CreditDefaultSwapBuilder {
            side,
            notional,
            upfront: None,
            running_spread: spread,
            schedule,
            payment_convention,
            day_counter,
            settles_accrual: true,
            pays_at_default_time: true,
            protection_start: None,
            upfront_date: None,
            claim: None,
            last_period_day_counter: None,
            rebates_accrual: true,
            trade_date: None,
            cash_settlement_days: 3,
        }
    }

    /// The protection side.
    pub const fn side(&self) -> ProtectionSide {
        self.side
    }

    /// The notional.
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// The running spread.
    pub const fn running_spread(&self) -> Rate {
        self.running_spread
    }

    /// The upfront, as a fraction of the notional, if any.
    pub const fn upfront(&self) -> Option<Rate> {
        self.upfront
    }

    /// Whether the accrued premium is paid on default.
    pub const fn settles_accrual(&self) -> bool {
        self.settles_accrual
    }

    /// Whether default payments are due at default time.
    pub const fn pays_at_default_time(&self) -> bool {
        self.pays_at_default_time
    }

    /// Whether the accrued premium is rebated at settlement.
    pub const fn rebates_accrual(&self) -> bool {
        self.accrual_rebate.is_some()
    }

    /// The claim.
    pub fn claim(&self) -> &dyn Claim {
        self.claim.as_ref()
    }

    /// The premium coupons.
    pub fn coupons(&self) -> &[Arc<FixedRateCoupon>] {
        &self.coupons
    }

    /// The first date on which a default triggers the protection.
    pub const fn protection_start_date(&self) -> Date {
        self.protection_start
    }

    /// The end of the last accrual period.
    pub fn protection_end_date(&self) -> Date {
        self.coupons
            .last()
            .map_or(self.maturity, |c| c.accrual_end_date())
    }

    /// The last schedule date.
    pub const fn maturity(&self) -> Date {
        self.maturity
    }

    /// The upfront payment (zero without an upfront).
    pub const fn upfront_payment(&self) -> &SimpleCashFlow {
        &self.upfront_payment
    }

    /// The accrual rebate, if the premium accrued is rebated.
    pub const fn accrual_rebate(&self) -> Option<&SimpleCashFlow> {
        self.accrual_rebate.as_ref()
    }

    /// The trade date.
    pub const fn trade_date(&self) -> Date {
        self.trade_date
    }

    /// The business days from the trade date to cash settlement.
    pub const fn cash_settlement_days(&self) -> Natural {
        self.cash_settlement_days
    }
}

impl Instrument for CreditDefaultSwap {
    /// Expired when every premium coupon has been paid.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .coupons
            .iter()
            .all(|c| c.has_occurred(evaluation_date, None, None)))
    }
}

/// A credit default swap's values (`QuantLib::CreditDefaultSwap::results`).
/// The legs are signed for the swap's side.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct CreditDefaultSwapResults {
    /// The net present value.
    pub value: Real,
    /// The protection (default) leg.
    pub default_leg_npv: Real,
    /// The premium (coupon) leg.
    pub coupon_leg_npv: Real,
    /// The upfront payment.
    pub upfront_npv: Real,
    /// The accrual rebate.
    pub accrual_rebate_npv: Real,
    /// The running spread making the swap worth zero, if defined.
    pub fair_spread: Option<Rate>,
    /// The upfront making the swap worth zero, if defined.
    pub fair_upfront: Option<Rate>,
    /// The premium leg's value per basis point of spread, if defined.
    pub coupon_leg_bps: Option<Real>,
    /// The upfront's value per basis point, if defined.
    pub upfront_bps: Option<Real>,
}

impl CreditDefaultSwapResults {
    /// Results of an expired swap: all zero (C++ `setupExpired`).
    pub const fn expired() -> Self {
        Self {
            value: 0.0,
            default_leg_npv: 0.0,
            coupon_leg_npv: 0.0,
            upfront_npv: 0.0,
            accrual_rebate_npv: 0.0,
            fair_spread: Some(0.0),
            fair_upfront: Some(0.0),
            coupon_leg_bps: Some(0.0),
            upfront_bps: Some(0.0),
        }
    }

    /// The fair spread.
    ///
    /// # Errors
    /// Returns an error if it is not defined.
    pub fn fair_spread(&self) -> Result<Rate> {
        self.fair_spread
            .ok_or_else(|| QlError::MissingData("fair spread not available".into()))
    }

    /// The fair upfront.
    ///
    /// # Errors
    /// Returns an error if it is not defined.
    pub fn fair_upfront(&self) -> Result<Rate> {
        self.fair_upfront
            .ok_or_else(|| QlError::MissingData("fair upfront not available".into()))
    }

    /// The premium leg's BPS.
    ///
    /// # Errors
    /// Returns an error if it is not defined.
    pub fn coupon_leg_bps(&self) -> Result<Real> {
        self.coupon_leg_bps
            .ok_or_else(|| QlError::MissingData("coupon-leg BPS not available".into()))
    }

    /// The upfront's BPS.
    ///
    /// # Errors
    /// Returns an error if it is not defined.
    pub fn upfront_bps(&self) -> Result<Real> {
        self.upfront_bps
            .ok_or_else(|| QlError::MissingData("upfront BPS not available".into()))
    }
}

impl InstrumentResults for CreditDefaultSwapResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// How the premium schedule is given to [`MakeCreditDefaultSwap`].
#[derive(Debug, Clone)]
enum CdsTerm {
    Tenor(Period),
    TermDate(Date),
    Schedule(Schedule),
}

/// Builds a standard credit default swap (`QuantLib::MakeCreditDefaultSwap`):
/// protection bought on a notional of 1, quarterly premium on the CDS date
/// rule, Act/360 accrual (Act/360 including the last day in the last
/// period), settled three weekdays after the trade date, which is the
/// evaluation date unless given.
#[derive(Debug, Clone)]
#[must_use]
pub struct MakeCreditDefaultSwap {
    term: CdsTerm,
    running_spread: Rate,
    evaluation_date: Date,
    side: ProtectionSide,
    nominal: Real,
    upfront_rate: Real,
    coupon_tenor: Period,
    rule: DateGenerationRule,
    convention: BusinessDayConvention,
    day_counter: DayCounter,
    settles_accrual: bool,
    pays_at_default_time: bool,
    protection_start: Option<Date>,
    upfront_date: Option<Date>,
    claim: Option<Arc<dyn Claim>>,
    last_period_day_counter: DayCounter,
    rebates_accrual: bool,
    trade_date: Option<Date>,
    cash_settlement_days: Natural,
}

impl MakeCreditDefaultSwap {
    fn with_term(term: CdsTerm, running_spread: Rate, evaluation_date: Date) -> Self {
        Self {
            term,
            running_spread,
            evaluation_date,
            side: ProtectionSide::Buyer,
            nominal: 1.0,
            upfront_rate: 0.0,
            coupon_tenor: Period::new(3, TimeUnit::Months),
            rule: DateGenerationRule::CDS,
            convention: BusinessDayConvention::Following,
            day_counter: DayCounter::new(Actual360::new()),
            settles_accrual: true,
            pays_at_default_time: true,
            protection_start: None,
            upfront_date: None,
            claim: None,
            last_period_day_counter: DayCounter::new(Actual360::with_include_last_day(true)),
            rebates_accrual: true,
            trade_date: None,
            cash_settlement_days: 3,
        }
    }

    /// A swap of `tenor` from the trade date (on the CDS rules, to the
    /// standard maturity).
    pub fn from_tenor(tenor: Period, running_spread: Rate, evaluation_date: Date) -> Self {
        Self::with_term(CdsTerm::Tenor(tenor), running_spread, evaluation_date)
    }

    /// A swap ending on `term_date`.
    pub fn from_term_date(term_date: Date, running_spread: Rate, evaluation_date: Date) -> Self {
        Self::with_term(
            CdsTerm::TermDate(term_date),
            running_spread,
            evaluation_date,
        )
    }

    /// A swap paying on `schedule`.
    pub fn from_schedule(schedule: Schedule, running_spread: Rate, evaluation_date: Date) -> Self {
        Self::with_term(CdsTerm::Schedule(schedule), running_spread, evaluation_date)
    }

    /// The protection side (default buyer).
    pub const fn with_side(mut self, side: ProtectionSide) -> Self {
        self.side = side;
        self
    }

    /// The notional (default 1).
    pub const fn with_nominal(mut self, nominal: Real) -> Self {
        self.nominal = nominal;
        self
    }

    /// The upfront rate (default 0).
    pub const fn with_upfront_rate(mut self, upfront_rate: Real) -> Self {
        self.upfront_rate = upfront_rate;
        self
    }

    /// The premium period (default 3 months).
    pub const fn with_coupon_tenor(mut self, tenor: Period) -> Self {
        self.coupon_tenor = tenor;
        self
    }

    /// The schedule's date generation rule (default CDS).
    pub const fn with_date_generation_rule(mut self, rule: DateGenerationRule) -> Self {
        self.rule = rule;
        self
    }

    /// The payment convention (default Following).
    pub const fn with_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.convention = convention;
        self
    }

    /// The accrual day counter (default Act/360).
    pub fn with_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.day_counter = day_counter;
        self
    }

    /// Whether the accrued premium is paid on default (default true).
    pub const fn settle_accrual(mut self, b: bool) -> Self {
        self.settles_accrual = b;
        self
    }

    /// Whether default payments are due at default time (default true).
    pub const fn pay_at_default_time(mut self, b: bool) -> Self {
        self.pays_at_default_time = b;
        self
    }

    /// The protection start.
    pub const fn with_protection_start(mut self, date: Date) -> Self {
        self.protection_start = Some(date);
        self
    }

    /// The cash settlement date.
    pub const fn with_upfront_date(mut self, date: Date) -> Self {
        self.upfront_date = Some(date);
        self
    }

    /// The claim (default [`FaceValueClaim`]).
    pub fn with_claim(mut self, claim: Arc<dyn Claim>) -> Self {
        self.claim = Some(claim);
        self
    }

    /// The last period's day counter (default Act/360 including the last
    /// day).
    pub fn with_last_period_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.last_period_day_counter = day_counter;
        self
    }

    /// Whether the accrued premium is rebated (default true).
    pub const fn rebate_accrual(mut self, b: bool) -> Self {
        self.rebates_accrual = b;
        self
    }

    /// The trade date (default the evaluation date).
    pub const fn with_trade_date(mut self, date: Date) -> Self {
        self.trade_date = Some(date);
        self
    }

    /// The cash settlement days (default 3).
    pub const fn with_cash_settlement_days(mut self, days: Natural) -> Self {
        self.cash_settlement_days = days;
        self
    }

    /// The swap.
    ///
    /// # Errors
    /// Returns an error if the schedule or the swap cannot be built.
    pub fn build(self) -> Result<CreditDefaultSwap> {
        let weekends = Calendar::new(WeekendsOnly::new());
        let trade_date = self.trade_date.unwrap_or(self.evaluation_date);
        let upfront_date = match self.upfront_date {
            Some(d) => d,
            None => weekends.advance(
                trade_date,
                signed_days(self.cash_settlement_days)?,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?,
        };
        let protection_start = match (self.protection_start, &self.term) {
            (Some(d), _) => d,
            (None, CdsTerm::Schedule(s)) => s.date(0)?,
            (None, _) => {
                if matches!(
                    self.rule,
                    DateGenerationRule::CDS2015 | DateGenerationRule::CDS
                ) {
                    trade_date
                } else {
                    trade_date + 1
                }
            }
        };
        let schedule = match self.term {
            CdsTerm::Schedule(s) => s,
            CdsTerm::Tenor(_) | CdsTerm::TermDate(_) => {
                let end = match self.term {
                    CdsTerm::Tenor(tenor) => {
                        if matches!(
                            self.rule,
                            DateGenerationRule::CDS2015
                                | DateGenerationRule::CDS
                                | DateGenerationRule::OldCDS
                        ) {
                            cds_maturity(trade_date, tenor, self.rule)?.ok_or_else(|| {
                                QlError::InvalidArgument("no CDS maturity for this tenor".into())
                            })?
                        } else {
                            trade_date + tenor
                        }
                    }
                    CdsTerm::TermDate(d) => d,
                    CdsTerm::Schedule(_) => unreachable!("handled above"),
                };
                Schedule::new(
                    protection_start,
                    end,
                    self.coupon_tenor,
                    weekends,
                    self.convention,
                    BusinessDayConvention::Unadjusted,
                    self.rule,
                    false,
                    None,
                    None,
                )?
            }
        };
        let mut builder = CreditDefaultSwap::builder(
            self.side,
            self.nominal,
            self.running_spread,
            schedule,
            self.convention,
            self.day_counter,
        )
        .with_upfront(self.upfront_rate)
        .settles_accrual(self.settles_accrual)
        .pays_at_default_time(self.pays_at_default_time)
        .with_protection_start(protection_start)
        .with_upfront_date(upfront_date)
        .with_last_period_day_counter(self.last_period_day_counter)
        .rebates_accrual(self.rebates_accrual)
        .with_trade_date(trade_date)
        .with_cash_settlement_days(self.cash_settlement_days);
        if let Some(claim) = self.claim {
            builder = builder.with_claim(claim);
        }
        builder.build()
    }
}
