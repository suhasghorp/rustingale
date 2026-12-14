//! FX resets and the cash flows of a leg whose notional they set
//! (`ql/experimental/fx/fxresetcashflows.{hpp,cpp}`).
//!
//! C++'s reset cash flows throw until a pricer is stored in them. Here they
//! are plain data without amounts: converting them at the rates of an
//! [`FxResetPricer`] gives ordinary cash flows.

use std::any::Any;
use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon, Leg, SimpleCashFlow};
use rustingale_core::{Integer, Natural, QlError, Quote, Rate, Real, Result, ql_require};
use rustingale_currencies::{Currency, ExchangeRateManager, ExchangeRateType, Money};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, TimeUnit};

/// The FX observation that resets a cross-currency notional
/// (`QuantLib::FxReset`): the rate is observed on the fixing date, for
/// settlement on the value date.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FxReset {
    fixing_date: Date,
    value_date: Date,
}

impl FxReset {
    /// The reset observed on `fixing_date` for `value_date`.
    ///
    /// # Errors
    /// Returns an error if the fixing date is after the value date.
    pub fn new(fixing_date: Date, value_date: Date) -> Result<Self> {
        ql_require!(
            fixing_date <= value_date,
            "FX reset fixing date ({fixing_date}) cannot be after its value date ({value_date})"
        );
        Ok(Self {
            fixing_date,
            value_date,
        })
    }

    /// The date the rate is observed.
    pub const fn fixing_date(&self) -> Date {
        self.fixing_date
    }

    /// The settlement date of the observed rate.
    pub const fn value_date(&self) -> Date {
        self.value_date
    }
}

/// How FX fixing and value dates are related
/// (`QuantLib::FxResetConvention`).
#[derive(Debug, Clone, PartialEq)]
pub struct FxResetConvention {
    fixing_days: Natural,
    fixing_calendar: Option<Calendar>,
}

impl FxResetConvention {
    /// Fixings `fixing_days` business days of `fixing_calendar` before the
    /// value date.
    ///
    /// # Errors
    /// Returns an error if there are fixing days but no calendar.
    pub fn new(fixing_days: Natural, fixing_calendar: Option<Calendar>) -> Result<Self> {
        ql_require!(
            fixing_days == 0 || fixing_calendar.is_some(),
            "an FX reset fixing calendar is required when fixing days are non-zero"
        );
        Ok(Self {
            fixing_days,
            fixing_calendar,
        })
    }

    fn shift(&self, date: Date, days: Integer) -> Result<Date> {
        match &self.fixing_calendar {
            Some(calendar) if days != 0 => calendar.advance(
                date,
                days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            ),
            _ => Ok(date),
        }
    }

    /// The reset with the given value date.
    ///
    /// # Errors
    /// Returns an error if the fixing date cannot be computed.
    pub fn reset(&self, value_date: Date) -> Result<FxReset> {
        FxReset::new(
            self.shift(value_date, -(self.fixing_days as Integer))?,
            value_date,
        )
    }

    /// The value date of a rate observed on `fixing_date`.
    ///
    /// # Errors
    /// Returns an error if the date cannot be computed.
    pub fn value_date(&self, fixing_date: Date) -> Result<Date> {
        self.shift(fixing_date, self.fixing_days as Integer)
    }

    /// Business days from the fixing to the value date.
    pub const fn fixing_days(&self) -> Natural {
        self.fixing_days
    }

    /// The calendar of the fixings, if any.
    pub const fn fixing_calendar(&self) -> Option<&Calendar> {
        self.fixing_calendar.as_ref()
    }
}

/// Source of the rates that FX resets convert at
/// (`QuantLib::FxResetPricer`).
pub trait FxResetPricer {
    /// The rate of `reset`, in units of the resettable leg's currency per
    /// unit of the constant leg's.
    ///
    /// # Errors
    /// Returns an error if the rate is not available.
    fn fx_rate(&self, reset: &FxReset) -> Result<Real>;
}

/// FX-reset rates from the spot rate and two discount curves
/// (`QuantLib::DiscountingFxResetPricer`).
///
/// A reset fixed before the evaluation date needs its historical rate. One
/// fixing on the evaluation date uses it if there is one, and is otherwise
/// forecast like the later ones, as the forward rate for its value date.
/// Historical rates come from [`Self::with_fx_fixings`]; C++ reads a global
/// `ExchangeRateManager`.
#[derive(Clone)]
pub struct DiscountingFxResetPricer {
    constant_leg_currency: Currency,
    constant_leg_curve: Arc<dyn YieldTermStructure>,
    resettable_leg_currency: Currency,
    resettable_leg_curve: Arc<dyn YieldTermStructure>,
    spot_fx: Arc<dyn Quote>,
    spot_is_resettable_per_constant: bool,
    evaluation_date: Date,
    spot_fx_settle_date: Option<Date>,
    fx_fixings: Option<Arc<ExchangeRateManager>>,
    enforce_todays_fixing: bool,
}

impl std::fmt::Debug for DiscountingFxResetPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingFxResetPricer")
            .field("constant_leg_currency", &self.constant_leg_currency)
            .field("resettable_leg_currency", &self.resettable_leg_currency)
            .field("evaluation_date", &self.evaluation_date)
            .field("spot_fx_settle_date", &self.spot_fx_settle_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingFxResetPricer {
    /// Pricer on each leg's currency and discount curve and the spot rate,
    /// as of `evaluation_date`. The spot is in units of the resettable
    /// leg's currency per unit of the constant leg's if
    /// `spot_is_resettable_per_constant`, and the inverse otherwise.
    pub fn new(
        constant_leg: (Currency, Arc<dyn YieldTermStructure>),
        resettable_leg: (Currency, Arc<dyn YieldTermStructure>),
        spot_fx: Arc<dyn Quote>,
        spot_is_resettable_per_constant: bool,
        evaluation_date: Date,
    ) -> Self {
        Self {
            constant_leg_currency: constant_leg.0,
            constant_leg_curve: constant_leg.1,
            resettable_leg_currency: resettable_leg.0,
            resettable_leg_curve: resettable_leg.1,
            spot_fx,
            spot_is_resettable_per_constant,
            evaluation_date,
            spot_fx_settle_date: None,
            fx_fixings: None,
            enforce_todays_fixing: false,
        }
    }

    /// The settlement date of the spot quote, instead of the resettable
    /// leg's curve's reference date.
    #[must_use]
    pub const fn with_spot_fx_settle_date(mut self, date: Date) -> Self {
        self.spot_fx_settle_date = Some(date);
        self
    }

    /// The historical rates; direct, inverse and derived ones are used.
    #[must_use]
    pub fn with_fx_fixings(mut self, fixings: Arc<ExchangeRateManager>) -> Self {
        self.fx_fixings = Some(fixings);
        self
    }

    /// Requires the historical rate of a reset fixing on the evaluation
    /// date (C++'s `enforcesTodaysHistoricFixings`).
    #[must_use]
    pub const fn with_enforced_todays_fixing(mut self, enforce: bool) -> Self {
        self.enforce_todays_fixing = enforce;
        self
    }

    /// The currency of the constant leg.
    pub const fn constant_leg_currency(&self) -> &Currency {
        &self.constant_leg_currency
    }

    /// The currency of the resettable leg.
    pub const fn resettable_leg_currency(&self) -> &Currency {
        &self.resettable_leg_currency
    }

    fn historical_rate(&self, fixing_date: Date) -> Result<Real> {
        let (from, to) = (&self.constant_leg_currency, &self.resettable_leg_currency);
        let fixings = self.fx_fixings.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "FX fixing from {from} to {to} on {fixing_date} needed, but no historical FX \
                 rates given"
            ))
        })?;
        let rate = fixings
            .lookup(
                from.clone(),
                to.clone(),
                Some(fixing_date),
                ExchangeRateType::Derived,
            )?
            .exchange(&Money::new(from.clone(), 1.0))?
            .value();
        ql_require!(
            rate > 0.0,
            "FX fixing from {from} to {to} on {fixing_date} must be positive"
        );
        Ok(rate)
    }

    fn forward_rate(&self, value_date: Date) -> Result<Real> {
        let mut spot = self.spot_fx.value()?;
        if !self.spot_is_resettable_per_constant {
            ql_require!(spot != 0.0, "FX spot quote cannot be zero");
            spot = 1.0 / spot;
        }
        let settle_date = self
            .spot_fx_settle_date
            .unwrap_or_else(|| self.resettable_leg_curve.reference_date());
        // resettable over constant discount at `date`
        let discount_ratio = |date: Date| -> Result<Real> {
            let constant = self.constant_leg_curve.discount(date, false)?;
            let resettable = self.resettable_leg_curve.discount(date, false)?;
            for (discount, currency) in [
                (constant, &self.constant_leg_currency),
                (resettable, &self.resettable_leg_currency),
            ] {
                ql_require!(
                    discount != 0.0,
                    "Discount factor for currency {currency} at {date} cannot be zero"
                );
            }
            Ok(resettable / constant)
        };
        Ok(spot * discount_ratio(settle_date)? / discount_ratio(value_date)?)
    }
}

impl FxResetPricer for DiscountingFxResetPricer {
    fn fx_rate(&self, reset: &FxReset) -> Result<Real> {
        let fixing_date = reset.fixing_date();
        let today = self.evaluation_date;
        if fixing_date < today || (fixing_date == today && self.enforce_todays_fixing) {
            return self.historical_rate(fixing_date);
        }
        // today's fixing may not have been published yet; forecast it then
        if fixing_date == today
            && let Ok(rate) = self.historical_rate(fixing_date)
        {
            return Ok(rate);
        }
        self.forward_rate(reset.value_date())
    }
}

/// A coupon whose notional is the constant leg's, converted at an FX reset
/// (`QuantLib::FxResetCoupon`).
#[derive(Clone)]
pub struct FxResetCoupon {
    underlying: Arc<dyn CashFlow>,
    constant_leg_notional: Real,
    fx_reset: FxReset,
}

impl std::fmt::Debug for FxResetCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FxResetCoupon")
            .field("payment_date", &self.underlying.date())
            .field("constant_leg_notional", &self.constant_leg_notional)
            .field("fx_reset", &self.fx_reset)
            .finish()
    }
}

fn coupon_of(cash_flow: &Arc<dyn CashFlow>) -> &dyn Coupon {
    cash_flow
        .as_coupon()
        .expect("FxResetCoupon::new accepts coupons only")
}

impl FxResetCoupon {
    /// `underlying` with the notional replaced by `constant_leg_notional`
    /// converted at `fx_reset`.
    ///
    /// # Errors
    /// Returns an error if `underlying` is not a floating-rate coupon or has
    /// a zero nominal.
    pub fn new(
        underlying: Arc<dyn CashFlow>,
        constant_leg_notional: Real,
        fx_reset: FxReset,
    ) -> Result<Self> {
        ql_require!(
            underlying.as_floating_coupon().is_some(),
            "unexpected non-coupon cash flow on the resettable leg"
        );
        let coupon = underlying
            .as_coupon()
            .ok_or_else(|| QlError::InvalidArgument("underlying is not a coupon".into()))?;
        ql_require!(
            coupon.nominal() != 0.0,
            "underlying coupon nominal cannot be zero"
        );
        Ok(Self {
            underlying,
            constant_leg_notional,
            fx_reset,
        })
    }

    /// The coupon on the original notional.
    pub const fn underlying(&self) -> &Arc<dyn CashFlow> {
        &self.underlying
    }

    /// The notional of the constant leg.
    pub const fn constant_leg_notional(&self) -> Real {
        self.constant_leg_notional
    }

    /// The reset converting the notional.
    pub const fn fx_reset(&self) -> &FxReset {
        &self.fx_reset
    }

    /// The payment date.
    pub fn date(&self) -> Date {
        self.underlying.date()
    }

    /// The start of the accrual period.
    pub fn accrual_start_date(&self) -> Date {
        coupon_of(&self.underlying).accrual_start_date()
    }

    /// The end of the accrual period.
    pub fn accrual_end_date(&self) -> Date {
        coupon_of(&self.underlying).accrual_end_date()
    }

    /// The coupon on the notional converted at `fx_rate`.
    pub fn at_rate(&self, fx_rate: Real) -> FxConvertedCoupon {
        FxConvertedCoupon {
            underlying: Arc::clone(&self.underlying),
            nominal: self.constant_leg_notional * fx_rate,
        }
    }
}

/// An [`FxResetCoupon`] after conversion: the underlying coupon, with its
/// amounts scaled to the converted notional.
///
/// Scaling the underlying's amounts keeps its accrual logic, such as the
/// partial-period compounding of an overnight coupon.
#[derive(Clone)]
pub struct FxConvertedCoupon {
    underlying: Arc<dyn CashFlow>,
    nominal: Real,
}

impl std::fmt::Debug for FxConvertedCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FxConvertedCoupon")
            .field("payment_date", &self.underlying.date())
            .field("nominal", &self.nominal)
            .finish()
    }
}

impl FxConvertedCoupon {
    fn scale(&self) -> Real {
        self.nominal / coupon_of(&self.underlying).nominal()
    }
}

impl CashFlow for FxConvertedCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.underlying.amount(eval_date)? * self.scale())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.underlying.ex_coupon_date()
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for FxConvertedCoupon {
    fn nominal(&self) -> Real {
        self.nominal
    }

    fn accrual_start_date(&self) -> Date {
        coupon_of(&self.underlying).accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        coupon_of(&self.underlying).accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        coupon_of(&self.underlying).reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        coupon_of(&self.underlying).reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        coupon_of(&self.underlying).day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        coupon_of(&self.underlying).rate(eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        Ok(coupon_of(&self.underlying).accrued_amount(d, eval_date)? * self.scale())
    }
}

/// The netted notional exchange between two periods of a resettable leg
/// (`QuantLib::FxResetNotionalExchange`): receives back the notional of the
/// previous reset and pays that of the current one.
#[derive(Debug, Clone, PartialEq)]
pub struct FxResetNotionalExchange {
    payment_date: Date,
    constant_leg_notional: Real,
    previous_reset: Option<FxReset>,
    current_reset: Option<FxReset>,
}

impl FxResetNotionalExchange {
    /// The exchange on `payment_date`; the first one of a leg has no
    /// previous reset, the last one no current reset.
    ///
    /// # Errors
    /// Returns an error if there is neither.
    pub fn new(
        payment_date: Date,
        constant_leg_notional: Real,
        previous_reset: Option<FxReset>,
        current_reset: Option<FxReset>,
    ) -> Result<Self> {
        ql_require!(
            previous_reset.is_some() || current_reset.is_some(),
            "at least one of the reset dates must be given"
        );
        Ok(Self {
            payment_date,
            constant_leg_notional,
            previous_reset,
            current_reset,
        })
    }

    /// The payment date.
    pub const fn date(&self) -> Date {
        self.payment_date
    }

    /// The notional of the constant leg.
    pub const fn constant_leg_notional(&self) -> Real {
        self.constant_leg_notional
    }

    /// The reset of the maturing period.
    pub const fn previous_reset(&self) -> Option<&FxReset> {
        self.previous_reset.as_ref()
    }

    /// The reset of the starting period.
    pub const fn current_reset(&self) -> Option<&FxReset> {
        self.current_reset.as_ref()
    }

    /// The amount exchanged at the rates of `pricer`.
    ///
    /// # Errors
    /// Returns an error if a rate is not available.
    pub fn amount(&self, pricer: &dyn FxResetPricer) -> Result<Real> {
        let notional = |reset: Option<&FxReset>| -> Result<Real> {
            reset.map_or(Ok(0.0), |r| {
                Ok(self.constant_leg_notional * pricer.fx_rate(r)?)
            })
        };
        Ok(notional(self.previous_reset())? - notional(self.current_reset())?)
    }
}

/// A cash flow of a resettable leg.
#[derive(Debug, Clone)]
pub enum FxResetFlow {
    /// Interest on a period's converted notional.
    Coupon(FxResetCoupon),
    /// A netted notional exchange.
    NotionalExchange(FxResetNotionalExchange),
}

impl FxResetFlow {
    /// The payment date.
    pub fn date(&self) -> Date {
        match self {
            Self::Coupon(coupon) => coupon.date(),
            Self::NotionalExchange(exchange) => exchange.date(),
        }
    }

    /// The coupon, if this is one.
    pub const fn as_coupon(&self) -> Option<&FxResetCoupon> {
        match self {
            Self::Coupon(coupon) => Some(coupon),
            Self::NotionalExchange(_) => None,
        }
    }

    /// The notional exchange, if this is one.
    pub const fn as_notional_exchange(&self) -> Option<&FxResetNotionalExchange> {
        match self {
            Self::Coupon(_) => None,
            Self::NotionalExchange(exchange) => Some(exchange),
        }
    }

    /// The ordinary cash flow paid at the rates of `pricer`.
    ///
    /// # Errors
    /// Returns an error if a rate is not available.
    pub fn convert(&self, pricer: &dyn FxResetPricer) -> Result<Arc<dyn CashFlow>> {
        Ok(match self {
            Self::Coupon(coupon) => Arc::new(coupon.at_rate(pricer.fx_rate(coupon.fx_reset())?)),
            Self::NotionalExchange(exchange) => Arc::new(SimpleCashFlow::new(
                exchange.amount(pricer)?,
                exchange.date(),
            )?),
        })
    }
}

/// The cash flows of a resettable leg at the rates of `pricer` (C++ stores
/// the pricer in the flows instead, with `setFxResetPricer`).
///
/// # Errors
/// Returns an error if a rate is not available.
pub fn convert_fx_reset_leg(flows: &[FxResetFlow], pricer: &dyn FxResetPricer) -> Result<Leg> {
    flows.iter().map(|flow| flow.convert(pricer)).collect()
}
