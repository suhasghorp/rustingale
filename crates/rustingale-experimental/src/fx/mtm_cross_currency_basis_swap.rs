//! Mark-to-market cross-currency basis swap
//! (`ql/experimental/fx/mtmcrosscurrencybasisswap.{hpp,cpp}`).

use rustingale_cashflows::{CashFlows, Leg};
use rustingale_core::{DiscountFactor, Natural, QlError, Real, Result, Size, Spread, ql_require};
use rustingale_currencies::Currency;
use rustingale_instruments::{
    CrossCurrencyFloatingLegTerms, CrossCurrencySwapResults, FloatingLegSpec, Instrument,
    add_notional_exchanges,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date};

use super::fx_reset::{FxResetConvention, FxResetCoupon, FxResetFlow, FxResetNotionalExchange};

const BASIS_POINT: Real = 1.0e-4;

/// A leg of a cross-currency basis swap, by its role in the FX pair: for
/// EUR/USD, euros are the base currency and dollars the quote currency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum FxLeg {
    /// The leg in the base currency.
    Base,
    /// The leg in the quote currency.
    Quote,
}

impl FxLeg {
    /// The other leg.
    #[must_use]
    pub const fn other(self) -> Self {
        match self {
            Self::Base => Self::Quote,
            Self::Quote => Self::Base,
        }
    }

    /// The position of the leg in the swap: the base-currency leg first.
    pub const fn index(self) -> Size {
        match self {
            Self::Base => 0,
            Self::Quote => 1,
        }
    }
}

/// The terms of an [`MtmCrossCurrencyBasisSwap`].
#[derive(Debug, Clone)]
pub struct MtmCrossCurrencyBasisSwapTerms {
    /// The leg that is paid; the other one is received.
    pub paid_leg: FxLeg,
    /// The base-currency leg. The nominal is not used if it is resettable.
    pub fx_base: CrossCurrencyFloatingLegTerms,
    /// The quote-currency leg. The nominal is not used if it is resettable.
    pub fx_quote: CrossCurrencyFloatingLegTerms,
    /// The leg whose notional is reset; the other one keeps its own.
    pub resettable_leg: FxLeg,
    /// Business days from each FX fixing to the accrual start.
    pub fx_reset_fixing_days: Natural,
    /// The calendar of the FX fixings; with fixing days, `None` takes the
    /// calendar of the resettable leg's schedule.
    pub fx_reset_fixing_calendar: Option<Calendar>,
    /// Payment convention of the base-currency leg and its exchanges.
    pub fx_base_payment_convention: BusinessDayConvention,
    /// Payment convention of the quote-currency leg and its exchanges.
    pub fx_quote_payment_convention: BusinessDayConvention,
    /// Overrides the indexed/par default of Ibor coupons on both legs.
    pub use_indexed_coupons: Option<bool>,
}

impl MtmCrossCurrencyBasisSwapTerms {
    /// Terms with C++'s defaults: FX fixings on the accrual start dates,
    /// and payments rolling forward.
    pub const fn new(
        paid_leg: FxLeg,
        fx_base: CrossCurrencyFloatingLegTerms,
        fx_quote: CrossCurrencyFloatingLegTerms,
        resettable_leg: FxLeg,
    ) -> Self {
        Self {
            paid_leg,
            fx_base,
            fx_quote,
            resettable_leg,
            fx_reset_fixing_days: 0,
            fx_reset_fixing_calendar: None,
            fx_base_payment_convention: BusinessDayConvention::Following,
            fx_quote_payment_convention: BusinessDayConvention::Following,
            use_indexed_coupons: None,
        }
    }

    /// The terms of one leg.
    pub const fn leg(&self, leg: FxLeg) -> &CrossCurrencyFloatingLegTerms {
        match leg {
            FxLeg::Base => &self.fx_base,
            FxLeg::Quote => &self.fx_quote,
        }
    }

    /// The payment convention of one leg.
    pub const fn payment_convention(&self, leg: FxLeg) -> BusinessDayConvention {
        match leg {
            FxLeg::Base => self.fx_base_payment_convention,
            FxLeg::Quote => self.fx_quote_payment_convention,
        }
    }

    fn coupons(&self, leg: FxLeg) -> Result<Leg> {
        let terms = self.leg(leg);
        let spec = FloatingLegSpec {
            payment_convention: Some(self.payment_convention(leg)),
            payment_lag: terms.payment_lag,
            payment_calendar: Some(terms.schedule.calendar().clone()),
            use_indexed_coupons: self.use_indexed_coupons,
            stub_index_selection: terms.stub_index_selection.clone(),
            ..FloatingLegSpec::new(vec![terms.nominal], vec![terms.gearing], vec![terms.spread])
        };
        terms.index.leg(&terms.schedule, spec)
    }
}

/// A floating-for-floating swap in two currencies, where the notional of
/// one leg is reset for each coupon period to the other leg's constant
/// notional converted at the prevailing FX rate
/// (`QuantLib::MtMCrossCurrencyBasisSwap`).
///
/// The constant leg exchanges its notional at the start and the end. The
/// resettable one pays its first notional, then the difference at each
/// reset, and receives the last notional back. Payment lags apply to the
/// coupons only: the first and last exchanges are on the swap's start and
/// maturity dates, adjusted with the leg's payment convention, and the
/// others on the value dates of their resets.
///
/// Unlike in C++, the legs must be in different currencies: an engine
/// tells them apart by currency, and C++ would discount both on one curve.
#[derive(Clone)]
#[doc(alias = "MtMCrossCurrencyBasisSwap")]
pub struct MtmCrossCurrencyBasisSwap {
    terms: MtmCrossCurrencyBasisSwapTerms,
    fx_reset_convention: FxResetConvention,
    constant_leg: Leg,
    resetting_leg: Vec<FxResetFlow>,
}

impl std::fmt::Debug for MtmCrossCurrencyBasisSwap {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MtmCrossCurrencyBasisSwap")
            .field("terms", &self.terms)
            .field("fx_reset_convention", &self.fx_reset_convention)
            .field("constant_leg", &self.constant_leg.len())
            .field("resetting_leg", &self.resetting_leg)
            .finish()
    }
}

impl MtmCrossCurrencyBasisSwap {
    /// The swap with the given terms.
    ///
    /// # Errors
    /// Returns an error if the legs are in the same currency, the constant
    /// notional is zero, or a leg cannot be built.
    pub fn new(terms: MtmCrossCurrencyBasisSwapTerms) -> Result<Self> {
        ql_require!(
            terms.fx_base.currency != terms.fx_quote.currency,
            "both legs are in the same currency ({})",
            terms.fx_base.currency
        );
        let resettable = terms.resettable_leg;
        let constant = resettable.other();
        let constant_notional = terms.leg(constant).nominal;
        ql_require!(
            constant_notional != 0.0,
            "Constant leg notional cannot be zero"
        );
        let resetting_calendar = terms.leg(resettable).schedule.calendar();
        let fx_reset_convention = FxResetConvention::new(
            terms.fx_reset_fixing_days,
            match &terms.fx_reset_fixing_calendar {
                None if terms.fx_reset_fixing_days != 0 => Some(resetting_calendar.clone()),
                calendar => calendar.clone(),
            },
        )?;

        let mut constant_leg = terms.coupons(constant)?;
        let resetting_coupons = terms.coupons(resettable)?;
        let empty = || QlError::InvalidArgument("empty leg given".into());
        let legs = [&constant_leg, &resetting_coupons];
        let start = legs
            .iter()
            .filter_map(|leg| CashFlows::start_date(leg))
            .min()
            .ok_or_else(empty)?;
        let end = legs
            .iter()
            .filter_map(|leg| CashFlows::maturity_date(leg))
            .max()
            .ok_or_else(empty)?;

        let convention = terms.payment_convention(resettable);
        let mut resetting_leg = Vec::with_capacity(2 * resetting_coupons.len() + 1);
        let mut previous = None;
        for cash_flow in resetting_coupons {
            let value_date = cash_flow
                .as_coupon()
                .ok_or_else(|| {
                    QlError::InvalidOperation(
                        "unexpected non-coupon cash flow on the resettable leg".into(),
                    )
                })?
                .accrual_start_date();
            let reset = fx_reset_convention.reset(value_date)?;
            let exchange_date = if previous.is_some() {
                value_date
            } else {
                resetting_calendar.adjust(start, convention)
            };
            resetting_leg.push(FxResetFlow::NotionalExchange(FxResetNotionalExchange::new(
                exchange_date,
                constant_notional,
                previous,
                Some(reset),
            )?));
            resetting_leg.push(FxResetFlow::Coupon(FxResetCoupon::new(
                cash_flow,
                constant_notional,
                reset,
            )?));
            previous = Some(reset);
        }
        resetting_leg.push(FxResetFlow::NotionalExchange(FxResetNotionalExchange::new(
            resetting_calendar.adjust(end, convention),
            constant_notional,
            previous,
            None,
        )?));
        resetting_leg.sort_by_key(FxResetFlow::date);

        add_notional_exchanges(
            &mut constant_leg,
            terms.leg(constant).schedule.calendar(),
            (start, end),
            terms.payment_convention(constant),
            constant_notional,
            0,
        )?;
        Ok(Self {
            terms,
            fx_reset_convention,
            constant_leg,
            resetting_leg,
        })
    }

    /// The terms.
    pub const fn terms(&self) -> &MtmCrossCurrencyBasisSwapTerms {
        &self.terms
    }

    /// How the FX fixings are dated.
    pub const fn fx_reset_convention(&self) -> &FxResetConvention {
        &self.fx_reset_convention
    }

    /// The coupons and notional exchanges of the constant leg.
    pub const fn constant_leg(&self) -> &Leg {
        &self.constant_leg
    }

    /// The coupons and notional exchanges of the resettable leg, to be
    /// converted at the rates of an [`FxResetPricer`].
    ///
    /// [`FxResetPricer`]: super::fx_reset::FxResetPricer
    pub fn resetting_leg(&self) -> &[FxResetFlow] {
        &self.resetting_leg
    }

    /// The currency of one leg.
    pub const fn currency(&self, leg: FxLeg) -> &Currency {
        &self.terms.leg(leg).currency
    }

    /// The sign one leg's value is taken with: `-1` if paid, `+1` if
    /// received.
    pub fn payer_sign(&self, leg: FxLeg) -> Real {
        if leg == self.terms.paid_leg {
            -1.0
        } else {
            1.0
        }
    }

    /// The first accrual start or payment, and the last accrual end or
    /// payment of the exchanges, of one leg.
    pub(super) fn leg_dates(&self, leg: FxLeg) -> (Option<Date>, Option<Date>) {
        if leg != self.terms.resettable_leg {
            return (
                CashFlows::start_date(&self.constant_leg),
                CashFlows::maturity_date(&self.constant_leg),
            );
        }
        let start = |flow: &FxResetFlow| match flow {
            FxResetFlow::Coupon(coupon) => coupon.accrual_start_date(),
            FxResetFlow::NotionalExchange(exchange) => exchange.date(),
        };
        let end = |flow: &FxResetFlow| match flow {
            FxResetFlow::Coupon(coupon) => coupon.accrual_end_date(),
            FxResetFlow::NotionalExchange(exchange) => exchange.date(),
        };
        (
            self.resetting_leg.iter().map(start).min(),
            self.resetting_leg.iter().map(end).max(),
        )
    }

    /// The spread on `leg` that makes the swap worth zero.
    ///
    /// # Errors
    /// Returns an error if the leg's BPS is zero, as for an expired swap.
    pub fn fair_spread(
        &self,
        leg: FxLeg,
        results: &MtmCrossCurrencyBasisSwapResults,
    ) -> Result<Spread> {
        let results = &results.cross_currency;
        let bps = results.leg_bps(leg.index())?;
        ql_require!(
            bps != 0.0,
            "cannot calculate fair FX-{} spread: null leg BPS",
            match leg {
                FxLeg::Base => "base",
                FxLeg::Quote => "quote",
            }
        );
        Ok(self.terms.leg(leg).spread - results.value() / (bps / BASIS_POINT))
    }
}

impl Instrument for MtmCrossCurrencyBasisSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        let occurred = |date: Date| date <= evaluation_date;
        Ok(self.constant_leg.iter().all(|cf| occurred(cf.date()))
            && self.resetting_leg.iter().all(|cf| occurred(cf.date())))
    }
}

/// Results of an engine for [`MtmCrossCurrencyBasisSwap`]
/// (`QuantLib::MtMCrossCurrencyBasisSwap::results`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MtmCrossCurrencyBasisSwapResults {
    /// The values of the swap and of its legs, the base-currency one first.
    pub cross_currency: CrossCurrencySwapResults,
    /// The discount factor of the domestic currency to the valuation date.
    pub npv_date_discount: DiscountFactor,
    /// The FX rate of each coupon still to be paid, in units of the
    /// resettable leg's currency per unit of the constant leg's.
    pub fx_reset_rates: Vec<Real>,
    /// The notional of each coupon still to be paid.
    pub fx_reset_notionals: Vec<Real>,
}

impl MtmCrossCurrencyBasisSwapResults {
    /// The value in the domestic currency.
    pub const fn value(&self) -> Real {
        self.cross_currency.value()
    }
}
