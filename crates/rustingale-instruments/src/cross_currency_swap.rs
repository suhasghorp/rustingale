//! Cross-currency swaps (`ql/instruments/crosscurrencyswap.{hpp,cpp}`,
//! `constnotionalcrosscurrencyswap.hpp`,
//! `constnotionalcrosscurrencybasisswap.{hpp,cpp}` and
//! `constnotionalcrosscurrencyfixedvsfloatingswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{
    CashFlow, CashFlows, FixedRateLeg, Leg, SimpleCashFlow, StubIndexSelection,
};
use rustingale_core::{
    Compounding, DiscountFactor, Integer, Natural, QlError, Rate, Real, Result, Size, Spread,
    ql_require,
};
use rustingale_currencies::Currency;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Schedule, TimeUnit,
};

use crate::floating_leg::{FloatingLegIndex, FloatingLegSpec};
use crate::instrument::Instrument;
use crate::swap::{Swap, SwapResults, SwapType};

const BASIS_POINT: Real = 1.0e-4;

/// A swap whose legs are in different currencies
/// (`QuantLib::CrossCurrencySwap`): each leg carries its currency.
#[derive(Debug, Clone)]
pub struct CrossCurrencySwap {
    swap: Swap,
    currencies: Vec<Currency>,
}

/// The swap the constant-notional cross-currency engine prices
/// (`QuantLib::ConstNotionalCrossCurrencySwap`, which only narrows the
/// engine type in C++).
pub type ConstNotionalCrossCurrencySwap = CrossCurrencySwap;

impl CrossCurrencySwap {
    /// Pays `first_leg` in `first_currency` and receives `second_leg` in
    /// `second_currency`.
    pub fn new(
        first_leg: Leg,
        first_currency: Currency,
        second_leg: Leg,
        second_currency: Currency,
    ) -> Self {
        Self {
            swap: Swap::new(first_leg, second_leg),
            currencies: vec![first_currency, second_currency],
        }
    }

    /// Any number of legs, each paid (`true`) or received, in its currency.
    ///
    /// # Errors
    /// Returns an error if the sizes differ.
    pub fn from_legs(legs: Vec<Leg>, payer: &[bool], currencies: Vec<Currency>) -> Result<Self> {
        ql_require!(
            payer.len() == currencies.len(),
            "Size mismatch between payer ({}) and currencies ({})",
            payer.len(),
            currencies.len()
        );
        Ok(Self {
            swap: Swap::from_legs(legs, payer)?,
            currencies,
        })
    }

    /// The underlying swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The currencies, one per leg.
    pub fn currencies(&self) -> &[Currency] {
        &self.currencies
    }

    /// The currency of leg `j`.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn leg_currency(&self, j: Size) -> Result<&Currency> {
        self.currencies
            .get(j)
            .ok_or_else(|| QlError::InvalidArgument(format!("leg# {j} doesn't exist!")))
    }
}

impl AsRef<Swap> for CrossCurrencySwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl AsRef<Self> for CrossCurrencySwap {
    fn as_ref(&self) -> &Self {
        self
    }
}

impl Instrument for CrossCurrencySwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}

/// Results of a cross-currency swap engine
/// (`QuantLib::CrossCurrencySwap::results`): the swap's results in the
/// domestic currency, and each leg's value and BPS in its own currency.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CrossCurrencySwapResults {
    /// Value, leg values and BPS converted to the domestic currency.
    pub swap: SwapResults,
    /// Each leg's signed value in its own currency.
    pub in_ccy_leg_npv: Vec<Real>,
    /// Each leg's signed BPS in its own currency.
    pub in_ccy_leg_bps: Vec<Real>,
    /// Each leg's discount factor to the valuation date.
    pub npv_date_discounts: Vec<DiscountFactor>,
}

fn leg_value(values: &[Real], j: Size) -> Result<Real> {
    values
        .get(j)
        .copied()
        .ok_or_else(|| QlError::InvalidArgument(format!("leg #{j} doesn't exist!")))
}

impl CrossCurrencySwapResults {
    /// Results of an expired swap: zeros.
    pub fn expired(legs: Size) -> Self {
        Self {
            swap: SwapResults::expired(legs),
            in_ccy_leg_npv: vec![0.0; legs],
            in_ccy_leg_bps: vec![0.0; legs],
            npv_date_discounts: vec![0.0; legs],
        }
    }

    /// The value in the domestic currency.
    pub const fn value(&self) -> Real {
        self.swap.value
    }

    /// Leg `j`'s value in the domestic currency.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn leg_npv(&self, j: Size) -> Result<Real> {
        self.swap.leg_npv(j)
    }

    /// Leg `j`'s BPS in the domestic currency.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn leg_bps(&self, j: Size) -> Result<Real> {
        self.swap.leg_bps(j)
    }

    /// Leg `j`'s value in its own currency.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn in_ccy_leg_npv(&self, j: Size) -> Result<Real> {
        leg_value(&self.in_ccy_leg_npv, j)
    }

    /// Leg `j`'s BPS in its own currency.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn in_ccy_leg_bps(&self, j: Size) -> Result<Real> {
        leg_value(&self.in_ccy_leg_bps, j)
    }

    /// Leg `j`'s discount factor to the valuation date.
    ///
    /// # Errors
    /// Returns an error if there is no such leg.
    pub fn npv_date_discount(&self, j: Size) -> Result<DiscountFactor> {
        leg_value(&self.npv_date_discounts, j)
    }

    /// The rate or spread on leg `j` that makes the swap worth zero, given
    /// the current one (C++'s fallback for the fair rates and spreads).
    fn fair(&self, current: Real, j: Size, what: &str) -> Result<Real> {
        let bps = self.leg_bps(j)?;
        ql_require!(bps != 0.0, "{what} is not available");
        Ok(current - self.value() / (bps / BASIS_POINT))
    }
}

/// Adds the initial (paid) and final (received) exchanges of `nominal` to
/// `leg`, `payment_lag` business days after the earliest and maturity
/// dates, then sorts the leg by date
/// (`CrossCurrencySwap::addNotionalExchangesToLeg`).
///
/// # Errors
/// Returns an error if a date cannot be advanced.
pub fn add_notional_exchanges(
    leg: &mut Leg,
    calendar: &Calendar,
    dates: (Date, Date),
    convention: BusinessDayConvention,
    nominal: Real,
    payment_lag: Integer,
) -> Result<()> {
    let (earliest, maturity) = dates;
    let start = calendar.advance(earliest, payment_lag, TimeUnit::Days, convention, false)?;
    let end = calendar.advance(maturity, payment_lag, TimeUnit::Days, convention, false)?;
    leg.insert(
        0,
        Arc::new(SimpleCashFlow::new(-nominal, start)?) as Arc<dyn CashFlow>,
    );
    leg.push(Arc::new(SimpleCashFlow::new(nominal, end)?));
    leg.sort_by_key(|cf| cf.date());
    Ok(())
}

/// The earliest start and the latest maturity of two legs.
fn leg_dates(first: &Leg, second: &Leg) -> Result<(Date, Date)> {
    let missing = || QlError::InvalidArgument("empty leg given".into());
    let start = |leg| CashFlows::start_date(leg).ok_or_else(missing);
    let end = |leg| CashFlows::maturity_date(leg).ok_or_else(missing);
    Ok((
        start(first)?.min(start(second)?),
        end(first)?.max(end(second)?),
    ))
}

/// One floating leg of a [`ConstNotionalCrossCurrencyBasisSwap`].
#[derive(Debug, Clone)]
pub struct CrossCurrencyFloatingLegTerms {
    /// The notional, exchanged at the start and the end.
    pub nominal: Real,
    /// The leg's currency.
    pub currency: Currency,
    /// The coupon schedule.
    pub schedule: Schedule,
    /// Ibor or overnight index, with its overnight conventions.
    pub index: FloatingLegIndex,
    /// The spread over the index.
    pub spread: Spread,
    /// The gearing of the index.
    pub gearing: Real,
    /// Coupon payment lag in days.
    pub payment_lag: Integer,
    /// Index selection for irregular Ibor coupons; `None` prices them off
    /// the leg's own index.
    pub stub_index_selection: Option<StubIndexSelection>,
}

impl CrossCurrencyFloatingLegTerms {
    /// A leg with C++'s defaults: unit gearing, no payment lag, no stub
    /// index selection.
    pub const fn new(
        nominal: Real,
        currency: Currency,
        schedule: Schedule,
        index: FloatingLegIndex,
        spread: Spread,
    ) -> Self {
        Self {
            nominal,
            currency,
            schedule,
            index,
            spread,
            gearing: 1.0,
            payment_lag: 0,
            stub_index_selection: None,
        }
    }

    fn coupons(&self, use_indexed_coupons: Option<bool>) -> Result<Leg> {
        let spec = FloatingLegSpec {
            payment_lag: self.payment_lag,
            use_indexed_coupons,
            stub_index_selection: self.stub_index_selection.clone(),
            ..FloatingLegSpec::new(vec![self.nominal], vec![self.gearing], vec![self.spread])
        };
        self.index.leg(&self.schedule, spec)
    }
}

/// A floating-for-floating swap in two currencies with exchanged
/// constant notionals (`QuantLib::ConstNotionalCrossCurrencyBasisSwap`):
/// the first leg is paid, the second received.
#[derive(Debug, Clone)]
pub struct ConstNotionalCrossCurrencyBasisSwap {
    swap: CrossCurrencySwap,
    pay: CrossCurrencyFloatingLegTerms,
    receive: CrossCurrencyFloatingLegTerms,
}

impl ConstNotionalCrossCurrencyBasisSwap {
    /// Pays `pay` and receives `receive`; notionals are exchanged on the
    /// earliest start and latest maturity of the two legs, adjusted on each
    /// schedule's calendar and convention. With
    /// `payment_lag_on_notional_exchanges`, each leg's exchanges are lagged
    /// by its coupon payment lag. `use_indexed_coupons` overrides the
    /// Ibor coupons' default.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn new(
        pay: CrossCurrencyFloatingLegTerms,
        receive: CrossCurrencyFloatingLegTerms,
        use_indexed_coupons: Option<bool>,
        payment_lag_on_notional_exchanges: bool,
    ) -> Result<Self> {
        let mut pay_leg = pay.coupons(use_indexed_coupons)?;
        let mut receive_leg = receive.coupons(use_indexed_coupons)?;
        let dates = leg_dates(&pay_leg, &receive_leg)?;
        for (leg, terms) in [(&mut pay_leg, &pay), (&mut receive_leg, &receive)] {
            add_notional_exchanges(
                leg,
                terms.schedule.calendar(),
                dates,
                terms.schedule.business_day_convention(),
                terms.nominal,
                if payment_lag_on_notional_exchanges {
                    terms.payment_lag
                } else {
                    0
                },
            )?;
        }
        let swap = CrossCurrencySwap::new(
            pay_leg,
            pay.currency.clone(),
            receive_leg,
            receive.currency.clone(),
        );
        Ok(Self { swap, pay, receive })
    }

    /// The pay leg's terms.
    pub const fn pay(&self) -> &CrossCurrencyFloatingLegTerms {
        &self.pay
    }

    /// The receive leg's terms.
    pub const fn receive(&self) -> &CrossCurrencyFloatingLegTerms {
        &self.receive
    }

    /// The cross-currency swap.
    pub const fn cross_currency_swap(&self) -> &CrossCurrencySwap {
        &self.swap
    }

    /// The pay spread that makes the swap worth zero.
    ///
    /// # Errors
    /// Returns an error if the pay leg's BPS is zero.
    pub fn fair_pay_spread(&self, results: &CrossCurrencySwapResults) -> Result<Spread> {
        results.fair(self.pay.spread, 0, "Fair pay spread")
    }

    /// The receive spread that makes the swap worth zero.
    ///
    /// # Errors
    /// Returns an error if the receive leg's BPS is zero.
    pub fn fair_rec_spread(&self, results: &CrossCurrencySwapResults) -> Result<Spread> {
        // C++'s message names the pay spread here too.
        results.fair(self.receive.spread, 1, "Fair pay spread")
    }
}

/// The fixed leg of a [`ConstNotionalCrossCurrencyFixedVsFloatingSwap`].
#[derive(Debug, Clone)]
pub struct CrossCurrencyFixedLegTerms {
    /// The notional, exchanged at the start and the end.
    pub nominal: Real,
    /// The leg's currency.
    pub currency: Currency,
    /// The coupon schedule.
    pub schedule: Schedule,
    /// The fixed rate.
    pub rate: Rate,
    /// The coupons' day counter.
    pub day_count: DayCounter,
    /// The payment convention (also of the notional exchanges).
    pub payment_convention: BusinessDayConvention,
    /// Coupon payment lag in days.
    pub payment_lag: Natural,
    /// The payment calendar (also of the notional exchanges).
    pub payment_calendar: Calendar,
}

/// The floating leg of a [`ConstNotionalCrossCurrencyFixedVsFloatingSwap`].
#[derive(Debug, Clone)]
pub struct CrossCurrencyFixedVsFloatingLegTerms {
    /// The notional, exchanged at the start and the end.
    pub nominal: Real,
    /// The leg's currency.
    pub currency: Currency,
    /// The coupon schedule.
    pub schedule: Schedule,
    /// Ibor or overnight index, with its overnight conventions.
    pub index: FloatingLegIndex,
    /// The spread over the index.
    pub spread: Spread,
    /// The payment convention (also of the notional exchanges).
    pub payment_convention: BusinessDayConvention,
    /// Coupon payment lag in days.
    pub payment_lag: Natural,
    /// The payment calendar (also of the notional exchanges).
    pub payment_calendar: Calendar,
    /// Overrides the Ibor coupons' indexed/par default.
    pub use_indexed_coupons: Option<bool>,
    /// Index selection for irregular Ibor coupons.
    pub stub_index_selection: Option<StubIndexSelection>,
}

/// A fixed-for-floating swap in two currencies with exchanged constant
/// notionals (`QuantLib::ConstNotionalCrossCurrencyFixedVsFloatingSwap`).
/// A payer pays the fixed leg (leg 0) and receives the floating one; a
/// receiver the reverse.
#[derive(Debug, Clone)]
pub struct ConstNotionalCrossCurrencyFixedVsFloatingSwap {
    swap: CrossCurrencySwap,
    swap_type: SwapType,
    fixed: CrossCurrencyFixedLegTerms,
    floating: CrossCurrencyFixedVsFloatingLegTerms,
}

impl ConstNotionalCrossCurrencyFixedVsFloatingSwap {
    /// The swap of `fixed` against `floating`. Notionals are exchanged on
    /// the earliest start and latest maturity of the two legs, on each
    /// leg's payment calendar and convention, without the payment lags.
    ///
    /// # Errors
    /// Returns an error if a leg cannot be built.
    pub fn new(
        swap_type: SwapType,
        fixed: CrossCurrencyFixedLegTerms,
        floating: CrossCurrencyFixedVsFloatingLegTerms,
    ) -> Result<Self> {
        let lag = |days: Natural| {
            Integer::try_from(days)
                .map_err(|_| QlError::InvalidArgument(format!("payment lag {days} too large")))
        };
        let spec = FloatingLegSpec {
            payment_convention: Some(floating.payment_convention),
            payment_lag: lag(floating.payment_lag)?,
            payment_calendar: Some(floating.payment_calendar.clone()),
            use_indexed_coupons: floating.use_indexed_coupons,
            stub_index_selection: floating.stub_index_selection.clone(),
            ..FloatingLegSpec::new(vec![floating.nominal], Vec::new(), vec![floating.spread])
        };
        let mut floating_leg = floating.index.leg(&floating.schedule, spec)?;
        let mut fixed_leg = FixedRateLeg::new(fixed.schedule.clone())
            .with_notionals(vec![fixed.nominal])
            .with_coupon_rates(
                &[fixed.rate],
                fixed.day_count.clone(),
                Compounding::Simple,
                Frequency::Annual,
            )?
            .with_payment_adjustment(fixed.payment_convention)
            .with_payment_lag(lag(fixed.payment_lag)?)
            .with_payment_calendar(fixed.payment_calendar.clone())
            .build()?;
        let dates = leg_dates(&floating_leg, &fixed_leg)?;
        add_notional_exchanges(
            &mut floating_leg,
            &floating.payment_calendar,
            dates,
            floating.payment_convention,
            floating.nominal,
            0,
        )?;
        add_notional_exchanges(
            &mut fixed_leg,
            &fixed.payment_calendar,
            dates,
            fixed.payment_convention,
            fixed.nominal,
            0,
        )?;
        let swap = match swap_type {
            SwapType::Payer => CrossCurrencySwap::new(
                fixed_leg,
                fixed.currency.clone(),
                floating_leg,
                floating.currency.clone(),
            ),
            SwapType::Receiver => CrossCurrencySwap::new(
                floating_leg,
                floating.currency.clone(),
                fixed_leg,
                fixed.currency.clone(),
            ),
        };
        Ok(Self {
            swap,
            swap_type,
            fixed,
            floating,
        })
    }

    /// Payer or receiver of the fixed leg.
    pub const fn swap_type(&self) -> SwapType {
        self.swap_type
    }

    /// The fixed leg's terms.
    pub const fn fixed(&self) -> &CrossCurrencyFixedLegTerms {
        &self.fixed
    }

    /// The floating leg's terms.
    pub const fn floating(&self) -> &CrossCurrencyFixedVsFloatingLegTerms {
        &self.floating
    }

    /// The cross-currency swap.
    pub const fn cross_currency_swap(&self) -> &CrossCurrencySwap {
        &self.swap
    }

    const fn fixed_index(&self) -> Size {
        match self.swap_type {
            SwapType::Payer => 0,
            SwapType::Receiver => 1,
        }
    }

    /// The fixed rate that makes the swap worth zero.
    ///
    /// # Errors
    /// Returns an error if the fixed leg's BPS is zero.
    pub fn fair_rate(&self, results: &CrossCurrencySwapResults) -> Result<Rate> {
        results.fair(self.fixed.rate, self.fixed_index(), "Fair fixed rate")
    }

    /// The floating spread that makes the swap worth zero.
    ///
    /// # Errors
    /// Returns an error if the floating leg's BPS is zero.
    pub fn fair_spread(&self, results: &CrossCurrencySwapResults) -> Result<Spread> {
        results.fair(self.floating.spread, 1 - self.fixed_index(), "Fair spread")
    }
}

macro_rules! cross_currency_instrument {
    ($name:ident) => {
        impl AsRef<CrossCurrencySwap> for $name {
            fn as_ref(&self) -> &CrossCurrencySwap {
                &self.swap
            }
        }

        impl AsRef<Swap> for $name {
            fn as_ref(&self) -> &Swap {
                &self.swap.swap
            }
        }

        impl Instrument for $name {
            fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
                self.swap.is_expired(evaluation_date)
            }
        }
    };
}

cross_currency_instrument!(ConstNotionalCrossCurrencyBasisSwap);
cross_currency_instrument!(ConstNotionalCrossCurrencyFixedVsFloatingSwap);
