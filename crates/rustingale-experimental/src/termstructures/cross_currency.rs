//! Rate helpers over cross-currency swaps
//! (`ql/experimental/termstructures/crosscurrencyratehelpers.{hpp,cpp}`).
//!
//! Each helper bootstraps the discount curve of one leg; the other leg is in
//! the collateral currency and discounted on the collateral curve. The
//! swaps are at par, with unit notionals, so no spot FX rate is needed. All
//! the indices forecast on their own curves.

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, Leg, StubIndexSelection};
use rustingale_core::{
    Integer, Natural, QlError, Quote, Rate, Real, Result, SimpleQuote, ql_require,
};
use rustingale_currencies::{Currency, ExchangeRateManager};
use rustingale_engines::ratehelpers::curve_snapshot;
use rustingale_indexes::InterestRateIndex;
use rustingale_instruments::{
    ConstNotionalCrossCurrencyBasisSwap, ConstNotionalCrossCurrencyFixedVsFloatingSwap,
    CrossCurrencyFixedLegTerms, CrossCurrencyFixedVsFloatingLegTerms,
    CrossCurrencyFloatingLegTerms, CrossCurrencySwap, FloatingLegIndex, PricingEngine, SwapType,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Period, Schedule,
    TimeUnit,
};

use crate::fx::{
    DiscountingMtmCrossCurrencyBasisSwapEngine, FxLeg, MtmCrossCurrencyBasisSwap,
    MtmCrossCurrencyBasisSwapTerms,
};

const BASIS_POINT: Real = 1.0e-4;
const SAMPLE_FIXED_RATE: Rate = 0.01;

/// The dates and conventions shared by the legs of a cross-currency helper.
#[derive(Debug, Clone)]
pub struct CrossCurrencyHelperTerms {
    /// The swap's tenor.
    pub tenor: Period,
    /// Business days from the evaluation date to the start of the swap.
    pub fixing_days: Natural,
    /// The calendar of both legs.
    pub calendar: Calendar,
    /// The convention of both legs.
    pub convention: BusinessDayConvention,
    /// End-of-month rolling.
    pub end_of_month: bool,
    /// Payment lag of the coupons, in business days. Notional exchanges
    /// are not lagged unless a helper says otherwise.
    pub payment_lag: Natural,
}

impl CrossCurrencyHelperTerms {
    /// Terms without payment lag.
    pub const fn new(
        tenor: Period,
        fixing_days: Natural,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        Self {
            tenor,
            fixing_days,
            calendar,
            convention,
            end_of_month,
            payment_lag: 0,
        }
    }

    /// The schedule of a leg paying every `frequency`, with an unadjusted
    /// termination date.
    fn schedule(&self, frequency: Period, evaluation_date: Date) -> Result<Schedule> {
        ql_require!(
            self.tenor >= frequency,
            "XCCY instrument tenor should not be smaller than coupon frequency."
        );
        let reference = self
            .calendar
            .adjust(evaluation_date, BusinessDayConvention::Following);
        let start = self.calendar.advance(
            reference,
            self.fixing_days as Integer,
            TimeUnit::Days,
            self.convention,
            false,
        )?;
        MakeSchedule::new()
            .from(start)
            .to(start + self.tenor)
            .with_tenor(frequency)
            .with_calendar(self.calendar.clone())
            .with_convention(self.convention)
            .end_of_month(self.end_of_month)
            .backwards()
            .build()
    }

    /// The payment lag as the legs take it.
    fn payment_lag(&self) -> Result<Integer> {
        Integer::try_from(self.payment_lag).map_err(|_| {
            QlError::InvalidArgument(format!("payment lag {} too large", self.payment_lag))
        })
    }
}

/// A floating leg of a cross-currency helper's swap.
#[derive(Debug, Clone)]
pub struct CrossCurrencyHelperLeg {
    /// The index, forecasting on its own curve.
    pub index: FloatingLegIndex,
    /// The payment frequency. `None` and [`Frequency::NoFrequency`] both
    /// take the tenor of an Ibor index, and are rejected for an overnight
    /// one.
    pub payment_frequency: Option<Frequency>,
    /// Index selection for irregular Ibor coupons.
    pub stub_index_selection: Option<StubIndexSelection>,
}

impl CrossCurrencyHelperLeg {
    /// A leg with C++'s defaults.
    pub const fn new(index: FloatingLegIndex) -> Self {
        Self {
            index,
            payment_frequency: None,
            stub_index_selection: None,
        }
    }

    /// The payment frequency, if one was actually given.
    fn given_frequency(&self) -> Option<Frequency> {
        self.payment_frequency
            .filter(|&f| f != Frequency::NoFrequency)
    }

    fn currency(&self) -> Currency {
        match &self.index {
            FloatingLegIndex::Ibor(index) => index.currency().clone(),
            FloatingLegIndex::Overnight(index, _) => index.currency().clone(),
        }
    }

    fn schedule(
        &self,
        terms: &CrossCurrencyHelperTerms,
        frequency: Option<Frequency>,
        evaluation_date: Date,
    ) -> Result<Schedule> {
        let period = match (frequency, &self.index) {
            (Some(frequency), _) => Period::from_frequency(frequency)?,
            (None, FloatingLegIndex::Ibor(index)) => index.tenor(),
            (None, FloatingLegIndex::Overnight(..)) => {
                return Err(QlError::InvalidArgument(
                    "Require payment frequency for overnight indices.".into(),
                ));
            }
        };
        terms.schedule(period, evaluation_date)
    }

    /// The index, with telescopic value dates built against
    /// `evaluation_date` unless another date is set.
    fn dated_index(&self, evaluation_date: Date) -> FloatingLegIndex {
        match self.index.clone() {
            FloatingLegIndex::Overnight(index, mut conventions) => {
                conventions.evaluation_date = conventions.evaluation_date.or(Some(evaluation_date));
                FloatingLegIndex::Overnight(index, conventions)
            }
            ibor @ FloatingLegIndex::Ibor(_) => ibor,
        }
    }
}

/// The dates of a helper's swap.
#[derive(Debug, Clone, Copy)]
struct SwapDates {
    earliest: Date,
    maturity: Date,
    latest_relevant: Date,
}

impl SwapDates {
    /// The dates of `coupons`, as start, end and payment dates, and of the
    /// `exchanges`.
    fn new(
        coupons: impl Iterator<Item = (Date, Date, Date)>,
        exchanges: impl Iterator<Item = Date>,
    ) -> Result<Self> {
        let dates = coupons
            .map(|(start, end, payment)| Self {
                earliest: start,
                maturity: end,
                latest_relevant: end.max(payment),
            })
            .reduce(|a, b| Self {
                earliest: a.earliest.min(b.earliest),
                maturity: a.maturity.max(b.maturity),
                latest_relevant: a.latest_relevant.max(b.latest_relevant),
            })
            .ok_or_else(|| QlError::InvalidOperation("no coupons in swap".into()))?;
        Ok(Self {
            latest_relevant: exchanges.fold(dates.latest_relevant, Date::max),
            ..dates
        })
    }

    fn of_legs<'a>(legs: impl Iterator<Item = &'a Leg> + Clone) -> Result<Self> {
        Self::new(
            legs.clone()
                .flatten()
                .filter_map(|cf| cf.as_coupon())
                .map(|c| (c.accrual_start_date(), c.accrual_end_date(), c.date())),
            legs.flatten().map(|cf| cf.date()),
        )
    }
}

/// The value of `swap`'s received leg less that of its paid leg, and their
/// BPS per unit of rate, each leg discounted on its own curve and counting
/// flows on the curves' reference date.
fn par_swap_value(
    swap: &CrossCurrencySwap,
    paid_curve: &dyn YieldTermStructure,
    received_curve: &dyn YieldTermStructure,
    evaluation_date: Date,
) -> Result<(Real, [Real; 2])> {
    let leg = |i, curve: &dyn YieldTermStructure| -> Result<(Real, Real)> {
        let reference = Some(curve.reference_date());
        CashFlows::npvbps(
            swap.swap().leg(i)?,
            curve,
            true,
            reference,
            reference,
            evaluation_date,
        )
    };
    let (paid, paid_bps) = leg(0, paid_curve)?;
    let (received, received_bps) = leg(1, received_curve)?;
    Ok((
        received - paid,
        [paid_bps / BASIS_POINT, received_bps / BASIS_POINT],
    ))
}

/// The terms of a cross-currency basis-swap helper.
///
/// The legs are told apart by their role in the FX pair; for EUR/USD, euros
/// are the base currency and dollars the quote currency.
#[derive(Clone)]
pub struct CrossCurrencyBasisSwapHelperTerms {
    /// Dates and conventions.
    pub common: CrossCurrencyHelperTerms,
    /// The base-currency leg.
    pub fx_base: CrossCurrencyHelperLeg,
    /// The quote-currency leg. Without a payment frequency, it takes that of
    /// the base-currency leg, and the tenor of its index if there is none.
    pub fx_quote: CrossCurrencyHelperLeg,
    /// The discount curve of the collateral currency.
    pub collateral_curve: Arc<dyn YieldTermStructure>,
    /// The leg in the collateral currency.
    pub collateral_leg: FxLeg,
    /// The leg the basis is quoted on.
    pub basis_leg: FxLeg,
    /// Overrides the indexed/par default of Ibor coupons on both legs.
    pub use_indexed_coupons: Option<bool>,
}

impl std::fmt::Debug for CrossCurrencyBasisSwapHelperTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CrossCurrencyBasisSwapHelperTerms")
            .field("common", &self.common)
            .field("fx_base", &self.fx_base)
            .field("fx_quote", &self.fx_quote)
            .field("collateral_leg", &self.collateral_leg)
            .field("basis_leg", &self.basis_leg)
            .field("use_indexed_coupons", &self.use_indexed_coupons)
            .finish_non_exhaustive()
    }
}

impl CrossCurrencyBasisSwapHelperTerms {
    /// The legs of the helper's swap: unit notionals and no spreads.
    fn legs(&self, evaluation_date: Date) -> Result<[CrossCurrencyFloatingLegTerms; 2]> {
        let base_frequency = self.fx_base.given_frequency();
        let quote_frequency = self.fx_quote.given_frequency().or(base_frequency);
        let payment_lag = self.common.payment_lag()?;
        let leg = |leg: &CrossCurrencyHelperLeg, frequency| -> Result<_> {
            Ok(CrossCurrencyFloatingLegTerms {
                payment_lag,
                stub_index_selection: leg.stub_index_selection.clone(),
                ..CrossCurrencyFloatingLegTerms::new(
                    1.0,
                    leg.currency(),
                    leg.schedule(&self.common, frequency, evaluation_date)?,
                    leg.dated_index(evaluation_date),
                    0.0,
                )
            })
        };
        Ok([
            leg(&self.fx_base, base_frequency)?,
            leg(&self.fx_quote, quote_frequency)?,
        ])
    }
}

/// Helper for bootstrapping a discount curve over the basis of
/// constant-notional cross-currency swaps
/// (`QuantLib::ConstNotionalCrossCurrencyBasisSwapRateHelper`).
#[derive(Clone)]
pub struct ConstNotionalCrossCurrencyBasisSwapRateHelper {
    quote: Arc<dyn Quote>,
    terms: CrossCurrencyBasisSwapHelperTerms,
    evaluation_date: Date,
    swap: ConstNotionalCrossCurrencyBasisSwap,
    dates: SwapDates,
}

impl ConstNotionalCrossCurrencyBasisSwapRateHelper {
    /// Helper quoting the basis on the given terms. With
    /// `payment_lag_on_notional_exchanges`, both exchanges are lagged like
    /// the coupons, so that the last one settles with the last coupon.
    ///
    /// # Errors
    /// Returns an error if the tenor is shorter than a payment period, an
    /// overnight leg has no payment frequency, or the swap cannot be built.
    pub fn new(
        basis: Arc<dyn Quote>,
        terms: CrossCurrencyBasisSwapHelperTerms,
        payment_lag_on_notional_exchanges: bool,
        evaluation_date: Date,
    ) -> Result<Self> {
        let [base, quote] = terms.legs(evaluation_date)?;
        let swap = ConstNotionalCrossCurrencyBasisSwap::new(
            base,
            quote,
            terms.use_indexed_coupons,
            payment_lag_on_notional_exchanges,
        )?;
        let dates = SwapDates::of_legs(swap.cross_currency_swap().swap().legs().iter())?;
        Ok(Self {
            quote: basis,
            terms,
            evaluation_date,
            swap,
            dates,
        })
    }

    /// The par swap: unit notionals and no spreads, paying the
    /// base-currency leg.
    pub const fn swap(&self) -> &ConstNotionalCrossCurrencyBasisSwap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &CrossCurrencyBasisSwapHelperTerms {
        &self.terms
    }

    fn implied_quote_on(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let collateral = self.terms.collateral_curve.as_ref();
        let (base_curve, quote_curve) = match self.terms.collateral_leg {
            FxLeg::Base => (collateral, ts),
            FxLeg::Quote => (ts, collateral),
        };
        let (value, [base_bps, quote_bps]) = par_swap_value(
            self.swap.cross_currency_swap(),
            base_curve,
            quote_curve,
            self.evaluation_date,
        )?;
        let bps = match self.terms.basis_leg {
            FxLeg::Base => -base_bps,
            FxLeg::Quote => quote_bps,
        };
        ql_require!(bps != 0.0, "null BPS");
        Ok(-value / bps)
    }
}

/// When and how the resettable leg of a mark-to-market helper is reset.
#[derive(Debug, Clone)]
pub struct FxResetTerms {
    /// The leg whose notional is reset.
    pub resettable_leg: FxLeg,
    /// Business days from each FX fixing to the accrual start.
    pub fixing_days: Natural,
    /// The calendar of the FX fixings; with fixing days, `None` takes the
    /// helper's.
    pub fixing_calendar: Option<Calendar>,
    /// Historical rates of resets that are already fixed.
    pub fx_fixings: Option<Arc<ExchangeRateManager>>,
}

impl FxResetTerms {
    /// Resets fixing on the accrual start dates.
    pub const fn new(resettable_leg: FxLeg) -> Self {
        Self {
            resettable_leg,
            fixing_days: 0,
            fixing_calendar: None,
            fx_fixings: None,
        }
    }
}

/// Helper for bootstrapping a discount curve over the basis of
/// cross-currency swaps whose notional on one leg is reset to the FX rate
/// (`QuantLib::MtMCrossCurrencyBasisSwapRateHelper`).
///
/// The indices must be in different currencies.
#[derive(Clone)]
#[doc(alias = "MtMCrossCurrencyBasisSwapRateHelper")]
pub struct MtmCrossCurrencyBasisSwapRateHelper {
    quote: Arc<dyn Quote>,
    terms: CrossCurrencyBasisSwapHelperTerms,
    fx_fixings: Option<Arc<ExchangeRateManager>>,
    evaluation_date: Date,
    swap: MtmCrossCurrencyBasisSwap,
    dates: SwapDates,
}

impl MtmCrossCurrencyBasisSwapRateHelper {
    /// Helper quoting the basis on the given terms.
    ///
    /// # Errors
    /// Returns an error if the tenor is shorter than a payment period, an
    /// overnight leg has no payment frequency, or the swap cannot be built.
    pub fn new(
        basis: Arc<dyn Quote>,
        terms: CrossCurrencyBasisSwapHelperTerms,
        resets: FxResetTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        let [base, quote] = terms.legs(evaluation_date)?;
        let convention = terms.common.convention;
        let swap = MtmCrossCurrencyBasisSwap::new(MtmCrossCurrencyBasisSwapTerms {
            fx_reset_fixing_days: resets.fixing_days,
            fx_reset_fixing_calendar: resets.fixing_calendar,
            fx_base_payment_convention: convention,
            fx_quote_payment_convention: convention,
            use_indexed_coupons: terms.use_indexed_coupons,
            ..MtmCrossCurrencyBasisSwapTerms::new(FxLeg::Base, base, quote, resets.resettable_leg)
        })?;
        let constant = SwapDates::of_legs(std::iter::once(swap.constant_leg()))?;
        let resetting = SwapDates::new(
            swap.resetting_leg()
                .iter()
                .filter_map(|flow| flow.as_coupon())
                .map(|c| (c.accrual_start_date(), c.accrual_end_date(), c.date())),
            std::iter::empty(),
        )?;
        let dates = SwapDates {
            earliest: constant.earliest.min(resetting.earliest),
            maturity: constant.maturity.max(resetting.maturity),
            latest_relevant: constant.latest_relevant.max(resetting.latest_relevant),
        };
        Ok(Self {
            quote: basis,
            terms,
            fx_fixings: resets.fx_fixings,
            evaluation_date,
            swap,
            dates,
        })
    }

    /// The par swap: unit notionals and no spreads, paying the
    /// base-currency leg.
    pub const fn swap(&self) -> &MtmCrossCurrencyBasisSwap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &CrossCurrencyBasisSwapHelperTerms {
        &self.terms
    }

    fn implied_quote_on(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let curve = curve_snapshot(ts)?;
        let collateral = Arc::clone(&self.terms.collateral_curve);
        let (base_curve, quote_curve) = match self.terms.collateral_leg {
            FxLeg::Base => (collateral, curve),
            FxLeg::Quote => (curve, collateral),
        };
        let mut engine = DiscountingMtmCrossCurrencyBasisSwapEngine::new(
            self.swap.currency(FxLeg::Quote).clone(),
            quote_curve,
            self.swap.currency(FxLeg::Base).clone(),
            base_curve,
            Arc::new(SimpleQuote::new(1.0)),
            self.evaluation_date,
        )
        .with_include_settlement_date_flows(true);
        if let Some(fixings) = &self.fx_fixings {
            engine = engine.with_fx_fixings(Arc::clone(fixings));
        }
        let results = engine.calculate(&self.swap)?;
        self.swap.fair_spread(self.terms.basis_leg, &results)
    }
}

/// The fixed leg of a [`ConstNotionalCrossCurrencySwapRateHelper`].
#[derive(Debug, Clone)]
pub struct CrossCurrencyHelperFixedLeg {
    /// The payment frequency.
    pub frequency: Frequency,
    /// The accrual day counter.
    pub day_count: DayCounter,
}

/// Helper for bootstrapping a discount curve over the fixed rate of
/// constant-notional cross-currency swaps against a floating rate
/// (`QuantLib::ConstNotionalCrossCurrencySwapRateHelper`).
///
/// Both legs roll and pay on the helper's calendar and convention; the
/// index only supplies its fixings.
#[derive(Clone)]
pub struct ConstNotionalCrossCurrencySwapRateHelper {
    fixed_rate: Arc<dyn Quote>,
    collateral_curve: Arc<dyn YieldTermStructure>,
    collateral_on_fixed_leg: bool,
    evaluation_date: Date,
    swap: ConstNotionalCrossCurrencyFixedVsFloatingSwap,
    dates: SwapDates,
}

impl ConstNotionalCrossCurrencySwapRateHelper {
    /// Helper quoting the fixed rate of the swap of `fixed` against
    /// `floating`. The leg in the collateral currency, the fixed one if
    /// `collateral_on_fixed_leg`, is discounted on `collateral_curve`.
    ///
    /// # Errors
    /// Returns an error if the tenor is shorter than a payment period, an
    /// overnight index has no payment frequency, or the swap cannot be
    /// built.
    #[expect(
        clippy::too_many_arguments,
        reason = "the rest of the long C++ argument list is grouped in the leg terms"
    )]
    pub fn new(
        fixed_rate: Arc<dyn Quote>,
        terms: CrossCurrencyHelperTerms,
        fixed: CrossCurrencyHelperFixedLeg,
        floating: &CrossCurrencyHelperLeg,
        use_indexed_coupons: Option<bool>,
        collateral_curve: Arc<dyn YieldTermStructure>,
        collateral_on_fixed_leg: bool,
        evaluation_date: Date,
    ) -> Result<Self> {
        let fixed_schedule =
            terms.schedule(Period::from_frequency(fixed.frequency)?, evaluation_date)?;
        let floating_schedule =
            floating.schedule(&terms, floating.given_frequency(), evaluation_date)?;
        let swap = ConstNotionalCrossCurrencyFixedVsFloatingSwap::new(
            SwapType::Payer,
            CrossCurrencyFixedLegTerms {
                nominal: 1.0,
                currency: Currency::default(),
                schedule: fixed_schedule,
                rate: SAMPLE_FIXED_RATE,
                day_count: fixed.day_count,
                payment_convention: terms.convention,
                payment_lag: terms.payment_lag,
                payment_calendar: terms.calendar.clone(),
            },
            CrossCurrencyFixedVsFloatingLegTerms {
                nominal: 1.0,
                currency: floating.currency(),
                schedule: floating_schedule,
                index: floating.dated_index(evaluation_date),
                spread: 0.0,
                payment_convention: terms.convention,
                payment_lag: terms.payment_lag,
                payment_calendar: terms.calendar,
                use_indexed_coupons,
                stub_index_selection: floating.stub_index_selection.clone(),
            },
        )?;
        let dates = SwapDates::of_legs(swap.cross_currency_swap().swap().legs().iter())?;
        Ok(Self {
            fixed_rate,
            collateral_curve,
            collateral_on_fixed_leg,
            evaluation_date,
            swap,
            dates,
        })
    }

    /// The helper's swap: unit notionals, paying a sample fixed rate. The
    /// fixed leg's currency, which the helper does not know, is empty.
    pub const fn swap(&self) -> &ConstNotionalCrossCurrencyFixedVsFloatingSwap {
        &self.swap
    }

    fn implied_quote_on(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let collateral = self.collateral_curve.as_ref();
        let (fixed_curve, floating_curve) = if self.collateral_on_fixed_leg {
            (collateral, ts)
        } else {
            (ts, collateral)
        };
        let (value, [fixed_bps, _]) = par_swap_value(
            self.swap.cross_currency_swap(),
            fixed_curve,
            floating_curve,
            self.evaluation_date,
        )?;
        ql_require!(fixed_bps != 0.0, "null BPS");
        Ok(SAMPLE_FIXED_RATE + value / fixed_bps)
    }
}

macro_rules! cross_currency_helper {
    ($name:ident, $quote:ident) => {
        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("evaluation_date", &self.evaluation_date)
                    .field("dates", &self.dates)
                    .finish_non_exhaustive()
            }
        }

        impl BootstrapHelper<dyn YieldTermStructure> for $name {
            fn quote(&self) -> Result<Real> {
                self.$quote.value()
            }

            fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
                self.implied_quote_on(ts)
            }

            fn earliest_date(&self) -> Date {
                self.dates.earliest
            }

            fn maturity_date(&self) -> Date {
                self.dates.maturity
            }

            fn latest_relevant_date(&self) -> Date {
                self.dates.latest_relevant
            }

            fn pillar_date(&self) -> Date {
                self.dates.latest_relevant
            }
        }
    };
}

cross_currency_helper!(ConstNotionalCrossCurrencyBasisSwapRateHelper, quote);
cross_currency_helper!(MtmCrossCurrencyBasisSwapRateHelper, quote);
cross_currency_helper!(ConstNotionalCrossCurrencySwapRateHelper, fixed_rate);
