//! Discounting engine for constant-notional cross-currency swaps
//! (`ql/pricingengines/swap/discountingconstnotionalcrosscurrencyswapengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlows;
use rustingale_core::{QlError, Quote, Result, ql_require};
use rustingale_currencies::Currency;
use rustingale_instruments::{
    CrossCurrencySwap, CrossCurrencySwapResults, Instrument, PricingEngine, SwapResults,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use super::discounting_swap_engine::ordinal;

/// Discounts each leg of a cross-currency swap on its currency's curve
/// and converts the foreign legs to the domestic currency at the spot
/// rate (`QuantLib::DiscountingConstNotionalCrossCurrencySwapEngine`).
///
/// The spot quote is in units of the domestic currency per unit of the
/// foreign one, for settlement on the valuation date; with an FX
/// settlement date it is moved to the curves' reference date through the
/// discount factors of both curves. Both curves must share their reference
/// date. As in C++, flows on the settlement date are excluded unless
/// [`Self::with_include_settlement_date_flows`].
#[derive(Clone)]
pub struct DiscountingConstNotionalCrossCurrencySwapEngine {
    domestic_currency: Currency,
    domestic_curve: Arc<dyn YieldTermStructure>,
    foreign_currency: Currency,
    foreign_curve: Arc<dyn YieldTermStructure>,
    spot_fx: Arc<dyn Quote>,
    evaluation_date: Date,
    include_settlement_date_flows: bool,
    settlement_date: Option<Date>,
    npv_date: Option<Date>,
    spot_fx_settle_date: Option<Date>,
}

impl std::fmt::Debug for DiscountingConstNotionalCrossCurrencySwapEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingConstNotionalCrossCurrencySwapEngine")
            .field("domestic_currency", &self.domestic_currency)
            .field("foreign_currency", &self.foreign_currency)
            .field("evaluation_date", &self.evaluation_date)
            .field("settlement_date", &self.settlement_date)
            .field("npv_date", &self.npv_date)
            .field("spot_fx_settle_date", &self.spot_fx_settle_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingConstNotionalCrossCurrencySwapEngine {
    /// The engine on the domestic and foreign curves and the spot rate
    /// (domestic per foreign), as of `evaluation_date`.
    pub fn new(
        domestic_currency: Currency,
        domestic_curve: Arc<dyn YieldTermStructure>,
        foreign_currency: Currency,
        foreign_curve: Arc<dyn YieldTermStructure>,
        spot_fx: Arc<dyn Quote>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            domestic_currency,
            domestic_curve,
            foreign_currency,
            foreign_curve,
            spot_fx,
            evaluation_date,
            include_settlement_date_flows: false,
            settlement_date: None,
            npv_date: None,
            spot_fx_settle_date: None,
        }
    }

    /// Whether flows on the settlement date count.
    #[must_use]
    pub const fn with_include_settlement_date_flows(mut self, include: bool) -> Self {
        self.include_settlement_date_flows = include;
        self
    }

    /// The settlement date, instead of the curves' reference date.
    #[must_use]
    pub const fn with_settlement_date(mut self, date: Date) -> Self {
        self.settlement_date = Some(date);
        self
    }

    /// The date values are discounted to, instead of the curves' reference
    /// date.
    #[must_use]
    pub const fn with_npv_date(mut self, date: Date) -> Self {
        self.npv_date = Some(date);
        self
    }

    /// The settlement date of the spot quote, instead of the curves'
    /// reference date.
    #[must_use]
    pub const fn with_spot_fx_settle_date(mut self, date: Date) -> Self {
        self.spot_fx_settle_date = Some(date);
        self
    }

    fn not_before(date: Option<Date>, reference: Date, what: &str) -> Result<Date> {
        match date {
            None => Ok(reference),
            Some(d) => {
                ql_require!(
                    d >= reference,
                    "{what} ({d}) cannot be before discount curve reference date ({reference})"
                );
                Ok(d)
            }
        }
    }

    fn value(&self, swap: &CrossCurrencySwap) -> Result<CrossCurrencySwapResults> {
        ql_require!(
            self.domestic_curve.reference_date() == self.foreign_curve.reference_date(),
            "Term structures should have the same reference date."
        );
        let reference = self.domestic_curve.reference_date();
        let settlement = Self::not_before(self.settlement_date, reference, "Settlement date")?;
        let valuation = Self::not_before(self.npv_date, reference, "NPV date")?;
        let fx_settle =
            Self::not_before(self.spot_fx_settle_date, reference, "FX settlement date")?;
        let legs = swap.swap().legs();
        let n = legs.len();
        let mut results = CrossCurrencySwapResults {
            swap: SwapResults {
                valuation_date: Some(valuation),
                ..SwapResults::default()
            },
            in_ccy_leg_npv: Vec::with_capacity(n),
            in_ccy_leg_bps: Vec::with_capacity(n),
            npv_date_discounts: Vec::with_capacity(n),
        };
        let discount_from_ref = |curve: &dyn YieldTermStructure, d: Option<Date>| -> Result<_> {
            match d {
                Some(d) if d >= reference => Ok(Some(curve.discount(d, false)?)),
                _ => Ok(None),
            }
        };
        for (j, ((leg, &sign), currency)) in legs
            .iter()
            .zip(swap.swap().payer_signs())
            .zip(swap.currencies())
            .enumerate()
        {
            let leg_result = || -> Result<_> {
                let domestic = *currency == self.domestic_currency;
                let curve = if domestic {
                    self.domestic_curve.as_ref()
                } else {
                    ql_require!(
                        *currency == self.foreign_currency,
                        "leg ccy ({}) must be domesticCcy ({}) or foreignCcy ({})",
                        currency,
                        self.domestic_currency,
                        self.foreign_currency
                    );
                    self.foreign_curve.as_ref()
                };
                let npv_date_discount = curve.discount(valuation, false)?;
                let (npv, bps) = CashFlows::npvbps(
                    leg,
                    curve,
                    self.include_settlement_date_flows,
                    Some(settlement),
                    Some(valuation),
                    self.evaluation_date,
                )?;
                let (npv, bps) = (npv * sign, bps * sign);
                let fx = if domestic {
                    1.0
                } else {
                    let mut spot = self.spot_fx.value()?;
                    if fx_settle != reference {
                        let domestic_df = self.domestic_curve.discount(fx_settle, false)?;
                        let foreign_df = self.foreign_curve.discount(fx_settle, false)?;
                        ql_require!(
                            foreign_df != 0.0,
                            "Discount Factor associated with currency {} at maturity {fx_settle} \
                             cannot be zero",
                            self.foreign_currency
                        );
                        spot *= domestic_df / foreign_df;
                    }
                    spot
                };
                let start = discount_from_ref(curve, CashFlows::start_date(leg))?;
                let end = discount_from_ref(curve, CashFlows::maturity_date(leg))?;
                Ok((npv, bps, fx, npv_date_discount, start, end))
            };
            let (npv, bps, fx, npv_date_discount, start, end) = leg_result()
                .map_err(|e| QlError::InvalidOperation(format!("{} leg: {e}", ordinal(j + 1))))?;
            results.in_ccy_leg_npv.push(npv);
            results.in_ccy_leg_bps.push(bps);
            results.npv_date_discounts.push(npv_date_discount);
            results.swap.leg_npv.push(npv * fx);
            results.swap.leg_bps.push(bps * fx);
            results.swap.start_discounts.push(start);
            results.swap.end_discounts.push(end);
            results.swap.value += npv * fx;
        }
        Ok(results)
    }
}

impl<I> PricingEngine<I> for DiscountingConstNotionalCrossCurrencySwapEngine
where
    I: AsRef<CrossCurrencySwap> + Instrument,
{
    type Results = CrossCurrencySwapResults;

    fn calculate(&self, instrument: &I) -> Result<CrossCurrencySwapResults> {
        let swap = instrument.as_ref();
        if instrument.is_expired(self.evaluation_date)? {
            return Ok(CrossCurrencySwapResults::expired(
                swap.swap().number_of_legs(),
            ));
        }
        self.value(swap)
    }
}
