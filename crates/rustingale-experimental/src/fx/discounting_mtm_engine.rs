//! Discounting engine for mark-to-market cross-currency basis swaps
//! (`ql/experimental/fx/discountingmtmcrosscurrencybasisswapengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlows, Leg};
use rustingale_core::{QlError, Quote, Real, Result, ql_require};
use rustingale_currencies::{Currency, ExchangeRateManager};
use rustingale_instruments::{CrossCurrencySwapResults, Instrument, PricingEngine, SwapResults};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use super::fx_reset::{DiscountingFxResetPricer, FxResetPricer};
use super::mtm_cross_currency_basis_swap::{
    FxLeg, MtmCrossCurrencyBasisSwap, MtmCrossCurrencyBasisSwapResults,
};

/// Discounts each leg of a mark-to-market cross-currency basis swap on its
/// currency's curve, converting the resets with a
/// [`DiscountingFxResetPricer`] and the value to the domestic currency at
/// the spot rate
/// (`QuantLib::DiscountingMtMCrossCurrencyBasisSwapEngine`).
///
/// The spot quote is in units of the domestic currency per unit of the
/// foreign one. Unless given, its settlement date is the value date of a
/// rate fixing on the evaluation date under the swap's reset convention, or
/// the curves' reference date if that has no calendar. Resets fixed before
/// the evaluation date need [`Self::with_fx_fixings`]. Flows on the
/// settlement date are excluded unless
/// [`Self::with_include_settlement_date_flows`].
#[derive(Clone)]
#[doc(alias = "DiscountingMtMCrossCurrencyBasisSwapEngine")]
pub struct DiscountingMtmCrossCurrencyBasisSwapEngine {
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
    fx_fixings: Option<Arc<ExchangeRateManager>>,
    enforce_todays_fixing: bool,
}

impl std::fmt::Debug for DiscountingMtmCrossCurrencyBasisSwapEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingMtmCrossCurrencyBasisSwapEngine")
            .field("domestic_currency", &self.domestic_currency)
            .field("foreign_currency", &self.foreign_currency)
            .field("evaluation_date", &self.evaluation_date)
            .field("settlement_date", &self.settlement_date)
            .field("npv_date", &self.npv_date)
            .field("spot_fx_settle_date", &self.spot_fx_settle_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingMtmCrossCurrencyBasisSwapEngine {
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
            fx_fixings: None,
            enforce_todays_fixing: false,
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

    /// The settlement date of the spot quote.
    #[must_use]
    pub const fn with_spot_fx_settle_date(mut self, date: Date) -> Self {
        self.spot_fx_settle_date = Some(date);
        self
    }

    /// The historical FX rates of past resets.
    #[must_use]
    pub fn with_fx_fixings(mut self, fixings: Arc<ExchangeRateManager>) -> Self {
        self.fx_fixings = Some(fixings);
        self
    }

    /// Requires the historical rate of a reset fixing on the evaluation
    /// date, which is otherwise forecast if there is none.
    #[must_use]
    pub const fn with_enforced_todays_fixing(mut self, enforce: bool) -> Self {
        self.enforce_todays_fixing = enforce;
        self
    }

    fn check_date(date: Date, reference: Date, what: &str) -> Result<Date> {
        ql_require!(
            date >= reference,
            "{what} ({date}) cannot be before discount curve reference date ({reference})"
        );
        Ok(date)
    }

    /// Whether `currency` is the domestic one.
    fn is_domestic(&self, currency: &Currency) -> Result<bool> {
        let domestic = *currency == self.domestic_currency;
        ql_require!(
            domestic || *currency == self.foreign_currency,
            "leg ccy ({currency}) must be domesticCcy ({}) or foreignCcy ({})",
            self.domestic_currency,
            self.foreign_currency
        );
        Ok(domestic)
    }

    /// The curve of the domestic or foreign currency.
    const fn curve(&self, domestic: bool) -> &Arc<dyn YieldTermStructure> {
        if domestic {
            &self.domestic_curve
        } else {
            &self.foreign_curve
        }
    }

    fn fx_reset_pricer(
        &self,
        swap: &MtmCrossCurrencyBasisSwap,
        spot_fx_settle_date: Date,
    ) -> Result<DiscountingFxResetPricer> {
        let resettable = swap.terms().resettable_leg;
        let leg = |leg| -> Result<_> {
            let currency = swap.currency(leg);
            let curve = self.curve(self.is_domestic(currency)?);
            Ok((currency.clone(), Arc::clone(curve)))
        };
        let pricer = DiscountingFxResetPricer::new(
            leg(resettable.other())?,
            leg(resettable)?,
            Arc::clone(&self.spot_fx),
            self.is_domestic(swap.currency(resettable))?,
            self.evaluation_date,
        )
        .with_spot_fx_settle_date(spot_fx_settle_date)
        .with_enforced_todays_fixing(self.enforce_todays_fixing);
        Ok(match &self.fx_fixings {
            Some(fixings) => pricer.with_fx_fixings(Arc::clone(fixings)),
            None => pricer,
        })
    }

    /// The resettable leg's flows still to be paid, with the rate and
    /// notional of each coupon added to `results`.
    fn convert_resetting_leg(
        &self,
        swap: &MtmCrossCurrencyBasisSwap,
        pricer: &DiscountingFxResetPricer,
        settlement: Date,
        results: &mut MtmCrossCurrencyBasisSwapResults,
    ) -> Result<Leg> {
        let mut leg = Leg::with_capacity(swap.resetting_leg().len());
        for flow in swap.resetting_leg() {
            let date = flow.date();
            let due =
                date > settlement || (date == settlement && self.include_settlement_date_flows);
            if !due {
                continue;
            }
            if let Some(coupon) = flow.as_coupon() {
                let rate = pricer.fx_rate(coupon.fx_reset())?;
                results.fx_reset_rates.push(rate);
                results
                    .fx_reset_notionals
                    .push(coupon.constant_leg_notional() * rate);
                leg.push(Arc::new(coupon.at_rate(rate)));
            } else {
                leg.push(flow.convert(pricer)?);
            }
        }
        Ok(leg)
    }

    fn value(&self, swap: &MtmCrossCurrencyBasisSwap) -> Result<MtmCrossCurrencyBasisSwapResults> {
        let reference = self.domestic_curve.reference_date();
        ql_require!(
            reference == self.foreign_curve.reference_date(),
            "Term structures should have the same reference date."
        );
        let settlement = Self::check_date(
            self.settlement_date.unwrap_or(reference),
            reference,
            "Settlement date",
        )?;
        let valuation =
            Self::check_date(self.npv_date.unwrap_or(reference), reference, "NPV date")?;
        let convention = swap.fx_reset_convention();
        let fx_settle = match self.spot_fx_settle_date {
            Some(date) => date,
            None if convention.fixing_calendar().is_some() => {
                convention.value_date(self.evaluation_date)?
            }
            None => reference,
        };
        let fx_settle = Self::check_date(fx_settle, reference, "FX settlement date")?;

        // domestic over foreign discount at `date`
        let discount_ratio = |date: Date| -> Result<Real> {
            let domestic = self.domestic_curve.discount(date, false)?;
            let foreign = self.foreign_curve.discount(date, false)?;
            for (discount, currency) in [
                (domestic, &self.domestic_currency),
                (foreign, &self.foreign_currency),
            ] {
                ql_require!(
                    discount != 0.0,
                    "Discount factor for currency {currency} at {date} cannot be zero"
                );
            }
            Ok(domestic / foreign)
        };
        let valuation_date_fx =
            self.spot_fx.value()? * discount_ratio(fx_settle)? / discount_ratio(valuation)?;

        let mut results = MtmCrossCurrencyBasisSwapResults {
            cross_currency: CrossCurrencySwapResults {
                swap: SwapResults {
                    valuation_date: Some(valuation),
                    ..SwapResults::default()
                },
                ..CrossCurrencySwapResults::default()
            },
            npv_date_discount: self.domestic_curve.discount(valuation, false)?,
            ..MtmCrossCurrencyBasisSwapResults::default()
        };
        let resettable = swap.terms().resettable_leg;
        let pricer = self.fx_reset_pricer(swap, fx_settle)?;
        let resetting_leg = self.convert_resetting_leg(swap, &pricer, settlement, &mut results)?;
        for (leg, name) in [(FxLeg::Base, "1st"), (FxLeg::Quote, "2nd")] {
            let flows = if leg == resettable {
                &resetting_leg
            } else {
                swap.constant_leg()
            };
            self.add_leg(
                swap,
                leg,
                flows,
                (settlement, valuation),
                valuation_date_fx,
                &mut results.cross_currency,
            )
            .map_err(|e| QlError::InvalidOperation(format!("{name} leg: {e}")))?;
        }
        Ok(results)
    }

    fn add_leg(
        &self,
        swap: &MtmCrossCurrencyBasisSwap,
        leg: FxLeg,
        flows: &Leg,
        (settlement, valuation): (Date, Date),
        valuation_date_fx: Real,
        results: &mut CrossCurrencySwapResults,
    ) -> Result<()> {
        let domestic = self.is_domestic(swap.currency(leg))?;
        let curve = self.curve(domestic);
        let sign = swap.payer_sign(leg);
        let fx = if domestic { 1.0 } else { valuation_date_fx };
        let (npv, bps) = CashFlows::npvbps(
            flows,
            curve.as_ref(),
            self.include_settlement_date_flows,
            Some(settlement),
            Some(valuation),
            self.evaluation_date,
        )?;
        let (npv, bps) = (npv * sign, bps * sign);
        let (start, end) = swap.leg_dates(leg);
        let discount_from_reference = |date: Option<Date>| {
            date.filter(|&d| d >= curve.reference_date())
                .map(|d| curve.discount(d, false))
                .transpose()
        };
        results
            .npv_date_discounts
            .push(curve.discount(valuation, false)?);
        results.in_ccy_leg_npv.push(npv);
        results.in_ccy_leg_bps.push(bps);
        results.swap.leg_npv.push(npv * fx);
        results.swap.leg_bps.push(bps * fx);
        results
            .swap
            .start_discounts
            .push(discount_from_reference(start)?);
        results
            .swap
            .end_discounts
            .push(discount_from_reference(end)?);
        results.swap.value += npv * fx;
        Ok(())
    }
}

impl PricingEngine<MtmCrossCurrencyBasisSwap> for DiscountingMtmCrossCurrencyBasisSwapEngine {
    type Results = MtmCrossCurrencyBasisSwapResults;

    fn calculate(
        &self,
        swap: &MtmCrossCurrencyBasisSwap,
    ) -> Result<MtmCrossCurrencyBasisSwapResults> {
        if swap.is_expired(self.evaluation_date)? {
            return Ok(MtmCrossCurrencyBasisSwapResults {
                cross_currency: CrossCurrencySwapResults::expired(2),
                ..MtmCrossCurrencyBasisSwapResults::default()
            });
        }
        self.value(swap)
    }
}
