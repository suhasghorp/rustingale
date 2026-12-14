//! Discounting FX-forward engine
//! (`ql/pricingengines/forward/discountingfxforwardengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Quote, Result, ql_require};
use rustingale_instruments::{FxForward, FxForwardResults, PricingEngine};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Date;

/// Prices an [`FxForward`] by discounting each nominal on its currency's
/// curve from maturity to settlement, converting at the spot rate (target
/// per unit of source currency) (`QuantLib::DiscountingFxForwardEngine`).
#[derive(Clone)]
pub struct DiscountingFxForwardEngine {
    source_curve: Arc<dyn YieldTermStructure>,
    target_curve: Arc<dyn YieldTermStructure>,
    spot_fx: Arc<dyn Quote>,
    evaluation_date: Date,
}

impl std::fmt::Debug for DiscountingFxForwardEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DiscountingFxForwardEngine")
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl DiscountingFxForwardEngine {
    /// Engine on the source- and target-currency curves and the spot rate,
    /// settling from `evaluation_date`.
    pub fn new(
        source_curve: Arc<dyn YieldTermStructure>,
        target_curve: Arc<dyn YieldTermStructure>,
        spot_fx: Arc<dyn Quote>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            source_curve,
            target_curve,
            spot_fx,
            evaluation_date,
        }
    }

    /// The source-currency curve.
    pub const fn source_currency_discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.source_curve
    }

    /// The target-currency curve.
    pub const fn target_currency_discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
        &self.target_curve
    }

    /// The spot rate.
    pub const fn spot_fx(&self) -> &Arc<dyn Quote> {
        &self.spot_fx
    }
}

impl PricingEngine<FxForward> for DiscountingFxForwardEngine {
    type Results = FxForwardResults;

    fn calculate(&self, forward: &FxForward) -> Result<FxForwardResults> {
        let maturity = forward.maturity_date();
        let settlement = forward.settlement_date(self.evaluation_date)?;
        let source_ref = self.source_curve.reference_date();
        let target_ref = self.target_curve.reference_date();
        ql_require!(
            source_ref <= settlement,
            "source currency discount curve reference date ({source_ref}) must be on or before \
             settlement date ({settlement})"
        );
        ql_require!(
            target_ref <= settlement,
            "target currency discount curve reference date ({target_ref}) must be on or before \
             settlement date ({settlement})"
        );
        let spot = self.spot_fx.value()?;
        ql_require!(spot > 0.0, "spot FX rate must be positive");

        let df_source_settlement = self.source_curve.discount(settlement, false)?;
        let df_target_settlement = self.target_curve.discount(settlement, false)?;
        let df_source = self.source_curve.discount(maturity, false)? / df_source_settlement;
        let df_target = self.target_curve.discount(maturity, false)? / df_target_settlement;

        let pv_source = forward.source_nominal() * df_source;
        let pv_target = forward.target_nominal() * df_target;
        let pv_target_in_source = pv_target / spot;
        let npv_at_settlement = if forward.pay_source_currency() {
            pv_target_in_source - pv_source
        } else {
            pv_source - pv_target_in_source
        };
        let npv_source = npv_at_settlement * df_source_settlement;
        let npv_target = npv_at_settlement * spot * df_target_settlement;

        let additional_results = [
            ("spotFx", spot),
            ("sourceCurrencyDiscountFactor", df_source),
            ("targetCurrencyDiscountFactor", df_target),
            (
                "sourceCurrencySettlementDiscountFactor",
                df_source_settlement,
            ),
            (
                "targetCurrencySettlementDiscountFactor",
                df_target_settlement,
            ),
            ("sourceCurrencyPV", pv_source),
            ("targetCurrencyPV", pv_target),
        ]
        .into_iter()
        .map(|(name, value)| (name.to_owned(), value))
        .collect();
        Ok(FxForwardResults {
            value: npv_source,
            npv_source_currency: npv_source,
            npv_target_currency: npv_target,
            fair_forward_rate: spot * df_source / df_target,
            additional_results,
        })
    }
}
