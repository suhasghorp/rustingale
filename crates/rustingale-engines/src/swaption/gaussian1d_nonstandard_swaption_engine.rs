//! Swaptions with varying notionals and rates on a Gaussian one-factor model
//! (`ql/pricingengines/swaption/gaussian1dnonstandardswaptionengine.{hpp,cpp}`).

use std::sync::{Arc, RwLock};

use rustingale_cashflows::OvernightIndexedCoupon;
use rustingale_core::{OptionType, QlError, Real, Result, Size, close, ql_require};
use rustingale_indexes::SwapIndex;
use rustingale_instruments::{
    FloatingLegIndex, Instrument, NonstandardSwap, NonstandardSwapArguments, NonstandardSwaption,
    NonstandardSwaptionResults, PricingEngine, SettlementMethod, SwapType,
};
use rustingale_models::{
    Gaussian1dDiscounting, Gaussian1dModel, Gaussian1dRollback, SwaptionHelper,
};
use rustingale_termstructures::SwaptionVolatilityStructure;
use rustingale_time::{Date, ExerciseType};

use super::basket_generation::{
    BasketGeneratingEngine, BasketGenerator, CalibrationBasketType, ExoticUnderlying, SwapGuess,
};
use super::gaussian1d_exotic_settings::Gaussian1dExoticSettings;

/// Prices European and Bermudan [`NonstandardSwaption`]s by integration over
/// the state of a Gaussian one-factor model
/// (`QuantLib::Gaussian1dNonstandardSwaptionEngine`).
///
/// A date exercises into the coupons whose period starts on or after it, and
/// the redemptions paid with them.
#[derive(Debug)]
pub struct Gaussian1dNonstandardSwaptionEngine<M> {
    model: Arc<RwLock<M>>,
    settings: Gaussian1dExoticSettings,
    evaluation_date: Date,
}

impl<M: Gaussian1dModel> Gaussian1dNonstandardSwaptionEngine<M> {
    /// Engine on `model`, with the fixings known as of `evaluation_date`.
    pub const fn new(
        model: Arc<RwLock<M>>,
        settings: Gaussian1dExoticSettings,
        evaluation_date: Date,
    ) -> Self {
        Self {
            model,
            settings,
            evaluation_date,
        }
    }
}

/// The swap, valued on a date in a state of the model.
struct ConditionalSwap<'a, M> {
    model: &'a M,
    discounting: &'a Gaussian1dDiscounting,
    swap: &'a NonstandardSwap,
    flows: NonstandardSwapArguments,
}

impl<'a, M: Gaussian1dModel> ConditionalSwap<'a, M> {
    fn new(
        model: &'a M,
        discounting: &'a Gaussian1dDiscounting,
        swap: &'a NonstandardSwap,
        evaluation_date: Date,
    ) -> Result<Self> {
        Ok(Self {
            model,
            discounting,
            swap,
            flows: swap.arguments(evaluation_date)?,
        })
    }

    /// What the `i`-th floating flow pays.
    fn floating_amount(&self, i: Size, expiry: Date, y: Real) -> Result<Real> {
        let flows = &self.flows;
        if flows.floating_is_redemption_flow[i] {
            return flows.floating_coupons[i]
                .ok_or_else(|| QlError::MissingData("redemption amount not known".into()));
        }
        let rate = match &flows.index {
            FloatingLegIndex::Ibor(index) => {
                let fixing_date = flows.floating_fixing_dates[i];
                self.model
                    .forward_rate(fixing_date, Some(expiry), y, index)?
            }
            FloatingLegIndex::Overnight(index, _) => {
                let coupon = self.swap.floating_leg()[i]
                    .as_any()
                    .downcast_ref::<OvernightIndexedCoupon>()
                    .ok_or_else(|| {
                        QlError::InvalidArgument("overnight-indexed coupon expected".into())
                    })?;
                let curve = index.forwarding_term_structure();
                self.model.compounded_rate(coupon, expiry, y, curve)?
            }
        };
        Ok(
            (flows.floating_gearings[i] * rate + flows.floating_spreads[i])
                * flows.floating_accrual_times[i]
                * flows.floating_nominals[i],
        )
    }
}

impl<M: Gaussian1dModel> ExoticUnderlying for ConditionalSwap<'_, M> {
    fn value(&self, expiry: Date, y: Real) -> Result<Real> {
        let flows = &self.flows;
        let discount = |pay_date| self.discounting.zerobond(self.model, pay_date, expiry, y);
        let mut value = 0.0;
        let first = flows.floating_reset_dates.partition_point(|&d| d < expiry);
        for (i, &pay_date) in flows.floating_pay_dates.iter().enumerate().skip(first) {
            value += self.floating_amount(i, expiry, y)? * discount(pay_date)?;
        }
        let first = flows.fixed_reset_dates.partition_point(|&d| d < expiry);
        for (&amount, &pay_date) in flows
            .fixed_coupons
            .iter()
            .zip(&flows.fixed_pay_dates)
            .skip(first)
        {
            value -= amount * discount(pay_date)?;
        }
        Ok(match flows.swap_type {
            SwapType::Payer => value,
            SwapType::Receiver => -value,
        })
    }

    fn swap_type(&self) -> SwapType {
        self.flows.swap_type
    }

    fn last_date(&self) -> Result<Date> {
        let last = self.flows.fixed_pay_dates.last().copied();
        last.ok_or_else(|| QlError::InvalidArgument("no fixed flows".into()))
    }

    /// The average nominal, the rate weighted by the nominals, and the
    /// time to the last payment.
    fn initial_guess(&self, expiry: Date) -> Result<SwapGuess> {
        let flows = &self.flows;
        let (mut nominals, mut weighted_rates, mut periods) = (0.0, 0.0, 0.0);
        let first = flows.fixed_reset_dates.partition_point(|&d| d < expiry);
        for (&nominal, &rate) in flows
            .fixed_nominals
            .iter()
            .zip(&flows.fixed_rates)
            .skip(first)
        {
            nominals += nominal;
            // better than zero
            weighted_rates += nominal * if close(rate, 0.0) { 0.03 } else { rate };
            if nominal > 1.0e-8 {
                periods += 1.0;
            }
        }
        ql_require!(
            nominals > 0.0,
            "sum of nominals on fixed leg must be positive ({nominals})"
        );
        let curve = self.model.term_structure();
        let maturity =
            curve.time_from_reference(self.last_date()?) - curve.time_from_reference(expiry);
        Ok([nominals / periods, maturity, weighted_rates / nominals])
    }
}

impl<M: Gaussian1dModel + 'static> PricingEngine<NonstandardSwaption>
    for Gaussian1dNonstandardSwaptionEngine<M>
{
    type Results = NonstandardSwaptionResults;

    fn calculate(&self, swaption: &NonstandardSwaption) -> Result<NonstandardSwaptionResults> {
        ql_require!(
            swaption.settlement_method() != SettlementMethod::ParYieldCurve,
            "cash settled (ParYieldCurve) swaptions not priced with \
             Gaussian1dNonstandardSwaptionEngine"
        );
        let exercise = swaption.exercise();
        ql_require!(
            exercise.exercise().exercise_type() != ExerciseType::American,
            "American exercise is not supported"
        );
        let model = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        let today = model.term_structure().reference_date();
        if swaption.is_expired(today.max(self.evaluation_date))? {
            return Ok(NonstandardSwaptionResults::default());
        }
        let discounting = self.settings.discounting()?;
        let swap = ConditionalSwap::new(
            &*model,
            &discounting,
            swaption.underlying(),
            self.evaluation_date,
        )?;
        let option_type = match swap.swap_type() {
            SwapType::Payer => OptionType::Call,
            SwapType::Receiver => OptionType::Put,
        };
        let dates = exercise.exercise().dates();
        let first = dates.partition_point(|&d| d <= today);
        let rebates = (first..dates.len())
            .map(|i| exercise.rebate(i))
            .collect::<Result<Vec<_>>>()?;
        let rollback = Gaussian1dRollback::new(&*model, self.settings.integration, option_type)?;
        let (value, exercise_probabilities) = rollback.bermudan(
            &dates[first..],
            &discounting,
            self.settings.probabilities,
            |i, expiry, y| {
                let mut value = swap.value(expiry, y)?;
                if let Some((amount, pay_date)) = rebates[i] {
                    value += amount * discounting.zerobond(&*model, pay_date, expiry, y)?;
                }
                Ok(value)
            },
        )?;
        Ok(NonstandardSwaptionResults {
            value,
            exercise_probabilities,
        })
    }
}

impl<M: Gaussian1dModel> BasketGeneratingEngine<NonstandardSwap>
    for Gaussian1dNonstandardSwaptionEngine<M>
{
    fn calibration_basket(
        &self,
        swaption: &NonstandardSwaption,
        standard_swap_base: &Arc<SwapIndex>,
        swaption_volatility: &dyn SwaptionVolatilityStructure,
        basket_type: CalibrationBasketType,
    ) -> Result<Vec<SwaptionHelper>> {
        let model = self
            .model
            .read()
            .map_err(|_| QlError::InvalidOperation("model lock poisoned".into()))?;
        let discounting = self.settings.discounting()?;
        let swap = ConditionalSwap::new(
            &*model,
            &discounting,
            swaption.underlying(),
            self.evaluation_date,
        )?;
        BasketGenerator {
            model: &*model,
            discounting: &discounting,
            evaluation_date: self.evaluation_date,
            swap_base: standard_swap_base,
            volatility: swaption_volatility,
        }
        .basket(&swap, swaption.exercise(), basket_type)
    }
}
