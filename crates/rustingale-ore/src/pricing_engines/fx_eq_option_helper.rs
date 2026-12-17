//! FX/Equity option calibration helper (`QuantExt::FxEqOptionHelper`).

use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Real, Result, Size, Time, Volatility};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_models::calibration::{
    BlackCalibrationHelper, CalibrationErrorType, CalibrationHelper,
};
use rustingale_termstructures::{VolatilityType, YieldTermStructure};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Period};
use std::sync::Arc;

/// Thread-safe FX/Equity option pricing callback for [`FxEqOptionHelper`].
pub trait FxOptionPricer: Send + Sync {
    /// Prices `option` and returns its NPV.
    fn npv(&self, option: &VanillaOption) -> Result<Real>;
}

impl<T> FxOptionPricer for T
where
    T: PricingEngine<VanillaOption, Results = rustingale_instruments::OptionResults> + Send + Sync,
{
    fn npv(&self, option: &VanillaOption) -> Result<Real> {
        Ok(self.calculate(option)?.value)
    }
}

/// Calibration helper for European FX/Equity options (`QuantExt::FxEqOptionHelper`).
///
/// If `strike` is `None`, builds a forward-ATM option (`spot * P_for(T) / P_dom(T)`).
pub struct FxEqOptionHelper {
    base: BlackCalibrationHelper,
    option: VanillaOption,
    tau: Time,
    atm: Real,
    eff_strike: Real,
    option_type: OptionType,
    domestic_discount: Real,
    engine: Option<Arc<dyn FxOptionPricer>>,
}

impl std::fmt::Debug for FxEqOptionHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FxEqOptionHelper")
            .field("tau", &self.tau)
            .field("atm", &self.atm)
            .field("eff_strike", &self.eff_strike)
            .field("option_type", &self.option_type)
            .finish_non_exhaustive()
    }
}

impl FxEqOptionHelper {
    /// Creates an [`FxEqOptionHelper`] from a tenor `maturity` and `calendar`.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt::FxEqOptionHelper constructor")]
    pub fn from_maturity(
        maturity: &Period,
        calendar: &Calendar,
        strike: Option<Real>,
        spot: &Arc<dyn Quote>,
        volatility: Arc<dyn Quote>,
        domestic_yield: &Arc<dyn YieldTermStructure>,
        foreign_yield: &Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
    ) -> Result<Self> {
        let ref_date = domestic_yield.reference_date();
        let exercise_date = calendar.advance(
            ref_date,
            maturity.length(),
            maturity.units(),
            BusinessDayConvention::Following,
            false,
        )?;
        Self::from_date(
            exercise_date,
            strike,
            spot,
            volatility,
            domestic_yield,
            foreign_yield,
            error_type,
        )
    }

    /// Creates an [`FxEqOptionHelper`] from an explicit `exercise_date`.
    pub fn from_date(
        exercise_date: Date,
        strike: Option<Real>,
        spot: &Arc<dyn Quote>,
        volatility: Arc<dyn Quote>,
        domestic_yield: &Arc<dyn YieldTermStructure>,
        foreign_yield: &Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
    ) -> Result<Self> {
        let tau = domestic_yield.time_from_reference(exercise_date);
        let domestic_discount = domestic_yield.discount_time(tau, true)?;
        let foreign_discount = foreign_yield.discount_time(tau, true)?;
        let atm = spot.value()? * foreign_discount / domestic_discount;
        let eff_strike = strike.unwrap_or(atm);
        let option_type = if eff_strike >= atm {
            OptionType::Call
        } else {
            OptionType::Put
        };
        let option = VanillaOption::european(
            PlainVanillaPayoff::new(option_type, eff_strike),
            exercise_date,
        );
        let base = BlackCalibrationHelper::new(
            volatility,
            error_type,
            VolatilityType::ShiftedLognormal,
            0.0,
        );
        Ok(Self {
            base,
            option,
            tau,
            atm,
            eff_strike,
            option_type,
            domestic_discount,
            engine: None,
        })
    }

    /// Attaches a pricing engine (e.g., [`super::analytic_cc_lgm_fx_option_engine::AnalyticCcLgmFxOptionEngine`]).
    pub fn set_pricing_engine(&mut self, engine: Arc<dyn FxOptionPricer>) {
        self.engine = Some(engine);
    }

    /// Underlying vanilla option.
    #[inline]
    pub const fn option(&self) -> &VanillaOption {
        &self.option
    }

    /// Effective strike (ATM forward when `None` was passed).
    #[inline]
    pub const fn strike(&self) -> Real {
        self.eff_strike
    }
}

impl CalibrationHelper for FxEqOptionHelper {
    fn calibration_error(&mut self) -> Result<Real> {
        self.base
            .calibration_error(|| self.model_value(), |vol| self.black_price(vol))
    }

    fn model_value(&self) -> Result<Real> {
        let engine = self.engine.as_ref().ok_or_else(|| {
            rustingale_core::QlError::InvalidOperation("no pricing engine set on FxEqOptionHelper".into())
        })?;
        engine.npv(&self.option)
    }

    fn market_value(&self) -> Real {
        self.base
            .ensure_market_value(|vol| self.black_price(vol))
            .unwrap_or(Real::NAN)
    }

    fn implied_volatility(
        &self,
        target_value: Real,
        accuracy: Real,
        max_evaluations: Size,
        min_vol: Volatility,
        max_vol: Volatility,
    ) -> Result<Volatility> {
        self.base.implied_volatility(
            target_value,
            accuracy,
            max_evaluations,
            min_vol,
            max_vol,
            |vol| self.black_price(vol),
        )
    }

    fn black_price(&self, volatility: Volatility) -> Result<Real> {
        self.base.option_price(
            self.option_type,
            self.eff_strike,
            self.atm,
            volatility,
            self.tau,
            self.domestic_discount,
        )
    }
}
