//! Vanilla European equity option calibration helper matching
//! `ql/models/equity/hestonmodelhelper.{hpp,cpp}`.

use crate::calibration::model::{BlackCalibrationHelper, CalibrationErrorType, CalibrationHelper};
use rustingale_core::{
    OptionType, QlError, Quote, Real, Result, SimpleQuote, Size, Time, Volatility,
};
use rustingale_termstructures::{VolatilityType, YieldTermStructure, black_formula};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Period};
use std::sync::Arc;

/// Abstract European vanilla option pricer used by [`HestonModelHelper`].
pub trait HestonOptionPricer: Send + Sync {
    /// The model's risk-free curve, from whose reference date and by whose
    /// day counter the times to maturity are counted.
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure>;

    /// Computes the model NPV of a European vanilla option at `(option_type, strike, maturity_date, tau)`.
    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity_date: Date,
        tau: Time,
    ) -> Result<Real>;
}

/// European option calibration helper for Heston/Bates/GJR-GARCH models
/// (`QuantLib::HestonModelHelper`).
#[derive(Clone)]
pub struct HestonModelHelper {
    base: BlackCalibrationHelper,
    exercise_date: Date,
    tau: Time,
    option_type: OptionType,
    strike_price: Real,
    s0: Arc<dyn Quote>,
    risk_free_rate: Arc<dyn YieldTermStructure>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    pricer: Option<Arc<dyn HestonOptionPricer>>,
}

impl std::fmt::Debug for HestonModelHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("HestonModelHelper")
            .field("exercise_date", &self.exercise_date)
            .field("tau", &self.tau)
            .field("option_type", &self.option_type)
            .field("strike_price", &self.strike_price)
            .finish_non_exhaustive()
    }
}

impl HestonModelHelper {
    /// Creates a `HestonModelHelper` with a scalar spot `s0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::HestonModelHelper constructor"
    )]
    pub fn new(
        maturity: Period,
        calendar: &Calendar,
        s0: Real,
        strike_price: Real,
        volatility: Arc<dyn Quote>,
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
    ) -> Result<Self> {
        Self::with_spot_quote(
            maturity,
            calendar,
            Arc::new(SimpleQuote::new(s0)),
            strike_price,
            volatility,
            risk_free_rate,
            dividend_yield,
            error_type,
        )
    }

    /// Creates a `HestonModelHelper` with a [`Quote`] handle `s0`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::HestonModelHelper constructor"
    )]
    pub fn with_spot_quote(
        maturity: Period,
        calendar: &Calendar,
        s0: Arc<dyn Quote>,
        strike_price: Real,
        volatility: Arc<dyn Quote>,
        risk_free_rate: Arc<dyn YieldTermStructure>,
        dividend_yield: Arc<dyn YieldTermStructure>,
        error_type: CalibrationErrorType,
    ) -> Result<Self> {
        let base = BlackCalibrationHelper::new(
            volatility,
            error_type,
            VolatilityType::ShiftedLognormal,
            0.0,
        );
        let ref_date = risk_free_rate.reference_date();
        let exercise_date =
            calendar.advance_period(ref_date, maturity, BusinessDayConvention::Following, false)?;
        let tau = risk_free_rate.time_from_reference(exercise_date);
        let df_r = risk_free_rate.discount_time(tau, false)?;
        let df_q = dividend_yield.discount_time(tau, false)?;
        let spot = s0.value()?;
        let option_type = if strike_price * df_r >= spot * df_q {
            OptionType::Call
        } else {
            OptionType::Put
        };

        Ok(Self {
            base,
            exercise_date,
            tau,
            option_type,
            strike_price,
            s0,
            risk_free_rate,
            dividend_yield,
            pricer: None,
        })
    }

    /// Attaches a [`HestonOptionPricer`] to this helper.
    pub fn set_pricer(&mut self, pricer: Arc<dyn HestonOptionPricer>) {
        self.pricer = Some(pricer);
    }

    /// Builder-style pricer setter.
    #[must_use]
    pub fn with_pricer(mut self, pricer: Arc<dyn HestonOptionPricer>) -> Self {
        self.pricer = Some(pricer);
        self
    }

    /// Returns the time to maturity $\tau$.
    #[must_use]
    pub const fn maturity(&self) -> Time {
        self.tau
    }

    /// Returns the exercise date.
    #[must_use]
    pub const fn exercise_date(&self) -> Date {
        self.exercise_date
    }

    /// Returns the OTM option type (`Call` or `Put`).
    #[must_use]
    pub const fn option_type(&self) -> OptionType {
        self.option_type
    }

    /// Returns the strike price.
    #[must_use]
    pub const fn strike(&self) -> Real {
        self.strike_price
    }
}

impl CalibrationHelper for HestonModelHelper {
    fn calibration_error(&mut self) -> Result<Real> {
        self.base
            .calibration_error(|| self.model_value(), |vol| self.black_price(vol))
    }

    fn model_value(&self) -> Result<Real> {
        let pricer = self.pricer.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("no pricer set on HestonModelHelper".into())
        })?;
        pricer.npv(
            self.option_type,
            self.strike_price,
            self.exercise_date,
            self.tau,
        )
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
        let std_dev = volatility * self.tau.sqrt();
        let df_r = self.risk_free_rate.discount_time(self.tau, false)?;
        let df_q = self.dividend_yield.discount_time(self.tau, false)?;
        let spot = self.s0.value()?;
        black_formula(
            self.option_type,
            self.strike_price * df_r,
            spot * df_q,
            std_dev,
            1.0,
            0.0,
        )
    }

    fn add_times_to(&self, times: &mut Vec<Time>) {
        times.push(self.tau);
    }
}
