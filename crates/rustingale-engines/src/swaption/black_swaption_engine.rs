//! Black and Bachelier swaption engines
//! (`ql/pricingengines/swaption/blackswaptionengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CashFlows;
use rustingale_core::{
    Compounding, OptionType, QlError, Quote, Real, Result, SimpleQuote, Volatility, ql_require,
};
use rustingale_instruments::{
    Instrument, PricingEngine, SettlementMethod, SettlementType, SwapType, Swaption,
    SwaptionResults,
};
use rustingale_termstructures::black_formula::{
    bachelier_black_formula, bachelier_black_formula_forward_derivative,
    bachelier_black_formula_std_dev_derivative, black_formula, black_formula_forward_derivative,
    black_formula_std_dev_derivative,
};
use rustingale_termstructures::{
    ConstantSwaptionVolatility, SwaptionVolatilityStructure, VolatilityType, YieldTermStructure,
};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, ExerciseType, Frequency, InterestRate,
    Period,
};

use crate::DiscountingSwapEngine;

const BASIS_POINT: Real = 1.0e-4;

/// The annuity of a par-yield cash-settled swaption is discounted from
/// the swap's start on the curve, or from its valuation date
/// (`CashAnnuityModel`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum CashAnnuityModel {
    /// Discount from the valuation date at the swap rate.
    SwapRate,
    /// Discount from the swap's start on the discount curve (the default).
    DiscountCurve,
}

/// The formula: shifted lognormal or normal (C++'s `Spec`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Model {
    Black,
    Bachelier,
}

impl Model {
    const fn volatility_type(self) -> VolatilityType {
        match self {
            Self::Black => VolatilityType::ShiftedLognormal,
            Self::Bachelier => VolatilityType::Normal,
        }
    }

    fn value(
        self,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        std_dev: Real,
        annuity: Real,
        displacement: Real,
    ) -> Result<Real> {
        match self {
            Self::Black => {
                black_formula(option_type, strike, forward, std_dev, annuity, displacement)
            }
            Self::Bachelier => {
                bachelier_black_formula(option_type, strike, forward, std_dev, annuity)
            }
        }
    }

    fn std_dev_derivative(
        self,
        strike: Real,
        forward: Real,
        std_dev: Real,
        annuity: Real,
        displacement: Real,
    ) -> Result<Real> {
        match self {
            Self::Black => {
                black_formula_std_dev_derivative(strike, forward, std_dev, annuity, displacement)
            }
            Self::Bachelier => {
                bachelier_black_formula_std_dev_derivative(strike, forward, std_dev, annuity)
            }
        }
    }

    fn delta(
        self,
        option_type: OptionType,
        strike: Real,
        forward: Real,
        std_dev: Real,
        annuity: Real,
        displacement: Real,
    ) -> Result<Real> {
        match self {
            Self::Black => black_formula_forward_derivative(
                option_type,
                strike,
                forward,
                std_dev,
                annuity,
                displacement,
            ),
            Self::Bachelier => bachelier_black_formula_forward_derivative(
                option_type,
                strike,
                forward,
                std_dev,
                annuity,
            ),
        }
    }
}

/// The engine state shared by the Black and Bachelier engines (C++'s
/// `BlackStyleSwaptionEngine`).
#[derive(Clone)]
struct BlackStyleEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    vol: Arc<dyn SwaptionVolatilityStructure>,
    cash_annuity_model: CashAnnuityModel,
    evaluation_date: Date,
}

impl BlackStyleEngine {
    fn constant(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        model: Model,
        displacement: Real,
        evaluation_date: Date,
    ) -> Self {
        Self {
            discount_curve,
            vol: Arc::new(ConstantSwaptionVolatility::with_quote(
                evaluation_date,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Following,
                volatility,
                day_counter,
                model.volatility_type(),
                displacement,
            )),
            cash_annuity_model: CashAnnuityModel::DiscountCurve,
            evaluation_date,
        }
    }

    /// The vol-independent data: the underlying's forward, strike and
    /// annuity.
    fn underlying(&self, swaption: &Swaption) -> Result<Underlying> {
        let exercise = swaption.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not a European option"
        );
        let exercise_date = exercise.date(0)?;
        let swap = swaption.underlying();
        let fixed_leg = swap.fixed_leg();
        let first_coupon = fixed_leg
            .first()
            .and_then(|cf| cf.as_coupon())
            .ok_or_else(|| QlError::InvalidArgument("no fixed coupons in the swap".into()))?;
        let swap_start = first_coupon.accrual_start_date();
        ql_require!(
            swap_start >= exercise_date,
            "swap start ({swap_start}) before exercise date ({exercise_date}) not supported in \
             Black swaption engine"
        );

        let swap_results =
            DiscountingSwapEngine::new(Arc::clone(&self.discount_curve), self.evaluation_date)
                .with_include_settlement_date_flows(false)
                .calculate(swap)?;
        let valuation_date = swap_results.valuation_date;
        let (fixed_bps, floating_bps) = (swap_results.leg_bps(0)?, swap_results.leg_bps(1)?);
        let spread = swap.spread();
        let spread_correction = if spread == 0.0 {
            0.0
        } else {
            spread * (floating_bps / fixed_bps).abs()
        };
        let strike = swap.fixed_rate() - spread_correction;
        let atm_forward = swap.fair_rate(&swap_results)? - spread_correction;

        let annuity = match (swaption.settlement_type(), swaption.settlement_method()) {
            (SettlementType::Physical, _)
            | (SettlementType::Cash, SettlementMethod::CollateralizedCashPrice) => {
                fixed_bps.abs() / BASIS_POINT
            }
            (SettlementType::Cash, SettlementMethod::ParYieldCurve) => {
                let discount_date = match self.cash_annuity_model {
                    CashAnnuityModel::DiscountCurve => swap_start,
                    CashAnnuityModel::SwapRate => valuation_date.ok_or_else(|| {
                        QlError::MissingData("no valuation date for the underlying swap".into())
                    })?,
                };
                let frequency = swap
                    .fixed_schedule()
                    .tenor()
                    .map_or(Ok(Frequency::Annual), Period::frequency)?;
                let rate = InterestRate::new(
                    atm_forward,
                    first_coupon.day_counter().clone(),
                    Compounding::Compounded,
                    frequency,
                )?;
                let cash_bps = CashFlows::bps_yield(
                    fixed_leg,
                    &rate,
                    false,
                    discount_date,
                    discount_date,
                    self.evaluation_date,
                )?;
                (cash_bps / BASIS_POINT).abs()
                    * self.discount_curve.discount(discount_date, false)?
            }
            (settlement_type, method) => {
                return Err(QlError::InvalidArgument(format!(
                    "invalid (settlementType, settlementMethod) pair: ({settlement_type}, \
                     {method})"
                )));
            }
        };

        let floating_dates = swap.floating_schedule().dates();
        let (Some(&floating_start), Some(&floating_end)) =
            (floating_dates.first(), floating_dates.last())
        else {
            return Err(QlError::InvalidArgument("empty floating schedule".into()));
        };
        Ok(Underlying {
            exercise_date,
            valuation_date,
            option_type: match swap.swap_type() {
                SwapType::Payer => OptionType::Call,
                SwapType::Receiver => OptionType::Put,
            },
            spread_correction,
            strike,
            atm_forward,
            annuity,
            floating_start,
            floating_end,
        })
    }

    /// Prices the underlying data on this engine's volatility.
    fn price(&self, u: &Underlying, model: Model) -> Result<SwaptionResults> {
        let vol = &self.vol;
        let swap_length = vol
            .swap_length_dates(u.floating_start, u.floating_end)?
            .max(1.0 / 12.0);
        let variance =
            vol.black_variance_date_length(u.exercise_date, swap_length, u.strike, false)?;
        let displacement = if vol.volatility_type() == VolatilityType::ShiftedLognormal {
            vol.shift_date_length(u.exercise_date, swap_length, false)?
        } else {
            0.0
        };
        let std_dev = variance.sqrt();
        let (w, k, f, a) = (u.option_type, u.strike, u.atm_forward, u.annuity);
        let value = model.value(w, k, f, std_dev, a, displacement)?;
        let exercise_time = vol.time_from_reference(u.exercise_date);
        let vega =
            exercise_time.sqrt() * model.std_dev_derivative(k, f, std_dev, a, displacement)?;
        let delta = model.delta(w, k, f, std_dev, a, displacement)?;
        Ok(SwaptionResults {
            value,
            valuation_date: u.valuation_date,
            spread_correction: u.spread_correction,
            strike: k,
            atm_forward: f,
            annuity: a,
            swap_length,
            std_dev,
            vega,
            delta,
            time_to_expiry: exercise_time,
            implied_volatility: std_dev / exercise_time.sqrt(),
            forward_price: value / self.discount_curve.discount(u.exercise_date, false)?,
            exercise_probabilities: Vec::new(),
        })
    }
}

/// What a Black-style engine needs of a swaption besides the volatility.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(super) struct Underlying {
    exercise_date: Date,
    valuation_date: Option<Date>,
    option_type: OptionType,
    spread_correction: Real,
    strike: Real,
    atm_forward: Real,
    annuity: Real,
    floating_start: Date,
    floating_end: Date,
}

macro_rules! swaption_engine {
    ($(#[$doc:meta])* $name:ident, $model:expr) => {
        $(#[$doc])*
        #[derive(Clone)]
        pub struct $name(BlackStyleEngine);

        impl std::fmt::Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("cash_annuity_model", &self.0.cash_annuity_model)
                    .field("evaluation_date", &self.0.evaluation_date)
                    .finish_non_exhaustive()
            }
        }

        impl $name {
            /// An engine on the volatility surface `volatility`.
            pub fn with_surface(
                discount_curve: Arc<dyn YieldTermStructure>,
                volatility: Arc<dyn SwaptionVolatilityStructure>,
                evaluation_date: Date,
            ) -> Self {
                Self(BlackStyleEngine {
                    discount_curve,
                    vol: volatility,
                    cash_annuity_model: CashAnnuityModel::DiscountCurve,
                    evaluation_date,
                })
            }

            /// The same engine with another cash annuity model.
            #[must_use]
            pub const fn with_cash_annuity_model(mut self, model: CashAnnuityModel) -> Self {
                self.0.cash_annuity_model = model;
                self
            }

            /// The cash annuity model.
            pub const fn cash_annuity_model(&self) -> CashAnnuityModel {
                self.0.cash_annuity_model
            }

            /// The discount curve.
            pub const fn discount_curve(&self) -> &Arc<dyn YieldTermStructure> {
                &self.0.discount_curve
            }

            /// The volatility structure.
            pub const fn volatility(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
                &self.0.vol
            }
        }

        impl PricingEngine<Swaption> for $name {
            type Results = SwaptionResults;

            fn calculate(&self, instrument: &Swaption) -> Result<SwaptionResults> {
                if instrument.is_expired(self.0.evaluation_date)? {
                    return Ok(SwaptionResults::default());
                }
                self.0.price(&self.0.underlying(instrument)?, $model)
            }
        }

        impl $name {
            /// The vol-independent data of `swaption`.
            pub(super) fn underlying(&self, swaption: &Swaption) -> Result<Underlying> {
                self.0.underlying(swaption)
            }

            /// Prices the vol-independent data.
            pub(super) fn price(&self, underlying: &Underlying) -> Result<SwaptionResults> {
                self.0.price(underlying, $model)
            }
        }
    };
}

swaption_engine!(
    /// Prices European swaptions with the (shifted) Black formula
    /// (`QuantLib::BlackSwaptionEngine`). The exercise must not be after
    /// the swap's start.
    BlackSwaptionEngine,
    Model::Black
);

swaption_engine!(
    /// Prices European swaptions with the Bachelier (normal) formula
    /// (`QuantLib::BachelierSwaptionEngine`). The exercise must not be
    /// after the swap's start.
    BachelierSwaptionEngine,
    Model::Bachelier
);

impl BlackSwaptionEngine {
    /// An engine at the constant volatility `volatility` on `day_counter`
    /// (C++'s default Actual/365 Fixed) with `displacement`.
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        day_counter: DayCounter,
        displacement: Real,
        evaluation_date: Date,
    ) -> Self {
        Self::with_quote(
            discount_curve,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            displacement,
            evaluation_date,
        )
    }

    /// An engine at the constant volatility quoted by `volatility`.
    pub fn with_quote(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        displacement: Real,
        evaluation_date: Date,
    ) -> Self {
        Self(BlackStyleEngine::constant(
            discount_curve,
            volatility,
            day_counter,
            Model::Black,
            displacement,
            evaluation_date,
        ))
    }
}

impl BachelierSwaptionEngine {
    /// An engine at the constant normal volatility `volatility` on
    /// `day_counter` (C++'s default Actual/365 Fixed).
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Volatility,
        day_counter: DayCounter,
        evaluation_date: Date,
    ) -> Self {
        Self::with_quote(
            discount_curve,
            Arc::new(SimpleQuote::new(volatility)),
            day_counter,
            evaluation_date,
        )
    }

    /// An engine at the constant normal volatility quoted by `volatility`.
    pub fn with_quote(
        discount_curve: Arc<dyn YieldTermStructure>,
        volatility: Arc<dyn Quote>,
        day_counter: DayCounter,
        evaluation_date: Date,
    ) -> Self {
        Self(BlackStyleEngine::constant(
            discount_curve,
            volatility,
            day_counter,
            Model::Bachelier,
            0.0,
            evaluation_date,
        ))
    }
}
