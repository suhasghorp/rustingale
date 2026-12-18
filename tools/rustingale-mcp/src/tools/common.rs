//! Shared schema enums, curve input specs, and Rustingale type converters.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::currencies::{EURCurrency, GBPCurrency, JPYCurrency, USDCurrency};
use rustingale::time::calendars::{
    Japan, NullCalendar, Target, UnitedKingdom, UnitedKingdomMarket, UnitedStates,
    UnitedStatesMarket,
};
use rustingale::time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale::{
    BusinessDayConvention, Calendar, Currency, Date, DateGenerationRule, DayCounter, Eonia,
    Euribor, FlatForward, Frequency, IborIndex, OvernightIndex, Period, Sofr, Sonia, Tonar,
    USDLibor, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::yield_curve::{CurveInstrument, bootstrap_yield_curve_inner};
use crate::validation::to_ql_date;

/// Supported day-count conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum DayCountKind {
    /// Actual/360
    Actual360,
    /// Actual/365 (Fixed)
    Actual365Fixed,
    /// 30/360 (Bond Basis)
    Thirty360,
    /// Actual/Actual (ISDA)
    ActualActualISDA,
}

impl DayCountKind {
    /// Converts to a Rustingale [`DayCounter`].
    pub fn into_day_counter(self) -> DayCounter {
        match self {
            Self::Actual360 => DayCounter::new(Actual360::new()),
            Self::Actual365Fixed => DayCounter::new(Actual365Fixed::new()),
            Self::Thirty360 => DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            Self::ActualActualISDA => {
                DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
            }
        }
    }
}

/// Supported holiday calendars.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum CalendarKind {
    /// Eurozone TARGET calendar
    TARGET,
    /// US Settlement calendar
    UnitedStates,
    /// US NYSE calendar
    UnitedStatesNYSE,
    /// UK Settlement calendar
    UnitedKingdom,
    /// Japan (Tokyo) calendar
    Japan,
    /// Null calendar (no holidays, includes weekends)
    NullCalendar,
}

impl CalendarKind {
    /// Converts to a Rustingale [`Calendar`].
    pub fn into_calendar(self) -> Calendar {
        match self {
            Self::TARGET => Calendar::new(Target::new()),
            Self::UnitedStates => Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
            Self::UnitedStatesNYSE => Calendar::new(UnitedStates::new(UnitedStatesMarket::NYSE)),
            Self::UnitedKingdom => {
                Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement))
            }
            Self::Japan => Calendar::new(Japan::new()),
            Self::NullCalendar => Calendar::new(NullCalendar::new()),
        }
    }
}

/// Supported business-day adjustment conventions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum BusinessDayConventionKind {
    /// Do not adjust
    Unadjusted,
    /// Adjust to next business day
    Following,
    /// Adjust to next business day unless it crosses month-end
    ModifiedFollowing,
    /// Adjust to previous business day
    Preceding,
    /// Adjust to previous business day unless it crosses month-end
    ModifiedPreceding,
}

impl BusinessDayConventionKind {
    /// Converts to a Rustingale [`BusinessDayConvention`].
    pub const fn into_ql(self) -> BusinessDayConvention {
        match self {
            Self::Unadjusted => BusinessDayConvention::Unadjusted,
            Self::Following => BusinessDayConvention::Following,
            Self::ModifiedFollowing => BusinessDayConvention::ModifiedFollowing,
            Self::Preceding => BusinessDayConvention::Preceding,
            Self::ModifiedPreceding => BusinessDayConvention::ModifiedPreceding,
        }
    }
}

/// Supported coupon/payment frequencies.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum FrequencyKind {
    /// Once per year
    Annual,
    /// Twice per year
    Semiannual,
    /// Four times per year
    Quarterly,
    /// Twelve times per year
    Monthly,
}

impl FrequencyKind {
    /// Converts to a Rustingale [`Frequency`].
    pub const fn into_ql(self) -> Frequency {
        match self {
            Self::Annual => Frequency::Annual,
            Self::Semiannual => Frequency::Semiannual,
            Self::Quarterly => Frequency::Quarterly,
            Self::Monthly => Frequency::Monthly,
        }
    }
}

/// Supported schedule date-generation rules.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum DateGenerationRuleKind {
    /// Generate dates backward from termination date
    Backward,
    /// Generate dates forward from effective date
    Forward,
    /// Zero coupon (single period)
    Zero,
    /// Standard CDS 20th IMM dates
    TwentiethIMM,
}

impl DateGenerationRuleKind {
    /// Converts to a Rustingale [`DateGenerationRule`].
    pub const fn into_ql(self) -> DateGenerationRule {
        match self {
            Self::Backward => DateGenerationRule::Backward,
            Self::Forward => DateGenerationRule::Forward,
            Self::Zero => DateGenerationRule::Zero,
            Self::TwentiethIMM => DateGenerationRule::TwentiethIMM,
        }
    }
}

/// Supported major currencies.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Deserialize, Serialize, JsonSchema,
)]
pub enum CurrencyKind {
    /// US Dollar
    USD,
    /// Euro
    EUR,
    /// British Pound
    GBP,
    /// Japanese Yen
    JPY,
}

impl CurrencyKind {
    /// Default holiday calendar for the currency.
    pub fn default_calendar(self) -> Calendar {
        match self {
            Self::USD => Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
            Self::EUR => Calendar::new(Target::new()),
            Self::GBP => Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement)),
            Self::JPY => Calendar::new(Japan::new()),
        }
    }

    /// `requested` calendar, or the currency's default if none was given.
    pub fn calendar_or_default(self, requested: Option<CalendarKind>) -> Calendar {
        requested.map_or_else(|| self.default_calendar(), CalendarKind::into_calendar)
    }

    /// Default overnight index for OIS bootstrapping.
    pub fn default_overnight_index(self) -> OvernightIndex {
        match self {
            Self::USD => Sofr::new().into_overnight(),
            Self::EUR => Eonia::new().into_overnight(),
            Self::GBP => Sonia::new().into_overnight(),
            Self::JPY => Tonar::new().into_overnight(),
        }
    }

    /// Default IBOR index for a given swap tenor and optional forwarding curve.
    pub fn default_ibor_index(
        self,
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<IborIndex, String> {
        match self {
            Self::USD => Ok(USDLibor::with_forwarding(tenor, forwarding)
                .map_err(|e| format!("Failed to construct USDLibor: {e}"))?
                .into_ibor()),
            Self::EUR => Ok(Euribor::with_forwarding(tenor, forwarding)
                .map_err(|e| format!("Failed to construct Euribor: {e}"))?
                .into_ibor()),
            Self::GBP => {
                let cal = Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement));
                Ok(IborIndex::with_forwarding(
                    "GBP-IBOR",
                    tenor,
                    0,
                    Currency::from(GBPCurrency),
                    cal,
                    BusinessDayConvention::ModifiedFollowing,
                    false,
                    DayCounter::new(Actual365Fixed::new()),
                    forwarding,
                ))
            }
            Self::JPY => {
                let cal = Calendar::new(Japan::new());
                Ok(IborIndex::with_forwarding(
                    "JPY-IBOR",
                    tenor,
                    2,
                    Currency::from(JPYCurrency),
                    cal,
                    BusinessDayConvention::ModifiedFollowing,
                    false,
                    DayCounter::new(Actual360::new()),
                    forwarding,
                ))
            }
        }
    }

    /// Converts to a Rustingale [`Currency`].
    pub fn into_ql_currency(self) -> Currency {
        match self {
            Self::USD => Currency::from(USDCurrency),
            Self::EUR => Currency::from(EURCurrency),
            Self::GBP => Currency::from(GBPCurrency),
            Self::JPY => Currency::from(JPYCurrency),
        }
    }
}

/// Supported yield-curve interpolation methods.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
pub enum InterpolationKind {
    /// Log-linear interpolation on discount factors
    LogLinearDiscount,
    /// Linear interpolation on zero rates
    LinearZero,
    /// Monotonic log-cubic interpolation on discount factors
    MonotonicLogCubicDiscount,
}

/// Option payoff side (Call or Put).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptionKind {
    /// Call option
    Call,
    /// Put option
    Put,
}

impl OptionKind {
    /// Converts to Rustingale [`rustingale::OptionType`].
    pub const fn into_ql(self) -> rustingale::OptionType {
        match self {
            Self::Call => rustingale::OptionType::Call,
            Self::Put => rustingale::OptionType::Put,
        }
    }
}

/// Hybrid curve specification: reference a cached `curve_id` or supply an inline flat/bootstrapped curve.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurveInput {
    /// Look up a previously bootstrapped curve by UUID `curve_id`.
    Cached {
        /// UUID returned by `bootstrap_yield_curve`.
        curve_id: String,
    },
    /// Construct a stateless flat continuously-compounded forward curve inline.
    Flat {
        /// Valuation / reference date (YYYY-MM-DD).
        evaluation_date: NaiveDate,
        /// Continuously compounded flat rate as decimal (e.g., 0.045 for 4.5%).
        #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
        rate_decimal: f64,
        /// Day-count convention for the flat curve.
        #[serde(default = "default_act365")]
        day_count: DayCountKind,
    },
    /// Bootstrap a yield curve inline (resilient to scale-to-zero / multi-replica routing).
    Bootstrapped {
        /// Valuation / reference date (YYYY-MM-DD).
        evaluation_date: NaiveDate,
        /// Curve currency.
        currency: CurrencyKind,
        /// Curve day-count convention.
        #[serde(default = "default_act365")]
        day_count: DayCountKind,
        /// Interpolation scheme.
        #[serde(default = "default_log_linear")]
        interpolation: InterpolationKind,
        /// Calibration instruments (1 to 50).
        #[schemars(length(min = 1, max = 50))]
        instruments: Vec<CurveInstrument>,
    },
}

const fn default_act365() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

const fn default_log_linear() -> InterpolationKind {
    InterpolationKind::LogLinearDiscount
}

impl CurveInput {
    /// Validates inline curve constraints.
    pub fn validate(&self) -> Result<(), String> {
        match self {
            Self::Cached { curve_id } => {
                if curve_id.trim().is_empty() {
                    return Err("curve_id cannot be empty.".into());
                }
                Ok(())
            }
            Self::Flat { rate_decimal, .. } => {
                if !rate_decimal.is_finite() || !(-0.20..=1.0).contains(rate_decimal) {
                    return Err("Flat rate_decimal must be finite and in [-0.20, 1.0].".into());
                }
                Ok(())
            }
            Self::Bootstrapped { instruments, .. } => {
                if instruments.is_empty() || instruments.len() > 50 {
                    return Err("Inline bootstrapped curve requires 1..=50 instruments.".into());
                }
                for inst in instruments {
                    inst.validate()?;
                }
                Ok(())
            }
        }
    }

    /// Resolves this [`CurveInput`] into a Rustingale yield term structure and its reference date.
    pub fn resolve(
        &self,
        cache: &CurveCache,
    ) -> Result<(Arc<dyn YieldTermStructure>, Date), String> {
        self.validate()?;
        match self {
            Self::Cached { curve_id } => {
                let curve = cache.get_yield_curve(curve_id).ok_or_else(|| {
                    format!(
                        "Yield curve '{curve_id}' was not found or expired. Re-bootstrap with `bootstrap_yield_curve` or pass an inline `flat`/`bootstrapped` curve."
                    )
                })?;
                let ref_date = curve.reference_date();
                Ok((curve, ref_date))
            }
            Self::Flat {
                evaluation_date,
                rate_decimal,
                day_count,
            } => {
                let ref_date = to_ql_date(*evaluation_date)?;
                let curve =
                    FlatForward::continuous(ref_date, *rate_decimal, day_count.into_day_counter())
                        .map_err(|e| format!("Failed to construct FlatForward curve: {e}"))?;
                Ok((Arc::new(curve), ref_date))
            }
            Self::Bootstrapped {
                evaluation_date,
                currency,
                day_count,
                interpolation,
                instruments,
            } => {
                let ref_date = to_ql_date(*evaluation_date)?;
                let curve = bootstrap_yield_curve_inner(
                    ref_date,
                    *currency,
                    *day_count,
                    *interpolation,
                    instruments,
                )?;
                Ok((curve, ref_date))
            }
        }
    }
}
