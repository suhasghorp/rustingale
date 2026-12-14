//! `bootstrap_yield_curve` tool adapter around Rustingale's `PiecewiseYieldCurve`.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::engines::{
    DepositRateHelper, OisRateHelper, OisRateHelperTerms, SwapRateHelper, SwapRateHelperTerms,
};
use rustingale::math::interpolations::MonotonicLogCubic;
use rustingale::termstructures::yields::YieldBootstrapTrait;
use rustingale::{
    BootstrapHelper, BusinessDayConvention, Compounding, Date, DayCounter, Extrapolator, Frequency,
    Linear, LogLinear, Period, PiecewiseYieldCurve, Quote, SimpleQuote, TimeUnit,
    YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{CurrencyKind, DayCountKind, FrequencyKind, InterpolationKind};
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

type RateHelpers = Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>;

/// Calibration instrument for bootstrapping a yield curve.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurveInstrument {
    /// Money-market cash deposit rate quote.
    Deposit {
        /// Deposit tenor (e.g., "1D", "1W", "3M", "6M").
        #[schemars(
            regex(pattern = r"^\d+[DWMY]$"),
            description = "Deposit tenor (e.g., '1D', '1M', '3M')"
        )]
        tenor: String,
        /// Deposit rate as decimal (e.g., 0.045 for 4.5%, NOT 4.5).
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        rate_decimal: f64,
        /// Settlement fixing days (defaults to 2).
        #[serde(default)]
        fixing_days: Option<u32>,
    },
    /// Overnight Indexed Swap (OIS) rate quote.
    Ois {
        /// OIS tenor (e.g., "6M", "1Y", "2Y", "10Y").
        #[schemars(
            regex(pattern = r"^\d+[DWMY]$"),
            description = "OIS tenor (e.g., '6M', '1Y', '2Y')"
        )]
        tenor: String,
        /// OIS fixed rate as decimal (e.g., 0.042 for 4.2%).
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        rate_decimal: f64,
        /// Settlement days (defaults to 2).
        #[serde(default)]
        settlement_days: Option<u32>,
    },
    /// Vanilla interest-rate swap par rate quote.
    Swap {
        /// Swap tenor (e.g., "2Y", "5Y", "10Y").
        #[schemars(
            regex(pattern = r"^\d+[MY]$"),
            description = "Swap tenor (e.g., '2Y', '5Y', '10Y')"
        )]
        tenor: String,
        /// Swap par rate as decimal (e.g., 0.041 for 4.1%).
        #[schemars(extend("minimum" = -0.10, "maximum" = 1.0))]
        rate_decimal: f64,
        /// Fixed-leg payment frequency (defaults to Annual for EUR/GBP/JPY, Semiannual for USD).
        #[serde(default)]
        fixed_frequency: Option<FrequencyKind>,
        /// Fixed-leg day-count convention (defaults to Thirty360).
        #[serde(default)]
        fixed_day_count: Option<DayCountKind>,
    },
}

impl CurveInstrument {
    /// Validates instrument tenor syntax and rate bounds.
    pub fn validate(&self) -> Result<(), String> {
        let (tenor, rate) = match self {
            Self::Deposit {
                tenor,
                rate_decimal,
                ..
            }
            | Self::Ois {
                tenor,
                rate_decimal,
                ..
            }
            | Self::Swap {
                tenor,
                rate_decimal,
                ..
            } => (tenor, *rate_decimal),
        };
        let _ = parse_tenor(tenor)?;
        if !rate.is_finite() || !(-0.10..=1.0).contains(&rate) {
            return Err(format!(
                "Instrument rate_decimal {rate} must be finite and in [-0.10, 1.0]."
            ));
        }
        Ok(())
    }
}

/// Input parameters for `bootstrap_yield_curve`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapYieldCurveParams {
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Curve currency (determines default calendar and conventions).
    pub currency: CurrencyKind,
    /// Curve internal day-count convention.
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Interpolation scheme for bootstrapping.
    #[serde(default = "default_interpolation")]
    pub interpolation: InterpolationKind,
    /// Calibration instruments (1 to 50).
    #[schemars(length(min = 1, max = 50))]
    pub instruments: Vec<CurveInstrument>,
    /// Tenors at which to evaluate discount factors, zero rates, and forward rates.
    #[serde(default = "default_output_tenors")]
    #[schemars(length(min = 1, max = 32))]
    pub output_tenors: Vec<String>,
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

const fn default_interpolation() -> InterpolationKind {
    InterpolationKind::LogLinearDiscount
}

fn default_output_tenors() -> Vec<String> {
    vec![
        "3M".into(),
        "6M".into(),
        "1Y".into(),
        "2Y".into(),
        "5Y".into(),
        "10Y".into(),
    ]
}

impl BootstrapYieldCurveParams {
    /// Validates instrument list and output tenor strings.
    pub fn validate(&self) -> Result<(), String> {
        if self.instruments.is_empty() || self.instruments.len() > 50 {
            return Err("instruments must contain between 1 and 50 items.".into());
        }
        for inst in &self.instruments {
            inst.validate()?;
        }
        if self.output_tenors.is_empty() || self.output_tenors.len() > 32 {
            return Err("output_tenors must contain between 1 and 32 items.".into());
        }
        for t in &self.output_tenors {
            let _ = parse_tenor(t)?;
        }
        Ok(())
    }
}

/// Evaluated point on a bootstrapped yield curve.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CurvePoint {
    /// Evaluation tenor label (e.g., "1Y").
    pub tenor: String,
    /// Evaluation date corresponding to `tenor` (YYYY-MM-DD).
    pub date: NaiveDate,
    /// Discount factor `P(0, t)`.
    pub discount_factor: f64,
    /// Continuously-compounded zero rate as decimal.
    pub zero_rate_decimal: f64,
    /// Instantaneous forward rate as decimal.
    pub instantaneous_forward_decimal: f64,
}

/// Output payload for `bootstrap_yield_curve`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapYieldCurveOutput {
    /// UUID v4 handle for passing this curve to subsequent tool calls.
    pub curve_id: String,
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Evaluated points along the curve.
    pub curve_points: Vec<CurvePoint>,
}

/// Bootstraps a Rustingale yield curve from calibration instruments.
pub fn bootstrap_yield_curve_inner(
    ref_date: Date,
    currency: CurrencyKind,
    day_count: DayCountKind,
    interpolation: InterpolationKind,
    instruments: &[CurveInstrument],
) -> Result<Arc<dyn YieldTermStructure>, String> {
    let calendar = currency.default_calendar();
    let dc: DayCounter = day_count.into_day_counter();
    let mut helpers: RateHelpers = Vec::with_capacity(instruments.len());

    let default_fixed_freq = match currency {
        CurrencyKind::USD => Frequency::Semiannual,
        CurrencyKind::EUR | CurrencyKind::GBP | CurrencyKind::JPY => Frequency::Annual,
    };
    let default_ibor_tenor = match currency {
        CurrencyKind::USD => Period::new(3, TimeUnit::Months),
        CurrencyKind::EUR | CurrencyKind::GBP | CurrencyKind::JPY => Period::new(6, TimeUnit::Months),
    };
    let overnight = Arc::new(currency.default_overnight_index());
    let ibor = Arc::new(currency.default_ibor_index(default_ibor_tenor, None)?);

    for inst in instruments {
        match inst {
            CurveInstrument::Deposit {
                tenor,
                rate_decimal,
                fixing_days,
            } => {
                let period = parse_tenor(tenor)?;
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(*rate_decimal));
                let helper = DepositRateHelper::new(
                    quote,
                    period,
                    fixing_days.unwrap_or(2),
                    calendar.clone(),
                    BusinessDayConvention::ModifiedFollowing,
                    true,
                    DayCountKind::Actual360.into_day_counter(),
                    ref_date,
                )
                .map_err(|e| format!("Invalid Deposit helper '{tenor}': {e}"))?;
                helpers.push(Arc::new(helper));
            }
            CurveInstrument::Ois {
                tenor,
                rate_decimal,
                settlement_days,
            } => {
                let period = parse_tenor(tenor)?;
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(*rate_decimal));
                let terms = OisRateHelperTerms::tenor(Some(settlement_days.unwrap_or(2)), period);
                let helper = OisRateHelper::new(quote, Arc::clone(&overnight), terms, ref_date)
                    .map_err(|e| format!("Invalid OIS helper '{tenor}': {e}"))?;
                helpers.push(Arc::new(helper));
            }
            CurveInstrument::Swap {
                tenor,
                rate_decimal,
                fixed_frequency,
                fixed_day_count,
            } => {
                let period = parse_tenor(tenor)?;
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(*rate_decimal));
                let freq = fixed_frequency.map_or(default_fixed_freq, FrequencyKind::into_ql);
                let fixed_dc = fixed_day_count
                    .unwrap_or(DayCountKind::Thirty360)
                    .into_day_counter();
                let terms = SwapRateHelperTerms::tenor(
                    period,
                    calendar.clone(),
                    freq,
                    BusinessDayConvention::ModifiedFollowing,
                    fixed_dc,
                );
                let helper = SwapRateHelper::new(quote, Arc::clone(&ibor), terms, ref_date)
                    .map_err(|e| format!("Invalid Swap helper '{tenor}': {e}"))?;
                helpers.push(Arc::new(helper));
            }
        }
    }

    let curve: Arc<dyn YieldTermStructure> = match interpolation {
        InterpolationKind::LogLinearDiscount => {
            let mut c = PiecewiseYieldCurve::new(
                ref_date,
                helpers,
                dc,
                LogLinear,
                YieldBootstrapTrait::Discount,
            )
            .map_err(|e| format!("Yield curve bootstrap failed: {e}"))?;
            c.enable_extrapolation();
            Arc::new(c)
        }
        InterpolationKind::LinearZero => {
            let mut c = PiecewiseYieldCurve::new(
                ref_date,
                helpers,
                dc,
                Linear,
                YieldBootstrapTrait::ZeroYield,
            )
            .map_err(|e| format!("Yield curve bootstrap failed: {e}"))?;
            c.enable_extrapolation();
            Arc::new(c)
        }
        InterpolationKind::MonotonicLogCubicDiscount => {
            let mut c = PiecewiseYieldCurve::new(
                ref_date,
                helpers,
                dc,
                MonotonicLogCubic::new(),
                YieldBootstrapTrait::Discount,
            )
            .map_err(|e| format!("Yield curve bootstrap failed: {e}"))?;
            c.enable_extrapolation();
            Arc::new(c)
        }
    };

    Ok(curve)
}

/// Bootstraps and caches a yield curve, then evaluates requested tenors.
pub fn run(
    params: &BootstrapYieldCurveParams,
    cache: &CurveCache,
) -> Result<BootstrapYieldCurveOutput, String> {
    params.validate()?;
    let ref_date = to_ql_date(params.evaluation_date)?;
    let curve = bootstrap_yield_curve_inner(
        ref_date,
        params.currency,
        params.day_count,
        params.interpolation,
        &params.instruments,
    )?;

    let cal = params.currency.default_calendar();
    let dc = params.day_count.into_day_counter();
    let mut curve_points = Vec::with_capacity(params.output_tenors.len());

    for tenor_str in &params.output_tenors {
        let period = parse_tenor(tenor_str)?;
        let eval_date = cal
            .advance(
                ref_date,
                period.length(),
                period.units(),
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .map_err(|e| format!("Failed to advance tenor '{tenor_str}': {e}"))?;
        let df = curve
            .discount(eval_date, true)
            .map_err(|e| format!("Discount factor failed at '{tenor_str}': {e}"))?;
        let zero = curve
            .zero_rate(
                eval_date,
                &dc,
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )
            .map_err(|e| format!("Zero rate failed at '{tenor_str}': {e}"))?
            .rate();
        let fwd = curve
            .forward_rate(
                eval_date,
                eval_date,
                &dc,
                Compounding::Continuous,
                Frequency::Annual,
                true,
            )
            .map_err(|e| format!("Forward rate failed at '{tenor_str}': {e}"))?
            .rate();

        ensure_finite(&[
            ("discount_factor", df),
            ("zero_rate_decimal", zero),
            ("instantaneous_forward_decimal", fwd),
        ])?;

        curve_points.push(CurvePoint {
            tenor: tenor_str.clone(),
            date: from_ql_date(eval_date)?,
            discount_factor: df,
            zero_rate_decimal: zero,
            instantaneous_forward_decimal: fwd,
        });
    }

    let curve_id = cache.insert_yield_curve(curve);
    Ok(BootstrapYieldCurveOutput {
        curve_id,
        evaluation_date: params.evaluation_date,
        curve_points,
    })
}
