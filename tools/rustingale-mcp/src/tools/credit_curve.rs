//! `bootstrap_credit_curve` tool adapter around Rustingale's `PiecewiseDefaultCurve`.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::engines::{CdsHelperTerms, SpreadCdsHelper};
use rustingale::math::interpolations::BackwardFlat;
use rustingale::termstructures::CreditBootstrapTrait;
use rustingale::{
    BootstrapHelper, BusinessDayConvention, DateGenerationRule, DefaultProbabilityTermStructure,
    Extrapolator, Frequency, PiecewiseDefaultCurve, Quote, SimpleQuote,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{CalendarKind, CurveInput, DayCountKind};
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

type DefaultHelpers = Vec<Arc<dyn BootstrapHelper<dyn DefaultProbabilityTermStructure>>>;

/// A par CDS spread quote for credit curve bootstrapping.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CdsQuote {
    /// CDS maturity tenor (e.g., "6M", "1Y", "3Y", "5Y").
    #[schemars(
        regex(pattern = r"^\d+[MY]$"),
        description = "CDS tenor (e.g., '6M', '1Y', '5Y')"
    )]
    pub tenor: String,
    /// Par CDS spread in basis points (e.g., 150.0 for 150 bps = 1.50%).
    #[schemars(extend("minimum" = 0.0, "maximum" = 50_000.0))]
    pub spread_bps: f64,
}

impl CdsQuote {
    /// Validates CDS tenor and spread bounds.
    pub fn validate(&self) -> Result<(), String> {
        let _ = parse_tenor(&self.tenor)?;
        if !self.spread_bps.is_finite() || !(0.0..=50_000.0).contains(&self.spread_bps) {
            return Err("spread_bps must be finite and in [0, 50_000].".into());
        }
        Ok(())
    }
}

/// Input parameters for `bootstrap_credit_curve`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapCreditCurveParams {
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Discount yield curve (cached `curve_id`, inline `flat`, or inline `bootstrapped`).
    pub discount_curve: CurveInput,
    /// Assumed recovery rate as decimal (e.g., 0.40 for 40%).
    #[schemars(extend("minimum" = 0.0, "maximum" = 0.99))]
    pub recovery_rate: f64,
    /// Holiday calendar for CDS schedules.
    #[serde(default = "default_calendar")]
    pub calendar: CalendarKind,
    /// Day-count convention for CDS accrual and hazard curve.
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// CDS spread quotes (1 to 50).
    #[schemars(length(min = 1, max = 50))]
    pub cds_quotes: Vec<CdsQuote>,
    /// Tenors at which to evaluate survival probability, default probability, and hazard rate.
    #[serde(default = "default_output_tenors")]
    #[schemars(length(min = 1, max = 32))]
    pub output_tenors: Vec<String>,
}

const fn default_calendar() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

fn default_output_tenors() -> Vec<String> {
    vec!["6M".into(), "1Y".into(), "2Y".into(), "3Y".into(), "5Y".into()]
}

impl BootstrapCreditCurveParams {
    /// Validates CDS quotes, recovery rate, and output tenors.
    pub fn validate(&self) -> Result<(), String> {
        self.discount_curve.validate()?;
        if !self.recovery_rate.is_finite() || !(0.0..=0.99).contains(&self.recovery_rate) {
            return Err("recovery_rate must be finite and in [0.0, 0.99].".into());
        }
        if self.cds_quotes.is_empty() || self.cds_quotes.len() > 50 {
            return Err("cds_quotes must contain between 1 and 50 items.".into());
        }
        for q in &self.cds_quotes {
            q.validate()?;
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

/// Evaluated point on a bootstrapped credit / survival curve.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CreditCurvePoint {
    /// Evaluation tenor label (e.g., "5Y").
    pub tenor: String,
    /// Evaluation date corresponding to `tenor` (YYYY-MM-DD).
    pub date: NaiveDate,
    /// Survival probability `S(0, t)` in `[0, 1]`.
    pub survival_prob: f64,
    /// Cumulative default probability `1 - S(0, t)` in `[0, 1]`.
    pub default_prob: f64,
    /// Instantaneous hazard rate as decimal.
    pub hazard_rate: f64,
}

/// Output payload for `bootstrap_credit_curve`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapCreditCurveOutput {
    /// UUID v4 handle for the cached credit curve.
    pub credit_curve_id: String,
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Evaluated survival and hazard-rate curve points.
    pub curve_points: Vec<CreditCurvePoint>,
}

/// Bootstraps a PiecewiseDefaultCurve (HazardRate, BackwardFlat) from CDS spreads.
pub fn run(
    params: &BootstrapCreditCurveParams,
    cache: &CurveCache,
) -> Result<BootstrapCreditCurveOutput, String> {
    params.validate()?;

    let (discount_curve, _) = params.discount_curve.resolve(cache)?;
    let cal = params.calendar.into_calendar();
    let ref_date = cal.adjust(
        to_ql_date(params.evaluation_date)?,
        BusinessDayConvention::Following,
    );
    let dc = params.day_count.into_day_counter();

    let mut helpers: DefaultHelpers = Vec::with_capacity(params.cds_quotes.len());
    for cds in &params.cds_quotes {
        let tenor = parse_tenor(&cds.tenor)?;
        let spread_decimal = cds.spread_bps / 10_000.0;
        let terms = CdsHelperTerms::new(
            tenor,
            1,
            cal.clone(),
            Frequency::Quarterly,
            BusinessDayConvention::Following,
            DateGenerationRule::TwentiethIMM,
            dc.clone(),
            params.recovery_rate,
            Arc::clone(&discount_curve),
        );
        let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spread_decimal));
        let helper = SpreadCdsHelper::new(quote, terms, ref_date)
            .map_err(|e| format!("Invalid CDS helper '{}': {e}", cds.tenor))?;
        helpers.push(Arc::new(helper));
    }

    let mut hazard_curve = PiecewiseDefaultCurve::new(
        ref_date,
        helpers,
        dc,
        BackwardFlat,
        CreditBootstrapTrait::HazardRate,
    )
    .map_err(|e| format!("Credit curve bootstrap failed: {e}"))?;
    hazard_curve.enable_extrapolation();

    let mut curve_points = Vec::with_capacity(params.output_tenors.len());
    for tenor_str in &params.output_tenors {
        let period = parse_tenor(tenor_str)?;
        let eval_date = cal
            .advance(
                ref_date,
                period.length(),
                period.units(),
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| format!("Failed to advance tenor '{tenor_str}': {e}"))?;

        let survival_prob = hazard_curve
            .survival_probability(eval_date, true)
            .map_err(|e| format!("Survival probability failed at '{tenor_str}': {e}"))?;
        let default_prob = hazard_curve
            .default_probability(eval_date, true)
            .map_err(|e| format!("Default probability failed at '{tenor_str}': {e}"))?;
        let hazard_rate = hazard_curve
            .hazard_rate(eval_date, true)
            .map_err(|e| format!("Hazard rate failed at '{tenor_str}': {e}"))?;

        ensure_finite(&[
            ("survival_prob", survival_prob),
            ("default_prob", default_prob),
            ("hazard_rate", hazard_rate),
        ])?;

        curve_points.push(CreditCurvePoint {
            tenor: tenor_str.clone(),
            date: from_ql_date(eval_date)?,
            survival_prob,
            default_prob,
            hazard_rate,
        });
    }

    let credit_curve_id = cache.insert_credit_curve(Arc::new(hazard_curve));
    Ok(BootstrapCreditCurveOutput {
        credit_curve_id,
        evaluation_date: params.evaluation_date,
        curve_points,
    })
}
