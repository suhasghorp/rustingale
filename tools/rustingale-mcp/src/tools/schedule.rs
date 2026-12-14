//! `generate_schedule` tool adapter around Rustingale's `MakeSchedule`.

use chrono::NaiveDate;
use rustingale::{MakeSchedule, Period, TimeUnit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{
    BusinessDayConventionKind, CalendarKind, DateGenerationRuleKind, DayCountKind,
};
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

/// Input parameters for `generate_schedule`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerateScheduleParams {
    /// Schedule start / effective date (YYYY-MM-DD).
    pub effective_date: NaiveDate,
    /// Schedule end / termination date (YYYY-MM-DD).
    pub termination_date: NaiveDate,
    /// Period tenor (e.g., "1M", "3M", "6M", "1Y").
    #[schemars(
        regex(pattern = r"^\d+[DWMY]$"),
        description = "Coupon/cashflow tenor such as '3M', '6M', or '1Y'"
    )]
    pub tenor: String,
    /// Holiday calendar used for business-day adjustment.
    #[serde(default = "default_calendar")]
    pub calendar: CalendarKind,
    /// Business-day adjustment convention.
    #[serde(default = "default_convention")]
    pub convention: BusinessDayConventionKind,
    /// Termination date adjustment convention (defaults to `convention` if omitted).
    #[serde(default)]
    pub termination_convention: Option<BusinessDayConventionKind>,
    /// Date generation rule.
    #[serde(default = "default_rule")]
    pub rule: DateGenerationRuleKind,
    /// Align schedule dates to end-of-month when effective/termination date is EOM.
    #[serde(default)]
    pub end_of_month: bool,
    /// Day-count convention used to compute `year_fractions` between consecutive dates.
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
}

const fn default_calendar() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_convention() -> BusinessDayConventionKind {
    BusinessDayConventionKind::ModifiedFollowing
}

const fn default_rule() -> DateGenerationRuleKind {
    DateGenerationRuleKind::Backward
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

impl GenerateScheduleParams {
    /// Validates schedule bounds and tenor syntax.
    pub fn validate(&self) -> Result<(), String> {
        if self.termination_date <= self.effective_date {
            return Err("termination_date must be strictly after effective_date.".into());
        }
        let period = parse_tenor(&self.tenor)?;
        // Cap excessively dense schedules (e.g., 100Y daily) so output stays bounded.
        let approx_days = (self.termination_date - self.effective_date).num_days();
        let step_days = match period.units() {
            TimeUnit::Days => i64::from(period.length()),
            TimeUnit::Weeks => i64::from(period.length()) * 7,
            TimeUnit::Months => i64::from(period.length()) * 28,
            TimeUnit::Years => i64::from(period.length()) * 365,
            _ => 1,
        }
        .max(1);
        if approx_days / step_days > 2_000 {
            return Err(
                "Schedule would generate more than 2,000 periods; increase tenor or shorten date range."
                    .into(),
            );
        }
        Ok(())
    }
}

/// Output payload for `generate_schedule`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GenerateScheduleOutput {
    /// Adjusted schedule dates in chronological order (YYYY-MM-DD).
    pub dates: Vec<NaiveDate>,
    /// Year fractions between consecutive schedule dates (`dates.len() - 1` entries).
    pub year_fractions: Vec<f64>,
    /// Number of coupon/accrual periods.
    pub period_count: usize,
}

/// Runs Rustingale's `MakeSchedule` and computes accrual year fractions.
pub fn run(params: &GenerateScheduleParams) -> Result<GenerateScheduleOutput, String> {
    params.validate()?;

    let start = to_ql_date(params.effective_date)?;
    let end = to_ql_date(params.termination_date)?;
    let tenor: Period = parse_tenor(&params.tenor)?;
    let cal = params.calendar.into_calendar();
    let conv = params.convention.into_ql();
    let term_conv = params
        .termination_convention
        .unwrap_or(params.convention)
        .into_ql();

    let schedule = MakeSchedule::new()
        .from(start)
        .to(end)
        .with_tenor(tenor)
        .with_calendar(cal)
        .with_convention(conv)
        .with_termination_date_convention(term_conv)
        .with_rule(params.rule.into_ql())
        .end_of_month(params.end_of_month)
        .build()
        .map_err(|e| format!("Failed to build schedule: {e}"))?;

    let ql_dates = schedule.dates();
    let mut dates = Vec::with_capacity(ql_dates.len());
    for &d in ql_dates {
        dates.push(from_ql_date(d)?);
    }

    let dc = params.day_count.into_day_counter();
    let mut year_fractions = Vec::with_capacity(ql_dates.len().saturating_sub(1));
    for pair in ql_dates.windows(2) {
        let yf = dc.year_fraction(pair[0], pair[1]);
        ensure_finite(&[("year_fraction", yf)])?;
        year_fractions.push(yf);
    }

    Ok(GenerateScheduleOutput {
        period_count: year_fractions.len(),
        dates,
        year_fractions,
    })
}
