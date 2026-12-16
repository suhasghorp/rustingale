//! `build_black_vol_surface` and `calibrate_andreasen_huge_surface` tool adapters.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::math::matrix::Matrix;
use rustingale::termstructures::volatility::{
    AndreasenHugeCalibrationOption, AndreasenHugeCalibrationType, AndreasenHugeConfig,
    AndreasenHugeInterpolationType, AndreasenHugeLocalVolAdapter, AndreasenHugeVolatilityAdapter,
    AndreasenHugeVolatilityInterpl, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTermStructure, LocalVolSurface, LocalVolTermStructure,
};
use rustingale::{FlatForward, Quote, SimpleQuote, YieldTermStructure};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{CalendarKind, DayCountKind, OptionKind};
use crate::validation::{ensure_finite, to_ql_date};

/// Extrapolation method outside `[min_strike, max_strike]` on [`BlackVarianceSurface`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SurfaceExtrapolationKind {
    /// Clamp volatility flat at the boundary strike.
    ConstantExtrapolation,
    /// Interpolate/extrapolate linearly beyond boundary strikes.
    InterpolatorDefaultExtrapolation,
}

impl SurfaceExtrapolationKind {
    const fn into_ql(self) -> BlackVarianceSurfaceExtrapolation {
        match self {
            Self::ConstantExtrapolation => BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            Self::InterpolatorDefaultExtrapolation => {
                BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation
            }
        }
    }
}

/// Expiry-strike query coordinate for volatility surfaces.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VolSurfaceQuery {
    /// Query expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Query strike.
    pub strike: f64,
}

/// Input parameters for `build_black_vol_surface`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildBlackVolSurfaceParams {
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Strictly increasing option expiry dates (YYYY-MM-DD), 1..=100.
    #[schemars(length(min = 1, max = 100))]
    pub expiry_dates: Vec<NaiveDate>,
    /// Strictly increasing positive strike grid, 1..=100.
    #[schemars(length(min = 1, max = 100))]
    pub strikes: Vec<f64>,
    /// Implied volatility matrix with `strikes.len()` rows and `expiry_dates.len()` columns.
    pub vol_matrix: Vec<Vec<f64>>,
    /// Holiday calendar (default `TARGET`).
    #[serde(default = "default_calendar")]
    pub calendar: CalendarKind,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Lower strike extrapolation mode (default `constant_extrapolation`).
    #[serde(default = "default_extrap")]
    pub lower_extrapolation: SurfaceExtrapolationKind,
    /// Upper strike extrapolation mode (default `constant_extrapolation`).
    #[serde(default = "default_extrap")]
    pub upper_extrapolation: SurfaceExtrapolationKind,
    /// Allow time extrapolation beyond max expiry (default `true`).
    #[serde(default = "default_true")]
    pub allow_extrapolation: bool,
    /// Optional spot price; when supplied with rates, also evaluates Dupire local volatility.
    #[serde(default)]
    pub spot: Option<f64>,
    /// Optional continuously compounded risk-free rate (decimal) for Dupire local vol.
    #[serde(default)]
    pub rate_decimal: Option<f64>,
    /// Optional continuously compounded dividend yield (decimal, default `0.0`) for Dupire local vol.
    #[serde(default)]
    pub dividend_yield_decimal: f64,
    /// Expiry-strike coordinates to evaluate (1..=200).
    #[schemars(length(min = 1, max = 200))]
    pub queries: Vec<VolSurfaceQuery>,
}

const fn default_calendar() -> CalendarKind {
    CalendarKind::TARGET
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

const fn default_extrap() -> SurfaceExtrapolationKind {
    SurfaceExtrapolationKind::ConstantExtrapolation
}

const fn default_true() -> bool {
    true
}

/// Evaluated volatility surface point.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VolSurfacePoint {
    /// Query expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Query strike.
    pub strike: f64,
    /// Black implied volatility at `(expiry_date, strike)`.
    pub black_vol: f64,
    /// Black total variance `sigma^2 * t`.
    pub black_variance: f64,
    /// Dupire local volatility when spot and rates are provided (or calibrated in Andreasen-Huge).
    pub local_vol: Option<f64>,
}

/// Output payload for `build_black_vol_surface`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BuildBlackVolSurfaceOutput {
    /// Evaluated volatility and optional local-volatility points.
    pub points: Vec<VolSurfacePoint>,
}

impl BuildBlackVolSurfaceParams {
    /// Validates matrix shape, strictly increasing grids, and finite inputs.
    pub fn validate(&self) -> Result<(), String> {
        if self.expiry_dates.is_empty() || self.expiry_dates.len() > 100 {
            return Err("expiry_dates must contain 1..=100 entries.".into());
        }
        if self.strikes.is_empty() || self.strikes.len() > 100 {
            return Err("strikes must contain 1..=100 entries.".into());
        }
        if self.vol_matrix.len() != self.strikes.len() {
            return Err("vol_matrix row count must match strikes.len().".into());
        }
        for (i, &d) in self.expiry_dates.iter().enumerate() {
            if d <= self.evaluation_date {
                return Err("Every expiry_date must be strictly after evaluation_date.".into());
            }
            if i > 0 && d <= self.expiry_dates[i - 1] {
                return Err("expiry_dates must be strictly increasing.".into());
            }
        }
        for (i, &k) in self.strikes.iter().enumerate() {
            if !k.is_finite() || k <= 0.0 {
                return Err("Every strike must be finite and positive.".into());
            }
            if i > 0 && k <= self.strikes[i - 1] {
                return Err("strikes must be strictly increasing.".into());
            }
        }
        for (r, row) in self.vol_matrix.iter().enumerate() {
            if row.len() != self.expiry_dates.len() {
                return Err(format!(
                    "vol_matrix row {r} length ({}) must match expiry_dates.len() ({}).",
                    row.len(),
                    self.expiry_dates.len()
                ));
            }
            for (c, &v) in row.iter().enumerate() {
                if !v.is_finite() || v <= 0.0 || v > 5.0 {
                    return Err(format!(
                        "vol_matrix[{r}][{c}] must be finite and in (0, 5.0]."
                    ));
                }
            }
        }
        if let Some(spot) = self.spot
            && (!spot.is_finite() || spot <= 0.0)
        {
            return Err("spot must be finite and positive.".into());
        }
        if let Some(r) = self.rate_decimal
            && !r.is_finite()
        {
            return Err("rate_decimal must be finite.".into());
        }
        if self.queries.is_empty() || self.queries.len() > 200 {
            return Err("queries must contain 1..=200 points.".into());
        }
        for q in &self.queries {
            if q.expiry_date <= self.evaluation_date || !q.strike.is_finite() || q.strike <= 0.0 {
                return Err("Query expiry_date must exceed evaluation_date and strike > 0.".into());
            }
        }
        Ok(())
    }
}

/// Builds a [`BlackVarianceSurface`] (and optional [`LocalVolSurface`]) and evaluates queries.
pub fn run_black_vol_surface(
    params: &BuildBlackVolSurfaceParams,
) -> Result<BuildBlackVolSurfaceOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let cal = params.calendar.into_calendar();
    let dc = params.day_count.into_day_counter();
    let mut dates = Vec::with_capacity(params.expiry_dates.len());
    for &d in &params.expiry_dates {
        dates.push(to_ql_date(d)?);
    }

    let n_strikes = params.strikes.len();
    let n_dates = dates.len();
    let mut mat = Matrix::zeros(n_strikes, n_dates);
    for (r, row) in params.vol_matrix.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            mat[(r, c)] = v;
        }
    }

    let mut surface = BlackVarianceSurface::new(
        eval_date,
        cal,
        &dates,
        params.strikes.clone(),
        &mat,
        dc.clone(),
        params.lower_extrapolation.into_ql(),
        params.upper_extrapolation.into_ql(),
    )
    .map_err(|e| format!("BlackVarianceSurface failed: {e}"))?;
    if params.allow_extrapolation {
        rustingale::Extrapolator::enable_extrapolation(&mut surface);
    }
    let surface_arc: Arc<dyn BlackVolTermStructure> = Arc::new(surface);

    let local_vol_ts: Option<LocalVolSurface> =
        if let (Some(spot), Some(rate)) = (params.spot, params.rate_decimal) {
            let r_ts: Arc<dyn YieldTermStructure> = Arc::new(
                FlatForward::continuous(eval_date, rate, dc.clone()).map_err(|e| e.to_string())?,
            );
            let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
                FlatForward::continuous(eval_date, params.dividend_yield_decimal, dc)
                    .map_err(|e| e.to_string())?,
            );
            let mut lv = LocalVolSurface::new(Arc::clone(&surface_arc), r_ts, q_ts, spot);
            if params.allow_extrapolation {
                rustingale::Extrapolator::enable_extrapolation(&mut lv);
            }
            Some(lv)
        } else {
            None
        };

    let mut points = Vec::with_capacity(params.queries.len());
    for q in &params.queries {
        let d = to_ql_date(q.expiry_date)?;
        let black_vol = surface_arc
            .black_vol(d, q.strike, params.allow_extrapolation)
            .map_err(|e| format!("black_vol failed at ({}, {}): {e}", q.expiry_date, q.strike))?;
        let black_variance = surface_arc
            .black_variance(d, q.strike, params.allow_extrapolation)
            .map_err(|e| {
                format!(
                    "black_variance failed at ({}, {}): {e}",
                    q.expiry_date, q.strike
                )
            })?;
        let local_vol = match &local_vol_ts {
            Some(lv) => Some(
                lv.local_vol(d, q.strike, params.allow_extrapolation)
                    .map_err(|e| {
                        format!("local_vol failed at ({}, {}): {e}", q.expiry_date, q.strike)
                    })?,
            ),
            None => None,
        };
        ensure_finite(&[("black_vol", black_vol), ("black_variance", black_variance)])?;
        if let Some(lv) = local_vol {
            ensure_finite(&[("local_vol", lv)])?;
        }
        points.push(VolSurfacePoint {
            expiry_date: q.expiry_date,
            strike: q.strike,
            black_vol,
            black_variance,
            local_vol,
        });
    }

    Ok(BuildBlackVolSurfaceOutput { points })
}

// ---------------------------------------------------------------------------
// calibrate_andreasen_huge_surface
// ---------------------------------------------------------------------------

/// Andreasen-Huge strike interpolation scheme.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AndreasenHugeInterpKind {
    /// Piecewise constant local volatility buckets.
    PiecewiseConstant,
    /// Piecewise linear interpolation across strikes.
    Linear,
    /// Natural cubic spline across strikes.
    CubicSpline,
}

impl AndreasenHugeInterpKind {
    const fn into_ql(self) -> AndreasenHugeInterpolationType {
        match self {
            Self::PiecewiseConstant => AndreasenHugeInterpolationType::PiecewiseConstant,
            Self::Linear => AndreasenHugeInterpolationType::Linear,
            Self::CubicSpline => AndreasenHugeInterpolationType::CubicSpline,
        }
    }
}

/// Andreasen-Huge calibration instrument side selection.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum AndreasenHugeCalKind {
    /// Calibrate to Call prices.
    Call,
    /// Calibrate to Put prices.
    Put,
    /// Calibrate simultaneously to Call and Put prices.
    CallPut,
}

impl AndreasenHugeCalKind {
    const fn into_ql(self) -> AndreasenHugeCalibrationType {
        match self {
            Self::Call => AndreasenHugeCalibrationType::Call,
            Self::Put => AndreasenHugeCalibrationType::Put,
            Self::CallPut => AndreasenHugeCalibrationType::CallPut,
        }
    }
}

/// Single option quote used for Andreasen-Huge local-volatility calibration.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct AndreasenHugeQuote {
    /// Option expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Option strike.
    pub strike: f64,
    /// Market implied volatility (decimal).
    pub vol_decimal: f64,
    /// Option side (`call` or `put`, default `call`).
    #[serde(default = "default_call")]
    pub option_type: OptionKind,
}

const fn default_call() -> OptionKind {
    OptionKind::Call
}

/// Input parameters for `calibrate_andreasen_huge_surface`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrateAndreasenHugeParams {
    /// Valuation / reference date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Current underlying spot price.
    pub spot: f64,
    /// Continuously compounded risk-free rate (decimal).
    pub rate_decimal: f64,
    /// Continuously compounded dividend yield (decimal, default `0.0`).
    #[serde(default)]
    pub dividend_yield_decimal: f64,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Market vanilla option quotes to calibrate (2..=200).
    #[schemars(length(min = 2, max = 200))]
    pub quotes: Vec<AndreasenHugeQuote>,
    /// Local-volatility strike interpolation (default `cubic_spline`).
    #[serde(default = "default_ah_interp")]
    pub interpolation_type: AndreasenHugeInterpKind,
    /// Calibration payoff type (default `call`).
    #[serde(default = "default_ah_cal")]
    pub calibration_type: AndreasenHugeCalKind,
    /// Spatial finite-difference grid points (`10..=500`, default `100`).
    #[serde(default = "default_ah_grid")]
    #[schemars(range(min = 10, max = 500))]
    pub n_grid_points: usize,
    /// Expiry-strike coordinates to evaluate (1..=100).
    #[schemars(length(min = 1, max = 100))]
    pub queries: Vec<VolSurfaceQuery>,
}

const fn default_ah_interp() -> AndreasenHugeInterpKind {
    AndreasenHugeInterpKind::CubicSpline
}

const fn default_ah_cal() -> AndreasenHugeCalKind {
    AndreasenHugeCalKind::Call
}

const fn default_ah_grid() -> usize {
    100
}

/// Output payload for `calibrate_andreasen_huge_surface`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibrateAndreasenHugeOutput {
    /// Minimum absolute implied-vol / price calibration error.
    pub min_error: f64,
    /// Maximum absolute calibration error.
    pub max_error: f64,
    /// Average absolute calibration error.
    pub avg_error: f64,
    /// Evaluated arbitrage-free implied and local volatilities.
    pub points: Vec<VolSurfacePoint>,
}

impl CalibrateAndreasenHugeParams {
    /// Validates calibration inputs and resource caps.
    pub fn validate(&self) -> Result<(), String> {
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err("spot must be finite and positive.".into());
        }
        if !self.rate_decimal.is_finite() || !self.dividend_yield_decimal.is_finite() {
            return Err("rate_decimal and dividend_yield_decimal must be finite.".into());
        }
        if self.quotes.len() < 2 || self.quotes.len() > 200 {
            return Err("quotes must contain 2..=200 market quotes.".into());
        }
        if !(10..=500).contains(&self.n_grid_points) {
            return Err("n_grid_points must be between 10 and 500.".into());
        }
        for q in &self.quotes {
            if q.expiry_date <= self.evaluation_date {
                return Err("Every quote expiry_date must be after evaluation_date.".into());
            }
            if !q.strike.is_finite() || q.strike <= 0.0 {
                return Err("Every quote strike must be positive.".into());
            }
            if !q.vol_decimal.is_finite() || q.vol_decimal <= 0.0 || q.vol_decimal > 5.0 {
                return Err("Every quote vol_decimal must be in (0, 5.0].".into());
            }
        }
        if self.queries.is_empty() || self.queries.len() > 100 {
            return Err("queries must contain 1..=100 points.".into());
        }
        for q in &self.queries {
            if q.expiry_date <= self.evaluation_date || !q.strike.is_finite() || q.strike <= 0.0 {
                return Err("Query expiry_date must exceed evaluation_date and strike > 0.".into());
            }
        }
        Ok(())
    }
}

/// Calibrates [`AndreasenHugeVolatilityInterpl`] and evaluates implied and local volatilities.
pub fn run_andreasen_huge(
    params: &CalibrateAndreasenHugeParams,
) -> Result<CalibrateAndreasenHugeOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let dc = params.day_count.into_day_counter();
    let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(params.spot));
    let r_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, params.rate_decimal, dc.clone())
            .map_err(|e| e.to_string())?,
    );
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(
        FlatForward::continuous(eval_date, params.dividend_yield_decimal, dc)
            .map_err(|e| e.to_string())?,
    );

    let mut cal_set = Vec::with_capacity(params.quotes.len());
    for q in &params.quotes {
        cal_set.push(AndreasenHugeCalibrationOption::new(
            q.option_type.into_ql(),
            q.strike,
            to_ql_date(q.expiry_date)?,
            q.vol_decimal,
        ));
    }

    let config = AndreasenHugeConfig {
        interpolation_type: params.interpolation_type.into_ql(),
        calibration_type: params.calibration_type.into_ql(),
        n_grid_points: params.n_grid_points,
        ..AndreasenHugeConfig::default()
    };

    let interpl = Arc::new(
        AndreasenHugeVolatilityInterpl::with_config(cal_set, spot_quote, r_ts, q_ts, config)
            .map_err(|e| format!("AndreasenHuge calibration failed: {e}"))?,
    );
    let (min_error, max_error, avg_error) = interpl
        .calibration_error()
        .map_err(|e| format!("calibration_error failed: {e}"))?;
    ensure_finite(&[
        ("min_error", min_error),
        ("max_error", max_error),
        ("avg_error", avg_error),
    ])?;

    let mut black_adapter = AndreasenHugeVolatilityAdapter::new(Arc::clone(&interpl), 1e-6);
    rustingale::Extrapolator::enable_extrapolation(&mut black_adapter);
    let mut local_adapter = AndreasenHugeLocalVolAdapter::new(Arc::clone(&interpl));
    rustingale::Extrapolator::enable_extrapolation(&mut local_adapter);

    let mut points = Vec::with_capacity(params.queries.len());
    for q in &params.queries {
        let d = to_ql_date(q.expiry_date)?;
        let black_vol = black_adapter
            .black_vol(d, q.strike, true)
            .map_err(|e| format!("black_vol failed at ({}, {}): {e}", q.expiry_date, q.strike))?;
        let black_variance = black_adapter
            .black_variance(d, q.strike, true)
            .map_err(|e| {
                format!(
                    "black_variance failed at ({}, {}): {e}",
                    q.expiry_date, q.strike
                )
            })?;
        let local_vol = local_adapter
            .local_vol(d, q.strike, true)
            .map_err(|e| format!("local_vol failed at ({}, {}): {e}", q.expiry_date, q.strike))?;
        ensure_finite(&[
            ("black_vol", black_vol),
            ("black_variance", black_variance),
            ("local_vol", local_vol),
        ])?;
        points.push(VolSurfacePoint {
            expiry_date: q.expiry_date,
            strike: q.strike,
            black_vol,
            black_variance,
            local_vol: Some(local_vol),
        });
    }

    Ok(CalibrateAndreasenHugeOutput {
        min_error,
        max_error,
        avg_error,
        points,
    })
}
