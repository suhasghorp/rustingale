//! `evaluate_swaption_vol_surface` and `strip_capfloor_vol` tool adapters.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::cashflows::{
    BlackIborCouponPricer, CashFlows, FloatingRateCouponPricer, IborLeg, Leg,
};
use rustingale::indexes::{IborIndex, SwapIndex};
use rustingale::math::matrix::Matrix;
use rustingale::termstructures::volatility::{
    AtmCapLegInfo, CapFloorTermVolSurface, CapFloorTermVolatilityStructure,
    ConstantOptionletVolatility, OptionletCapProvider, OptionletInfo, OptionletStripper1,
    OptionletVolatilityStructure, SabrSwaptionVolatilityCube, StrippedOptionletAdapter,
    StrippedOptionletBase, SwaptionAtmStrikeProvider, SwaptionVolatilityMatrix,
    SwaptionVolatilityStructure, VolatilityType, XabrCubeConfig,
};
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BusinessDayConvention, Calendar, Date, DayCounter, Index, InterestRateIndex, MakeSchedule,
    Period, Quote, Real, SimpleQuote, SwaptionVolatilityCube, Time, TimeUnit, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::cache::CurveCache;
use crate::tools::common::{
    BusinessDayConventionKind, CalendarKind, CurrencyKind, CurveInput, DayCountKind,
};
use crate::tools::volatility_smile::SmileVolTypeKind;
use crate::validation::{ensure_finite, from_ql_date, parse_tenor, to_ql_date};

/// `(option_tenor, swap_tenor, strike)` query for swaption volatility surface/cube evaluation.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwaptionVolQuery {
    /// Swaption expiry tenor (e.g., `"1Y"`, `"5Y"`).
    #[schemars(regex(pattern = r"^\d+[DWMY]$"))]
    pub option_tenor: String,
    /// Underlying swap tenor (e.g., `"2Y"`, `"10Y"`).
    #[schemars(regex(pattern = r"^\d+[DWMY]$"))]
    pub swap_tenor: String,
    /// Strike rate as decimal; ignored when evaluating a plain ATM matrix without SABR spreads.
    #[serde(default)]
    pub strike: Option<f64>,
}

/// Optional SABR smile spread grid converting a [`SwaptionVolatilityMatrix`] into a calibrated [`SabrSwaptionVolatilityCube`].
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwaptionSabrCubeSpec {
    /// Discounting / forwarding yield curve used to solve ATM swap strikes.
    pub discount_curve: CurveInput,
    /// Currency determining swap & IBOR conventions (default `USD`).
    #[serde(default = "default_usd")]
    pub currency: CurrencyKind,
    /// Strike spreads around ATM forward rate as decimals (e.g., `[-0.01, -0.005, 0.0, 0.005, 0.01]`).
    #[schemars(length(min = 3, max = 21))]
    pub strike_spreads: Vec<f64>,
    /// Volatility spreads vs ATM vol (`(option_tenors.len() * swap_tenors.len()) x strike_spreads.len()`).
    pub vol_spreads_matrix: Vec<Vec<f64>>,
    /// Optional fixed CEV $\beta$ parameter; omit to calibrate $\beta$ freely.
    #[serde(default)]
    pub fixed_beta: Option<f64>,
    /// Initial guess for SABR $\alpha$ (default `0.03` lognormal / `0.005` normal).
    #[serde(default)]
    pub initial_alpha: Option<f64>,
    /// Initial guess for SABR $\nu$ (default `0.4`).
    #[serde(default = "default_nu")]
    pub initial_nu: f64,
    /// Initial guess for SABR $\rho$ (default `0.0`).
    #[serde(default)]
    pub initial_rho: f64,
    /// Whether to recalibrate ATM level (`true`, default).
    #[serde(default = "default_true")]
    pub is_atm_calibrated: bool,
}

const fn default_usd() -> CurrencyKind {
    CurrencyKind::USD
}

const fn default_nu() -> f64 {
    0.4
}

const fn default_true() -> bool {
    true
}

const fn default_swaption_vol_type() -> SmileVolTypeKind {
    SmileVolTypeKind::ShiftedLognormal
}

const fn default_mod_fol() -> BusinessDayConventionKind {
    BusinessDayConventionKind::ModifiedFollowing
}

const fn default_act365() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

/// Input parameters for `evaluate_swaption_vol_surface`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluateSwaptionVolParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Holiday calendar for option expiry dates (defaults to the calendar of `sabr_cube.currency`, or `TARGET` without a cube).
    #[serde(default)]
    pub calendar: Option<CalendarKind>,
    /// Business-day convention for option expiry dates (default `ModifiedFollowing`).
    #[serde(default = "default_mod_fol")]
    pub convention: BusinessDayConventionKind,
    /// Day-count convention for time conversion (default `Actual365Fixed`).
    #[serde(default = "default_act365")]
    pub day_count: DayCountKind,
    /// Strictly increasing option expiry tenors (1..=30).
    #[schemars(length(min = 1, max = 30))]
    pub option_tenors: Vec<String>,
    /// Strictly increasing swap tenors (1..=30).
    #[schemars(length(min = 1, max = 30))]
    pub swap_tenors: Vec<String>,
    /// ATM swaption volatility matrix (`option_tenors.len() x swap_tenors.len()`).
    pub atm_vol_matrix: Vec<Vec<f64>>,
    /// Volatility quoting convention (default `shifted_lognormal`).
    #[serde(default = "default_swaption_vol_type")]
    pub vol_type: SmileVolTypeKind,
    /// Optional uniform displacement shift for shifted-lognormal vols (default `0.0`).
    #[serde(default)]
    pub shift: f64,
    /// Optional SABR smile cube spreads; when supplied, calibrates a [`SabrSwaptionVolatilityCube`].
    #[serde(default)]
    pub sabr_cube: Option<SwaptionSabrCubeSpec>,
    /// Queries to evaluate (1..=100).
    #[schemars(length(min = 1, max = 100))]
    pub queries: Vec<SwaptionVolQuery>,
}

/// Single evaluated swaption volatility query result.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SwaptionVolPoint {
    /// Option expiry tenor queried.
    pub option_tenor: String,
    /// Underlying swap tenor queried.
    pub swap_tenor: String,
    /// Strike used for evaluation (or ATM strike when cube calibrated).
    pub strike: f64,
    /// ATM forward swap rate when a SABR cube is calibrated.
    pub atm_forward_rate: Option<f64>,
    /// Swaption volatility at `(option_tenor, swap_tenor, strike)`.
    pub volatility: f64,
    /// Black variance `vol^2 * option_time`.
    pub variance: f64,
}

/// Output payload for `evaluate_swaption_vol_surface`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluateSwaptionVolOutput {
    /// True if a SABR swaption volatility cube was calibrated; false if ATM matrix only.
    pub sabr_cube_calibrated: bool,
    /// Evaluated volatility points.
    pub points: Vec<SwaptionVolPoint>,
}

struct DirectSwapProvider(SwapIndex);

impl SwaptionAtmStrikeProvider for DirectSwapProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> rustingale::Result<f64> {
        self.0
            .clone_with_tenor(swap_tenor)
            .forecast_fixing(option_date)
    }

    fn swap_length(&self, _option_date: Date, swap_tenor: Period) -> rustingale::Result<Time> {
        swap_tenor.years()
    }

    fn short_swap_tenor(&self) -> Period {
        self.0.tenor()
    }
}

impl EvaluateSwaptionVolParams {
    /// Validates swaption matrix/cube dimensions and query bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.option_tenors.is_empty() || self.option_tenors.len() > 30 {
            return Err("option_tenors must contain 1..=30 tenors.".into());
        }
        if self.swap_tenors.is_empty() || self.swap_tenors.len() > 30 {
            return Err("swap_tenors must contain 1..=30 tenors.".into());
        }
        if self.atm_vol_matrix.len() != self.option_tenors.len() {
            return Err("atm_vol_matrix rows must equal option_tenors.len().".into());
        }
        for (r, row) in self.atm_vol_matrix.iter().enumerate() {
            if row.len() != self.swap_tenors.len() {
                return Err(format!(
                    "atm_vol_matrix row {r} length ({}) must equal swap_tenors.len() ({}).",
                    row.len(),
                    self.swap_tenors.len()
                ));
            }
            for &v in row {
                if !v.is_finite() || v <= 0.0 || v > 5.0 {
                    return Err("All atm_vol_matrix entries must be finite and in (0, 5.0].".into());
                }
            }
        }
        if let Some(cube) = &self.sabr_cube {
            cube.discount_curve.validate()?;
            if cube.strike_spreads.len() < 3 || cube.strike_spreads.len() > 21 {
                return Err("sabr_cube.strike_spreads must have 3..=21 entries.".into());
            }
            let expected_rows = self.option_tenors.len() * self.swap_tenors.len();
            if cube.vol_spreads_matrix.len() != expected_rows {
                return Err(format!(
                    "vol_spreads_matrix must have {expected_rows} rows (option_tenors * swap_tenors)."
                ));
            }
            for (r, row) in cube.vol_spreads_matrix.iter().enumerate() {
                if row.len() != cube.strike_spreads.len() {
                    return Err(format!(
                        "vol_spreads_matrix row {r} must have {} columns.",
                        cube.strike_spreads.len()
                    ));
                }
                for &v in row {
                    if !v.is_finite() {
                        return Err("All vol_spreads_matrix entries must be finite.".into());
                    }
                }
            }
        }
        if self.queries.is_empty() || self.queries.len() > 100 {
            return Err("queries must contain 1..=100 entries.".into());
        }
        Ok(())
    }
}

/// Builds a [`SwaptionVolatilityMatrix`] (and optional [`SabrSwaptionVolatilityCube`]) and evaluates queries.
pub fn run_swaption_vol(
    params: &EvaluateSwaptionVolParams,
    cache: &CurveCache,
) -> Result<EvaluateSwaptionVolOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    // The cube's swap index only fixes on its own currency's business days.
    let cal = match &params.sabr_cube {
        Some(cube) => cube.currency.calendar_or_default(params.calendar),
        None => params.calendar.unwrap_or(CalendarKind::TARGET).into_calendar(),
    };
    let bdc = params.convention.into_ql();
    let dc = params.day_count.into_day_counter();

    let mut opt_periods = Vec::with_capacity(params.option_tenors.len());
    for t in &params.option_tenors {
        opt_periods.push(parse_tenor(t)?);
    }
    let mut swap_periods = Vec::with_capacity(params.swap_tenors.len());
    for t in &params.swap_tenors {
        swap_periods.push(parse_tenor(t)?);
    }

    let n_rows = opt_periods.len();
    let n_cols = swap_periods.len();
    let mut mat = Matrix::zeros(n_rows, n_cols);
    for (r, row) in params.atm_vol_matrix.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            mat[(r, c)] = v;
        }
    }

    let ql_vol_type = match params.vol_type {
        SmileVolTypeKind::ShiftedLognormal => VolatilityType::ShiftedLognormal,
        SmileVolTypeKind::Normal => VolatilityType::Normal,
    };
    let shifts = if params.shift != 0.0 && ql_vol_type == VolatilityType::ShiftedLognormal {
        Some(Matrix::from_elem(n_rows, n_cols, params.shift))
    } else {
        None
    };

    let atm_matrix = Arc::new(
        SwaptionVolatilityMatrix::from_eval_date(
            eval_date,
            cal,
            bdc,
            &opt_periods,
            &swap_periods,
            &mat,
            dc,
            true,
            ql_vol_type,
            shifts.as_ref(),
        )
        .map_err(|e| format!("SwaptionVolatilityMatrix failed: {e}"))?,
    );

    let (surface, calibrated_cube): (
        Arc<dyn SwaptionVolatilityStructure>,
        Option<Arc<SabrSwaptionVolatilityCube>>,
    ) = if let Some(cube_spec) = &params.sabr_cube {
        let (curve, _) = cube_spec.discount_curve.resolve(cache)?;
        let ibor_tenor = match cube_spec.currency {
            CurrencyKind::USD => Period::new(3, TimeUnit::Months),
            _ => Period::new(6, TimeUnit::Months),
        };
        let ibor = cube_spec
            .currency
            .default_ibor_index(ibor_tenor, Some(Arc::clone(&curve)))?;
        let swap_index = SwapIndex::with_discounting(
            "MCP-SWAP-INDEX",
            swap_periods[0],
            0,
            cube_spec.currency.into_ql_currency(),
            cube_spec.currency.default_calendar(),
            Period::new(6, TimeUnit::Months),
            BusinessDayConvention::ModifiedFollowing,
            DayCountKind::Thirty360.into_day_counter(),
            ibor,
            Some(Arc::clone(&curve)),
        );
        let atm_provider: Arc<dyn SwaptionAtmStrikeProvider> =
            Arc::new(DirectSwapProvider(swap_index));

        let vol_spreads: Vec<Vec<Arc<dyn Quote>>> = cube_spec
            .vol_spreads_matrix
            .iter()
            .map(|row| {
                row.iter()
                    .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
                    .collect()
            })
            .collect();

        let alpha_guess = cube_spec.initial_alpha.unwrap_or_else(|| {
            if ql_vol_type == VolatilityType::Normal {
                0.005
            } else {
                0.03
            }
        });
        let beta_guess = cube_spec.fixed_beta.unwrap_or(0.5);
        let row_count = n_rows * n_cols;
        let params_guess: Vec<Vec<Arc<dyn Quote>>> = (0..row_count)
            .map(|_| {
                vec![
                    Arc::new(SimpleQuote::new(alpha_guess)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(beta_guess)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(cube_spec.initial_nu)) as Arc<dyn Quote>,
                    Arc::new(SimpleQuote::new(cube_spec.initial_rho)) as Arc<dyn Quote>,
                ]
            })
            .collect();
        let is_fixed = vec![false, cube_spec.fixed_beta.is_some(), false, false];

        let cube = Arc::new(
            SabrSwaptionVolatilityCube::with_config(
                atm_matrix,
                &opt_periods,
                &swap_periods,
                &cube_spec.strike_spreads,
                vol_spreads,
                atm_provider,
                true,
                params_guess,
                is_fixed,
                cube_spec.is_atm_calibrated,
                XabrCubeConfig::default(),
            )
            .map_err(|e| format!("SabrSwaptionVolatilityCube failed: {e}"))?,
        );
        (
            Arc::clone(&cube) as Arc<dyn SwaptionVolatilityStructure>,
            Some(cube),
        )
    } else {
        (atm_matrix as Arc<dyn SwaptionVolatilityStructure>, None)
    };

    let mut points = Vec::with_capacity(params.queries.len());
    for q in &params.queries {
        let opt_p = parse_tenor(&q.option_tenor)?;
        let swap_p = parse_tenor(&q.swap_tenor)?;
        let atm_fwd = match &calibrated_cube {
            Some(c) => Some(
                c.atm_strike_tenor(opt_p, swap_p)
                    .map_err(|e| format!("atm_strike_tenor failed: {e}"))?,
            ),
            None => None,
        };
        let strike = q.strike.or(atm_fwd).unwrap_or(0.03);
        let vol = surface
            .volatility_tenor(opt_p, swap_p, strike, true)
            .map_err(|e| {
                format!(
                    "volatility_tenor({}, {}, {strike}) failed: {e}",
                    q.option_tenor, q.swap_tenor
                )
            })?;
        let var = surface
            .black_variance_tenor(opt_p, swap_p, strike, true)
            .map_err(|e| format!("black_variance_tenor failed: {e}"))?;
        ensure_finite(&[("strike", strike), ("volatility", vol), ("variance", var)])?;
        if let Some(a) = atm_fwd {
            ensure_finite(&[("atm_forward_rate", a)])?;
        }
        points.push(SwaptionVolPoint {
            option_tenor: q.option_tenor.clone(),
            swap_tenor: q.swap_tenor.clone(),
            strike,
            atm_forward_rate: atm_fwd,
            volatility: vol,
            variance: var,
        });
    }

    Ok(EvaluateSwaptionVolOutput {
        sabr_cube_calibrated: calibrated_cube.is_some(),
        points,
    })
}

// ---------------------------------------------------------------------------
// strip_capfloor_vol
// ---------------------------------------------------------------------------

/// Cap/floor volatility surface query `(tenor, strike)`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CapFloorVolQuery {
    /// Optionlet fixing/cap expiry tenor (e.g., `"1Y"`, `"2Y"`).
    #[schemars(regex(pattern = r"^\d+[DWMY]$"))]
    pub tenor: String,
    /// Strike rate as decimal (e.g., `0.04`).
    pub strike: f64,
}

/// Input parameters for `strip_capfloor_vol`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StripCapFloorVolParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Holiday calendar for cap/floor surface dates (defaults to the calendar of `currency`).
    #[serde(default)]
    pub calendar: Option<CalendarKind>,
    /// Business-day convention (default `ModifiedFollowing`).
    #[serde(default = "default_mod_fol")]
    pub convention: BusinessDayConventionKind,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_act365")]
    pub day_count: DayCountKind,
    /// Strictly increasing cap/floor expiry tenors (at least 2, e.g., `["1Y", "2Y", "3Y", "5Y"]`).
    #[schemars(length(min = 2, max = 30))]
    pub option_tenors: Vec<String>,
    /// Strictly increasing strike grid (at least 3, e.g., `[0.02, 0.03, 0.04, 0.05]`).
    #[schemars(length(min = 3, max = 30))]
    pub strikes: Vec<f64>,
    /// Cap/floor term volatility matrix (`option_tenors.len() x strikes.len()`).
    pub vol_matrix: Vec<Vec<f64>>,
    /// Optional discount/forwarding yield curve; when supplied, strips caplet/optionlet vols via `OptionletStripper1`.
    #[serde(default)]
    pub discount_curve: Option<CurveInput>,
    /// Currency governing the IBOR index tenor when stripping optionlets (default `USD`).
    #[serde(default = "default_usd")]
    pub currency: CurrencyKind,
    /// Volatility quoting convention for stripping (default `shifted_lognormal`).
    #[serde(default = "default_swaption_vol_type")]
    pub vol_type: SmileVolTypeKind,
    /// Displacement shift for shifted-lognormal stripping (default `0.0`).
    #[serde(default)]
    pub displacement: f64,
    /// `(tenor, strike)` queries to evaluate (1..=100).
    #[schemars(length(min = 1, max = 100))]
    pub queries: Vec<CapFloorVolQuery>,
}

/// Evaluated cap/floor term vol and optional stripped optionlet vol.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CapFloorVolPoint {
    /// Queried tenor.
    pub tenor: String,
    /// Queried strike.
    pub strike: f64,
    /// Interpolated cap/floor term volatility.
    pub term_vol: f64,
    /// Stripped forward caplet/floorlet volatility (populated when `discount_curve` is provided).
    pub stripped_optionlet_vol: Option<f64>,
}

/// Summary of a stripped optionlet tenor node.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StrippedOptionletSummary {
    /// Optionlet fixing date (YYYY-MM-DD).
    pub fixing_date: NaiveDate,
    /// ATM forward index rate at this optionlet fixing.
    pub atm_rate: f64,
}

/// Output payload for `strip_capfloor_vol`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct StripCapFloorVolOutput {
    /// True if optionlets were stripped via `OptionletStripper1`.
    pub optionlets_stripped: bool,
    /// Evaluated points.
    pub points: Vec<CapFloorVolPoint>,
    /// Optionlet fixing schedule when stripped.
    pub optionlets: Vec<StrippedOptionletSummary>,
}

struct McpIborCapProvider {
    eval_date: Date,
    ibor_index: Arc<IborIndex>,
    discount_ts: Arc<dyn YieldTermStructure>,
}

impl McpIborCapProvider {
    fn make_cap_floor_leg(
        &self,
        cap_floor_length: Period,
        payment_lag: u32,
    ) -> rustingale::Result<Leg> {
        let adj_eval = self
            .ibor_index
            .fixing_calendar()
            .adjust(self.eval_date, BusinessDayConvention::Following);
        let start_date = self.ibor_index.value_date(adj_eval)?;
        let end_date = start_date.checked_add_period(cap_floor_length)?;
        let schedule = MakeSchedule::new()
            .from(start_date)
            .to(end_date)
            .with_tenor(self.ibor_index.tenor())
            .with_calendar(self.ibor_index.fixing_calendar())
            .with_convention(self.ibor_index.business_day_convention())
            .with_termination_date_convention(self.ibor_index.business_day_convention())
            .backwards()
            .end_of_month(false)
            .build()?;
        let mut leg = IborLeg::new(schedule, Arc::clone(&self.ibor_index))
            .with_notional(1.0)
            .with_payment_day_counter(self.ibor_index.day_counter().clone())
            .with_payment_adjustment(self.ibor_index.business_day_convention())
            .with_payment_lag(i32::try_from(payment_lag).unwrap_or(0))
            .build()?;
        if !leg.is_empty() {
            leg.remove(0);
        }
        if leg.is_empty() {
            return Err(rustingale::QlError::InvalidArgument(format!(
                "cap/floor length {cap_floor_length} does not contain any optionlets"
            )));
        }
        Ok(leg)
    }

    fn price_ibor_leg(
        &self,
        leg: &Leg,
        is_cap: bool,
        strike: f64,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
    ) -> rustingale::Result<f64> {
        let pricer = BlackIborCouponPricer::new(Some(Arc::clone(vol_surface)));
        let settlement = self.discount_ts.reference_date();
        let mut total = 0.0;
        for cf in leg {
            let pay_date = cf.date();
            if pay_date <= settlement {
                continue;
            }
            let coupon = cf.as_floating_coupon().ok_or_else(|| {
                rustingale::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            let opt_rate = if is_cap {
                pricer.caplet_rate(coupon, strike, self.eval_date)?
            } else {
                pricer.floorlet_rate(coupon, strike, self.eval_date)?
            };
            let d = self.discount_ts.discount(pay_date, true)?;
            total += opt_rate * coupon.accrual_period() * coupon.nominal() * d;
        }
        Ok(total)
    }
}

impl OptionletCapProvider for McpIborCapProvider {
    fn index_tenor(&self) -> Period {
        self.ibor_index.tenor()
    }

    fn is_overnight_index(&self) -> bool {
        false
    }

    fn state_version(&self) -> u64 {
        0
    }

    fn optionlet_info(
        &self,
        _optionlet_index: usize,
        cap_floor_length: Period,
        payment_lag: u32,
    ) -> rustingale::Result<OptionletInfo> {
        let leg = self.make_cap_floor_leg(cap_floor_length, payment_lag)?;
        let last = leg
            .last()
            .and_then(|cf| cf.as_floating_coupon())
            .ok_or_else(|| rustingale::QlError::InvalidOperation("empty Ibor leg".into()))?;
        let fixing_date = last.fixing_date()?;
        let payment_date = last.date();
        let accrual_period = last.accrual_period();
        let atm_rate = last.index_fixing(self.eval_date)?;
        let discount_factor = self.discount_ts.discount(payment_date, true)?;
        Ok(OptionletInfo {
            fixing_date,
            payment_date,
            accrual_period,
            atm_rate,
            discount_factor,
        })
    }

    fn cap_floor_price_constant_vol(
        &self,
        is_cap: bool,
        _optionlet_index: usize,
        cap_floor_length: Period,
        strike: f64,
        volatility: f64,
        vol_type: VolatilityType,
        displacement: Real,
        _vol_reference_date: Date,
        vol_day_counter: &DayCounter,
        payment_lag: u32,
        _use_forwarding_discount: bool,
    ) -> rustingale::Result<f64> {
        let leg = self.make_cap_floor_leg(cap_floor_length, payment_lag)?;
        let vol_surface: Arc<dyn OptionletVolatilityStructure> =
            Arc::new(ConstantOptionletVolatility::new(
                self.eval_date,
                Calendar::new(NullCalendar::new()),
                BusinessDayConvention::Following,
                volatility,
                vol_day_counter.clone(),
                vol_type,
                displacement,
            ));
        self.price_ibor_leg(&leg, is_cap, strike, &vol_surface)
    }

    fn atm_cap_leg_info(
        &self,
        tenor: Period,
        payment_lag: u32,
    ) -> rustingale::Result<AtmCapLegInfo> {
        let leg = self.make_cap_floor_leg(tenor, payment_lag)?;
        let mut fixing_dates = Vec::with_capacity(leg.len());
        for cf in &leg {
            let cpn = cf.as_floating_coupon().ok_or_else(|| {
                rustingale::QlError::InvalidOperation("expected floating coupon".into())
            })?;
            fixing_dates.push(cpn.fixing_date()?);
        }
        let atm_strike = CashFlows::atm_rate(
            &leg,
            &*self.discount_ts,
            false,
            Some(self.discount_ts.reference_date()),
            None,
            self.eval_date,
            None,
        )?;
        Ok(AtmCapLegInfo {
            fixing_dates,
            atm_strike,
        })
    }

    fn atm_cap_price_with_vol_surface(
        &self,
        tenor: Period,
        strike: f64,
        vol_surface: &Arc<dyn OptionletVolatilityStructure>,
        payment_lag: u32,
    ) -> rustingale::Result<f64> {
        let leg = self.make_cap_floor_leg(tenor, payment_lag)?;
        self.price_ibor_leg(&leg, true, strike, vol_surface)
    }
}

impl StripCapFloorVolParams {
    /// Validates matrix shape and bounds.
    pub fn validate(&self) -> Result<(), String> {
        if self.option_tenors.len() < 2 || self.option_tenors.len() > 30 {
            return Err("option_tenors must contain 2..=30 tenors.".into());
        }
        if self.strikes.len() < 3 || self.strikes.len() > 30 {
            return Err("strikes must contain 3..=30 strikes.".into());
        }
        for (i, &k) in self.strikes.iter().enumerate() {
            if !k.is_finite() {
                return Err("Every strike must be finite.".into());
            }
            if i > 0 && k <= self.strikes[i - 1] {
                return Err("strikes must be strictly increasing.".into());
            }
        }
        if self.vol_matrix.len() != self.option_tenors.len() {
            return Err("vol_matrix rows must equal option_tenors.len().".into());
        }
        for (r, row) in self.vol_matrix.iter().enumerate() {
            if row.len() != self.strikes.len() {
                return Err(format!(
                    "vol_matrix row {r} length ({}) must equal strikes.len() ({}).",
                    row.len(),
                    self.strikes.len()
                ));
            }
            for &v in row {
                if !v.is_finite() || v <= 0.0 || v > 5.0 {
                    return Err("All vol_matrix values must be finite and in (0, 5.0].".into());
                }
            }
        }
        if let Some(dc) = &self.discount_curve {
            dc.validate()?;
        }
        if self.queries.is_empty() || self.queries.len() > 100 {
            return Err("queries must contain 1..=100 points.".into());
        }
        Ok(())
    }
}

/// Builds a [`CapFloorTermVolSurface`] and optionally strips forward optionlets via [`OptionletStripper1`].
pub fn run_strip_capfloor_vol(
    params: &StripCapFloorVolParams,
    cache: &CurveCache,
) -> Result<StripCapFloorVolOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let cal = params.currency.calendar_or_default(params.calendar);
    let bdc = params.convention.into_ql();
    let dc = params.day_count.into_day_counter();

    let mut opt_periods = Vec::with_capacity(params.option_tenors.len());
    for t in &params.option_tenors {
        opt_periods.push(parse_tenor(t)?);
    }

    let n_rows = opt_periods.len();
    let n_cols = params.strikes.len();
    let mut mat = Matrix::zeros(n_rows, n_cols);
    for (r, row) in params.vol_matrix.iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            mat[(r, c)] = v;
        }
    }

    let surface = Arc::new(
        CapFloorTermVolSurface::new(eval_date, cal, bdc, &opt_periods, &params.strikes, &mat, dc)
            .map_err(|e| format!("CapFloorTermVolSurface failed: {e}"))?,
    );

    let (adapter, optionlets_summary): (
        Option<StrippedOptionletAdapter>,
        Vec<StrippedOptionletSummary>,
    ) = if let Some(curve_spec) = &params.discount_curve {
        let (curve, _) = curve_spec.resolve(cache)?;
        let ibor_tenor = match params.currency {
            CurrencyKind::USD => Period::new(3, TimeUnit::Months),
            _ => Period::new(6, TimeUnit::Months),
        };
        let ibor = Arc::new(
            params
                .currency
                .default_ibor_index(ibor_tenor, Some(Arc::clone(&curve)))?,
        );
        let provider: Arc<dyn OptionletCapProvider> = Arc::new(McpIborCapProvider {
            eval_date,
            ibor_index: ibor,
            discount_ts: curve,
        });
        let ql_vol_type = match params.vol_type {
            SmileVolTypeKind::ShiftedLognormal => VolatilityType::ShiftedLognormal,
            SmileVolTypeKind::Normal => VolatilityType::Normal,
        };
        let stripper = Arc::new(
            OptionletStripper1::new(
                Arc::clone(&surface),
                provider,
                None,
                1e-6,
                100,
                ql_vol_type,
                params.displacement,
                false,
                None,
                0,
            )
            .map_err(|e| format!("OptionletStripper1 failed: {e}"))?,
        );

        let fixing_dates = stripper
            .optionlet_fixing_dates()
            .map_err(|e| format!("optionlet_fixing_dates failed: {e}"))?;
        let atm_rates = stripper
            .atm_optionlet_rates()
            .map_err(|e| format!("atm_optionlet_rates failed: {e}"))?;
        let mut summaries = Vec::with_capacity(fixing_dates.len());
        for (&fd, &atm) in fixing_dates.iter().zip(atm_rates.iter()) {
            summaries.push(StrippedOptionletSummary {
                fixing_date: from_ql_date(fd)?,
                atm_rate: atm,
            });
        }

        let mut ad = StrippedOptionletAdapter::new(stripper as Arc<dyn StrippedOptionletBase>)
            .map_err(|e| format!("StrippedOptionletAdapter failed: {e}"))?;
        rustingale::Extrapolator::enable_extrapolation(&mut ad);
        (Some(ad), summaries)
    } else {
        (None, Vec::new())
    };

    let mut points = Vec::with_capacity(params.queries.len());
    for q in &params.queries {
        let p = parse_tenor(&q.tenor)?;
        let term_vol = surface
            .volatility_tenor(p, q.strike, true)
            .map_err(|e| format!("term_vol({}, {}) failed: {e}", q.tenor, q.strike))?;
        let stripped_optionlet_vol = match &adapter {
            Some(ad) => Some(
                ad.volatility_tenor(p, q.strike, true)
                    .map_err(|e| format!("optionlet_vol({}, {}) failed: {e}", q.tenor, q.strike))?,
            ),
            None => None,
        };
        ensure_finite(&[("term_vol", term_vol)])?;
        if let Some(ov) = stripped_optionlet_vol {
            ensure_finite(&[("stripped_optionlet_vol", ov)])?;
        }
        points.push(CapFloorVolPoint {
            tenor: q.tenor.clone(),
            strike: q.strike,
            term_vol,
            stripped_optionlet_vol,
        });
    }

    Ok(StripCapFloorVolOutput {
        optionlets_stripped: adapter.is_some(),
        points,
        optionlets: optionlets_summary,
    })
}
