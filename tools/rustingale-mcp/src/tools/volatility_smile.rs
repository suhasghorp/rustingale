//! `evaluate_smile_section` tool adapter for SABR, No-Arb SABR, SVI, ZABR, Kahale, and interpolated smiles.

use std::sync::Arc;

use rustingale::math::interpolations::{
    Cubic, Linear, NoArbSabrSmileSection, VolatilityType as MathVolatilityType,
};
use rustingale::termstructures::volatility::smiles::{
    KahaleSmileSection, SabrInterpolatedSmileSection, SabrSmileSection, SviSmileSection,
    ZabrFullFd, ZabrLocalVolatility, ZabrShortMaturityLognormal, ZabrShortMaturityNormal,
    ZabrSmileSection,
};
use rustingale::termstructures::volatility::{
    InterpolatedSmileSection, SmileSection, VolatilityType,
};
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{Date, DayCounter, Month, OptionType, Period, TimeUnit};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::validation::ensure_finite;

/// Volatility quoting convention for smile sections.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SmileVolTypeKind {
    /// Shifted lognormal (Black) volatility; use `shift = 0.0` for standard Black.
    ShiftedLognormal,
    /// Normal (Bachelier) volatility.
    Normal,
}

impl SmileVolTypeKind {
    const fn into_ql(self) -> VolatilityType {
        match self {
            Self::ShiftedLognormal => VolatilityType::ShiftedLognormal,
            Self::Normal => VolatilityType::Normal,
        }
    }

    const fn into_math(self) -> MathVolatilityType {
        match self {
            Self::ShiftedLognormal => MathVolatilityType::ShiftedLognormal,
            Self::Normal => MathVolatilityType::Normal,
        }
    }
}

/// 1-D interpolation scheme for market smile interpolation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum SmileInterpKind {
    /// Piecewise linear interpolation on total standard deviation.
    Linear,
    /// Natural cubic spline interpolation on total standard deviation.
    Cubic,
}

/// Evaluation strategy for the ZABR stochastic-volatility smile model.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum ZabrEvalKind {
    /// Asymptotic short-maturity lognormal approximation.
    ShortMaturityLognormal,
    /// Asymptotic short-maturity normal approximation.
    ShortMaturityNormal,
    /// Equivalent local volatility Dupire 1-D PDE solution.
    LocalVolatility,
    /// Full two-dimensional finite-difference PDE solution.
    FullFd,
}

/// Smile model specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "model", rename_all = "snake_case", deny_unknown_fields)]
pub enum SmileModelSpec {
    /// Hagan (2002) parametric SABR smile section.
    Sabr {
        /// Initial volatility scale $\alpha > 0$.
        alpha: f64,
        /// CEV exponent $\beta \in [0, 1]$.
        beta: f64,
        /// Vol-of-vol $\nu \ge 0$.
        nu: f64,
        /// Spot-vol correlation $\rho \in (-1, 1)$.
        rho: f64,
        /// Optional displacement shift for negative rates/strikes (default 0.0).
        #[serde(default)]
        shift: f64,
        /// Quoting convention (default `shifted_lognormal`).
        #[serde(default = "default_lognormal_vol")]
        vol_type: SmileVolTypeKind,
    },
    /// Doust no-arbitrage SABR smile section preserving positivity and martingale property.
    NoArbSabr {
        /// Initial volatility scale $\alpha > 0$.
        alpha: f64,
        /// CEV exponent $\beta \in (0, 1)$.
        beta: f64,
        /// Vol-of-vol $\nu > 0$.
        nu: f64,
        /// Spot-vol correlation $\rho \in (-1, 1)$.
        rho: f64,
        /// Optional displacement shift (default 0.0).
        #[serde(default)]
        shift: f64,
    },
    /// Gatheral SVI total-variance parameterization (`w(k) = a + b*(rho*(k-m) + sqrt((k-m)^2 + sigma^2))`).
    Svi {
        /// Vertical variance offset $a$.
        a: f64,
        /// Slope parameter $b \ge 0$.
        b: f64,
        /// ATM curvature $\sigma > 0$.
        sigma: f64,
        /// Skew correlation $\rho \in (-1, 1)$.
        rho: f64,
        /// Log-moneyness translation $m$.
        m: f64,
    },
    /// Andreasen-Huge ZABR smile section (`alpha, beta, nu, rho, gamma`).
    Zabr {
        /// Initial volatility $\alpha > 0$.
        alpha: f64,
        /// Local CEV exponent $\beta \in [0, 2]$.
        beta: f64,
        /// Vol-of-vol $\nu > 0$.
        nu: f64,
        /// Correlation $\rho \in (-1, 1)$.
        rho: f64,
        /// Vol-of-vol power $\gamma > 0$ ($\gamma = 1$ recovers SABR).
        gamma: f64,
        /// Evaluation strategy (default `short_maturity_lognormal`).
        #[serde(default = "default_zabr_eval")]
        evaluation: ZabrEvalKind,
    },
    /// Directly interpolated smile across `(strikes, vols)`.
    Interpolated {
        /// Strictly increasing strike grid (at least 2 points).
        strikes: Vec<f64>,
        /// Market volatilities aligned with `strikes`.
        vols: Vec<f64>,
        /// 1-D interpolation scheme (default `linear`).
        #[serde(default = "default_smile_interp")]
        interpolation: SmileInterpKind,
        /// Displacement shift (default 0.0).
        #[serde(default)]
        shift: f64,
        /// Quoting convention (default `shifted_lognormal`).
        #[serde(default = "default_lognormal_vol")]
        vol_type: SmileVolTypeKind,
    },
    /// Kahale arbitrage-free C^1 call-price spline interpolation wrapped over `(strikes, vols)`.
    Kahale {
        /// Strictly increasing strike grid (at least 3 points).
        strikes: Vec<f64>,
        /// Market Black volatilities aligned with `strikes`.
        vols: Vec<f64>,
        /// Enable exponential wing extrapolation (default `true`).
        #[serde(default = "default_true")]
        exponential_extrapolation: bool,
        /// Delete arbitrage points if encountered (default `false`).
        #[serde(default)]
        delete_arbitrage_points: bool,
    },
    /// Calibrate SABR parameters `(alpha, beta, nu, rho)` to market `(strikes, vols)`.
    CalibrateSabr {
        /// Strictly increasing strike grid (at least 4 points).
        strikes: Vec<f64>,
        /// Market volatilities aligned with `strikes`.
        vols: Vec<f64>,
        /// Optional ATM volatility override (defaults to interpolated/middle vol).
        #[serde(default)]
        atm_vol: Option<f64>,
        /// Optional initial guess for `alpha`.
        #[serde(default)]
        initial_alpha: Option<f64>,
        /// Optional initial guess (or fixed value) for `beta`.
        #[serde(default)]
        initial_beta: Option<f64>,
        /// Optional initial guess for `nu`.
        #[serde(default)]
        initial_nu: Option<f64>,
        /// Optional initial guess for `rho`.
        #[serde(default)]
        initial_rho: Option<f64>,
        /// Hold `beta` fixed at `initial_beta` (defaults to `false`).
        #[serde(default)]
        fixed_beta: bool,
        /// Weight calibration residuals by Black vega (defaults to `true`).
        #[serde(default = "default_true")]
        vega_weighted: bool,
        /// Optional displacement shift (default 0.0).
        #[serde(default)]
        shift: f64,
    },
}

const fn default_lognormal_vol() -> SmileVolTypeKind {
    SmileVolTypeKind::ShiftedLognormal
}

const fn default_zabr_eval() -> ZabrEvalKind {
    ZabrEvalKind::ShortMaturityLognormal
}

const fn default_smile_interp() -> SmileInterpKind {
    SmileInterpKind::Linear
}

const fn default_true() -> bool {
    true
}

/// Input parameters for `evaluate_smile_section`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluateSmileParams {
    /// Time to expiry in years (e.g., `1.0` for 1Y).
    pub time_to_expiry_years: f64,
    /// Forward underlying/rate level $F$.
    pub forward: f64,
    /// Discount factor applied to option/digital/density values (default `1.0`).
    #[serde(default = "default_discount")]
    pub discount_factor: f64,
    /// Smile model specification and parameters.
    pub spec: SmileModelSpec,
    /// Strikes at which to evaluate volatilities, prices, digitals, and density (1 to 200).
    #[schemars(length(min = 1, max = 200))]
    pub query_strikes: Vec<f64>,
}

const fn default_discount() -> f64 {
    1.0
}

/// Calibrated SABR parameters (returned when `spec.model == "calibrate_sabr"`).
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct CalibratedSabrParameters {
    /// Calibrated $\alpha$.
    pub alpha: f64,
    /// Calibrated $\beta$.
    pub beta: f64,
    /// Calibrated $\nu$.
    pub nu: f64,
    /// Calibrated $\rho$.
    pub rho: f64,
    /// Root-mean-square calibration error, if available.
    pub rms_error: Option<f64>,
    /// Maximum absolute calibration error, if available.
    pub max_error: Option<f64>,
}

/// Evaluated smile metrics at a single strike.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SmileStrikePoint {
    /// Query strike $K$.
    pub strike: f64,
    /// Implied volatility at `strike`.
    pub volatility: f64,
    /// Total variance $\sigma(K)^2 T$.
    pub variance: f64,
    /// Vanilla Call price under the smile.
    pub call_price: f64,
    /// Vanilla Put price under the smile.
    pub put_price: f64,
    /// Cash-or-nothing Call digital price.
    pub digital_call_price: f64,
    /// Implied risk-neutral probability density at `strike`.
    pub density: f64,
}

/// Output payload for `evaluate_smile_section`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct EvaluateSmileOutput {
    /// Model name evaluated.
    pub model: String,
    /// Time to expiry in years.
    pub time_to_expiry_years: f64,
    /// Forward level used.
    pub forward: f64,
    /// Calibrated SABR parameters when running `calibrate_sabr`.
    pub calibrated_sabr: Option<CalibratedSabrParameters>,
    /// Evaluated metrics for each strike in `query_strikes`.
    pub points: Vec<SmileStrikePoint>,
}

fn validate_market_smile(strikes: &[f64], vols: &[f64], min_pts: usize) -> Result<(), String> {
    if strikes.len() < min_pts || strikes.len() > 200 {
        return Err(format!(
            "strikes must contain between {min_pts} and 200 entries."
        ));
    }
    if strikes.len() != vols.len() {
        return Err("strikes and vols must have equal length.".into());
    }
    for (i, (&k, &v)) in strikes.iter().zip(vols).enumerate() {
        if !k.is_finite() {
            return Err(format!("Strike at index {i} is non-finite."));
        }
        if !v.is_finite() || v <= 0.0 || v > 10.0 {
            return Err(format!(
                "Volatility at index {i} must be finite and in (0, 10.0]."
            ));
        }
        if i > 0 && k <= strikes[i - 1] {
            return Err("strikes must be strictly increasing.".into());
        }
    }
    Ok(())
}

impl EvaluateSmileParams {
    /// Validates parameters and bounds.
    pub fn validate(&self) -> Result<(), String> {
        if !self.time_to_expiry_years.is_finite() || self.time_to_expiry_years <= 0.0 {
            return Err("time_to_expiry_years must be finite and positive.".into());
        }
        if !self.forward.is_finite() {
            return Err("forward must be finite.".into());
        }
        if !self.discount_factor.is_finite() || self.discount_factor <= 0.0 {
            return Err("discount_factor must be finite and positive.".into());
        }
        if self.query_strikes.is_empty() || self.query_strikes.len() > 200 {
            return Err("query_strikes must contain 1..=200 strikes.".into());
        }
        for &k in &self.query_strikes {
            if !k.is_finite() {
                return Err("Every query strike must be finite.".into());
            }
        }
        match &self.spec {
            SmileModelSpec::Interpolated { strikes, vols, .. } => {
                validate_market_smile(strikes, vols, 2)?;
            }
            SmileModelSpec::Kahale { strikes, vols, .. } => {
                validate_market_smile(strikes, vols, 3)?;
            }
            SmileModelSpec::CalibrateSabr { strikes, vols, .. } => {
                validate_market_smile(strikes, vols, 4)?;
            }
            _ => {}
        }
        Ok(())
    }
}

/// Evaluates any supported Rustingale smile section across `query_strikes`.
pub fn run(params: &EvaluateSmileParams) -> Result<EvaluateSmileOutput, String> {
    params.validate()?;

    let t = params.time_to_expiry_years;
    let fwd = params.forward;
    let mut calibrated_sabr: Option<CalibratedSabrParameters> = None;
    let model_label: String;

    let section: Arc<dyn SmileSection> = match &params.spec {
        SmileModelSpec::Sabr {
            alpha,
            beta,
            nu,
            rho,
            shift,
            vol_type,
        } => {
            model_label = "sabr".into();
            Arc::new(
                SabrSmileSection::from_time(
                    t,
                    fwd,
                    &[*alpha, *beta, *nu, *rho],
                    *shift,
                    vol_type.into_ql(),
                )
                .map_err(|e| format!("SabrSmileSection failed: {e}"))?,
            )
        }
        SmileModelSpec::NoArbSabr {
            alpha,
            beta,
            nu,
            rho,
            shift,
        } => {
            model_label = "no_arb_sabr".into();
            Arc::new(
                NoArbSabrSmileSection::new(
                    t,
                    fwd,
                    &[*alpha, *beta, *nu, *rho],
                    *shift,
                    SmileVolTypeKind::ShiftedLognormal.into_math(),
                )
                .map_err(|e| format!("NoArbSabrSmileSection failed: {e}"))?,
            )
        }
        SmileModelSpec::Svi {
            a,
            b,
            sigma,
            rho,
            m,
        } => {
            model_label = "svi".into();
            Arc::new(
                SviSmileSection::from_time(t, fwd, &[*a, *b, *sigma, *rho, *m])
                    .map_err(|e| format!("SviSmileSection failed: {e}"))?,
            )
        }
        SmileModelSpec::Zabr {
            alpha,
            beta,
            nu,
            rho,
            gamma,
            evaluation,
        } => {
            model_label = "zabr".into();
            let p = [*alpha, *beta, *nu, *rho, *gamma];
            let moneyness = [0.5, 0.75, 1.0, 1.25, 1.5];
            match evaluation {
                ZabrEvalKind::ShortMaturityLognormal => Arc::new(
                    ZabrSmileSection::<ZabrShortMaturityLognormal>::from_time(t, fwd, &p, &[], 5)
                        .map_err(|e| format!("ZabrSmileSection failed: {e}"))?,
                ),
                ZabrEvalKind::ShortMaturityNormal => Arc::new(
                    ZabrSmileSection::<ZabrShortMaturityNormal>::from_time(t, fwd, &p, &[], 5)
                        .map_err(|e| format!("ZabrSmileSection failed: {e}"))?,
                ),
                ZabrEvalKind::LocalVolatility => Arc::new(
                    ZabrSmileSection::<ZabrLocalVolatility>::from_time(t, fwd, &p, &moneyness, 2)
                        .map_err(|e| format!("ZabrSmileSection(LocalVolatility) failed: {e}"))?,
                ),
                ZabrEvalKind::FullFd => Arc::new(
                    ZabrSmileSection::<ZabrFullFd>::from_time(t, fwd, &p, &moneyness, 0)
                        .map_err(|e| format!("ZabrSmileSection(FullFd) failed: {e}"))?,
                ),
            }
        }
        SmileModelSpec::Interpolated {
            strikes,
            vols,
            interpolation,
            shift,
            vol_type,
        } => {
            model_label = "interpolated".into();
            let std_devs: Vec<f64> = vols.iter().map(|&v| v * t.sqrt()).collect();
            let dc = DayCounter::new(Actual365Fixed::new());
            let sec = match interpolation {
                SmileInterpKind::Linear => InterpolatedSmileSection::from_time(
                    t,
                    strikes.clone(),
                    &std_devs,
                    Some(fwd),
                    &Linear,
                    dc,
                    vol_type.into_ql(),
                    *shift,
                    true,
                ),
                SmileInterpKind::Cubic => InterpolatedSmileSection::from_time(
                    t,
                    strikes.clone(),
                    &std_devs,
                    Some(fwd),
                    &Cubic::default(),
                    dc,
                    vol_type.into_ql(),
                    *shift,
                    true,
                ),
            }
            .map_err(|e| format!("InterpolatedSmileSection failed: {e}"))?;
            Arc::new(sec)
        }
        SmileModelSpec::Kahale {
            strikes,
            vols,
            exponential_extrapolation,
            delete_arbitrage_points,
        } => {
            model_label = "kahale".into();
            let std_devs: Vec<f64> = vols.iter().map(|&v| v * t.sqrt()).collect();
            let dc = DayCounter::new(Actual365Fixed::new());
            let source: Arc<dyn SmileSection> = Arc::new(
                InterpolatedSmileSection::from_time(
                    t,
                    strikes.clone(),
                    &std_devs,
                    Some(fwd),
                    &Linear,
                    dc,
                    VolatilityType::ShiftedLognormal,
                    0.0,
                    true,
                )
                .map_err(|e| format!("Kahale base smile failed: {e}"))?,
            );
            Arc::new(
                KahaleSmileSection::new(
                    source,
                    Some(fwd),
                    true,
                    *exponential_extrapolation,
                    *delete_arbitrage_points,
                    &[],
                    1e-5,
                    None,
                    None,
                )
                .map_err(|e| format!("KahaleSmileSection failed: {e}"))?,
            )
        }
        SmileModelSpec::CalibrateSabr {
            strikes,
            vols,
            atm_vol,
            initial_alpha,
            initial_beta,
            initial_nu,
            initial_rho,
            fixed_beta,
            vega_weighted,
            shift,
        } => {
            model_label = "calibrate_sabr".into();
            let ref_date = Date::new(15, Month::January, 2025)
                .map_err(|e| format!("Date init failed: {e}"))?;
            let days = (t * 365.0).round().max(1.0) as i32;
            let opt_date = ref_date
                .checked_add_period(Period::new(days, TimeUnit::Days))
                .map_err(|e| format!("Date advance failed: {e}"))?;
            let dc = DayCounter::new(Actual365Fixed::new());
            let atm_v = atm_vol.unwrap_or_else(|| vols[vols.len() / 2]);
            let initial_params = [
                Some(initial_alpha.unwrap_or(0.05)),
                Some(initial_beta.unwrap_or(0.5)),
                Some(initial_nu.unwrap_or(0.3)),
                Some(initial_rho.unwrap_or(-0.1)),
            ];
            let is_fixed = [false, *fixed_beta, false, false];
            let sabr = SabrInterpolatedSmileSection::new(
                opt_date,
                ref_date,
                fwd,
                strikes.clone(),
                false,
                atm_v,
                vols,
                initial_params,
                is_fixed,
                *vega_weighted,
                None,
                None,
                dc,
                *shift,
            )
            .map_err(|e| format!("SabrInterpolatedSmileSection failed: {e}"))?;

            let alpha = sabr.alpha().map_err(|e| e.to_string())?;
            let beta = sabr.beta().map_err(|e| e.to_string())?;
            let nu = sabr.nu().map_err(|e| e.to_string())?;
            let rho = sabr.rho().map_err(|e| e.to_string())?;
            let rms_error = sabr.rms_error().ok().flatten();
            let max_error = sabr.max_error().ok().flatten();
            ensure_finite(&[("alpha", alpha), ("beta", beta), ("nu", nu), ("rho", rho)])?;

            calibrated_sabr = Some(CalibratedSabrParameters {
                alpha,
                beta,
                nu,
                rho,
                rms_error,
                max_error,
            });
            Arc::new(sabr)
        }
    };

    let mut points = Vec::with_capacity(params.query_strikes.len());
    for &k in &params.query_strikes {
        let vol = section
            .volatility(k)
            .map_err(|e| format!("volatility failed at strike {k}: {e}"))?;
        let var = section
            .variance(k)
            .map_err(|e| format!("variance failed at strike {k}: {e}"))?;
        let call_price = section
            .option_price(k, OptionType::Call, params.discount_factor)
            .map_err(|e| format!("call_price failed at strike {k}: {e}"))?;
        let put_price = section
            .option_price(k, OptionType::Put, params.discount_factor)
            .map_err(|e| format!("put_price failed at strike {k}: {e}"))?;
        let digital_call_price = section
            .digital_option_price(k, OptionType::Call, params.discount_factor, 1e-4)
            .map_err(|e| format!("digital_call_price failed at strike {k}: {e}"))?;
        let density = section
            .density(k, params.discount_factor, 1e-4)
            .map_err(|e| format!("density failed at strike {k}: {e}"))?;

        ensure_finite(&[
            ("volatility", vol),
            ("variance", var),
            ("call_price", call_price),
            ("put_price", put_price),
            ("digital_call_price", digital_call_price),
            ("density", density),
        ])?;

        points.push(SmileStrikePoint {
            strike: k,
            volatility: vol,
            variance: var,
            call_price,
            put_price,
            digital_call_price,
            density,
        });
    }

    Ok(EvaluateSmileOutput {
        model: model_label,
        time_to_expiry_years: t,
        forward: fwd,
        calibrated_sabr,
        points,
    })
}
