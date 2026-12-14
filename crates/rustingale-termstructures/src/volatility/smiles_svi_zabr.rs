//! SVI and ZABR volatility smile sections and calibrated smile interpolations matching
//! `ql/experimental/volatility/svi*.{hpp,cpp}` and
//! `ql/termstructures/volatility/zabr*.{hpp,cpp}`.

use super::smiles_zabr_fd::ZabrCallPrices;
use crate::black_formula::{
    bachelier_black_formula, black_formula_implied_std_dev, black_formula_std_dev_derivative,
};
use crate::volatility::smile_section::SmileSection;
use rustingale_core::constants::M_PI;
use rustingale_core::{
    OptionType, QL_MAX_REAL, QlError, Quote, Rate, Real, Result, SimpleQuote, Size, Time,
    Volatility, ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    ZabrEvaluation, ZabrInterpolation, ZabrModel, ZabrShortMaturityLognormal,
    ZabrShortMaturityNormal,
};
use rustingale_math::optimization::{
    CostFunction, EndCriteria, EndCriteriaType, LevenbergMarquardt, NoConstraint,
    OptimizationMethod, Problem, ProjectedCostFunction,
};
use rustingale_math::randomnumbers::HaltonRsg;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, RwLock};

// ---------------------------------------------------------------------------
// SVI (Stochastic Volatility Inspired)
// ---------------------------------------------------------------------------

const SVI_EPS1: Real = 1.0e-6;
const SVI_EPS2: Real = 0.999_999;

/// Validates SVI parameters `(a, b, sigma, rho, m)` (`QuantLib::detail::checkSviParameters`).
pub fn check_svi_parameters(
    a: Real,
    b: Real,
    sigma: Real,
    rho: Real,
    _m: Real,
    _tte: Time,
) -> Result<()> {
    ql_require!(b >= 0.0, "b ({b}) must be non negative");
    ql_require!(rho.abs() < 1.0, "rho ({rho}) must be in (-1, 1)");
    ql_require!(sigma > 0.0, "sigma ({sigma}) must be positive");
    ql_require!(
        a + b * sigma * (1.0 - rho * rho).sqrt() >= 0.0,
        "a + b sigma sqrt(1-rho^2) (a={a}, b={b}, sigma={sigma}, rho={rho}) must be non negative"
    );
    ql_require!(
        b * (1.0 + rho.abs()) <= 4.0,
        "b(1+|rho|) must be less than or equal to 4 (b={b}, rho={rho})"
    );
    Ok(())
}

/// Evaluates raw SVI total variance $w(k) = a + b(\rho(k - m) + \sqrt{(k - m)^2 + \sigma^2})$
/// (`QuantLib::detail::sviTotalVariance`).
#[inline]
pub fn svi_total_variance(a: Real, b: Real, sigma: Real, rho: Real, m: Real, k: Real) -> Real {
    a + b * (rho * (k - m) + ((k - m) * (k - m) + sigma * sigma).sqrt())
}

/// Stochastic Volatility Inspired (SVI) smile section (`QuantLib::SviSmileSection`).
#[derive(Debug, Clone)]
pub struct SviSmileSection {
    exercise_time: Time,
    exercise_date: Option<Date>,
    dc: DayCounter,
    forward: Rate,
    params: [Real; 5],
}

impl SviSmileSection {
    /// Creates an `SviSmileSection` from time to expiry, `forward`, and `[a, b, sigma, rho, m]`.
    pub fn from_time(time_to_expiry: Time, forward: Rate, svi_parameters: &[Real]) -> Result<Self> {
        let params = Self::validate_params(time_to_expiry, forward, svi_parameters)?;
        Ok(Self {
            exercise_time: time_to_expiry,
            exercise_date: None,
            dc: DayCounter::new(Actual365Fixed::new()),
            forward,
            params,
        })
    }

    /// Creates an `SviSmileSection` from expiry date `d`, `forward`, `[a, b, sigma, rho, m]`,
    /// `reference_date`, and day counter `dc`.
    pub fn from_date(
        d: Date,
        forward: Rate,
        svi_parameters: &[Real],
        reference_date: Date,
        dc: DayCounter,
    ) -> Result<Self> {
        ql_require!(
            d >= reference_date,
            "expiry date ({d}) must be >= reference date ({reference_date})"
        );
        let exercise_time = dc.year_fraction(reference_date, d);
        let params = Self::validate_params(exercise_time, forward, svi_parameters)?;
        Ok(Self {
            exercise_time,
            exercise_date: Some(d),
            dc,
            forward,
            params,
        })
    }

    fn validate_params(
        exercise_time: Time,
        forward: Rate,
        svi_parameters: &[Real],
    ) -> Result<[Real; 5]> {
        ql_require!(
            exercise_time > 0.0,
            "svi expects a strictly positive expiry time"
        );
        ql_require!(
            forward > 0.0,
            "svi expects a strictly positive forward: {forward}"
        );
        ql_require!(
            svi_parameters.len() == 5,
            "svi expects 5 parameters (a,b,sigma,rho,m) but ({}) given",
            svi_parameters.len()
        );
        let p = [
            svi_parameters[0],
            svi_parameters[1],
            svi_parameters[2],
            svi_parameters[3],
            svi_parameters[4],
        ];
        check_svi_parameters(p[0], p[1], p[2], p[3], p[4], exercise_time)?;
        Ok(p)
    }

    /// Returns SVI parameter `a`.
    pub const fn a(&self) -> Real {
        self.params[0]
    }

    /// Returns SVI parameter `b`.
    pub const fn b(&self) -> Real {
        self.params[1]
    }

    /// Returns SVI parameter `sigma`.
    pub const fn sigma(&self) -> Real {
        self.params[2]
    }

    /// Returns SVI parameter `rho`.
    pub const fn rho(&self) -> Real {
        self.params[3]
    }

    /// Returns SVI parameter `m`.
    pub const fn m(&self) -> Real {
        self.params[4]
    }
}

impl SmileSection for SviSmileSection {
    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.forward)
    }

    fn exercise_date(&self) -> Option<Date> {
        self.exercise_date
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let k = (strike.max(1.0e-6) / self.forward).ln();
        let total_var = svi_total_variance(
            self.params[0],
            self.params[1],
            self.params[2],
            self.params[3],
            self.params[4],
            k,
        );
        Ok((total_var / self.exercise_time).max(0.0).sqrt())
    }
}

fn svi_default_values(params: &mut [Option<Real>; 5], expiry_time: Time) -> [Real; 5] {
    let sigma = params[2].unwrap_or(0.1);
    let rho = params[3].unwrap_or(-0.4);
    let m = params[4].unwrap_or(0.0);
    let b = params[1].unwrap_or_else(|| 2.0 / (1.0 + rho.abs()));
    let a = params[0].unwrap_or_else(|| {
        let candidate =
            0.20 * 0.20 * expiry_time - b * (rho * (-m) + (m * m + sigma * sigma).sqrt());
        let bound = -b * sigma * (1.0 - rho * rho).sqrt() + SVI_EPS1;
        candidate.max(bound)
    });
    params[0] = Some(a);
    params[1] = Some(b);
    params[2] = Some(sigma);
    params[3] = Some(rho);
    params[4] = Some(m);
    [a, b, sigma, rho, m]
}

fn svi_inverse(y: &[Real; 5]) -> Array {
    let mut x = Array::new(5);
    x[2] = (y[2] - SVI_EPS1).max(0.0).sqrt();
    x[3] = (y[3] / SVI_EPS2).clamp(-1.0, 1.0).asin();
    x[4] = y[4];
    x[1] = (y[1] / 4.0 * (1.0 + y[3].abs()) / SVI_EPS2 * M_PI - 0.5 * M_PI).tan();
    x[0] = (y[0] - SVI_EPS1 + y[1] * y[2] * (1.0 - y[3] * y[3]).sqrt())
        .max(0.0)
        .sqrt();
    x
}

fn svi_direct(x: &Array, is_fixed: [bool; 5], fixed_params: &[Real; 5]) -> [Real; 5] {
    let mut y = [0.0; 5];
    y[2] = if is_fixed[2] {
        fixed_params[2]
    } else {
        x[2] * x[2] + SVI_EPS1
    };
    y[3] = if is_fixed[3] {
        fixed_params[3]
    } else {
        x[3].sin() * SVI_EPS2
    };
    y[4] = if is_fixed[4] { fixed_params[4] } else { x[4] };
    y[1] = if is_fixed[1] {
        fixed_params[1]
    } else {
        (x[1].atan() + 0.5 * M_PI) / M_PI * SVI_EPS2 * 4.0 / (1.0 + y[3].abs())
    };
    y[0] = if is_fixed[0] {
        fixed_params[0]
    } else {
        SVI_EPS1 + x[0] * x[0] - y[1] * y[2] * (1.0 - y[3] * y[3]).sqrt()
    };
    y
}

fn svi_guess(values: &mut [Real; 5], is_fixed: [bool; 5], expiry_time: Time, r: &[Real]) {
    let mut j = 0;
    if !is_fixed[2] {
        values[2] = r[j] + SVI_EPS1;
        j += 1;
    }
    if !is_fixed[3] {
        values[3] = (2.0 * r[j] - 1.0) * SVI_EPS2;
        j += 1;
    }
    if !is_fixed[4] {
        values[4] = 2.0 * r[j] - 1.0;
        j += 1;
    }
    if !is_fixed[1] {
        values[1] = r[j] * 4.0 / (1.0 + values[3].abs()) * SVI_EPS2;
        j += 1;
    }
    if !is_fixed[0] {
        values[0] = r[j] * expiry_time
            - SVI_EPS2 * (values[1] * values[2] * (1.0 - values[3] * values[3]).sqrt());
    }
}

struct SviCostFunction {
    strikes: Vec<Rate>,
    vols: Vec<Volatility>,
    weights: Vec<Real>,
    t: Time,
    forward: Real,
    is_fixed: [bool; 5],
    fixed_params: [Real; 5],
}

impl CostFunction for SviCostFunction {
    fn value(&self, x: &Array) -> Result<Real> {
        let p = svi_direct(x, self.is_fixed, &self.fixed_params);
        let section = SviSmileSection::from_time(self.t, self.forward, &p)?;
        let mut total = 0.0;
        for i in 0..self.strikes.len() {
            let err = section.volatility(self.strikes[i])? - self.vols[i];
            total += err * err * self.weights[i];
        }
        Ok(total)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let p = svi_direct(x, self.is_fixed, &self.fixed_params);
        let section = SviSmileSection::from_time(self.t, self.forward, &p)?;
        let mut out = Array::new(self.strikes.len());
        for i in 0..self.strikes.len() {
            let err = section.volatility(self.strikes[i])? - self.vols[i];
            out[i] = err * self.weights[i].sqrt();
        }
        Ok(out)
    }
}

/// Calibrated SVI smile interpolation between discrete volatility points
/// (`QuantLib::SviInterpolation`).
#[derive(Debug, Clone)]
pub struct SviInterpolation {
    t: Time,
    forward: Real,
    params: [Real; 5],
    weights: Vec<Real>,
    rms_error: Real,
    max_error: Real,
    end_criteria: EndCriteriaType,
    section: SviSmileSection,
}

impl SviInterpolation {
    /// Calibrates an SVI smile to `(strikes, vols)` at expiry `t` and `forward`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        strikes: &[Rate],
        vols: &[Volatility],
        t: Time,
        forward: Real,
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
    ) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "at least one strike required");
        ql_require!(
            strikes.len() == vols.len(),
            "strikes/vols length mismatch ({} vs {})",
            strikes.len(),
            vols.len()
        );
        ql_require!(t > 0.0, "expiry time must be positive: {t}");
        ql_require!(forward > 0.0, "forward must be positive: {forward}");

        let mut opt_params = initial_params;
        let mut fixed_flags = is_fixed;
        for i in 0..5 {
            if opt_params[i].is_none() {
                fixed_flags[i] = false;
            }
        }
        let resolved = svi_default_values(&mut opt_params, t);
        let weights = Self::compute_weights(strikes, vols, t, forward, vega_weighted);
        let ec = match end_criteria {
            Some(c) => c,
            None => EndCriteria::with_all(60_000, 100, 1.0e-8, 1.0e-8, 1.0e-8)?,
        };
        let method = opt_method.unwrap_or_else(|| {
            Arc::new(Mutex::new(LevenbergMarquardt::new(
                1.0e-8, 1.0e-8, 1.0e-8, false,
            )))
        });

        let (best_params, best_rms, best_max, best_ec) = Self::run_calibration(
            strikes,
            vols,
            t,
            forward,
            resolved,
            fixed_flags,
            &weights,
            &ec,
            &method,
            error_accept,
            use_max_error,
            max_guesses,
        )?;

        let section = SviSmileSection::from_time(t, forward, &best_params)?;
        Ok(Self {
            t,
            forward,
            params: best_params,
            weights,
            rms_error: best_rms,
            max_error: best_max,
            end_criteria: best_ec,
            section,
        })
    }

    fn compute_weights(
        strikes: &[Rate],
        vols: &[Volatility],
        t: Time,
        forward: Real,
        vega_weighted: bool,
    ) -> Vec<Real> {
        let n = strikes.len();
        if !vega_weighted {
            return vec![1.0 / (n as Real); n];
        }
        let mut weights = Vec::with_capacity(n);
        let mut sum = 0.0;
        for (&k, &v) in strikes.iter().zip(vols.iter()) {
            let w =
                black_formula_std_dev_derivative(k, forward, v * t.sqrt(), 1.0, 0.0).unwrap_or(0.0);
            weights.push(w);
            sum += w;
        }
        if sum > 0.0 {
            for w in &mut weights {
                *w /= sum;
            }
        } else {
            weights.fill(1.0 / (n as Real));
        }
        weights
    }

    #[expect(clippy::too_many_arguments, reason = "internal calibration helper")]
    fn run_calibration(
        strikes: &[Rate],
        vols: &[Volatility],
        t: Time,
        forward: Real,
        resolved: [Real; 5],
        fixed_flags: [bool; 5],
        weights: &[Real],
        ec: &EndCriteria,
        method: &Arc<Mutex<dyn OptimizationMethod>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
    ) -> Result<([Real; 5], Real, Real, EndCriteriaType)> {
        let n = strikes.len();
        let free_dim = 5 - fixed_flags.iter().filter(|&&f| f).count();
        if free_dim == 0 || n == 0 {
            let sec = SviSmileSection::from_time(t, forward, &resolved)?;
            let mut sq_sum = 0.0;
            let mut max_e = 0.0_f64;
            for (&k, &v) in strikes.iter().zip(vols.iter()) {
                let err = (sec.volatility(k)? - v).abs();
                sq_sum += err * err;
                max_e = max_e.max(err);
            }
            return Ok((
                resolved,
                (sq_sum / (n as Real)).sqrt(),
                max_e,
                EndCriteriaType::None,
            ));
        }

        let mut best_params = resolved;
        let mut best_rms = Real::MAX;
        let mut best_max = Real::MAX;
        let mut best_ec = EndCriteriaType::None;
        let mut halton = HaltonRsg::new(free_dim, 42, true, false)?;
        let mut current_init = resolved;
        let guesses = max_guesses.max(1);

        for g_idx in 0..guesses {
            if g_idx > 0 {
                let sample = halton.next_sequence();
                svi_guess(&mut current_init, fixed_flags, t, &sample.value);
            }
            let full_x = svi_inverse(&current_init);
            let cost = SviCostFunction {
                strikes: strikes.to_vec(),
                vols: vols.to_vec(),
                weights: weights.to_vec(),
                t,
                forward,
                is_fixed: fixed_flags,
                fixed_params: resolved,
            };
            let proj_cost = ProjectedCostFunction::new(&cost, &full_x, fixed_flags.to_vec())?;
            let proj_x = proj_cost.projection().project(&full_x)?;
            let constraint = NoConstraint;
            let mut problem = Problem::new(&proj_cost, &constraint, proj_x);

            let status = {
                let mut guard = method
                    .lock()
                    .map_err(|_| QlError::InvalidOperation("optimizer mutex poisoned".into()))?;
                guard.minimize(&mut problem, ec)?
            };

            let full_opt_x = proj_cost.projection().include(problem.current_value())?;
            let candidate = svi_direct(&full_opt_x, fixed_flags, &resolved);
            if let Ok(sec) = SviSmileSection::from_time(t, forward, &candidate) {
                let mut sq_sum = 0.0;
                let mut max_e = 0.0_f64;
                let mut valid = true;
                for (&k, &v) in strikes.iter().zip(vols.iter()) {
                    if let Ok(mv) = sec.volatility(k) {
                        let err = (mv - v).abs();
                        sq_sum += err * err;
                        max_e = max_e.max(err);
                    } else {
                        valid = false;
                        break;
                    }
                }
                if valid {
                    let rms = (sq_sum / (n as Real)).sqrt();
                    let metric = if use_max_error { max_e } else { rms };
                    let best_metric = if use_max_error { best_max } else { best_rms };
                    if metric < best_metric {
                        best_params = candidate;
                        best_rms = rms;
                        best_max = max_e;
                        best_ec = status;
                    }
                    if metric <= error_accept {
                        break;
                    }
                }
            }
        }
        Ok((best_params, best_rms, best_max, best_ec))
    }

    /// Evaluates the calibrated SVI volatility at `strike`.
    pub fn value(&self, strike: Rate) -> Result<Volatility> {
        self.section.volatility(strike)
    }

    /// Expiry time.
    pub const fn expiry(&self) -> Time {
        self.t
    }

    /// Forward price/rate.
    pub const fn forward(&self) -> Real {
        self.forward
    }

    /// Calibrated `a`.
    pub const fn a(&self) -> Real {
        self.params[0]
    }

    /// Calibrated `b`.
    pub const fn b(&self) -> Real {
        self.params[1]
    }

    /// Calibrated `sigma`.
    pub const fn sigma(&self) -> Real {
        self.params[2]
    }

    /// Calibrated `rho`.
    pub const fn rho(&self) -> Real {
        self.params[3]
    }

    /// Calibrated `m`.
    pub const fn m(&self) -> Real {
        self.params[4]
    }

    /// RMS calibration error.
    pub const fn rms_error(&self) -> Real {
        self.rms_error
    }

    /// Maximum calibration error.
    pub const fn max_error(&self) -> Real {
        self.max_error
    }

    /// Calibration weights.
    pub fn interpolation_weights(&self) -> &[Real] {
        &self.weights
    }

    /// Optimization termination criterion.
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.end_criteria
    }
}

#[derive(Debug, Clone)]
struct SviSmileCache {
    snapshot: Vec<u64>,
    actual_strikes: Vec<Rate>,
    interp: SviInterpolation,
}

/// Calibrated SVI smile section (`QuantLib::SviInterpolatedSmileSection`).
pub struct SviInterpolatedSmileSection {
    exercise_date: Date,
    reference_date: Date,
    exercise_time: Time,
    dc: DayCounter,
    forward: Arc<dyn Quote>,
    atm_vol: Arc<dyn Quote>,
    vol_quotes: Vec<Arc<dyn Quote>>,
    strikes: Vec<Rate>,
    has_floating_strikes: bool,
    initial_params: [Option<Real>; 5],
    is_fixed: [bool; 5],
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    cache: RwLock<SviSmileCache>,
}

impl std::fmt::Debug for SviInterpolatedSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SviInterpolatedSmileSection")
            .field("exercise_date", &self.exercise_date)
            .field("exercise_time", &self.exercise_time)
            .finish_non_exhaustive()
    }
}

impl SviInterpolatedSmileSection {
    /// Creates an `SviInterpolatedSmileSection` from market quotes.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_quotes(
        option_date: Date,
        reference_date: Date,
        forward: Arc<dyn Quote>,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Arc<dyn Quote>,
        vol_handles: Vec<Arc<dyn Quote>>,
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
    ) -> Result<Self> {
        ql_require!(
            option_date > reference_date,
            "option date ({option_date}) must be after reference date ({reference_date})"
        );
        ql_require!(
            strikes.len() == vol_handles.len(),
            "strikes/vols mismatch ({} vs {})",
            strikes.len(),
            vol_handles.len()
        );
        let exercise_time = dc.year_fraction(reference_date, option_date);
        let (snapshot, actual_strikes, interp) = Self::calibrate(
            exercise_time,
            &forward,
            &atm_volatility,
            &vol_handles,
            &strikes,
            has_floating_strikes,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method.clone(),
        )?;
        Ok(Self {
            exercise_date: option_date,
            reference_date,
            exercise_time,
            dc,
            forward,
            atm_vol: atm_volatility,
            vol_quotes: vol_handles,
            strikes,
            has_floating_strikes,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            cache: RwLock::new(SviSmileCache {
                snapshot,
                actual_strikes,
                interp,
            }),
        })
    }

    /// Creates an `SviInterpolatedSmileSection` from scalar market values.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        option_date: Date,
        reference_date: Date,
        forward: Rate,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Volatility,
        vols: &[Volatility],
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
    ) -> Result<Self> {
        let vol_handles = vols
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        Self::with_quotes(
            option_date,
            reference_date,
            Arc::new(SimpleQuote::new(forward)),
            strikes,
            has_floating_strikes,
            Arc::new(SimpleQuote::new(atm_volatility)),
            vol_handles,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            dc,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal calibration helper")]
    fn calibrate(
        exercise_time: Time,
        forward: &Arc<dyn Quote>,
        atm_vol: &Arc<dyn Quote>,
        vol_quotes: &[Arc<dyn Quote>],
        strikes: &[Rate],
        has_floating_strikes: bool,
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Result<(Vec<u64>, Vec<Rate>, SviInterpolation)> {
        let fwd_val = forward.value()?;
        let atm_val = if has_floating_strikes {
            atm_vol.value()?
        } else {
            0.0
        };
        let mut snapshot = Vec::with_capacity(vol_quotes.len() + 2);
        snapshot.push(fwd_val.to_bits());
        snapshot.push(atm_val.to_bits());

        let mut actual_strikes = Vec::new();
        let mut vols = Vec::new();
        for (i, q) in vol_quotes.iter().enumerate() {
            if q.is_valid() {
                let v = q.value()?;
                snapshot.push(v.to_bits());
                if has_floating_strikes {
                    actual_strikes.push(fwd_val + strikes[i]);
                    vols.push(atm_val + v);
                } else {
                    actual_strikes.push(strikes[i]);
                    vols.push(v);
                }
            } else {
                snapshot.push(u64::MAX);
            }
        }
        let interp = SviInterpolation::new(
            &actual_strikes,
            &vols,
            exercise_time,
            fwd_val,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            0.0020,
            false,
            50,
        )?;
        Ok((snapshot, actual_strikes, interp))
    }

    fn current_snapshot(&self) -> Result<Vec<u64>> {
        let fwd_val = self.forward.value()?;
        let atm_val = if self.has_floating_strikes {
            self.atm_vol.value()?
        } else {
            0.0
        };
        let mut snap = Vec::with_capacity(self.vol_quotes.len() + 2);
        snap.push(fwd_val.to_bits());
        snap.push(atm_val.to_bits());
        for q in &self.vol_quotes {
            if q.is_valid() {
                snap.push(q.value()?.to_bits());
            } else {
                snap.push(u64::MAX);
            }
        }
        Ok(snap)
    }

    fn with_cache<T>(&self, f: impl FnOnce(&SviSmileCache) -> Result<T>) -> Result<T> {
        let snap = self.current_snapshot()?;
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
            if guard.snapshot == snap {
                return f(&guard);
            }
        }
        let (new_snap, actual_strikes, interp) = Self::calibrate(
            self.exercise_time,
            &self.forward,
            &self.atm_vol,
            &self.vol_quotes,
            &self.strikes,
            self.has_floating_strikes,
            self.initial_params,
            self.is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
        )?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = SviSmileCache {
            snapshot: new_snap,
            actual_strikes,
            interp,
        };
        f(&guard)
    }

    /// Calibrated `a`.
    pub fn a(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.a()))
    }

    /// Calibrated `b`.
    pub fn b(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.b()))
    }

    /// Calibrated `sigma`.
    pub fn sigma(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.sigma()))
    }

    /// Calibrated `rho`.
    pub fn rho(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.rho()))
    }

    /// Calibrated `m`.
    pub fn m(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.m()))
    }

    /// RMS calibration error.
    pub fn rms_error(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.rms_error()))
    }

    /// Max calibration error.
    pub fn max_error(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.max_error()))
    }

    /// Optimization termination criterion.
    pub fn end_criteria(&self) -> Result<EndCriteriaType> {
        self.with_cache(|c| Ok(c.interp.end_criteria()))
    }
}

impl SmileSection for SviInterpolatedSmileSection {
    fn min_strike(&self) -> Rate {
        self.with_cache(|c| Ok(c.actual_strikes.first().copied().unwrap_or(0.0)))
            .unwrap_or(0.0)
    }

    fn max_strike(&self) -> Rate {
        self.with_cache(|c| Ok(c.actual_strikes.last().copied().unwrap_or(QL_MAX_REAL)))
            .unwrap_or(QL_MAX_REAL)
    }

    fn atm_level(&self) -> Option<Real> {
        self.forward.value().ok()
    }

    fn exercise_date(&self) -> Option<Date> {
        Some(self.exercise_date)
    }

    fn reference_date(&self) -> Option<Date> {
        Some(self.reference_date)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.with_cache(|c| c.interp.value(strike))
    }
}

// ---------------------------------------------------------------------------
// ZABR SmileSection & ZabrInterpolatedSmileSection
// ---------------------------------------------------------------------------

/// Evaluation strategy tag for [`ZabrSmileSection`]: [`ZabrShortMaturityLognormal`],
/// [`ZabrShortMaturityNormal`], [`ZabrLocalVolatility`](super::ZabrLocalVolatility)
/// or [`ZabrFullFd`](super::ZabrFullFd).
pub trait ZabrSmileEvaluation: ZabrEvaluation {
    /// Computes option price under this evaluation strategy.
    fn eval_option_price(
        section: &ZabrSmileSection<Self>,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Result<Real>
    where
        Self: Sized;

    /// Computes implied volatility under this evaluation strategy.
    fn eval_volatility(section: &ZabrSmileSection<Self>, strike: Rate) -> Result<Volatility>
    where
        Self: Sized;

    /// Undiscounted call prices at the increasing `strikes` from a PDE, for
    /// the strategies that interpolate such prices; `None` for the others.
    ///
    /// # Errors
    /// Returns an error if the PDE cannot be set up or solved.
    fn pde_call_prices(_model: &ZabrModel, _strikes: &[Rate]) -> Option<Result<Vec<Real>>> {
        None
    }
}

impl ZabrSmileEvaluation for ZabrShortMaturityLognormal {
    fn eval_option_price(
        section: &ZabrSmileSection<Self>,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Result<Real> {
        crate::black_formula::black_formula(
            option_type,
            strike,
            section.model.forward(),
            section.volatility_impl(strike)? * section.exercise_time.sqrt(),
            discount,
            0.0,
        )
    }

    fn eval_volatility(section: &ZabrSmileSection<Self>, strike: Rate) -> Result<Volatility> {
        section.model.lognormal_volatility(strike.max(1.0e-6))
    }
}

/// Black volatility implied by the out-of-the-money price at `strike`.
pub(super) fn implied_volatility<E: ZabrSmileEvaluation>(
    section: &ZabrSmileSection<E>,
    strike: Rate,
) -> Result<Volatility> {
    let fwd = section.model.forward();
    let option_type = if strike >= fwd {
        OptionType::Call
    } else {
        OptionType::Put
    };
    let price = E::eval_option_price(section, strike, option_type, 1.0)?;
    let std_dev = black_formula_implied_std_dev(
        option_type,
        strike,
        fwd,
        price,
        1.0,
        0.0,
        None,
        1.0e-6,
        100,
    )?;
    Ok(std_dev / section.exercise_time.sqrt())
}

impl ZabrSmileEvaluation for ZabrShortMaturityNormal {
    fn eval_option_price(
        section: &ZabrSmileSection<Self>,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
    ) -> Result<Real> {
        bachelier_black_formula(
            option_type,
            strike,
            section.model.forward(),
            section.model.normal_volatility(strike)? * section.exercise_time.sqrt(),
            discount,
        )
    }

    fn eval_volatility(section: &ZabrSmileSection<Self>, strike: Rate) -> Result<Volatility> {
        implied_volatility(section, strike)
    }
}

/// ZABR smile section (`QuantLib::ZabrSmileSection<Evaluation>`).
#[derive(Debug, Clone)]
pub struct ZabrSmileSection<E: ZabrSmileEvaluation> {
    exercise_time: Time,
    exercise_date: Option<Date>,
    dc: DayCounter,
    model: ZabrModel,
    call_prices: Option<ZabrCallPrices>,
    _marker: PhantomData<E>,
}

impl<E: ZabrSmileEvaluation> ZabrSmileSection<E> {
    /// Creates a `ZabrSmileSection` from `time_to_expiry`, `forward`, and `[alpha, beta, nu, rho, gamma]`.
    pub fn from_time(
        time_to_expiry: Time,
        forward: Rate,
        zabr_params: &[Real],
        moneyness: &[Real],
        fd_refinement: Size,
    ) -> Result<Self> {
        ql_require!(
            zabr_params.len() >= 5,
            "zabr expects 5 parameters (alpha,beta,nu,rho,gamma) but ({}) given",
            zabr_params.len()
        );
        let model = ZabrModel::new(
            time_to_expiry,
            forward,
            zabr_params[0],
            zabr_params[1],
            zabr_params[2],
            zabr_params[3],
            zabr_params[4],
        )?;
        let call_prices = ZabrCallPrices::new::<E>(&model, moneyness, fd_refinement)?;
        Ok(Self {
            exercise_time: time_to_expiry,
            exercise_date: None,
            dc: DayCounter::new(Actual365Fixed::new()),
            model,
            call_prices,
            _marker: PhantomData,
        })
    }

    /// Creates a `ZabrSmileSection` from expiry date `d`, `forward`, and `[alpha, beta, nu, rho, gamma]`.
    pub fn from_date(
        d: Date,
        forward: Rate,
        zabr_params: &[Real],
        reference_date: Date,
        dc: DayCounter,
        moneyness: &[Real],
        fd_refinement: Size,
    ) -> Result<Self> {
        ql_require!(
            d >= reference_date,
            "expiry date ({d}) must be >= reference date ({reference_date})"
        );
        let time_to_expiry = dc.year_fraction(reference_date, d);
        let mut s = Self::from_time(
            time_to_expiry,
            forward,
            zabr_params,
            moneyness,
            fd_refinement,
        )?;
        s.exercise_date = Some(d);
        s.dc = dc;
        Ok(s)
    }

    /// Interpolated PDE prices, if the evaluation uses any.
    pub(super) const fn call_prices(&self) -> Option<&ZabrCallPrices> {
        self.call_prices.as_ref()
    }

    /// Returns a reference to the underlying [`ZabrModel`].
    pub const fn model(&self) -> &ZabrModel {
        &self.model
    }
}

impl<E: ZabrSmileEvaluation> SmileSection for ZabrSmileSection<E> {
    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.model.forward())
    }

    fn exercise_date(&self) -> Option<Date> {
        self.exercise_date
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        E::eval_option_price(self, strike, option_type, discount)
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        E::eval_volatility(self, strike)
    }
}

struct ZabrInterpolatedCache<E: ZabrEvaluation> {
    snapshot: Vec<u64>,
    actual_strikes: Vec<Rate>,
    interp: ZabrInterpolation<E>,
}

/// Calibrated ZABR smile section (`QuantLib::ZabrInterpolatedSmileSection<Evaluation>`).
pub struct ZabrInterpolatedSmileSection<E: ZabrEvaluation> {
    exercise_date: Date,
    reference_date: Date,
    exercise_time: Time,
    dc: DayCounter,
    forward: Arc<dyn Quote>,
    atm_vol: Arc<dyn Quote>,
    vol_quotes: Vec<Arc<dyn Quote>>,
    strikes: Vec<Rate>,
    has_floating_strikes: bool,
    initial_params: [Option<Real>; 5],
    is_fixed: [bool; 5],
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    cache: RwLock<ZabrInterpolatedCache<E>>,
}

impl<E: ZabrEvaluation> std::fmt::Debug for ZabrInterpolatedSmileSection<E> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZabrInterpolatedSmileSection")
            .field("exercise_date", &self.exercise_date)
            .field("exercise_time", &self.exercise_time)
            .finish_non_exhaustive()
    }
}

impl<E: ZabrEvaluation> ZabrInterpolatedSmileSection<E> {
    /// Creates a `ZabrInterpolatedSmileSection` from market quotes.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_quotes(
        option_date: Date,
        reference_date: Date,
        forward: Arc<dyn Quote>,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Arc<dyn Quote>,
        vol_handles: Vec<Arc<dyn Quote>>,
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
    ) -> Result<Self> {
        ql_require!(
            option_date > reference_date,
            "option date ({option_date}) must be after reference date ({reference_date})"
        );
        ql_require!(
            strikes.len() == vol_handles.len(),
            "strikes/vols mismatch ({} vs {})",
            strikes.len(),
            vol_handles.len()
        );
        let exercise_time = dc.year_fraction(reference_date, option_date);
        let (snapshot, actual_strikes, interp) = Self::calibrate(
            exercise_time,
            &forward,
            &atm_volatility,
            &vol_handles,
            &strikes,
            has_floating_strikes,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method.clone(),
        )?;
        Ok(Self {
            exercise_date: option_date,
            reference_date,
            exercise_time,
            dc,
            forward,
            atm_vol: atm_volatility,
            vol_quotes: vol_handles,
            strikes,
            has_floating_strikes,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            cache: RwLock::new(ZabrInterpolatedCache {
                snapshot,
                actual_strikes,
                interp,
            }),
        })
    }

    /// Creates a `ZabrInterpolatedSmileSection` from scalar values.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        option_date: Date,
        reference_date: Date,
        forward: Rate,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Volatility,
        vols: &[Volatility],
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
    ) -> Result<Self> {
        let vol_handles = vols
            .iter()
            .map(|&v| Arc::new(SimpleQuote::new(v)) as Arc<dyn Quote>)
            .collect();
        Self::with_quotes(
            option_date,
            reference_date,
            Arc::new(SimpleQuote::new(forward)),
            strikes,
            has_floating_strikes,
            Arc::new(SimpleQuote::new(atm_volatility)),
            vol_handles,
            initial_params,
            is_fixed,
            vega_weighted,
            end_criteria,
            opt_method,
            dc,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal calibration helper")]
    fn calibrate(
        exercise_time: Time,
        forward: &Arc<dyn Quote>,
        atm_vol: &Arc<dyn Quote>,
        vol_quotes: &[Arc<dyn Quote>],
        strikes: &[Rate],
        has_floating_strikes: bool,
        initial_params: [Option<Real>; 5],
        is_fixed: [bool; 5],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    ) -> Result<(Vec<u64>, Vec<Rate>, ZabrInterpolation<E>)> {
        let fwd_val = forward.value()?;
        let atm_val = if has_floating_strikes {
            atm_vol.value()?
        } else {
            0.0
        };
        let mut snapshot = Vec::with_capacity(vol_quotes.len() + 2);
        snapshot.push(fwd_val.to_bits());
        snapshot.push(atm_val.to_bits());
        let mut actual_strikes = Vec::new();
        let mut vols = Vec::new();
        for (i, q) in vol_quotes.iter().enumerate() {
            if q.is_valid() {
                let v = q.value()?;
                snapshot.push(v.to_bits());
                if has_floating_strikes {
                    actual_strikes.push(fwd_val + strikes[i]);
                    vols.push(atm_val + v);
                } else {
                    actual_strikes.push(strikes[i]);
                    vols.push(v);
                }
            } else {
                snapshot.push(u64::MAX);
            }
        }
        let mut interp = ZabrInterpolation::<E>::new(
            actual_strikes.clone(),
            vols,
            exercise_time,
            fwd_val,
            initial_params[0],
            initial_params[1],
            initial_params[2],
            initial_params[3],
            initial_params[4],
            is_fixed[0],
            is_fixed[1],
            is_fixed[2],
            is_fixed[3],
            is_fixed[4],
            vega_weighted,
            end_criteria,
            opt_method,
            0.0020,
            false,
            50,
        )?;
        interp.update()?;
        Ok((snapshot, actual_strikes, interp))
    }

    fn current_snapshot(&self) -> Result<Vec<u64>> {
        let fwd_val = self.forward.value()?;
        let atm_val = if self.has_floating_strikes {
            self.atm_vol.value()?
        } else {
            0.0
        };
        let mut snap = Vec::with_capacity(self.vol_quotes.len() + 2);
        snap.push(fwd_val.to_bits());
        snap.push(atm_val.to_bits());
        for q in &self.vol_quotes {
            if q.is_valid() {
                snap.push(q.value()?.to_bits());
            } else {
                snap.push(u64::MAX);
            }
        }
        Ok(snap)
    }

    fn with_cache<T>(&self, f: impl FnOnce(&ZabrInterpolatedCache<E>) -> Result<T>) -> Result<T> {
        let snap = self.current_snapshot()?;
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
            if guard.snapshot == snap {
                return f(&guard);
            }
        }
        let (new_snap, actual_strikes, interp) = Self::calibrate(
            self.exercise_time,
            &self.forward,
            &self.atm_vol,
            &self.vol_quotes,
            &self.strikes,
            self.has_floating_strikes,
            self.initial_params,
            self.is_fixed,
            self.vega_weighted,
            self.end_criteria,
            self.opt_method.clone(),
        )?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = ZabrInterpolatedCache {
            snapshot: new_snap,
            actual_strikes,
            interp,
        };
        f(&guard)
    }

    /// Calibrated $\alpha$.
    pub fn alpha(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.alpha()))
    }

    /// Calibrated $\beta$.
    pub fn beta(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.beta()))
    }

    /// Calibrated $\nu$.
    pub fn nu(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.nu()))
    }

    /// Calibrated $\rho$.
    pub fn rho(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.rho()))
    }

    /// Calibrated $\gamma$.
    pub fn gamma(&self) -> Result<Real> {
        self.with_cache(|c| Ok(c.interp.gamma()))
    }

    /// Calibration RMS error.
    pub fn rms_error(&self) -> Result<Option<Real>> {
        self.with_cache(|c| Ok(c.interp.rms_error()))
    }

    /// Calibration max error.
    pub fn max_error(&self) -> Result<Option<Real>> {
        self.with_cache(|c| Ok(c.interp.max_error()))
    }

    /// Optimization termination criterion.
    pub fn end_criteria(&self) -> Result<EndCriteriaType> {
        self.with_cache(|c| Ok(c.interp.end_criteria()))
    }
}

impl<E: ZabrEvaluation> SmileSection for ZabrInterpolatedSmileSection<E> {
    fn min_strike(&self) -> Rate {
        self.with_cache(|c| Ok(c.actual_strikes.first().copied().unwrap_or(0.0)))
            .unwrap_or(0.0)
    }

    fn max_strike(&self) -> Rate {
        self.with_cache(|c| Ok(c.actual_strikes.last().copied().unwrap_or(QL_MAX_REAL)))
            .unwrap_or(QL_MAX_REAL)
    }

    fn atm_level(&self) -> Option<Real> {
        self.forward.value().ok()
    }

    fn exercise_date(&self) -> Option<Date> {
        Some(self.exercise_date)
    }

    fn reference_date(&self) -> Option<Date> {
        Some(self.reference_date)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.with_cache(|c| c.interp.value_with_extrapolation(strike, true))
    }
}
