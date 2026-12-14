//! Andreasen-Huge local and implied volatility interpolation matching
//! `ql/termstructures/volatility/equityfx/andreasenhugevolatilityinterpl.{hpp,cpp}`,
//! `andreasenhugevolatilityadapter.{hpp,cpp}`, and `andreasenhugelocalvoladapter.{hpp,cpp}`.

use crate::black_formula::{
    black_formula, black_formula_implied_std_dev_li_rs, black_formula_vol_derivative,
};
use crate::termstructure::TermStructure;
use crate::volatility::black_vol_term_structure::{
    BlackVarianceTermStructure, BlackVolTermStructure, black_variance_vol_impl,
};
use crate::volatility::local_vol::LocalVolTermStructure;
use crate::volatility::smiles::{ConcentratingMesher1d, TripleBandOp1d};
use crate::volatility::vol_term_structure::VolatilityTermStructure;
use crate::yields::YieldTermStructure;
use rustingale_core::{
    DiscountFactor, Natural, OptionType, QL_MAX_REAL, QlError, Quote, Rate, Real, Result,
    SimpleQuote, Size, Time, Volatility, close_enough_n, ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    BackwardFlatInterpolation, BoundaryCondition, CubicInterpolation, DerivativeApprox,
    Extrapolator, Interpolation, LinearInterpolation,
};
use rustingale_math::optimization::{
    CostFunction, EndCriteria, LevenbergMarquardt, OptimizationMethod, PositiveConstraint, Problem,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, RwLock};

// ---------------------------------------------------------------------------
// Enums & Inputs
// ---------------------------------------------------------------------------

/// Local-volatility smile interpolation scheme along the log-strike dimension
/// (`QuantLib::AndreasenHugeVolatilityInterpl::InterpolationType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AndreasenHugeInterpolationType {
    /// Piecewise constant local volatility per strike bucket.
    PiecewiseConstant,
    /// Piecewise linear local volatility across strikes.
    Linear,
    /// Natural cubic spline across strikes.
    #[default]
    CubicSpline,
}

/// Option types calibrated at each step (`QuantLib::AndreasenHugeVolatilityInterpl::CalibrationType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum AndreasenHugeCalibrationType {
    /// Calibrate against European call prices.
    #[default]
    Call,
    /// Calibrate against European put prices.
    Put,
    /// Calibrate simultaneously against both call and put prices.
    CallPut,
}

/// Single European vanilla option market quote for Andreasen-Huge calibration.
#[derive(Clone)]
pub struct AndreasenHugeCalibrationOption {
    /// Option type (`Call` or `Put`).
    pub option_type: OptionType,
    /// Option strike.
    pub strike: Real,
    /// Option expiry date.
    pub expiry: Date,
    /// Implied volatility market quote.
    pub volatility: Arc<dyn Quote>,
}

impl std::fmt::Debug for AndreasenHugeCalibrationOption {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AndreasenHugeCalibrationOption")
            .field("option_type", &self.option_type)
            .field("strike", &self.strike)
            .field("expiry", &self.expiry)
            .finish_non_exhaustive()
    }
}

impl AndreasenHugeCalibrationOption {
    /// Creates an `AndreasenHugeCalibrationOption` with a scalar implied `volatility`.
    pub fn new(
        option_type: OptionType,
        strike: Real,
        expiry: Date,
        volatility: Volatility,
    ) -> Self {
        Self::with_quote(
            option_type,
            strike,
            expiry,
            Arc::new(SimpleQuote::new(volatility)),
        )
    }

    /// Creates an `AndreasenHugeCalibrationOption` backed by a [`Quote`].
    pub fn with_quote(
        option_type: OptionType,
        strike: Real,
        expiry: Date,
        volatility: Arc<dyn Quote>,
    ) -> Self {
        Self {
            option_type,
            strike,
            expiry,
            volatility,
        }
    }
}

/// Configuration options for [`AndreasenHugeVolatilityInterpl`].
#[derive(Clone)]
pub struct AndreasenHugeConfig {
    /// Local-volatility strike interpolation scheme (default `CubicSpline`).
    pub interpolation_type: AndreasenHugeInterpolationType,
    /// Option side(s) used in calibration (default `Call`).
    pub calibration_type: AndreasenHugeCalibrationType,
    /// Number of finite-difference grid points (default `500`).
    pub n_grid_points: Size,
    /// Optional explicit minimum strike of the FD grid.
    pub min_strike: Option<Real>,
    /// Optional explicit maximum strike of the FD grid.
    pub max_strike: Option<Real>,
    /// Optimization method (defaults to `LevenbergMarquardt`).
    pub optimization_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    /// Stopping criteria (defaults to `(500, 100, 1e-12, 1e-10, 1e-10)`).
    pub end_criteria: Option<EndCriteria>,
}

impl std::fmt::Debug for AndreasenHugeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AndreasenHugeConfig")
            .field("interpolation_type", &self.interpolation_type)
            .field("calibration_type", &self.calibration_type)
            .field("n_grid_points", &self.n_grid_points)
            .field("min_strike", &self.min_strike)
            .field("max_strike", &self.max_strike)
            .finish_non_exhaustive()
    }
}

impl Default for AndreasenHugeConfig {
    fn default() -> Self {
        Self {
            interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
            calibration_type: AndreasenHugeCalibrationType::Call,
            n_grid_points: 500,
            min_strike: None,
            max_strike: None,
            optimization_method: None,
            end_criteria: None,
        }
    }
}

// ---------------------------------------------------------------------------
// Internal Single-Step Cost Function
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct AndreasenHugeCostFunction {
    market_npvs: Vec<Real>,
    market_vegas: Vec<Real>,
    ln_market_strikes: Vec<Real>,
    previous_npvs: Vec<Real>,
    grid_points: Vec<Real>,
    dt: Time,
    interpolation_type: AndreasenHugeInterpolationType,
    dx_map: TripleBandOp1d,
    d2_cd_k2: TripleBandOp1d,
    neg_dxx_map: TripleBandOp1d,
}

impl AndreasenHugeCostFunction {
    fn new(
        market_npvs: Vec<Real>,
        market_vegas: Vec<Real>,
        ln_market_strikes: Vec<Real>,
        previous_npvs: Vec<Real>,
        mesher: &ConcentratingMesher1d,
        dt: Time,
        interpolation_type: AndreasenHugeInterpolationType,
    ) -> Self {
        let effective_interp = if ln_market_strikes.len() > 1 {
            interpolation_type
        } else {
            AndreasenHugeInterpolationType::PiecewiseConstant
        };
        let dx_map = TripleBandOp1d::first_derivative(mesher);
        let dxx_map = TripleBandOp1d::second_derivative(mesher);
        let d2_cd_k2 = dx_map.scale(-1.0).add(&dxx_map);
        let neg_dxx_map = dxx_map.scale(-1.0);
        Self {
            market_npvs,
            market_vegas,
            ln_market_strikes,
            previous_npvs,
            grid_points: mesher.locations.clone(),
            dt,
            interpolation_type: effective_interp,
            dx_map,
            d2_cd_k2,
            neg_dxx_map,
        }
    }

    fn build_sig_interpolation(&self, sig: &[Real]) -> Result<Interpolation> {
        let n = self.ln_market_strikes.len();
        match self.interpolation_type {
            AndreasenHugeInterpolationType::CubicSpline => Ok(CubicInterpolation::new(
                self.ln_market_strikes.clone(),
                sig.to_vec(),
                DerivativeApprox::Spline,
                false,
                BoundaryCondition::SecondDerivative,
                0.0,
                BoundaryCondition::SecondDerivative,
                0.0,
            )?
            .into_interpolation()),
            AndreasenHugeInterpolationType::Linear => Ok(LinearInterpolation::new(
                self.ln_market_strikes.clone(),
                sig.to_vec(),
            )?
            .into_interpolation()),
            AndreasenHugeInterpolationType::PiecewiseConstant => {
                let mut x = vec![0.0; n];
                for i in 0..(n - 1) {
                    x[i] = f64::midpoint(self.ln_market_strikes[i], self.ln_market_strikes[i + 1]);
                }
                x[n - 1] = self.ln_market_strikes[n - 1];
                Ok(BackwardFlatInterpolation::new(x, sig.to_vec())?.into_interpolation())
            }
        }
    }

    fn build_operator(&self, sig: &[Real]) -> Result<TripleBandOp1d> {
        let sig_interpl = self.build_sig_interpolation(sig)?;
        let min_k = self.ln_market_strikes[0];
        let max_k = self.ln_market_strikes[self.ln_market_strikes.len() - 1];

        let mut z = Vec::with_capacity(self.grid_points.len());
        for &ln_strike in &self.grid_points {
            let clamped = ln_strike.clamp(min_k, max_k);
            let vol = sig_interpl.value_with_extrapolation(clamped, true)?;
            z.push(0.5 * vol * vol);
        }

        let mut map_t = TripleBandOp1d::zeros(self.grid_points.len());
        let y = self.neg_dxx_map.mult(&z);
        map_t.axpy(&z, &self.dx_map, &y);
        Ok(map_t)
    }

    fn solve_for(&self, dt: Time, sig: &[Real], b: &[Real]) -> Result<Vec<Real>> {
        let map_t = self.build_operator(sig)?;
        map_t.solve_splitting(b, dt, 1.0)
    }

    fn apply(&self, sig: &[Real], c: &[Real]) -> Result<Vec<Real>> {
        let map_t = self.build_operator(sig)?;
        let applied = map_t.apply(c)?;
        Ok(applied.into_iter().map(|v| -v).collect())
    }

    fn d2_cd_k2(&self, c: &[Real]) -> Result<Vec<Real>> {
        self.d2_cd_k2.apply(c)
    }

    fn eval_values(&self, sig: &[Real]) -> Result<Vec<Real>> {
        let new_npvs = self.solve_for(self.dt, sig, &self.previous_npvs)?;
        let interpl = CubicInterpolation::new(
            self.grid_points.clone(),
            new_npvs,
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::SecondDerivative,
            0.0,
            BoundaryCondition::SecondDerivative,
            0.0,
        )?;
        let mut ret = Vec::with_capacity(self.ln_market_strikes.len());
        for (i, &k) in self.ln_market_strikes.iter().enumerate() {
            ret.push(interpl.value(k)? - self.market_npvs[i]);
        }
        Ok(ret)
    }

    fn vega_calibration_error(&self, sig: &[Real]) -> Result<Vec<Real>> {
        let vals = self.eval_values(sig)?;
        Ok(vals
            .into_iter()
            .zip(self.market_vegas.iter())
            .map(|(v, &vega)| v / vega)
            .collect())
    }

    fn initial_values(&self) -> Vec<Real> {
        vec![0.25; self.ln_market_strikes.len()]
    }
}

struct CombinedCostFunction {
    put_cost: Option<AndreasenHugeCostFunction>,
    call_cost: Option<AndreasenHugeCostFunction>,
}

impl CombinedCostFunction {
    fn initial_values(&self) -> Result<Array> {
        match (&self.put_cost, &self.call_cost) {
            (Some(p), Some(c)) => {
                let pv = p.initial_values();
                let cv = c.initial_values();
                Ok(Array::from_vec(
                    pv.iter()
                        .zip(cv.iter())
                        .map(|(&a, &b)| f64::midpoint(a, b))
                        .collect(),
                ))
            }
            (Some(p), None) => Ok(Array::from_vec(p.initial_values())),
            (None, Some(c)) => Ok(Array::from_vec(c.initial_values())),
            (None, None) => Err(QlError::InvalidOperation(
                "internal error: cost function not set".into(),
            )),
        }
    }
}

impl CostFunction for CombinedCostFunction {
    fn values(&self, sig: &Array) -> Result<Array> {
        let s = sig.as_slice();
        match (&self.put_cost, &self.call_cost) {
            (Some(p), Some(c)) => {
                let pv = p.eval_values(s)?;
                let cv = c.eval_values(s)?;
                let mut combined = Vec::with_capacity(pv.len() + cv.len());
                combined.extend_from_slice(&pv);
                combined.extend_from_slice(&cv);
                Ok(Array::from_vec(combined))
            }
            (Some(p), None) => Ok(Array::from_vec(p.eval_values(s)?)),
            (None, Some(c)) => Ok(Array::from_vec(c.eval_values(s)?)),
            (None, None) => Err(QlError::InvalidOperation(
                "internal error: cost function not set".into(),
            )),
        }
    }
}

// ---------------------------------------------------------------------------
// AndreasenHugeVolatilityInterpl
// ---------------------------------------------------------------------------

#[derive(Clone)]
struct SingleStepCalibrationResult {
    put_npvs: Vec<Real>,
    call_npvs: Vec<Real>,
    sigmas: Vec<Real>,
    cost_function: AndreasenHugeCostFunction,
}

type SliceCacheEntry = (Real, Vec<Real>, Interpolation);

struct CalibratedState {
    expiry_times: Vec<Time>,
    grid_points: Vec<Real>,
    results: Vec<SingleStepCalibrationResult>,
    min_error: Real,
    max_error: Real,
    avg_error: Real,
    price_cache: BTreeMap<u64, SliceCacheEntry>,
    local_vol_cache: BTreeMap<u64, SliceCacheEntry>,
}

#[derive(Clone, Copy)]
struct StrikeOrd(Real);

impl PartialEq for StrikeOrd {
    fn eq(&self, other: &Self) -> bool {
        self.0.to_bits() == other.0.to_bits()
    }
}
impl Eq for StrikeOrd {}
impl PartialOrd for StrikeOrd {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for StrikeOrd {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        self.0.total_cmp(&other.0)
    }
}

/// Arbitrage-free local and implied volatility interpolation of a sparse option grid
/// (`QuantLib::AndreasenHugeVolatilityInterpl`).
///
/// Reference: Andreasen J., Huge B. (2010), *Volatility Interpolation*,
/// <https://ssrn.com/abstract=1694972>.
pub struct AndreasenHugeVolatilityInterpl {
    calibration_set: Vec<AndreasenHugeCalibrationOption>,
    spot: Arc<dyn Quote>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    interpolation_type: AndreasenHugeInterpolationType,
    calibration_type: AndreasenHugeCalibrationType,
    n_grid_points: Size,
    min_strike_override: Option<Real>,
    max_strike_override: Option<Real>,
    optimization_method: Arc<Mutex<dyn OptimizationMethod>>,
    end_criteria: EndCriteria,
    strikes: Vec<Real>,
    expiries: Vec<Date>,
    calibration_matrix: Vec<Vec<Option<Size>>>,
    state: RwLock<Option<CalibratedState>>,
}

impl std::fmt::Debug for AndreasenHugeVolatilityInterpl {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AndreasenHugeVolatilityInterpl")
            .field("interpolation_type", &self.interpolation_type)
            .field("calibration_type", &self.calibration_type)
            .field("n_grid_points", &self.n_grid_points)
            .field("expiries", &self.expiries)
            .finish_non_exhaustive()
    }
}

impl AndreasenHugeVolatilityInterpl {
    /// Creates an `AndreasenHugeVolatilityInterpl` with default [`AndreasenHugeConfig`].
    pub fn new(
        calibration_set: Vec<AndreasenHugeCalibrationOption>,
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        Self::with_config(
            calibration_set,
            spot,
            r_ts,
            q_ts,
            AndreasenHugeConfig::default(),
        )
    }

    /// Creates an `AndreasenHugeVolatilityInterpl` with explicit [`AndreasenHugeConfig`].
    pub fn with_config(
        calibration_set: Vec<AndreasenHugeCalibrationOption>,
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        config: AndreasenHugeConfig,
    ) -> Result<Self> {
        ql_require!(
            config.n_grid_points > 2 && !calibration_set.is_empty(),
            "undefined grid or calibration set"
        );

        let mut strike_set = BTreeSet::new();
        let mut expiry_set = BTreeSet::new();
        for opt in &calibration_set {
            ql_require!(
                opt.option_type == OptionType::Call || opt.option_type == OptionType::Put,
                "plain vanilla Call/Put option required"
            );
            strike_set.insert(StrikeOrd(opt.strike));
            expiry_set.insert(opt.expiry);
        }

        let strikes: Vec<Real> = strike_set.into_iter().map(|s| s.0).collect();
        let expiries: Vec<Date> = expiry_set.into_iter().collect();

        let mut calibration_matrix = vec![vec![None; strikes.len()]; expiries.len()];
        for (i, opt) in calibration_set.iter().enumerate() {
            let l = expiries
                .binary_search(&opt.expiry)
                .map_err(|_| QlError::InvalidOperation("expiry not found in set".into()))?;
            let k = strikes
                .iter()
                .position(|&s| close_enough_n(s, opt.strike, 42))
                .ok_or_else(|| QlError::InvalidOperation("strike not found in set".into()))?;
            calibration_matrix[l][k] = Some(i);
        }

        let optimization_method = config.optimization_method.unwrap_or_else(|| {
            Arc::new(Mutex::new(LevenbergMarquardt::new(
                1.0e-8, 1.0e-8, 1.0e-8, false,
            )))
        });
        let end_criteria = match config.end_criteria {
            Some(ec) => ec,
            None => EndCriteria::with_all(500, 100, 1.0e-12, 1.0e-10, 1.0e-10)?,
        };

        Ok(Self {
            calibration_set,
            spot,
            r_ts,
            q_ts,
            interpolation_type: config.interpolation_type,
            calibration_type: config.calibration_type,
            n_grid_points: config.n_grid_points,
            min_strike_override: config.min_strike,
            max_strike_override: config.max_strike,
            optimization_method,
            end_criteria,
            strikes,
            expiries,
            calibration_matrix,
            state: RwLock::new(None),
        })
    }

    /// Maximum expiry date of the calibration set.
    pub fn max_date(&self) -> Date {
        self.expiries[self.expiries.len() - 1]
    }

    /// Minimum strike of the finite-difference grid.
    pub fn min_strike(&self) -> Real {
        self.min_strike_override
            .unwrap_or_else(|| (1.0 / 8.0) * self.strikes[0])
    }

    /// Maximum strike of the finite-difference grid.
    pub fn max_strike(&self) -> Real {
        self.max_strike_override
            .unwrap_or_else(|| 8.0 * self.strikes[self.strikes.len() - 1])
    }

    /// Forward underlying price at time `t`.
    pub fn fwd(&self, t: Time) -> Result<Real> {
        Ok(self.spot.value()? * self.q_ts.discount_time(t, true)?
            / self.r_ts.discount_time(t, true)?)
    }

    /// Risk-free yield curve.
    pub fn risk_free_rate(&self) -> &Arc<dyn YieldTermStructure> {
        &self.r_ts
    }

    /// Dividend yield curve.
    pub fn dividend_yield(&self) -> &Arc<dyn YieldTermStructure> {
        &self.q_ts
    }

    /// Returns `(min_error, max_error, avg_error)` in implied volatility units.
    pub fn calibration_error(&self) -> Result<(Real, Real, Real)> {
        self.ensure_calibrated()?;
        let guard = self
            .state
            .read()
            .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
        let st = guard.as_ref().ok_or_else(|| {
            QlError::InvalidOperation("calibration state missing after calibration".into())
        })?;
        Ok((st.min_error, st.max_error, st.avg_error))
    }

    /// Returns the calibrated European option price at `(t, strike)`.
    pub fn option_price(&self, t: Time, strike: Real, option_type: OptionType) -> Result<Real> {
        self.ensure_calibrated()?;
        let t_key = t.to_bits();
        let df = self.r_ts.discount_time(t, true)?;

        {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
            let st = guard
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
            if let Some(entry) = st.price_cache.get(&t_key) {
                return self.eval_cached_price(entry, &st.grid_points, strike, option_type, df);
            }
        }

        let (fwd, prices, interp) = {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
            let st = guard
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
            let opt_side = match self.calibration_type {
                AndreasenHugeCalibrationType::Put => OptionType::Put,
                AndreasenHugeCalibrationType::Call | AndreasenHugeCalibrationType::CallPut => {
                    OptionType::Call
                }
            };
            let prices = Self::get_price_slice(st, t, opt_side)?;
            let n = st.grid_points.len();
            let interp = CubicInterpolation::new(
                st.grid_points[1..(n - 1)].to_vec(),
                prices[1..(n - 1)].to_vec(),
                DerivativeApprox::Spline,
                false,
                BoundaryCondition::SecondDerivative,
                0.0,
                BoundaryCondition::SecondDerivative,
                0.0,
            )?
            .into_interpolation();
            let fwd = self.spot.value()? * self.q_ts.discount_time(t, true)? / df;
            (fwd, prices, interp)
        };

        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
        let st = guard
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
        st.price_cache.insert(t_key, (fwd, prices, interp));
        let entry = st
            .price_cache
            .get(&t_key)
            .ok_or_else(|| QlError::InvalidOperation("inserted cache entry missing".into()))?;
        self.eval_cached_price(entry, &st.grid_points, strike, option_type, df)
    }

    /// Returns the calibrated local volatility at `(t, strike)`.
    pub fn local_vol(&self, t: Time, strike: Real) -> Result<Volatility> {
        self.ensure_calibrated()?;
        let t_key = t.to_bits();

        {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
            let st = guard
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
            if let Some(entry) = st.local_vol_cache.get(&t_key) {
                return Self::eval_cached_value(entry, &st.grid_points, strike);
            }
        }

        let (fwd, local_vol, interp) = {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
            let st = guard
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
            let n = st.grid_points.len();
            let local_vol = match self.calibration_type {
                AndreasenHugeCalibrationType::CallPut => {
                    let put_lv = Self::get_local_vol_slice(st, t, OptionType::Put)?;
                    let call_lv = Self::get_local_vol_slice(st, t, OptionType::Call)?;
                    (0..n)
                        .map(|i| {
                            if st.grid_points[i] > 0.0 {
                                call_lv[i]
                            } else {
                                put_lv[i]
                            }
                        })
                        .collect()
                }
                AndreasenHugeCalibrationType::Put => {
                    Self::get_local_vol_slice(st, t, OptionType::Put)?
                }
                AndreasenHugeCalibrationType::Call => {
                    Self::get_local_vol_slice(st, t, OptionType::Call)?
                }
            };
            let interp = LinearInterpolation::new(
                st.grid_points[1..(n - 1)].to_vec(),
                local_vol[1..(n - 1)].to_vec(),
            )?
            .into_interpolation();
            let fwd = self.fwd(t)?;
            (fwd, local_vol, interp)
        };

        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
        let st = guard
            .as_mut()
            .ok_or_else(|| QlError::InvalidOperation("calibration state missing".into()))?;
        st.local_vol_cache.insert(t_key, (fwd, local_vol, interp));
        let entry = st
            .local_vol_cache
            .get(&t_key)
            .ok_or_else(|| QlError::InvalidOperation("inserted cache entry missing".into()))?;
        Self::eval_cached_value(entry, &st.grid_points, strike)
    }

    fn eval_cached_value(
        entry: &SliceCacheEntry,
        grid_points: &[Real],
        strike: Real,
    ) -> Result<Real> {
        let fwd = entry.0;
        let k = (strike / fwd).ln();
        let s = k.clamp(grid_points[1], grid_points[grid_points.len() - 2]);
        entry.2.value(s)
    }

    fn eval_cached_price(
        &self,
        entry: &SliceCacheEntry,
        grid_points: &[Real],
        strike: Real,
        option_type: OptionType,
        df: DiscountFactor,
    ) -> Result<Real> {
        let fwd = entry.0;
        let mut price = Self::eval_cached_value(entry, grid_points, strike)?;
        if option_type == OptionType::Put
            && (self.calibration_type == AndreasenHugeCalibrationType::Call
                || self.calibration_type == AndreasenHugeCalibrationType::CallPut)
        {
            price = price + strike / fwd - 1.0;
        } else if option_type == OptionType::Call
            && self.calibration_type == AndreasenHugeCalibrationType::Put
        {
            price += 1.0 - strike / fwd;
        }
        Ok(price * df * fwd)
    }

    fn get_exercise_time_idx(expiry_times: &[Time], t: Time) -> Size {
        let upper = expiry_times.partition_point(|&ti| ti <= t);
        upper.min(expiry_times.len() - 1)
    }

    fn get_price_slice(
        st: &CalibratedState,
        t: Time,
        option_type: OptionType,
    ) -> Result<Vec<Real>> {
        let iu = Self::get_exercise_time_idx(&st.expiry_times, t);
        let dt = if iu == 0 {
            t
        } else {
            t - st.expiry_times[iu - 1]
        };
        let res = &st.results[iu];
        let prev = if option_type == OptionType::Call {
            &res.call_npvs
        } else {
            &res.put_npvs
        };
        res.cost_function.solve_for(dt, &res.sigmas, prev)
    }

    fn get_local_vol_slice(
        st: &CalibratedState,
        t: Time,
        option_type: OptionType,
    ) -> Result<Vec<Real>> {
        let iu = Self::get_exercise_time_idx(&st.expiry_times, t);
        let res = &st.results[iu];
        let prev = if option_type == OptionType::Call {
            &res.call_npvs
        } else {
            &res.put_npvs
        };
        let dt = if iu == 0 {
            t
        } else {
            t - st.expiry_times[iu - 1]
        };
        let cf = &res.cost_function;
        let sig = &res.sigmas;

        let c_at_j = cf.solve_for(dt, sig, prev)?;
        let applied = cf.apply(sig, &c_at_j)?;
        let d_c_dt = cf.solve_for(dt, sig, &applied)?;
        let d2_c_dk2 = cf.d2_cd_k2(&c_at_j)?;

        let n = c_at_j.len();
        let mut local_vol = vec![0.0; n];
        for i in 0..n {
            local_vol[i] = (2.0 * d_c_dt[i] / d2_c_dk2[i]).sqrt();
        }
        for lv in local_vol.iter_mut().take(n - 1).skip(1) {
            if !lv.is_finite() || *lv < 0.0 {
                *lv = 0.25;
            }
        }
        Ok(local_vol)
    }

    fn build_cost_function(
        &self,
        i_expiry: Size,
        expiry_time: Time,
        dt: Time,
        option_type: OptionType,
        previous_npvs: &[Real],
        mesher: &ConcentratingMesher1d,
    ) -> Result<Option<AndreasenHugeCostFunction>> {
        let skip = match self.calibration_type {
            AndreasenHugeCalibrationType::Call => option_type == OptionType::Put,
            AndreasenHugeCalibrationType::Put => option_type == OptionType::Call,
            AndreasenHugeCalibrationType::CallPut => false,
        };
        if skip {
            return Ok(None);
        }

        let discount = self.r_ts.discount_time(expiry_time, true)?;
        let fwd = self.spot.value()? * self.q_ts.discount_time(expiry_time, true)? / discount;

        let n_options = self.calibration_matrix[i_expiry]
            .iter()
            .filter(|x| x.is_some())
            .count();

        let mut ln_market_strikes = Vec::with_capacity(n_options);
        let mut market_npvs = Vec::with_capacity(n_options);
        let mut market_vegas = Vec::with_capacity(n_options);

        for (j, maybe_idx) in self.calibration_matrix[i_expiry].iter().enumerate() {
            if let Some(idx) = *maybe_idx {
                let vol = self.calibration_set[idx].volatility.value()?;
                let std_dev = vol * expiry_time.sqrt();
                let k = self.strikes[j];
                let npv = black_formula(option_type, k, fwd, std_dev, discount, 0.0)?;
                let vega =
                    black_formula_vol_derivative(k, fwd, std_dev, expiry_time, discount, 0.0)?;
                market_npvs.push(npv / (discount * fwd));
                market_vegas.push(vega / (discount * fwd));
                ln_market_strikes.push((k / fwd).ln());
            }
        }

        Ok(Some(AndreasenHugeCostFunction::new(
            market_npvs,
            market_vegas,
            ln_market_strikes,
            previous_npvs.to_vec(),
            mesher,
            dt,
            self.interpolation_type,
        )))
    }

    fn calibrate_step(
        &self,
        i: Size,
        time_step: (Time, Time),
        mesher: &ConcentratingMesher1d,
        grid_in_fwd: &[Real],
        npvs: &mut (Vec<Real>, Vec<Real>),
    ) -> Result<(SingleStepCalibrationResult, Vec<Real>)> {
        let (expiry_time, dt) = time_step;
        let (npv_puts, npv_calls) = npvs;
        let put_cost =
            self.build_cost_function(i, expiry_time, dt, OptionType::Put, npv_puts, mesher)?;
        let call_cost =
            self.build_cost_function(i, expiry_time, dt, OptionType::Call, npv_calls, mesher)?;

        let combined = CombinedCostFunction {
            put_cost: put_cost.clone(),
            call_cost: call_cost.clone(),
        };
        let init_vals = combined.initial_values()?;
        let positive = PositiveConstraint;
        let mut problem = Problem::new(&combined, &positive, init_vals);

        {
            let mut opt_guard = self.optimization_method.lock().map_err(|_| {
                QlError::InvalidOperation("optimization method mutex poisoned".into())
            })?;
            opt_guard.minimize(&mut problem, &self.end_criteria)?;
        }

        let sig = problem.current_value().as_slice().to_vec();
        let primary_cost = match self.calibration_type {
            AndreasenHugeCalibrationType::Call => call_cost
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("missing call cost function".into()))?,
            AndreasenHugeCalibrationType::Put | AndreasenHugeCalibrationType::CallPut => put_cost
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("missing put cost function".into()))?,
        }
        .clone();

        let step_result = SingleStepCalibrationResult {
            put_npvs: npv_puts.clone(),
            call_npvs: npv_calls.clone(),
            sigmas: sig.clone(),
            cost_function: primary_cost,
        };

        let vega_diffs: Vec<Real> = match self.calibration_type {
            AndreasenHugeCalibrationType::CallPut => {
                let p_cf = put_cost
                    .as_ref()
                    .ok_or_else(|| QlError::InvalidOperation("missing put cost function".into()))?;
                let c_cf = call_cost.as_ref().ok_or_else(|| {
                    QlError::InvalidOperation("missing call cost function".into())
                })?;
                let p_errs = p_cf.vega_calibration_error(&sig)?;
                let c_errs = c_cf.vega_calibration_error(&sig)?;
                let fwd = self.fwd(expiry_time)?;
                (0..sig.len())
                    .map(|j| {
                        if fwd > grid_in_fwd[j] {
                            p_errs[j].abs()
                        } else {
                            c_errs[j].abs()
                        }
                    })
                    .collect()
            }
            AndreasenHugeCalibrationType::Put => put_cost
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("missing put cost function".into()))?
                .vega_calibration_error(&sig)?
                .into_iter()
                .map(Real::abs)
                .collect(),
            AndreasenHugeCalibrationType::Call => call_cost
                .as_ref()
                .ok_or_else(|| QlError::InvalidOperation("missing call cost function".into()))?
                .vega_calibration_error(&sig)?
                .into_iter()
                .map(Real::abs)
                .collect(),
        };

        if let Some(p_cf) = &put_cost {
            *npv_puts = p_cf.solve_for(dt, &sig, npv_puts)?;
        }
        if let Some(c_cf) = &call_cost {
            *npv_calls = c_cf.solve_for(dt, &sig, npv_calls)?;
        }
        Ok((step_result, vega_diffs))
    }

    fn ensure_calibrated(&self) -> Result<()> {
        {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
            if guard.is_some() {
                return Ok(());
            }
        }

        ql_require!(
            self.max_strike() > self.min_strike(),
            "max strike must be greater than min strike"
        );

        let dc = self.r_ts.day_counter();
        let ref_date = self.r_ts.reference_date();
        let mut expiry_times = Vec::with_capacity(self.expiries.len());
        let mut dts = Vec::with_capacity(self.expiries.len());
        for (i, &exp_date) in self.expiries.iter().enumerate() {
            let t = dc.year_fraction(ref_date, exp_date);
            let dt = if i == 0 { t } else { t - expiry_times[i - 1] };
            expiry_times.push(t);
            dts.push(dt);
        }

        let spot_val = self.spot.value()?;
        let mesher = ConcentratingMesher1d::new(
            (self.min_strike() / spot_val).ln(),
            (self.max_strike() / spot_val).ln(),
            self.n_grid_points,
            Some((0.0, 0.025)),
            false,
        )?;
        let grid_points = mesher.locations.clone();
        let grid_in_fwd: Vec<Real> = grid_points.iter().map(|&g| g.exp() * spot_val).collect();

        let mut npv_puts = Vec::with_capacity(self.n_grid_points);
        let mut npv_calls = Vec::with_capacity(self.n_grid_points);
        for &g in &grid_points {
            let strike: Real = g.exp();
            npv_puts.push((strike - 1.0).max(0.0));
            npv_calls.push((1.0 - strike).max(0.0));
        }

        let mut results = Vec::with_capacity(self.expiries.len());
        let mut avg_error = 0.0;
        let mut min_error = Real::MAX;
        let mut max_error = 0.0_f64;

        let mut npvs = (npv_puts, npv_calls);

        for i in 0..self.expiries.len() {
            let (step_result, vega_diffs) = self.calibrate_step(
                i,
                (expiry_times[i], dts[i]),
                &mesher,
                &grid_in_fwd,
                &mut npvs,
            )?;
            results.push(step_result);
            for d in vega_diffs {
                avg_error += d;
                min_error = min_error.min(d);
                max_error = max_error.max(d);
            }
        }

        avg_error /= self.calibration_set.len() as Real;

        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("state rwlock poisoned".into()))?;
        *guard = Some(CalibratedState {
            expiry_times,
            grid_points,
            results,
            min_error,
            max_error,
            avg_error,
            price_cache: BTreeMap::new(),
            local_vol_cache: BTreeMap::new(),
        });
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Adapters: AndreasenHugeVolatilityAdapter & AndreasenHugeLocalVolAdapter
// ---------------------------------------------------------------------------

/// Adapts [`AndreasenHugeVolatilityInterpl`] as a [`BlackVarianceTermStructure`]
/// (`QuantLib::AndreasenHugeVolatilityAdapter`).
#[derive(Debug, Clone)]
pub struct AndreasenHugeVolatilityAdapter {
    vol_interpl: Arc<AndreasenHugeVolatilityInterpl>,
    eps: Real,
    extrapolate: bool,
}

impl AndreasenHugeVolatilityAdapter {
    /// Creates an `AndreasenHugeVolatilityAdapter` with implied-vol solver tolerance `eps`
    /// (QuantLib default: `1e-6`).
    pub const fn new(vol_interpl: Arc<AndreasenHugeVolatilityInterpl>, eps: Real) -> Self {
        Self {
            vol_interpl,
            eps,
            extrapolate: false,
        }
    }
}

impl Extrapolator for AndreasenHugeVolatilityAdapter {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for AndreasenHugeVolatilityAdapter {
    fn day_counter(&self) -> &DayCounter {
        self.vol_interpl.risk_free_rate().day_counter()
    }

    fn reference_date(&self) -> Date {
        self.vol_interpl.risk_free_rate().reference_date()
    }

    fn max_date(&self) -> Date {
        self.vol_interpl.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.vol_interpl.risk_free_rate().calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.vol_interpl.risk_free_rate().settlement_days()
    }
}

impl VolatilityTermStructure for AndreasenHugeVolatilityAdapter {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        self.vol_interpl.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.vol_interpl.max_strike()
    }
}

impl BlackVolTermStructure for AndreasenHugeVolatilityAdapter {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        let fwd = self.vol_interpl.fwd(t)?;
        let option_type = if fwd > strike {
            OptionType::Put
        } else {
            OptionType::Call
        };
        let npv = self.vol_interpl.option_price(t, strike, option_type)?;
        let df = self.vol_interpl.risk_free_rate().discount_time(t, true)?;
        let std_dev = black_formula_implied_std_dev_li_rs(
            option_type,
            strike,
            fwd,
            npv,
            df,
            0.0,
            None,
            1.0,
            self.eps,
            1000,
        )?;
        Ok(std_dev * std_dev)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        black_variance_vol_impl(self, t, strike)
    }

    fn atm_level(&self, t: Time) -> Option<Real> {
        self.vol_interpl.fwd(t).ok()
    }
}

impl BlackVarianceTermStructure for AndreasenHugeVolatilityAdapter {}

/// Adapts [`AndreasenHugeVolatilityInterpl`] as a [`LocalVolTermStructure`]
/// (`QuantLib::AndreasenHugeLocalVolAdapter`).
#[derive(Debug, Clone)]
pub struct AndreasenHugeLocalVolAdapter {
    local_vol: Arc<AndreasenHugeVolatilityInterpl>,
    extrapolate: bool,
}

impl AndreasenHugeLocalVolAdapter {
    /// Creates an `AndreasenHugeLocalVolAdapter`.
    pub const fn new(local_vol: Arc<AndreasenHugeVolatilityInterpl>) -> Self {
        Self {
            local_vol,
            extrapolate: false,
        }
    }
}

impl Extrapolator for AndreasenHugeLocalVolAdapter {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for AndreasenHugeLocalVolAdapter {
    fn day_counter(&self) -> &DayCounter {
        self.local_vol.risk_free_rate().day_counter()
    }

    fn reference_date(&self) -> Date {
        self.local_vol.risk_free_rate().reference_date()
    }

    fn max_date(&self) -> Date {
        self.local_vol.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.local_vol.risk_free_rate().calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.local_vol.risk_free_rate().settlement_days()
    }
}

impl VolatilityTermStructure for AndreasenHugeLocalVolAdapter {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        0.0
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl LocalVolTermStructure for AndreasenHugeLocalVolAdapter {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let clamped = strike
            .max(self.local_vol.min_strike())
            .min(self.local_vol.max_strike());
        self.local_vol.local_vol(t, clamped)
    }
}
