//! XABR (SABR / ZABR) swaption volatility cubes matching
//! `ql/termstructures/volatility/swaption/sabrswaptionvolatilitycube.hpp` and
//! `ql/termstructures/volatility/swaption/zabrswaptionvolatilitycube.hpp`.

use crate::black_formula::black_formula_std_dev_derivative;
use crate::termstructure::TermStructure;
use crate::volatility::smile_section::SmileSection;
use crate::volatility::smiles::{SabrSmileSection, ZabrSmileEvaluation, ZabrSmileSection};
use crate::volatility::swaption::cube::{
    SwaptionAtmStrikeProvider, SwaptionVolatilityCube, SwaptionVolatilityCubeData,
};
use crate::volatility::swaption::structure::{
    SwaptionVolatilityDiscrete, SwaptionVolatilityStructure,
};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    Natural, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, QlError, Quote, Rate, Real, Result, Size,
    Spread, Time, Volatility, close, ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::interpolations::{
    BackwardflatLinear, Bilinear, Extrapolator, FlatExtrapolator2D, Interpolation2D, Interpolator,
    Interpolator2D, Linear, SabrInterpolation, XabrSpecs, ZabrShortMaturityLognormal, ZabrSpecs,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::optimization::{
    CostFunction, EndCriteria, EndCriteriaType, LevenbergMarquardt, NoConstraint,
    OptimizationMethod, Problem, ProjectedCostFunction,
};
use rustingale_math::randomnumbers::HaltonRsg;
use rustingale_math::solvers1d::Brent;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};
use std::marker::PhantomData;
use std::sync::{Arc, Mutex, RwLock};

const SWAPTION_VOL_CUBE_VEGA_WEIGHTED_TOL: Real = 15.0e-4;
const SWAPTION_VOL_CUBE_TOL: Real = 100.0e-4;

/// Calibration result returned by [`XabrCubeModel::calibrate_smile`].
#[derive(Debug, Clone)]
pub struct XabrCalibrationResult {
    /// Calibrated model parameters (length `M::N_PARAMS`).
    pub params: Vec<Real>,
    /// Root-mean-square calibration error.
    pub rms_error: Real,
    /// Maximum absolute calibration error.
    pub max_error: Real,
    /// Normalized strike weights used in calibration.
    pub weights: Vec<Real>,
    /// Optimization termination criterion.
    pub end_criteria: EndCriteriaType,
}

/// Model customization trait for [`XabrSwaptionVolatilityCube`]
/// (`QuantLib::XabrModelTraits`).
pub trait XabrCubeModel: Send + Sync + 'static {
    /// Concrete smile section produced by this model.
    type Section: SmileSection + Clone + 'static;

    /// Number of model parameters (`4` for SABR, `5` for ZABR).
    const N_PARAMS: Size;

    /// Calibrates the smile model against `(strikes, vols)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib XabrModelTraits::createInterpolation"
    )]
    fn calibrate_smile(
        strikes: &[Rate],
        vols: &[Volatility],
        expiry_time: Time,
        forward: Rate,
        guess: &[Real],
        is_fixed: &[bool],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<XabrCalibrationResult>;

    /// Constructs a concrete [`Self::Section`] for the given parameters.
    fn create_smile_section(
        option_time: Time,
        forward: Rate,
        params: &[Real],
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<Self::Section>;
}

/// Classic Hagan (2002) 4-parameter SABR model specification for [`XabrSwaptionVolatilityCube`]
/// (`QuantLib::SwaptionVolCubeSabrModel`).
#[derive(Debug, Clone, Copy, Default)]
pub struct SabrCubeModel;

impl XabrCubeModel for SabrCubeModel {
    type Section = SabrSmileSection;
    const N_PARAMS: Size = 4;

    fn calibrate_smile(
        strikes: &[Rate],
        vols: &[Volatility],
        expiry_time: Time,
        forward: Rate,
        guess: &[Real],
        is_fixed: &[bool],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<XabrCalibrationResult> {
        ql_require!(
            guess.len() >= Self::N_PARAMS,
            "SABR model requires {} parameters, but {} provided",
            Self::N_PARAMS,
            guess.len()
        );
        ql_require!(
            is_fixed.len() >= Self::N_PARAMS,
            "SABR model requires {} fixed flags, but {} provided",
            Self::N_PARAMS,
            is_fixed.len()
        );
        let mut interp = SabrInterpolation::new(
            strikes.to_vec(),
            vols.to_vec(),
            expiry_time,
            forward,
            Some(guess[0]),
            Some(guess[1]),
            Some(guess[2]),
            Some(guess[3]),
            is_fixed[0],
            is_fixed[1],
            is_fixed[2],
            is_fixed[3],
            vega_weighted,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
            shift,
            volatility_type,
        )?;
        interp.update()?;
        Ok(XabrCalibrationResult {
            params: vec![interp.alpha(), interp.beta(), interp.nu(), interp.rho()],
            rms_error: interp.rms_error().unwrap_or(0.0),
            max_error: interp.max_error().unwrap_or(0.0),
            weights: interp.interpolation_weights().to_vec(),
            end_criteria: interp.end_criteria(),
        })
    }

    fn create_smile_section(
        option_time: Time,
        forward: Rate,
        params: &[Real],
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<Self::Section> {
        SabrSmileSection::from_time(option_time, forward, params, shift, volatility_type)
    }
}

/// 5-parameter ZABR model specification for [`XabrSwaptionVolatilityCube`]
/// (`QuantLib::SwaptionVolCubeZabrModel<Kernel>`).
#[derive(Debug, Clone, Copy, Default)]
pub struct ZabrCubeModel<E: ZabrSmileEvaluation = ZabrShortMaturityLognormal> {
    _marker: PhantomData<E>,
}

impl<E: ZabrSmileEvaluation + 'static> XabrCubeModel for ZabrCubeModel<E> {
    type Section = ZabrSmileSection<E>;
    const N_PARAMS: Size = 5;

    fn calibrate_smile(
        strikes: &[Rate],
        vols: &[Volatility],
        expiry_time: Time,
        forward: Rate,
        guess: &[Real],
        is_fixed: &[bool],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        error_accept: Real,
        use_max_error: bool,
        max_guesses: Size,
        _shift: Real,
        _volatility_type: VolatilityType,
    ) -> Result<XabrCalibrationResult> {
        ql_require!(
            guess.len() >= Self::N_PARAMS,
            "ZABR model requires {} parameters, but {} provided",
            Self::N_PARAMS,
            guess.len()
        );
        ql_require!(
            is_fixed.len() >= Self::N_PARAMS,
            "ZABR model requires {} fixed flags, but {} provided",
            Self::N_PARAMS,
            is_fixed.len()
        );
        ql_require!(
            strikes.len() == vols.len() && !strikes.is_empty(),
            "invalid ZABR calibration grid"
        );
        ql_require!(
            expiry_time > 0.0,
            "expiry time must be positive: {expiry_time} not allowed"
        );

        let specs = ZabrSpecs::<E>::default();
        let mut opt_guess: Vec<Option<Real>> =
            guess[..Self::N_PARAMS].iter().map(|&v| Some(v)).collect();
        let mut fixed_flags = is_fixed[..Self::N_PARAMS].to_vec();
        let mut resolved = Vec::with_capacity(Self::N_PARAMS);
        specs.default_values(
            &mut opt_guess,
            &mut resolved,
            &mut fixed_flags,
            forward,
            expiry_time,
            &[],
        );

        let weights = zabr_calibration_weights(strikes, vols, expiry_time, forward, vega_weighted)?;

        if fixed_flags.iter().all(|&f| f) {
            let (rms_error, max_error) =
                zabr_eval_errors::<E>(strikes, vols, &weights, expiry_time, forward, &resolved)?;
            return Ok(XabrCalibrationResult {
                params: resolved,
                rms_error,
                max_error,
                weights,
                end_criteria: EndCriteriaType::None,
            });
        }

        zabr_multi_start_calibrate::<E>(
            strikes,
            vols,
            &weights,
            expiry_time,
            forward,
            &resolved,
            &fixed_flags,
            end_criteria,
            opt_method,
            error_accept,
            use_max_error,
            max_guesses,
        )
    }

    fn create_smile_section(
        option_time: Time,
        forward: Rate,
        params: &[Real],
        shift: Real,
        _volatility_type: VolatilityType,
    ) -> Result<Self::Section> {
        ql_require!(
            close(shift, 0.0),
            "ZABR model does not support shifted volatilities; shift = {shift} was provided"
        );
        ZabrSmileSection::<E>::from_time(option_time, forward, params, &[], 5)
    }
}

/// Optional calibration and interpolation settings for [`XabrSwaptionVolatilityCube`].
#[derive(Clone)]
pub struct XabrCubeConfig {
    /// Optimization termination criteria.
    pub end_criteria: Option<EndCriteria>,
    /// Maximum allowed calibration error before failing (`None` uses QuantLib defaults).
    pub max_error_tolerance: Option<Real>,
    /// Optimization method (defaults to `LevenbergMarquardt`).
    pub opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    /// Error acceptance threshold for early multi-start termination (`None` uses `max_error_tolerance / 5`).
    pub error_accept: Option<Real>,
    /// Whether `max_error_tolerance` checks max absolute error instead of RMS error.
    pub use_max_error: bool,
    /// Maximum multi-start Halton guesses per section.
    pub max_guesses: Size,
    /// Whether parameter layers `0..=4` use backward-flat/linear interpolation along option time.
    pub backward_flat: bool,
    /// Minimum shifted strike `strike + shift >= cutoff_strike` included in calibration.
    pub cutoff_strike: Real,
    /// Whether to calibrate in a single pass with optional exact ATM alpha anchoring.
    pub single_pass_calibration: bool,
}

impl std::fmt::Debug for XabrCubeConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XabrCubeConfig")
            .field("end_criteria", &self.end_criteria)
            .field("max_error_tolerance", &self.max_error_tolerance)
            .field("error_accept", &self.error_accept)
            .field("use_max_error", &self.use_max_error)
            .field("max_guesses", &self.max_guesses)
            .field("backward_flat", &self.backward_flat)
            .field("cutoff_strike", &self.cutoff_strike)
            .field("single_pass_calibration", &self.single_pass_calibration)
            .finish_non_exhaustive()
    }
}

impl Default for XabrCubeConfig {
    fn default() -> Self {
        Self {
            end_criteria: None,
            max_error_tolerance: None,
            opt_method: None,
            error_accept: None,
            use_max_error: false,
            max_guesses: 50,
            backward_flat: false,
            cutoff_strike: 0.0001,
            single_pass_calibration: false,
        }
    }
}

impl XabrCubeConfig {
    /// Sets the optimization end criteria.
    #[must_use]
    pub fn with_end_criteria(mut self, end_criteria: EndCriteria) -> Self {
        self.end_criteria = Some(end_criteria);
        self
    }

    /// Sets the maximum allowed calibration error tolerance.
    #[must_use]
    pub fn with_max_error_tolerance(mut self, tol: Real) -> Self {
        self.max_error_tolerance = Some(tol);
        self
    }

    /// Sets the optimization method.
    #[must_use]
    pub fn with_opt_method(mut self, opt_method: Arc<Mutex<dyn OptimizationMethod>>) -> Self {
        self.opt_method = Some(opt_method);
        self
    }

    /// Sets the error acceptance threshold for multi-start calibration.
    #[must_use]
    pub fn with_error_accept(mut self, error_accept: Real) -> Self {
        self.error_accept = Some(error_accept);
        self
    }

    /// Sets whether max absolute error is used instead of RMS error.
    #[must_use]
    pub const fn with_use_max_error(mut self, use_max_error: bool) -> Self {
        self.use_max_error = use_max_error;
        self
    }

    /// Sets the maximum number of multi-start guesses.
    #[must_use]
    pub const fn with_max_guesses(mut self, max_guesses: Size) -> Self {
        self.max_guesses = max_guesses;
        self
    }

    /// Sets whether parameter layers use backward-flat/linear 2-D interpolation.
    #[must_use]
    pub const fn with_backward_flat(mut self, backward_flat: bool) -> Self {
        self.backward_flat = backward_flat;
        self
    }

    /// Sets the shifted-strike cutoff threshold for calibration.
    #[must_use]
    pub const fn with_cutoff_strike(mut self, cutoff_strike: Real) -> Self {
        self.cutoff_strike = cutoff_strike;
        self
    }

    /// Sets whether single-pass calibration is enabled.
    #[must_use]
    pub const fn with_single_pass_calibration(mut self, single_pass_calibration: bool) -> Self {
        self.single_pass_calibration = single_pass_calibration;
        self
    }
}

#[derive(Debug, Clone)]
struct ParameterCube {
    option_times: Vec<Time>,
    swap_lengths: Vec<Time>,
    option_dates: Vec<Date>,
    swap_tenors: Vec<Period>,
    n_layers: Size,
    points: Vec<Matrix>,
    backward_flat: bool,
    interpolators: Vec<Interpolation2D>,
}

impl ParameterCube {
    fn new(
        option_dates: Vec<Date>,
        swap_tenors: Vec<Period>,
        option_times: Vec<Time>,
        swap_lengths: Vec<Time>,
        n_layers: Size,
        backward_flat: bool,
    ) -> Result<Self> {
        ql_require!(
            option_times.len() > 1,
            "Cube::new(...): option_times.len() < 2"
        );
        ql_require!(
            swap_lengths.len() > 1,
            "Cube::new(...): swap_lengths.len() < 2"
        );
        ql_require!(
            option_times.len() == option_dates.len(),
            "Cube::new(...): option_times/option_dates mismatch"
        );
        ql_require!(
            swap_tenors.len() == swap_lengths.len(),
            "Cube::new(...): swap_tenors/swap_lengths mismatch"
        );

        let points = vec![Matrix::zeros(option_times.len(), swap_lengths.len()); n_layers];
        let mut cube = Self {
            option_times,
            swap_lengths,
            option_dates,
            swap_tenors,
            n_layers,
            points,
            backward_flat,
            interpolators: Vec::with_capacity(n_layers),
        };
        cube.update_interpolators()?;
        Ok(cube)
    }

    fn set_element(&mut self, layer: Size, row: Size, col: Size, value: Real) -> Result<()> {
        ql_require!(
            layer < self.n_layers,
            "Cube::set_element: incompatible layer ({layer} >= {})",
            self.n_layers
        );
        ql_require!(
            row < self.option_times.len(),
            "Cube::set_element: incompatible row ({row} >= {})",
            self.option_times.len()
        );
        ql_require!(
            col < self.swap_lengths.len(),
            "Cube::set_element: incompatible column ({col} >= {})",
            self.swap_lengths.len()
        );
        self.points[layer][(row, col)] = value;
        Ok(())
    }

    fn set_layer(&mut self, layer: Size, matrix: Matrix) -> Result<()> {
        ql_require!(
            layer < self.n_layers,
            "Cube::set_layer: incompatible layer ({layer} >= {})",
            self.n_layers
        );
        ql_require!(
            matrix.rows() == self.option_times.len(),
            "Cube::set_layer: incompatible row count ({} vs {})",
            matrix.rows(),
            self.option_times.len()
        );
        ql_require!(
            matrix.columns() == self.swap_lengths.len(),
            "Cube::set_layer: incompatible column count ({} vs {})",
            matrix.columns(),
            self.swap_lengths.len()
        );
        self.points[layer] = matrix;
        Ok(())
    }

    fn set_point(
        &mut self,
        option_date: Date,
        swap_tenor: Period,
        option_time: Time,
        swap_length: Time,
        point: &[Real],
    ) -> Result<()> {
        ql_require!(
            point.len() == self.n_layers,
            "Cube::set_point: incompatible point dimension ({} vs {})",
            point.len(),
            self.n_layers
        );

        let (opt_idx, expand_opt) = match self
            .option_times
            .binary_search_by(|a| a.total_cmp(&option_time))
        {
            Ok(idx) => (idx, false),
            Err(idx) => (idx, true),
        };
        let (swap_idx, expand_swap) = match self
            .swap_lengths
            .binary_search_by(|a| a.total_cmp(&swap_length))
        {
            Ok(idx) => (idx, false),
            Err(idx) => (idx, true),
        };

        if expand_opt || expand_swap {
            self.expand_layers(opt_idx, expand_opt, swap_idx, expand_swap)?;
        }

        for (k, &val) in point.iter().enumerate() {
            self.points[k][(opt_idx, swap_idx)] = val;
        }
        self.option_times[opt_idx] = option_time;
        self.swap_lengths[swap_idx] = swap_length;
        self.option_dates[opt_idx] = option_date;
        self.swap_tenors[swap_idx] = swap_tenor;
        Ok(())
    }

    fn expand_layers(
        &mut self,
        opt_idx: Size,
        expand_opt: bool,
        swap_idx: Size,
        expand_swap: bool,
    ) -> Result<()> {
        ql_require!(
            opt_idx <= self.option_times.len(),
            "Cube::expand_layers: incompatible option index"
        );
        ql_require!(
            swap_idx <= self.swap_lengths.len(),
            "Cube::expand_layers: incompatible swap index"
        );

        if expand_opt {
            self.option_times.insert(opt_idx, 0.0);
            self.option_dates.insert(opt_idx, Date::min_date());
        }
        if expand_swap {
            self.swap_lengths.insert(swap_idx, 0.0);
            self.swap_tenors.insert(swap_idx, Period::default());
        }

        let new_rows = self.option_times.len();
        let new_cols = self.swap_lengths.len();
        let mut new_points = vec![Matrix::zeros(new_rows, new_cols); self.n_layers];

        for k in 0..self.n_layers {
            for u in 0..self.points[k].rows() {
                let row = if expand_opt && u >= opt_idx { u + 1 } else { u };
                for v in 0..self.points[k].columns() {
                    let col = if expand_swap && v >= swap_idx {
                        v + 1
                    } else {
                        v
                    };
                    new_points[k][(row, col)] = self.points[k][(u, v)];
                }
            }
        }
        self.points = new_points;
        Ok(())
    }

    fn update_interpolators(&mut self) -> Result<()> {
        self.interpolators.clear();
        for k in 0..self.n_layers {
            let z = self.points[k].transpose();
            let base = if k <= 4 && self.backward_flat {
                BackwardflatLinear.interpolate(
                    self.option_times.clone(),
                    self.swap_lengths.clone(),
                    z,
                )?
            } else {
                Bilinear.interpolate(self.option_times.clone(), self.swap_lengths.clone(), z)?
            };
            let mut extrap = FlatExtrapolator2D::new(base)?.into_interpolation2d();
            extrap.enable_extrapolation();
            self.interpolators.push(extrap);
        }
        Ok(())
    }

    fn evaluate(&self, option_time: Time, swap_length: Time) -> Result<Vec<Real>> {
        let mut result = Vec::with_capacity(self.n_layers);
        for interp in &self.interpolators {
            result.push(interp.value_with_extrapolation(option_time, swap_length, true)?);
        }
        Ok(result)
    }

    fn browse(&self) -> Matrix {
        let n_opt = self.option_times.len();
        let n_swap = self.swap_lengths.len();
        let mut result = Matrix::zeros(n_swap * n_opt, self.n_layers + 2);
        for i in 0..n_swap {
            for j in 0..n_opt {
                let row = i * n_opt + j;
                result[(row, 0)] = self.swap_lengths[i];
                result[(row, 1)] = self.option_times[j];
                for k in 0..self.n_layers {
                    result[(row, 2 + k)] = self.points[k][(j, i)];
                }
            }
        }
        result
    }
}

#[derive(Debug, Clone)]
struct XabrCubeCalculated {
    market_vol_cube: ParameterCube,
    vol_cube_atm_calibrated: ParameterCube,
    sparse_parameters: ParameterCube,
    dense_parameters: ParameterCube,
}

#[derive(Debug, Clone)]
struct XabrCubeState {
    quote_snapshot: Option<Vec<u64>>,
    guess_snapshot: Vec<u64>,
    parameters_guess: ParameterCube,
    calculated: Option<XabrCubeCalculated>,
}

/// Generic XABR swaption volatility cube ("fit-early, interpolate-later")
/// (`QuantLib::XabrSwaptionVolatilityCube<Model>`).
#[derive(Clone)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "mirrors QuantLib C++ configuration flags"
)]
pub struct XabrSwaptionVolatilityCube<M: XabrCubeModel> {
    cube: SwaptionVolatilityCubeData,
    parameters_guess_quotes: Vec<Vec<Arc<dyn Quote>>>,
    is_parameter_fixed: Vec<bool>,
    is_atm_calibrated: bool,
    single_pass_calibration: bool,
    end_criteria: Option<EndCriteria>,
    max_error_tolerance: Real,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
    backward_flat: bool,
    cutoff_strike: Real,
    volatility_type: VolatilityType,
    state: Arc<RwLock<XabrCubeState>>,
    _marker: PhantomData<M>,
}

/// Classic Hagan (2002) SABR swaption volatility cube (`QuantLib::SabrSwaptionVolatilityCube`).
pub type SabrSwaptionVolatilityCube = XabrSwaptionVolatilityCube<SabrCubeModel>;

/// Default ZABR swaption volatility cube using [`ZabrShortMaturityLognormal`]
/// (`QuantLib::ZabrSwaptionVolatilityCube`).
pub type ZabrSwaptionVolatilityCube =
    XabrSwaptionVolatilityCube<ZabrCubeModel<ZabrShortMaturityLognormal>>;

impl<M: XabrCubeModel> std::fmt::Debug for XabrSwaptionVolatilityCube<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("XabrSwaptionVolatilityCube")
            .field("reference_date", &self.cube.atm_vol.reference_date())
            .field("option_dates", &self.cube.discrete.option_dates)
            .field("swap_tenors", &self.cube.discrete.swap_tenors)
            .field("is_atm_calibrated", &self.is_atm_calibrated)
            .field("single_pass_calibration", &self.single_pass_calibration)
            .field("volatility_type", &self.volatility_type)
            .finish_non_exhaustive()
    }
}

impl<M: XabrCubeModel> XabrSwaptionVolatilityCube<M> {
    /// Creates an `XabrSwaptionVolatilityCube` with default [`XabrCubeConfig`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        atm_vol: Arc<dyn SwaptionVolatilityStructure>,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        strike_spreads: &[Spread],
        vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
        atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
        vega_weighted_smile_fit: bool,
        parameters_guess: Vec<Vec<Arc<dyn Quote>>>,
        is_parameter_fixed: Vec<bool>,
        is_atm_calibrated: bool,
    ) -> Result<Self> {
        Self::with_config(
            atm_vol,
            option_tenors,
            swap_tenors,
            strike_spreads,
            vol_spreads,
            atm_provider,
            vega_weighted_smile_fit,
            parameters_guess,
            is_parameter_fixed,
            is_atm_calibrated,
            XabrCubeConfig::default(),
        )
    }

    /// Creates an `XabrSwaptionVolatilityCube` with explicit [`XabrCubeConfig`].
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_config(
        atm_vol: Arc<dyn SwaptionVolatilityStructure>,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        strike_spreads: &[Spread],
        vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
        atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
        vega_weighted_smile_fit: bool,
        parameters_guess: Vec<Vec<Arc<dyn Quote>>>,
        is_parameter_fixed: Vec<bool>,
        is_atm_calibrated: bool,
        config: XabrCubeConfig,
    ) -> Result<Self> {
        let cube = SwaptionVolatilityCubeData::new(
            atm_vol,
            option_tenors,
            swap_tenors,
            strike_spreads,
            vol_spreads,
            atm_provider,
            vega_weighted_smile_fit,
            1,
        )?;

        let n_sections = cube.discrete.option_times.len() * cube.discrete.swap_lengths.len();
        ql_require!(
            parameters_guess.len() == n_sections,
            "mismatch between number of sections ({n_sections}) and parameters_guess rows ({})",
            parameters_guess.len()
        );
        for (i, row) in parameters_guess.iter().enumerate() {
            ql_require!(
                row.len() >= M::N_PARAMS,
                "parameters_guess row {i} has {} entries, expected at least {}",
                row.len(),
                M::N_PARAMS
            );
        }
        ql_require!(
            is_parameter_fixed.len() == M::N_PARAMS,
            "is_parameter_fixed length ({}) must equal {}",
            is_parameter_fixed.len(),
            M::N_PARAMS
        );

        let max_error_tolerance =
            config
                .max_error_tolerance
                .unwrap_or(if vega_weighted_smile_fit {
                    SWAPTION_VOL_CUBE_VEGA_WEIGHTED_TOL
                } else {
                    SWAPTION_VOL_CUBE_TOL
                });
        let error_accept = config.error_accept.unwrap_or(max_error_tolerance / 5.0);
        let volatility_type = cube.atm_vol.volatility_type();

        let (guess_snapshot, param_guess_cube) =
            Self::build_parameter_guess(&cube, &parameters_guess, config.backward_flat)?;

        let state = XabrCubeState {
            quote_snapshot: None,
            guess_snapshot,
            parameters_guess: param_guess_cube,
            calculated: None,
        };

        Ok(Self {
            cube,
            parameters_guess_quotes: parameters_guess,
            is_parameter_fixed,
            is_atm_calibrated,
            single_pass_calibration: config.single_pass_calibration,
            end_criteria: config.end_criteria,
            max_error_tolerance,
            opt_method: config.opt_method,
            error_accept,
            use_max_error: config.use_max_error,
            max_guesses: config.max_guesses,
            backward_flat: config.backward_flat,
            cutoff_strike: config.cutoff_strike,
            volatility_type,
            state: Arc::new(RwLock::new(state)),
            _marker: PhantomData,
        })
    }

    fn build_parameter_guess(
        cube: &SwaptionVolatilityCubeData,
        quotes: &[Vec<Arc<dyn Quote>>],
        backward_flat: bool,
    ) -> Result<(Vec<u64>, ParameterCube)> {
        let n_opt = cube.discrete.option_times.len();
        let n_swap = cube.discrete.swap_lengths.len();
        let mut param_cube = ParameterCube::new(
            cube.discrete.option_dates.clone(),
            cube.discrete.swap_tenors.clone(),
            cube.discrete.option_times.clone(),
            cube.discrete.swap_lengths.clone(),
            M::N_PARAMS,
            backward_flat,
        )?;
        let mut snap = Vec::with_capacity(M::N_PARAMS * n_opt * n_swap);
        for j in 0..n_opt {
            for k in 0..n_swap {
                for (i, q) in quotes[j * n_swap + k].iter().enumerate().take(M::N_PARAMS) {
                    let val = q.value()?;
                    param_cube.set_element(i, j, k, val)?;
                }
            }
        }
        for i in 0..M::N_PARAMS {
            for j in 0..n_opt {
                for row in quotes.iter().skip(j * n_swap).take(n_swap) {
                    snap.push(row[i].value()?.to_bits());
                }
            }
        }
        param_cube.update_interpolators()?;
        Ok((snap, param_cube))
    }

    fn current_snapshots(&self) -> Result<(Vec<u64>, Vec<u64>)> {
        let n_opt = self.cube.discrete.option_dates.len();
        let n_swap = self.cube.discrete.swap_tenors.len();
        let mut quote_snap = Vec::with_capacity(
            n_opt * n_swap * (self.cube.strike_spreads.len() + 1)
                + self.parameters_guess_quotes.len() * M::N_PARAMS,
        );
        for j in 0..n_opt {
            for k in 0..n_swap {
                let d = self.cube.discrete.option_dates[j];
                let t = self.cube.discrete.swap_tenors[k];
                let fwd = self.cube.atm_provider.atm_strike(d, t)?;
                let atm_v = self.cube.atm_vol.volatility(d, t, fwd, true)?;
                quote_snap.push(fwd.to_bits());
                quote_snap.push(atm_v.to_bits());
                for q in &self.cube.vol_spreads[j * n_swap + k] {
                    quote_snap.push(q.value()?.to_bits());
                }
            }
        }
        let mut guess_snap = Vec::with_capacity(M::N_PARAMS * n_opt * n_swap);
        for i in 0..M::N_PARAMS {
            for j in 0..n_opt {
                for row in self
                    .parameters_guess_quotes
                    .iter()
                    .skip(j * n_swap)
                    .take(n_swap)
                {
                    let v = row[i].value()?;
                    guess_snap.push(v.to_bits());
                    quote_snap.push(v.to_bits());
                }
            }
        }
        Ok((quote_snap, guess_snap))
    }

    fn ensure_calculated<T>(
        &self,
        f: impl FnOnce(&XabrCubeState, &XabrCubeCalculated) -> Result<T>,
    ) -> Result<T> {
        let (quote_snap, guess_snap) = self.current_snapshots()?;
        {
            let guard = self
                .state
                .read()
                .map_err(|_| QlError::InvalidOperation("xabr cube state rwlock poisoned".into()))?;
            if guard.quote_snapshot.as_ref() == Some(&quote_snap)
                && let Some(calc) = guard.calculated.as_ref()
            {
                return f(&guard, calc);
            }
        }

        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("xabr cube state rwlock poisoned".into()))?;
        if guard.quote_snapshot.as_ref() == Some(&quote_snap)
            && let Some(calc) = guard.calculated.as_ref()
        {
            return f(&guard, calc);
        }

        if guard.guess_snapshot != guess_snap {
            let (new_guess_snap, new_guess_cube) = Self::build_parameter_guess(
                &self.cube,
                &self.parameters_guess_quotes,
                self.backward_flat,
            )?;
            guard.guess_snapshot = new_guess_snap;
            guard.parameters_guess = new_guess_cube;
        }

        let calc = self.perform_calculations(&guard.parameters_guess)?;
        guard.quote_snapshot = Some(quote_snap);
        guard.calculated = Some(calc);

        let calc_ref = guard
            .calculated
            .as_ref()
            .ok_or_else(|| QlError::InvalidOperation("missing calculated state".into()))?;
        f(&guard, calc_ref)
    }

    fn perform_calculations(&self, parameters_guess: &ParameterCube) -> Result<XabrCubeCalculated> {
        let n_opt = self.cube.discrete.option_times.len();
        let n_swap = self.cube.discrete.swap_lengths.len();
        let n_strikes = self.cube.strike_spreads.len();

        let mut market_vol_cube = ParameterCube::new(
            self.cube.discrete.option_dates.clone(),
            self.cube.discrete.swap_tenors.clone(),
            self.cube.discrete.option_times.clone(),
            self.cube.discrete.swap_lengths.clone(),
            n_strikes,
            false,
        )?;

        for j in 0..n_opt {
            for k in 0..n_swap {
                let opt_date = self.cube.discrete.option_dates[j];
                let swap_tenor = self.cube.discrete.swap_tenors[k];
                let atm_forward = self.cube.atm_provider.atm_strike(opt_date, swap_tenor)?;
                let atm_vol =
                    self.cube
                        .atm_vol
                        .volatility(opt_date, swap_tenor, atm_forward, true)?;
                for (i, q) in self.cube.vol_spreads[j * n_swap + k]
                    .iter()
                    .enumerate()
                    .take(n_strikes)
                {
                    let vol = atm_vol + q.value()?;
                    market_vol_cube.set_element(i, j, k, vol)?;
                }
            }
        }
        market_vol_cube.update_interpolators()?;

        let mut vol_cube_atm_calibrated = market_vol_cube.clone();
        let sparse_parameters;
        let dense_parameters;

        if self.single_pass_calibration {
            self.fill_volatility_cube(&market_vol_cube, None, &mut vol_cube_atm_calibrated, true)?;
            let mut calibrated = self.calibrate_cube(&vol_cube_atm_calibrated, parameters_guess)?;
            calibrated.update_interpolators()?;
            sparse_parameters = calibrated.clone();
            dense_parameters = calibrated;
        } else {
            let mut sparse = self.calibrate_cube(&market_vol_cube, parameters_guess)?;
            sparse.update_interpolators()?;
            if self.is_atm_calibrated {
                self.fill_volatility_cube(
                    &market_vol_cube,
                    Some(&sparse),
                    &mut vol_cube_atm_calibrated,
                    false,
                )?;
                let mut dense = self.calibrate_cube(&vol_cube_atm_calibrated, parameters_guess)?;
                dense.update_interpolators()?;
                dense_parameters = dense;
            } else {
                dense_parameters = sparse.clone();
            }
            sparse_parameters = sparse;
        }

        Ok(XabrCubeCalculated {
            market_vol_cube,
            vol_cube_atm_calibrated,
            sparse_parameters,
            dense_parameters,
        })
    }

    fn calibrated_atm_alpha(
        &self,
        option_time: Time,
        forward: Rate,
        atm_vol: Volatility,
        mut parameters: Vec<Real>,
        shift: Real,
    ) -> Result<Real> {
        let mut solver = Brent::new();
        solver.set_lower_bound(QL_EPSILON);
        let guess = parameters[0];
        let step = (0.1 * guess).max(1.0e-6);
        let vol_type = self.volatility_type;
        let mut last_err: Option<QlError> = None;

        let solved = solver.solve_with_step(
            |alpha| {
                parameters[0] = alpha;
                match M::create_smile_section(option_time, forward, &parameters, shift, vol_type)
                    .and_then(|s| s.volatility(forward))
                {
                    Ok(v) => v - atm_vol,
                    Err(e) => {
                        last_err = Some(e);
                        0.0
                    }
                }
            },
            1.0e-12,
            guess,
            step,
        );
        if let Some(err) = last_err {
            return Err(err);
        }
        solved
    }

    #[expect(clippy::too_many_arguments, reason = "internal smile error helper")]
    fn smile_errors(
        &self,
        option_time: Time,
        forward: Rate,
        parameters: &[Real],
        shift: Real,
        strikes: &[Real],
        volatilities: &[Real],
        weights: &[Real],
    ) -> Result<(Real, Real)> {
        let smile = M::create_smile_section(
            option_time,
            forward,
            parameters,
            shift,
            self.volatility_type,
        )?;
        let mut squared_error = 0.0;
        let mut max_error = QL_MIN_REAL;
        for i in 0..strikes.len() {
            let error = smile.volatility(strikes[i])? - volatilities[i];
            squared_error += error * error * weights[i];
            max_error = max_error.max(error.abs());
        }
        let n = strikes.len();
        let denom = if n == 1 { 1.0 } else { (n - 1) as Real };
        Ok((((n as Real) * squared_error / denom).sqrt(), max_error))
    }

    fn calibrate_section_point(
        &self,
        option_date: Date,
        swap_tenor: Period,
        option_time: Time,
        swap_length: Time,
        market_vols_at_point: &[Real],
        parameters_guess: &ParameterCube,
    ) -> Result<Vec<Real>> {
        let atm_forward = self.cube.atm_provider.atm_strike(option_date, swap_tenor)?;
        let shift_tmp = self
            .cube
            .atm_vol
            .shift_time_length(option_time, swap_length, true)?;

        let n_strikes = self.cube.strike_spreads.len();
        let mut strikes = Vec::with_capacity(n_strikes);
        let mut volatilities = Vec::with_capacity(n_strikes);
        for i in 0..n_strikes {
            let strike = atm_forward + self.cube.strike_spreads[i];
            if strike + shift_tmp >= self.cutoff_strike {
                strikes.push(strike);
                volatilities.push(market_vols_at_point[i]);
            }
        }

        let guess = parameters_guess.evaluate(option_time, swap_length)?;
        let res = M::calibrate_smile(
            &strikes,
            &volatilities,
            option_time,
            atm_forward,
            &guess,
            &self.is_parameter_fixed,
            self.cube.vega_weighted_smile_fit,
            self.end_criteria,
            self.opt_method.clone(),
            self.error_accept,
            self.use_max_error,
            self.max_guesses,
            shift_tmp,
            self.volatility_type,
        )?;

        let calibration_rms_error = res.rms_error;
        let calibration_max_error = res.max_error;
        let mut params = res.params;
        let mut rms_error = res.rms_error;
        let mut max_error = res.max_error;

        if self.single_pass_calibration && self.is_atm_calibrated {
            let atm_vol =
                self.cube
                    .atm_vol
                    .volatility(option_date, swap_tenor, atm_forward, true)?;
            params[0] = self.calibrated_atm_alpha(
                option_time,
                atm_forward,
                atm_vol,
                params.clone(),
                shift_tmp,
            )?;
            (rms_error, max_error) = self.smile_errors(
                option_time,
                atm_forward,
                &params,
                shift_tmp,
                &strikes,
                &volatilities,
                &res.weights,
            )?;
        }

        ql_require!(
            res.end_criteria != EndCriteriaType::MaxIterations,
            "global swaptions calibration failed: MaxIterations reached: option maturity = {option_date}, swap tenor = {swap_tenor}, rms error = {calibration_rms_error}, max error = {calibration_max_error}"
        );
        let err_val = if self.use_max_error {
            calibration_max_error
        } else {
            calibration_rms_error
        };
        ql_require!(
            err_val < self.max_error_tolerance,
            "global swaptions calibration failed: error tolerance exceeded ({err_val} >= {}): option maturity = {option_date}, swap tenor = {swap_tenor}",
            self.max_error_tolerance
        );

        let mut row = Vec::with_capacity(M::N_PARAMS + 4);
        row.extend_from_slice(&params);
        row.push(atm_forward);
        row.push(rms_error);
        row.push(max_error);
        row.push(end_criteria_to_real(res.end_criteria));
        Ok(row)
    }

    fn calibrate_cube(
        &self,
        market_vol_cube: &ParameterCube,
        parameters_guess: &ParameterCube,
    ) -> Result<ParameterCube> {
        let option_times = &market_vol_cube.option_times;
        let swap_lengths = &market_vol_cube.swap_lengths;
        let option_dates = &market_vol_cube.option_dates;
        let swap_tenors = &market_vol_cube.swap_tenors;
        let n_opt = option_times.len();
        let n_swap = swap_lengths.len();
        let n_layers = M::N_PARAMS + 4;
        let mut layers = vec![Matrix::zeros(n_opt, n_swap); n_layers];

        for j in 0..n_opt {
            for k in 0..n_swap {
                let mkt_vols: Vec<Real> =
                    market_vol_cube.points.iter().map(|m| m[(j, k)]).collect();
                let point = self.calibrate_section_point(
                    option_dates[j],
                    swap_tenors[k],
                    option_times[j],
                    swap_lengths[k],
                    &mkt_vols,
                    parameters_guess,
                )?;
                for l in 0..n_layers {
                    layers[l][(j, k)] = point[l];
                }
            }
        }

        let mut cube = ParameterCube::new(
            option_dates.clone(),
            swap_tenors.clone(),
            option_times.clone(),
            swap_lengths.clone(),
            n_layers,
            self.backward_flat,
        )?;
        for (l, mat) in layers.into_iter().enumerate() {
            cube.set_layer(l, mat)?;
        }
        Ok(cube)
    }

    fn calibrate_section(
        &self,
        market_vol_cube: &ParameterCube,
        parameters_cube: &mut ParameterCube,
        parameters_guess: &ParameterCube,
        swap_tenor: Period,
    ) -> Result<()> {
        let k = market_vol_cube
            .swap_tenors
            .iter()
            .position(|&t| t == swap_tenor)
            .ok_or_else(|| {
                QlError::InvalidArgument(format!("swap tenor ({swap_tenor}) not found"))
            })?;

        for j in 0..market_vol_cube.option_times.len() {
            let mkt_vols: Vec<Real> = market_vol_cube.points.iter().map(|m| m[(j, k)]).collect();
            let point = self.calibrate_section_point(
                market_vol_cube.option_dates[j],
                market_vol_cube.swap_tenors[k],
                market_vol_cube.option_times[j],
                market_vol_cube.swap_lengths[k],
                &mkt_vols,
                parameters_guess,
            )?;
            parameters_cube.set_point(
                market_vol_cube.option_dates[j],
                market_vol_cube.swap_tenors[k],
                market_vol_cube.option_times[j],
                market_vol_cube.swap_lengths[k],
                &point,
            )?;
            parameters_cube.update_interpolators()?;
        }
        Ok(())
    }

    fn create_sparse_smiles(
        &self,
        sparse_parameters: &ParameterCube,
    ) -> Result<Vec<Vec<M::Section>>> {
        let mut smiles = Vec::with_capacity(sparse_parameters.option_times.len());
        for &opt_time in &sparse_parameters.option_times {
            let mut row = Vec::with_capacity(sparse_parameters.swap_lengths.len());
            for &swap_len in &sparse_parameters.swap_lengths {
                row.push(self.smile_section_from_cube(opt_time, swap_len, sparse_parameters)?);
            }
            smiles.push(row);
        }
        Ok(smiles)
    }

    fn fill_volatility_cube(
        &self,
        market_vol_cube: &ParameterCube,
        sparse_parameters: Option<&ParameterCube>,
        vol_cube_atm_calibrated: &mut ParameterCube,
        market_spreads: bool,
    ) -> Result<()> {
        let atm_discrete = self.cube.atm_vol.as_discrete().ok_or_else(|| {
            QlError::InvalidArgument(
                "is_atm_calibrated requires an ATM volatility structure implementing SwaptionVolatilityDiscrete (e.g. SwaptionVolatilityMatrix)".into(),
            )
        })?;

        let mut atm_option_times = atm_discrete.option_times().to_vec();
        let option_times = vol_cube_atm_calibrated.option_times.clone();
        atm_option_times.extend_from_slice(&option_times);
        atm_option_times.sort_by(f64::total_cmp);
        atm_option_times.dedup();

        let mut atm_swap_lengths = atm_discrete.swap_lengths().to_vec();
        let swap_lengths = vol_cube_atm_calibrated.swap_lengths.clone();
        atm_swap_lengths.extend_from_slice(&swap_lengths);
        atm_swap_lengths.sort_by(f64::total_cmp);
        atm_swap_lengths.dedup();

        let mut atm_option_dates = atm_discrete.option_dates().to_vec();
        atm_option_dates.extend_from_slice(&vol_cube_atm_calibrated.option_dates);
        atm_option_dates.sort();
        atm_option_dates.dedup();

        let mut atm_swap_tenors = atm_discrete.swap_tenors().to_vec();
        atm_swap_tenors.extend_from_slice(&vol_cube_atm_calibrated.swap_tenors);
        atm_swap_tenors.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
        atm_swap_tenors.dedup();

        let sparse_smiles = if market_spreads {
            None
        } else {
            let sp = sparse_parameters.ok_or_else(|| {
                QlError::InvalidOperation(
                    "missing sparse parameters for spread interpolation".into(),
                )
            })?;
            Some((sp, self.create_sparse_smiles(sp)?))
        };

        for j in 0..atm_option_times.len() {
            for k in 0..atm_swap_lengths.len() {
                let expand_opt = option_times
                    .binary_search_by(|a| a.total_cmp(&atm_option_times[j]))
                    .is_err();
                let expand_swap = swap_lengths
                    .binary_search_by(|a| a.total_cmp(&atm_swap_lengths[k]))
                    .is_err();
                if expand_opt || expand_swap {
                    let atm_forward = self
                        .cube
                        .atm_provider
                        .atm_strike(atm_option_dates[j], atm_swap_tenors[k])?;
                    let atm_vol = self.cube.atm_vol.volatility(
                        atm_option_dates[j],
                        atm_swap_tenors[k],
                        atm_forward,
                        true,
                    )?;
                    let spread_vols = self.spread_vol_interpolation(
                        atm_option_dates[j],
                        atm_swap_tenors[k],
                        market_vol_cube,
                        sparse_smiles.as_ref(),
                        market_spreads,
                    )?;
                    let vol_atm_calibrated: Vec<Real> =
                        spread_vols.iter().map(|&s| atm_vol + s).collect();
                    vol_cube_atm_calibrated.set_point(
                        atm_option_dates[j],
                        atm_swap_tenors[k],
                        atm_option_times[j],
                        atm_swap_lengths[k],
                        &vol_atm_calibrated,
                    )?;
                }
            }
        }
        vol_cube_atm_calibrated.update_interpolators()?;
        Ok(())
    }

    fn spread_vol_interpolation(
        &self,
        atm_option_date: Date,
        atm_swap_tenor: Period,
        market_vol_cube: &ParameterCube,
        sparse_smiles: Option<&(&ParameterCube, Vec<Vec<M::Section>>)>,
        market_spreads: bool,
    ) -> Result<Vec<Real>> {
        let atm_option_time = self.time_from_reference(atm_option_date);
        let atm_time_length = self.swap_length(atm_swap_tenor)?;

        let source_cube = if market_spreads {
            market_vol_cube
        } else {
            sparse_smiles
                .ok_or_else(|| QlError::InvalidOperation("missing sparse smiles".into()))?
                .0
        };
        let nodes = Self::spread_interpolation_nodes(
            atm_option_time,
            atm_time_length,
            source_cube,
            sparse_smiles.map(|(_, s)| s.as_slice()),
            market_spreads,
        )?;

        let atm_forward = self
            .cube
            .atm_provider
            .atm_strike(atm_option_date, atm_swap_tenor)?;
        let shift = self
            .cube
            .atm_vol
            .shift_time_length(atm_option_time, atm_time_length, true)?;

        let corners = self.corner_atm_data(&nodes, market_spreads)?;

        let n_strikes = self.cube.strike_spreads.len();
        let n_swap = self.cube.discrete.swap_lengths.len();
        let mut result = Vec::with_capacity(n_strikes);

        for &strike_spread in &self.cube.strike_spreads {
            let strike = (atm_forward + strike_spread).max(self.cutoff_strike - shift);
            let moneyness = (atm_forward + shift) / (strike + shift);

            let mut spread_vols = Matrix::zeros(2, 2);
            for i in 0..2 {
                for j in 0..2 {
                    let corner_strike = if self.volatility_type == VolatilityType::Normal {
                        corners.forwards[i][j] + strike - atm_forward
                    } else {
                        (corners.forwards[i][j] + corners.shifts[i][j]) / moneyness
                            - corners.shifts[i][j]
                    };
                    spread_vols[(i, j)] = self.corner_spread_vol(
                        nodes.opt_prev + i,
                        nodes.swap_prev + j,
                        n_swap,
                        corner_strike,
                        corners.forwards[i][j],
                        corners.vols[i][j],
                        sparse_smiles.map(|(_, s)| s.as_slice()),
                        market_spreads,
                    )?;
                }
            }

            let mut local_interpolator = ParameterCube::new(
                nodes.option_dates.clone(),
                nodes.swap_tenors.clone(),
                nodes.option_times.clone(),
                nodes.swap_lengths.clone(),
                1,
                false,
            )?;
            local_interpolator.set_layer(0, spread_vols)?;
            local_interpolator.update_interpolators()?;
            result.push(local_interpolator.evaluate(atm_option_time, atm_time_length)?[0]);
        }
        Ok(result)
    }

    fn spread_interpolation_nodes(
        atm_option_time: Time,
        atm_time_length: Time,
        source_cube: &ParameterCube,
        smiles_grid: Option<&[Vec<M::Section>]>,
        market_spreads: bool,
    ) -> Result<SpreadInterpolationNodes> {
        let option_times = &source_cube.option_times;
        let swap_lengths = &source_cube.swap_lengths;
        let opt_prev = option_times
            .partition_point(|&t| t < atm_option_time)
            .saturating_sub(1);
        let swap_prev = swap_lengths
            .partition_point(|&l| l < atm_time_length)
            .saturating_sub(1);

        if market_spreads {
            ql_require!(
                opt_prev + 1 < option_times.len(),
                "cannot interpolate market spreads at option time {atm_option_time}"
            );
            ql_require!(
                swap_prev + 1 < swap_lengths.len(),
                "cannot interpolate market spreads at swap length {atm_time_length}"
            );
        } else if let Some(grid) = smiles_grid {
            ql_require!(
                opt_prev + 1 < grid.len(),
                "optionTimesPreviousIndex+1 >= sparseSmiles_.size()"
            );
            ql_require!(
                swap_prev + 1 < grid[0].len(),
                "swapLengthsPreviousIndex+1 >= sparseSmiles_[0].size()"
            );
        }

        Ok(SpreadInterpolationNodes {
            opt_prev,
            swap_prev,
            option_times: vec![option_times[opt_prev], option_times[opt_prev + 1]],
            option_dates: vec![
                source_cube.option_dates[opt_prev],
                source_cube.option_dates[opt_prev + 1],
            ],
            swap_lengths: vec![swap_lengths[swap_prev], swap_lengths[swap_prev + 1]],
            swap_tenors: vec![
                source_cube.swap_tenors[swap_prev],
                source_cube.swap_tenors[swap_prev + 1],
            ],
        })
    }

    fn corner_atm_data(
        &self,
        nodes: &SpreadInterpolationNodes,
        market_spreads: bool,
    ) -> Result<CornerAtmData> {
        let mut forwards = [[0.0; 2]; 2];
        let mut shifts = [[0.0; 2]; 2];
        let mut vols = [[0.0; 2]; 2];
        for i in 0..2 {
            for j in 0..2 {
                forwards[i][j] = self
                    .cube
                    .atm_provider
                    .atm_strike(nodes.option_dates[i], nodes.swap_tenors[j])?;
                shifts[i][j] = self.cube.atm_vol.shift_time_length(
                    nodes.option_times[i],
                    nodes.swap_lengths[j],
                    true,
                )?;
                if !market_spreads {
                    vols[i][j] = self.cube.atm_vol.volatility(
                        nodes.option_dates[i],
                        nodes.swap_tenors[j],
                        forwards[i][j],
                        true,
                    )?;
                }
            }
        }
        Ok(CornerAtmData {
            forwards,
            shifts,
            vols,
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal spread interpolation helper"
    )]
    fn corner_spread_vol(
        &self,
        opt_idx: Size,
        swap_idx: Size,
        n_swap: Size,
        corner_strike: Rate,
        corner_atm_forward: Rate,
        corner_atm_vol: Volatility,
        smiles_grid: Option<&[Vec<M::Section>]>,
        market_spreads: bool,
    ) -> Result<Real> {
        let n_strikes = self.cube.strike_spreads.len();
        if market_spreads {
            let section = opt_idx * n_swap + swap_idx;
            if n_strikes == 1 {
                return self.cube.vol_spreads[section][0].value();
            }
            let mut quoted_spreads = Vec::with_capacity(n_strikes);
            for q in &self.cube.vol_spreads[section] {
                quoted_spreads.push(q.value()?);
            }
            let mut strike_interp =
                Linear.interpolate(self.cube.strike_spreads.clone(), quoted_spreads)?;
            strike_interp.enable_extrapolation();
            return strike_interp
                .value_with_extrapolation(corner_strike - corner_atm_forward, true);
        }
        let grid =
            smiles_grid.ok_or_else(|| QlError::InvalidOperation("missing sparse smiles".into()))?;
        Ok(grid[opt_idx][swap_idx].volatility(corner_strike)? - corner_atm_vol)
    }

    fn smile_section_from_cube(
        &self,
        option_time: Time,
        swap_length: Time,
        params_cube: &ParameterCube,
    ) -> Result<M::Section> {
        let all_params = params_cube.evaluate(option_time, swap_length)?;
        let forward = all_params[M::N_PARAMS];
        let model_params = &all_params[..M::N_PARAMS];
        let shift_tmp = self
            .cube
            .atm_vol
            .shift_time_length(option_time, swap_length, true)?;
        M::create_smile_section(
            option_time,
            forward,
            model_params,
            shift_tmp,
            self.volatility_type,
        )
    }

    /// Returns the `i`-th strike slice of the market volatility cube.
    pub fn market_vol_cube_layer(&self, i: Size) -> Result<Matrix> {
        self.ensure_calculated(|_, calc| {
            calc.market_vol_cube.points.get(i).cloned().ok_or_else(|| {
                QlError::OutOfRange(format!(
                    "market vol cube layer index ({i}) out of bounds ({})",
                    calc.market_vol_cube.points.len()
                ))
            })
        })
    }

    /// Returns the sparse calibrated model parameters table.
    pub fn sparse_sabr_parameters(&self) -> Result<Matrix> {
        self.ensure_calculated(|_, calc| Ok(calc.sparse_parameters.browse()))
    }

    /// Returns the dense (ATM-recalibrated) model parameters table.
    pub fn dense_sabr_parameters(&self) -> Result<Matrix> {
        self.ensure_calculated(|_, calc| Ok(calc.dense_parameters.browse()))
    }

    /// Returns the browsed market volatility cube table.
    pub fn market_vol_cube(&self) -> Result<Matrix> {
        self.ensure_calculated(|_, calc| Ok(calc.market_vol_cube.browse()))
    }

    /// Returns the browsed ATM-calibrated volatility cube table.
    pub fn vol_cube_atm_calibrated(&self) -> Result<Matrix> {
        self.ensure_calculated(|_, calc| Ok(calc.vol_cube_atm_calibrated.browse()))
    }

    /// Recalibrates the whole ATM-calibrated cube after section
    /// recalibrations (`updateAfterRecalibration`): with single-pass or
    /// ATM calibration the dense parameters are recalibrated from the guesses
    /// the recalibrations left; otherwise nothing changes.
    ///
    /// # Errors
    /// Returns an error if a calibration fails.
    pub fn update_after_recalibration(&self) -> Result<()> {
        self.ensure_calculated(|_, _| Ok(()))?;
        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("xabr cube state rwlock poisoned".into()))?;
        let mut calc = guard
            .calculated
            .take()
            .ok_or_else(|| QlError::InvalidOperation("missing calculated state".into()))?;
        let result = (|| -> Result<()> {
            calc.vol_cube_atm_calibrated = calc.market_vol_cube.clone();
            if self.single_pass_calibration {
                self.fill_volatility_cube(
                    &calc.market_vol_cube,
                    None,
                    &mut calc.vol_cube_atm_calibrated,
                    true,
                )?;
                let mut dense =
                    self.calibrate_cube(&calc.vol_cube_atm_calibrated, &guard.parameters_guess)?;
                dense.update_interpolators()?;
                calc.sparse_parameters = dense.clone();
                calc.dense_parameters = dense;
            } else if self.is_atm_calibrated {
                self.fill_volatility_cube(
                    &calc.market_vol_cube,
                    Some(&calc.sparse_parameters),
                    &mut calc.vol_cube_atm_calibrated,
                    false,
                )?;
                let mut dense =
                    self.calibrate_cube(&calc.vol_cube_atm_calibrated, &guard.parameters_guess)?;
                dense.update_interpolators()?;
                calc.dense_parameters = dense;
            }
            Ok(())
        })();
        guard.calculated = Some(calc);
        result
    }

    /// Recalibrates the `swap_tenor` section using a uniform `beta` override.
    pub fn recalibration(&self, beta: Real, swap_tenor: Period) -> Result<()> {
        let betas = vec![beta; self.cube.discrete.option_tenors.len()];
        self.recalibration_vec(&betas, swap_tenor)
    }

    /// Recalibrates the `swap_tenor` section using per-option-tenor `beta` overrides.
    pub fn recalibration_vec(&self, beta: &[Real], swap_tenor: Period) -> Result<()> {
        // Ensure initial calculation ran first.
        self.ensure_calculated(|_, _| Ok(()))?;

        let n_opt = self.cube.discrete.option_tenors.len();
        ql_require!(
            beta.len() == n_opt,
            "beta size ({}) must be equal to number of option tenors ({n_opt})",
            beta.len()
        );

        let mut guard = self
            .state
            .write()
            .map_err(|_| QlError::InvalidOperation("xabr cube state rwlock poisoned".into()))?;
        let mut calc = guard
            .calculated
            .take()
            .ok_or_else(|| QlError::InvalidOperation("missing calculated state".into()))?;

        let k = calc
            .market_vol_cube
            .swap_tenors
            .iter()
            .position(|&t| t == swap_tenor)
            .ok_or_else(|| {
                QlError::InvalidArgument(format!("swap tenor ({swap_tenor}) not found"))
            })?;

        for (i, &b) in beta.iter().enumerate() {
            guard.parameters_guess.set_element(1, i, k, b)?;
        }
        guard.parameters_guess.update_interpolators()?;

        calc.vol_cube_atm_calibrated = calc.market_vol_cube.clone();
        if self.single_pass_calibration {
            self.fill_volatility_cube(
                &calc.market_vol_cube,
                None,
                &mut calc.vol_cube_atm_calibrated,
                true,
            )?;
            self.calibrate_section(
                &calc.vol_cube_atm_calibrated,
                &mut calc.dense_parameters,
                &guard.parameters_guess,
                swap_tenor,
            )?;
            calc.sparse_parameters = calc.dense_parameters.clone();
        } else {
            self.calibrate_section(
                &calc.market_vol_cube,
                &mut calc.sparse_parameters,
                &guard.parameters_guess,
                swap_tenor,
            )?;
            if self.is_atm_calibrated {
                self.fill_volatility_cube(
                    &calc.market_vol_cube,
                    Some(&calc.sparse_parameters),
                    &mut calc.vol_cube_atm_calibrated,
                    false,
                )?;
                self.calibrate_section(
                    &calc.vol_cube_atm_calibrated,
                    &mut calc.dense_parameters,
                    &guard.parameters_guess,
                    swap_tenor,
                )?;
            } else {
                calc.dense_parameters = calc.sparse_parameters.clone();
            }
        }
        guard.calculated = Some(calc);
        Ok(())
    }

    /// Recalibrates the `swap_tenor` section by interpolating `beta` across `swap_lengths`
    /// onto the cube's option grid.
    pub fn recalibration_with_lengths(
        &self,
        swap_lengths: &[Period],
        beta: &[Real],
        swap_tenor: Period,
    ) -> Result<()> {
        ql_require!(
            beta.len() == swap_lengths.len(),
            "beta size ({}) must be equal to number of swap lengths ({})",
            beta.len(),
            swap_lengths.len()
        );

        let mut beta_times = Vec::with_capacity(beta.len());
        for &p in swap_lengths {
            let d = self.option_date_from_tenor(p)?;
            beta_times.push(self.time_from_reference(d));
        }

        let mut beta_interp = Linear.interpolate(beta_times.clone(), beta.to_vec())?;
        beta_interp.enable_extrapolation();

        let t_min = beta_times[0];
        let t_max = beta_times[beta_times.len() - 1];
        let mut cube_beta = Vec::with_capacity(self.cube.discrete.option_times.len());
        for &opt_t in &self.cube.discrete.option_times {
            let clamped = opt_t.clamp(t_min, t_max);
            cube_beta.push(beta_interp.value(clamped)?);
        }

        self.recalibration_vec(&cube_beta, swap_tenor)
    }

    /// Returns a concrete [`XabrCubeModel::Section`] at `(option_time, swap_length)`.
    pub fn typed_smile_section_time_length(
        &self,
        option_time: Time,
        swap_length: Time,
        extrapolate: bool,
    ) -> Result<M::Section> {
        self.check_swap_length(swap_length, extrapolate)?;
        self.check_range_time(option_time, extrapolate)?;
        self.ensure_calculated(|_, calc| {
            let params_cube = if self.is_atm_calibrated || self.single_pass_calibration {
                &calc.dense_parameters
            } else {
                &calc.sparse_parameters
            };
            self.smile_section_from_cube(option_time, swap_length, params_cube)
        })
    }

    /// Returns a concrete [`XabrCubeModel::Section`] at `(option_date, swap_tenor)`.
    pub fn typed_smile_section(
        &self,
        option_date: Date,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<M::Section> {
        self.check_swap_tenor(swap_tenor, extrapolate)?;
        self.check_range(option_date, extrapolate)?;
        let option_time = self.time_from_reference(option_date);
        let swap_length = self.swap_length(swap_tenor)?;
        self.typed_smile_section_time_length(option_time, swap_length, extrapolate)
    }

    /// Returns a concrete [`XabrCubeModel::Section`] at `(option_tenor, swap_tenor)`.
    pub fn typed_smile_section_tenor(
        &self,
        option_tenor: Period,
        swap_tenor: Period,
        extrapolate: bool,
    ) -> Result<M::Section> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.typed_smile_section(option_date, swap_tenor, extrapolate)
    }

    /// Returns the interpolated calibrated model parameters `[alpha, beta, nu, rho, ...]`
    /// at `(option_time, swap_length)`.
    pub fn parameters_at(&self, option_time: Time, swap_length: Time) -> Result<Vec<Real>> {
        self.ensure_calculated(|_, calc| {
            let params_cube = if self.is_atm_calibrated || self.single_pass_calibration {
                &calc.dense_parameters
            } else {
                &calc.sparse_parameters
            };
            let all = params_cube.evaluate(option_time, swap_length)?;
            Ok(all[..M::N_PARAMS].to_vec())
        })
    }

    /// Returns the interpolated calibrated model parameters `[alpha, beta, nu, rho, ...]`
    /// at `(option_tenor, swap_tenor)`.
    pub fn parameters_tenor(&self, option_tenor: Period, swap_tenor: Period) -> Result<Vec<Real>> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        let option_time = self.time_from_reference(option_date);
        let swap_length = self.swap_length(swap_tenor)?;
        self.parameters_at(option_time, swap_length)
    }
}

impl<M: XabrCubeModel> Extrapolator for XabrSwaptionVolatilityCube<M> {
    fn enable_extrapolation(&mut self) {
        self.cube.extrapolate = true;
    }

    fn disable_extrapolation(&mut self) {
        self.cube.extrapolate = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.cube.extrapolate
    }
}

struct SpreadInterpolationNodes {
    opt_prev: Size,
    swap_prev: Size,
    option_times: Vec<Time>,
    option_dates: Vec<Date>,
    swap_lengths: Vec<Time>,
    swap_tenors: Vec<Period>,
}

struct CornerAtmData {
    forwards: [[Rate; 2]; 2],
    shifts: [[Real; 2]; 2],
    vols: [[Volatility; 2]; 2],
}

impl<M: XabrCubeModel> TermStructure for XabrSwaptionVolatilityCube<M> {
    fn day_counter(&self) -> &DayCounter {
        self.cube.atm_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.cube.atm_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.cube.atm_vol.max_date()
    }

    fn max_time(&self) -> Time {
        self.cube.atm_vol.max_time()
    }

    fn calendar(&self) -> &Calendar {
        self.cube.atm_vol.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.cube.atm_vol.settlement_days()
    }
}

impl<M: XabrCubeModel> VolatilityTermStructure for XabrSwaptionVolatilityCube<M> {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.cube.atm_vol.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        -QL_MAX_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl<M: XabrCubeModel> SwaptionVolatilityStructure for XabrSwaptionVolatilityCube<M> {
    fn max_swap_tenor(&self) -> Period {
        self.cube.atm_vol.max_swap_tenor()
    }

    fn as_discrete(&self) -> Option<&dyn SwaptionVolatilityDiscrete> {
        Some(self)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.volatility_type
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        self.ensure_calculated(|_, calc| {
            let params_cube = if self.is_atm_calibrated || self.single_pass_calibration {
                &calc.dense_parameters
            } else {
                &calc.sparse_parameters
            };
            let section = self.smile_section_from_cube(option_time, swap_length, params_cube)?;
            Ok(Arc::new(section) as Arc<dyn SmileSection>)
        })
    }

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_impl(option_time, swap_length)?
            .volatility(strike)
    }

    fn volatility_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_date_impl(option_date, swap_tenor)?
            .volatility(strike)
    }

    fn shift_impl(&self, option_time: Time, swap_length: Time) -> Result<Real> {
        self.cube
            .atm_vol
            .shift_time_length(option_time, swap_length, true)
    }
}

impl<M: XabrCubeModel> SwaptionVolatilityDiscrete for XabrSwaptionVolatilityCube<M> {
    fn option_tenors(&self) -> &[Period] {
        &self.cube.discrete.option_tenors
    }

    fn option_dates(&self) -> &[Date] {
        &self.cube.discrete.option_dates
    }

    fn option_times(&self) -> &[Time] {
        &self.cube.discrete.option_times
    }

    fn swap_tenors(&self) -> &[Period] {
        &self.cube.discrete.swap_tenors
    }

    fn swap_lengths(&self) -> &[Time] {
        &self.cube.discrete.swap_lengths
    }

    fn option_date_from_time(&self, option_time: Time) -> Result<Date> {
        self.cube.discrete.option_date_from_time(option_time)
    }
}

impl<M: XabrCubeModel> SwaptionVolatilityCube for XabrSwaptionVolatilityCube<M> {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.cube.atm_provider.atm_strike(option_date, swap_tenor)
    }

    fn atm_vol(&self) -> &Arc<dyn SwaptionVolatilityStructure> {
        &self.cube.atm_vol
    }

    fn strike_spreads(&self) -> &[Spread] {
        &self.cube.strike_spreads
    }

    fn vol_spreads(&self) -> &[Vec<Arc<dyn Quote>>] {
        &self.cube.vol_spreads
    }

    fn atm_strike_provider(&self) -> &Arc<dyn SwaptionAtmStrikeProvider> {
        &self.cube.atm_provider
    }

    fn vega_weighted_smile_fit(&self) -> bool {
        self.cube.vega_weighted_smile_fit
    }
}

const fn end_criteria_to_real(ec: EndCriteriaType) -> Real {
    match ec {
        EndCriteriaType::None => 0.0,
        EndCriteriaType::MaxIterations => 1.0,
        EndCriteriaType::StationaryPoint => 2.0,
        EndCriteriaType::StationaryFunctionValue => 3.0,
        EndCriteriaType::StationaryFunctionAccuracy => 4.0,
        EndCriteriaType::ZeroGradientNorm => 5.0,
        EndCriteriaType::FunctionEpsilonTooSmall => 6.0,
        _ => 7.0,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal ZABR calibration helper"
)]
fn zabr_multi_start_calibrate<E: ZabrSmileEvaluation>(
    strikes: &[Rate],
    vols: &[Volatility],
    weights: &[Real],
    expiry_time: Time,
    forward: Rate,
    resolved: &[Real],
    fixed_flags: &[bool],
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    error_accept: Real,
    use_max_error: bool,
    max_guesses: Size,
) -> Result<XabrCalibrationResult> {
    let specs = ZabrSpecs::<E>::default();
    let opt_method = opt_method.unwrap_or_else(|| {
        Arc::new(Mutex::new(LevenbergMarquardt::new(
            1.0e-8, 1.0e-8, 1.0e-8, false,
        )))
    });
    let end_criteria = match end_criteria {
        Some(ec) => ec,
        None => EndCriteria::with_all(60_000, 100, 1.0e-8, 1.0e-8, 1.0e-8)?,
    };

    let free_parameters = fixed_flags.iter().filter(|&&f| !f).count();
    let mut halton = HaltonRsg::with_seed(free_parameters, 42)?;
    let cost_fn = ZabrSectionCostFunction::<E> {
        strikes: strikes.to_vec(),
        vols: vols.to_vec(),
        weights: weights.to_vec(),
        t: expiry_time,
        forward,
        param_is_fixed: fixed_flags.to_vec(),
        fixed_params: resolved.to_vec(),
        _marker: PhantomData,
    };

    let mut guess_arr = Array::from_slice(resolved);
    let mut iterations = 0;
    let mut best_error = QL_MAX_REAL;
    let mut best_params = resolved.to_vec();
    let mut best_end_criteria = EndCriteriaType::None;

    loop {
        if iterations > 0 {
            let seq = halton.next_sequence().value.clone();
            specs.guess(&mut guess_arr, fixed_flags, forward, expiry_time, &seq, &[]);
            for (i, &is_f) in fixed_flags.iter().enumerate() {
                if is_f {
                    guess_arr[i] = resolved[i];
                }
            }
        }

        let inv_guess = specs.inverse(&guess_arr, fixed_flags, resolved, forward);
        let projected_fn = ProjectedCostFunction::new(&cost_fn, &inv_guess, fixed_flags.to_vec())?;
        let projected_guess = projected_fn.projection().project(&inv_guess)?;
        let constraint = NoConstraint;
        let mut problem = Problem::new(&projected_fn, &constraint, projected_guess);

        let tmp_ec = {
            let mut method = opt_method
                .lock()
                .map_err(|_| QlError::InvalidOperation("optimizer mutex poisoned".into()))?;
            method.minimize(&mut problem, &end_criteria)?
        };

        let transf_result = projected_fn.projection().include(problem.current_value())?;
        let result = specs.direct(&transf_result, fixed_flags, resolved, forward);
        let candidate = result.as_slice().to_vec();
        let (rms, max_e) =
            zabr_eval_errors::<E>(strikes, vols, weights, expiry_time, forward, &candidate)?;
        let tmp_err = if use_max_error { max_e } else { rms };

        if tmp_err < best_error {
            best_error = tmp_err;
            best_params = candidate;
            best_end_criteria = tmp_ec;
        }

        iterations += 1;
        if iterations >= max_guesses || tmp_err <= error_accept {
            break;
        }
    }

    let (rms_error, max_error) =
        zabr_eval_errors::<E>(strikes, vols, weights, expiry_time, forward, &best_params)?;
    Ok(XabrCalibrationResult {
        params: best_params,
        rms_error,
        max_error,
        weights: weights.to_vec(),
        end_criteria: best_end_criteria,
    })
}

fn zabr_calibration_weights(
    strikes: &[Rate],
    vols: &[Volatility],
    expiry_time: Time,
    forward: Rate,
    vega_weighted: bool,
) -> Result<Vec<Real>> {
    let n = strikes.len();
    let mut weights = vec![1.0 / (n as Real); n];
    if vega_weighted {
        let mut sum = 0.0;
        for i in 0..n {
            let std_dev = (vols[i] * vols[i] * expiry_time).sqrt();
            let w = black_formula_std_dev_derivative(strikes[i], forward, std_dev, 1.0, 0.0)?;
            weights[i] = w;
            sum += w;
        }
        for w in &mut weights {
            *w /= sum;
        }
    }
    Ok(weights)
}

fn zabr_eval_errors<E: ZabrSmileEvaluation>(
    strikes: &[Rate],
    vols: &[Volatility],
    weights: &[Real],
    expiry_time: Time,
    forward: Rate,
    params: &[Real],
) -> Result<(Real, Real)> {
    let n = strikes.len();
    let section = ZabrSmileSection::<E>::from_time(expiry_time, forward, params, &[], 5)?;
    let mut sq_err = 0.0;
    let mut max_err = QL_MIN_REAL;
    for i in 0..n {
        let model_vol = section.volatility(strikes[i]).unwrap_or(0.0);
        let err = model_vol - vols[i];
        sq_err += err * err * weights[i];
        max_err = max_err.max(err.abs());
    }
    let denom = if n == 1 { 1.0 } else { (n - 1) as Real };
    Ok((((n as Real) * sq_err / denom).sqrt(), max_err))
}

struct ZabrSectionCostFunction<E: ZabrSmileEvaluation> {
    strikes: Vec<Rate>,
    vols: Vec<Volatility>,
    weights: Vec<Real>,
    t: Time,
    forward: Rate,
    param_is_fixed: Vec<bool>,
    fixed_params: Vec<Real>,
    _marker: PhantomData<E>,
}

impl<E: ZabrSmileEvaluation> CostFunction for ZabrSectionCostFunction<E> {
    fn value(&self, x: &Array) -> Result<Real> {
        let specs = ZabrSpecs::<E>::default();
        let y = specs.direct(x, &self.param_is_fixed, &self.fixed_params, self.forward);
        let section = ZabrSmileSection::<E>::from_time(self.t, self.forward, y.as_slice(), &[], 5)?;
        let mut total_error = 0.0;
        for i in 0..self.strikes.len() {
            let model_vol = section.volatility(self.strikes[i]).unwrap_or(0.0);
            let err = model_vol - self.vols[i];
            total_error += err * err * self.weights[i];
        }
        Ok(total_error)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let specs = ZabrSpecs::<E>::default();
        let y = specs.direct(x, &self.param_is_fixed, &self.fixed_params, self.forward);
        let section = ZabrSmileSection::<E>::from_time(self.t, self.forward, y.as_slice(), &[], 5)?;
        let mut results = Array::new(self.strikes.len());
        for i in 0..self.strikes.len() {
            let model_vol = section.volatility(self.strikes[i]).unwrap_or(0.0);
            let err = model_vol - self.vols[i];
            results[i] = err * self.weights[i].sqrt();
        }
        Ok(results)
    }
}
