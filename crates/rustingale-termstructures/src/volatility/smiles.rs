//! Volatility smile sections (`InterpolatedSmileSection`, `SabrSmileSection`,
//! `SabrInterpolatedSmileSection`, `AtmSmileSection`, `AtmAdjustedSmileSection`,
//! `SpreadedSmileSection`, `KahaleSmileSection`, `SviSmileSection`, `ZabrSmileSection`, etc.).

#[path = "smiles_fdm.rs"]
pub(crate) mod smiles_fdm;
#[path = "smiles_kahale.rs"]
pub mod smiles_kahale;
#[path = "smiles_svi_zabr.rs"]
pub mod smiles_svi_zabr;
#[path = "smiles_zabr_fd.rs"]
pub mod smiles_zabr_fd;

pub(crate) use smiles_fdm::{ConcentratingMesher1d, TripleBandOp1d};

pub use rustingale_math::interpolations::{
    Abcd, AbcdCalibration, AbcdFunction, AbcdInterpolation, Zabr, ZabrEvaluation,
    ZabrInterpolation, ZabrModel, ZabrShortMaturityLognormal, ZabrShortMaturityNormal,
    abcd_black_volatility, sabr_volatility, shifted_sabr_volatility, unsafe_sabr_volatility,
    unsafe_shifted_sabr_volatility, validate_sabr_parameters,
};
pub use smiles_kahale::{KahaleSmileSection, SmileSectionUtils};
pub use smiles_svi_zabr::{
    SviInterpolatedSmileSection, SviInterpolation, SviSmileSection, ZabrInterpolatedSmileSection,
    ZabrSmileEvaluation, ZabrSmileSection, check_svi_parameters, svi_total_variance,
};
pub use smiles_zabr_fd::{ZabrFullFd, ZabrLocalVolatility};

use crate::volatility::smile_section::SmileSection;
use crate::volatility::vol_term_structure::VolatilityType;
use rustingale_core::{
    OptionType, QL_MAX_REAL, QlError, Quote, Rate, Real, Result, SimpleQuote, Time, Volatility,
    ql_require,
};
use rustingale_math::interpolations::{Interpolation, Interpolator, Linear, SabrInterpolation};
use rustingale_math::optimization::{EndCriteria, EndCriteriaType, OptimizationMethod};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};
use std::sync::{Arc, Mutex, RwLock};

// ---------------------------------------------------------------------------
// InterpolatedSmileSection
// ---------------------------------------------------------------------------

type RebuildInterpFn = Arc<dyn Fn(Vec<Real>, Vec<Real>) -> Result<Interpolation> + Send + Sync>;

#[derive(Debug, Clone)]
struct InterpolatedSmileCache {
    snapshot: Vec<u64>,
    interpolation: Interpolation,
}

/// Smile section interpolated across discrete strike/standard-deviation pairs
/// (`QuantLib::InterpolatedSmileSection`).
#[derive(Clone)]
pub struct InterpolatedSmileSection {
    exercise_time: Time,
    exercise_time_sqrt: Real,
    exercise_date: Option<Date>,
    reference_date: Option<Date>,
    dc: DayCounter,
    vol_type: VolatilityType,
    shift: Rate,
    strikes: Vec<Rate>,
    std_dev_quotes: Vec<Arc<dyn Quote>>,
    atm_level: Arc<dyn Quote>,
    flat_strike_extrapolation: bool,
    rebuild: RebuildInterpFn,
    cache: Arc<RwLock<InterpolatedSmileCache>>,
}

impl std::fmt::Debug for InterpolatedSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedSmileSection")
            .field("exercise_time", &self.exercise_time)
            .field("strikes", &self.strikes)
            .field("vol_type", &self.vol_type)
            .field("shift", &self.shift)
            .field("flat_strike_extrapolation", &self.flat_strike_extrapolation)
            .finish_non_exhaustive()
    }
}

impl InterpolatedSmileSection {
    /// Creates an [`InterpolatedSmileSectionBuilder`] starting from an expiry time,
    /// `strikes`, and total standard deviations `std_devs`.
    #[must_use]
    pub fn builder_from_time(
        expiry_time: Time,
        strikes: Vec<Rate>,
        std_devs: Vec<Real>,
    ) -> InterpolatedSmileSectionBuilder {
        let quotes = std_devs
            .into_iter()
            .map(|sd| Arc::new(SimpleQuote::new(sd)) as Arc<dyn Quote>)
            .collect();
        InterpolatedSmileSectionBuilder {
            expiry_time: Some(expiry_time),
            expiry_date: None,
            reference_date: None,
            strikes,
            std_dev_quotes: quotes,
            atm_level: Arc::new(SimpleQuote::empty()),
            dc: DayCounter::new(Actual365Fixed::new()),
            vol_type: VolatilityType::ShiftedLognormal,
            shift: 0.0,
            flat_strike_extrapolation: false,
            rebuild: Arc::new(|x, y| Linear.interpolate(x, y)),
        }
    }

    /// Creates an `InterpolatedSmileSection` from `expiry_time` and scalar `std_devs`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_time(
        expiry_time: Time,
        strikes: Vec<Rate>,
        std_devs: &[Real],
        atm_level: Option<Real>,
        interpolator: &(impl Interpolator + Clone + 'static),
        dc: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
        flat_strike_extrapolation: bool,
    ) -> Result<Self> {
        let quotes = std_devs
            .iter()
            .map(|&sd| Arc::new(SimpleQuote::new(sd)) as Arc<dyn Quote>)
            .collect();
        let atm_quote: Arc<dyn Quote> = match atm_level {
            Some(v) => Arc::new(SimpleQuote::new(v)),
            None => Arc::new(SimpleQuote::empty()),
        };
        Self::from_time_with_quotes(
            expiry_time,
            strikes,
            quotes,
            atm_quote,
            interpolator,
            dc,
            vol_type,
            shift,
            flat_strike_extrapolation,
        )
    }

    /// Creates an `InterpolatedSmileSection` from `expiry_time` and quote handles.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_time_with_quotes(
        expiry_time: Time,
        strikes: Vec<Rate>,
        std_dev_quotes: Vec<Arc<dyn Quote>>,
        atm_level: Arc<dyn Quote>,
        interpolator: &(impl Interpolator + Clone + 'static),
        dc: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
        flat_strike_extrapolation: bool,
    ) -> Result<Self> {
        ql_require!(
            expiry_time >= 0.0,
            "expiry time must be non-negative: {expiry_time} not allowed"
        );
        let interp_clone = interpolator.clone();
        let rebuild: RebuildInterpFn = Arc::new(move |x, y| interp_clone.interpolate(x, y));
        Self::construct(
            expiry_time,
            None,
            None,
            strikes,
            std_dev_quotes,
            atm_level,
            rebuild,
            dc,
            vol_type,
            shift,
            flat_strike_extrapolation,
        )
    }

    /// Creates an `InterpolatedSmileSection` from expiry date `d` and scalar `std_devs`.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_date(
        d: Date,
        strikes: Vec<Rate>,
        std_devs: &[Real],
        atm_level: Option<Real>,
        dc: DayCounter,
        interpolator: &(impl Interpolator + Clone + 'static),
        reference_date: Date,
        vol_type: VolatilityType,
        shift: Real,
        flat_strike_extrapolation: bool,
    ) -> Result<Self> {
        let quotes = std_devs
            .iter()
            .map(|&sd| Arc::new(SimpleQuote::new(sd)) as Arc<dyn Quote>)
            .collect();
        let atm_quote: Arc<dyn Quote> = match atm_level {
            Some(v) => Arc::new(SimpleQuote::new(v)),
            None => Arc::new(SimpleQuote::empty()),
        };
        Self::from_date_with_quotes(
            d,
            strikes,
            quotes,
            atm_quote,
            dc,
            interpolator,
            reference_date,
            vol_type,
            shift,
            flat_strike_extrapolation,
        )
    }

    /// Creates an `InterpolatedSmileSection` from expiry date `d` and quote handles.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn from_date_with_quotes(
        d: Date,
        strikes: Vec<Rate>,
        std_dev_quotes: Vec<Arc<dyn Quote>>,
        atm_level: Arc<dyn Quote>,
        dc: DayCounter,
        interpolator: &(impl Interpolator + Clone + 'static),
        reference_date: Date,
        vol_type: VolatilityType,
        shift: Real,
        flat_strike_extrapolation: bool,
    ) -> Result<Self> {
        ql_require!(
            d >= reference_date,
            "expiry date ({d}) must be greater than or equal to reference date ({reference_date})"
        );
        let expiry_time = dc.year_fraction(reference_date, d);
        let interp_clone = interpolator.clone();
        let rebuild: RebuildInterpFn = Arc::new(move |x, y| interp_clone.interpolate(x, y));
        Self::construct(
            expiry_time,
            Some(d),
            Some(reference_date),
            strikes,
            std_dev_quotes,
            atm_level,
            rebuild,
            dc,
            vol_type,
            shift,
            flat_strike_extrapolation,
        )
    }

    #[expect(clippy::too_many_arguments, reason = "internal unified constructor")]
    fn construct(
        exercise_time: Time,
        exercise_date: Option<Date>,
        reference_date: Option<Date>,
        strikes: Vec<Rate>,
        std_dev_quotes: Vec<Arc<dyn Quote>>,
        atm_level: Arc<dyn Quote>,
        rebuild: RebuildInterpFn,
        dc: DayCounter,
        vol_type: VolatilityType,
        shift: Real,
        flat_strike_extrapolation: bool,
    ) -> Result<Self> {
        ql_require!(!strikes.is_empty(), "at least one strike required");
        ql_require!(
            strikes.len() == std_dev_quotes.len(),
            "strikes/stdDevs length mismatch ({} vs {})",
            strikes.len(),
            std_dev_quotes.len()
        );
        for w in strikes.windows(2) {
            ql_require!(
                w[0] <= w[1],
                "Strikes have to be sorted in ascending order ({}, {})",
                w[0],
                w[1]
            );
        }
        let exercise_time_sqrt = exercise_time.sqrt();
        let (snapshot, vols) = Self::read_vols(&std_dev_quotes, exercise_time_sqrt)?;
        let interpolation = rebuild(strikes.clone(), vols)?;
        Ok(Self {
            exercise_time,
            exercise_time_sqrt,
            exercise_date,
            reference_date,
            dc,
            vol_type,
            shift,
            strikes,
            std_dev_quotes,
            atm_level,
            flat_strike_extrapolation,
            rebuild,
            cache: Arc::new(RwLock::new(InterpolatedSmileCache {
                snapshot,
                interpolation,
            })),
        })
    }

    fn read_vols(quotes: &[Arc<dyn Quote>], sqrt_t: Real) -> Result<(Vec<u64>, Vec<Volatility>)> {
        let mut snap = Vec::with_capacity(quotes.len());
        let mut vols = Vec::with_capacity(quotes.len());
        for q in quotes {
            let sd = q.value()?;
            snap.push(sd.to_bits());
            vols.push(sd / sqrt_t);
        }
        Ok((snap, vols))
    }

    fn eval_with_cache(&self, strike: Rate) -> Result<Volatility> {
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
            if guard.snapshot.len() == self.std_dev_quotes.len() {
                let mut same = true;
                for (&cached, q) in guard.snapshot.iter().zip(&self.std_dev_quotes) {
                    if q.value()?.to_bits() != cached {
                        same = false;
                        break;
                    }
                }
                if same {
                    return self.eval_interp(&guard.interpolation, strike);
                }
            }
        }
        let (new_snap, vols) = Self::read_vols(&self.std_dev_quotes, self.exercise_time_sqrt)?;
        let interpolation = (self.rebuild)(self.strikes.clone(), vols)?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = InterpolatedSmileCache {
            snapshot: new_snap,
            interpolation,
        };
        self.eval_interp(&guard.interpolation, strike)
    }

    fn eval_interp(&self, interp: &Interpolation, strike: Rate) -> Result<Volatility> {
        if self.flat_strike_extrapolation {
            let min_k = self.min_strike();
            let max_k = self.max_strike();
            if strike < min_k {
                return Ok(interp.value_with_extrapolation(min_k, true)?.max(0.0));
            }
            if strike > max_k {
                return Ok(interp.value_with_extrapolation(max_k, true)?.max(0.0));
            }
        }
        Ok(interp.value_with_extrapolation(strike, true)?.max(0.0))
    }
}

impl SmileSection for InterpolatedSmileSection {
    fn min_strike(&self) -> Rate {
        self.strikes[0]
    }

    fn max_strike(&self) -> Rate {
        self.strikes[self.strikes.len() - 1]
    }

    fn atm_level(&self) -> Option<Real> {
        self.atm_level.value().ok()
    }

    fn exercise_date(&self) -> Option<Date> {
        self.exercise_date
    }

    fn reference_date(&self) -> Option<Date> {
        self.reference_date
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn shift(&self) -> Rate {
        self.shift
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.eval_with_cache(strike)
    }
}

/// Builder for [`InterpolatedSmileSection`].
pub struct InterpolatedSmileSectionBuilder {
    expiry_time: Option<Time>,
    expiry_date: Option<Date>,
    reference_date: Option<Date>,
    strikes: Vec<Rate>,
    std_dev_quotes: Vec<Arc<dyn Quote>>,
    atm_level: Arc<dyn Quote>,
    dc: DayCounter,
    vol_type: VolatilityType,
    shift: Real,
    flat_strike_extrapolation: bool,
    rebuild: RebuildInterpFn,
}

impl std::fmt::Debug for InterpolatedSmileSectionBuilder {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedSmileSectionBuilder")
            .field("expiry_time", &self.expiry_time)
            .field("expiry_date", &self.expiry_date)
            .field("strikes", &self.strikes)
            .finish_non_exhaustive()
    }
}

impl InterpolatedSmileSectionBuilder {
    /// Sets the ATM forward level as a scalar.
    #[must_use]
    pub fn atm_level(mut self, atm: Real) -> Self {
        self.atm_level = Arc::new(SimpleQuote::new(atm));
        self
    }

    /// Sets the ATM forward level as a [`Quote`].
    #[must_use]
    pub fn atm_level_quote(mut self, atm: Arc<dyn Quote>) -> Self {
        self.atm_level = atm;
        self
    }

    /// Sets the 1-D interpolator (defaults to [`Linear`]).
    #[must_use]
    pub fn interpolator<I>(mut self, interpolator: &I) -> Self
    where
        I: Interpolator + Clone + 'static,
    {
        let c = interpolator.clone();
        self.rebuild = Arc::new(move |x, y| c.interpolate(x, y));
        self
    }

    /// Sets the day counter (defaults to `Actual365Fixed`).
    #[must_use]
    pub fn day_counter(mut self, dc: DayCounter) -> Self {
        self.dc = dc;
        self
    }

    /// Sets the volatility quoting convention and shift.
    #[must_use]
    pub const fn volatility_type(mut self, vol_type: VolatilityType, shift: Real) -> Self {
        self.vol_type = vol_type;
        self.shift = shift;
        self
    }

    /// Enables or disables flat strike extrapolation outside `[min_strike, max_strike]`.
    #[must_use]
    pub const fn flat_strike_extrapolation(mut self, enabled: bool) -> Self {
        self.flat_strike_extrapolation = enabled;
        self
    }

    /// Builds the [`InterpolatedSmileSection`].
    pub fn build(self) -> Result<InterpolatedSmileSection> {
        let exercise_time = match (self.expiry_time, self.expiry_date, self.reference_date) {
            (Some(t), _, _) => {
                ql_require!(t >= 0.0, "expiry time must be non-negative: {t}");
                t
            }
            (None, Some(d), Some(r)) => {
                ql_require!(d >= r, "expiry date ({d}) must be >= reference date ({r})");
                self.dc.year_fraction(r, d)
            }
            _ => {
                return Err(QlError::MissingData(
                    "expiry time or (expiry_date, reference_date) required".into(),
                ));
            }
        };
        InterpolatedSmileSection::construct(
            exercise_time,
            self.expiry_date,
            self.reference_date,
            self.strikes,
            self.std_dev_quotes,
            self.atm_level,
            self.rebuild,
            self.dc,
            self.vol_type,
            self.shift,
            self.flat_strike_extrapolation,
        )
    }
}

// ---------------------------------------------------------------------------
// SabrSmileSection & SabrInterpolatedSmileSection
// ---------------------------------------------------------------------------

/// Parametric SABR volatility smile section (`QuantLib::SabrSmileSection`).
#[derive(Debug, Clone)]
pub struct SabrSmileSection {
    exercise_time: Time,
    exercise_date: Option<Date>,
    reference_date: Option<Date>,
    dc: DayCounter,
    vol_type: VolatilityType,
    shift: Rate,
    forward: Rate,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
}

impl SabrSmileSection {
    /// Creates a `SabrSmileSection` from time to expiry, `forward`, and `[alpha, beta, nu, rho]`.
    pub fn from_time(
        time_to_expiry: Time,
        forward: Rate,
        sabr_parameters: &[Real],
        shift: Real,
        vol_type: VolatilityType,
    ) -> Result<Self> {
        ql_require!(
            time_to_expiry >= 0.0,
            "expiry time must be non-negative: {time_to_expiry}"
        );
        let (alpha, beta, nu, rho) = Self::validate(forward, shift, sabr_parameters)?;
        Ok(Self {
            exercise_time: time_to_expiry,
            exercise_date: None,
            reference_date: None,
            dc: DayCounter::new(Actual365Fixed::new()),
            vol_type,
            shift,
            forward,
            alpha,
            beta,
            nu,
            rho,
        })
    }

    /// Creates a `SabrSmileSection` from expiry date `d`, `reference_date`, `dc`, `forward`,
    /// and `[alpha, beta, nu, rho]`.
    pub fn from_date(
        d: Date,
        forward: Rate,
        sabr_parameters: &[Real],
        reference_date: Date,
        dc: DayCounter,
        shift: Real,
        vol_type: VolatilityType,
    ) -> Result<Self> {
        ql_require!(
            d >= reference_date,
            "expiry date ({d}) must be >= reference date ({reference_date})"
        );
        let exercise_time = dc.year_fraction(reference_date, d);
        let (alpha, beta, nu, rho) = Self::validate(forward, shift, sabr_parameters)?;
        Ok(Self {
            exercise_time,
            exercise_date: Some(d),
            reference_date: Some(reference_date),
            dc,
            vol_type,
            shift,
            forward,
            alpha,
            beta,
            nu,
            rho,
        })
    }

    fn validate(
        forward: Rate,
        shift: Real,
        sabr_parameters: &[Real],
    ) -> Result<(Real, Real, Real, Real)> {
        ql_require!(
            sabr_parameters.len() >= 4,
            "sabr expects 4 parameters (alpha,beta,nu,rho), {} given",
            sabr_parameters.len()
        );
        let alpha = sabr_parameters[0];
        let beta = sabr_parameters[1];
        let nu = sabr_parameters[2];
        let rho = sabr_parameters[3];
        ql_require!(
            forward + shift > 0.0,
            "at the money forward rate + shift must be positive: {forward} with shift {shift} not allowed"
        );
        validate_sabr_parameters(alpha, beta, nu, rho)?;
        Ok((alpha, beta, nu, rho))
    }

    /// SABR $\alpha$ parameter.
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// SABR $\beta$ parameter.
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// SABR $\nu$ parameter.
    pub const fn nu(&self) -> Real {
        self.nu
    }

    /// SABR $\rho$ parameter.
    pub const fn rho(&self) -> Real {
        self.rho
    }
}

impl SmileSection for SabrSmileSection {
    fn min_strike(&self) -> Rate {
        -self.shift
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

    fn reference_date(&self) -> Option<Date> {
        self.reference_date
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }

    fn volatility_type(&self) -> VolatilityType {
        self.vol_type
    }

    fn shift(&self) -> Rate {
        self.shift
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let clamped_strike = strike.max(0.00001 - self.shift);
        Ok(unsafe_shifted_sabr_volatility(
            clamped_strike,
            self.forward,
            self.exercise_time,
            self.alpha,
            self.beta,
            self.nu,
            self.rho,
            self.shift,
            self.vol_type,
        ))
    }
}

#[derive(Debug, Clone)]
struct SabrSmileCache {
    snapshot: Vec<u64>,
    actual_strikes: Vec<Rate>,
    interp: SabrInterpolation,
}

/// Calibrated SABR smile section (`QuantLib::SabrInterpolatedSmileSection`).
pub struct SabrInterpolatedSmileSection {
    exercise_date: Date,
    reference_date: Date,
    exercise_time: Time,
    dc: DayCounter,
    shift: Real,
    forward: Arc<dyn Quote>,
    atm_vol: Arc<dyn Quote>,
    vol_quotes: Vec<Arc<dyn Quote>>,
    strikes: Vec<Rate>,
    has_floating_strikes: bool,
    initial_params: [Option<Real>; 4],
    is_fixed: [bool; 4],
    vega_weighted: bool,
    end_criteria: Option<EndCriteria>,
    opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
    cache: RwLock<SabrSmileCache>,
}

impl std::fmt::Debug for SabrInterpolatedSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SabrInterpolatedSmileSection")
            .field("exercise_date", &self.exercise_date)
            .field("exercise_time", &self.exercise_time)
            .field("shift", &self.shift)
            .finish_non_exhaustive()
    }
}

impl SabrInterpolatedSmileSection {
    /// Creates a `SabrInterpolatedSmileSection` from market quotes.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn with_quotes(
        option_date: Date,
        reference_date: Date,
        forward: Arc<dyn Quote>,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Arc<dyn Quote>,
        vol_handles: Vec<Arc<dyn Quote>>,
        initial_params: [Option<Real>; 4],
        is_fixed: [bool; 4],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
        shift: Real,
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
            shift,
        )?;
        Ok(Self {
            exercise_date: option_date,
            reference_date,
            exercise_time,
            dc,
            shift,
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
            cache: RwLock::new(SabrSmileCache {
                snapshot,
                actual_strikes,
                interp,
            }),
        })
    }

    /// Creates a `SabrInterpolatedSmileSection` from scalar values.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        option_date: Date,
        reference_date: Date,
        forward: Rate,
        strikes: Vec<Rate>,
        has_floating_strikes: bool,
        atm_volatility: Volatility,
        vols: &[Volatility],
        initial_params: [Option<Real>; 4],
        is_fixed: [bool; 4],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        dc: DayCounter,
        shift: Real,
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
            shift,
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
        initial_params: [Option<Real>; 4],
        is_fixed: [bool; 4],
        vega_weighted: bool,
        end_criteria: Option<EndCriteria>,
        opt_method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
        shift: Real,
    ) -> Result<(Vec<u64>, Vec<Rate>, SabrInterpolation)> {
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
        let mut interp = SabrInterpolation::new(
            actual_strikes.clone(),
            vols,
            exercise_time,
            fwd_val,
            initial_params[0],
            initial_params[1],
            initial_params[2],
            initial_params[3],
            is_fixed[0],
            is_fixed[1],
            is_fixed[2],
            is_fixed[3],
            vega_weighted,
            end_criteria,
            opt_method,
            0.0020,
            false,
            50,
            shift,
            VolatilityType::ShiftedLognormal,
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

    fn with_cache<T>(&self, f: impl FnOnce(&SabrSmileCache) -> Result<T>) -> Result<T> {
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
            self.shift,
        )?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cache rwlock poisoned".into()))?;
        *guard = SabrSmileCache {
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

impl SmileSection for SabrInterpolatedSmileSection {
    fn min_strike(&self) -> Rate {
        self.with_cache(|c| Ok(c.actual_strikes.first().copied().unwrap_or(-self.shift)))
            .unwrap_or(-self.shift)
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

    fn shift(&self) -> Rate {
        self.shift
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.with_cache(|c| c.interp.value_with_extrapolation(strike, true))
    }
}

// ---------------------------------------------------------------------------
// AtmSmileSection, AtmAdjustedSmileSection, SpreadedSmileSection
// ---------------------------------------------------------------------------

/// Smile section wrapper overriding the ATM level (`QuantLib::AtmSmileSection`).
#[derive(Clone)]
pub struct AtmSmileSection {
    source: Arc<dyn SmileSection>,
    atm: Option<Real>,
}

impl std::fmt::Debug for AtmSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtmSmileSection")
            .field("atm", &self.atm)
            .finish_non_exhaustive()
    }
}

impl AtmSmileSection {
    /// Wraps `source` with an optional explicit `atm` override.
    pub fn new(source: Arc<dyn SmileSection>, atm: Option<Real>) -> Self {
        let f = atm.or_else(|| source.atm_level());
        Self { source, atm: f }
    }
}

impl SmileSection for AtmSmileSection {
    fn min_strike(&self) -> Rate {
        self.source.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.source.max_strike()
    }

    fn atm_level(&self) -> Option<Real> {
        self.atm
    }

    fn exercise_date(&self) -> Option<Date> {
        self.source.exercise_date()
    }

    fn reference_date(&self) -> Option<Date> {
        self.source.reference_date()
    }

    fn exercise_time(&self) -> Time {
        self.source.exercise_time()
    }

    fn day_counter(&self) -> &DayCounter {
        self.source.day_counter()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.source.volatility_type()
    }

    fn shift(&self) -> Rate {
        self.source.shift()
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.source.volatility(strike)
    }

    fn variance_impl(&self, strike: Rate) -> Result<Real> {
        self.source.variance(strike)
    }
}

/// Smile section wrapper overriding ATM level and optionally recentering strikes
/// (`QuantLib::AtmAdjustedSmileSection`).
#[derive(Clone)]
pub struct AtmAdjustedSmileSection {
    source: Arc<dyn SmileSection>,
    adjustment: Real,
    atm: Option<Real>,
}

impl std::fmt::Debug for AtmAdjustedSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AtmAdjustedSmileSection")
            .field("atm", &self.atm)
            .field("adjustment", &self.adjustment)
            .finish_non_exhaustive()
    }
}

impl AtmAdjustedSmileSection {
    /// Wraps `source` with optional `atm` override and strike recentering.
    pub fn new(source: Arc<dyn SmileSection>, atm: Option<Real>, recenter_smile: bool) -> Self {
        let f = atm.or_else(|| source.atm_level());
        let adjustment = if recenter_smile {
            match (source.atm_level(), f) {
                (Some(src_atm), Some(new_atm)) => src_atm - new_atm,
                _ => 0.0,
            }
        } else {
            0.0
        };
        Self {
            source,
            adjustment,
            atm: f,
        }
    }

    #[inline]
    fn adjusted_strike(&self, strike: Rate) -> Rate {
        strike + self.adjustment
    }
}

impl SmileSection for AtmAdjustedSmileSection {
    fn min_strike(&self) -> Rate {
        self.source.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.source.max_strike()
    }

    fn atm_level(&self) -> Option<Real> {
        self.atm
    }

    fn exercise_date(&self) -> Option<Date> {
        self.source.exercise_date()
    }

    fn reference_date(&self) -> Option<Date> {
        self.source.reference_date()
    }

    fn exercise_time(&self) -> Time {
        self.source.exercise_time()
    }

    fn day_counter(&self) -> &DayCounter {
        self.source.day_counter()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.source.volatility_type()
    }

    fn shift(&self) -> Rate {
        self.source.shift()
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.source.volatility(self.adjusted_strike(strike))
    }

    fn variance_impl(&self, strike: Rate) -> Result<Real> {
        self.source.variance(self.adjusted_strike(strike))
    }

    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        self.source
            .option_price(self.adjusted_strike(strike), option_type, discount)
    }

    fn digital_option_price(
        &self,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
        gap: Real,
    ) -> Result<Real> {
        self.source
            .digital_option_price(self.adjusted_strike(strike), option_type, discount, gap)
    }

    fn vega(&self, strike: Rate, discount: Real) -> Result<Real> {
        self.source.vega(self.adjusted_strike(strike), discount)
    }

    fn density(&self, strike: Rate, discount: Real, gap: Real) -> Result<Real> {
        self.source
            .density(self.adjusted_strike(strike), discount, gap)
    }
}

/// Smile section adding a quoted volatility spread on top of an underlying smile section
/// (`QuantLib::SpreadedSmileSection`).
#[derive(Clone)]
pub struct SpreadedSmileSection {
    underlying: Arc<dyn SmileSection>,
    spread: Arc<dyn Quote>,
}

impl std::fmt::Debug for SpreadedSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpreadedSmileSection")
            .field("exercise_time", &self.underlying.exercise_time())
            .finish_non_exhaustive()
    }
}

impl SpreadedSmileSection {
    /// Creates a `SpreadedSmileSection` adding `spread` to `underlying`.
    pub fn new(underlying: Arc<dyn SmileSection>, spread: Arc<dyn Quote>) -> Self {
        Self { underlying, spread }
    }

    /// Creates a `SpreadedSmileSection` adding a scalar `spread` to `underlying`.
    pub fn with_scalar_spread(underlying: Arc<dyn SmileSection>, spread: Real) -> Self {
        Self::new(underlying, Arc::new(SimpleQuote::new(spread)))
    }
}

impl SmileSection for SpreadedSmileSection {
    fn min_strike(&self) -> Rate {
        self.underlying.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.underlying.max_strike()
    }

    fn atm_level(&self) -> Option<Real> {
        self.underlying.atm_level()
    }

    fn exercise_date(&self) -> Option<Date> {
        self.underlying.exercise_date()
    }

    fn reference_date(&self) -> Option<Date> {
        self.underlying.reference_date()
    }

    fn exercise_time(&self) -> Time {
        self.underlying.exercise_time()
    }

    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn volatility_type(&self) -> VolatilityType {
        self.underlying.volatility_type()
    }

    fn shift(&self) -> Rate {
        self.underlying.shift()
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        Ok(self.underlying.volatility(strike)? + self.spread.value()?)
    }
}
