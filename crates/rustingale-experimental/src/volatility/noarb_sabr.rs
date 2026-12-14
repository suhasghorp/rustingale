//! No-arbitrage SABR smiles fitted to quotes, and the swaption cube made of
//! them
//! (`ql/experimental/volatility/{noarbsabrinterpolatedsmilesection,noarbsabrswaptionvolatilitycube}.{hpp,cpp}`).

use std::sync::{Arc, Mutex};

use rustingale_core::{Rate, Real, Result, Size, Time, Volatility, ql_require};
use rustingale_math::interpolations::{NoArbSabrInterpolation, NoArbSabrSmileSection};
use rustingale_math::optimization::{EndCriteria, EndCriteriaType, OptimizationMethod};
use rustingale_termstructures::VolatilityType;
use rustingale_termstructures::volatility::SmileSection;
use rustingale_termstructures::volatility::swaption::{
    XabrCalibrationResult, XabrCubeModel, XabrSwaptionVolatilityCube,
};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};

/// How to fit a no-arbitrage SABR smile. Parameters are in the order alpha,
/// beta, nu, rho.
#[derive(Clone)]
pub struct NoArbSabrFit {
    /// Where to start from.
    pub initial_parameters: [Real; 4],
    /// Which parameters to leave as they are (none).
    pub is_fixed: [bool; 4],
    /// Whether to weight the errors by vega (yes).
    pub vega_weighted: bool,
    /// When to stop; `None` is the interpolation's own criteria.
    pub end_criteria: Option<EndCriteria>,
    /// How to minimize; `None` is Levenberg-Marquardt.
    pub method: Option<Arc<Mutex<dyn OptimizationMethod>>>,
}

impl std::fmt::Debug for NoArbSabrFit {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NoArbSabrFit")
            .field("initial_parameters", &self.initial_parameters)
            .field("is_fixed", &self.is_fixed)
            .field("vega_weighted", &self.vega_weighted)
            .field("end_criteria", &self.end_criteria)
            .finish_non_exhaustive()
    }
}

impl NoArbSabrFit {
    /// Fit from `initial_parameters`, with C++'s defaults.
    pub const fn new(initial_parameters: [Real; 4]) -> Self {
        Self {
            initial_parameters,
            is_fixed: [false; 4],
            vega_weighted: true,
            end_criteria: None,
            method: None,
        }
    }

    /// Leaves the parameters flagged as they are.
    #[must_use]
    pub const fn with_fixed(mut self, is_fixed: [bool; 4]) -> Self {
        self.is_fixed = is_fixed;
        self
    }

    fn interpolation(
        &self,
        strikes: Vec<Rate>,
        volatilities: Vec<Volatility>,
        exercise_time: Time,
        forward: Rate,
    ) -> Result<NoArbSabrInterpolation> {
        let [alpha, beta, nu, rho] = self.initial_parameters;
        let mut interpolation = NoArbSabrInterpolation::new(
            strikes,
            volatilities,
            exercise_time,
            forward,
            Some(alpha),
            Some(beta),
            Some(nu),
            Some(rho),
            self.is_fixed[0],
            self.is_fixed[1],
            self.is_fixed[2],
            self.is_fixed[3],
            self.vega_weighted,
            self.end_criteria,
            self.method.clone(),
            0.0020,
            false,
            50,
            0.0,
        )?;
        interpolation.update()?;
        Ok(interpolation)
    }
}

/// No-arbitrage SABR smile fitted to quoted volatilities
/// (`QuantLib::NoArbSabrInterpolatedSmileSection`).
#[derive(Debug, Clone)]
pub struct NoArbSabrInterpolatedSmileSection {
    exercise_date: Date,
    reference_date: Date,
    exercise_time: Time,
    day_counter: DayCounter,
    strikes: Vec<Rate>,
    interpolation: NoArbSabrInterpolation,
}

impl NoArbSabrInterpolatedSmileSection {
    /// Smile for options on `forward` exercised on `exercise_date`, fitted to
    /// the `volatilities` at increasing `strikes`. Time is counted from
    /// `reference_date` on Actual/365 (Fixed).
    ///
    /// # Errors
    /// Returns an error if the exercise is not after the reference date, the
    /// sizes differ, or the fit fails.
    pub fn new(
        exercise_date: Date,
        reference_date: Date,
        forward: Rate,
        strikes: &[Rate],
        volatilities: &[Volatility],
        fit: &NoArbSabrFit,
    ) -> Result<Self> {
        ql_require!(
            exercise_date > reference_date,
            "exercise date ({exercise_date}) must be after reference date ({reference_date})"
        );
        ql_require!(
            strikes.len() == volatilities.len() && !strikes.is_empty(),
            "{} strikes and {} volatilities given",
            strikes.len(),
            volatilities.len()
        );
        let day_counter = DayCounter::new(Actual365Fixed::new());
        let exercise_time = day_counter.year_fraction(reference_date, exercise_date);
        Ok(Self {
            exercise_date,
            reference_date,
            exercise_time,
            day_counter,
            strikes: strikes.to_vec(),
            interpolation: fit.interpolation(
                strikes.to_vec(),
                volatilities.to_vec(),
                exercise_time,
                forward,
            )?,
        })
    }

    /// Smile given by `volatility_spreads` over `atm_volatility` at
    /// `strike_spreads` from the forward (C++ `hasFloatingStrikes`).
    ///
    /// # Errors
    /// As [`new`](Self::new).
    pub fn from_spreads(
        exercise_date: Date,
        reference_date: Date,
        forward: Rate,
        atm_volatility: Volatility,
        strike_spreads: &[Rate],
        volatility_spreads: &[Volatility],
        fit: &NoArbSabrFit,
    ) -> Result<Self> {
        let strikes: Vec<Rate> = strike_spreads.iter().map(|s| forward + s).collect();
        let volatilities: Vec<Volatility> = volatility_spreads
            .iter()
            .map(|s| atm_volatility + s)
            .collect();
        Self::new(
            exercise_date,
            reference_date,
            forward,
            &strikes,
            &volatilities,
            fit,
        )
    }

    /// Fitted alpha.
    pub fn alpha(&self) -> Real {
        self.interpolation.alpha()
    }

    /// Fitted beta.
    pub fn beta(&self) -> Real {
        self.interpolation.beta()
    }

    /// Fitted nu.
    pub fn nu(&self) -> Real {
        self.interpolation.nu()
    }

    /// Fitted rho.
    pub fn rho(&self) -> Real {
        self.interpolation.rho()
    }

    /// Root mean square error of the fit.
    pub const fn rms_error(&self) -> Option<Real> {
        self.interpolation.rms_error()
    }

    /// Greatest error of the fit.
    pub const fn max_error(&self) -> Option<Real> {
        self.interpolation.max_error()
    }

    /// Why the fit ended.
    pub const fn end_criteria(&self) -> EndCriteriaType {
        self.interpolation.end_criteria()
    }
}

impl SmileSection for NoArbSabrInterpolatedSmileSection {
    /// The first strike.
    fn min_strike(&self) -> Rate {
        self.strikes[0]
    }

    /// The last strike.
    fn max_strike(&self) -> Rate {
        self.strikes[self.strikes.len() - 1]
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.interpolation.forward())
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
        &self.day_counter
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.interpolation.value_with_extrapolation(strike, true)
    }
}

/// The no-arbitrage SABR model for a swaption cube
/// (`QuantLib::SwaptionVolCubeNoArbSabrModel`).
#[derive(Debug, Clone, Copy, Default)]
pub struct NoArbSabrCubeModel;

/// Swaption volatility cube with no-arbitrage SABR smiles
/// (`QuantLib::NoArbSabrSwaptionVolatilityCube`).
pub type NoArbSabrSwaptionVolatilityCube = XabrSwaptionVolatilityCube<NoArbSabrCubeModel>;

impl XabrCubeModel for NoArbSabrCubeModel {
    type Section = NoArbSabrSmileSection;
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
        _volatility_type: VolatilityType,
    ) -> Result<XabrCalibrationResult> {
        ql_require!(
            guess.len() >= Self::N_PARAMS && is_fixed.len() >= Self::N_PARAMS,
            "the no-arbitrage SABR model has {} parameters, but {} guesses and {} flags were given",
            Self::N_PARAMS,
            guess.len(),
            is_fixed.len()
        );
        let mut interpolation = NoArbSabrInterpolation::new(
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
        )?;
        interpolation.update()?;
        Ok(XabrCalibrationResult {
            params: vec![
                interpolation.alpha(),
                interpolation.beta(),
                interpolation.nu(),
                interpolation.rho(),
            ],
            rms_error: interpolation.rms_error().unwrap_or(0.0),
            max_error: interpolation.max_error().unwrap_or(0.0),
            weights: interpolation.interpolation_weights().to_vec(),
            end_criteria: interpolation.end_criteria(),
        })
    }

    fn create_smile_section(
        option_time: Time,
        forward: Rate,
        params: &[Real],
        shift: Real,
        volatility_type: VolatilityType,
    ) -> Result<Self::Section> {
        NoArbSabrSmileSection::new(option_time, forward, params, shift, volatility_type)
    }
}
