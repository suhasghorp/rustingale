//! Base swaption volatility cube trait, ATM strike provider abstraction, and
//! interpolated swaption volatility cube matching
//! `ql/termstructures/volatility/swaption/swaptionvolcube.{hpp,cpp}` and
//! `ql/termstructures/volatility/swaption/interpolatedswaptionvolatilitycube.{hpp,cpp}`.

use crate::termstructure::TermStructure;
use crate::volatility::smile_section::SmileSection;
use crate::volatility::smiles::InterpolatedSmileSection;
use crate::volatility::swaption::structure::{
    DiscreteSwaptionGrid, SwaptionVolatilityDiscrete, SwaptionVolatilityStructure,
};
use crate::volatility::vol_term_structure::{VolatilityTermStructure, VolatilityType};
use rustingale_core::{
    Integer, Natural, QL_MAX_REAL, QlError, Quote, Rate, Real, Result, Rounding, Size, Spread,
    Time, Volatility, ql_require,
};
use rustingale_math::interpolations::{
    Bilinear, Extrapolator, Interpolation2D, Interpolator2D, Linear,
};
use rustingale_math::matrix::Matrix;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::sync::{Arc, RwLock};

/// Decoupled ATM forward swap rate provider for swaption volatility cubes.
///
/// Allows `rustingale-termstructures` cubes to obtain ATM swap strikes and short/long swap-index
/// conventions without introducing a crate dependency on `rustingale-indexes`.
pub trait SwaptionAtmStrikeProvider: Send + Sync {
    /// Returns the at-the-money forward swap rate for `(option_date, swap_tenor)`.
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate>;

    /// Returns the swap length (in years) for `(option_date, swap_tenor)`.
    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<Time>;

    /// Returns the short swap tenor cutoff separating short- and long-tenor swap conventions.
    fn short_swap_tenor(&self) -> Period;

    /// Adjusts an approximate `option_date` to a valid fixing date for `swap_tenor`.
    ///
    /// Defaults to returning `option_date` unchanged.
    fn adjust_option_date(&self, option_date: Date, _swap_tenor: Period) -> Date {
        option_date
    }
}

/// Base interface for swaption volatility cubes (`QuantLib::SwaptionVolatilityCube`).
pub trait SwaptionVolatilityCube: SwaptionVolatilityDiscrete {
    /// Returns the ATM forward swap rate for `(option_date, swap_tenor)`.
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate>;

    /// Returns the ATM forward swap rate for `(option_tenor, swap_tenor)`.
    fn atm_strike_tenor(&self, option_tenor: Period, swap_tenor: Period) -> Result<Rate> {
        let option_date = self.option_date_from_tenor(option_tenor)?;
        self.atm_strike(option_date, swap_tenor)
    }

    /// Returns the underlying ATM volatility term structure.
    fn atm_vol(&self) -> &Arc<dyn SwaptionVolatilityStructure>;

    /// Returns the strike spreads relative to the ATM forward rate.
    fn strike_spreads(&self) -> &[Spread];

    /// Returns the quoted volatility spreads grid `(n_option_tenors * n_swap_tenors) x n_strikes`.
    fn vol_spreads(&self) -> &[Vec<Arc<dyn Quote>>];

    /// Returns the ATM strike provider.
    fn atm_strike_provider(&self) -> &Arc<dyn SwaptionAtmStrikeProvider>;

    /// Returns whether smile calibration weights strikes by Black vega.
    fn vega_weighted_smile_fit(&self) -> bool;
}

/// Shared data and validation for swaption volatility cube implementations.
#[derive(Clone)]
pub(crate) struct SwaptionVolatilityCubeData {
    pub(crate) atm_vol: Arc<dyn SwaptionVolatilityStructure>,
    pub(crate) discrete: DiscreteSwaptionGrid,
    pub(crate) strike_spreads: Vec<Spread>,
    pub(crate) vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
    pub(crate) atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
    pub(crate) vega_weighted_smile_fit: bool,
    pub(crate) extrapolate: bool,
}

impl SwaptionVolatilityCubeData {
    #[expect(clippy::too_many_arguments, reason = "internal unified constructor")]
    pub(crate) fn new(
        atm_vol: Arc<dyn SwaptionVolatilityStructure>,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        strike_spreads: &[Spread],
        vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
        atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
        vega_weighted_smile_fit: bool,
        required_strikes: Size,
    ) -> Result<Self> {
        let n_strikes = strike_spreads.len();
        ql_require!(
            n_strikes >= required_strikes,
            "too few strikes ({n_strikes}) required are at least {required_strikes}"
        );
        for (i, w) in strike_spreads.windows(2).enumerate() {
            ql_require!(
                w[0] < w[1],
                "non increasing strike spreads: index {} is {}, index {} is {}",
                i,
                w[0],
                i + 1,
                w[1]
            );
        }

        let discrete = DiscreteSwaptionGrid::from_tenors(
            option_tenors,
            swap_tenors,
            atm_vol.reference_date(),
            atm_vol.calendar(),
            atm_vol.business_day_convention(),
            atm_vol.day_counter(),
        )?;

        let n_sections = discrete.option_tenors.len() * discrete.swap_tenors.len();
        ql_require!(!vol_spreads.is_empty(), "empty vol spreads matrix");
        ql_require!(
            n_sections == vol_spreads.len(),
            "mismatch between number of option tenors * swap tenors ({n_sections}) and number of rows ({})",
            vol_spreads.len()
        );
        for (i, row) in vol_spreads.iter().enumerate() {
            ql_require!(
                n_strikes == row.len(),
                "mismatch between number of strikes ({n_strikes}) and number of columns ({}) in row {i}",
                row.len()
            );
        }

        Ok(Self {
            atm_vol,
            discrete,
            strike_spreads: strike_spreads.to_vec(),
            vol_spreads,
            atm_provider,
            vega_weighted_smile_fit,
            extrapolate: false,
        })
    }
}

#[derive(Debug, Clone)]
struct InterpolatedCubeCache {
    snapshot: Vec<u64>,
    matrices: Vec<Matrix>,
    interpolators: Vec<Interpolation2D>,
}

/// Interpolated swaption volatility cube ("fit-later, interpolate-early")
/// (`QuantLib::InterpolatedSwaptionVolatilityCube`).
///
/// Bilinearly interpolates the market volatility spreads across `(swap_length, option_time)`
/// for each strike spread offset and builds a linear [`InterpolatedSmileSection`].
#[derive(Clone)]
pub struct InterpolatedSwaptionVolatilityCube {
    cube: SwaptionVolatilityCubeData,
    cache: Arc<RwLock<InterpolatedCubeCache>>,
}

impl std::fmt::Debug for InterpolatedSwaptionVolatilityCube {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedSwaptionVolatilityCube")
            .field("reference_date", &self.cube.atm_vol.reference_date())
            .field("option_dates", &self.cube.discrete.option_dates)
            .field("swap_tenors", &self.cube.discrete.swap_tenors)
            .field("strike_spreads", &self.cube.strike_spreads)
            .finish_non_exhaustive()
    }
}

impl InterpolatedSwaptionVolatilityCube {
    /// Creates an `InterpolatedSwaptionVolatilityCube` from an ATM volatility structure,
    /// tenor grids, strike spreads, volatility spread quotes, and an [`SwaptionAtmStrikeProvider`].
    pub fn new(
        atm_vol: Arc<dyn SwaptionVolatilityStructure>,
        option_tenors: &[Period],
        swap_tenors: &[Period],
        strike_spreads: &[Spread],
        vol_spreads: Vec<Vec<Arc<dyn Quote>>>,
        atm_provider: Arc<dyn SwaptionAtmStrikeProvider>,
        vega_weighted_smile_fit: bool,
    ) -> Result<Self> {
        let cube = SwaptionVolatilityCubeData::new(
            atm_vol,
            option_tenors,
            swap_tenors,
            strike_spreads,
            vol_spreads,
            atm_provider,
            vega_weighted_smile_fit,
            2,
        )?;
        let cache = Self::build_cache(&cube)?;
        Ok(Self {
            cube,
            cache: Arc::new(RwLock::new(cache)),
        })
    }

    fn current_snapshot(cube: &SwaptionVolatilityCubeData) -> Result<Vec<u64>> {
        let mut snap = Vec::with_capacity(cube.vol_spreads.len() * cube.strike_spreads.len());
        for row in &cube.vol_spreads {
            for q in row {
                snap.push(q.value()?.to_bits());
            }
        }
        Ok(snap)
    }

    fn build_cache(cube: &SwaptionVolatilityCubeData) -> Result<InterpolatedCubeCache> {
        let n_strikes = cube.strike_spreads.len();
        let n_opt = cube.discrete.option_times.len();
        let n_swap = cube.discrete.swap_lengths.len();

        let mut snapshot = Vec::with_capacity(n_strikes * n_opt * n_swap);
        let mut matrices = vec![Matrix::zeros(n_opt, n_swap); n_strikes];

        for j in 0..n_opt {
            for k in 0..n_swap {
                let row = &cube.vol_spreads[j * n_swap + k];
                for i in 0..n_strikes {
                    let v = row[i].value()?;
                    snapshot.push(v.to_bits());
                    matrices[i][(j, k)] = v;
                }
            }
        }
        // Reorder snapshot cleanly to match current_snapshot order (row-major by vol_spreads).
        snapshot.clear();
        for row in &cube.vol_spreads {
            for q in row {
                snapshot.push(q.value()?.to_bits());
            }
        }

        let mut interpolators = Vec::with_capacity(n_strikes);
        for mat in &matrices {
            let mut interp = Bilinear.interpolate(
                cube.discrete.swap_lengths.clone(),
                cube.discrete.option_times.clone(),
                mat.clone(),
            )?;
            interp.enable_extrapolation();
            interpolators.push(interp);
        }

        Ok(InterpolatedCubeCache {
            snapshot,
            matrices,
            interpolators,
        })
    }

    fn with_cache<T>(&self, f: impl FnOnce(&InterpolatedCubeCache) -> Result<T>) -> Result<T> {
        let snap = Self::current_snapshot(&self.cube)?;
        {
            let guard = self
                .cache
                .read()
                .map_err(|_| QlError::InvalidOperation("cube cache rwlock poisoned".into()))?;
            if guard.snapshot == snap {
                return f(&guard);
            }
        }
        let new_cache = Self::build_cache(&self.cube)?;
        let mut guard = self
            .cache
            .write()
            .map_err(|_| QlError::InvalidOperation("cube cache rwlock poisoned".into()))?;
        *guard = new_cache;
        f(&guard)
    }

    /// Returns the volatility spread matrix for the `i`-th strike spread.
    pub fn vol_spreads_matrix(&self, i: Size) -> Result<Matrix> {
        self.with_cache(|c| {
            c.matrices.get(i).cloned().ok_or_else(|| {
                QlError::OutOfRange(format!(
                    "strike spread index ({i}) out of bounds ({})",
                    c.matrices.len()
                ))
            })
        })
    }
}

impl Extrapolator for InterpolatedSwaptionVolatilityCube {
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

impl TermStructure for InterpolatedSwaptionVolatilityCube {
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

impl VolatilityTermStructure for InterpolatedSwaptionVolatilityCube {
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

impl SwaptionVolatilityStructure for InterpolatedSwaptionVolatilityCube {
    fn max_swap_tenor(&self) -> Period {
        self.cube.atm_vol.max_swap_tenor()
    }

    fn as_discrete(&self) -> Option<&dyn SwaptionVolatilityDiscrete> {
        Some(self)
    }

    fn volatility_type(&self) -> VolatilityType {
        self.cube.atm_vol.volatility_type()
    }

    fn smile_section_date_impl(
        &self,
        option_date: Date,
        swap_tenor: Period,
    ) -> Result<Arc<dyn SmileSection>> {
        let atm_forward = self.atm_strike(option_date, swap_tenor)?;
        let atm_vol = self
            .cube
            .atm_vol
            .volatility(option_date, swap_tenor, atm_forward, true)?;
        let option_time = self.time_from_reference(option_date);
        let exercise_time_sqrt = option_time.sqrt();
        let length = self.swap_length(swap_tenor)?;

        let n_strikes = self.cube.strike_spreads.len();
        let mut strikes = Vec::with_capacity(n_strikes);
        let mut std_devs = Vec::with_capacity(n_strikes);

        self.with_cache(|c| {
            for (i, &spread_k) in self.cube.strike_spreads.iter().enumerate() {
                strikes.push(atm_forward + spread_k);
                let vol_spread =
                    c.interpolators[i].value_with_extrapolation(length, option_time, true)?;
                std_devs.push(exercise_time_sqrt * (atm_vol + vol_spread));
            }
            Ok(())
        })?;

        let shift = self
            .cube
            .atm_vol
            .shift_time_length(option_time, length, true)?;

        Ok(Arc::new(InterpolatedSmileSection::from_time(
            option_time,
            strikes,
            &std_devs,
            Some(atm_forward),
            &Linear,
            DayCounter::new(Actual365Fixed::new()),
            self.volatility_type(),
            shift,
            false,
        )?))
    }

    fn smile_section_impl(
        &self,
        option_time: Time,
        swap_length: Time,
    ) -> Result<Arc<dyn SmileSection>> {
        let option_date = self.cube.discrete.option_date_from_time(option_time)?;
        let months = Rounding::closest(0).round(swap_length * 12.0) as Integer;
        let swap_tenor = Period::new(months, TimeUnit::Months);
        let adjusted_date = self
            .cube
            .atm_provider
            .adjust_option_date(option_date, swap_tenor);
        self.smile_section_date_impl(adjusted_date, swap_tenor)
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

    fn volatility_impl(
        &self,
        option_time: Time,
        swap_length: Time,
        strike: Rate,
    ) -> Result<Volatility> {
        self.smile_section_impl(option_time, swap_length)?
            .volatility(strike)
    }

    fn shift_impl(&self, option_time: Time, swap_length: Time) -> Result<Real> {
        self.cube
            .atm_vol
            .shift_time_length(option_time, swap_length, true)
    }
}

impl SwaptionVolatilityDiscrete for InterpolatedSwaptionVolatilityCube {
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

impl SwaptionVolatilityCube for InterpolatedSwaptionVolatilityCube {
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
