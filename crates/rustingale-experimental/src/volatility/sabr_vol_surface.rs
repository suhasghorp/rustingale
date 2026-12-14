//! SABR smiles around an at-the-money curve
//! (`ql/experimental/volatility/sabrvolsurface.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    QL_MAX_REAL, QL_MIN_REAL, QlError, Rate, Result, Spread, Time, Volatility, ql_require,
};
use rustingale_indexes::InterestRateIndex;
use rustingale_math::interpolations::{Extrapolator, Interpolator, Linear};
use rustingale_termstructures::volatility::{
    SabrInterpolatedSmileSection, SmileSection, VolatilityTermStructure,
};
use rustingale_termstructures::{TermStructure, date_from_time};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period};

use super::{BlackAtmVolCurve, BlackVolSurface, InterestRateVolSurface};

/// Initial alpha, beta, nu and rho of every fit.
const GUESS: [Option<f64>; 4] = [Some(0.025), Some(0.5), Some(0.3), Some(0.0)];

/// Surface that fits a SABR smile at each date to the at-the-money
/// volatility of a curve and to spreads over it (`QuantLib::SabrVolSurface`).
///
/// The spreads are interpolated linearly in time between the option tenors
/// and extrapolated. The smile's forward is the index's forecast, so dates
/// without fixing have no smile.
#[derive(Clone)]
pub struct SabrVolSurface {
    index: Arc<dyn InterestRateIndex>,
    atm_curve: Arc<dyn BlackAtmVolCurve>,
    atm_rate_spreads: Vec<Spread>,
    option_times: Vec<Time>,
    /// By option tenor, then by rate spread.
    vol_spreads: Vec<Vec<Volatility>>,
    extrapolate: bool,
}

impl std::fmt::Debug for SabrVolSurface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SabrVolSurface")
            .field("index", &self.index.name())
            .field("atm_rate_spreads", &self.atm_rate_spreads)
            .field("option_times", &self.option_times)
            .field("vol_spreads", &self.vol_spreads)
            .field("extrapolate", &self.extrapolate)
            .finish_non_exhaustive()
    }
}

impl SabrVolSurface {
    /// Surface for `index` around `atm_curve`, with `vol_spreads[i][j]` the
    /// volatility spread at `option_tenors[i]` and `atm_rate_spreads[j]` from
    /// the at-the-money rate.
    ///
    /// # Errors
    /// Returns an error if there are no tenors or fewer than two strikes, the
    /// strikes do not increase, the sizes differ, or the index cannot give
    /// the option dates.
    pub fn new(
        index: Arc<dyn InterestRateIndex>,
        atm_curve: Arc<dyn BlackAtmVolCurve>,
        option_tenors: &[Period],
        atm_rate_spreads: Vec<Spread>,
        vol_spreads: Vec<Vec<Volatility>>,
    ) -> Result<Self> {
        let strikes = atm_rate_spreads.len();
        ql_require!(!option_tenors.is_empty(), "no option tenors given");
        ql_require!(strikes > 1, "too few strikes ({strikes})");
        ql_require!(
            atm_rate_spreads.windows(2).all(|s| s[0] < s[1]),
            "non increasing strike spreads"
        );
        ql_require!(
            vol_spreads.len() == option_tenors.len(),
            "mismatch between number of option tenors ({}) and number of rows ({})",
            option_tenors.len(),
            vol_spreads.len()
        );
        for (i, row) in vol_spreads.iter().enumerate() {
            ql_require!(
                row.len() == strikes,
                "mismatch between number of strikes ({strikes}) and number of columns ({}) in \
                 row {}",
                row.len(),
                i + 1
            );
        }
        let mut surface = Self {
            index,
            atm_curve,
            atm_rate_spreads,
            option_times: Vec::new(),
            vol_spreads,
            extrapolate: false,
        };
        surface.option_times = option_tenors
            .iter()
            .map(|&tenor| {
                let date = surface.optionlet_date_from_tenor(tenor)?;
                Ok(surface.time_from_reference(date))
            })
            .collect::<Result<_>>()?;
        Ok(surface)
    }

    /// The at-the-money curve.
    pub fn atm_curve(&self) -> &Arc<dyn BlackAtmVolCurve> {
        &self.atm_curve
    }

    /// The volatility spreads at `date`, one for each rate spread.
    ///
    /// # Errors
    /// Returns an error if they cannot be interpolated.
    pub fn volatility_spreads(&self, date: Date) -> Result<Vec<Volatility>> {
        let t = self.time_from_reference(date);
        if let [only] = &self.vol_spreads[..] {
            return Ok(only.clone());
        }
        (0..self.atm_rate_spreads.len())
            .map(|j| {
                let column = self.vol_spreads.iter().map(|row| row[j]).collect();
                Linear
                    .interpolate(self.option_times.clone(), column)?
                    .value_with_extrapolation(t, true)
            })
            .collect()
    }

    /// The smile fitted at `date`.
    ///
    /// # Errors
    /// Returns an error if the index does not fix on `date` or the fit fails.
    pub fn sabr_section(&self, date: Date) -> Result<SabrInterpolatedSmileSection> {
        ql_require!(
            self.index.is_valid_fixing_date(date),
            "fixing date {date} is not valid"
        );
        SabrInterpolatedSmileSection::new(
            date,
            self.reference_date(),
            self.index.forecast_fixing(date)?,
            self.atm_rate_spreads.clone(),
            true,
            self.atm_curve.atm_vol(date, true)?,
            &self.volatility_spreads(date)?,
            GUESS,
            [false; 4],
            true,
            None,
            None,
            DayCounter::new(Actual365Fixed::new()),
            0.0,
        )
    }
}

impl BlackVolSurface for SabrVolSurface {
    /// The smile on the day nearest to `t`. C++ always rounds down, and for
    /// one date in seventeen takes the smile of the day before.
    fn smile_section_impl(&self, t: Time) -> Result<Arc<dyn SmileSection>> {
        let date = date_from_time(self, t)?;
        Ok(Arc::new(self.sabr_section(date).map_err(|e| {
            QlError::InvalidOperation(format!("no SABR smile on {date}: {e}"))
        })?))
    }
}

impl InterestRateVolSurface for SabrVolSurface {
    fn index(&self) -> &Arc<dyn InterestRateIndex> {
        &self.index
    }
}

impl Extrapolator for SabrVolSurface {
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

/// That of the at-the-money curve.
impl TermStructure for SabrVolSurface {
    fn day_counter(&self) -> &DayCounter {
        self.atm_curve.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.atm_curve.reference_date()
    }

    fn max_date(&self) -> Date {
        self.atm_curve.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.atm_curve.calendar()
    }

    fn max_time(&self) -> Time {
        self.atm_curve.max_time()
    }
}

impl VolatilityTermStructure for SabrVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn option_date_from_tenor(&self, p: Period) -> Result<Date> {
        self.optionlet_date_from_tenor(p)
    }
}
