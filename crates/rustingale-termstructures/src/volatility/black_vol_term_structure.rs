//! Black volatility term-structure traits matching
//! `ql/termstructures/volatility/equityfx/blackvoltermstructure.{hpp,cpp}`.

use crate::volatility::smile_section::SmileSection;
use crate::volatility::vol_term_structure::VolatilityTermStructure;
use rustingale_core::{Rate, Real, Result, Time, Volatility, ql_require};
use rustingale_time::{Date, DayCounter};
use std::sync::Arc;

/// Black-volatility term structure (`QuantLib::BlackVolTermStructure`).
///
/// Volatilities are expressed on an annual basis.
pub trait BlackVolTermStructure: VolatilityTermStructure {
    /// Calculates Black total variance at time `t` and `strike`.
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real>;

    /// Calculates Black volatility at time `t` and `strike`.
    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility>;

    /// Returns the at-the-money level at time `t`, if known.
    fn atm_level(&self, _t: Time) -> Option<Real> {
        None
    }

    /// Returns spot Black volatility for `maturity` date and `strike`.
    fn black_vol(&self, maturity: Date, strike: Real, extrapolate: bool) -> Result<Volatility> {
        self.check_range(maturity, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        let t = self.time_from_reference(maturity);
        self.black_vol_impl(t, strike)
    }

    /// Returns spot Black volatility for `maturity` time and `strike`.
    fn black_vol_time(
        &self,
        maturity: Time,
        strike: Real,
        extrapolate: bool,
    ) -> Result<Volatility> {
        self.check_range_time(maturity, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.black_vol_impl(maturity, strike)
    }

    /// Returns spot Black variance for `maturity` date and `strike`.
    fn black_variance(&self, maturity: Date, strike: Real, extrapolate: bool) -> Result<Real> {
        self.check_range(maturity, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        let t = self.time_from_reference(maturity);
        self.black_variance_impl(t, strike)
    }

    /// Returns spot Black variance for `maturity` time and `strike`.
    fn black_variance_time(&self, maturity: Time, strike: Real, extrapolate: bool) -> Result<Real> {
        self.check_range_time(maturity, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        self.black_variance_impl(maturity, strike)
    }

    /// Returns forward Black volatility between `date1` and `date2` at `strike`.
    fn black_forward_vol(
        &self,
        date1: Date,
        date2: Date,
        strike: Real,
        extrapolate: bool,
    ) -> Result<Volatility> {
        ql_require!(date1 <= date2, "{date1} later than {date2}");
        self.check_range(date2, extrapolate)?;
        let time1 = self.time_from_reference(date1);
        let time2 = self.time_from_reference(date2);
        self.black_forward_vol_time(time1, time2, strike, extrapolate)
    }

    /// Returns forward Black volatility between `time1` and `time2` at `strike`.
    #[expect(
        clippy::float_cmp,
        reason = "exact time1 == time2 check matching QuantLib C++"
    )]
    fn black_forward_vol_time(
        &self,
        time1: Time,
        time2: Time,
        strike: Real,
        extrapolate: bool,
    ) -> Result<Volatility> {
        ql_require!(time1 <= time2, "{time1} later than {time2}");
        self.check_range_time(time2, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        if time2 == time1 {
            if time1 == 0.0 {
                let epsilon = 1.0e-5;
                let var = self.black_variance_impl(epsilon, strike)?;
                ql_require!(
                    var.is_finite() && var >= -1e-15,
                    "negative or non-finite Black variance ({var}) at strike {strike}"
                );
                Ok((var.max(0.0) / epsilon).sqrt())
            } else {
                let epsilon = 1.0e-5_f64.min(time1);
                let var1 = self.black_variance_impl(time1 - epsilon, strike)?;
                let var2 = self.black_variance_impl(time1 + epsilon, strike)?;
                ql_require!(var2 >= var1, "variances must be non-decreasing");
                Ok(((var2 - var1) / (2.0 * epsilon)).sqrt())
            }
        } else {
            let var1 = self.black_variance_impl(time1, strike)?;
            let var2 = self.black_variance_impl(time2, strike)?;
            ql_require!(var2 >= var1, "variances must be non-decreasing");
            Ok(((var2 - var1) / (time2 - time1)).sqrt())
        }
    }

    /// Returns forward Black variance between `date1` and `date2` at `strike`.
    fn black_forward_variance(
        &self,
        date1: Date,
        date2: Date,
        strike: Real,
        extrapolate: bool,
    ) -> Result<Real> {
        ql_require!(date1 <= date2, "{date1} later than {date2}");
        self.check_range(date2, extrapolate)?;
        let time1 = self.time_from_reference(date1);
        let time2 = self.time_from_reference(date2);
        self.black_forward_variance_time(time1, time2, strike, extrapolate)
    }

    /// Returns forward Black variance between `time1` and `time2` at `strike`.
    fn black_forward_variance_time(
        &self,
        time1: Time,
        time2: Time,
        strike: Real,
        extrapolate: bool,
    ) -> Result<Real> {
        ql_require!(time1 <= time2, "{time1} later than {time2}");
        self.check_range_time(time2, extrapolate)?;
        self.check_strike(strike, extrapolate)?;
        let v1 = self.black_variance_impl(time1, strike)?;
        let v2 = self.black_variance_impl(time2, strike)?;
        ql_require!(v2 >= v1, "variances must be non-decreasing");
        Ok(v2 - v1)
    }
}

/// Adapter trait for volatility-based Black surfaces (`QuantLib::BlackVolatilityTermStructure`).
pub trait BlackVolatilityTermStructure: BlackVolTermStructure {}

/// Adapter trait for variance-based Black surfaces (`QuantLib::BlackVarianceTermStructure`).
pub trait BlackVarianceTermStructure: BlackVolTermStructure {}

/// Shared `black_variance_impl` helper for volatility-based Black surfaces.
#[inline]
pub fn black_volatility_variance_impl<T: BlackVolTermStructure + ?Sized>(
    ts: &T,
    t: Time,
    strike: Real,
) -> Result<Real> {
    let vol = ts.black_vol_impl(t, strike)?;
    Ok(vol * vol * t)
}

/// Shared `black_vol_impl` helper for variance-based Black surfaces.
#[inline]
pub fn black_variance_vol_impl<T: BlackVolTermStructure + ?Sized>(
    ts: &T,
    t: Time,
    strike: Real,
) -> Result<Volatility> {
    let non_zero_maturity = if t == 0.0 { 0.00001 } else { t };
    let var = ts.black_variance_impl(non_zero_maturity, strike)?;
    let normalized = var / non_zero_maturity;
    ql_require!(
        normalized.is_finite() && normalized >= -1e-15,
        "negative or non-finite Black variance ({var}) at t={t}, strike={strike}"
    );
    Ok(normalized.max(0.0).sqrt())
}

/// Adapter exposing any `Arc<dyn BlackVolTermStructure>` slice at time `t` as a [`SmileSection`].
#[derive(Clone)]
pub struct BlackVolSmileSection {
    vol: Arc<dyn BlackVolTermStructure>,
    exercise_time: Time,
}

impl std::fmt::Debug for BlackVolSmileSection {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackVolSmileSection")
            .field("exercise_time", &self.exercise_time)
            .finish_non_exhaustive()
    }
}

impl BlackVolSmileSection {
    /// Creates a [`SmileSection`] slice of `vol` at `maturity` date.
    pub fn from_date(
        vol: Arc<dyn BlackVolTermStructure>,
        maturity: Date,
        extrapolate: bool,
    ) -> Result<Self> {
        vol.check_range(maturity, extrapolate)?;
        let exercise_time = vol.time_from_reference(maturity);
        Ok(Self { vol, exercise_time })
    }

    /// Creates a [`SmileSection`] slice of `vol` at `maturity` time.
    pub fn from_time(
        vol: Arc<dyn BlackVolTermStructure>,
        maturity: Time,
        extrapolate: bool,
    ) -> Result<Self> {
        vol.check_range_time(maturity, extrapolate)?;
        Ok(Self {
            vol,
            exercise_time: maturity,
        })
    }
}

impl SmileSection for BlackVolSmileSection {
    fn min_strike(&self) -> Rate {
        self.vol.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.vol.max_strike()
    }

    fn atm_level(&self) -> Option<Real> {
        self.vol.atm_level(self.exercise_time)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        self.vol.day_counter()
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        self.vol.black_vol_time(self.exercise_time, strike, true)
    }
}
