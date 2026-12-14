//! Internal helper for interpolated curves matching `ql/termstructures/interpolatedcurve.hpp`.

use rustingale_core::{Real, Result, Time, close, ql_require};
use rustingale_math::interpolations::{Interpolation, Interpolator};
use rustingale_time::{Date, DayCounter};

/// Shared grid + interpolation storage for interpolated yield and inflation curves.
#[derive(Debug, Clone)]
pub(crate) struct InterpolatedCurveData {
    pub(crate) dates: Vec<Date>,
    pub(crate) times: Vec<Time>,
    pub(crate) data: Vec<Real>,
    pub(crate) interpolation: Interpolation,
    pub(crate) max_date_override: Option<Date>,
    /// The interpolator's type name, for engines that accept some
    /// interpolations only.
    pub(crate) interpolator: &'static str,
}

impl InterpolatedCurveData {
    /// Computes strictly increasing times from `dates` relative to `reference_date`,
    /// validating date ordering and distinctness under `day_counter`.
    pub(crate) fn setup_times(
        dates: &[Date],
        reference_date: Date,
        day_counter: &DayCounter,
    ) -> Result<Vec<Time>> {
        ql_require!(!dates.is_empty(), "at least one date required");
        let mut times = Vec::with_capacity(dates.len());
        times.push(day_counter.year_fraction(reference_date, dates[0]));
        for i in 1..dates.len() {
            ql_require!(
                dates[i] > dates[i - 1],
                "dates not sorted: {} passed after {}",
                dates[i],
                dates[i - 1]
            );
            let t = day_counter.year_fraction(reference_date, dates[i]);
            ql_require!(
                !close(t, times[i - 1]),
                "two passed dates ({} and {}) correspond to the same time under this curve's day count convention ({})",
                dates[i - 1],
                dates[i],
                day_counter
            );
            times.push(t);
        }
        Ok(times)
    }

    /// Constructs a validated `InterpolatedCurveData` from `dates`, `times`, `data`, and `interpolator`.
    pub(crate) fn build(
        dates: Vec<Date>,
        times: Vec<Time>,
        data: Vec<Real>,
        interpolator: &impl Interpolator,
    ) -> Result<Self> {
        let interpolation = interpolator.interpolate(times.clone(), data.clone())?;
        Ok(Self {
            dates,
            times,
            data,
            interpolation,
            max_date_override: None,
            interpolator: std::any::type_name_of_val(interpolator),
        })
    }

    /// Returns the effective maximum date (`max_date_override` if set, otherwise the last pillar date).
    #[inline]
    pub(crate) fn max_date(&self) -> Date {
        self.max_date_override
            .unwrap_or_else(|| self.dates[self.dates.len() - 1])
    }

    /// Whether the curve interpolates with `I`.
    pub(crate) fn interpolates_with<I>(&self) -> bool {
        self.interpolator == std::any::type_name::<I>()
    }

    /// The pillar dates if the curve interpolates with `I`.
    pub(crate) fn dates_if_interpolated_with<I>(&self) -> Option<Vec<Date>> {
        self.interpolates_with::<I>().then(|| self.dates.clone())
    }

    /// Returns `(date, value)` node pairs.
    pub(crate) fn nodes(&self) -> Vec<(Date, Real)> {
        self.dates
            .iter()
            .copied()
            .zip(self.data.iter().copied())
            .collect()
    }
}
