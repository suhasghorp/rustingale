//! Discrete-dividend step condition
//! (`ql/methods/finitedifferences/utilities/fdmdividendhandler.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::Dividend;
use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::interpolations::LinearInterpolation;
use rustingale_methods::finitedifferences::{FdmMesher, StepCondition};
use rustingale_time::{Date, DayCounter};

/// Shifts the solution by each discrete dividend on its payment time
/// (`QuantLib::FdmDividendHandler`): the value at spot `S` becomes the value at
/// `S - D` (floored at the grid's lowest spot), interpolated linearly along the
/// equity direction.
pub struct FdmDividendHandler {
    /// Grid spots along the equity direction.
    x: Vec<Real>,
    dividend_times: Vec<Time>,
    dividend_dates: Vec<Date>,
    dividends: Vec<Real>,
    mesher: Arc<dyn FdmMesher>,
    equity_direction: Size,
}

impl std::fmt::Debug for FdmDividendHandler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmDividendHandler")
            .field("dividend_times", &self.dividend_times)
            .field("dividends", &self.dividends)
            .field("equity_direction", &self.equity_direction)
            .finish_non_exhaustive()
    }
}

impl FdmDividendHandler {
    /// Handler for `schedule`, with times measured from `reference_date` by
    /// `day_counter`, on the `ln S` coordinate `equity_direction` of `mesher`.
    ///
    /// # Errors
    /// Returns an error if a dividend amount cannot be computed.
    pub fn new(
        schedule: &[Arc<dyn Dividend>],
        mesher: Arc<dyn FdmMesher>,
        reference_date: Date,
        day_counter: &DayCounter,
        equity_direction: Size,
    ) -> Result<Self> {
        let dividends = schedule
            .iter()
            .map(|d| d.amount(reference_date))
            .collect::<Result<Vec<_>>>()?;
        let dividend_dates: Vec<Date> = schedule.iter().map(|d| d.date()).collect();
        let dividend_times = dividend_dates
            .iter()
            .map(|&d| day_counter.year_fraction(reference_date, d))
            .collect();
        let layout = mesher.layout();
        let locations = mesher.locations(equity_direction);
        let spacing = layout.spacing()[equity_direction];
        let x = (0..layout.dim()[equity_direction])
            .map(|i| locations[i * spacing].exp())
            .collect();
        Ok(Self {
            x,
            dividend_times,
            dividend_dates,
            dividends,
            mesher,
            equity_direction,
        })
    }

    /// Payment times.
    #[must_use]
    pub fn dividend_times(&self) -> &[Time] {
        &self.dividend_times
    }

    /// Payment dates.
    #[must_use]
    pub fn dividend_dates(&self) -> &[Date] {
        &self.dividend_dates
    }

    /// Amounts.
    #[must_use]
    pub fn dividends(&self) -> &[Real] {
        &self.dividends
    }
}

impl StepCondition for FdmDividendHandler {
    /// Applies the dividend paid exactly at `t`, if any, along every line of the
    /// equity direction. (C++ handles 1-D and 2-D meshes correctly but, on 3-D and
    /// higher, visits only the lines through the other coordinates' zeros.)
    fn apply_to(&self, a: &mut Array, t: Time) -> Result<()> {
        #[allow(
            clippy::float_cmp,
            reason = "stopping times are compared against exact dividend grid times"
        )]
        let Some(k) = self.dividend_times.iter().position(|&d| d == t) else {
            return Ok(());
        };
        let dividend = self.dividends[k];
        let layout = self.mesher.layout();
        let x_spacing = layout.spacing()[self.equity_direction];
        let n = self.x.len();
        let shifted: Vec<Real> = self
            .x
            .iter()
            .map(|&s| self.x[0].max(s - dividend))
            .collect();
        for iter in layout {
            if iter.coordinates()[self.equity_direction] != 0 {
                continue;
            }
            let base = iter.index();
            let line: Vec<Real> = (0..n).map(|i| a[base + i * x_spacing]).collect();
            let interp = LinearInterpolation::new(self.x.clone(), line)?;
            for (i, &s) in shifted.iter().enumerate() {
                a[base + i * x_spacing] = interp.value_with_extrapolation(s, true)?;
            }
        }
        Ok(())
    }
}
