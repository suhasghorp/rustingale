//! Local volatility surface calibrated point by point
//! (`ql/termstructures/volatility/equityfx/gridmodellocalvolsurface.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, Size, Time, Volatility, ql_require};
use rustingale_math::Array;
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::matrix::Matrix;
use rustingale_math::optimization::{Constraint, PositiveConstraint};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{
    BlackVarianceSurfaceExtrapolation, FixedLocalVolSurface, LocalVolTermStructure,
    VolatilityTermStructure,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};

use crate::calibration::{
    CalibratedModel, CalibratedModelBase, CalibrationResult, ConstantParameter,
};

/// Local volatility surface whose values on a grid of dates and strikes are
/// the parameters of a model (`QuantLib::GridModelLocalVolSurface`).
///
/// Every value starts at 1 and must be positive. The parameters go strike by
/// strike, and within a strike date by date. Between the grid points the
/// surface is a [`FixedLocalVolSurface`].
#[derive(Debug, Clone)]
pub struct GridModelLocalVolSurface {
    base: CalibratedModelBase,
    reference_date: Date,
    times: Vec<Time>,
    strikes: Vec<Vec<Real>>,
    day_counter: DayCounter,
    lower_extrapolation: BlackVarianceSurfaceExtrapolation,
    upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    local_vol: FixedLocalVolSurface,
}

impl GridModelLocalVolSurface {
    /// Surface on `dates`, with one vector of `strikes` for each date, all
    /// of one length. (C++ extrapolates both sides at a constant unless told
    /// otherwise.)
    ///
    /// # Errors
    /// Returns an error if the dates or the strikes are empty or not
    /// sorted, or if there is not one strike vector for each date, all of
    /// the same length.
    pub fn new(
        reference_date: Date,
        dates: &[Date],
        strikes: Vec<Vec<Real>>,
        day_counter: DayCounter,
        lower_extrapolation: BlackVarianceSurfaceExtrapolation,
        upper_extrapolation: BlackVarianceSurfaceExtrapolation,
    ) -> Result<Self> {
        let rows = strikes.first().map_or(0, Vec::len);
        ql_require!(rows > 0, "at least one strike required");
        ql_require!(
            strikes.iter().all(|slice| slice.len() == rows),
            "strike vectors must have the same dimension"
        );
        let times: Vec<Time> = dates
            .iter()
            .map(|&date| day_counter.year_fraction(reference_date, date))
            .collect();
        let arguments = (0..rows * times.len())
            .map(|_| {
                Ok(
                    ConstantParameter::with_value(1.0, Arc::new(PositiveConstraint))?
                        .into_parameter(),
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let base = CalibratedModelBase::from_arguments(arguments);
        let local_vol = FixedLocalVolSurface::from_times_and_strikes(
            reference_date,
            &times,
            strikes.clone(),
            values_on_grid(&base, rows, times.len()),
            day_counter.clone(),
            lower_extrapolation,
            upper_extrapolation,
        )?;
        Ok(Self {
            base,
            reference_date,
            times,
            strikes,
            day_counter,
            lower_extrapolation,
            upper_extrapolation,
            local_vol,
        })
    }

    /// The calibration state.
    pub const fn calibration_base(&self) -> &CalibratedModelBase {
        &self.base
    }
}

/// The parameters as a matrix of strikes by dates.
fn values_on_grid(base: &CalibratedModelBase, rows: Size, columns: Size) -> Matrix {
    let mut values = Matrix::zeros(rows, columns);
    for (k, argument) in base.arguments().iter().enumerate() {
        values[(k / columns, k % columns)] = argument.value(0.0);
    }
    values
}

impl CalibratedModel for GridModelLocalVolSurface {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        let extrapolate = self.local_vol.allows_extrapolation();
        self.local_vol = FixedLocalVolSurface::from_times_and_strikes(
            self.reference_date,
            &self.times,
            self.strikes.clone(),
            values_on_grid(&self.base, self.strikes[0].len(), self.times.len()),
            self.day_counter.clone(),
            self.lower_extrapolation,
            self.upper_extrapolation,
        )?;
        if extrapolate {
            self.local_vol.enable_extrapolation();
        }
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl Extrapolator for GridModelLocalVolSurface {
    fn enable_extrapolation(&mut self) {
        self.local_vol.enable_extrapolation();
    }

    fn disable_extrapolation(&mut self) {
        self.local_vol.disable_extrapolation();
    }

    fn allows_extrapolation(&self) -> bool {
        self.local_vol.allows_extrapolation()
    }
}

impl TermStructure for GridModelLocalVolSurface {
    fn day_counter(&self) -> &DayCounter {
        self.local_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.local_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.local_vol.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.local_vol.calendar()
    }
}

impl VolatilityTermStructure for GridModelLocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.local_vol.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.local_vol.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.local_vol.max_strike()
    }
}

impl LocalVolTermStructure for GridModelLocalVolSurface {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        self.local_vol.local_vol_impl(t, strike)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::calibration::{CalibrationHelper, calibrate_model};
    use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
    use rustingale_time::Month;
    use rustingale_time::daycounters::Actual365Fixed;
    use std::sync::RwLock;

    fn surface() -> GridModelLocalVolSurface {
        let today = Date::new(5, Month::July, 2014).unwrap();
        GridModelLocalVolSurface::new(
            today,
            &[today + 365, today + 730],
            vec![vec![80.0, 100.0, 120.0], vec![70.0, 100.0, 130.0]],
            DayCounter::new(Actual365Fixed::new()),
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        )
        .unwrap()
    }

    #[test]
    fn parameters_are_the_values_on_the_grid() {
        let mut surface = surface();
        assert_eq!(surface.params().as_slice(), &[1.0; 6]);
        let params: Array = [0.30, 0.31, 0.20, 0.21, 0.25, 0.26].into_iter().collect();
        assert!(surface.constraint_test(&params));
        surface.set_params(&params).unwrap();
        for (t, strike, expected) in [
            (1.0, 80.0, 0.30),
            (2.0, 70.0, 0.31),
            (1.0, 100.0, 0.20),
            (2.0, 130.0, 0.26),
            (1.0, 60.0, 0.30),   // constant beyond the strikes
            (1.5, 100.0, 0.205), // linear in time
            (1.0, 110.0, 0.225), // and in the strike
        ] {
            let vol = surface.local_vol_time(t, strike, true).unwrap();
            assert!((vol - expected).abs() < 1e-14, "{t} {strike}: {vol}");
        }
        let negative: Array = [0.30, 0.31, -0.20, 0.21, 0.25, 0.26].into_iter().collect();
        assert!(!surface.constraint_test(&negative));
    }

    #[test]
    fn strikes_must_match_the_dates() {
        let today = Date::new(5, Month::July, 2014).unwrap();
        let build = |strikes| {
            GridModelLocalVolSurface::new(
                today,
                &[today + 365, today + 730],
                strikes,
                DayCounter::new(Actual365Fixed::new()),
                BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
                BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            )
        };
        assert!(build(vec![]).is_err());
        assert!(build(vec![vec![80.0, 100.0]]).is_err());
        assert!(build(vec![vec![80.0, 100.0], vec![80.0]]).is_err());
    }

    /// A local volatility to calibrate to.
    struct Point {
        surface: Arc<RwLock<GridModelLocalVolSurface>>,
        t: Time,
        strike: Real,
        market: Volatility,
    }

    impl CalibrationHelper for Point {
        fn calibration_error(&mut self) -> Result<Real> {
            Ok(self.model_value()? - self.market)
        }

        fn model_value(&self) -> Result<Real> {
            self.surface
                .read()
                .unwrap()
                .local_vol_time(self.t, self.strike, true)
        }

        fn market_value(&self) -> Real {
            self.market
        }

        fn implied_volatility(
            &self,
            target_value: Real,
            _accuracy: Real,
            _max_evaluations: Size,
            _min_vol: Volatility,
            _max_vol: Volatility,
        ) -> Result<Volatility> {
            Ok(target_value)
        }

        fn black_price(&self, volatility: Volatility) -> Result<Real> {
            Ok(volatility)
        }
    }

    #[test]
    fn calibrates_to_local_volatilities() {
        let mut model = Arc::new(RwLock::new(surface()));
        let target = |t: Time, k: Real| 0.2 + 0.01 * t + 1e-5 * (k - 100.0).powi(2);
        let grid = [(1.0, [80.0, 100.0, 120.0]), (2.0, [70.0, 100.0, 130.0])];
        let mut points: Vec<Point> = grid
            .into_iter()
            .flat_map(|(t, strikes)| strikes.map(|strike| (t, strike)))
            .map(|(t, strike)| Point {
                surface: Arc::clone(&model),
                t,
                strike,
                market: target(t, strike),
            })
            .collect();
        calibrate_model(
            &mut model,
            &mut points,
            &mut LevenbergMarquardt::new(1e-10, 1e-10, 1e-10, false),
            &EndCriteria::with_all(500, 50, 1e-10, 1e-10, 1e-10).unwrap(),
            None,
            &[],
            &[],
        )
        .unwrap();
        let params = model.read().unwrap().params();
        for (k, &value) in params.iter().enumerate() {
            let (t, strikes) = grid[k % 2];
            let expected = target(t, strikes[k / 2]);
            assert!((value - expected).abs() < 1e-8, "{k}: {value}, {expected}");
        }
    }
}
