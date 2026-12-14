//! Default curves with a stochastic, affine hazard rate
//! (`ql/experimental/credit/{onefactoraffinesurvival,interpolatedaffinehazardratecurve}.hpp`).

use std::sync::Arc;

use rustingale_core::{Probability, QlError, Rate, Real, Result, Size, Time, ql_require};
use rustingale_math::interpolations::{
    BackwardFlat, Extrapolator, Interpolation, Interpolator, Linear,
};
use rustingale_models::shortrate::OneFactorAffineModel;
use rustingale_termstructures::bootstrap::{
    BootstrapTraits, BootstrappableCurve, IterativeBootstrap,
};
use rustingale_termstructures::credit::{
    DefaultProbabilityHelper, DefaultProbabilityTermStructure,
    survival_probability_default_density_impl,
};
use rustingale_termstructures::termstructure::{TermStructure, TermStructureHeader};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter};

/// Value at the reference date before the bootstrap, as in the other curves.
const AVERAGE_HAZARD_RATE: Rate = 0.01;
/// First guess for the deterministic part.
const FIRST_GUESS: Rate = 0.0001;
/// Bounds of the deterministic part, which may be negative.
const BOUNDS: (Rate, Rate) = (-1.0, 1.0);

/// The survival probability up to `maturity` given survival and a hazard
/// rate of `rate` at `time`.
fn model_survival(
    model: &dyn OneFactorAffineModel,
    time: Time,
    maturity: Time,
    rate: Rate,
) -> Result<Probability> {
    model.discount_bond_rate(time, maturity, rate)
}

/// The model's hazard rate at the reference date.
fn initial_rate(model: &dyn OneFactorAffineModel) -> Result<Rate> {
    let dynamics = model.dynamics()?;
    Ok(dynamics.short_rate(0.0, dynamics.process().x0()))
}

/// Default curve whose hazard rate follows a one-factor affine model
/// (`QuantLib::OneFactorAffineSurvivalStructure`).
///
/// The survival probability is the model's discount factor. The hazard rate
/// and the default density are those of the survival probability; C++ returns
/// zero for both, since they are there the deterministic part that the
/// derived [`InterpolatedAffineHazardRateCurve`] adds.
#[derive(Clone)]
pub struct OneFactorAffineSurvivalCurve {
    header: TermStructureHeader,
    model: Arc<dyn OneFactorAffineModel>,
}

impl std::fmt::Debug for OneFactorAffineSurvivalCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OneFactorAffineSurvivalCurve")
            .field("reference_date", &self.header.reference_date())
            .finish_non_exhaustive()
    }
}

impl OneFactorAffineSurvivalCurve {
    /// The curve of `model`, starting at `reference_date`.
    pub fn new(
        model: Arc<dyn OneFactorAffineModel>,
        reference_date: Date,
        day_counter: DayCounter,
    ) -> Self {
        Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            model,
        }
    }

    /// The probability of surviving until `maturity` given survival and a
    /// hazard rate of `rate` at `time`.
    ///
    /// # Errors
    /// Returns an error if the times are negative or not in order, or the
    /// model cannot be evaluated.
    pub fn conditional_survival_probability(
        &self,
        time: Time,
        maturity: Time,
        rate: Rate,
    ) -> Result<Probability> {
        check_times(time, maturity)?;
        model_survival(self.model.as_ref(), time, maturity, rate)
    }
}

fn check_times(time: Time, maturity: Time) -> Result<()> {
    ql_require!(
        0.0 <= time && time <= maturity,
        "probability times ({time}, {maturity}) are negative or not in order"
    );
    Ok(())
}

macro_rules! header_term_structure {
    ([$($generics:tt)*] $name:ty, $max_date:expr) => {
        impl<$($generics)*> Extrapolator for $name {
            fn enable_extrapolation(&mut self) {
                self.header.enable_extrapolation();
            }

            fn disable_extrapolation(&mut self) {
                self.header.disable_extrapolation();
            }

            fn allows_extrapolation(&self) -> bool {
                self.header.allows_extrapolation()
            }
        }

        impl<$($generics)*> TermStructure for $name {
            fn day_counter(&self) -> &DayCounter {
                self.header.day_counter()
            }

            fn reference_date(&self) -> Date {
                self.header.reference_date()
            }

            fn max_date(&self) -> Date {
                $max_date(self)
            }

            fn calendar(&self) -> &Calendar {
                self.header.calendar()
            }
        }
    };
}

header_term_structure!([] OneFactorAffineSurvivalCurve, |_: &Self| Date::max_date());

impl DefaultProbabilityTermStructure for OneFactorAffineSurvivalCurve {
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        let model = self.model.as_ref();
        model_survival(model, 0.0, t, initial_rate(model)?)
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        survival_probability_default_density_impl(self, t)
    }
}

/// Default curve whose hazard rate is the sum of a deterministic part,
/// interpolated between dates, and one that follows a one-factor affine model
/// (`QuantLib::InterpolatedAffineHazardRateCurve`), as in the CIR++ model.
///
/// The deterministic part stays flat after the last date. It may be negative,
/// to fit market quotes below what the model gives on its own:
/// [`Self::bootstrapped`] does that. The hazard rate of the curve is the sum
/// of the two parts as seen from the reference date, where C++ returns only
/// the deterministic one, available here as
/// [`Self::deterministic_hazard_rate`].
///
/// The initial rate is that of the model's dynamics. C++ takes the square of
/// the initial value of its process, a remnant of when that of the
/// Cox-Ingersoll-Ross model was the root of the rate.
#[derive(Clone)]
pub struct InterpolatedAffineHazardRateCurve<I = BackwardFlat> {
    header: TermStructureHeader,
    model: Arc<dyn OneFactorAffineModel>,
    interpolator: I,
    dates: Vec<Date>,
    times: Vec<Time>,
    data: Vec<Rate>,
    max_date: Date,
    /// Of the deterministic part; on fewer points than there are dates while
    /// the curve is being bootstrapped.
    interpolation: Interpolation,
}

impl<I> std::fmt::Debug for InterpolatedAffineHazardRateCurve<I> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("InterpolatedAffineHazardRateCurve")
            .field("dates", &self.dates)
            .field("data", &self.data)
            .finish_non_exhaustive()
    }
}

impl<I: Interpolator + Clone + 'static> InterpolatedAffineHazardRateCurve<I> {
    /// The curve of `model` plus the deterministic `hazard_rates` on
    /// `dates`, the first of which is the reference date.
    ///
    /// # Errors
    /// Returns an error if the dates are not increasing, there are not as
    /// many rates, or there are too few for the interpolation.
    pub fn new(
        dates: Vec<Date>,
        hazard_rates: Vec<Rate>,
        day_counter: DayCounter,
        model: Arc<dyn OneFactorAffineModel>,
        interpolator: I,
    ) -> Result<Self> {
        ql_require!(
            dates.len() >= interpolator.required_points().max(1),
            "not enough input dates given"
        );
        ql_require!(
            hazard_rates.len() == dates.len(),
            "dates/data count mismatch"
        );
        ql_require!(
            dates.windows(2).all(|pair| pair[0] < pair[1]),
            "dates must be increasing"
        );
        let reference_date = dates[0];
        let times: Vec<Time> = dates
            .iter()
            .map(|&date| day_counter.year_fraction(reference_date, date))
            .collect();
        let interpolation = interpolator.interpolate(times.clone(), hazard_rates.clone())?;
        Ok(Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            model,
            interpolator,
            max_date: dates[dates.len() - 1],
            dates,
            times,
            data: hazard_rates,
            interpolation,
        })
    }

    /// The curve of `model` plus the deterministic part that reprices
    /// `helpers` (C++'s `PiecewiseDefaultCurve<AffineHazardRate, I>`).
    ///
    /// # Errors
    /// Returns an error if the bootstrap fails.
    pub fn bootstrapped(
        reference_date: Date,
        mut helpers: Vec<DefaultProbabilityHelper>,
        day_counter: DayCounter,
        model: Arc<dyn OneFactorAffineModel>,
        interpolator: I,
    ) -> Result<Self> {
        let mut curve = Self {
            header: TermStructureHeader::from_reference_date(
                reference_date,
                Calendar::new(NullCalendar::new()),
                day_counter,
            ),
            model,
            interpolator,
            dates: Vec::new(),
            times: Vec::new(),
            data: Vec::new(),
            max_date: reference_date,
            // replaced by the bootstrap
            interpolation: Linear.interpolate(vec![0.0, 1.0], vec![0.0, 0.0])?,
        };
        IterativeBootstrap::default().bootstrap_with_initial(
            &mut curve,
            &AffineHazardRateTraits,
            &mut helpers,
            false,
        )?;
        Ok(curve)
    }

    /// The dates between which the deterministic part is interpolated.
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// The deterministic hazard rate on each date.
    pub fn hazard_rates(&self) -> &[Rate] {
        &self.data
    }

    fn last(&self) -> usize {
        self.interpolation.x_values().len() - 1
    }

    /// The deterministic part of the hazard rate at `t`.
    ///
    /// # Errors
    /// Returns an error if it cannot be interpolated.
    pub fn deterministic_hazard_rate(&self, t: Time) -> Result<Rate> {
        let last = self.last();
        if t <= self.times[last] {
            self.interpolation.value_with_extrapolation(t, true)
        } else {
            Ok(self.data[last])
        }
    }

    /// The integral of the deterministic part up to `t`.
    fn integrated(&self, t: Time) -> Result<Real> {
        if t == 0.0 {
            return Ok(0.0);
        }
        let last = self.last();
        let end = self.times[last];
        Ok(self
            .interpolation
            .primitive_with_extrapolation(t.min(end), true)?
            + self.data[last] * (t - end).max(0.0))
    }

    /// The probability of surviving until `maturity` given survival and a
    /// stochastic part of the hazard rate of `rate` at `time`.
    ///
    /// # Errors
    /// Returns an error if the times are negative or not in order, or the
    /// model cannot be evaluated.
    pub fn conditional_survival_probability(
        &self,
        time: Time,
        maturity: Time,
        rate: Rate,
    ) -> Result<Probability> {
        check_times(time, maturity)?;
        let deterministic = self.integrated(maturity)? - self.integrated(time)?;
        Ok((-deterministic).exp() * model_survival(self.model.as_ref(), time, maturity, rate)?)
    }
}

header_term_structure!(
    [I: Interpolator + Clone + 'static] InterpolatedAffineHazardRateCurve<I>,
    |curve: &Self| curve.max_date
);

impl<I: Interpolator + Clone + 'static> DefaultProbabilityTermStructure
    for InterpolatedAffineHazardRateCurve<I>
{
    fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
        self.conditional_survival_probability(0.0, t, initial_rate(self.model.as_ref())?)
    }

    fn default_density_impl(&self, t: Time) -> Result<Real> {
        survival_probability_default_density_impl(self, t)
    }
}

impl<I: Interpolator + Clone + 'static> BootstrappableCurve
    for InterpolatedAffineHazardRateCurve<I>
{
    type Target = dyn DefaultProbabilityTermStructure;

    fn as_target(&self) -> &Self::Target {
        self
    }

    fn accuracy(&self) -> Real {
        1.0e-12
    }

    fn interpolator_is_global(&self) -> bool {
        self.interpolator.is_global()
    }

    fn interpolator_required_points(&self) -> Size {
        self.interpolator.required_points()
    }

    fn dates(&self) -> &[Date] {
        &self.dates
    }

    fn times(&self) -> &[Time] {
        &self.times
    }

    fn data(&self) -> &[Real] {
        &self.data
    }

    fn set_grid(&mut self, dates: Vec<Date>, times: Vec<Time>, data: Vec<Real>) {
        self.dates = dates;
        self.times = times;
        self.data = data;
    }

    fn set_data_at(&mut self, i: usize, value: Real) {
        self.data[i] = value;
    }

    fn data_mut(&mut self) -> &mut [Real] {
        &mut self.data
    }

    fn set_max_date(&mut self, max_date: Date) {
        self.max_date = max_date;
    }

    fn setup_prefix_interpolation(&mut self, len: usize, use_linear_fallback: bool) -> Result<()> {
        let x = self.times[..len].to_vec();
        let y = self.data[..len].to_vec();
        self.interpolation = if use_linear_fallback {
            Linear.interpolate_without_update(x, y)?
        } else {
            self.interpolator.interpolate_without_update(x, y)?
        };
        Ok(())
    }

    fn update_interpolation(&mut self) -> Result<()> {
        let len = self.interpolation.x_values().len();
        self.interpolation.set_y_values(self.data[..len].to_vec())?;
        self.interpolation.update()
    }
}

/// Bootstraps the deterministic part of an affine hazard rate
/// (`QuantLib::AffineHazardRate`).
#[derive(Debug, Clone, Copy, Default)]
struct AffineHazardRateTraits;

impl<I: Interpolator + Clone + 'static> BootstrapTraits<InterpolatedAffineHazardRateCurve<I>>
    for AffineHazardRateTraits
{
    fn initial_date(&self, curve: &InterpolatedAffineHazardRateCurve<I>) -> Date {
        curve.reference_date()
    }

    fn initial_value(&self, _curve: &InterpolatedAffineHazardRateCurve<I>) -> Real {
        AVERAGE_HAZARD_RATE
    }

    fn guess(
        &self,
        i: usize,
        curve: &InterpolatedAffineHazardRateCurve<I>,
        valid_data: bool,
        _first_alive_helper: usize,
    ) -> Result<Real> {
        if valid_data {
            return curve.data.get(i).copied().ok_or_else(|| {
                QlError::InvalidOperation(format!("no value at the pillar {i} of the curve"))
            });
        }
        if i == 1 {
            return Ok(FIRST_GUESS);
        }
        curve.deterministic_hazard_rate(curve.times[i])
    }

    fn min_value_after(
        &self,
        _i: usize,
        _curve: &InterpolatedAffineHazardRateCurve<I>,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        BOUNDS.0
    }

    fn max_value_after(
        &self,
        _i: usize,
        _curve: &InterpolatedAffineHazardRateCurve<I>,
        _valid_data: bool,
        _first_alive_helper: usize,
    ) -> Real {
        BOUNDS.1
    }

    fn update_guess(&self, data: &mut [Real], rate: Real, i: usize) {
        data[i] = rate;
        if i == 1 {
            data[0] = rate;
        }
    }

    fn max_iterations(&self) -> Size {
        30
    }
}
