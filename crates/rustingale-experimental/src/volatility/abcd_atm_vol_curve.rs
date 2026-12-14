//! At-the-money volatilities interpolated with an abcd function
//! (`ql/experimental/volatility/abcdatmvolcurve.{hpp,cpp}`).

use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, Rate, Real, Result, Time, Volatility, ql_require};
use rustingale_math::interpolations::{AbcdInterpolation, Extrapolator};
use rustingale_math::optimization::EndCriteriaType;
use rustingale_termstructures::volatility::VolatilityTermStructure;
use rustingale_termstructures::{TermStructure, TermStructureHeader};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};

use super::BlackAtmVolCurve;

/// Curve of at-the-money volatilities fitted by the average of an abcd
/// instantaneous volatility, with factors that correct it to the quotes
/// (`QuantLib::AbcdAtmVolCurve`).
///
/// The factors are interpolated linearly and stay flat before the first
/// fitted quote and after the last, where C++ cannot give a volatility at
/// all.
#[derive(Debug, Clone)]
pub struct AbcdAtmVolCurve {
    header: TermStructureHeader,
    convention: BusinessDayConvention,
    option_tenors: Vec<Period>,
    option_dates: Vec<Date>,
    option_times: Vec<Time>,
    fitted_tenors: Vec<Period>,
    interpolation: AbcdInterpolation,
    /// First and last times of the fit.
    fitted_range: (Time, Time),
}

impl AbcdAtmVolCurve {
    /// Curve through the `volatilities` of options expiring `option_tenors`
    /// after `reference_date`, of which the fit uses those `included`, or
    /// all.
    ///
    /// # Errors
    /// Returns an error if the sizes differ, the tenors do not increase, or
    /// the fit fails.
    pub fn new(
        reference_date: Date,
        calendar: Calendar,
        option_tenors: Vec<Period>,
        volatilities: &[Volatility],
        included: Option<&[bool]>,
        convention: BusinessDayConvention,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let n = option_tenors.len();
        ql_require!(n > 0, "empty option tenor vector");
        ql_require!(
            n == volatilities.len(),
            "mismatch between number of option tenors ({n}) and number of volatilities ({})",
            volatilities.len()
        );
        if let Some(included) = included {
            ql_require!(
                n == included.len(),
                "mismatch between number of option tenors ({n}) and number of inclusion's flags \
                 ({})",
                included.len()
            );
        }
        ql_require!(
            option_tenors[0] > Period::new(0, TimeUnit::Days),
            "negative first option tenor: {}",
            option_tenors[0]
        );
        for pair in option_tenors.windows(2) {
            ql_require!(
                pair[1] > pair[0],
                "non increasing option tenors: {}, {}",
                pair[0],
                pair[1]
            );
        }

        let option_dates = option_tenors
            .iter()
            .map(|&tenor| calendar.advance_period(reference_date, tenor, convention, false))
            .collect::<Result<Vec<_>>>()?;
        let option_times: Vec<Time> = option_dates
            .iter()
            .map(|&date| day_counter.year_fraction(reference_date, date))
            .collect();
        let is_included = |i: usize| included.is_none_or(|flags| flags[i]);
        let fitted: Vec<usize> = (0..n).filter(|&i| is_included(i)).collect();
        let (Some(&first), Some(&last)) = (fitted.first(), fitted.last()) else {
            return Err(rustingale_core::QlError::InvalidArgument(
                "no volatility included in the interpolation".into(),
            ));
        };
        let interpolation = AbcdInterpolation::new(
            fitted.iter().map(|&i| option_times[i]).collect(),
            fitted.iter().map(|&i| volatilities[i]).collect(),
            None,
            None,
            None,
            None,
            false,
            false,
            false,
            false,
            false,
            None,
            None,
        )?;
        Ok(Self {
            header: TermStructureHeader::from_reference_date(reference_date, calendar, day_counter),
            convention,
            fitted_tenors: fitted.iter().map(|&i| option_tenors[i]).collect(),
            fitted_range: (option_times[first], option_times[last]),
            option_tenors,
            option_dates,
            option_times,
            interpolation,
        })
    }

    /// The factors that correct the fit to each fitted quote.
    pub fn k(&self) -> &[Real] {
        self.interpolation.k()
    }

    /// The factor that corrects the fit at time `t`.
    ///
    /// # Errors
    /// Returns an error if `t` is not a number.
    pub fn k_at(&self, t: Time) -> Result<Real> {
        let (first, last) = self.fitted_range;
        if first < last {
            self.interpolation.k_at(t.clamp(first, last))
        } else {
            Ok(self.k()[0])
        }
    }

    /// Fitted `a`.
    pub const fn a(&self) -> Real {
        self.interpolation.a()
    }

    /// Fitted `b`.
    pub const fn b(&self) -> Real {
        self.interpolation.b()
    }

    /// Fitted `c`.
    pub const fn c(&self) -> Real {
        self.interpolation.c()
    }

    /// Fitted `d`.
    pub const fn d(&self) -> Real {
        self.interpolation.d()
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

    /// The option tenors.
    pub fn option_tenors(&self) -> &[Period] {
        &self.option_tenors
    }

    /// The option tenors used in the fit (C++ `optionTenorsInInterpolation`).
    pub fn fitted_option_tenors(&self) -> &[Period] {
        &self.fitted_tenors
    }

    /// The option dates.
    pub fn option_dates(&self) -> &[Date] {
        &self.option_dates
    }

    /// The times to the option dates.
    pub fn option_times(&self) -> &[Time] {
        &self.option_times
    }
}

impl BlackAtmVolCurve for AbcdAtmVolCurve {
    fn atm_vol_impl(&self, t: Time) -> Result<Volatility> {
        Ok(self.k_at(t)? * self.interpolation.value_with_extrapolation(t, true)?)
    }
}

impl Extrapolator for AbcdAtmVolCurve {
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

impl TermStructure for AbcdAtmVolCurve {
    fn day_counter(&self) -> &DayCounter {
        self.header.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.header.reference_date()
    }

    /// The last option date.
    fn max_date(&self) -> Date {
        self.option_dates[self.option_dates.len() - 1]
    }

    fn calendar(&self) -> &Calendar {
        self.header.calendar()
    }
}

impl VolatilityTermStructure for AbcdAtmVolCurve {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.convention
    }

    fn min_strike(&self) -> Rate {
        QL_MIN_REAL
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}
