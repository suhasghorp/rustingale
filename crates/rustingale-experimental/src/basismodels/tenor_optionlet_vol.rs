//! Caplet volatilities for another index tenor
//! (`ql/experimental/basismodels/tenoroptionletvts.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Integer, Rate, Real, Result, Time, Volatility, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_math::interpolations::{Extrapolator, Interpolation};
use rustingale_termstructures::{
    OptionletVolatilityStructure, SmileSection, TermStructure, VolatilityTermStructure,
    VolatilityType, date_from_time,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Schedule,
    TimeUnit,
};

/// The correlation between forward rates of the base tenor
/// (`QuantLib::TenorOptionletVTS::CorrelationStructure`).
pub trait CorrelationStructure: Send + Sync {
    /// The correlation between the rates starting at `start1` and `start2`.
    ///
    /// # Errors
    /// Returns an error if a time is outside the structure's range.
    fn correlation(&self, start1: Time, start2: Time) -> Result<Real>;
}

/// The correlation `rho_inf + (1 - rho_inf) exp(-beta |start2 - start1|)`,
/// with parameters depending on the first start
/// (`QuantLib::TenorOptionletVTS::TwoParameterCorrelation`).
#[derive(Debug, Clone)]
pub struct TwoParameterCorrelation {
    rho_inf: Interpolation,
    beta: Interpolation,
}

impl TwoParameterCorrelation {
    /// The correlation with the given long-term level and decay.
    pub const fn new(rho_inf: Interpolation, beta: Interpolation) -> Self {
        Self { rho_inf, beta }
    }
}

impl CorrelationStructure for TwoParameterCorrelation {
    fn correlation(&self, start1: Time, start2: Time) -> Result<Real> {
        let rho_inf = self.rho_inf.value(start1)?;
        let beta = self.beta.value(start1)?;
        Ok(rho_inf + (1.0 - rho_inf) * (-beta * (start2 - start1).abs()).exp())
    }
}

/// Normal caplet volatilities for an index, from those for an index of
/// shorter tenor (`QuantLib::TenorOptionletVTS`).
///
/// The long rate is taken as linear in the short rates it spans, with a
/// constant spread; its volatility follows from theirs and their
/// correlations.
///
/// Forward rates are forecast as of the base structure's reference date.
///
/// Deviation: the strike range of a smile section is that where every base
/// section is in its own range; C++ shifts the range of the first by the
/// difference in rates.
#[derive(Clone)]
pub struct TenorOptionletVolatility {
    base_vol: Arc<dyn OptionletVolatilityStructure>,
    base_index: Arc<IborIndex>,
    target_index: Arc<IborIndex>,
    correlation: Arc<dyn CorrelationStructure>,
    extrapolate: bool,
}

impl std::fmt::Debug for TenorOptionletVolatility {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TenorOptionletVolatility")
            .field("reference_date", &self.base_vol.reference_date())
            .field("base_index", &self.base_index.name())
            .field("target_index", &self.target_index.name())
            .finish_non_exhaustive()
    }
}

impl TenorOptionletVolatility {
    /// The volatilities for `target_index`, given those for `base_index`.
    ///
    /// # Errors
    /// Returns an error unless the target tenor is a multiple of the base
    /// one.
    pub fn new(
        base_vol: Arc<dyn OptionletVolatilityStructure>,
        base_index: Arc<IborIndex>,
        target_index: Arc<IborIndex>,
        correlation: Arc<dyn CorrelationStructure>,
    ) -> Result<Self> {
        let periods_per_year = |index: &IborIndex| -> Result<Integer> {
            let frequency = index.tenor().frequency()?;
            ql_require!(
                frequency as Integer > 0 && frequency != Frequency::OtherFrequency,
                "tenor {} of {} does not divide the year",
                index.tenor(),
                index.name()
            );
            Ok(frequency as Integer)
        };
        ql_require!(
            periods_per_year(&base_index)? % periods_per_year(&target_index)? == 0,
            "base index frequency must be a multiple of target tenor frequency"
        );
        Ok(Self {
            base_vol,
            base_index,
            target_index,
            correlation,
            extrapolate: false,
        })
    }

    fn section(&self, exercise_date: Date, option_time: Time) -> Result<TenorOptionletSection> {
        let (base, target) = (&*self.base_index, &*self.target_index);
        let reference_date = self.reference_date();
        let calendar = base.fixing_calendar();
        let fixing_days = base.fixing_days() as Integer;
        let effective_date = calendar.advance(
            exercise_date,
            fixing_days,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let maturity_date = calendar.advance_period(
            effective_date,
            target.tenor(),
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        let schedule = Schedule::new(
            effective_date,
            maturity_date,
            base.tenor(),
            calendar.clone(),
            BusinessDayConvention::ModifiedFollowing,
            BusinessDayConvention::Unadjusted,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;
        let target_rate = target.fixing(exercise_date, reference_date, false)?;
        let target_tau = target
            .day_counter()
            .year_fraction(effective_date, maturity_date);
        let rates = schedule
            .dates()
            .windows(2)
            .map(|period| {
                let (start, end) = (period[0], period[1]);
                let fixing_date = calendar.advance(
                    start,
                    -fixing_days,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                let tau = base.day_counter().year_fraction(start, end);
                let rate = base.fixing(fixing_date, reference_date, false)?;
                Ok(BaseRate {
                    start: self.time_from_reference(start),
                    rate,
                    weight: tau / target_tau * (1.0 + target_tau * target_rate)
                        / (1.0 + tau * rate),
                    smile: self.base_vol.smile_section(fixing_date, true)?,
                })
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(TenorOptionletSection {
            exercise_time: option_time,
            day_counter: self.day_counter().clone(),
            correlation: Arc::clone(&self.correlation),
            total_weight: rates.iter().map(|r| r.weight).sum(),
            rates,
            target_rate,
        })
    }
}

impl Extrapolator for TenorOptionletVolatility {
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

impl TermStructure for TenorOptionletVolatility {
    fn day_counter(&self) -> &DayCounter {
        self.base_vol.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base_vol.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base_vol.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.base_vol.calendar()
    }
}

impl VolatilityTermStructure for TenorOptionletVolatility {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.base_vol.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.base_vol.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.base_vol.max_strike()
    }
}

impl OptionletVolatilityStructure for TenorOptionletVolatility {
    /// The smile at the date `option_time` from the reference date, which
    /// must be a fixing date of both indexes.
    fn smile_section_impl(&self, option_time: Time) -> Result<Arc<dyn SmileSection>> {
        let date = date_from_time(self, option_time)?;
        Ok(Arc::new(self.section(date, option_time)?))
    }

    fn smile_section_date_impl(&self, option_date: Date) -> Result<Arc<dyn SmileSection>> {
        let time = self.time_from_reference(option_date);
        Ok(Arc::new(self.section(option_date, time)?))
    }

    fn volatility_impl(&self, option_time: Time, strike: Rate) -> Result<Volatility> {
        self.smile_section_impl(option_time)?.volatility(strike)
    }

    fn volatility_date_impl(&self, option_date: Date, strike: Rate) -> Result<Volatility> {
        self.smile_section_date_impl(option_date)?
            .volatility(strike)
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }
}

/// A short rate spanned by the long one.
struct BaseRate {
    start: Time,
    rate: Rate,
    /// The derivative of the long rate by this one.
    weight: Real,
    smile: Arc<dyn SmileSection>,
}

struct TenorOptionletSection {
    exercise_time: Time,
    day_counter: DayCounter,
    correlation: Arc<dyn CorrelationStructure>,
    rates: Vec<BaseRate>,
    total_weight: Real,
    target_rate: Rate,
}

impl TenorOptionletSection {
    /// The strike on the long rate corresponding to `base_strike` on `base`.
    fn target_strike(&self, base: &BaseRate, base_strike: Rate) -> Rate {
        self.target_rate + self.total_weight * (base_strike - base.rate)
    }
}

impl SmileSection for TenorOptionletSection {
    fn min_strike(&self) -> Rate {
        self.rates
            .iter()
            .map(|r| self.target_strike(r, r.smile.min_strike()))
            .fold(Rate::NEG_INFINITY, Rate::max)
    }

    fn max_strike(&self) -> Rate {
        self.rates
            .iter()
            .map(|r| self.target_strike(r, r.smile.max_strike()))
            .fold(Rate::INFINITY, Rate::min)
    }

    fn atm_level(&self) -> Option<Real> {
        Some(self.target_rate)
    }

    fn exercise_time(&self) -> Time {
        self.exercise_time
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn volatility_type(&self) -> VolatilityType {
        VolatilityType::Normal
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        let contributions = self
            .rates
            .iter()
            .map(|r| {
                let base_strike = r.rate + (strike - self.target_rate) / self.total_weight;
                let vol = r
                    .smile
                    .volatility_for_type(base_strike, VolatilityType::Normal, 0.0)?;
                Ok((r.start, r.weight * vol))
            })
            .collect::<Result<Vec<_>>>()?;
        let mut variance = 0.0;
        for (i, &(start1, vol1)) in contributions.iter().enumerate() {
            variance += vol1 * vol1;
            for &(start2, vol2) in &contributions[i + 1..] {
                variance += 2.0 * self.correlation.correlation(start1, start2)? * vol1 * vol2;
            }
        }
        ql_require!(
            variance >= 0.0,
            "negative variance ({variance}): the correlations are not consistent"
        );
        Ok(variance.sqrt())
    }
}
