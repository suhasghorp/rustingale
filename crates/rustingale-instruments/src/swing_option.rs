//! Swing option (`ql/instruments/vanillaswingoption.{hpp,cpp}`).

use rustingale_core::{
    Payoff, PlainVanillaPayoff, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, Time,
    VanillaForwardPayoff, ql_require,
};
use rustingale_time::{Date, DayCounter, Exercise};

const SECONDS_PER_DAY: Size = 24 * 3600;

/// Exercise at a set of dates, each with a time of day
/// (`QuantLib::SwingExercise`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SwingExercise {
    exercise: Exercise,
    seconds: Vec<Size>,
}

impl SwingExercise {
    /// Exercise at the start of each of the `dates`.
    ///
    /// # Errors
    /// Returns an error if there are no dates or they are not increasing.
    pub fn new(dates: Vec<Date>) -> Result<Self> {
        let seconds = vec![0; dates.len()];
        Self::with_seconds(dates, seconds)
    }

    /// Exercise `seconds[i]` seconds into `dates[i]`.
    ///
    /// # Errors
    /// Returns an error if there are no dates, the lengths differ, a number
    /// of seconds exceeds a day or the times are not increasing.
    pub fn with_seconds(dates: Vec<Date>, seconds: Vec<Size>) -> Result<Self> {
        ql_require!(
            dates.len() == seconds.len(),
            "dates and seconds must have the same size"
        );
        ql_require!(
            seconds.iter().all(|&s| s < SECONDS_PER_DAY),
            "a date can not have more than 24*3600 seconds"
        );
        ql_require!(
            dates
                .iter()
                .zip(&seconds)
                .is_sorted_by(|first, second| first < second),
            "date times must be sorted"
        );
        Ok(Self {
            exercise: Exercise::bermudan(dates, false)?,
            seconds,
        })
    }

    /// Exercise every `step` seconds from the start of `from` to the end of
    /// `to`.
    ///
    /// Deviation: steps longer than a day are respected; C++ moves on by one
    /// day at most.
    ///
    /// # Errors
    /// Returns an error if `step` is zero or `to` is before `from`.
    pub fn every(from: Date, to: Date, step: Size) -> Result<Self> {
        ql_require!(step > 0, "step size must be positive");
        let (mut date, mut second) = (from, 0);
        let (mut dates, mut seconds) = (Vec::new(), Vec::new());
        while date <= to {
            dates.push(date);
            seconds.push(second);
            second += step;
            let days = i32::try_from(second / SECONDS_PER_DAY);
            second %= SECONDS_PER_DAY;
            // a step beyond the calendar's range ends the schedule
            let Some(days) = days.ok().filter(|&days| days <= to - date) else {
                break;
            };
            date += days;
        }
        Self::with_seconds(dates, seconds)
    }

    /// The exercise dates as a Bermudan exercise, without the times of day.
    #[must_use]
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// The exercise dates.
    #[must_use]
    pub fn dates(&self) -> &[Date] {
        self.exercise.dates()
    }

    /// The seconds into each date.
    #[must_use]
    pub fn seconds(&self) -> &[Size] {
        &self.seconds
    }

    /// The exercise times from `reference_date`.
    ///
    /// # Errors
    /// Returns an error if a date is before `reference_date`.
    pub fn exercise_times(
        &self,
        day_counter: &DayCounter,
        reference_date: Date,
    ) -> Result<Vec<Time>> {
        self.dates()
            .iter()
            .zip(&self.seconds)
            .map(|(&date, &seconds)| {
                let t = day_counter.year_fraction(reference_date, date);
                ql_require!(t >= 0.0, "exercise dates must not contain past date");
                if seconds == 0 {
                    return Ok(t);
                }
                let day = day_counter.year_fraction(reference_date, date + 1) - t;
                Ok(t + day * seconds as Real / SECONDS_PER_DAY as Real)
            })
            .collect()
    }
}

/// What a swing option pays at each exercise.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SwingPayoff {
    /// A forward's payoff: an exercise can cost money.
    Forward(VanillaForwardPayoff),
    /// An option's payoff.
    Striked(StrikedPayoff),
}

impl SwingPayoff {
    /// The payoff at the underlying's `price`.
    #[must_use]
    pub fn value(&self, price: Real) -> Real {
        match self {
            Self::Forward(payoff) => payoff.value(price),
            Self::Striked(payoff) => payoff.value(price),
        }
    }

    /// The strike.
    #[must_use]
    pub fn strike(&self) -> Real {
        match self {
            Self::Forward(payoff) => payoff.strike(),
            Self::Striked(payoff) => payoff.strike(),
        }
    }
}

impl From<VanillaForwardPayoff> for SwingPayoff {
    fn from(payoff: VanillaForwardPayoff) -> Self {
        Self::Forward(payoff)
    }
}

impl From<StrikedPayoff> for SwingPayoff {
    fn from(payoff: StrikedPayoff) -> Self {
        Self::Striked(payoff)
    }
}

impl From<PlainVanillaPayoff> for SwingPayoff {
    fn from(payoff: PlainVanillaPayoff) -> Self {
        Self::Striked(payoff.into())
    }
}

/// Option to exercise a payoff several times, at most once on each date
/// (`QuantLib::VanillaSwingOption`). Its results are
/// [`crate::OptionResults`].
#[derive(Debug, Clone, PartialEq)]
pub struct VanillaSwingOption {
    payoff: SwingPayoff,
    exercise: SwingExercise,
    min_exercise_rights: Size,
    max_exercise_rights: Size,
}

impl VanillaSwingOption {
    /// Option that must be exercised at least `min_exercise_rights` times
    /// and can be at most `max_exercise_rights` times.
    ///
    /// # Errors
    /// Returns an error unless `min <= max`, `max` is positive and there are
    /// at least `max` dates.
    pub fn new(
        payoff: impl Into<SwingPayoff>,
        exercise: SwingExercise,
        min_exercise_rights: Size,
        max_exercise_rights: Size,
    ) -> Result<Self> {
        ql_require!(
            min_exercise_rights <= max_exercise_rights,
            "minimum number of exercises ({min_exercise_rights}) exceeds the maximum \
             ({max_exercise_rights})"
        );
        ql_require!(max_exercise_rights > 0, "no exercise rights given");
        ql_require!(
            exercise.dates().len() >= max_exercise_rights,
            "number of exercise rights exceeds number of exercise dates"
        );
        Ok(Self {
            payoff: payoff.into(),
            exercise,
            min_exercise_rights,
            max_exercise_rights,
        })
    }

    /// The payoff of each exercise.
    #[must_use]
    pub const fn payoff(&self) -> &SwingPayoff {
        &self.payoff
    }

    /// The exercise dates and times.
    #[must_use]
    pub const fn exercise(&self) -> &SwingExercise {
        &self.exercise
    }

    /// The smallest number of exercises.
    #[must_use]
    pub const fn min_exercise_rights(&self) -> Size {
        self.min_exercise_rights
    }

    /// The largest number of exercises.
    #[must_use]
    pub const fn max_exercise_rights(&self) -> Size {
        self.max_exercise_rights
    }

    /// The value at the only exercise time left, the underlying's price
    /// being `price`.
    #[must_use]
    pub fn final_value(&self, price: Real) -> Real {
        let payoff = self.payoff.value(price);
        if self.min_exercise_rights > 0 {
            payoff
        } else {
            payoff.max(0.0)
        }
    }
}

impl crate::instrument::Instrument for VanillaSwingOption {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.exercise().last_date()? < evaluation_date)
    }
}
