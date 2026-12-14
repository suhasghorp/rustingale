//! Option exercise styles and rebated exercise matching `ql/exercise.hpp` and `ql/rebatedexercise.hpp`.

use crate::businessdayconvention::BusinessDayConvention;
use crate::calendar::Calendar;
use crate::date::Date;
use crate::timeunit::TimeUnit;
use rustingale_core::{Natural, QlError, Real, Result, Size};

/// Exercise style discriminator (`Exercise::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum ExerciseType {
    /// Can be exercised on any date between earliest and latest dates.
    American,
    /// Can be exercised on any date in a discrete schedule.
    Bermudan,
    /// Can be exercised only on the single expiry date.
    European,
}

/// Option exercise specification (`QuantLib::Exercise`, `AmericanExercise`,
/// `BermudanExercise`, `EuropeanExercise`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Exercise {
    kind: ExerciseType,
    dates: Vec<Date>,
    payoff_at_expiry: bool,
}

impl Exercise {
    /// Creates a European exercise on a single expiry date.
    pub fn european(expiry: Date) -> Self {
        Self {
            kind: ExerciseType::European,
            dates: vec![expiry],
            payoff_at_expiry: false,
        }
    }

    /// Creates an American exercise between `earliest` and `latest` (inclusive).
    pub fn american(earliest: Date, latest: Date, payoff_at_expiry: bool) -> Result<Self> {
        if earliest > latest {
            return Err(QlError::InvalidArgument(format!(
                "earliest ({earliest}) > latest ({latest}) exercise date"
            )));
        }
        Ok(Self {
            kind: ExerciseType::American,
            dates: vec![earliest, latest],
            payoff_at_expiry,
        })
    }

    /// Creates an American exercise exercisable any time on or before `latest`.
    pub fn american_until(latest: Date, payoff_at_expiry: bool) -> Self {
        Self {
            kind: ExerciseType::American,
            dates: vec![Date::min_date(), latest],
            payoff_at_expiry,
        }
    }

    /// Creates a Bermudan exercise on a sorted list of exercise dates.
    pub fn bermudan(mut dates: Vec<Date>, payoff_at_expiry: bool) -> Result<Self> {
        if dates.is_empty() {
            return Err(QlError::InvalidArgument("no exercise date given".into()));
        }
        dates.sort();
        Ok(Self {
            kind: ExerciseType::Bermudan,
            dates,
            payoff_at_expiry,
        })
    }

    /// Returns the exercise style.
    #[inline]
    pub const fn exercise_type(&self) -> ExerciseType {
        self.kind
    }

    /// Returns `true` if early-exercise payoff is deferred until expiry.
    #[inline]
    pub const fn payoff_at_expiry(&self) -> bool {
        self.payoff_at_expiry
    }

    /// Returns all exercise dates.
    #[inline]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the `index`-th exercise date.
    pub fn date(&self, index: Size) -> Result<Date> {
        self.dates.get(index).copied().ok_or_else(|| {
            QlError::OutOfRange(format!(
                "exercise date index {index} out of bounds (len {})",
                self.dates.len()
            ))
        })
    }

    /// Returns the last exercise date.
    pub fn last_date(&self) -> Result<Date> {
        self.dates
            .last()
            .copied()
            .ok_or_else(|| QlError::InvalidOperation("no exercise date given".into()))
    }
}

/// Option exercise with rebate payments on exercise (`QuantLib::RebatedExercise`).
#[derive(Debug, Clone)]
pub struct RebatedExercise {
    exercise: Exercise,
    rebates: Vec<Real>,
    rebate_settlement_days: Natural,
    rebate_payment_calendar: Calendar,
    rebate_payment_convention: BusinessDayConvention,
}

impl RebatedExercise {
    /// Creates a `RebatedExercise` with a uniform `rebate` across all exercise dates.
    pub fn uniform(
        exercise: Exercise,
        rebate: Real,
        rebate_settlement_days: Natural,
        rebate_payment_calendar: impl Into<Calendar>,
        rebate_payment_convention: BusinessDayConvention,
    ) -> Self {
        let rebates = vec![rebate; exercise.dates().len()];
        Self {
            exercise,
            rebates,
            rebate_settlement_days,
            rebate_payment_calendar: rebate_payment_calendar.into(),
            rebate_payment_convention,
        }
    }

    /// Creates a `RebatedExercise` with per-date `rebates`.
    pub fn new(
        exercise: Exercise,
        rebates: Vec<Real>,
        rebate_settlement_days: Natural,
        rebate_payment_calendar: impl Into<Calendar>,
        rebate_payment_convention: BusinessDayConvention,
    ) -> Result<Self> {
        if rebates.len() != exercise.dates().len() {
            return Err(QlError::InvalidArgument(format!(
                "number of rebates ({}) must equal number of exercise dates ({})",
                rebates.len(),
                exercise.dates().len()
            )));
        }
        Ok(Self {
            exercise,
            rebates,
            rebate_settlement_days,
            rebate_payment_calendar: rebate_payment_calendar.into(),
            rebate_payment_convention,
        })
    }

    /// Returns the underlying [`Exercise`].
    pub fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Returns all rebates.
    pub fn rebates(&self) -> &[Real] {
        &self.rebates
    }

    /// Returns the rebate at `index`.
    pub fn rebate(&self, index: Size) -> Result<Real> {
        self.rebates.get(index).copied().ok_or_else(|| {
            QlError::OutOfRange(format!(
                "rebate with index {index} does not exist (len {})",
                self.rebates.len()
            ))
        })
    }

    /// Returns the settled rebate payment date for European or Bermudan exercise date `index`.
    pub fn rebate_payment_date(&self, index: Size) -> Result<Date> {
        if !matches!(
            self.exercise.exercise_type(),
            ExerciseType::European | ExerciseType::Bermudan
        ) {
            return Err(QlError::InvalidOperation(
                "for American style exercises the rebate payment date must be calculated by client code"
                    .into(),
            ));
        }
        let d = self.exercise.date(index)?;
        self.rebate_payment_calendar.advance(
            d,
            self.rebate_settlement_days as i32,
            TimeUnit::Days,
            self.rebate_payment_convention,
            false,
        )
    }
}
