//! Asian options (`ql/instruments/asianoption.hpp`,
//! `ql/instruments/averagetype.hpp`).

use std::fmt;

use rustingale_core::{OptionType, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff};
use rustingale_time::{Date, Exercise};

/// How the fixings are averaged (`QuantLib::Average::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum AverageType {
    /// The arithmetic mean.
    Arithmetic,
    /// The geometric mean.
    Geometric,
}

impl AverageType {
    /// The accumulator of no fixings: 0 for a sum, 1 for a product.
    pub const fn empty_accumulator(self) -> Real {
        match self {
            Self::Arithmetic => 0.0,
            Self::Geometric => 1.0,
        }
    }

    /// Checks that `accumulator` is a possible running sum (non-negative) or
    /// product (positive) of fixings.
    ///
    /// # Errors
    /// Returns an error if it is not.
    fn check_accumulator(self, accumulator: Real) -> Result<()> {
        // NaN fails both comparisons
        let (valid, requirement) = match self {
            Self::Arithmetic => (accumulator >= 0.0, "non negative running sum"),
            Self::Geometric => (accumulator > 0.0, "positive running product"),
        };
        if valid {
            Ok(())
        } else {
            Err(QlError::InvalidArgument(format!(
                "{requirement} required: {accumulator} not allowed"
            )))
        }
    }
}

impl fmt::Display for AverageType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Arithmetic => "Arithmetic",
            Self::Geometric => "Geometric",
        })
    }
}

/// The fixings already observed, in either of C++'s two forms.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
enum Seasoning {
    /// The running sum or product of `count` past fixings; the fixing dates
    /// may be the future ones only.
    Accumulated {
        running_accumulator: Real,
        count: Size,
    },
    /// The values of the past fixings, in date order; the fixing dates are
    /// all of them, and the evaluation date decides which are past.
    Fixings(Vec<Real>),
}

/// A discrete-averaging Asian option's averaging state on an evaluation date
/// (C++'s `DiscreteAveragingAsianOption::arguments`).
#[derive(Debug, Clone, PartialEq)]
pub struct DiscreteAveraging {
    /// The running sum (arithmetic) or product (geometric) of the past
    /// fixings.
    pub running_accumulator: Real,
    /// The number of past fixings.
    pub past_fixings: Size,
    /// The fixing dates the engines see: the future ones when the option was
    /// given its past fixings' values, otherwise all the dates it was given.
    pub fixing_dates: Vec<Date>,
}

/// Option on the arithmetic or geometric average of the underlying's fixings
/// on given dates (`QuantLib::DiscreteAveragingAsianOption`).
///
/// The past fixings come either as their running sum or product
/// ([`seasoned`](Self::seasoned)) or as their values
/// ([`with_past_fixings`](Self::with_past_fixings)); engines resolve them on
/// their evaluation date with [`averaging`](Self::averaging).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DiscreteAveragingAsianOption {
    average_type: AverageType,
    fixing_dates: Vec<Date>,
    seasoning: Seasoning,
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl DiscreteAveragingAsianOption {
    /// Option whose `past_fixings` past fixings have the running sum or
    /// product `running_accumulator`; `fixing_dates` (sorted here) may be the
    /// future ones only. With no past fixings the accumulator is ignored and
    /// set to the empty sum or product, as in C++.
    ///
    /// # Errors
    /// Returns an error if the running sum is negative or the running
    /// product is not positive.
    pub fn seasoned(
        average_type: AverageType,
        running_accumulator: Real,
        past_fixings: Size,
        mut fixing_dates: Vec<Date>,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Result<Self> {
        fixing_dates.sort_unstable();
        let running_accumulator = if past_fixings == 0 {
            average_type.empty_accumulator()
        } else {
            running_accumulator
        };
        average_type.check_accumulator(running_accumulator)?;
        Ok(Self {
            average_type,
            fixing_dates,
            seasoning: Seasoning::Accumulated {
                running_accumulator,
                count: past_fixings,
            },
            payoff: payoff.into(),
            exercise,
        })
    }

    /// Unseasoned option fixing on `fixing_dates`.
    pub fn new(
        average_type: AverageType,
        fixing_dates: Vec<Date>,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Self {
        Self::with_past_fixings(average_type, fixing_dates, payoff, exercise, Vec::new())
    }

    /// Option fixing on all of `fixing_dates`, sorted, past and future; the
    /// first values of `past_fixings` are the fixings on the dates before the
    /// evaluation date (extra values are ignored).
    pub fn with_past_fixings(
        average_type: AverageType,
        mut fixing_dates: Vec<Date>,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
        past_fixings: Vec<Real>,
    ) -> Self {
        fixing_dates.sort();
        Self {
            average_type,
            fixing_dates,
            seasoning: Seasoning::Fixings(past_fixings),
            payoff: payoff.into(),
            exercise,
        }
    }

    /// The averaging state on `evaluation_date` (C++'s `setupArguments`):
    /// with past fixings' values, the dates before `evaluation_date` are past
    /// and their fixings are accumulated.
    ///
    /// # Errors
    /// Returns an error if fewer fixings were given than there are past
    /// dates, or if their running sum is negative or product not positive.
    pub fn averaging(&self, evaluation_date: Date) -> Result<DiscreteAveraging> {
        match &self.seasoning {
            Seasoning::Accumulated {
                running_accumulator,
                count,
            } => Ok(DiscreteAveraging {
                running_accumulator: *running_accumulator,
                past_fixings: *count,
                fixing_dates: self.fixing_dates.clone(),
            }),
            Seasoning::Fixings(values) => {
                let past_fixings = self
                    .fixing_dates
                    .partition_point(|&date| date < evaluation_date);
                let Some(past_values) = values.get(..past_fixings) else {
                    return Err(QlError::InvalidArgument(
                        "Not enough past fixings have been provided for the required historical \
                         fixing dates"
                            .into(),
                    ));
                };
                let running_accumulator = match self.average_type {
                    AverageType::Arithmetic => past_values.iter().sum(),
                    AverageType::Geometric => past_values.iter().product(),
                };
                self.average_type.check_accumulator(running_accumulator)?;
                Ok(DiscreteAveraging {
                    running_accumulator,
                    past_fixings,
                    fixing_dates: self.fixing_dates[past_fixings..].to_vec(),
                })
            }
        }
    }

    /// The average type.
    pub const fn average_type(&self) -> AverageType {
        self.average_type
    }

    /// The fixing dates as given (see [`averaging`](Self::averaging) for the
    /// ones the engines use).
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }

    /// The payoff.
    pub const fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Call or put.
    pub fn option_type(&self) -> OptionType {
        self.payoff.option_type()
    }

    /// The strike.
    pub fn strike(&self) -> Real {
        self.payoff.strike()
    }
}

/// Option on the continuous arithmetic or geometric average of the
/// underlying (`QuantLib::ContinuousAveragingAsianOption`).
///
/// A seasoned option has the date averaging started; its current average is
/// market data, given to the engine.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ContinuousAveragingAsianOption {
    average_type: AverageType,
    start_date: Option<Date>,
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl ContinuousAveragingAsianOption {
    /// Option whose averaging has not started.
    pub fn new(
        average_type: AverageType,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Self {
        Self {
            average_type,
            start_date: None,
            payoff: payoff.into(),
            exercise,
        }
    }

    /// Option whose averaging started on `start_date`.
    pub fn seasoned(
        average_type: AverageType,
        start_date: Date,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Self {
        Self {
            start_date: Some(start_date),
            ..Self::new(average_type, payoff, exercise)
        }
    }

    /// The average type.
    pub const fn average_type(&self) -> AverageType {
        self.average_type
    }

    /// The date averaging started, if given.
    pub const fn start_date(&self) -> Option<Date> {
        self.start_date
    }

    /// The payoff.
    pub const fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// Call or put.
    pub fn option_type(&self) -> OptionType {
        self.payoff.option_type()
    }

    /// The strike.
    pub fn strike(&self) -> Real {
        self.payoff.strike()
    }
}

macro_rules! one_asset_option {
    ($option:ty) => {
        impl crate::instrument::Instrument for $option {
            /// The option has expired once its last exercise date is before
            /// `evaluation_date`.
            ///
            /// # Errors
            /// Returns an error if the exercise has no dates.
            fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
                Ok(self.exercise.last_date()? < evaluation_date)
            }
        }

        impl crate::instrument::OneAssetOption for $option {
            fn payoff(&self) -> &StrikedPayoff {
                &self.payoff
            }

            fn exercise(&self) -> &Exercise {
                &self.exercise
            }
        }
    };
}

one_asset_option!(DiscreteAveragingAsianOption);
one_asset_option!(ContinuousAveragingAsianOption);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instrument::Instrument;
    use rustingale_core::PlainVanillaPayoff;
    use rustingale_time::Month;

    fn date(day: i32) -> Date {
        Date::new(day, Month::March, 2027).unwrap()
    }

    fn payoff() -> PlainVanillaPayoff {
        PlainVanillaPayoff::new(OptionType::Put, 95.0)
    }

    fn exercise() -> Exercise {
        Exercise::european(date(31))
    }

    #[test]
    fn seasoned_sorts_dates_and_keeps_the_accumulator() {
        let option = DiscreteAveragingAsianOption::seasoned(
            AverageType::Arithmetic,
            250.0,
            2,
            vec![date(20), date(10)],
            payoff(),
            exercise(),
        )
        .unwrap();
        assert_eq!(option.fixing_dates(), [date(10), date(20)]);
        assert_eq!(
            option.averaging(date(15)).unwrap(),
            DiscreteAveraging {
                running_accumulator: 250.0,
                past_fixings: 2,
                fixing_dates: vec![date(10), date(20)],
            }
        );
        assert_eq!(option.strike(), 95.0);
        assert_eq!(option.option_type(), OptionType::Put);
        assert_eq!(option.average_type(), AverageType::Arithmetic);
        assert_eq!(option.exercise().last_date().unwrap(), date(31));
    }

    #[test]
    fn unseasoned_accumulator_is_the_empty_sum_or_product() {
        for (average_type, empty) in [
            (AverageType::Arithmetic, 0.0),
            (AverageType::Geometric, 1.0),
        ] {
            let option = DiscreteAveragingAsianOption::seasoned(
                average_type,
                -7.0,
                0,
                vec![date(10)],
                payoff(),
                exercise(),
            )
            .unwrap();
            assert_eq!(
                option.averaging(date(1)).unwrap().running_accumulator,
                empty
            );
        }
    }

    #[test]
    fn seasoned_rejects_impossible_accumulators() {
        let make = |average_type, accumulator| {
            DiscreteAveragingAsianOption::seasoned(
                average_type,
                accumulator,
                1,
                vec![date(10)],
                payoff(),
                exercise(),
            )
        };
        assert!(make(AverageType::Arithmetic, 0.0).is_ok());
        assert!(
            make(AverageType::Arithmetic, -1.0)
                .unwrap_err()
                .to_string()
                .contains("non negative running sum required")
        );
        assert!(
            make(AverageType::Geometric, 0.0)
                .unwrap_err()
                .to_string()
                .contains("positive running product required")
        );
        assert!(make(AverageType::Geometric, f64::NAN).is_err());
    }

    #[test]
    fn past_fixings_are_split_on_the_evaluation_date() {
        let dates = vec![date(5), date(10), date(15), date(20)];
        for (average_type, accumulator) in [
            (AverageType::Arithmetic, 2.0 + 3.0),
            (AverageType::Geometric, 2.0 * 3.0),
        ] {
            let option = DiscreteAveragingAsianOption::with_past_fixings(
                average_type,
                dates.clone(),
                payoff(),
                exercise(),
                vec![2.0, 3.0, 100.0],
            );
            // the fixing on the evaluation date is in the future
            assert_eq!(
                option.averaging(date(15)).unwrap(),
                DiscreteAveraging {
                    running_accumulator: accumulator,
                    past_fixings: 2,
                    fixing_dates: vec![date(15), date(20)],
                }
            );
            assert_eq!(
                option.averaging(date(5)).unwrap(),
                DiscreteAveraging {
                    running_accumulator: average_type.empty_accumulator(),
                    past_fixings: 0,
                    fixing_dates: dates.clone(),
                }
            );
        }
    }

    #[test]
    fn too_few_past_fixings_is_an_error() {
        let option = DiscreteAveragingAsianOption::with_past_fixings(
            AverageType::Geometric,
            vec![date(5), date(10)],
            payoff(),
            exercise(),
            vec![2.0],
        );
        assert!(option.averaging(date(10)).is_ok());
        assert!(
            option
                .averaging(date(11))
                .unwrap_err()
                .to_string()
                .contains("Not enough past fixings")
        );
        let unseasoned = DiscreteAveragingAsianOption::new(
            AverageType::Arithmetic,
            vec![date(5)],
            payoff(),
            exercise(),
        );
        assert!(unseasoned.averaging(date(6)).is_err());
        let negative = DiscreteAveragingAsianOption::with_past_fixings(
            AverageType::Geometric,
            vec![date(5)],
            payoff(),
            exercise(),
            vec![-2.0],
        );
        assert!(negative.averaging(date(6)).is_err());
    }

    #[test]
    fn continuous_option_terms() {
        let fresh =
            ContinuousAveragingAsianOption::new(AverageType::Geometric, payoff(), exercise());
        assert_eq!(fresh.start_date(), None);
        assert_eq!(fresh.average_type(), AverageType::Geometric);
        let seasoned = ContinuousAveragingAsianOption::seasoned(
            AverageType::Arithmetic,
            date(1),
            payoff(),
            exercise(),
        );
        assert_eq!(seasoned.start_date(), Some(date(1)));
        assert_eq!(
            (seasoned.strike(), seasoned.option_type()),
            (95.0, OptionType::Put)
        );
        assert_eq!(seasoned.exercise().last_date().unwrap(), date(31));
    }

    #[test]
    fn options_expire_after_their_last_exercise_date() {
        let option =
            ContinuousAveragingAsianOption::new(AverageType::Geometric, payoff(), exercise());
        assert!(!option.is_expired(date(31)).unwrap());
        assert!(option.is_expired(date(31) + 1).unwrap());
        let discrete = DiscreteAveragingAsianOption::new(
            AverageType::Geometric,
            vec![date(5)],
            payoff(),
            exercise(),
        );
        assert!(!discrete.is_expired(date(30)).unwrap());
        assert!(discrete.is_expired(date(31) + 1).unwrap());
    }

    #[test]
    fn display_names() {
        assert_eq!(AverageType::Arithmetic.to_string(), "Arithmetic");
        assert_eq!(AverageType::Geometric.to_string(), "Geometric");
    }
}
