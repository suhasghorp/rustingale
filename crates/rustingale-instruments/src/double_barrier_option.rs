//! Double-barrier option (`ql/instruments/doublebarrieroption.hpp`,
//! `ql/instruments/doublebarriertype.hpp`).

use std::fmt;

use rustingale_core::{OptionType, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_time::{Date, Exercise};

/// What touching each of the two barriers does
/// (`QuantLib::DoubleBarrier::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum DoubleBarrierType {
    /// Touching either barrier activates the option.
    KnockIn,
    /// Touching either barrier cancels the option.
    KnockOut,
    /// The lower barrier knocks in, the upper one knocks out (C++ `KIKO`).
    Kiko,
    /// The lower barrier knocks out, the upper one knocks in (C++ `KOKI`).
    Koki,
}

impl fmt::Display for DoubleBarrierType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::KnockIn => "KnockIn",
            Self::KnockOut => "KnockOut",
            Self::Kiko => "KI lo+KO up",
            Self::Koki => "KO lo+KI up",
        })
    }
}

/// Option activated or cancelled when the underlying touches a lower or an
/// upper barrier (`QuantLib::DoubleBarrierOption`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct DoubleBarrierOption {
    barrier_type: DoubleBarrierType,
    barrier_lo: Real,
    barrier_hi: Real,
    rebate: Real,
    payoff: StrikedPayoff,
    exercise: Exercise,
}

impl DoubleBarrierOption {
    /// Double-barrier option with barriers `barrier_lo` and `barrier_hi`,
    /// `payoff` and `exercise`.
    pub fn new(
        barrier_type: DoubleBarrierType,
        barrier_lo: Real,
        barrier_hi: Real,
        rebate: Real,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Self {
        Self {
            barrier_type,
            barrier_lo,
            barrier_hi,
            rebate,
            payoff: payoff.into(),
            exercise,
        }
    }

    /// Creates a [`DoubleBarrierOption`], validating ordered positive barriers and finite rebate.
    ///
    /// # Errors
    /// Returns an error if barriers are non-positive, non-finite, `barrier_lo >= barrier_hi`,
    /// or `rebate` is non-finite.
    pub fn try_new(
        barrier_type: DoubleBarrierType,
        barrier_lo: Real,
        barrier_hi: Real,
        rebate: Real,
        payoff: impl Into<StrikedPayoff>,
        exercise: Exercise,
    ) -> Result<Self> {
        ql_require!(
            barrier_lo.is_finite() && barrier_hi.is_finite() && barrier_lo > 0.0,
            "double barriers must be positive and finite: ({barrier_lo}, {barrier_hi})"
        );
        ql_require!(
            barrier_lo < barrier_hi,
            "lower barrier ({barrier_lo}) must be strictly below upper barrier ({barrier_hi})"
        );
        ql_require!(rebate.is_finite(), "rebate must be finite: {rebate}");
        Ok(Self::new(
            barrier_type,
            barrier_lo,
            barrier_hi,
            rebate,
            payoff,
            exercise,
        ))
    }

    /// The barrier type.
    pub const fn barrier_type(&self) -> DoubleBarrierType {
        self.barrier_type
    }

    /// The lower barrier.
    pub const fn barrier_lo(&self) -> Real {
        self.barrier_lo
    }

    /// The upper barrier.
    pub const fn barrier_hi(&self) -> Real {
        self.barrier_hi
    }

    /// The rebate.
    pub const fn rebate(&self) -> Real {
        self.rebate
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

    /// Whether `underlying` is on or beyond either barrier (C++
    /// `DoubleBarrierOption::engine::triggered`).
    pub fn triggered(&self, underlying: Real) -> bool {
        underlying <= self.barrier_lo || underlying >= self.barrier_hi
    }
}

impl crate::instrument::Instrument for DoubleBarrierOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> rustingale_core::Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

impl crate::instrument::OneAssetOption for DoubleBarrierOption {
    fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rustingale_core::CashOrNothingPayoff;
    use rustingale_time::Month;

    fn option() -> DoubleBarrierOption {
        DoubleBarrierOption::new(
            DoubleBarrierType::KnockOut,
            90.0,
            110.0,
            0.0,
            CashOrNothingPayoff::new(OptionType::Call, 0.0, 10.0),
            Exercise::european(Date::new(1, Month::June, 2027).unwrap()),
        )
    }

    #[test]
    fn triggered_includes_both_barrier_levels() {
        let option = option();
        assert!(option.triggered(90.0));
        assert!(option.triggered(110.0));
        assert!(option.triggered(80.0));
        assert!(option.triggered(120.0));
        assert!(!option.triggered(90.0 + 1e-9));
        assert!(!option.triggered(110.0 - 1e-9));
    }

    #[test]
    fn accessors_return_the_terms() {
        let expiry = Date::new(1, Month::June, 2027).unwrap();
        let option = DoubleBarrierOption::new(
            DoubleBarrierType::Koki,
            90.0,
            110.0,
            1.5,
            CashOrNothingPayoff::new(OptionType::Put, 95.0, 10.0),
            Exercise::european(expiry),
        );
        assert_eq!(option.barrier_type(), DoubleBarrierType::Koki);
        assert_eq!((option.barrier_lo(), option.barrier_hi()), (90.0, 110.0));
        assert_eq!(option.rebate(), 1.5);
        assert_eq!(option.strike(), 95.0);
        assert_eq!(option.option_type(), OptionType::Put);
        assert_eq!(option.exercise().last_date().unwrap(), expiry);
    }

    #[test]
    fn expires_after_its_last_exercise_date() {
        use crate::instrument::Instrument;
        let expiry = Date::new(1, Month::June, 2027).unwrap();
        let option = option();
        assert!(!option.is_expired(expiry - 1).unwrap());
        assert!(!option.is_expired(expiry).unwrap());
        assert!(option.is_expired(expiry + 1).unwrap());
    }

    #[test]
    fn display_matches_quantlib() {
        assert_eq!(DoubleBarrierType::KnockIn.to_string(), "KnockIn");
        assert_eq!(DoubleBarrierType::KnockOut.to_string(), "KnockOut");
        assert_eq!(DoubleBarrierType::Kiko.to_string(), "KI lo+KO up");
        assert_eq!(DoubleBarrierType::Koki.to_string(), "KO lo+KI up");
    }
}
