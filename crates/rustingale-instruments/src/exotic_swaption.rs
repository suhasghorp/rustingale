//! Swaptions on nonstandard and on float-float swaps
//! (`ql/instruments/{nonstandard,floatfloat}swaption.{hpp,cpp}`).

use rustingale_core::{QlError, Real, Result, Size};
use rustingale_time::{Date, Exercise, RebatedExercise};

use crate::float_float_swap::FloatFloatSwap;
use crate::instrument::{Instrument, InstrumentResults};
use crate::nonstandard_swap::NonstandardSwap;
use crate::swaption::{
    SettlementMethod, SettlementType, Swaption, SwaptionUnderlying, check_settlement_consistency,
};

/// The exercise of a [`SwaptionOn`], with or without a rebate on each date.
#[derive(Debug, Clone)]
pub enum SwaptionExercise {
    /// Nothing is paid on exercise.
    Plain(Exercise),
    /// The holder receives a rebate on exercise (or pays it, if negative).
    Rebated(RebatedExercise),
}

impl SwaptionExercise {
    /// The exercise dates and type.
    pub fn exercise(&self) -> &Exercise {
        match self {
            Self::Plain(exercise) => exercise,
            Self::Rebated(rebated) => rebated.exercise(),
        }
    }

    /// The rebate for exercising on the `index`-th date, and when it is
    /// paid.
    ///
    /// # Errors
    /// Returns an error if there is no such date, or if the payment date
    /// cannot be computed.
    pub fn rebate(&self, index: Size) -> Result<Option<(Real, Date)>> {
        match self {
            Self::Plain(_) => Ok(None),
            Self::Rebated(rebated) => Ok(Some((
                rebated.rebate(index)?,
                rebated.rebate_payment_date(index)?,
            ))),
        }
    }
}

impl From<Exercise> for SwaptionExercise {
    fn from(exercise: Exercise) -> Self {
        Self::Plain(exercise)
    }
}

impl From<RebatedExercise> for SwaptionExercise {
    fn from(exercise: RebatedExercise) -> Self {
        Self::Rebated(exercise)
    }
}

/// An option to enter a swap of type `S`.
///
/// A date exercises into the flows whose period starts on or after it (for
/// a [`FloatFloatSwaption`], into those that fix on or after it).
#[derive(Debug, Clone)]
pub struct SwaptionOn<S> {
    swap: S,
    exercise: SwaptionExercise,
    settlement_type: SettlementType,
    settlement_method: SettlementMethod,
}

/// An option on a swap with varying notionals and rates
/// (`QuantLib::NonstandardSwaption`).
pub type NonstandardSwaption = SwaptionOn<NonstandardSwap>;

/// An option on a swap of two floating legs
/// (`QuantLib::FloatFloatSwaption`).
pub type FloatFloatSwaption = SwaptionOn<FloatFloatSwap>;

impl<S> SwaptionOn<S> {
    /// A swaption on `swap`, settled as given.
    ///
    /// # Errors
    /// Returns an error if the settlement method does not fit the type.
    pub fn new(
        swap: S,
        exercise: impl Into<SwaptionExercise>,
        settlement_type: SettlementType,
        settlement_method: SettlementMethod,
    ) -> Result<Self> {
        check_settlement_consistency(settlement_type, settlement_method)?;
        Ok(Self {
            swap,
            exercise: exercise.into(),
            settlement_type,
            settlement_method,
        })
    }

    /// A physically settled (OTC) swaption on `swap`.
    pub fn physical(swap: S, exercise: impl Into<SwaptionExercise>) -> Self {
        Self {
            swap,
            exercise: exercise.into(),
            settlement_type: SettlementType::Physical,
            settlement_method: SettlementMethod::PhysicalOtc,
        }
    }

    /// The underlying swap.
    pub const fn underlying(&self) -> &S {
        &self.swap
    }

    /// The exercise, with its rebates if any.
    pub const fn exercise(&self) -> &SwaptionExercise {
        &self.exercise
    }

    /// The settlement type.
    pub const fn settlement_type(&self) -> SettlementType {
        self.settlement_type
    }

    /// The settlement method.
    pub const fn settlement_method(&self) -> SettlementMethod {
        self.settlement_method
    }
}

/// The nonstandard form of a swaption. It cannot be had of one on a bare
/// [`FixedVsFloatingSwap`](crate::FixedVsFloatingSwap), whose index is not
/// known.
impl TryFrom<&Swaption> for NonstandardSwaption {
    type Error = QlError;

    fn try_from(swaption: &Swaption) -> Result<Self> {
        let swap = match swaption.underlying_swap() {
            SwaptionUnderlying::Vanilla(swap) => NonstandardSwap::from_vanilla(swap)?,
            SwaptionUnderlying::OvernightIndexed(swap) => {
                NonstandardSwap::from_overnight_indexed(swap)?
            }
            SwaptionUnderlying::FixedVsFloating(_) => {
                return Err(QlError::InvalidArgument(
                    "the underlying's floating index is not known".into(),
                ));
            }
        };
        Self::new(
            swap,
            swaption.exercise().clone(),
            swaption.settlement_type(),
            swaption.settlement_method(),
        )
    }
}

impl<S: Send + Sync> Instrument for SwaptionOn<S> {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.exercise().last_date()? <= evaluation_date)
    }
}

/// What an engine returns for a [`NonstandardSwaption`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct NonstandardSwaptionResults {
    /// The value.
    pub value: Real,
    /// If asked for, the probabilities of exercising on each date to come
    /// and, last, of not exercising.
    pub exercise_probabilities: Vec<Real>,
}

impl InstrumentResults for NonstandardSwaptionResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// What an engine returns for a [`FloatFloatSwaption`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FloatFloatSwaptionResults {
    /// The value.
    pub value: Real,
    /// The value of the underlying swap.
    pub underlying_value: Real,
    /// If asked for, the probabilities of exercising on each date to come
    /// and, last, of not exercising.
    pub exercise_probabilities: Vec<Real>,
}

impl InstrumentResults for FloatFloatSwaptionResults {
    fn npv(&self) -> Real {
        self.value
    }
}
