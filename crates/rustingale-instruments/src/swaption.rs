//! Swaptions (`ql/instruments/swaption.{hpp,cpp}`).

use rustingale_core::{Real, Result, Time, Volatility, ql_require};
use rustingale_time::{Date, Exercise};

use crate::instrument::Instrument;
use crate::overnight_indexed_swap::OvernightIndexedSwap;
use crate::swap::{FixedVsFloatingSwap, SwapType, VanillaSwap};

/// How a swaption settles on exercise (`Settlement::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SettlementType {
    /// The underlying swap is entered into.
    Physical,
    /// The swap's value is paid in cash.
    Cash,
}

impl std::fmt::Display for SettlementType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Physical => "Delivery",
            Self::Cash => "Cash",
        })
    }
}

/// The settlement method (`Settlement::Method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[non_exhaustive]
pub enum SettlementMethod {
    /// Physical settlement into an uncleared swap.
    PhysicalOtc,
    /// Physical settlement into a cleared swap.
    PhysicalCleared,
    /// Cash settlement at the collateralized cash price.
    CollateralizedCashPrice,
    /// Cash settlement with the par-yield-curve annuity.
    ParYieldCurve,
}

impl std::fmt::Display for SettlementMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::PhysicalOtc => "PhysicalOTC",
            Self::PhysicalCleared => "PhysicalCleared",
            Self::CollateralizedCashPrice => "CollateralizedCashPrice",
            Self::ParYieldCurve => "ParYieldCurve",
        })
    }
}

/// Checks that `method` is one for `settlement_type`
/// (`Settlement::checkTypeAndMethodConsistency`).
///
/// # Errors
/// Returns "invalid settlement method for physical settlement" or
/// "invalid settlement method for cash settlement".
pub fn check_settlement_consistency(
    settlement_type: SettlementType,
    method: SettlementMethod,
) -> Result<()> {
    match settlement_type {
        SettlementType::Physical => ql_require!(
            matches!(
                method,
                SettlementMethod::PhysicalOtc | SettlementMethod::PhysicalCleared
            ),
            "invalid settlement method for physical settlement"
        ),
        SettlementType::Cash => ql_require!(
            matches!(
                method,
                SettlementMethod::CollateralizedCashPrice | SettlementMethod::ParYieldCurve
            ),
            "invalid settlement method for cash settlement"
        ),
    }
    Ok(())
}

/// Whether a price is as of today or of the exercise date
/// (`Swaption::PriceType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum SwaptionPriceType {
    /// Discounted to today.
    Spot,
    /// As of the exercise date.
    Forward,
}

/// The swap a [`Swaption`] exercises into. Engines that forecast the
/// floating leg on model curves rebuild the vanilla and overnight-indexed
/// swaps with all their terms; a bare [`FixedVsFloatingSwap`] cannot be
/// rebuilt.
#[derive(Debug, Clone)]
#[non_exhaustive]
pub enum SwaptionUnderlying {
    /// A fixed-vs-Ibor swap.
    Vanilla(VanillaSwap),
    /// A fixed-vs-overnight swap.
    OvernightIndexed(Box<OvernightIndexedSwap>),
    /// Any other fixed-vs-floating swap.
    FixedVsFloating(FixedVsFloatingSwap),
}

impl SwaptionUnderlying {
    /// The fixed-vs-floating part: schedules, legs, rate and spread.
    pub fn fixed_vs_floating(&self) -> &FixedVsFloatingSwap {
        match self {
            Self::Vanilla(swap) => swap.fixed_vs_floating(),
            Self::OvernightIndexed(swap) => swap.fixed_vs_floating(),
            Self::FixedVsFloating(swap) => swap,
        }
    }
}

impl From<VanillaSwap> for SwaptionUnderlying {
    fn from(swap: VanillaSwap) -> Self {
        Self::Vanilla(swap)
    }
}

impl From<&VanillaSwap> for SwaptionUnderlying {
    fn from(swap: &VanillaSwap) -> Self {
        Self::Vanilla(swap.clone())
    }
}

impl From<OvernightIndexedSwap> for SwaptionUnderlying {
    fn from(swap: OvernightIndexedSwap) -> Self {
        Self::OvernightIndexed(Box::new(swap))
    }
}

impl From<&OvernightIndexedSwap> for SwaptionUnderlying {
    fn from(swap: &OvernightIndexedSwap) -> Self {
        Self::OvernightIndexed(Box::new(swap.clone()))
    }
}

impl From<FixedVsFloatingSwap> for SwaptionUnderlying {
    fn from(swap: FixedVsFloatingSwap) -> Self {
        Self::FixedVsFloating(swap)
    }
}

/// An option to enter a fixed-vs-floating swap (`QuantLib::Swaption`).
#[derive(Debug, Clone)]
pub struct Swaption {
    swap: SwaptionUnderlying,
    exercise: Exercise,
    settlement_type: SettlementType,
    settlement_method: SettlementMethod,
}

impl Swaption {
    /// A swaption on `swap`, settled as given.
    ///
    /// # Errors
    /// Returns an error if the settlement method does not fit the type
    /// (checked by C++ when pricing).
    pub fn new(
        swap: impl Into<SwaptionUnderlying>,
        exercise: Exercise,
        settlement_type: SettlementType,
        settlement_method: SettlementMethod,
    ) -> Result<Self> {
        check_settlement_consistency(settlement_type, settlement_method)?;
        Ok(Self {
            swap: swap.into(),
            exercise,
            settlement_type,
            settlement_method,
        })
    }

    /// A physically settled (OTC) swaption on `swap`.
    pub fn physical(swap: impl Into<SwaptionUnderlying>, exercise: Exercise) -> Self {
        Self {
            swap: swap.into(),
            exercise,
            settlement_type: SettlementType::Physical,
            settlement_method: SettlementMethod::PhysicalOtc,
        }
    }

    /// The underlying swap's fixed-vs-floating part.
    pub fn underlying(&self) -> &FixedVsFloatingSwap {
        self.swap.fixed_vs_floating()
    }

    /// The underlying swap as given.
    pub const fn underlying_swap(&self) -> &SwaptionUnderlying {
        &self.swap
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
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

    /// Payer or receiver, as the underlying.
    pub fn swap_type(&self) -> SwapType {
        self.underlying().swap_type()
    }
}

impl From<VanillaSwap> for FixedVsFloatingSwap {
    fn from(swap: VanillaSwap) -> Self {
        swap.fixed_vs_floating().clone()
    }
}

impl From<&VanillaSwap> for FixedVsFloatingSwap {
    fn from(swap: &VanillaSwap) -> Self {
        swap.fixed_vs_floating().clone()
    }
}

impl From<OvernightIndexedSwap> for FixedVsFloatingSwap {
    fn from(swap: OvernightIndexedSwap) -> Self {
        swap.fixed_vs_floating().clone()
    }
}

impl From<&OvernightIndexedSwap> for FixedVsFloatingSwap {
    fn from(swap: &OvernightIndexedSwap) -> Self {
        swap.fixed_vs_floating().clone()
    }
}

impl Instrument for Swaption {
    /// Expired once the last exercise date is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? <= evaluation_date)
    }
}

/// The value of a [`Swaption`] and C++'s additional results.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SwaptionResults {
    /// The value.
    pub value: Real,
    /// The underlying's valuation date.
    pub valuation_date: Option<Date>,
    /// The strike and forward shift making the floating spread zero
    /// (`spreadCorrection`).
    pub spread_correction: Real,
    /// The (corrected) strike.
    pub strike: Real,
    /// The (corrected) forward swap rate (`atmForward`).
    pub atm_forward: Real,
    /// The annuity the formula is multiplied by.
    pub annuity: Real,
    /// The swap length on the volatility's day counter.
    pub swap_length: Time,
    /// The standard deviation.
    pub std_dev: Real,
    /// The derivative of the value by the volatility.
    pub vega: Real,
    /// The derivative of the value by the forward swap rate.
    pub delta: Real,
    /// The exercise time on the volatility's day counter.
    pub time_to_expiry: Time,
    /// The volatility, `std_dev / sqrt(time_to_expiry)`.
    pub implied_volatility: Volatility,
    /// The value as of the exercise date.
    pub forward_price: Real,
    /// The probabilities of exercising on each date left and, last, of never
    /// doing so, from an engine asked for them (`probabilities`).
    pub exercise_probabilities: Vec<Real>,
}
