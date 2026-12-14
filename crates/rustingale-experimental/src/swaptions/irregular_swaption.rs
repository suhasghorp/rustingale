//! Option to enter an irregular swap
//! (`ql/experimental/swaptions/irregularswaption.{hpp,cpp}`).

use rustingale_core::Result;
use rustingale_instruments::{Instrument, SettlementType, SwapType};
use rustingale_time::{Date, Exercise};

use super::IrregularSwap;

/// Option to enter an [`IrregularSwap`] (`QuantLib::IrregularSwaption`).
#[derive(Debug, Clone)]
pub struct IrregularSwaption {
    swap: IrregularSwap,
    exercise: Exercise,
    settlement_type: SettlementType,
}

impl IrregularSwaption {
    /// Option on `swap`, settled as given (C++'s default is physically).
    ///
    /// The settlement is for information: no engine uses it, as in C++.
    pub const fn new(
        swap: IrregularSwap,
        exercise: Exercise,
        settlement_type: SettlementType,
    ) -> Self {
        Self {
            swap,
            exercise,
            settlement_type,
        }
    }

    /// The underlying swap.
    pub const fn underlying_swap(&self) -> &IrregularSwap {
        &self.swap
    }

    /// Payer or receiver, as the underlying.
    pub const fn swap_type(&self) -> SwapType {
        self.swap.swap_type()
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }

    /// The settlement type.
    pub const fn settlement_type(&self) -> SettlementType {
        self.settlement_type
    }
}

impl Instrument for IrregularSwaption {
    /// Expired once the last exercise date is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? <= evaluation_date)
    }
}
