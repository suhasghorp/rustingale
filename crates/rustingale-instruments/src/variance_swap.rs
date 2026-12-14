//! Variance swaps (`ql/instruments/varianceswap.hpp`).

use rustingale_core::{PlainVanillaPayoff, Position, QlError, Real, Result, ql_require};
use rustingale_time::Date;

use crate::instrument::InstrumentResults;

/// Swap of the realized variance of an underlying between two dates for a
/// fixed variance strike (`QuantLib::VarianceSwap`).
///
/// The long side receives `notional (variance - strike)` at maturity. As in
/// C++, seasoned swaps are not managed: the engines price the variance from
/// today, and the start date is only recorded. C++ checks the arguments when
/// an engine prices the swap; here the constructor does.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceSwap {
    position: Position,
    strike: Real,
    notional: Real,
    start_date: Date,
    maturity_date: Date,
}

impl VarianceSwap {
    /// Swap with `position` on the variance between `start_date` and
    /// `maturity_date`, struck at `strike` (a variance) for `notional`.
    ///
    /// # Errors
    /// Returns an error if the strike or the notional is not positive.
    pub fn new(
        position: Position,
        strike: Real,
        notional: Real,
        start_date: Date,
        maturity_date: Date,
    ) -> Result<Self> {
        ql_require!(strike > 0.0, "negative or null strike given");
        ql_require!(notional > 0.0, "negative or null notional given");
        Ok(Self {
            position,
            strike,
            notional,
            start_date,
            maturity_date,
        })
    }

    /// Long or short the variance.
    pub const fn position(&self) -> Position {
        self.position
    }

    /// The variance strike.
    pub const fn strike(&self) -> Real {
        self.strike
    }

    /// The notional.
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// The start of the variance period.
    pub const fn start_date(&self) -> Date {
        self.start_date
    }

    /// The maturity, when the swap pays.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }
}

impl crate::instrument::Instrument for VarianceSwap {
    /// The swap has expired once its maturity is on or before
    /// `evaluation_date` (C++'s `simple_event(maturity).hasOccurred()`, with
    /// events on the reference date excluded by default).
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date <= evaluation_date)
    }
}

/// A variance swap's results (`QuantLib::VarianceSwap::results`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceSwapResults {
    /// Net present value.
    pub value: Real,
    /// The Monte Carlo error estimate of the value, if any.
    pub error_estimate: Option<Real>,
    /// The fair variance; `None` for an expired swap, whose results are the
    /// default ones (C++ `VarianceSwap::setupExpired`).
    pub variance: Option<Real>,
    /// The replicating options and their weights (C++'s additional result
    /// `optionWeights`); empty unless the engine replicates.
    pub option_weights: Vec<(PlainVanillaPayoff, Real)>,
}

impl VarianceSwapResults {
    /// The fair variance (C++ `variance()`).
    ///
    /// # Errors
    /// Returns an error if the engine gave none (an expired swap).
    pub fn variance(&self) -> Result<Real> {
        self.variance
            .ok_or_else(|| QlError::InvalidOperation("result not available".to_owned()))
    }
}

impl InstrumentResults for VarianceSwapResults {
    fn npv(&self) -> Real {
        self.value
    }
}
