//! Variance options (`ql/experimental/varianceoption/varianceoption.{hpp,cpp}`).

use rustingale_core::{Real, Result, StrikedPayoff, ql_require};
use rustingale_instruments::Instrument;
use rustingale_time::Date;

/// Option on the integrated variance of an underlying between two dates
/// (`QuantLib::VarianceOption`).
///
/// The payoff is a function of the integral of the variance over time, not of
/// its average. As in C++, seasoned options are not managed: the engine
/// prices the variance from today, and the start date is only recorded.
/// C++ takes any payoff and checks the notional when pricing.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VarianceOption {
    payoff: StrikedPayoff,
    notional: Real,
    start_date: Date,
    maturity_date: Date,
}

impl VarianceOption {
    /// Option paying `notional` times `payoff` of the variance from
    /// `start_date` to `maturity_date`.
    ///
    /// # Errors
    /// Returns an error if the notional is not positive.
    pub fn new(
        payoff: impl Into<StrikedPayoff>,
        notional: Real,
        start_date: Date,
        maturity_date: Date,
    ) -> Result<Self> {
        ql_require!(notional > 0.0, "negative or null notional given");
        Ok(Self {
            payoff: payoff.into(),
            notional,
            start_date,
            maturity_date,
        })
    }

    /// The payoff, a function of the integrated variance.
    pub const fn payoff(&self) -> &StrikedPayoff {
        &self.payoff
    }

    /// The notional.
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// The start of the variance period.
    pub const fn start_date(&self) -> Date {
        self.start_date
    }

    /// The maturity, when the option pays.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }
}

impl Instrument for VarianceOption {
    /// The option has expired once its maturity is on or before
    /// `evaluation_date`, as for a variance swap.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date <= evaluation_date)
    }
}
