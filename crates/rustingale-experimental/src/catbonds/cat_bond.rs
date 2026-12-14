//! Catastrophe bond (`ql/experimental/catbonds/catbond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result};
use rustingale_instruments::{
    Bond, BondResults, FloatingRateBond, FloatingRateBondTerms, Instrument,
};
use rustingale_time::Date;

use super::NotionalRisk;

/// A bond whose notional is reduced by catastrophes (`QuantLib::CatBond`).
///
/// The coupons and redemption are those of the underlying [`Bond`], each
/// paid on what is left of the notional.
#[derive(Clone)]
pub struct CatBond {
    bond: Bond,
    notional_risk: Arc<dyn NotionalRisk>,
}

impl std::fmt::Debug for CatBond {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CatBond")
            .field("bond", &self.bond)
            .finish_non_exhaustive()
    }
}

impl CatBond {
    /// The `bond` with its notional at risk.
    pub fn new(bond: Bond, notional_risk: Arc<dyn NotionalRisk>) -> Self {
        Self {
            bond,
            notional_risk,
        }
    }

    /// A floating-rate cat bond (`QuantLib::FloatingCatBond`).
    ///
    /// C++'s second constructor, taking dates instead of a schedule, has no
    /// counterpart: build the schedule with `MakeSchedule`.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn floating(
        terms: FloatingRateBondTerms,
        notional_risk: Arc<dyn NotionalRisk>,
    ) -> Result<Self> {
        Ok(Self::new(
            FloatingRateBond::new(terms)?.bond().clone(),
            notional_risk,
        ))
    }

    /// The bond without its risk.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }

    /// How events reduce the notional.
    pub const fn notional_risk(&self) -> &Arc<dyn NotionalRisk> {
        &self.notional_risk
    }
}

impl AsRef<Bond> for CatBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for CatBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}

/// The values a cat-bond engine produces (`QuantLib::CatBond::results`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CatBondResults {
    /// The bond's values, from which [`Bond`] derives prices and yields.
    pub bond: BondResults,
    /// The probability of losing some notional.
    pub loss_probability: Real,
    /// The probability of losing the whole notional.
    pub exhaustion_probability: Real,
    /// The expected fraction of the notional lost.
    pub expected_loss: Real,
}
