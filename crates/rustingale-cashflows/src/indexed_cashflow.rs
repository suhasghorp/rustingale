//! Cash flow indexed to an index (C++ `ql/cashflows/indexedcashflow.hpp`).

use std::any::Any;
use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_indexes::Index;
use rustingale_time::{Date, Frequency};

use crate::cashflow::CashFlow;

/// Base data for an indexed cash flow paying `notional * (index(fixing_date) / index(base_date) - growth_offset)`.
#[derive(Clone)]
pub struct IndexedCashFlow {
    notional: Real,
    index: Arc<dyn Index>,
    base_date: Date,
    fixing_date: Date,
    payment_date: Date,
    growth_only: bool,
    frequency: Frequency,
}

impl std::fmt::Debug for IndexedCashFlow {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IndexedCashFlow")
            .field("notional", &self.notional)
            .field("base_date", &self.base_date)
            .field("fixing_date", &self.fixing_date)
            .field("payment_date", &self.payment_date)
            .field("growth_only", &self.growth_only)
            .finish_non_exhaustive()
    }
}

impl IndexedCashFlow {
    /// Create a new [`IndexedCashFlow`].
    pub fn new(
        notional: Real,
        index: Arc<dyn Index>,
        base_date: Date,
        fixing_date: Date,
        payment_date: Date,
        growth_only: bool,
    ) -> Self {
        Self {
            notional,
            index,
            base_date,
            fixing_date,
            payment_date,
            growth_only,
            frequency: Frequency::Annual,
        }
    }

    /// Return the notional amount.
    pub fn notional(&self) -> Real {
        self.notional
    }

    /// Return the underlying index.
    pub fn index(&self) -> &Arc<dyn Index> {
        &self.index
    }

    /// Return the base fixing date.
    pub fn base_date(&self) -> Date {
        self.base_date
    }

    /// Return the final fixing date.
    pub fn fixing_date(&self) -> Date {
        self.fixing_date
    }

    /// Return whether only index growth (excess over 1) is paid.
    pub fn growth_only(&self) -> bool {
        self.growth_only
    }

    /// Return the configured frequency (default `Annual`).
    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// Return a copy with an explicit frequency.
    pub fn with_frequency(mut self, frequency: Frequency) -> Self {
        self.frequency = frequency;
        self
    }

    /// Return the index fixing at the base date.
    pub fn base_fixing(&self, eval_date: Date) -> Result<Real> {
        self.index.fixing(self.base_date, eval_date, false)
    }

    /// Return the index fixing at the fixing date.
    pub fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        self.index.fixing(self.fixing_date, eval_date, false)
    }

    /// Compute the cash flow amount from explicit base and final index fixings.
    pub fn amount_from_fixings(&self, i0: Real, i1: Real) -> Result<Real> {
        ql_require!(i0 != 0.0, "base fixing cannot be zero");
        let growth = if self.growth_only {
            i1 / i0 - 1.0
        } else {
            i1 / i0
        };
        Ok(self.notional * growth)
    }
}

impl CashFlow for IndexedCashFlow {
    fn date(&self) -> Date {
        self.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        let i0 = self.base_fixing(eval_date)?;
        let i1 = self.index_fixing(eval_date)?;
        self.amount_from_fixings(i0, i1)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
