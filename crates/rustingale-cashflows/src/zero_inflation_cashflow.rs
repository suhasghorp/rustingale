//! Zero-coupon inflation cash flow (C++ `ql/cashflows/zeroinflationcashflow.hpp`).

use std::any::Any;
use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_indexes::{Cpi, CpiInterpolationType, ZeroInflationIndex};
use rustingale_time::{Date, Period};

use crate::cashflow::CashFlow;

/// Cash flow paying the cumulative zero-coupon inflation index ratio
/// `notional * (I(fixing_date) / I(base_date) - (if growth_only { 1 } else { 0 }))`
/// (C++ `ZeroInflationCashFlow`).
#[derive(Debug, Clone)]
pub struct ZeroInflationCashFlow {
    notional: Real,
    zero_inflation_index: Arc<ZeroInflationIndex>,
    observation_interpolation: CpiInterpolationType,
    start_date: Date,
    end_date: Date,
    observation_lag: Period,
    payment_date: Date,
    growth_only: bool,
}

impl ZeroInflationCashFlow {
    /// Construct a new [`ZeroInflationCashFlow`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ ZeroInflationCashFlow constructor"
    )]
    pub fn new(
        notional: Real,
        zero_inflation_index: Arc<ZeroInflationIndex>,
        observation_interpolation: CpiInterpolationType,
        start_date: Date,
        end_date: Date,
        observation_lag: Period,
        payment_date: Date,
        growth_only: bool,
    ) -> Self {
        Self {
            notional,
            zero_inflation_index,
            observation_interpolation,
            start_date,
            end_date,
            observation_lag,
            payment_date,
            growth_only,
        }
    }

    /// Return the notional amount.
    pub fn notional(&self) -> Real {
        self.notional
    }

    /// Return the underlying [`ZeroInflationIndex`].
    pub fn zero_inflation_index(&self) -> &Arc<ZeroInflationIndex> {
        &self.zero_inflation_index
    }

    /// Return the observation interpolation type.
    pub fn observation_interpolation(&self) -> CpiInterpolationType {
        self.observation_interpolation
    }

    /// Return the start date.
    pub fn start_date(&self) -> Date {
        self.start_date
    }

    /// Return the end date.
    pub fn end_date(&self) -> Date {
        self.end_date
    }

    /// Return the observation lag.
    pub fn observation_lag(&self) -> Period {
        self.observation_lag
    }

    /// Return whether only growth over 1 is paid.
    pub fn growth_only(&self) -> bool {
        self.growth_only
    }

    /// Return the base fixing date (`start_date - observation_lag`).
    pub fn base_date(&self) -> Result<Date> {
        self.start_date.checked_sub_period(self.observation_lag)
    }

    /// Return the final fixing date (`end_date - observation_lag`).
    pub fn fixing_date(&self) -> Result<Date> {
        self.end_date.checked_sub_period(self.observation_lag)
    }

    /// Return the base index fixing.
    pub fn base_fixing(&self, eval_date: Date) -> Result<Real> {
        Cpi::lagged_fixing(
            self.zero_inflation_index.as_ref(),
            self.start_date,
            eval_date,
            self.observation_lag,
            self.observation_interpolation,
        )
    }

    /// Return the final index fixing.
    pub fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        Cpi::lagged_fixing(
            self.zero_inflation_index.as_ref(),
            self.end_date,
            eval_date,
            self.observation_lag,
            self.observation_interpolation,
        )
    }
}

impl CashFlow for ZeroInflationCashFlow {
    fn date(&self) -> Date {
        self.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        let i0 = self.base_fixing(eval_date)?;
        ql_require!(i0 != 0.0, "base fixing cannot be zero");
        let i1 = self.index_fixing(eval_date)?;
        let growth = if self.growth_only {
            i1 / i0 - 1.0
        } else {
            i1 / i0
        };
        Ok(self.notional * growth)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}
