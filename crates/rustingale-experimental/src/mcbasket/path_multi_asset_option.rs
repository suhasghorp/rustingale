//! Path-dependent option on several assets
//! (`ql/experimental/mcbasket/pathmultiassetoption.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::Result;
use rustingale_instruments::Instrument;
use rustingale_time::Date;

use super::PathPayoff;
use crate::exoticoptions::check_fixing_dates;

/// Option on several assets that pays, and may be exercised, at its fixing
/// dates (`QuantLib::PathMultiAssetOption`).
///
/// C++ has users derive from it to give the payoff and the dates; here it
/// holds them.
#[derive(Debug, Clone)]
pub struct PathMultiAssetOption {
    payoff: Arc<dyn PathPayoff>,
    fixing_dates: Vec<Date>,
}

impl PathMultiAssetOption {
    /// Option with `payoff` at the increasing `fixing_dates`.
    ///
    /// # Errors
    /// Returns an error if there are no fixing dates or they do not increase.
    pub fn new(payoff: Arc<dyn PathPayoff>, fixing_dates: Vec<Date>) -> Result<Self> {
        check_fixing_dates(&fixing_dates)?;
        Ok(Self {
            payoff,
            fixing_dates,
        })
    }

    /// The payoff.
    pub fn payoff(&self) -> &Arc<dyn PathPayoff> {
        &self.payoff
    }

    /// The fixing dates.
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }
}

impl Instrument for PathMultiAssetOption {
    /// The option has expired on its last fixing date, as in C++ with its
    /// default settings.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.fixing_dates[self.fixing_dates.len() - 1] <= evaluation_date)
    }
}
