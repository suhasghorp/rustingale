//! Himalaya option (`ql/experimental/exoticoptions/himalayaoption.{hpp,cpp}`).

use rustingale_core::{Real, Result, ql_require};
use rustingale_instruments::Instrument;
use rustingale_time::Date;

use super::check_fixing_dates;

/// Call on the average price of the best performers of a basket
/// (`QuantLib::HimalayaOption`).
///
/// At each fixing the remaining asset that performed best since the start
/// adds its price to the average and leaves the basket. At the last fixing
/// the option pays the excess of the average over the strike, if any. Fixings
/// after the last asset has left have no effect.
///
/// **Warning:** seasoned options are not handled, and a fixing on the
/// evaluation date itself is ignored, as in C++.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct HimalayaOption {
    fixing_dates: Vec<Date>,
    strike: Real,
}

impl HimalayaOption {
    /// Option struck at `strike` with the increasing `fixing_dates`, paid at
    /// the last.
    ///
    /// # Errors
    /// Returns an error if there are no fixing dates, they do not increase,
    /// or the strike is negative.
    pub fn new(fixing_dates: Vec<Date>, strike: Real) -> Result<Self> {
        check_fixing_dates(&fixing_dates)?;
        ql_require!(strike >= 0.0, "strike ({strike}) must not be negative");
        Ok(Self {
            fixing_dates,
            strike,
        })
    }

    /// The fixing dates.
    pub fn fixing_dates(&self) -> &[Date] {
        &self.fixing_dates
    }

    /// The last fixing date, on which the option pays.
    pub fn maturity_date(&self) -> Date {
        self.fixing_dates[self.fixing_dates.len() - 1]
    }

    /// The strike.
    pub const fn strike(&self) -> Real {
        self.strike
    }
}

impl Instrument for HimalayaOption {
    /// The option has expired once its last fixing is before
    /// `evaluation_date`.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date() < evaluation_date)
    }
}
