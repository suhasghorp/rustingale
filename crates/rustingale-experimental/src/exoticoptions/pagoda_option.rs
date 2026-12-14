//! Pagoda option (`ql/experimental/exoticoptions/pagodaoption.{hpp,cpp}`).

use rustingale_core::{Real, Result};
use rustingale_instruments::Instrument;
use rustingale_time::Date;

use super::check_fixing_dates;

/// Roofed Asian option on several assets (`QuantLib::PagodaOption`).
///
/// It pays a fraction of the portfolio's performance, floored at zero and
/// capped at the roof. The performance sums the returns of each period and
/// averages them over the assets, each weighted by its initial price:
/// `1/n sum_i S_i(0) sum_k (S_i(t_k)/S_i(t_(k-1)) - 1)`. The initial prices
/// thus act as weights, and the roof is in their unit.
///
/// **Warning:** seasoned options are not handled.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PagodaOption {
    fixing_dates: Vec<Date>,
    roof: Real,
    fraction: Real,
}

impl PagodaOption {
    /// Option on `fraction` of the performance up to `roof` over the periods
    /// that end at the increasing `fixing_dates`, paid at the last.
    ///
    /// # Errors
    /// Returns an error if there are no fixing dates or they do not increase.
    pub fn new(fixing_dates: Vec<Date>, roof: Real, fraction: Real) -> Result<Self> {
        check_fixing_dates(&fixing_dates)?;
        Ok(Self {
            fixing_dates,
            roof,
            fraction,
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

    /// The most performance that is paid.
    pub const fn roof(&self) -> Real {
        self.roof
    }

    /// The fraction of the performance that is paid.
    pub const fn fraction(&self) -> Real {
        self.fraction
    }
}

impl Instrument for PagodaOption {
    /// The option has expired once its last fixing is before
    /// `evaluation_date`.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date() < evaluation_date)
    }
}
