//! Equity index implementation matching `ql/indexes/equityindex.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::index::Index;
use rustingale_core::{QlError, Quote, Real, Result};
use rustingale_currencies::Currency;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{BusinessDayConvention, Calendar, Date};
use std::sync::Arc;

/// Equity market index (`QuantLib::EquityIndex`).
///
/// Forecasts future fixings via either risk-free interest and dividend yield
/// curves (`spot * P_D(t, T) / P_R(t, T)`) or an implied equity forward curve
/// (`spot / P_F(t, T)`).
#[derive(Clone)]
pub struct EquityIndex {
    name: String,
    fixing_calendar: Calendar,
    currency: Currency,
    interest: Option<Arc<dyn YieldTermStructure>>,
    dividend: Option<Arc<dyn YieldTermStructure>>,
    spot: Option<Arc<dyn Quote>>,
    fixing_history: FixingHistory,
}

impl std::fmt::Debug for EquityIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EquityIndex")
            .field("name", &self.name)
            .field("fixing_calendar", &self.fixing_calendar)
            .field("currency", &self.currency)
            .field("has_interest", &self.interest.is_some())
            .field("has_dividend", &self.dividend.is_some())
            .field("has_spot", &self.spot.is_some())
            .finish_non_exhaustive()
    }
}

impl EquityIndex {
    /// Creates an `EquityIndex` with no attached curves or spot quote.
    pub fn new(name: impl Into<String>, fixing_calendar: Calendar, currency: Currency) -> Self {
        Self::with_curves(name, fixing_calendar, currency, None, None, None)
    }

    /// Creates an `EquityIndex` with optional interest, dividend, and spot inputs.
    pub fn with_curves(
        name: impl Into<String>,
        fixing_calendar: Calendar,
        currency: Currency,
        interest: Option<Arc<dyn YieldTermStructure>>,
        dividend: Option<Arc<dyn YieldTermStructure>>,
        spot: Option<Arc<dyn Quote>>,
    ) -> Self {
        Self {
            name: name.into(),
            fixing_calendar,
            currency,
            interest,
            dividend,
            spot,
            fixing_history: FixingHistory::new(),
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.fixing_history = fixing_history;
        self
    }

    /// Attaches or replaces the interest-rate curve.
    pub fn with_interest(mut self, interest: Option<Arc<dyn YieldTermStructure>>) -> Self {
        self.interest = interest;
        self
    }

    /// Attaches or replaces the dividend yield curve.
    pub fn with_dividend(mut self, dividend: Option<Arc<dyn YieldTermStructure>>) -> Self {
        self.dividend = dividend;
        self
    }

    /// Attaches or replaces the spot quote.
    pub fn with_spot(mut self, spot: Option<Arc<dyn Quote>>) -> Self {
        self.spot = spot;
        self
    }

    /// Returns the index currency.
    #[inline]
    pub const fn currency(&self) -> &Currency {
        &self.currency
    }

    /// Returns the interest-rate curve used for forward projection, if set.
    #[inline]
    pub fn equity_interest_rate_curve(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.interest.as_ref()
    }

    /// Returns the dividend yield curve used for forward projection, if set.
    #[inline]
    pub fn equity_dividend_curve(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.dividend.as_ref()
    }

    /// Returns the current spot quote, if set.
    #[inline]
    pub fn spot(&self) -> Option<&Arc<dyn Quote>> {
        self.spot.as_ref()
    }

    /// Forecasts the index level at `fixing_date` given `eval_date`.
    pub fn forecast_fixing(&self, fixing_date: Date, eval_date: Date) -> Result<Real> {
        let interest = self.interest.as_ref().ok_or_else(|| {
            QlError::MissingData(format!(
                "null interest rate term structure set to this instance of {}",
                self.name
            ))
        })?;

        let spot_val = if let Some(spot_q) = &self.spot {
            spot_q.value()?
        } else {
            let last_fixing_date = self
                .fixing_calendar
                .adjust(eval_date, BusinessDayConvention::Preceding);
            self.past_fixing(last_fixing_date)?.ok_or_else(|| {
                QlError::MissingData(
                    "Cannot forecast equity index, missing both spot and historical index".into(),
                )
            })?
        };

        let r_disc = interest.discount(fixing_date, false)?;
        if let Some(dividend) = &self.dividend {
            let d_disc = dividend.discount(fixing_date, false)?;
            Ok(spot_val * d_disc / r_disc)
        } else {
            Ok(spot_val / r_disc)
        }
    }

    /// Returns a clone of this index linked to different interest, dividend, and spot inputs,
    /// preserving its [`FixingHistory`].
    pub fn clone_with(
        &self,
        interest: Option<Arc<dyn YieldTermStructure>>,
        dividend: Option<Arc<dyn YieldTermStructure>>,
        spot: Option<Arc<dyn Quote>>,
    ) -> Self {
        Self {
            name: self.name.clone(),
            fixing_calendar: self.fixing_calendar.clone(),
            currency: self.currency.clone(),
            interest,
            dividend,
            spot,
            fixing_history: self.fixing_history.clone(),
        }
    }
}

impl Index for EquityIndex {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.fixing_calendar.clone()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.fixing_calendar.is_business_day(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        if !self.is_valid_fixing_date(fixing_date) {
            return Err(QlError::InvalidArgument(format!(
                "Fixing date {fixing_date} is not valid"
            )));
        }

        if fixing_date > eval_date || (fixing_date == eval_date && forecast_todays_fixing) {
            return self.forecast_fixing(fixing_date, eval_date);
        }

        if let Some(result) = self.past_fixing(fixing_date)? {
            return Ok(result);
        }

        if fixing_date == eval_date
            && let Some(spot_q) = &self.spot
        {
            return spot_q.value();
        }

        Err(QlError::MissingData(format!(
            "Missing {} fixing for {fixing_date}",
            self.name
        )))
    }
}
