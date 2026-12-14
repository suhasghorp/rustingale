//! FX forward (`ql/instruments/fxforward.{hpp,cpp}`).

use std::collections::BTreeMap;

use rustingale_core::{Natural, Real, Result, ql_require};
use rustingale_currencies::Currency;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, TimeUnit};

use crate::instrument::Instrument;

/// An exchange of a source-currency nominal for a target-currency nominal
/// at maturity (`QuantLib::FxForward`).
#[derive(Debug, Clone)]
pub struct FxForward {
    source_nominal: Real,
    source_currency: Currency,
    target_nominal: Real,
    target_currency: Currency,
    maturity_date: Date,
    pay_source_currency: bool,
    settlement_days: Natural,
    payment_calendar: Calendar,
}

fn check_currencies(source: &Currency, target: &Currency) -> Result<()> {
    ql_require!(!source.is_empty(), "source currency must not be empty");
    ql_require!(!target.is_empty(), "target currency must not be empty");
    ql_require!(
        source != target,
        "source and target currencies must be different"
    );
    Ok(())
}

impl FxForward {
    /// Exchange of `source_nominal` for `target_nominal` on
    /// `maturity_date`, paying the source currency if
    /// `pay_source_currency`, settling 2 days after the evaluation date on
    /// no particular calendar (C++'s defaults; see the builders).
    ///
    /// # Errors
    /// Returns an error if a currency is empty, the currencies are the same,
    /// or a nominal is not positive.
    pub fn new(
        source_nominal: Real,
        source_currency: Currency,
        target_nominal: Real,
        target_currency: Currency,
        maturity_date: Date,
        pay_source_currency: bool,
    ) -> Result<Self> {
        check_currencies(&source_currency, &target_currency)?;
        ql_require!(source_nominal > 0.0, "source nominal must be positive");
        ql_require!(target_nominal > 0.0, "target nominal must be positive");
        Ok(Self {
            source_nominal,
            source_currency,
            target_nominal,
            target_currency,
            maturity_date,
            pay_source_currency,
            settlement_days: 2,
            payment_calendar: Calendar::new(NullCalendar::new()),
        })
    }

    /// Exchange of `source_nominal` at `forward_rate` units of target
    /// currency per unit of source currency.
    ///
    /// # Errors
    /// Returns an error if a currency is empty, the currencies are the same,
    /// or the nominal or the rate is not positive.
    pub fn from_rate(
        source_nominal: Real,
        source_currency: Currency,
        target_currency: Currency,
        forward_rate: Real,
        maturity_date: Date,
        pay_source_currency: bool,
    ) -> Result<Self> {
        check_currencies(&source_currency, &target_currency)?;
        ql_require!(source_nominal > 0.0, "source nominal must be positive");
        ql_require!(forward_rate > 0.0, "forward rate must be positive");
        Ok(Self {
            source_nominal,
            source_currency,
            target_nominal: source_nominal * forward_rate,
            target_currency,
            maturity_date,
            pay_source_currency,
            settlement_days: 2,
            payment_calendar: Calendar::new(NullCalendar::new()),
        })
    }

    /// Settling `days` business days after the evaluation date.
    #[must_use]
    pub const fn with_settlement_days(mut self, days: Natural) -> Self {
        self.settlement_days = days;
        self
    }

    /// Settling on `calendar`'s business days.
    #[must_use]
    pub fn with_payment_calendar(mut self, calendar: Calendar) -> Self {
        self.payment_calendar = calendar;
        self
    }

    /// The source-currency nominal.
    pub const fn source_nominal(&self) -> Real {
        self.source_nominal
    }

    /// The source currency.
    pub const fn source_currency(&self) -> &Currency {
        &self.source_currency
    }

    /// The target-currency nominal.
    pub const fn target_nominal(&self) -> Real {
        self.target_nominal
    }

    /// The target currency.
    pub const fn target_currency(&self) -> &Currency {
        &self.target_currency
    }

    /// The exchange date.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    /// Whether the source currency is paid (and the target received).
    pub const fn pay_source_currency(&self) -> bool {
        self.pay_source_currency
    }

    /// Settlement days.
    pub const fn settlement_days(&self) -> Natural {
        self.settlement_days
    }

    /// The payment calendar.
    pub const fn payment_calendar(&self) -> &Calendar {
        &self.payment_calendar
    }

    /// The contracted rate: target per unit of source currency.
    pub fn forward_rate(&self) -> Real {
        self.target_nominal / self.source_nominal
    }

    /// The settlement date for `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the date cannot be advanced.
    pub fn settlement_date(&self, evaluation_date: Date) -> Result<Date> {
        self.payment_calendar.advance(
            evaluation_date,
            self.settlement_days.try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    }
}

impl Instrument for FxForward {
    /// Expired after the maturity date.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.maturity_date < evaluation_date)
    }
}

/// The values of an [`FxForward`] (`QuantLib::FxForward::results`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FxForwardResults {
    /// The value in the source currency.
    pub value: Real,
    /// The value in the source currency.
    pub npv_source_currency: Real,
    /// The value in the target currency.
    pub npv_target_currency: Real,
    /// The rate making the forward worth zero.
    pub fair_forward_rate: Real,
    /// Intermediate values by name, as C++'s additional results.
    pub additional_results: BTreeMap<String, Real>,
}
