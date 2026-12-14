//! Exchange-rate repository matching `ql/currencies/exchangeratemanager.hpp`
//! and `ql/currencies/exchangeratemanager.cpp`.

use crate::america::{PEHCurrency, PEICurrency, PENCurrency};
use crate::currency::Currency;
use crate::europe::{
    ATSCurrency, BEFCurrency, DEMCurrency, ESPCurrency, EURCurrency, FIMCurrency, FRFCurrency,
    GRDCurrency, IEPCurrency, ITLCurrency, LUFCurrency, NLGCurrency, PTECurrency, ROLCurrency,
    RONCurrency, TRLCurrency, TRYCurrency,
};
use crate::exchangerate::{ExchangeRate, ExchangeRateType};
use rustingale_core::{QlError, Result, ql_require};
use rustingale_time::{Date, Month};
use std::collections::{BTreeMap, VecDeque};

/// A dated exchange-rate entry stored in [`ExchangeRateManager`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub struct ExchangeRateEntry {
    /// The exchange rate.
    pub rate: ExchangeRate,
    /// Inclusive start date of validity.
    pub start_date: Date,
    /// Inclusive end date of validity.
    pub end_date: Date,
}

impl ExchangeRateEntry {
    /// Creates a new dated exchange-rate entry.
    pub const fn new(rate: ExchangeRate, start_date: Date, end_date: Date) -> Self {
        Self {
            rate,
            start_date,
            end_date,
        }
    }

    /// Returns `true` if this entry is valid on `date`.
    #[inline]
    pub fn is_valid_at(&self, date: Date) -> bool {
        date >= self.start_date && date <= self.end_date
    }
}

/// Canonical string key `"CODE1\0CODE2"` ordered lexicographically so currencies
/// sharing an ISO numeric code (such as `CNY` and `CNH`, both `156`) never collide,
/// while remaining a single `String` map key for JSON and binary serialization.
type Key = String;

/// Stateful exchange-rate repository (`QuantLib::ExchangeRateManager`).
///
/// Unlike QuantLib C++'s global singleton, `ExchangeRateManager` is an explicit,
/// thread-safe (`Send + Sync`) value container.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ExchangeRateManager {
    data: BTreeMap<Key, VecDeque<ExchangeRateEntry>>,
}

impl Default for ExchangeRateManager {
    fn default() -> Self {
        Self::new()
    }
}

impl ExchangeRateManager {
    /// Creates an `ExchangeRateManager` pre-populated with QuantLib's known fixed rates
    /// (Euro legacy conversions and historical currency re-denominations).
    pub fn new() -> Self {
        let mut manager = Self::empty();
        manager.add_known_rates();
        manager
    }

    /// Creates an empty `ExchangeRateManager` without pre-populated rates.
    pub const fn empty() -> Self {
        Self {
            data: BTreeMap::new(),
        }
    }

    /// Adds an exchange rate valid across the full calendar range `[Date::min_date(), Date::max_date()]`.
    ///
    /// If multiple rates between the same currencies have overlapping date ranges,
    /// the most recently added rate takes precedence during lookup.
    ///
    /// # Errors
    ///
    /// Returns an error if `rate` is empty, has non-positive/non-finite rate data,
    /// or has empty currencies.
    pub fn add(&mut self, rate: ExchangeRate) -> Result<()> {
        self.add_for_range(rate, Date::min_date(), Date::max_date())
    }

    /// Adds an exchange rate valid from `start_date` through `Date::max_date()`.
    ///
    /// # Errors
    ///
    /// Returns an error if `rate` is invalid or `start_date > Date::max_date()`.
    pub fn add_from(&mut self, rate: ExchangeRate, start_date: Date) -> Result<()> {
        self.add_for_range(rate, start_date, Date::max_date())
    }

    /// Adds an exchange rate valid over the inclusive range `[start_date, end_date]`.
    ///
    /// # Errors
    ///
    /// Returns an error if `start_date > end_date`, `rate` is empty or non-positive/non-finite,
    /// or either currency is empty.
    pub fn add_for_range(
        &mut self,
        rate: ExchangeRate,
        start_date: Date,
        end_date: Date,
    ) -> Result<()> {
        ql_require!(
            start_date <= end_date,
            "invalid exchange-rate date range: {start_date} > {end_date}"
        );
        let numeric = rate.rate()?;
        ql_require!(
            numeric.is_finite() && numeric > 0.0,
            "exchange rate must be finite and positive, got {numeric}"
        );
        let key = Self::hash(rate.source(), rate.target())?;
        self.data
            .entry(key)
            .or_default()
            .push_front(ExchangeRateEntry::new(rate, start_date, end_date));
        Ok(())
    }

    /// Removes all user-added exchange rates and restores QuantLib's known fixed rates.
    pub fn clear(&mut self) {
        self.data.clear();
        self.add_known_rates();
    }

    /// Looks up the exchange rate between `source` and `target` on `date`
    /// (defaulting to `Date::todays_date()` when `date` is `None`).
    ///
    /// When `rate_type` is [`ExchangeRateType::Direct`], only direct rates are returned.
    /// When `rate_type` is [`ExchangeRateType::Derived`], direct rates are still preferred,
    /// falling back to triangulation currencies and multi-hop graph search.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if either currency is empty or no rate path exists,
    /// or [`QlError::InvalidOperation`] if a circular triangulation chain is encountered.
    pub fn lookup(
        &self,
        source: impl Into<Currency>,
        target: impl Into<Currency>,
        date: Option<Date>,
        rate_type: ExchangeRateType,
    ) -> Result<ExchangeRate> {
        let source = source.into();
        let target = target.into();

        if source.empty() || target.empty() {
            return Err(QlError::MissingData(format!(
                "missing currency data for lookup ({source} -> {target})"
            )));
        }

        if source == target {
            return ExchangeRate::new(source, target, 1.0);
        }

        let date = date.unwrap_or_else(Date::todays_date);
        let mut visited = Vec::new();
        self.lookup_impl(&source, &target, date, rate_type, &mut visited)
    }

    /// Looks up a derived exchange rate between `source` and `target` as of today's date.
    ///
    /// # Errors
    ///
    /// Returns [`QlError::MissingData`] if either currency is empty or no conversion path exists.
    pub fn lookup_default(
        &self,
        source: impl Into<Currency>,
        target: impl Into<Currency>,
    ) -> Result<ExchangeRate> {
        self.lookup(source, target, None, ExchangeRateType::Derived)
    }

    fn lookup_impl(
        &self,
        source: &Currency,
        target: &Currency,
        date: Date,
        rate_type: ExchangeRateType,
        visited: &mut Vec<Currency>,
    ) -> Result<ExchangeRate> {
        if source == target {
            return ExchangeRate::new(source.clone(), target.clone(), 1.0);
        }

        match rate_type {
            ExchangeRateType::Direct => self.direct_lookup(source, target, date),
            ExchangeRateType::Derived => {
                if !source.triangulation_currency()?.empty() {
                    let link = source.triangulation_currency()?;
                    if *link == *source || visited.contains(link) {
                        return Err(QlError::InvalidOperation(format!(
                            "circular triangulation currency chain involving {link}"
                        )));
                    }
                    if *link == *target {
                        self.direct_lookup(source, link, date)
                    } else {
                        let first = self.direct_lookup(source, link, date)?;
                        visited.push(source.clone());
                        let second = self.lookup_impl(
                            link,
                            target,
                            date,
                            ExchangeRateType::Derived,
                            visited,
                        );
                        visited.pop();
                        ExchangeRate::chain(&first, &second?)
                    }
                } else if !target.triangulation_currency()?.empty() {
                    let link = target.triangulation_currency()?;
                    if *link == *target || visited.contains(link) {
                        return Err(QlError::InvalidOperation(format!(
                            "circular triangulation currency chain involving {link}"
                        )));
                    }
                    if *source == *link {
                        self.direct_lookup(link, target, date)
                    } else {
                        visited.push(target.clone());
                        let first = self.lookup_impl(
                            source,
                            link,
                            date,
                            ExchangeRateType::Derived,
                            visited,
                        );
                        visited.pop();
                        let second = self.direct_lookup(link, target, date)?;
                        ExchangeRate::chain(&first?, &second)
                    }
                } else {
                    let mut forbidden = Vec::new();
                    self.smart_lookup(source, target, date, &mut forbidden)
                }
            }
        }
    }

    fn hash(c1: &Currency, c2: &Currency) -> Result<Key> {
        let code1 = c1.code()?;
        let code2 = c2.code()?;
        let (a, b) = if code1 <= code2 {
            (code1, code2)
        } else {
            (code2, code1)
        };
        Ok(format!("{a}\0{b}"))
    }

    fn hashes(key: &str, c: &Currency) -> Result<bool> {
        let code = c.code()?;
        Ok(key
            .split_once('\0')
            .is_some_and(|(a, b)| a == code || b == code))
    }

    fn add_known_rates(&mut self) {
        self.add_euro_legacy_rates();
        self.add_obsoleted_currency_rates();
    }

    fn add_known_rate(
        &mut self,
        src: Currency,
        tgt: Currency,
        rate: f64,
        d: i32,
        m: Month,
        y: i32,
    ) {
        let start = Date::new(d, m, y).expect("built-in exchange rate date must be valid");
        let fx =
            ExchangeRate::new(src, tgt, rate).expect("built-in exchange rate must be valid");
        self.add_from(fx, start)
            .expect("built-in exchange rate insertion must succeed");
    }

    fn add_euro_legacy_rates(&mut self) {
        let eur = EURCurrency::currency();
        let legacy_rates: &[(Currency, f64, i32, Month, i32)] = &[
            (ATSCurrency::currency(), 13.7603, 1, Month::January, 1999),
            (BEFCurrency::currency(), 40.3399, 1, Month::January, 1999),
            (DEMCurrency::currency(), 1.95583, 1, Month::January, 1999),
            (ESPCurrency::currency(), 166.386, 1, Month::January, 1999),
            (FIMCurrency::currency(), 5.94573, 1, Month::January, 1999),
            (FRFCurrency::currency(), 6.55957, 1, Month::January, 1999),
            (GRDCurrency::currency(), 340.750, 1, Month::January, 2001),
            (IEPCurrency::currency(), 0.787564, 1, Month::January, 1999),
            (ITLCurrency::currency(), 1936.27, 1, Month::January, 1999),
            (LUFCurrency::currency(), 40.3399, 1, Month::January, 1999),
            (NLGCurrency::currency(), 2.20371, 1, Month::January, 1999),
            (PTECurrency::currency(), 200.482, 1, Month::January, 1999),
        ];

        for (tgt, rate, d, m, y) in legacy_rates {
            self.add_known_rate(eur.clone(), tgt.clone(), *rate, *d, *m, *y);
        }
    }

    fn add_obsoleted_currency_rates(&mut self) {
        let other_rates: &[(Currency, Currency, f64, i32, Month, i32)] = &[
            (
                TRYCurrency::currency(),
                TRLCurrency::currency(),
                1_000_000.0,
                1,
                Month::January,
                2005,
            ),
            (
                RONCurrency::currency(),
                ROLCurrency::currency(),
                10_000.0,
                1,
                Month::July,
                2005,
            ),
            (
                PENCurrency::currency(),
                PEICurrency::currency(),
                1_000_000.0,
                1,
                Month::July,
                1991,
            ),
            (
                PEICurrency::currency(),
                PEHCurrency::currency(),
                1_000.0,
                1,
                Month::February,
                1985,
            ),
        ];

        for (src, tgt, rate, d, m, y) in other_rates {
            self.add_known_rate(src.clone(), tgt.clone(), *rate, *d, *m, *y);
        }
    }

    fn direct_lookup(
        &self,
        source: &Currency,
        target: &Currency,
        date: Date,
    ) -> Result<ExchangeRate> {
        if let Some(rate) = self.fetch(source, target, date)? {
            Ok(rate.clone())
        } else {
            Err(QlError::MissingData(format!(
                "no direct conversion available from {source} to {target} for {date}"
            )))
        }
    }

    fn smart_lookup(
        &self,
        source: &Currency,
        target: &Currency,
        date: Date,
        forbidden: &mut Vec<Currency>,
    ) -> Result<ExchangeRate> {
        if let Some(direct) = self.fetch(source, target, date)? {
            return Ok(direct.clone());
        }

        forbidden.push(source.clone());

        for (key, entries) in &self.data {
            if Self::hashes(key, source)? {
                for entry in entries {
                    if !entry.is_valid_at(date) {
                        continue;
                    }
                    let other = if *source == *entry.rate.source() {
                        entry.rate.target()
                    } else if *source == *entry.rate.target() {
                        entry.rate.source()
                    } else {
                        continue;
                    };
                    if !forbidden.contains(other)
                        && let Some(head) = self.fetch(source, other, date)?
                        && let Ok(tail) = self.smart_lookup(other, target, date, forbidden)
                    {
                        forbidden.pop();
                        return ExchangeRate::chain(head, &tail);
                    }
                    // Each canonical bucket stores a single currency pair; once we checked the
                    // valid head rate for `other`, there is no need to scan older entries for the same pair.
                    break;
                }
            }
        }

        forbidden.pop();
        Err(QlError::MissingData(format!(
            "no conversion available from {source} to {target} for {date}"
        )))
    }

    fn fetch(
        &self,
        source: &Currency,
        target: &Currency,
        date: Date,
    ) -> Result<Option<&ExchangeRate>> {
        let key = Self::hash(source, target)?;
        let Some(entries) = self.data.get(&key) else {
            return Ok(None);
        };
        Ok(entries
            .iter()
            .find(|entry| {
                entry.is_valid_at(date)
                    && ((*entry.rate.source() == *source && *entry.rate.target() == *target)
                        || (*entry.rate.source() == *target && *entry.rate.target() == *source))
            })
            .map(|entry| &entry.rate))
    }
}
