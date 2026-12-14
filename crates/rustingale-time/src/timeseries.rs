//! Ordered historical time series container matching `ql/timeseries.hpp`, plus
//! `IntervalPrice` time-series helpers from `ql/prices.cpp`.

use crate::date::Date;
use rustingale_core::{IntervalPrice, IntervalPriceType, QlError, Real, Result, Size};
use std::collections::BTreeMap;

/// Historical container mapping [`Date`] keys to values of type `T` (`QuantLib::TimeSeries`).
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeSeries<T> {
    values: BTreeMap<Date, T>,
}

impl<T> Default for TimeSeries<T> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T> TimeSeries<T> {
    /// Creates an empty `TimeSeries`.
    pub fn new() -> Self {
        Self {
            values: BTreeMap::new(),
        }
    }

    /// Creates a `TimeSeries` from parallel date and value iterators.
    pub fn from_dates_and_values(
        dates: impl IntoIterator<Item = Date>,
        values: impl IntoIterator<Item = T>,
    ) -> Self {
        let map = dates.into_iter().zip(values).collect();
        Self { values: map }
    }

    /// Creates a `TimeSeries` assigning consecutive calendar dates starting at `first_date`.
    pub fn from_first_date(first_date: Date, values: impl IntoIterator<Item = T>) -> Result<Self> {
        let mut map = BTreeMap::new();
        let mut iter = values.into_iter();
        if let Some(first_val) = iter.next() {
            let mut d = first_date;
            map.insert(d, first_val);
            for v in iter {
                d = d.checked_add_days(1)?;
                map.insert(d, v);
            }
        }
        Ok(Self { values: map })
    }

    /// Returns the earliest date in the series.
    pub fn first_date(&self) -> Result<Date> {
        self.values
            .keys()
            .next()
            .copied()
            .ok_or_else(|| QlError::MissingData("empty timeseries".into()))
    }

    /// Returns the latest date in the series.
    pub fn last_date(&self) -> Result<Date> {
        self.values
            .keys()
            .next_back()
            .copied()
            .ok_or_else(|| QlError::MissingData("empty timeseries".into()))
    }

    /// Returns the number of entries in the series.
    #[inline]
    pub fn len(&self) -> Size {
        self.values.len()
    }

    /// Returns `true` if the series contains no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.values.is_empty()
    }

    /// Inserts or replaces the value for `date`.
    pub fn insert(&mut self, date: Date, value: T) -> Option<T> {
        self.values.insert(date, value)
    }

    /// Returns a reference to the value at `date`, if present.
    pub fn get(&self, date: Date) -> Option<&T> {
        self.values.get(&date)
    }

    /// Returns a mutable reference to the value at `date`, inserting `T::default()` if absent.
    pub fn get_or_insert_default(&mut self, date: Date) -> &mut T
    where
        T: Default,
    {
        self.values.entry(date).or_default()
    }

    /// Iterates over `(&Date, &T)` pairs in chronological order.
    pub fn iter(&self) -> std::collections::btree_map::Iter<'_, Date, T> {
        self.values.iter()
    }

    /// Iterates over dates in chronological order without allocating.
    pub fn dates_iter(&self) -> impl Iterator<Item = Date> + '_ {
        self.values.keys().copied()
    }

    /// Iterates over value references in chronological order without allocating.
    pub fn values_iter(&self) -> impl Iterator<Item = &T> {
        self.values.values()
    }

    /// Returns all dates in chronological order.
    pub fn dates(&self) -> Vec<Date> {
        self.dates_iter().collect()
    }

    /// Returns all values cloned in chronological order.
    pub fn values(&self) -> Vec<T>
    where
        T: Clone,
    {
        self.values_iter().cloned().collect()
    }
}

impl<'a, T> IntoIterator for &'a TimeSeries<T> {
    type Item = (&'a Date, &'a T);
    type IntoIter = std::collections::btree_map::Iter<'a, Date, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.values.iter()
    }
}

/// Builds a `TimeSeries<IntervalPrice>` from parallel date and OHLC slices
/// (`IntervalPrice::makeSeries`).
pub fn make_interval_price_series(
    dates: &[Date],
    open: &[Real],
    close: &[Real],
    high: &[Real],
    low: &[Real],
) -> Result<TimeSeries<IntervalPrice>> {
    let n = dates.len();
    if open.len() != n || close.len() != n || high.len() != n || low.len() != n {
        return Err(QlError::InvalidArgument(format!(
            "size mismatch ({n}, {}, {}, {}, {})",
            open.len(),
            close.len(),
            high.len(),
            low.len()
        )));
    }
    let mut ts = TimeSeries::new();
    for i in 0..n {
        ts.insert(
            dates[i],
            IntervalPrice::new(open[i], close[i], high[i], low[i]),
        );
    }
    Ok(ts)
}

/// Extracts a vector of values for one OHLC component (`IntervalPrice::extractValues`).
pub fn extract_interval_price_values(
    ts: &TimeSeries<IntervalPrice>,
    price_type: IntervalPriceType,
) -> Vec<Option<Real>> {
    ts.iter().map(|(_, p)| p.value(price_type)).collect()
}

/// Extracts a single OHLC component as a `TimeSeries<Option<Real>>`
/// (`IntervalPrice::extractComponent`).
pub fn extract_interval_price_component(
    ts: &TimeSeries<IntervalPrice>,
    price_type: IntervalPriceType,
) -> TimeSeries<Option<Real>> {
    let mut out = TimeSeries::new();
    for (&d, p) in ts {
        out.insert(d, p.value(price_type));
    }
    out
}
