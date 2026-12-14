//! Time-indexed cash-flow bucket distribution matching `ql/cashflows/timebasket.{hpp,cpp}`.

use rustingale_core::{Real, Result, ql_require};
use rustingale_time::Date;
use std::collections::BTreeMap;
use std::ops::{AddAssign, SubAssign};

/// Distribution of cash-flow amounts over a sorted set of dates (`QuantLib::TimeBasket`).
#[derive(Debug, Clone, Default, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeBasket {
    entries: BTreeMap<Date, Real>,
}

impl TimeBasket {
    /// Creates an empty `TimeBasket`.
    pub const fn new() -> Self {
        Self {
            entries: BTreeMap::new(),
        }
    }

    /// Creates a `TimeBasket` from parallel `dates` and `values` slices.
    pub fn from_dates_and_values(dates: &[Date], values: &[Real]) -> Result<Self> {
        ql_require!(
            dates.len() == values.len(),
            "number of dates differs from number of values"
        );
        let mut entries = BTreeMap::new();
        for (&d, &v) in dates.iter().zip(values.iter()) {
            entries.insert(d, v);
        }
        Ok(Self { entries })
    }

    /// Returns the number of date entries.
    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` if the basket has no entries.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Returns `true` if `date` is present in the basket.
    #[inline]
    pub fn has_date(&self, date: Date) -> bool {
        self.entries.contains_key(&date)
    }

    /// Returns the value at `date`, or `None` if absent.
    #[inline]
    pub fn get(&self, date: Date) -> Option<Real> {
        self.entries.get(&date).copied()
    }

    /// Inserts or overwrites the value for `date`.
    #[inline]
    pub fn insert(&mut self, date: Date, value: Real) {
        self.entries.insert(date, value);
    }

    /// Returns an iterator over `(&Date, &Real)` in ascending date order.
    #[inline]
    pub fn iter(&self) -> std::collections::btree_map::Iter<'_, Date, Real> {
        self.entries.iter()
    }

    /// Redistributes the entries linearly in calendar days over the given `buckets`.
    pub fn rebin(&self, buckets: &[Date]) -> Result<Self> {
        ql_require!(!buckets.is_empty(), "empty bucket structure");

        let mut sbuckets = buckets.to_vec();
        sbuckets.sort();

        let mut result = Self::new();
        for &b in &sbuckets {
            result.entries.insert(b, 0.0);
        }

        for (&date, &value) in &self.entries {
            let idx = sbuckets.partition_point(|&b| b < date);
            let p_date = if idx == sbuckets.len() {
                sbuckets[sbuckets.len() - 1]
            } else {
                sbuckets[idx]
            };
            let n_date = if idx > 0 && idx < sbuckets.len() {
                Some(sbuckets[idx - 1])
            } else {
                None
            };

            if p_date == date || n_date.is_none() {
                *result.entries.entry(p_date).or_insert(0.0) += value;
            } else if let Some(nd) = n_date {
                let p_days = Real::from(p_date - date);
                let n_days = Real::from(date - nd);
                let t_days = Real::from(p_date - nd);
                *result.entries.entry(p_date).or_insert(0.0) += value * (n_days / t_days);
                *result.entries.entry(nd).or_insert(0.0) += value * (p_days / t_days);
            }
        }

        Ok(result)
    }
}

impl AddAssign<&Self> for TimeBasket {
    fn add_assign(&mut self, other: &Self) {
        for (&d, &v) in &other.entries {
            *self.entries.entry(d).or_insert(0.0) += v;
        }
    }
}

impl SubAssign<&Self> for TimeBasket {
    fn sub_assign(&mut self, other: &Self) {
        for (&d, &v) in &other.entries {
            *self.entries.entry(d).or_insert(0.0) -= v;
        }
    }
}

impl IntoIterator for TimeBasket {
    type Item = (Date, Real);
    type IntoIter = std::collections::btree_map::IntoIter<Date, Real>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.into_iter()
    }
}

impl<'a> IntoIterator for &'a TimeBasket {
    type Item = (&'a Date, &'a Real);
    type IntoIter = std::collections::btree_map::Iter<'a, Date, Real>;

    fn into_iter(self) -> Self::IntoIter {
        self.entries.iter()
    }
}
