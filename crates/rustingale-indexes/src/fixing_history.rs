//! Thread-safe historical index fixing storage matching `ql/indexes/indexmanager.{hpp,cpp}`
//! without global singleton state.

use rustingale_core::{QlError, Real, Result, close_enough};
use rustingale_time::{Date, TimeSeries};
use std::collections::BTreeMap;
use std::sync::{Arc, RwLock};

#[derive(Debug, Clone)]
struct HistoryEntry {
    name: String,
    series: TimeSeries<Real>,
}

/// Thread-safe, explicitly passed repository for historical index fixings
/// (`QuantLib::IndexManager` replacement without global singleton state).
///
/// Index names are matched case-insensitively, matching QuantLib C++
/// `IndexManager::CaseInsensitiveCompare`. Cloning a `FixingHistory` shares
/// the same underlying fixing store across index instances.
#[derive(Debug, Clone, Default)]
pub struct FixingHistory {
    inner: Arc<RwLock<BTreeMap<String, HistoryEntry>>>,
}

impl FixingHistory {
    /// Creates an empty `FixingHistory`.
    pub fn new() -> Self {
        Self::default()
    }

    #[inline]
    fn canonical_key(name: &str) -> String {
        name.to_ascii_uppercase()
    }

    /// Invokes `f` with the uppercased key without allocating on the heap for
    /// already-uppercase names or ASCII names up to 64 bytes.
    #[inline]
    fn with_canonical_key<R>(name: &str, f: impl FnOnce(&str) -> R) -> R {
        let bytes = name.as_bytes();
        if !bytes.iter().any(u8::is_ascii_lowercase) {
            return f(name);
        }
        if bytes.len() <= 64 && name.is_ascii() {
            let mut buf = [0_u8; 64];
            for (dst, &src) in buf[..bytes.len()].iter_mut().zip(bytes.iter()) {
                *dst = src.to_ascii_uppercase();
            }
            if let Ok(upper) = std::str::from_utf8(&buf[..bytes.len()]) {
                return f(upper);
            }
        }
        let owned = name.to_ascii_uppercase();
        f(&owned)
    }

    /// Returns all index names for which fixings have been stored.
    pub fn histories(&self) -> Vec<String> {
        self.inner
            .read()
            .map(|guard| guard.values().map(|e| e.name.clone()).collect())
            .unwrap_or_default()
    }

    /// Returns `true` if a fixing history entry exists for `name`.
    pub fn has_history(&self, name: &str) -> bool {
        Self::with_canonical_key(name, |key| {
            self.inner
                .read()
                .is_ok_and(|guard| guard.contains_key(key))
        })
    }

    /// Returns a cloned [`TimeSeries<Real>`] of stored fixings for `name`
    /// (empty if none have been stored).
    pub fn history(&self, name: &str) -> TimeSeries<Real> {
        Self::with_canonical_key(name, |key| {
            self.inner
                .read()
                .ok()
                .and_then(|guard| guard.get(key).map(|e| e.series.clone()))
                .unwrap_or_default()
        })
    }

    /// Returns a cloned [`TimeSeries<Real>`] of stored fixings for `name`
    /// (alias for [`Self::history`]).
    pub fn get_history(&self, name: &str) -> TimeSeries<Real> {
        self.history(name)
    }

    /// Replaces the stored fixing time series for `name`.
    pub fn set_history(&self, name: impl Into<String>, history: TimeSeries<Real>) {
        let name = name.into();
        let key = Self::canonical_key(&name);
        if let Ok(mut guard) = self.inner.write() {
            guard.insert(
                key,
                HistoryEntry {
                    name,
                    series: history,
                },
            );
        }
    }

    /// Returns `true` if a historical fixing is stored for `name` on `fixing_date`.
    pub fn has_historical_fixing(&self, name: &str, fixing_date: Date) -> bool {
        self.past_fixing(name, fixing_date).is_some()
    }

    /// Returns the stored historical fixing for `name` on `fixing_date`, if present.
    pub fn past_fixing(&self, name: &str, fixing_date: Date) -> Option<Real> {
        Self::with_canonical_key(name, |key| {
            self.inner
                .read()
                .ok()
                .and_then(|guard| guard.get(key).and_then(|entry| entry.series.get(fixing_date).copied()))
        })
    }

    /// Clears all stored historical fixings for `name`.
    pub fn clear_history(&self, name: &str) {
        Self::with_canonical_key(name, |key| {
            if let Ok(mut guard) = self.inner.write() {
                guard.remove(key);
            }
        });
    }

    /// Clears all stored historical fixings for every index.
    pub fn clear_histories(&self) {
        if let Ok(mut guard) = self.inner.write() {
            guard.clear();
        }
    }

    /// Stores a single historical fixing for `name` on `fixing_date`.
    ///
    /// Rejects non-finite values, invalid fixing dates (per `is_valid`), and
    /// conflicting duplicate values unless `force_overwrite` is `true`.
    pub fn add_fixing(
        &self,
        name: &str,
        fixing_date: Date,
        fixing: Real,
        is_valid: impl Fn(Date) -> bool,
        force_overwrite: bool,
    ) -> Result<()> {
        self.add_fixings(name, &[fixing_date], &[fixing], is_valid, force_overwrite)
    }

    /// Stores historical fixings from a [`TimeSeries<Real>`] for `name`.
    pub fn add_fixings_series(
        &self,
        name: &str,
        series: &TimeSeries<Real>,
        is_valid: impl Fn(Date) -> bool,
        force_overwrite: bool,
    ) -> Result<()> {
        let dates = series.dates();
        let values = series.values();
        self.add_fixings(name, &dates, &values, is_valid, force_overwrite)
    }

    /// Stores historical fixings from parallel `dates` and `values` slices for `name`.
    ///
    /// Matches QuantLib C++ `IndexManager::addFixings` validation semantics and commits
    /// atomically (leaving stored history unchanged if any entry fails validation):
    /// - rejects `dates.len() != values.len()`
    /// - rejects non-finite (`NaN` / infinite) values
    /// - rejects dates where `is_valid(d)` is `false` (evaluated before acquiring locks)
    /// - rejects conflicting duplicates (checked with [`close_enough`]) when
    ///   `!force_overwrite`
    pub fn add_fixings(
        &self,
        name: &str,
        dates: &[Date],
        values: &[Real],
        is_valid: impl Fn(Date) -> bool,
        force_overwrite: bool,
    ) -> Result<()> {
        if dates.len() != values.len() {
            return Err(QlError::InvalidArgument(format!(
                "dates length ({}) does not match values length ({})",
                dates.len(),
                values.len()
            )));
        }

        // Validate all values and date predicates before acquiring the write lock so
        // `is_valid` can never deadlock and partial mutations never occur on error.
        for (&d, &v) in dates.iter().zip(values.iter()) {
            if !v.is_finite() {
                return Err(QlError::InvalidArgument(format!(
                    "non-finite fixing provided for {d}: {v}"
                )));
            }
            if !is_valid(d) {
                return Err(QlError::InvalidArgument(format!(
                    "At least one invalid fixing provided: {} {d}, {v}",
                    d.weekday()
                )));
            }
        }

        let key = Self::canonical_key(name);
        let mut guard = self
            .inner
            .write()
            .map_err(|_| QlError::InvalidOperation("fixing history lock poisoned".into()))?;

        if !force_overwrite {
            let existing_series = guard.get(&key).map(|entry| &entry.series);
            if dates.len() == 1 {
                let d = dates[0];
                let v = values[0];
                if let Some(series) = existing_series
                    && let Some(&cur) = series.get(d)
                    && !close_enough(cur, v)
                {
                    return Err(QlError::InvalidArgument(format!(
                        "At least one duplicated fixing provided: {d}, {v} while {cur} value is already present"
                    )));
                }
            } else {
                let mut batch_seen: BTreeMap<Date, Real> = BTreeMap::new();
                for (&d, &v) in dates.iter().zip(values.iter()) {
                    if let Some(series) = existing_series
                        && let Some(&cur) = series.get(d)
                    {
                        if !close_enough(cur, v) {
                            return Err(QlError::InvalidArgument(format!(
                                "At least one duplicated fixing provided: {d}, {v} while {cur} value is already present"
                            )));
                        }
                        continue;
                    }
                    if let Some(&cur) = batch_seen.get(&d) {
                        if !close_enough(cur, v) {
                            return Err(QlError::InvalidArgument(format!(
                                "At least one duplicated fixing provided: {d}, {v} while {cur} value is already present"
                            )));
                        }
                    } else {
                        batch_seen.insert(d, v);
                    }
                }
            }
        }

        let entry = guard.entry(key).or_insert_with(|| HistoryEntry {
            name: name.to_string(),
            series: TimeSeries::new(),
        });
        for (&d, &v) in dates.iter().zip(values.iter()) {
            if force_overwrite || entry.series.get(d).is_none() {
                entry.series.insert(d, v);
            }
        }

        Ok(())
    }
}
