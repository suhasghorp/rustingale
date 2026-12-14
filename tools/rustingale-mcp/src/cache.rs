//! Bounded TTL in-memory cache for bootstrapped yield and credit curves.

use std::sync::Arc;
use std::time::{Duration, Instant};

use dashmap::DashMap;
use rustingale::{DefaultProbabilityTermStructure, YieldTermStructure};
use uuid::Uuid;

#[derive(Clone)]
struct CachedEntry<T> {
    value: T,
    inserted_at: Instant,
    last_accessed: Instant,
}

/// Bounded, TTL-evicting curve store keyed by UUID v4 identifiers.
#[derive(Clone)]
pub struct CurveCache {
    yield_curves: Arc<DashMap<String, CachedEntry<Arc<dyn YieldTermStructure>>>>,
    credit_curves: Arc<DashMap<String, CachedEntry<Arc<dyn DefaultProbabilityTermStructure>>>>,
    max_entries: usize,
    ttl: Duration,
}

impl Default for CurveCache {
    fn default() -> Self {
        Self::new(256, Duration::from_secs(30 * 60))
    }
}

impl CurveCache {
    /// Creates a new curve cache with `max_entries` per curve kind and entry `ttl`.
    pub fn new(max_entries: usize, ttl: Duration) -> Self {
        Self {
            yield_curves: Arc::new(DashMap::new()),
            credit_curves: Arc::new(DashMap::new()),
            max_entries: max_entries.max(1),
            ttl,
        }
    }

    /// Inserts a yield curve and returns its new UUID v4 `curve_id`.
    pub fn insert_yield_curve(&self, curve: Arc<dyn YieldTermStructure>) -> String {
        insert_bounded(&self.yield_curves, curve, self.max_entries, self.ttl)
    }

    /// Looks up a cached yield curve by `curve_id`, refreshing its access timestamp.
    pub fn get_yield_curve(&self, curve_id: &str) -> Option<Arc<dyn YieldTermStructure>> {
        get_fresh(&self.yield_curves, curve_id, self.ttl)
    }

    /// Inserts a credit curve and returns its new UUID v4 `credit_curve_id`.
    pub fn insert_credit_curve(&self, curve: Arc<dyn DefaultProbabilityTermStructure>) -> String {
        insert_bounded(&self.credit_curves, curve, self.max_entries, self.ttl)
    }

    /// Looks up a cached credit curve by `credit_curve_id`, refreshing its access timestamp.
    pub fn get_credit_curve(
        &self,
        credit_curve_id: &str,
    ) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
        get_fresh(&self.credit_curves, credit_curve_id, self.ttl)
    }

    /// Removes expired yield and credit curves from the cache.
    pub fn sweep_expired(&self) {
        let now = Instant::now();
        self.yield_curves
            .retain(|_, entry| now.duration_since(entry.last_accessed) < self.ttl);
        self.credit_curves
            .retain(|_, entry| now.duration_since(entry.last_accessed) < self.ttl);
    }

    /// Number of currently cached yield curves (primarily for tests/metrics).
    pub fn yield_curve_count(&self) -> usize {
        self.yield_curves.len()
    }
}

fn insert_bounded<T: Clone>(
    map: &DashMap<String, CachedEntry<T>>,
    value: T,
    max_entries: usize,
    ttl: Duration,
) -> String {
    let now = Instant::now();
    map.retain(|_, entry| now.duration_since(entry.last_accessed) < ttl);

    while map.len() >= max_entries {
        let oldest_key = map
            .iter()
            .min_by_key(|entry| entry.value().last_accessed)
            .map(|entry| entry.key().clone());
        match oldest_key {
            Some(key) => {
                map.remove(&key);
            }
            None => break,
        }
    }

    let id = Uuid::new_v4().to_string();
    map.insert(
        id.clone(),
        CachedEntry {
            value,
            inserted_at: now,
            last_accessed: now,
        },
    );
    id
}

fn get_fresh<T: Clone>(
    map: &DashMap<String, CachedEntry<T>>,
    key: &str,
    ttl: Duration,
) -> Option<T> {
    let now = Instant::now();
    let mut remove = false;
    let found = if let Some(mut entry) = map.get_mut(key) {
        if now.duration_since(entry.last_accessed) >= ttl {
            remove = true;
            None
        } else {
            entry.last_accessed = now;
            let _ = entry.inserted_at;
            Some(entry.value.clone())
        }
    } else {
        None
    };
    if remove {
        map.remove(key);
    }
    found
}
