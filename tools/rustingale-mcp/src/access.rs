//! Per-user API keys and the limits that apply to each user.
//!
//! Only SHA-256 hashes of keys are configured. Keys are long random strings, so a plain hash is
//! enough: there is nothing to guess.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt;
use std::fs;
use std::io;
use std::num::NonZeroU32;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use chrono::{DateTime, Days, NaiveDate, NaiveTime, Utc};
use governor::clock::{Clock, DefaultClock};
use governor::{DefaultDirectRateLimiter, Quota, RateLimiter};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;

/// Calculations one user may have running at the same time. Further ones wait.
const MAX_RUNNING_PER_USER: usize = 1;

/// One user's entry in `MCP_API_KEYS`.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ApiKey {
    /// Name shown in logs, usually an email address.
    pub user: String,
    /// SHA-256 of the key, as 64 hexadecimal digits.
    pub sha256: String,
    /// Requests of any kind allowed per minute.
    pub per_minute: NonZeroU32,
    /// Calculations allowed per UTC day.
    pub per_day: NonZeroU32,
}

/// Why a list of API keys was rejected.
#[derive(Debug)]
#[non_exhaustive]
pub enum ParseApiKeysError {
    /// The text is not a JSON array of keys.
    Json(serde_json::Error),
    /// A user's `sha256` is not 64 hexadecimal digits.
    InvalidHash(String),
    /// A user name or key appears twice.
    Duplicate(String),
}

impl fmt::Display for ParseApiKeysError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Json(_) => write!(f, "API keys are not a valid JSON list"),
            Self::InvalidHash(user) => {
                write!(f, "sha256 for {user} is not 64 hexadecimal digits")
            }
            Self::Duplicate(user) => write!(f, "user or key appears twice: {user}"),
        }
    }
}

impl std::error::Error for ParseApiKeysError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::Json(err) => Some(err),
            Self::InvalidHash(_) | Self::Duplicate(_) => None,
        }
    }
}

type KeyHash = [u8; 32];

/// A checked list of API keys. An empty list admits nobody.
#[derive(Debug, Clone, Default)]
pub struct ApiKeys(Vec<(KeyHash, ApiKey)>);

impl std::str::FromStr for ApiKeys {
    type Err = ParseApiKeysError;

    fn from_str(json: &str) -> Result<Self, Self::Err> {
        let entries: Vec<ApiKey> = serde_json::from_str(json).map_err(ParseApiKeysError::Json)?;
        let mut users = HashSet::new();
        let mut hashes = HashSet::new();
        let mut keys = Vec::with_capacity(entries.len());
        for entry in entries {
            let hash = parse_hash(&entry.sha256)
                .ok_or_else(|| ParseApiKeysError::InvalidHash(entry.user.clone()))?;
            if !users.insert(entry.user.to_lowercase()) || !hashes.insert(hash) {
                return Err(ParseApiKeysError::Duplicate(entry.user));
            }
            keys.push((hash, entry));
        }
        Ok(Self(keys))
    }
}

fn parse_hash(hex: &str) -> Option<KeyHash> {
    if hex.len() != 64 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    let mut hash = KeyHash::default();
    for (i, byte) in hash.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok()?;
    }
    Some(hash)
}

/// A user, with the state needed to enforce their limits.
#[derive(Debug)]
pub(crate) struct User {
    pub(crate) name: String,
    per_minute: DefaultDirectRateLimiter,
    per_day: u32,
    pub(crate) running: Arc<Semaphore>,
}

impl User {
    /// Counts one request, or returns how long to wait before the next one is allowed.
    pub(crate) fn check_minute(&self) -> Result<(), Duration> {
        self.per_minute
            .check()
            .map_err(|denied| denied.wait_time_from(DefaultClock::default().now()))
    }
}

/// The users behind a set of API keys, and how much each has used today.
#[derive(Debug)]
pub(crate) struct Users {
    by_hash: HashMap<KeyHash, Arc<User>>,
    usage: Arc<DailyUsage>,
}

impl Users {
    /// Loads today's usage from `usage_file`; without a file, usage is forgotten on restart.
    pub(crate) fn new(keys: ApiKeys, usage_file: Option<PathBuf>) -> Self {
        let by_hash = keys
            .0
            .into_iter()
            .map(|(hash, key)| {
                let user = User {
                    name: key.user,
                    per_minute: RateLimiter::direct(Quota::per_minute(key.per_minute)),
                    per_day: key.per_day.get(),
                    running: Arc::new(Semaphore::new(MAX_RUNNING_PER_USER)),
                };
                (hash, Arc::new(user))
            })
            .collect();
        Self {
            by_hash,
            usage: Arc::new(DailyUsage::load(usage_file)),
        }
    }

    pub(crate) fn find(&self, key: &str) -> Option<Arc<User>> {
        let hash: KeyHash = Sha256::digest(key.as_bytes()).into();
        self.by_hash.get(&hash).map(Arc::clone)
    }

    /// Counts one calculation, or returns how long until the user's daily limit resets.
    pub(crate) async fn charge(&self, user: &Arc<User>) -> Result<(), DailyLimitReached> {
        let usage = Arc::clone(&self.usage);
        let user = Arc::clone(user);
        tokio::task::spawn_blocking(move || usage.charge(&user.name, user.per_day, Utc::now()))
            .await
            .expect("counting usage does not panic")
    }
}

/// The user has no calculations left today.
#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DailyLimitReached {
    pub(crate) limit: u32,
    pub(crate) resets_in: Duration,
}

/// Contents of the usage file. Only the current day is kept.
#[derive(Debug, Clone, Default, Deserialize, Serialize)]
struct DayCounts {
    date: NaiveDate,
    calculations: BTreeMap<String, u32>,
}

/// Calculations per user for the current UTC day, written to a file on every change.
#[derive(Debug)]
struct DailyUsage {
    counts: Mutex<DayCounts>,
    file: Option<PathBuf>,
}

impl DailyUsage {
    fn load(file: Option<PathBuf>) -> Self {
        let counts = file.as_deref().map_or_else(DayCounts::default, |path| {
            read_counts(path).unwrap_or_else(|err| {
                // Starting from zero is better than refusing to serve anyone.
                tracing::error!(path = %path.display(), %err, "cannot read usage; starting from zero");
                DayCounts::default()
            })
        });
        Self {
            counts: Mutex::new(counts),
            file,
        }
    }

    /// Does file I/O, so call it from a blocking thread.
    fn charge(&self, user: &str, limit: u32, now: DateTime<Utc>) -> Result<(), DailyLimitReached> {
        // Held while writing, so that an older count never replaces a newer one.
        let mut counts = self.counts.lock().expect("usage lock poisoned");
        let today = now.date_naive();
        if counts.date != today {
            *counts = DayCounts {
                date: today,
                calculations: BTreeMap::new(),
            };
        }
        let used = counts.calculations.entry(user.to_owned()).or_default();
        if *used >= limit {
            return Err(DailyLimitReached {
                limit,
                resets_in: until_tomorrow(now),
            });
        }
        *used += 1;
        if let Some(path) = &self.file
            && let Err(err) = write_counts(path, &counts)
        {
            // The count still applies until the server restarts.
            tracing::error!(path = %path.display(), %err, "cannot save usage");
        }
        Ok(())
    }
}

fn until_tomorrow(now: DateTime<Utc>) -> Duration {
    let midnight = (now.date_naive() + Days::new(1)).and_time(NaiveTime::MIN);
    (midnight.and_utc() - now).to_std().unwrap_or_default()
}

fn read_counts(path: &Path) -> io::Result<DayCounts> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map_err(io::Error::from),
        Err(err) if err.kind() == io::ErrorKind::NotFound => Ok(DayCounts::default()),
        Err(err) => Err(err),
    }
}

/// Replaces the file in one step, so a crash cannot leave half of it.
fn write_counts(path: &Path, counts: &DayCounts) -> io::Result<()> {
    let temporary = path.with_extension("tmp");
    fs::write(&temporary, serde_json::to_vec(counts)?)?;
    fs::rename(&temporary, path)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(text: &str) -> DateTime<Utc> {
        text.parse().expect("valid time")
    }

    struct TempFile(PathBuf);

    impl TempFile {
        fn new() -> Self {
            let name = format!("rustingale-usage-{}.json", uuid::Uuid::new_v4());
            Self(std::env::temp_dir().join(name))
        }
    }

    impl Drop for TempFile {
        fn drop(&mut self) {
            let _ = fs::remove_file(&self.0);
        }
    }

    #[test]
    fn daily_limit_is_per_user_and_resets_at_midnight_utc() {
        let usage = DailyUsage::load(None);
        let evening = at("2026-12-18T23:59:00Z");
        assert_eq!(usage.charge("alice", 2, evening), Ok(()));
        assert_eq!(usage.charge("alice", 2, evening), Ok(()));
        assert_eq!(
            usage.charge("alice", 2, evening),
            Err(DailyLimitReached {
                limit: 2,
                resets_in: Duration::from_secs(60)
            })
        );
        assert_eq!(usage.charge("bob", 2, evening), Ok(()));
        assert_eq!(usage.charge("alice", 2, at("2026-12-19T00:00:00Z")), Ok(()));
    }

    #[test]
    fn daily_usage_survives_a_restart() {
        let file = TempFile::new();
        let now = at("2026-12-18T12:00:00Z");
        let before = DailyUsage::load(Some(file.0.clone()));
        assert_eq!(before.charge("alice", 1, now), Ok(()));

        let after = DailyUsage::load(Some(file.0.clone()));
        assert!(after.charge("alice", 1, now).is_err());
        assert_eq!(after.charge("bob", 1, now), Ok(()));
    }

    #[test]
    fn damaged_usage_file_starts_from_zero_and_is_replaced() {
        let file = TempFile::new();
        let now = at("2026-12-18T12:00:00Z");
        fs::write(&file.0, "{\"date\":").expect("write");
        let usage = DailyUsage::load(Some(file.0.clone()));
        assert_eq!(usage.charge("alice", 1, now), Ok(()));
        let saved = read_counts(&file.0).expect("readable again");
        assert_eq!(saved.calculations["alice"], 1);
    }

    #[test]
    fn bad_key_lists_are_rejected() {
        let hash = "ab".repeat(32);
        let entry = |user: &str, sha256: &str| {
            format!(r#"{{"user":"{user}","sha256":"{sha256}","per_minute":1,"per_day":1}}"#)
        };
        let valid = entry("alice", &hash);
        assert!(format!("[{valid}]").parse::<ApiKeys>().is_ok());
        assert!("[]".parse::<ApiKeys>().is_ok());
        for bad in [
            String::new(),
            valid.clone(),
            format!("[{}]", entry("alice", "ab")),
            format!("[{}]", entry("alice", &"é".repeat(32))),
            format!("[{valid},{}]", entry("bob", &hash)),
            format!("[{valid},{}]", entry("Alice", &"cd".repeat(32))),
            format!("[{}]", valid.replace("\"per_day\":1", "\"per_day\":0")),
        ] {
            assert!(bad.parse::<ApiKeys>().is_err(), "accepted: {bad}");
        }
    }
}
