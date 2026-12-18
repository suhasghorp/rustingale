//! Simulated market datasets for any recent business day, built on first request and cached.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, PoisonError};

use chrono::{Months, NaiveDate, Utc};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::market_data::{self, EquityParams, NssParams, round6};
use crate::market_path::{
    GENERATOR_VERSION, MarketState, previous_or_same_business_day, simulate_until,
};

/// How far back dated market data can be requested.
const HISTORY_MONTHS: u32 = 24;
const MAX_CACHED_DATASETS: usize = 256;

/// Business days in a VaR history: about 260 ten-day windows.
const HISTORY_DAYS: usize = 272;
/// Equity identifier used in the VaR history.
pub(crate) const HISTORY_EQUITY_ID: &str = "SPX";
/// Curve pillars of the VaR history, with their length in months.
const HISTORY_PILLARS: [(&str, u32); 9] = [
    ("3M", 3),
    ("1Y", 12),
    ("2Y", 24),
    ("3Y", 36),
    ("5Y", 60),
    ("7Y", 84),
    ("10Y", 120),
    ("20Y", 240),
    ("30Y", 360),
];

/// Simulated dataset available for every business day.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum MarketDataset {
    /// USD SOFR deposit and swap quotes.
    SofrCurve,
    /// US Treasury curve quotes and benchmark bonds.
    TreasuryCurve,
    /// EUR deposit and swap quotes.
    EurCurve,
    /// EUR/USD, GBP/USD, and USD/JPY spots and volatilities.
    FxRates,
    /// Equity index option chain and implied volatility surface.
    EquityVolSurface,
    /// USD swaption volatility matrix and SABR cube.
    SwaptionVolCube,
    /// USD cap/floor term volatility surface.
    CapfloorVolSurface,
    /// Investment-grade par CDS spreads.
    CreditSpreadsIg,
    /// High-yield par CDS spreads.
    CreditSpreadsHy,
    /// Four-asset equity basket and correlation matrix.
    EquityBasket,
    /// Daily history ending on the market date, for `compute_historical_var`.
    HistoricalScenarios,
}

impl MarketDataset {
    /// Every dataset, in listing order.
    pub const ALL: [Self; 11] = [
        Self::SofrCurve,
        Self::TreasuryCurve,
        Self::EurCurve,
        Self::FxRates,
        Self::EquityVolSurface,
        Self::SwaptionVolCube,
        Self::CapfloorVolSurface,
        Self::CreditSpreadsIg,
        Self::CreditSpreadsHy,
        Self::EquityBasket,
        Self::HistoricalScenarios,
    ];

    /// Last path segment of the dataset's resource URI.
    pub const fn slug(self) -> &'static str {
        match self {
            Self::SofrCurve => "sofr-curve",
            Self::TreasuryCurve => "treasury-curve",
            Self::EurCurve => "eur-curve",
            Self::FxRates => "fx-rates",
            Self::EquityVolSurface => "equity-vol-surface",
            Self::SwaptionVolCube => "swaption-vol-cube",
            Self::CapfloorVolSurface => "capfloor-vol-surface",
            Self::CreditSpreadsIg => "credit-spreads-ig",
            Self::CreditSpreadsHy => "credit-spreads-hy",
            Self::EquityBasket => "equity-basket",
            Self::HistoricalScenarios => "historical-scenarios",
        }
    }

    /// Finds the dataset whose [`slug`](Self::slug) is `slug`.
    pub fn from_slug(slug: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|dataset| dataset.slug() == slug)
    }

    /// Human-readable title.
    pub const fn title(self) -> &'static str {
        match self {
            Self::SofrCurve => "USD SOFR Yield Curve",
            Self::TreasuryCurve => "US Treasury Curve & Benchmark Bonds",
            Self::EurCurve => "EUR Yield Curve",
            Self::FxRates => "FX Spots & Volatilities (EUR/USD, GBP/USD, USD/JPY)",
            Self::EquityVolSurface => "Equity Index Option Chain & Vol Surface",
            Self::SwaptionVolCube => "USD Swaption ATM Matrix & SABR Cube",
            Self::CapfloorVolSurface => "USD Cap/Floor Term Volatility Surface",
            Self::CreditSpreadsIg => "Investment Grade Par CDS Spreads",
            Self::CreditSpreadsHy => "High Yield Par CDS Spreads",
            Self::EquityBasket => "4-Asset Equity Basket & Correlation Matrix",
            Self::HistoricalScenarios => "One-Year Daily History for Historical VaR",
        }
    }

    /// Builds the dataset for the last day of `path`.
    fn build(self, path: &[MarketState]) -> Result<Value, String> {
        let state = path.last().ok_or("The simulated path is empty.")?;
        let date = state.date;
        let sofr = rounded_curve(state.sofr_nss());
        let equity = rounded_equity(state);
        match self {
            Self::SofrCurve => market_data::sofr_curve(date, "simulated-daily", sofr),
            Self::TreasuryCurve => market_data::treasury_curve(
                date,
                "simulated-daily",
                rounded_curve(state.treasury_nss()),
            ),
            Self::EurCurve => market_data::eur_curve(date, rounded_curve(state.eur_nss())),
            Self::FxRates => Ok(fx_rates(state)),
            Self::EquityVolSurface => market_data::equity_vol_surface(date, equity),
            Self::SwaptionVolCube => {
                market_data::swaption_vol_cube(date, sofr, state.rate_vol_scale())
            }
            Self::CapfloorVolSurface => market_data::capfloor_vol_surface(
                date,
                sofr,
                state.rate_vol_scale(),
                sofr.zero_rate(5.0),
            ),
            Self::CreditSpreadsIg => {
                market_data::credit_spreads(date, state.investment_grade(), sofr)
            }
            Self::CreditSpreadsHy => market_data::credit_spreads(date, state.high_yield(), sofr),
            Self::EquityBasket => {
                market_data::equity_basket(date, equity.rate, state.equity_vol_scale())
            }
            Self::HistoricalScenarios => historical_scenarios(path),
        }
    }
}

fn rounded_equity(state: &MarketState) -> EquityParams {
    let EquityParams { spot, rate, v0 } = state.equity();
    EquityParams {
        spot: round6(spot),
        rate: round6(rate),
        v0: round6(v0),
    }
}

fn rounded_curve(nss: NssParams) -> NssParams {
    NssParams {
        beta0: round6(nss.beta0),
        beta1: round6(nss.beta1),
        beta2: round6(nss.beta2),
        beta3: round6(nss.beta3),
        ..nss
    }
}

/// Last [`HISTORY_DAYS`] days of `path`, in the scenario format of `compute_historical_var`.
fn historical_scenarios(path: &[MarketState]) -> Result<Value, String> {
    let history = &path[path.len().saturating_sub(HISTORY_DAYS)..];
    let last = history.last().ok_or("The simulated path is empty.")?;
    let snapshots = history
        .iter()
        .map(history_snapshot)
        .collect::<Result<Vec<_>, _>>()?;
    Ok(json!({
        "metadata": {
            "description": "Daily USD SOFR and EUR curves, EUR/USD spot and volatility, and equity index spot and 1Y at-the-money volatility",
            "base_currency": "USD",
            "evaluation_date": last.date,
            "start_date": history[0].date,
            "num_dates": history.len()
        },
        "pillar_tenors": HISTORY_PILLARS.map(|(tenor, _)| tenor),
        "snapshots": snapshots
    }))
}

fn history_snapshot(state: &MarketState) -> Result<Value, String> {
    // Pillars sit on calendar dates measured in Actual/365, as compute_historical_var places them.
    let pillar_times = HISTORY_PILLARS
        .iter()
        .map(|&(_, months)| {
            let pillar = state.date.checked_add_months(Months::new(months))?;
            Some((pillar - state.date).num_days() as f64 / 365.0)
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("A curve pillar date is out of range.")?;
    let discount_factors = |nss: NssParams| -> Vec<f64> {
        let curve = rounded_curve(nss);
        pillar_times
            .iter()
            .map(|&t| round8(curve.discount_factor(t)))
            .collect()
    };
    let equity = rounded_equity(state);
    let [eur_usd, ..] = state.fx_rates();
    Ok(json!({
        "date": state.date,
        "discount_factors": {
            "USD": discount_factors(state.sofr_nss()),
            "EUR": discount_factors(state.eur_nss())
        },
        "fx_spots": { "EUR": round6(eur_usd.spot) },
        "fx_vols": { "EUR": round6(eur_usd.vol) },
        "equity_spots": { HISTORY_EQUITY_ID: equity.spot },
        "equity_vols": { HISTORY_EQUITY_ID: market_data::one_year_atm_vol(state.date, equity)? }
    }))
}

fn round8(x: f64) -> f64 {
    (x * 1e8).round() / 1e8
}

fn fx_rates(state: &MarketState) -> Value {
    let mut pairs = Map::new();
    let mut usd_per_unit = Map::new();
    for fx in state.fx_rates() {
        let spot = round6(fx.spot);
        let (currency, usd_value) = match fx.pair.strip_prefix("USD") {
            Some(foreign) => (foreign, 1.0 / spot),
            None => (&fx.pair[..3], spot),
        };
        pairs.insert(
            fx.pair.to_string(),
            json!({ "spot": spot, "vol_decimal": round6(fx.vol) }),
        );
        usd_per_unit.insert(currency.to_string(), json!(round6(usd_value)));
    }
    json!({
        "metadata": {
            "model": "Correlated mean-reverting log spots",
            "evaluation_date": state.date
        },
        "pairs": pairs,
        // Matches the `fx_spot` convention of compute_portfolio_xva with a USD base currency.
        "usd_per_unit": usd_per_unit
    })
}

/// Business day within the supported history; only [`MarketDate::resolve`] creates one.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MarketDate(NaiveDate);

impl MarketDate {
    /// Resolves `requested` (or the latest day if `None`) as seen on `today`.
    ///
    /// Weekends and US holidays resolve to the previous business day.
    pub fn resolve(requested: Option<NaiveDate>, today: NaiveDate) -> Result<Self, String> {
        let date = requested.unwrap_or(today);
        if date > today {
            return Err(format!(
                "Market date {date} is in the future; the latest available date is {today}."
            ));
        }
        let earliest = today
            .checked_sub_months(Months::new(HISTORY_MONTHS))
            .ok_or("Market date is out of range.")?;
        if date < earliest {
            return Err(format!(
                "Market date {date} is too old; the earliest available date is {earliest}."
            ));
        }
        previous_or_same_business_day(date).map(Self)
    }

    /// The resolved business day.
    pub const fn get(self) -> NaiveDate {
        self.0
    }
}

/// One dataset on one business day.
#[derive(Debug, Clone)]
pub struct MarketSnapshot {
    /// Business day the data belongs to.
    pub date: MarketDate,
    /// JSON payload in tool-argument format.
    pub data: Arc<Value>,
}

type CacheKey = (MarketDate, MarketDataset);

#[derive(Default)]
struct DatasetCache {
    entries: HashMap<CacheKey, Arc<Value>>,
    insertion_order: VecDeque<CacheKey>,
}

/// Size-limited cache in front of the deterministic generator.
///
/// Losing an entry is harmless: rebuilding it gives identical data.
#[derive(Default)]
pub struct MarketStore {
    cache: Mutex<DatasetCache>,
}

impl MarketStore {
    /// Process-wide store. Its contents are a pure function of date, so sharing it is safe.
    pub fn global() -> &'static Self {
        static STORE: LazyLock<MarketStore> = LazyLock::new(MarketStore::default);
        &STORE
    }

    /// Returns `dataset` for `requested`, or for the latest business day if `None`.
    ///
    /// Building a missing dataset is CPU-bound, so call this from a blocking thread.
    pub fn get(
        &self,
        dataset: MarketDataset,
        requested: Option<NaiveDate>,
    ) -> Result<MarketSnapshot, String> {
        let date = MarketDate::resolve(requested, Utc::now().date_naive())?;
        let data = self.load(dataset, date)?;
        Ok(MarketSnapshot { date, data })
    }

    fn load(&self, dataset: MarketDataset, date: MarketDate) -> Result<Arc<Value>, String> {
        let key = (date, dataset);
        if let Some(hit) = self.lock().entries.get(&key) {
            return Ok(Arc::clone(hit));
        }
        // Built without holding the lock; a concurrent duplicate build yields the same value.
        let data = Arc::new(build(dataset, date)?);
        let mut cache = self.lock();
        if cache.entries.insert(key, Arc::clone(&data)).is_none() {
            cache.insertion_order.push_back(key);
            if cache.insertion_order.len() > MAX_CACHED_DATASETS
                && let Some(oldest) = cache.insertion_order.pop_front()
            {
                cache.entries.remove(&oldest);
            }
        }
        Ok(data)
    }

    fn lock(&self) -> MutexGuard<'_, DatasetCache> {
        self.cache.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn build(dataset: MarketDataset, date: MarketDate) -> Result<Value, String> {
    let path = simulate_until(date.get())?;
    if path.last().is_none_or(|state| state.date != date.get()) {
        return Err(format!("No simulated market exists for {}.", date.get()));
    }
    let mut payload = dataset
        .build(&path)
        .map_err(|e| format!("Building {} for {}: {e}", dataset.slug(), date.get()))?;
    payload["metadata"]["simulated"] = json!(true);
    payload["metadata"]["generator_version"] = json!(GENERATOR_VERSION);
    Ok(payload)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cache::CurveCache;
    use crate::registry::ToolRegistry;

    fn date(text: &str) -> NaiveDate {
        text.parse().expect("test date")
    }

    #[test]
    fn market_date_rejects_future_and_too_old_dates() {
        let today = date("2026-12-20"); // Sunday
        let latest = MarketDate::resolve(None, today).expect("latest");
        assert_eq!(latest.get(), date("2026-12-18"));
        assert!(MarketDate::resolve(Some(date("2026-12-21")), today).is_err());
        assert!(MarketDate::resolve(Some(date("2024-12-20")), today).is_ok());
        assert!(MarketDate::resolve(Some(date("2024-12-19")), today).is_err());
    }

    #[test]
    fn rebuilding_after_eviction_gives_identical_data() {
        let store = MarketStore::default();
        let day = MarketDate(date("2026-12-18"));
        let first = store.load(MarketDataset::SofrCurve, day).expect("build");
        let cached = store.load(MarketDataset::SofrCurve, day).expect("cached");
        assert!(Arc::ptr_eq(&first, &cached));
        for state in simulate_until(day.get())
            .expect("path")
            .iter()
            .rev()
            .skip(1)
            .take(MAX_CACHED_DATASETS)
        {
            store
                .load(MarketDataset::FxRates, MarketDate(state.date))
                .expect("fill cache");
        }
        assert_eq!(store.lock().entries.len(), MAX_CACHED_DATASETS);
        let rebuilt = store.load(MarketDataset::SofrCurve, day).expect("rebuild");
        assert!(!Arc::ptr_eq(&first, &rebuilt));
        assert_eq!(first, rebuilt);
    }

    /// Feeds every block named after a tool to that tool and panics if any is rejected.
    fn assert_calibrates(days: &[NaiveDate]) {
        let registry = ToolRegistry::default_catalog();
        let curves = CurveCache::default();
        let mut failures = Vec::new();
        let mut calls = 0;
        for &day in days {
            for dataset in MarketDataset::ALL {
                let payload = match build(dataset, MarketDate(day)) {
                    Ok(payload) => payload,
                    Err(e) => {
                        failures.push(e);
                        continue;
                    }
                };
                for (tool, arguments) in payload.as_object().expect("object payload") {
                    if registry.describe(tool).is_err() {
                        continue;
                    }
                    let arguments = arguments.as_object().expect("arguments").clone();
                    calls += 1;
                    if let Err(e) = registry.execute(tool, arguments, &curves) {
                        failures.push(format!("{day} {tool}: {e}"));
                    }
                }
            }
        }
        assert!(
            failures.is_empty(),
            "{} of {calls} failed:\n{}",
            failures.len(),
            failures.join("\n")
        );
        // Every dataset except FX rates and the VaR history carries at least one tool block.
        assert!(calls >= days.len() * 9);
    }

    #[test]
    fn datasets_calibrate_on_month_ends_and_extreme_days() {
        let path = simulate_until(date("2026-12-18")).expect("path");
        let mut days: Vec<NaiveDate> = path
            .windows(2)
            .filter(|w| w[0].date.format("%m").to_string() != w[1].date.format("%m").to_string())
            .map(|w| w[0].date)
            .collect();
        let measures: [fn(&MarketState) -> f64; 7] = [
            |s| s.sofr_nss().beta0,
            |s| s.sofr_nss().zero_rate(0.0),
            |s| s.eur_nss().zero_rate(0.0),
            |s| s.equity().spot,
            |s| s.equity().v0,
            MarketState::rate_vol_scale,
            |s| s.high_yield().lambda0,
        ];
        for measure in measures {
            let by_measure = |a: &&MarketState, b: &&MarketState| measure(a).total_cmp(&measure(b));
            days.push(path.iter().min_by(by_measure).expect("min").date);
            days.push(path.iter().max_by(by_measure).expect("max").date);
        }
        days.sort_unstable();
        days.dedup();

        assert_calibrates(&days);
    }

    #[test]
    #[ignore = "calibrates every business day; run after changing the generator"]
    fn datasets_calibrate_on_every_business_day() {
        let path = simulate_until(date("2026-12-18")).expect("path");
        let days: Vec<NaiveDate> = path.iter().map(|state| state.date).collect();
        let workers = std::thread::available_parallelism().map_or(2, |n| (n.get() / 2).max(1));
        std::thread::scope(|scope| {
            for chunk in days.chunks(days.len().div_ceil(workers)) {
                scope.spawn(|| assert_calibrates(chunk));
            }
        });
    }

    #[test]
    fn history_ends_on_that_days_market() {
        let day = MarketDate(date("2026-12-18"));
        let history = build(MarketDataset::HistoricalScenarios, day).expect("history");
        let snapshots = history["snapshots"].as_array().expect("snapshots");
        assert_eq!(snapshots.len(), HISTORY_DAYS);
        let last = &snapshots[HISTORY_DAYS - 1];
        assert_eq!(last["date"], json!("2026-12-18"));

        let fx = build(MarketDataset::FxRates, day).expect("fx");
        assert_eq!(last["fx_spots"]["EUR"], fx["pairs"]["EURUSD"]["spot"]);
        assert_eq!(last["fx_vols"]["EUR"], fx["pairs"]["EURUSD"]["vol_decimal"]);

        let equity = build(MarketDataset::EquityVolSurface, day).expect("equity");
        let surface = &equity["build_black_vol_surface"];
        assert_eq!(last["equity_spots"]["SPX"], surface["spot"]);
        // Row 4 is the at-the-money strike and column 2 the one-year expiry.
        assert_eq!(last["equity_vols"]["SPX"], surface["vol_matrix"][4][2]);

        for (dataset, currency) in [
            (MarketDataset::SofrCurve, "USD"),
            (MarketDataset::EurCurve, "EUR"),
        ] {
            let payload = build(dataset, day).expect("curve");
            let arguments = payload["bootstrap_yield_curve"].as_object().expect("block");
            let bootstrapped = ToolRegistry::default_catalog()
                .execute(
                    "bootstrap_yield_curve",
                    arguments.clone(),
                    &CurveCache::default(),
                )
                .expect("bootstrap");
            let points = bootstrapped.result["curve_points"]
                .as_array()
                .expect("points")
                .clone();
            for ((tenor, months), df) in HISTORY_PILLARS
                .iter()
                .zip(last["discount_factors"][currency].as_array().expect("dfs"))
            {
                let point = points
                    .iter()
                    .find(|p| p["tenor"] == *tenor)
                    .expect("curve point at every pillar");
                let years = f64::from(*months) / 12.0;
                let zero = -df.as_f64().expect("df").ln() / years;
                let quoted = -point["discount_factor"].as_f64().expect("df").ln() / years;
                assert!(
                    (zero - quoted).abs() < 5e-4,
                    "{currency} {tenor}: {zero} vs {quoted}"
                );
            }
        }
    }

    #[test]
    fn eur_curve_bootstraps_back_to_the_simulated_zero_rates() {
        let day = date("2026-12-18");
        let state = simulate_until(day).expect("path").pop().expect("state");
        let payload = build(MarketDataset::EurCurve, MarketDate(day)).expect("EUR curve");
        let out = ToolRegistry::default_catalog()
            .execute(
                "bootstrap_yield_curve",
                payload["bootstrap_yield_curve"]
                    .as_object()
                    .expect("arguments")
                    .clone(),
                &CurveCache::default(),
            )
            .expect("bootstrap");
        let text = out.result.to_string();
        let ten_year = out.result["curve_points"]
            .as_array()
            .unwrap_or_else(|| panic!("points missing: {text}"))
            .iter()
            .find(|p| p["tenor"] == "10Y")
            .unwrap_or_else(|| panic!("10Y missing: {text}"));
        let zero = ten_year["zero_rate_decimal"].as_f64().expect("zero rate");
        assert!(
            (zero - state.eur_nss().zero_rate(10.0)).abs() < 2e-4,
            "{zero}"
        );
    }
}
