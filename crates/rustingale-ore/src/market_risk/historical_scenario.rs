//! Historical market scenario loading and MPOR window shift generator
//! (`OREAnalytics::HistoricalScenarioLoader` & `HistoricalScenarioGenerator`).

use crate::market_risk::risk_factor::{ReturnConfiguration, RiskFactorKey};
use rustingale_core::{QlError, Real, Result, ql_require};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Month, TimeUnit};
use std::collections::{BTreeMap, HashMap};
use std::path::Path;

/// Single point-in-time market scenario mapping [`RiskFactorKey`]s to values.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct MarketScenario {
    /// Scenario valuation date.
    pub date: Date,
    /// Descriptive scenario label (e.g., `"2018-01-09 -> 2018-01-24"`).
    pub label: String,
    /// Factor values keyed by canonical [`RiskFactorKey`].
    pub values: BTreeMap<RiskFactorKey, Real>,
}

impl MarketScenario {
    /// Creates an empty [`MarketScenario`] for `date`.
    #[must_use]
    pub fn new(date: Date, label: impl Into<String>) -> Self {
        Self {
            date,
            label: label.into(),
            values: BTreeMap::new(),
        }
    }

    /// Inserts or updates a risk-factor value.
    pub fn insert(&mut self, key: RiskFactorKey, value: Real) {
        self.values.insert(key, value);
    }

    /// Looks up a risk-factor value by key.
    pub fn get(&self, key: &RiskFactorKey) -> Result<Real> {
        self.values.get(key).copied().ok_or_else(|| {
            QlError::InvalidArgument(format!("missing risk factor '{key}' on {}", self.date))
        })
    }

    /// Extracts ordered values `0..count` for keys `(key_type, name, i)`.
    pub fn curve_values(
        &self,
        key_type: crate::market_risk::risk_factor::RiskFactorKeyType,
        name: &str,
        count: usize,
    ) -> Result<Vec<Real>> {
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let key = RiskFactorKey::new(key_type, name, i);
            out.push(self.get(&key)?);
        }
        Ok(out)
    }
}

/// Chronologically ordered table of historical market scenarios.
#[derive(Debug, Clone)]
pub struct HistoricalScenarioLoader {
    scenarios: Vec<MarketScenario>,
    date_to_idx: HashMap<Date, usize>,
}

impl HistoricalScenarioLoader {
    /// Builds a loader from scenarios, validating strict date ordering (`len >= 2`).
    pub fn from_scenarios(scenarios: Vec<MarketScenario>) -> Result<Self> {
        ql_require!(
            scenarios.len() >= 2,
            "HistoricalScenarioLoader requires at least 2 historical dates"
        );
        let mut date_to_idx = HashMap::with_capacity(scenarios.len());
        for (idx, sc) in scenarios.iter().enumerate() {
            if idx > 0 {
                ql_require!(
                    sc.date > scenarios[idx - 1].date,
                    "historical scenarios must have strictly increasing dates ({} <= {})",
                    sc.date,
                    scenarios[idx - 1].date
                );
            }
            date_to_idx.insert(sc.date, idx);
        }
        Ok(Self {
            scenarios,
            date_to_idx,
        })
    }

    /// Parses ORE's `scenarios.csv` format (`Date,Scenario,Numeraire,<RiskFactorKey>...`).
    pub fn from_ore_csv(csv_text: &str) -> Result<Self> {
        let mut lines = csv_text
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty());
        let header_line = lines.next().ok_or_else(|| {
            QlError::InvalidArgument("ORE scenarios CSV is empty".into())
        })?;
        let headers: Vec<&str> = header_line.split(',').map(str::trim).collect();
        ql_require!(
            headers.len() >= 4,
            "ORE scenarios CSV header must contain Date, Scenario, Numeraire, and >=1 risk factor"
        );

        let mut col_keys: Vec<(usize, RiskFactorKey)> = Vec::with_capacity(headers.len() - 3);
        for (col_idx, &col) in headers.iter().enumerate().skip(3) {
            col_keys.push((col_idx, RiskFactorKey::parse(col)?));
        }

        let mut scenarios = Vec::new();
        for (row_num, line) in lines.enumerate() {
            let fields: Vec<&str> = line.split(',').map(str::trim).collect();
            ql_require!(
                fields.len() == headers.len(),
                "CSV row {} has {} fields, expected {}",
                row_num + 2,
                fields.len(),
                headers.len()
            );
            let date = parse_ore_date(fields[0])?;
            let mut scen = MarketScenario::new(date, fields[1]);
            for (col_idx, key) in &col_keys {
                let val = fields[*col_idx].parse::<Real>().map_err(|e| {
                    QlError::InvalidArgument(format!(
                        "invalid float at row {} col {}: {e}",
                        row_num + 2,
                        headers[*col_idx]
                    ))
                })?;
                ql_require!(
                    val.is_finite(),
                    "non-finite value at row {} col {}",
                    row_num + 2,
                    headers[*col_idx]
                );
                scen.insert(key.clone(), val);
            }
            scenarios.push(scen);
        }
        Self::from_scenarios(scenarios)
    }

    /// Reads and parses an ORE `scenarios.csv` file from disk.
    pub fn from_ore_csv_file(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path).map_err(|e| {
            QlError::InvalidArgument(format!(
                "failed to read ORE scenario file '{}': {e}",
                path.display()
            ))
        })?;
        Self::from_ore_csv(&text)
    }

    /// All chronological scenarios loaded.
    #[must_use]
    pub fn scenarios(&self) -> &[MarketScenario] {
        &self.scenarios
    }

    /// Retrieves a scenario by exact date.
    pub fn get(&self, date: Date) -> Result<&MarketScenario> {
        let &idx = self.date_to_idx.get(&date).ok_or_else(|| {
            QlError::InvalidArgument(format!("no historical scenario found for {date}"))
        })?;
        Ok(&self.scenarios[idx])
    }

    /// Returns whether `date` exists in the loaded historical table.
    #[must_use]
    pub fn contains_date(&self, date: Date) -> bool {
        self.date_to_idx.contains_key(&date)
    }
}

/// Generated historical shock scenario for one `(start_date, end_date)` MPOR window.
#[derive(Debug, Clone)]
pub struct HistoricalScenarioWindow {
    /// Start date `d1` of the historical MPOR window.
    pub start_date: Date,
    /// End date `d2` of the historical MPOR window (`d1 + mpor_days` on `mpor_calendar`).
    pub end_date: Date,
    /// Shocked market scenario obtained by applying `(d1 -> d2)` moves onto `base_scenario`.
    pub scenario: MarketScenario,
}

/// Generates shocked market scenarios by applying MPOR historical returns onto a base market
/// (`OREAnalytics::HistoricalScenarioGenerator`).
#[derive(Debug, Clone)]
pub struct HistoricalScenarioGenerator {
    loader: HistoricalScenarioLoader,
    base_scenario: MarketScenario,
    return_config: ReturnConfiguration,
    calendar: Calendar,
    mpor_days: i32,
    overlapping: bool,
    window_pairs: Vec<(Date, Date)>,
}

impl HistoricalScenarioGenerator {
    /// Constructs a [`HistoricalScenarioGenerator`] and precomputes valid MPOR `(d1, d2)` windows.
    ///
    /// Matches `OREAnalytics::HistoricalScenarioGenerator::setDates()`: each candidate `d1`
    /// advances `mpor_days` business days on `calendar`; the window is included iff `d2` is
    /// present in `loader` and falls inside `[period_start, period_end]`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors ORE HistoricalScenarioGenerator explicit date/calendar configuration"
    )]
    pub fn new(
        loader: HistoricalScenarioLoader,
        base_scenario: MarketScenario,
        return_config: ReturnConfiguration,
        calendar: Calendar,
        mpor_days: i32,
        overlapping: bool,
        period_start: Option<Date>,
        period_end: Option<Date>,
    ) -> Result<Self> {
        ql_require!(mpor_days > 0, "mpor_days ({mpor_days}) must be positive");
        let scenarios = loader.scenarios();
        let n = scenarios.len();
        let mut window_pairs = Vec::new();
        let mut i = 0;
        while i < n {
            let s_date = scenarios[i].date;
            let e_date = calendar.advance(
                s_date,
                mpor_days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            let in_bounds = period_start.is_none_or(|ps| e_date >= ps)
                && period_end.is_none_or(|pe| e_date <= pe);
            if loader.contains_date(e_date) && in_bounds {
                window_pairs.push((s_date, e_date));
            }
            if overlapping {
                i += 1;
            } else if let Some(&next_idx) = loader.date_to_idx.get(&e_date) {
                i = next_idx;
            } else {
                i = scenarios.partition_point(|sc| sc.date <= e_date);
            }
        }
        ql_require!(
            !window_pairs.is_empty(),
            "no valid MPOR ({mpor_days}D) historical windows found in scenario dates"
        );
        Ok(Self {
            loader,
            base_scenario,
            return_config,
            calendar,
            mpor_days,
            overlapping,
            window_pairs,
        })
    }

    /// Number of valid historical MPOR windows.
    #[must_use]
    pub fn num_windows(&self) -> usize {
        self.window_pairs.len()
    }

    /// Precomputed `(start_date, end_date)` window boundaries.
    #[must_use]
    pub fn windows(&self) -> &[(Date, Date)] {
        &self.window_pairs
    }

    /// Unshocked base scenario.
    #[must_use]
    pub const fn base_scenario(&self) -> &MarketScenario {
        &self.base_scenario
    }

    /// Business-day calendar used for MPOR stepping.
    #[must_use]
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// Holding period in business days (`mpor_days`).
    #[must_use]
    pub const fn mpor_days(&self) -> i32 {
        self.mpor_days
    }

    /// Whether rolling overlapping MPOR windows are used.
    #[must_use]
    pub const fn overlapping(&self) -> bool {
        self.overlapping
    }

    /// Computes the valuation date for scenario `window_idx` (`base_date` for clean P&L,
    /// or `calendar.advance(base_date, mpor_days, Days)` when `include_theta` is enabled).
    pub fn scenario_date(&self, include_theta: bool) -> Result<Date> {
        if include_theta {
            self.calendar.advance(
                self.base_scenario.date,
                self.mpor_days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
        } else {
            Ok(self.base_scenario.date)
        }
    }

    /// Generates all shocked window scenarios simultaneously across every factor.
    pub fn generate_all(&self, include_theta: bool) -> Result<Vec<HistoricalScenarioWindow>> {
        self.generate_filtered(include_theta, |_| true)
    }

    /// Generates shocked window scenarios while shocking only keys matching `predicate`
    /// (all other keys remain fixed at `base_scenario` values).
    pub fn generate_filtered<F>(
        &self,
        include_theta: bool,
        predicate: F,
    ) -> Result<Vec<HistoricalScenarioWindow>>
    where
        F: Fn(&RiskFactorKey) -> bool,
    {
        let scen_date = self.scenario_date(include_theta)?;
        let mut out = Vec::with_capacity(self.window_pairs.len());
        for &(d1, d2) in &self.window_pairs {
            let s1 = self.loader.get(d1)?;
            let s2 = self.loader.get(d2)?;
            let label = format!("{d1} -> {d2}");
            let mut shocked = MarketScenario::new(scen_date, label);
            for (key, &base_val) in &self.base_scenario.values {
                let next_val = if predicate(key) {
                    let v1 = s1.get(key)?;
                    let v2 = s2.get(key)?;
                    let ret = self.return_config.return_value(key, v1, v2)?;
                    self.return_config.apply_return(key, base_val, ret)?
                } else {
                    base_val
                };
                shocked.insert(key.clone(), next_val);
            }
            out.push(HistoricalScenarioWindow {
                start_date: d1,
                end_date: d2,
                scenario: shocked,
            });
        }
        Ok(out)
    }

    /// Generates a shocked [`MarketScenario`] for `window_idx` moving only `target_key`.
    pub fn generate_single_factor_shock(
        &self,
        window_idx: usize,
        target_key: &RiskFactorKey,
        include_theta: bool,
    ) -> Result<MarketScenario> {
        let &(d1, d2) = self.window_pairs.get(window_idx).ok_or_else(|| {
            QlError::OutOfRange(format!("window_idx {window_idx} out of bounds"))
        })?;
        let s1 = self.loader.get(d1)?;
        let s2 = self.loader.get(d2)?;
        let scen_date = self.scenario_date(include_theta)?;
        let mut shocked = self.base_scenario.clone();
        shocked.date = scen_date;
        shocked.label = format!("{d1} -> {d2} [{target_key}]");
        let base_val = self.base_scenario.get(target_key)?;
        let v1 = s1.get(target_key)?;
        let v2 = s2.get(target_key)?;
        let ret = self.return_config.return_value(target_key, v1, v2)?;
        let next_val = self.return_config.apply_return(target_key, base_val, ret)?;
        shocked.insert(target_key.clone(), next_val);
        Ok(shocked)
    }
}

/// Parses ORE dates encoded as `DD/MM/YYYY` or `YYYY-MM-DD`.
pub fn parse_ore_date(raw: &str) -> Result<Date> {
    let s = raw.trim();
    if let Some((y, rest)) = s.split_once('-') {
        let (m, d) = rest.split_once('-').ok_or_else(|| {
            QlError::InvalidArgument(format!("invalid YYYY-MM-DD date '{s}'"))
        })?;
        return build_ymd(y, m, d, s);
    }
    if let Some((d, rest)) = s.split_once('/') {
        let (m, y) = rest.split_once('/').ok_or_else(|| {
            QlError::InvalidArgument(format!("invalid DD/MM/YYYY date '{s}'"))
        })?;
        return build_ymd(y, m, d, s);
    }
    Err(QlError::InvalidArgument(format!(
        "unrecognized ORE date format '{s}' (expected YYYY-MM-DD or DD/MM/YYYY)"
    )))
}

fn build_ymd(y_str: &str, m_str: &str, d_str: &str, raw: &str) -> Result<Date> {
    let year: i32 = y_str
        .parse()
        .map_err(|_| QlError::InvalidArgument(format!("invalid year in date '{raw}'")))?;
    let m_num: u8 = m_str
        .parse()
        .map_err(|_| QlError::InvalidArgument(format!("invalid month in date '{raw}'")))?;
    let day: i32 = d_str
        .parse()
        .map_err(|_| QlError::InvalidArgument(format!("invalid day in date '{raw}'")))?;
    let month = match m_num {
        1 => Month::January,
        2 => Month::February,
        3 => Month::March,
        4 => Month::April,
        5 => Month::May,
        6 => Month::June,
        7 => Month::July,
        8 => Month::August,
        9 => Month::September,
        10 => Month::October,
        11 => Month::November,
        12 => Month::December,
        _ => {
            return Err(QlError::InvalidArgument(format!(
                "month out of 1..=12 in date '{raw}'"
            )));
        }
    };
    Date::new(day, month, year)
}
