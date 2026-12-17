//! Simulation date grid (`OREData/ored/utilities/dategrid.{hpp,cpp}`).
//!
//! Unlike ORE C++ which reads `Settings::instance().evaluationDate()`, every
//! constructor here takes `asof_date: Date` explicitly so there is zero global
//! mutable state.

use rustingale_core::{Integer, QlError, Result, Time, ql_require};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeGrid, TimeUnit};

/// Parses a period string such as `"3M"`, `"1Y"`, `"2W"`, `"1D"`, or `"0D"`.
pub fn parse_period(spec: &str) -> Result<Period> {
    let trimmed = spec.trim();
    ql_require!(!trimmed.is_empty(), "empty period string");
    let unit_idx = trimmed
        .find(|c: char| !c.is_ascii_digit() && c != '-' && c != '+')
        .ok_or_else(|| QlError::InvalidArgument(format!("missing unit in period '{trimmed}'")))?;
    let (num_str, unit_str) = trimmed.split_at(unit_idx);
    let n: Integer = num_str
        .parse()
        .map_err(|_| QlError::InvalidArgument(format!("invalid length in period '{trimmed}'")))?;
    let unit = match unit_str.trim().to_ascii_uppercase().as_str() {
        "D" | "DAYS" | "DAY" => TimeUnit::Days,
        "W" | "WEEKS" | "WEEK" => TimeUnit::Weeks,
        "M" | "MONTHS" | "MONTH" => TimeUnit::Months,
        "Y" | "YEARS" | "YEAR" => TimeUnit::Years,
        other => {
            return Err(QlError::InvalidArgument(format!(
                "unsupported time unit '{other}' in period '{trimmed}'"
            )));
        }
    };
    Ok(Period::new(n, unit).normalized())
}

/// Simulation date grid (`ore::data::DateGrid`).
///
/// Holds future valuation dates, associated tenors from `asof_date`, year
/// fractions computed via `day_counter`, and the corresponding `QuantLib`
/// `TimeGrid` starting at `t = 0.0`.
#[derive(Debug, Clone)]
pub struct DateGrid {
    asof_date: Date,
    calendar: Calendar,
    day_counter: DayCounter,
    tenors: Vec<Period>,
    dates: Vec<Date>,
    times: Vec<Time>,
    time_grid: TimeGrid,
}

impl DateGrid {
    /// Builds a `DateGrid` containing only `asof_date` (`t = 0`).
    pub fn single(asof_date: Date, calendar: Calendar, day_counter: DayCounter) -> Result<Self> {
        let time_grid = TimeGrid::from_mandatory_times([0.0])?;
        Ok(Self {
            asof_date,
            calendar,
            day_counter,
            tenors: vec![Period::new(0, TimeUnit::Days)],
            dates: vec![asof_date],
            times: vec![0.0],
            time_grid,
        })
    }

    /// Builds a `DateGrid` from a grid specification string:
    /// - `"ALPHA"`: quarterly to 10Y, annual to 30Y, quinquennial to 100Y
    /// - `"BETA"`: monthly to 10Y, quarterly to 20Y, annual to 50Y, quinquennial to 100Y
    /// - `"N,Period"` (e.g., `"81,3M"`): `N` uniform steps of `Period`
    /// - `"P1,P2,..."` (e.g., `"1D,2D,1W,1Y,5Y"`): explicit list of tenors
    pub fn from_grid_spec(
        asof_date: Date,
        grid: &str,
        calendar: Calendar,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let tenors = if grid == "ALPHA" {
            let mut out = Vec::new();
            for i in 1..40 {
                out.push(Period::new(i * 3, TimeUnit::Months).normalized());
            }
            for i in 10..30 {
                out.push(Period::new(i, TimeUnit::Years));
            }
            for i in (30..=100).step_by(5) {
                out.push(Period::new(i, TimeUnit::Years));
            }
            out
        } else if grid == "BETA" {
            let mut out = Vec::new();
            for i in 1..119 {
                out.push(Period::new(i, TimeUnit::Months).normalized());
            }
            for i in 40..80 {
                out.push(Period::new(i * 3, TimeUnit::Months).normalized());
            }
            for i in 20..50 {
                out.push(Period::new(i, TimeUnit::Years));
            }
            for i in (50..=100).step_by(5) {
                out.push(Period::new(i, TimeUnit::Years));
            }
            out
        } else {
            let tokens: Vec<&str> = grid.split(',').map(str::trim).collect();
            ql_require!(
                !tokens.is_empty() && !tokens[0].is_empty(),
                "DateGrid: empty grid spec '{grid}'"
            );
            if tokens.len() <= 2
                && let Ok(grid_size) = tokens[0].parse::<i32>()
            {
                ql_require!(
                    grid_size > 0,
                    "DateGrid: gridSize must be positive, spec is '{grid}'"
                );
                let spacing = if tokens.len() == 2 {
                    parse_period(tokens[1])?
                } else {
                    Period::new(1, TimeUnit::Years)
                };
                let mut out = Vec::with_capacity(grid_size as usize);
                if spacing == Period::new(1, TimeUnit::Days) {
                    let mut d = asof_date;
                    for _ in 0..grid_size {
                        d = calendar.advance(
                            d,
                            1,
                            TimeUnit::Days,
                            BusinessDayConvention::Following,
                            false,
                        )?;
                        let n = (d - asof_date) as Integer;
                        out.push(Period::new(n, TimeUnit::Days));
                    }
                } else {
                    for i in 1..=grid_size {
                        out.push(Period::new(i * spacing.length(), spacing.units()).normalized());
                    }
                }
                out
            } else {
                let mut out = Vec::with_capacity(tokens.len());
                for tok in tokens {
                    out.push(parse_period(tok)?);
                }
                out
            }
        };
        Self::from_tenors(asof_date, tenors, calendar, day_counter)
    }

    /// Builds a `DateGrid` from explicit future tenors relative to `asof_date`.
    pub fn from_tenors(
        asof_date: Date,
        tenors: Vec<Period>,
        calendar: Calendar,
        day_counter: DayCounter,
    ) -> Result<Self> {
        ql_require!(!tenors.is_empty(), "DateGrid requires non-empty tenors");
        let mut dates = Vec::with_capacity(tenors.len());
        let mut dedup_tenors = Vec::with_capacity(tenors.len());
        for ten in tenors {
            let d = if ten.units() == TimeUnit::Days {
                let unadj = asof_date.checked_add_days(ten.length())?;
                calendar.adjust(unadj, BusinessDayConvention::Following)
            } else {
                calendar.advance(
                    asof_date,
                    ten.length(),
                    ten.units(),
                    BusinessDayConvention::Following,
                    false,
                )?
            };
            if let Some(&prev) = dates.last() {
                ql_require!(d >= prev, "DateGrid: tenors must be monotonic");
                if d == prev {
                    continue;
                }
            }
            dates.push(d);
            dedup_tenors.push(ten);
        }

        let times: Vec<Time> = dates
            .iter()
            .map(|&d| day_counter.year_fraction(asof_date, d))
            .collect();
        let time_grid = TimeGrid::from_mandatory_times(times.iter().copied())?;
        Ok(Self {
            asof_date,
            calendar,
            day_counter,
            tenors: dedup_tenors,
            dates,
            times,
            time_grid,
        })
    }

    /// Builds a `DateGrid` from strictly increasing future dates relative to `asof_date`.
    pub fn from_dates(
        asof_date: Date,
        dates: Vec<Date>,
        calendar: Calendar,
        day_counter: DayCounter,
    ) -> Result<Self> {
        ql_require!(!dates.is_empty(), "DateGrid requires non-empty dates");
        ql_require!(
            asof_date < dates[0],
            "DateGrid requires first date to be strictly greater than asof_date"
        );
        for w in dates.windows(2) {
            ql_require!(
                w[0] < w[1],
                "DateGrid requires strictly sorted unique dates"
            );
        }
        let tenors: Vec<Period> = dates
            .iter()
            .map(|&d| Period::new((d - asof_date) as Integer, TimeUnit::Days))
            .collect();
        let times: Vec<Time> = dates
            .iter()
            .map(|&d| day_counter.year_fraction(asof_date, d))
            .collect();
        let time_grid = TimeGrid::from_mandatory_times(times.iter().copied())?;
        Ok(Self {
            asof_date,
            calendar,
            day_counter,
            tenors,
            dates,
            times,
            time_grid,
        })
    }

    /// Returns the explicit evaluation (`asof`) date of the grid.
    #[must_use]
    pub const fn asof_date(&self) -> Date {
        self.asof_date
    }

    /// Returns the calendar used to roll tenors.
    #[must_use]
    pub const fn calendar(&self) -> &Calendar {
        &self.calendar
    }

    /// Returns the day counter used to compute simulation times.
    #[must_use]
    pub const fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    /// Returns the deduplicated grid tenors.
    #[must_use]
    pub fn tenors(&self) -> &[Period] {
        &self.tenors
    }

    /// Returns the future simulation dates (`len() == dates().len()`).
    #[must_use]
    pub fn dates(&self) -> &[Date] {
        &self.dates
    }

    /// Returns the year fractions from `asof_date` to each grid date.
    #[must_use]
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the `TimeGrid` starting at `0.0` followed by [`Self::times`].
    #[must_use]
    pub const fn time_grid(&self) -> &TimeGrid {
        &self.time_grid
    }

    /// Number of simulation dates in the grid.
    #[must_use]
    pub fn len(&self) -> usize {
        self.dates.len()
    }

    /// Returns `true` if the grid has no dates.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.dates.is_empty()
    }
}
