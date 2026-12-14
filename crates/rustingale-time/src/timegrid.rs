//! Discrete time grid matching `ql/timegrid.hpp` and `ql/timegrid.cpp`.

use rustingale_core::{QlError, Result, Size, Time, close_enough};
use std::ops::Index;

/// Ordered discrete grid of non-negative times (`QuantLib::TimeGrid`).
///
/// # Examples
///
/// ```
/// use rustingale_time::TimeGrid;
///
/// let grid = TimeGrid::new(1.0, 4)?;
/// assert_eq!(grid.len(), 5);
/// assert_eq!(grid.closest_time(0.26), 0.25);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TimeGrid {
    times: Vec<Time>,
    dt: Vec<Time>,
    mandatory_times: Vec<Time>,
}

impl TimeGrid {
    /// Builds a regularly spaced time grid on `[0, end]` with `steps` intervals.
    pub fn new(end: Time, steps: Size) -> Result<Self> {
        if !end.is_finite() {
            return Err(QlError::InvalidArgument(format!(
                "non-finite end time ({end}) not allowed"
            )));
        }
        if end <= 0.0 {
            return Err(QlError::InvalidArgument(format!(
                "negative or zero end time not allowed: {end}"
            )));
        }
        if steps == 0 {
            return Err(QlError::InvalidArgument("steps must be positive".into()));
        }
        let dt_val = end / (steps as Time);
        let mut times = Vec::with_capacity(steps + 1);
        for i in 0..=steps {
            times.push(dt_val * (i as Time));
        }
        Ok(Self {
            times,
            dt: vec![dt_val; steps],
            mandatory_times: vec![end],
        })
    }

    /// Builds a time grid containing only the mandatory points (plus `0.0` if absent).
    pub fn from_mandatory_times(times_iter: impl IntoIterator<Item = Time>) -> Result<Self> {
        let mut mandatory_times: Vec<Time> = times_iter.into_iter().collect();
        if mandatory_times.is_empty() {
            return Err(QlError::InvalidArgument("empty time sequence".into()));
        }
        if let Some(&bad) = mandatory_times.iter().find(|t| !t.is_finite() || **t < 0.0) {
            return Err(QlError::InvalidArgument(format!(
                "times must be finite and non-negative, got {bad}"
            )));
        }
        mandatory_times.sort_by(f64::total_cmp);
        mandatory_times.dedup_by(|a, b| close_enough(*a, *b));

        let mut times = Vec::with_capacity(mandatory_times.len() + 1);
        if mandatory_times[0] > 0.0 {
            times.push(0.0);
        }
        times.extend_from_slice(&mandatory_times);

        let dt = times.windows(2).map(|w| w[1] - w[0]).collect();
        Ok(Self {
            times,
            dt,
            mandatory_times,
        })
    }

    /// Builds a time grid including all mandatory times plus intermediate regularly spaced
    /// points targeting `steps` total intervals (or automatic spacing if `steps == 0`).
    pub fn from_mandatory_times_with_steps(
        times_iter: impl IntoIterator<Item = Time>,
        steps: Size,
    ) -> Result<Self> {
        let mut mandatory_times: Vec<Time> = times_iter.into_iter().collect();
        if mandatory_times.is_empty() {
            return Err(QlError::InvalidArgument("empty time sequence".into()));
        }
        if let Some(&bad) = mandatory_times.iter().find(|t| !t.is_finite() || **t < 0.0) {
            return Err(QlError::InvalidArgument(format!(
                "times must be finite and non-negative, got {bad}"
            )));
        }
        mandatory_times.sort_by(f64::total_cmp);
        mandatory_times.dedup_by(|a, b| close_enough(*a, *b));

        let last = *mandatory_times
            .last()
            .expect("mandatory_times verified non-empty above");
        let dt_max = if steps == 0 {
            let mut diffs: Vec<Time> = Vec::with_capacity(mandatory_times.len());
            diffs.push(mandatory_times[0]);
            for w in mandatory_times.windows(2) {
                diffs.push(w[1] - w[0]);
            }
            if !diffs.is_empty() && diffs[0] == 0.0 {
                diffs.remove(0);
            }
            diffs.into_iter().min_by(f64::total_cmp).ok_or_else(|| {
                QlError::InvalidArgument("not enough distinct points in time grid".into())
            })?
        } else {
            last / (steps as Time)
        };

        let mut period_begin = 0.0;
        let mut times = vec![period_begin];
        for &period_end in &mandatory_times {
            if period_end != 0.0 {
                let n_steps = (((period_end - period_begin) / dt_max).round() as Size).max(1);
                let dt_step = (period_end - period_begin) / (n_steps as Time);
                for n in 1..=n_steps {
                    times.push(period_begin + (n as Time) * dt_step);
                }
            }
            period_begin = period_end;
        }

        let dt = times.windows(2).map(|w| w[1] - w[0]).collect();
        Ok(Self {
            times,
            dt,
            mandatory_times,
        })
    }

    /// Returns the index `i` such that `grid[i]` matches `t` within `close_enough`,
    /// or an error if no node matches.
    pub fn index(&self, t: Time) -> Result<Size> {
        let i = self.closest_index(t);
        if close_enough(t, self.times[i]) {
            Ok(i)
        } else if t < self.times[0] {
            Err(QlError::OutOfRange(format!(
                "using inadequate time grid: all nodes are later than t = {t:.12} (earliest is {:.12})",
                self.times[0]
            )))
        } else if let Some(&last_time) = self.times.last().filter(|&&last| t > last) {
            Err(QlError::OutOfRange(format!(
                "using inadequate time grid: all nodes are earlier than t = {t:.12} (latest is {last_time:.12})"
            )))
        } else {
            let (j, k) = if t > self.times[i] {
                (i, i + 1)
            } else {
                (i - 1, i)
            };
            Err(QlError::OutOfRange(format!(
                "using inadequate time grid: nodes closest to t = {t:.12} are {:.12} and {:.12}",
                self.times[j], self.times[k]
            )))
        }
    }

    /// Returns the index `i` such that `grid[i]` is closest to `t`.
    pub fn closest_index(&self, t: Time) -> Size {
        let idx = self.times.partition_point(|&x| x < t);
        if idx == 0 {
            0
        } else if idx == self.times.len() {
            self.times.len() - 1
        } else {
            let dt1 = self.times[idx] - t;
            let dt2 = t - self.times[idx - 1];
            if dt1 < dt2 { idx } else { idx - 1 }
        }
    }

    /// Returns the grid time closest to `t`.
    pub fn closest_time(&self, t: Time) -> Time {
        self.times[self.closest_index(t)]
    }

    /// Returns the mandatory times passed at construction.
    pub fn mandatory_times(&self) -> &[Time] {
        &self.mandatory_times
    }

    /// Returns the `i`-th time step `times[i + 1] - times[i]`.
    pub fn dt(&self, i: Size) -> Time {
        self.dt[i]
    }

    /// Returns all grid times as a slice.
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// Returns the number of grid points.
    pub fn len(&self) -> Size {
        self.times.len()
    }

    /// Returns `true` if the grid has no points.
    pub fn is_empty(&self) -> bool {
        self.times.is_empty()
    }

    /// Returns the first grid time, if any.
    pub fn front(&self) -> Option<Time> {
        self.times.first().copied()
    }

    /// Returns the last grid time, if any.
    pub fn back(&self) -> Option<Time> {
        self.times.last().copied()
    }

    /// Iterates over the grid times in ascending order.
    pub fn iter(&self) -> std::slice::Iter<'_, Time> {
        self.times.iter()
    }
}

impl Index<Size> for TimeGrid {
    type Output = Time;

    fn index(&self, index: Size) -> &Self::Output {
        &self.times[index]
    }
}

impl<'a> IntoIterator for &'a TimeGrid {
    type Item = &'a Time;
    type IntoIter = std::slice::Iter<'a, Time>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}
