//! Time-grid helpers shared by the market-model framework
//! (`ql/models/marketmodels/utilities.{hpp,cpp}`).

use rustingale_core::{Result, Time, ql_require};

/// Merges several increasing time grids into one strictly increasing grid and reports,
/// for each input grid, which merged times it contains (`QuantLib::mergeTimes`).
///
/// Returns `(merged_times, is_present)` where `is_present[i][j]` is `true` when
/// `merged_times[j]` belongs to `times[i]`.
pub fn merge_times(times: &[Vec<Time>]) -> (Vec<Time>, Vec<Vec<bool>>) {
    let mut all: Vec<Time> = times.iter().flatten().copied().collect();
    all.sort_by(Time::total_cmp);
    all.dedup();
    let is_present = times
        .iter()
        .map(|grid| {
            all.iter()
                .map(|t| grid.binary_search_by(|x| x.total_cmp(t)).is_ok())
                .collect()
        })
        .collect();
    (all, is_present)
}

/// Flags which elements of `set` also appear in `subset` (`QuantLib::isInSubset`).
///
/// Both slices must be strictly increasing.
///
/// # Errors
/// Returns an error if `subset` is non-empty and longer than `set`.
#[expect(clippy::float_cmp, reason = "exact membership test, as in C++")]
pub fn is_in_subset(set: &[Time], subset: &[Time]) -> Result<Vec<bool>> {
    let mut result = vec![false; set.len()];
    if subset.is_empty() {
        return Ok(result);
    }
    ql_require!(
        set.len() >= subset.len(),
        "set is required to be larger or equal than subset"
    );
    for (flag, &element) in result.iter_mut().zip(set) {
        // Mirrors the C++ scan: stop at the first subset element not below `element`.
        *flag = subset
            .iter()
            .find(|&&s| element <= s)
            .is_some_and(|&s| element == s);
    }
    Ok(result)
}

/// Checks that `times` is non-empty, starts strictly after zero and is strictly increasing
/// (`QuantLib::checkIncreasingTimes`).
///
/// # Errors
/// Returns an error describing the first violated condition.
pub fn check_increasing_times(times: &[Time]) -> Result<()> {
    ql_require!(!times.is_empty(), "at least one time is required");
    ql_require!(
        times[0] > 0.0,
        "first time ({}) must be greater than zero",
        times[0]
    );
    for (i, w) in times.windows(2).enumerate() {
        ql_require!(
            w[1] - w[0] > 0.0,
            "non increasing rate times: times[{i}]={}, times[{}]={}",
            w[0],
            i + 1,
            w[1]
        );
    }
    Ok(())
}

/// Validates `times` like [`check_increasing_times`] (requiring at least two points) and
/// returns the accrual periods `taus[i] = times[i+1] - times[i]`
/// (`QuantLib::checkIncreasingTimesAndCalculateTaus`).
///
/// # Errors
/// Returns an error if fewer than two times are given, the first is not positive, or the
/// grid is not strictly increasing.
pub fn check_increasing_times_and_calculate_taus(times: &[Time]) -> Result<Vec<Time>> {
    ql_require!(
        times.len() > 1,
        "at least two times are required, {} provided",
        times.len()
    );
    check_increasing_times(times)?;
    Ok(times.windows(2).map(|w| w[1] - w[0]).collect())
}
