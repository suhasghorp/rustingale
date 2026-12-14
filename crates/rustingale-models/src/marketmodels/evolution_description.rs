//! Rate/evolution time grid of a market-model simulation and numeraire helpers
//! (`ql/models/marketmodels/evolutiondescription.{hpp,cpp}`).

use rustingale_core::{Result, Size, Time, ql_require};

use super::utilities::{check_increasing_times, check_increasing_times_and_calculate_taus};

/// Tuple of rate times, evolution times and per-step relevant-rate ranges
/// (`QuantLib::EvolutionDescription`).
///
/// For `n` rates there are `n + 1` rate times:
///
/// ```text
///   |-----|-----|-----|-----|-----|      (n = 5)
///   t0    t1    t2    t3    t4    t5     rate times
///   f0    f1    f2    f3    f4           forward rates
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EvolutionDescription {
    rate_times: Vec<Time>,
    rate_taus: Vec<Time>,
    evolution_times: Vec<Time>,
    relevance_rates: Vec<(Size, Size)>,
    first_alive_rate: Vec<Size>,
}

impl EvolutionDescription {
    /// Builds a description evolving at every rate time but the last.
    ///
    /// # Errors
    /// See [`Self::with_relevance`].
    pub fn new(rate_times: Vec<Time>) -> Result<Self> {
        Self::with_relevance(rate_times, Vec::new(), Vec::new())
    }

    /// Builds a description with explicit evolution times (empty means "every rate time
    /// but the last").
    ///
    /// # Errors
    /// See [`Self::with_relevance`].
    pub fn with_evolution_times(rate_times: Vec<Time>, evolution_times: Vec<Time>) -> Result<Self> {
        Self::with_relevance(rate_times, evolution_times, Vec::new())
    }

    /// Full constructor. An empty `relevance_rates` defaults to `(0, n)` for every step.
    ///
    /// # Errors
    /// Returns an error if rate or evolution times are not strictly increasing and positive,
    /// if the last evolution time is after the last fixing time, or if `relevance_rates` is
    /// non-empty and its length differs from the number of steps.
    pub fn with_relevance(
        rate_times: Vec<Time>,
        evolution_times: Vec<Time>,
        relevance_rates: Vec<(Size, Size)>,
    ) -> Result<Self> {
        let rate_taus = check_increasing_times_and_calculate_taus(&rate_times)?;
        let n = rate_taus.len();
        let evolution_times = if evolution_times.is_empty() {
            rate_times[..n].to_vec()
        } else {
            evolution_times
        };
        check_increasing_times(&evolution_times)?;
        let steps = evolution_times.len();
        let last_evolution = evolution_times[steps - 1];
        ql_require!(
            last_evolution <= rate_times[n - 1],
            "The last evolution time ({last_evolution}) is past the last fixing time ({})",
            rate_times[n - 1]
        );
        let relevance_rates = if relevance_rates.is_empty() {
            vec![(0, n); steps]
        } else {
            ql_require!(
                relevance_rates.len() == steps,
                "relevanceRates / evolutionTimes mismatch"
            );
            relevance_rates
        };

        let mut first_alive_rate = Vec::with_capacity(steps);
        let mut current = 0.0;
        let mut first_alive = 0;
        for &t in &evolution_times {
            while rate_times[first_alive] <= current {
                first_alive += 1;
            }
            first_alive_rate.push(first_alive);
            current = t;
        }

        Ok(Self {
            rate_times,
            rate_taus,
            evolution_times,
            relevance_rates,
            first_alive_rate,
        })
    }

    /// The `n + 1` rate times.
    pub fn rate_times(&self) -> &[Time] {
        &self.rate_times
    }

    /// The `n` accrual periods between consecutive rate times.
    pub fn rate_taus(&self) -> &[Time] {
        &self.rate_taus
    }

    /// Times at which the rates are evolved to.
    pub fn evolution_times(&self) -> &[Time] {
        &self.evolution_times
    }

    /// Index of the first unexpired rate at the start of each step.
    pub fn first_alive_rate(&self) -> &[Size] {
        &self.first_alive_rate
    }

    /// Relevant rate range `[first, second)` for each step.
    pub fn relevance_rates(&self) -> &[(Size, Size)] {
        &self.relevance_rates
    }

    /// Number of evolved rates `n`.
    pub fn number_of_rates(&self) -> Size {
        self.rate_taus.len()
    }

    /// Number of evolution steps.
    pub fn number_of_steps(&self) -> Size {
        self.evolution_times.len()
    }
}

/// Checks there is one numeraire per step and none has expired before its step ends
/// (`QuantLib::checkCompatibility`).
///
/// # Errors
/// Returns an error on a size mismatch or an expired numeraire.
pub fn check_compatibility(evolution: &EvolutionDescription, numeraires: &[Size]) -> Result<()> {
    let evolution_times = evolution.evolution_times();
    let n = evolution_times.len();
    ql_require!(
        numeraires.len() == n,
        "Size mismatch between numeraires ({}) and evolution times ({n})",
        numeraires.len()
    );
    let rate_times = evolution.rate_times();
    for i in 0..n.saturating_sub(1) {
        ql_require!(
            numeraires[i] < rate_times.len(),
            "step {}: numeraire ({}) out of range",
            i + 1,
            numeraires[i]
        );
        ql_require!(
            rate_times[numeraires[i]] >= evolution_times[i],
            "step {}, evolution time {}: the numeraire ({}), corresponding to rate time {}, is expired",
            i + 1,
            evolution_times[i],
            numeraires[i],
            rate_times[numeraires[i]]
        );
    }
    Ok(())
}

/// `true` if every numeraire is the terminal bond (`QuantLib::isInTerminalMeasure`).
pub fn is_in_terminal_measure(evolution: &EvolutionDescription, numeraires: &[Size]) -> bool {
    numeraires.iter().min() == Some(&(evolution.rate_times().len() - 1))
}

/// `true` if each step uses the `offset`-th unexpired bond as numeraire
/// (`QuantLib::isInMoneyMarketPlusMeasure`).
///
/// # Errors
/// Returns an error if `offset` exceeds the largest numeraire index.
pub fn is_in_money_market_plus_measure(
    evolution: &EvolutionDescription,
    numeraires: &[Size],
    offset: Size,
) -> Result<bool> {
    Ok(money_market_plus_measure(evolution, offset)?.as_slice() == numeraires)
}

/// `true` if each step uses the first unexpired bond as numeraire
/// (`QuantLib::isInMoneyMarketMeasure`).
pub fn is_in_money_market_measure(evolution: &EvolutionDescription, numeraires: &[Size]) -> bool {
    money_market_measure(evolution) == numeraires
}

/// Terminal-bond numeraire for every step (`QuantLib::terminalMeasure`).
pub fn terminal_measure(evolution: &EvolutionDescription) -> Vec<Size> {
    vec![evolution.rate_times().len() - 1; evolution.number_of_steps()]
}

/// Offset discretely-compounded money-market measure: each step uses the `offset`-th
/// unexpired bond (`QuantLib::moneyMarketPlusMeasure`).
///
/// # Errors
/// Returns an error if `offset` exceeds the largest numeraire index.
pub fn money_market_plus_measure(
    evolution: &EvolutionDescription,
    offset: Size,
) -> Result<Vec<Size>> {
    let rate_times = evolution.rate_times();
    let max_numeraire = rate_times.len() - 1;
    ql_require!(
        offset <= max_numeraire,
        "offset ({offset}) is greater than the max allowed value for numeraire ({max_numeraire})"
    );
    Ok(money_market_numeraires(evolution, offset))
}

/// Discretely-compounded money-market measure (`QuantLib::moneyMarketMeasure`).
pub fn money_market_measure(evolution: &EvolutionDescription) -> Vec<Size> {
    money_market_numeraires(evolution, 0)
}

fn money_market_numeraires(evolution: &EvolutionDescription, offset: Size) -> Vec<Size> {
    let rate_times = evolution.rate_times();
    let max_numeraire = rate_times.len() - 1;
    let mut j = 0;
    evolution
        .evolution_times()
        .iter()
        .map(|&t| {
            while rate_times[j] < t {
                j += 1;
            }
            (j + offset).min(max_numeraire)
        })
        .collect()
}
