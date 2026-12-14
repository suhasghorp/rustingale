//! Flat-volatility market model (`ql/models/marketmodels/models/flatvol.{hpp,cpp}`).

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, Volatility, ql_require};

use super::correlations::PiecewiseConstantCorrelation;
use super::evolution_description::EvolutionDescription;
use super::market_model::{MarketModel, PseudoRoots, piecewise_constant_pseudo_roots};

/// Covariance accrued over `[t1, t2]` between two flat-vol rates fixing at `T` and `S`
/// (`QuantLib::flatVolCovariance`).
///
/// # Errors
/// Returns an error if `t1 > t2`.
pub fn flat_vol_covariance(
    t1: Time,
    t2: Time,
    big_t: Time,
    s: Time,
    v1: Volatility,
    v2: Volatility,
) -> Result<Real> {
    ql_require!(
        t1 <= t2,
        "integrations bounds ({t1},{t2}) are in reverse order"
    );
    let cut_off = s.min(big_t);
    Ok(if t1 >= cut_off {
        0.0
    } else {
        (t2.min(cut_off) - t1) * v1 * v2
    })
}

/// Displaced-lognormal forward-rate model with constant per-rate volatilities and a
/// piecewise-constant correlation (`QuantLib::FlatVol`).
#[derive(Debug, Clone)]
pub struct FlatVol {
    number_of_factors: Size,
    initial_rates: Vec<Rate>,
    displacements: Vec<Spread>,
    evolution: EvolutionDescription,
    pseudo_roots: PseudoRoots,
}

impl FlatVol {
    /// Builds the model, computing a rank-`number_of_factors` pseudo-root per step.
    ///
    /// # Errors
    /// Returns an error on inconsistent sizes, `number_of_factors ∉ [1, n]`, or if a step
    /// covariance cannot be square-rooted.
    pub fn new(
        vols: &[Volatility],
        corr: &dyn PiecewiseConstantCorrelation,
        evolution: EvolutionDescription,
        number_of_factors: Size,
        initial_rates: Vec<Rate>,
        displacements: Vec<Spread>,
    ) -> Result<Self> {
        let n = initial_rates.len();
        let steps = evolution.number_of_steps();
        let rate_times = evolution.rate_times();
        ql_require!(
            n == rate_times.len() - 1,
            "mismatch between number of rates ({n}) and rate times"
        );
        ql_require!(
            n == displacements.len(),
            "mismatch between number of rates ({n}) and displacements ({})",
            displacements.len()
        );
        ql_require!(
            n == vols.len(),
            "mismatch between number of rates ({n}) and vols ({})",
            vols.len()
        );
        ql_require!(
            n <= number_of_factors * steps,
            "number of rates ({n}) greater than number of factors ({number_of_factors}) times number of steps ({steps})"
        );
        ql_require!(
            number_of_factors <= n,
            "number of factors ({number_of_factors}) cannot be greater than numberOfRates ({n})"
        );
        ql_require!(
            number_of_factors > 0,
            "number of factors ({number_of_factors}) must be greater than zero"
        );

        let pseudo_roots = piecewise_constant_pseudo_roots(
            corr,
            &evolution,
            n,
            number_of_factors,
            |a, b, i, j| flat_vol_covariance(a, b, rate_times[i], rate_times[j], vols[i], vols[j]),
        )?;
        Ok(Self {
            number_of_factors,
            initial_rates,
            displacements,
            evolution,
            pseudo_roots,
        })
    }
}

impl MarketModel for FlatVol {
    fn initial_rates(&self) -> &[Rate] {
        &self.initial_rates
    }
    fn displacements(&self) -> &[Spread] {
        &self.displacements
    }
    fn evolution(&self) -> &EvolutionDescription {
        &self.evolution
    }
    fn number_of_factors(&self) -> Size {
        self.number_of_factors
    }
    fn pseudo_roots(&self) -> &PseudoRoots {
        &self.pseudo_roots
    }
}
