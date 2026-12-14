//! Abcd-volatility market model (`ql/models/marketmodels/models/abcdvol.{hpp,cpp}`).

use rustingale_core::{Rate, Real, Result, Size, Spread, ql_require};
use rustingale_math::interpolations::AbcdFunction;

use super::correlations::PiecewiseConstantCorrelation;
use super::evolution_description::EvolutionDescription;
use super::market_model::{MarketModel, PseudoRoots, piecewise_constant_pseudo_roots};

/// Displaced-lognormal forward-rate model with instantaneous volatility
/// `k_i [(a + b(T_i − t)) e^{−c(T_i − t)} + d]` and a piecewise-constant correlation
/// (`QuantLib::AbcdVol`).
#[derive(Debug, Clone)]
pub struct AbcdVol {
    number_of_factors: Size,
    initial_rates: Vec<Rate>,
    displacements: Vec<Spread>,
    evolution: EvolutionDescription,
    pseudo_roots: PseudoRoots,
}

impl AbcdVol {
    /// Builds the model, computing a rank-`number_of_factors` pseudo-root per step.
    ///
    /// # Errors
    /// Returns an error on invalid abcd parameters, inconsistent sizes,
    /// `number_of_factors ∉ [1, n]`, or a step covariance that cannot be square-rooted.
    #[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
    pub fn new(
        a: Real,
        b: Real,
        c: Real,
        d: Real,
        ks: &[Real],
        corr: &dyn PiecewiseConstantCorrelation,
        evolution: EvolutionDescription,
        number_of_factors: Size,
        initial_rates: Vec<Rate>,
        displacements: Vec<Spread>,
    ) -> Result<Self> {
        let n = initial_rates.len();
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
            n == ks.len(),
            "mismatch between number of rates ({n}) and ks ({})",
            ks.len()
        );
        ql_require!(
            number_of_factors <= n,
            "number of factors ({number_of_factors}) cannot be greater than numberOfRates ({n})"
        );
        ql_require!(
            number_of_factors > 0,
            "number of factors ({number_of_factors}) must be greater than zero"
        );
        let abcd = AbcdFunction::new(a, b, c, d)?;
        let pseudo_roots = piecewise_constant_pseudo_roots(
            corr,
            &evolution,
            n,
            number_of_factors,
            |s, e, i, j| Ok(ks[i] * ks[j] * abcd.covariance(s, e, rate_times[i], rate_times[j])?),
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

impl MarketModel for AbcdVol {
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
