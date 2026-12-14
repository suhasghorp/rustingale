//! Piecewise-constant pseudo-root market model abstraction
//! (`ql/models/marketmodels/marketmodel.{hpp,cpp}`).

use std::fmt;

use rustingale_core::{Rate, Real, Result, Size, Spread, Time, Volatility, ql_require};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::{SalvagingAlgorithm, rank_reduced_sqrt};

use super::correlations::PiecewiseConstantCorrelation;
use super::evolution_description::EvolutionDescription;

/// Per-step pseudo-roots `A_k` (`n × factors`) of the forward-rate covariance together
/// with the derived step covariances `A_k A_kᵀ` and their running sums.
///
/// The C++ `MarketModel` caches covariances lazily in `mutable` members; concrete Rust
/// models compute their pseudo-roots at construction anyway, so they store a
/// `PseudoRoots` and the covariances are derived once, eagerly.
#[derive(Debug, Clone, PartialEq)]
pub struct PseudoRoots {
    roots: Vec<Matrix>,
    covariances: Vec<Matrix>,
    total_covariances: Vec<Matrix>,
}

impl PseudoRoots {
    /// Wraps per-step pseudo-roots, computing the covariances.
    ///
    /// # Errors
    /// Returns an error if `roots` is empty or the matrices disagree in shape.
    pub fn new(roots: Vec<Matrix>) -> Result<Self> {
        ql_require!(!roots.is_empty(), "at least one pseudo-root is required");
        let (rows, cols) = (roots[0].rows(), roots[0].columns());
        for (k, a) in roots.iter().enumerate() {
            ql_require!(
                a.rows() == rows && a.columns() == cols,
                "pseudo-root {k} is {}x{}, expected {rows}x{cols}",
                a.rows(),
                a.columns()
            );
        }
        let covariances: Vec<Matrix> = roots.iter().map(|a| a * &a.transpose()).collect();
        let mut total_covariances = Vec::with_capacity(covariances.len());
        let mut running = Matrix::zeros(rows, rows);
        for c in &covariances {
            running += c;
            total_covariances.push(running.clone());
        }
        Ok(Self {
            roots,
            covariances,
            total_covariances,
        })
    }

    /// Pseudo-root of step `i`.
    pub fn pseudo_root(&self, i: Size) -> &Matrix {
        &self.roots[i]
    }

    /// Covariance of step `i`.
    pub fn covariance(&self, i: Size) -> &Matrix {
        &self.covariances[i]
    }

    /// Covariance accumulated over steps `0..=end_index`.
    pub fn total_covariance(&self, end_index: Size) -> &Matrix {
        &self.total_covariances[end_index]
    }

    /// Number of steps.
    pub fn len(&self) -> Size {
        self.roots.len()
    }

    /// Always `false`; a `PseudoRoots` holds at least one step.
    pub fn is_empty(&self) -> bool {
        self.roots.is_empty()
    }
}

/// Forward-rate market model with piecewise-constant pseudo-roots on its evolution grid
/// (`QuantLib::MarketModel`).
///
/// Indices passed to [`MarketModel::pseudo_root`], [`MarketModel::covariance`] and
/// [`MarketModel::total_covariance`] must be below [`MarketModel::number_of_steps`];
/// like slice indexing they panic otherwise.
pub trait MarketModel: Send + Sync + fmt::Debug {
    /// Today's rates.
    fn initial_rates(&self) -> &[Rate];
    /// Displacement of each rate.
    fn displacements(&self) -> &[Spread];
    /// Rate/evolution grid.
    fn evolution(&self) -> &EvolutionDescription;
    /// Number of driving factors.
    fn number_of_factors(&self) -> Size;
    /// Pseudo-roots and covariances.
    fn pseudo_roots(&self) -> &PseudoRoots;

    /// Number of rates.
    fn number_of_rates(&self) -> Size {
        self.initial_rates().len()
    }
    /// Number of evolution steps.
    fn number_of_steps(&self) -> Size {
        self.evolution().number_of_steps()
    }
    /// Pseudo-root of step `i`.
    fn pseudo_root(&self, i: Size) -> &Matrix {
        self.pseudo_roots().pseudo_root(i)
    }
    /// Covariance of step `i`.
    fn covariance(&self, i: Size) -> &Matrix {
        self.pseudo_roots().covariance(i)
    }
    /// Covariance accumulated up to and including step `end_index`.
    fn total_covariance(&self, end_index: Size) -> &Matrix {
        self.pseudo_roots().total_covariance(end_index)
    }

    /// Per-step volatility of rate `i` (`MarketModel::timeDependentVolatility`).
    ///
    /// # Errors
    /// Returns an error if `i` is not below the number of rates.
    fn time_dependent_volatility(&self, i: Size) -> Result<Vec<Volatility>> {
        ql_require!(
            i < self.number_of_rates(),
            "index ({i}) must less than number of rates ({})",
            self.number_of_rates()
        );
        let mut last = 0.0;
        Ok(self
            .evolution()
            .evolution_times()
            .iter()
            .enumerate()
            .map(|(j, &t)| {
                let vol: Real = (self.covariance(j)[(i, i)] / (t - last)).sqrt();
                last = t;
                vol
            })
            .collect())
    }
}

/// Builds the per-step pseudo-roots of a model whose instantaneous covariance between
/// rates `i` and `j` integrates over `[start, stop]` to `integrated(start, stop, i, j)`,
/// weighted by the piecewise-constant correlation `corr` (shared core of `FlatVol` and
/// `AbcdVol`).
pub(super) fn piecewise_constant_pseudo_roots(
    corr: &dyn PiecewiseConstantCorrelation,
    evolution: &EvolutionDescription,
    number_of_rates: Size,
    number_of_factors: Size,
    integrated: impl Fn(Time, Time, Size, Size) -> Result<Real>,
) -> Result<PseudoRoots> {
    let n = number_of_rates;
    let corr_times = corr.times();
    let mut eff_stop = 0.0;
    let mut kk = 0;
    let mut roots = Vec::with_capacity(evolution.number_of_steps());
    for &evol_time in evolution.evolution_times() {
        let mut covariance = Matrix::zeros(n, n);
        let mut accumulate = |start: Time, stop: Time, c: &Matrix| -> Result<()> {
            for i in 0..n {
                for j in i..n {
                    covariance[(i, j)] += integrated(start, stop, i, j)? * c[(i, j)];
                }
            }
            Ok(())
        };
        while corr_times[kk] < evol_time {
            let start = eff_stop;
            eff_stop = corr_times[kk];
            accumulate(start, eff_stop, corr.correlation(kk))?;
            kk += 1;
        }
        let start = eff_stop;
        eff_stop = evol_time;
        accumulate(start, eff_stop, corr.correlation(kk))?;
        while kk < corr_times.len() && corr_times[kk] <= evol_time {
            kk += 1;
        }
        for i in 0..n {
            for j in i + 1..n {
                covariance[(j, i)] = covariance[(i, j)];
            }
        }
        let root = rank_reduced_sqrt(
            &covariance,
            number_of_factors,
            1.0,
            SalvagingAlgorithm::None,
        )?;
        ql_require!(
            root.rows() == n && root.columns() == number_of_factors,
            "pseudo-root has wrong shape {}x{} instead of {n}x{number_of_factors}",
            root.rows(),
            root.columns()
        );
        roots.push(root);
    }
    PseudoRoots::new(roots)
}
