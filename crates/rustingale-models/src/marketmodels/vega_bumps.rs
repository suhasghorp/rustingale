//! Choosing pseudo-root bumps that move one market instrument's implied volatility at a
//! time (`ql/models/marketmodels/pathwisegreeks/vegabumpcluster.{hpp,cpp}` and
//! `bumpinstrumentjacobian.{hpp,cpp}`).

use std::ops::Range;
use std::sync::Arc;

use rustingale_core::{Real, Result, Size, ql_require};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::OrthogonalProjections;

use super::market_model::MarketModel;
use super::pathwise_greeks::{CapPseudoDerivative, SwaptionPseudoDerivative};

/// Block of pseudo-root elements bumped together: factors × rates × steps
/// (`QuantLib::VegaBumpCluster`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VegaBumpCluster {
    factors: Range<Size>,
    rates: Range<Size>,
    steps: Range<Size>,
}

impl VegaBumpCluster {
    /// Creates a cluster over the half-open ranges.
    ///
    /// # Errors
    /// Returns an error if any range is empty.
    pub fn new(factors: Range<Size>, rates: Range<Size>, steps: Range<Size>) -> Result<Self> {
        ql_require!(
            !factors.is_empty(),
            "must have factorBegin_ < factorEnd_ in VegaBumpCluster "
        );
        ql_require!(
            !rates.is_empty(),
            "must have rateBegin_ < rateEnd_ in VegaBumpCluster "
        );
        ql_require!(
            !steps.is_empty(),
            "must have stepBegin_ < stepEnd_ in VegaBumpCluster "
        );
        Ok(Self {
            factors,
            rates,
            steps,
        })
    }

    /// Bumped factors.
    pub fn factors(&self) -> Range<Size> {
        self.factors.clone()
    }
    /// Bumped rates.
    pub fn rates(&self) -> Range<Size> {
        self.rates.clone()
    }
    /// Bumped steps.
    pub fn steps(&self) -> Range<Size> {
        self.steps.clone()
    }

    /// Whether the two clusters share a pseudo-root element.
    pub fn does_intersect(&self, other: &Self) -> bool {
        let overlap = |a: &Range<Size>, b: &Range<Size>| a.start < b.end && b.start < a.end;
        overlap(&self.factors, &other.factors)
            && overlap(&self.rates, &other.rates)
            && overlap(&self.steps, &other.steps)
    }

    /// Whether the cluster fits `model` and only bumps rates still alive at its last
    /// step.
    pub fn is_compatible(&self, model: &dyn MarketModel) -> bool {
        self.rates.end <= model.number_of_rates()
            && self.steps.end <= model.number_of_steps()
            && self.factors.end <= model.number_of_factors()
            && self.rates.start >= model.evolution().first_alive_rate()[self.steps.end - 1]
    }

    /// Calls `f(step, rate, factor)` for every element of the cluster.
    fn for_each_element(&self, mut f: impl FnMut(Size, Size, Size)) {
        for s in self.steps() {
            for r in self.rates() {
                for k in self.factors() {
                    f(s, r, k);
                }
            }
        }
    }
}

/// The bumps available to the vega calculation (`QuantLib::VegaBumpCollection`).
#[derive(Debug, Clone)]
pub struct VegaBumpCollection {
    all_bumps: Vec<VegaBumpCluster>,
    model: Arc<dyn MarketModel>,
}

impl VegaBumpCollection {
    /// One bump per alive pseudo-root element (`factorwise`) or per alive rate and step
    /// across all factors.
    pub fn new(model: Arc<dyn MarketModel>, factorwise: bool) -> Self {
        let factors = model.number_of_factors();
        let mut all_bumps = Vec::new();
        for s in 0..model.number_of_steps() {
            for r in model.evolution().first_alive_rate()[s]..model.number_of_rates() {
                let factor_ranges: Vec<Range<Size>> = if factorwise {
                    (0..factors).map(|f| f..f + 1).collect()
                } else {
                    std::iter::once(0..factors).collect()
                };
                for f in factor_ranges {
                    all_bumps.push(VegaBumpCluster {
                        factors: f,
                        rates: r..r + 1,
                        steps: s..s + 1,
                    });
                }
            }
        }
        Self { all_bumps, model }
    }

    /// Uses the given clusters.
    ///
    /// # Errors
    /// Returns an error if a cluster is incompatible with `model`.
    pub fn from_bumps(
        all_bumps: Vec<VegaBumpCluster>,
        model: Arc<dyn MarketModel>,
    ) -> Result<Self> {
        ql_require!(
            all_bumps.iter().all(|b| b.is_compatible(model.as_ref())),
            "incompatible bumps passed to VegaBumpCollection"
        );
        Ok(Self { all_bumps, model })
    }

    /// The clusters.
    pub fn all_bumps(&self) -> &[VegaBumpCluster] {
        &self.all_bumps
    }
    /// Number of clusters.
    pub fn number_bumps(&self) -> Size {
        self.all_bumps.len()
    }
    /// The model the bumps apply to.
    pub fn associated_model(&self) -> &Arc<dyn MarketModel> {
        &self.model
    }

    /// How many clusters cover each alive pseudo-root element.
    fn coverage(&self) -> Vec<Size> {
        let (n, f) = (self.model.number_of_rates(), self.model.number_of_factors());
        let mut counts = vec![0; self.model.number_of_steps() * n * f];
        for bump in &self.all_bumps {
            bump.for_each_element(|s, r, k| counts[(s * n + r) * f + k] += 1);
        }
        let alive = self.model.evolution().first_alive_rate();
        (0..counts.len())
            .filter(|&i| i / f % n >= alive[i / (n * f)])
            .map(|i| counts[i])
            .collect()
    }

    /// Whether every alive pseudo-root element is bumped at least once.
    ///
    /// QuantLib's `isFull` returns the opposite for explicitly given bumps; this follows
    /// its documented meaning.
    pub fn is_full(&self) -> bool {
        self.coverage().iter().all(|&c| c > 0)
    }

    /// Whether every pseudo-root element is bumped at most once.
    ///
    /// QuantLib's `isNonOverlapping` returns the opposite for explicitly given bumps;
    /// this follows its documented meaning.
    pub fn is_non_overlapping(&self) -> bool {
        self.all_bumps
            .iter()
            .enumerate()
            .all(|(i, a)| self.all_bumps[i + 1..].iter().all(|b| !a.does_intersect(b)))
    }

    /// Whether every alive pseudo-root element is bumped exactly once.
    pub fn is_sensible(&self) -> bool {
        self.is_non_overlapping() && self.is_full()
    }
}

/// Swaption on rates `start_index..end_index`
/// (`QuantLib::VolatilityBumpInstrumentJacobian::Swaption`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VegaSwaption {
    /// First rate of the underlying swap; also the expiry index.
    pub start_index: Size,
    /// One past the last rate of the underlying swap.
    pub end_index: Size,
}

/// Cap on rates `start_index..end_index`
/// (`QuantLib::VolatilityBumpInstrumentJacobian::Cap`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VegaCap {
    /// First caplet.
    pub start_index: Size,
    /// One past the last caplet.
    pub end_index: Size,
    /// Strike.
    pub strike: Real,
}

/// Derivative of each instrument's implied volatility along each bump, and the bump
/// combination of smallest size raising it by one percent
/// (`QuantLib::VolatilityBumpInstrumentJacobian`). Swaptions come first, then caps.
#[derive(Debug, Clone)]
pub struct VolatilityBumpInstrumentJacobian {
    bumps: VegaBumpCollection,
    derivatives: Vec<Vec<Real>>,
    one_percent_bumps: Matrix,
}

impl VolatilityBumpInstrumentJacobian {
    /// Computes the Jacobian for every instrument.
    ///
    /// # Errors
    /// Returns an error if an instrument's pseudo-derivative cannot be computed.
    pub fn new(
        bumps: VegaBumpCollection,
        swaptions: &[VegaSwaption],
        caps: &[VegaCap],
    ) -> Result<Self> {
        let model = Arc::clone(bumps.associated_model());
        let along_bumps = |vol_derivative: &dyn Fn(Size) -> Matrix| -> Vec<Real> {
            bumps
                .all_bumps()
                .iter()
                .map(|b| {
                    let mut v = 0.0;
                    for step in b.steps() {
                        let d = vol_derivative(step);
                        for f in b.factors() {
                            for r in b.rates() {
                                v += d[(r, f)];
                            }
                        }
                    }
                    v
                })
                .collect()
        };
        let mut derivatives = Vec::with_capacity(swaptions.len() + caps.len());
        for s in swaptions {
            let pseudo = SwaptionPseudoDerivative::new(model.as_ref(), s.start_index, s.end_index)?;
            derivatives.push(along_bumps(&|i| pseudo.volatility_derivative(i).clone()));
        }
        for c in caps {
            // The first discount factor does not affect the implied volatility.
            let pseudo = CapPseudoDerivative::new(
                model.as_ref(),
                c.strike,
                c.start_index,
                c.end_index,
                1.0,
            )?;
            derivatives.push(along_bumps(&|i| pseudo.volatility_derivative(i).clone()));
        }
        let one_percent_bumps = Matrix::from_fn(derivatives.len(), bumps.number_bumps(), |j, k| {
            let size_sq: Real = derivatives[j].iter().map(|v| v * v).sum();
            0.01 * derivatives[j][k] / size_sq
        });
        Ok(Self {
            bumps,
            derivatives,
            one_percent_bumps,
        })
    }

    /// Derivative of instrument `j`'s implied volatility along each bump.
    pub fn derivatives_volatility(&self, j: Size) -> &[Real] {
        &self.derivatives[j]
    }
    /// Smallest bump combination moving instrument `j`'s volatility by one percent.
    pub fn one_percent_bump(&self, j: Size) -> Vec<Real> {
        self.one_percent_bumps.row(j).iter().copied().collect()
    }
    /// All one-percent bumps, one instrument per row.
    pub fn all_one_percent_bumps(&self) -> &Matrix {
        &self.one_percent_bumps
    }
    /// The bumps differentiated along.
    pub fn input_bumps(&self) -> &VegaBumpCollection {
        &self.bumps
    }
}

/// Pseudo-root bumps each raising one instrument's implied volatility by one percent
/// while leaving the others unchanged (`QuantLib::OrthogonalizedBumpFinder`).
#[derive(Debug, Clone)]
pub struct OrthogonalizedBumpFinder {
    derivatives: VolatilityBumpInstrumentJacobian,
    multiplier_cut_off: Real,
    tolerance: Real,
}

impl OrthogonalizedBumpFinder {
    /// Creates the finder; an instrument is dropped if orthogonalising grows its bump by
    /// more than `multiplier_cut_off` or shrinks its projection below `tolerance`.
    ///
    /// # Errors
    /// As [`VolatilityBumpInstrumentJacobian::new`].
    pub fn new(
        bumps: VegaBumpCollection,
        swaptions: &[VegaSwaption],
        caps: &[VegaCap],
        multiplier_cut_off: Real,
        tolerance: Real,
    ) -> Result<Self> {
        Ok(Self {
            derivatives: VolatilityBumpInstrumentJacobian::new(bumps, swaptions, caps)?,
            multiplier_cut_off,
            tolerance,
        })
    }

    /// The bumps as `result[step][bump]`, one bump per kept instrument
    /// (`OrthogonalizedBumpFinder::GetVegaBumps`).
    pub fn vega_bumps(&self) -> Vec<Vec<Matrix>> {
        let projector = OrthogonalProjections::new(
            self.derivatives.all_one_percent_bumps(),
            self.multiplier_cut_off,
            self.tolerance,
        );
        let collection = self.derivatives.input_bumps();
        let model = collection.associated_model();
        let (n, factors) = (model.number_of_rates(), model.number_of_factors());
        let kept = projector.number_valid_vectors();
        let mut the_bumps = vec![vec![Matrix::zeros(n, factors); kept]; model.number_of_steps()];
        let valid = projector
            .valid_vectors()
            .iter()
            .enumerate()
            .filter_map(|(i, &v)| v.then_some(i));
        for (bump_index, instrument) in valid.enumerate() {
            let vector = projector.get_vector(instrument);
            for (cluster, magnitude) in collection.all_bumps().iter().zip(vector) {
                cluster.for_each_element(|s, r, f| the_bumps[s][bump_index][(r, f)] = *magnitude);
            }
        }
        the_bumps
    }
}
