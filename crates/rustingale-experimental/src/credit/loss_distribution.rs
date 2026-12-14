//! Distributions of portfolio losses
//! (`ql/experimental/credit/{distribution,lossdistribution}.{hpp,cpp}`).

use rustingale_core::{BigNatural, Probability, Real, Result, Size, ql_require};
use rustingale_math::randomnumbers::{MersenneTwisterUniformRng, SeedableRng};

use super::constant_loss_model::default_count_probabilities;
use super::pool_loss_model::Scratch;

/// Losses closer than this, relative to the largest, are the same.
const SAME_LOSS: Real = 1.0e-12;

/// The losses that a portfolio can have and the probability of each
/// (`QuantLib::Distribution`, as returned by the `LossDist` classes).
///
/// C++ keeps a histogram: the probability density and the average loss in
/// each of a number of buckets. Here there is a point for each loss, or for
/// the average of each bucket where losses are grouped.
///
/// The percentiles are interpolated between the points, as in C++'s
/// binomial and recursive models: a loss is the percentile of the
/// probability of not exceeding it, and the percentile is linear in the
/// probability from each loss to the next.
#[derive(Debug, Clone, PartialEq)]
pub struct LossDistribution {
    /// The losses, in increasing order, with their probabilities.
    points: Vec<(Real, Probability)>,
}

impl LossDistribution {
    /// Distribution with the given losses and their probabilities, in any
    /// order.
    ///
    /// # Errors
    /// Returns an error if a loss or probability is negative or not finite,
    /// or the probabilities do not add up to one.
    pub fn new(points: Vec<(Real, Probability)>) -> Result<Self> {
        ql_require!(
            points
                .iter()
                .all(|&(loss, p)| loss >= 0.0 && loss.is_finite() && p >= 0.0),
            "losses and probabilities must not be negative"
        );
        let total: Real = points.iter().map(|&(_, p)| p).sum();
        ql_require!(
            (total - 1.0).abs() < 1.0e-6,
            "the probabilities add up to {total}, not to 1"
        );
        Ok(Self::from_points(points))
    }

    /// As [`Self::new`], for probabilities that are only close to adding up
    /// to one.
    pub(super) fn from_points(mut points: Vec<(Real, Probability)>) -> Self {
        points.retain(|&(_, p)| p > 0.0);
        points.sort_by(|a, b| a.0.total_cmp(&b.0));
        let tolerance = SAME_LOSS * points.last().map_or(0.0, |&(loss, _)| loss);
        points.dedup_by(|next, kept| {
            let same = next.0 - kept.0 <= tolerance;
            if same {
                kept.1 += next.1;
            }
            same
        });
        if points.is_empty() {
            points.push((0.0, 1.0));
        }
        Self { points }
    }

    /// The losses of a portfolio of `count` independent names that lose
    /// `volume` each with the same `probability` (`LossDistBinomial`).
    ///
    /// # Errors
    /// Returns an error if the volume is negative or the probability is not
    /// in `[0, 1]`.
    pub fn binomial(count: Size, volume: Real, probability: Probability) -> Result<Self> {
        Self::homogeneous(volume, &vec![probability; count])
    }

    /// The losses of a portfolio of independent names that lose `volume` each
    /// with the given `probabilities` (`LossDistHomogeneous`).
    ///
    /// # Errors
    /// Returns an error if the volume is negative or a probability is not in
    /// `[0, 1]`.
    pub fn homogeneous(volume: Real, probabilities: &[Probability]) -> Result<Self> {
        check_names(&[volume], probabilities)?;
        let mut counts = Vec::with_capacity(probabilities.len() + 1);
        default_count_probabilities(probabilities.iter().copied(), &mut counts);
        Ok(Self::from_points(
            counts
                .into_iter()
                .enumerate()
                .map(|(n, p)| (n as Real * volume, p))
                .collect(),
        ))
    }

    /// The losses of a portfolio of independent names that lose `volumes`
    /// with the given `probabilities`, grouped in as many `buckets` up to
    /// `maximum` by the method of Hull and White (`LossDistBucketing`).
    ///
    /// Losses above the maximum count as the maximum.
    ///
    /// # Errors
    /// Returns an error if the numbers of volumes and probabilities differ,
    /// a volume is negative, a probability is not in `[0, 1]`, the maximum is
    /// not positive or there are no buckets.
    pub fn bucketed(
        volumes: &[Real],
        probabilities: &[Probability],
        maximum: Real,
        buckets: Size,
    ) -> Result<Self> {
        ql_require!(
            volumes.len() == probabilities.len(),
            "{} volumes given for {} probabilities",
            volumes.len(),
            probabilities.len()
        );
        check_names(volumes, probabilities)?;
        ql_require!(maximum > 0.0 && buckets > 0, "no loss buckets");
        let mut scratch = Scratch::default();
        scratch.inhomogeneous(volumes, probabilities, maximum / buckets as Real, buckets);
        Ok(Self::from_points(scratch.points(maximum)))
    }

    /// The losses of a portfolio of independent names that lose `volumes`
    /// with the given `probabilities`, as found in a number of `simulations`
    /// (`LossDistMonteCarlo`, whose default seed is 42).
    ///
    /// # Errors
    /// Returns an error if the numbers of volumes and probabilities differ,
    /// a volume is negative, a probability is not in `[0, 1]` or there are no
    /// simulations.
    pub fn simulated(
        volumes: &[Real],
        probabilities: &[Probability],
        simulations: Size,
        seed: BigNatural,
    ) -> Result<Self> {
        ql_require!(
            volumes.len() == probabilities.len(),
            "{} volumes given for {} probabilities",
            volumes.len(),
            probabilities.len()
        );
        check_names(volumes, probabilities)?;
        ql_require!(simulations > 0, "no simulations");
        let mut rng = MersenneTwisterUniformRng::from_seed(seed);
        let weight = 1.0 / simulations as Real;
        let losses = (0..simulations)
            .map(|_| {
                let loss = volumes
                    .iter()
                    .zip(probabilities)
                    .filter(|&(_, &p)| rng.next_real() <= p)
                    .map(|(volume, _)| volume)
                    .sum();
                (loss, weight)
            })
            .collect();
        Ok(Self::from_points(losses))
    }

    /// The losses in increasing order, with the probability of each.
    pub fn points(&self) -> &[(Real, Probability)] {
        &self.points
    }

    /// The expected loss (`expectedValue`).
    pub fn expected_value(&self) -> Real {
        self.points.iter().map(|(loss, p)| loss * p).sum()
    }

    /// The expected loss of the tranche from `attachment` to `detachment`
    /// (`trancheExpectedValue`).
    pub fn tranche_expected_value(&self, attachment: Real, detachment: Real) -> Real {
        if !attachment.is_finite() || !detachment.is_finite() || detachment <= attachment {
            return 0.0;
        }
        self.points
            .iter()
            .map(|(loss, p)| (loss - attachment).clamp(0.0, detachment - attachment) * p)
            .sum()
    }

    /// The probability of losing more than `loss`
    /// (`cumulativeExcessProbability`).
    pub fn probability_over(&self, loss: Real) -> Probability {
        self.points
            .iter()
            .rev()
            .take_while(|point| point.0 > loss)
            .map(|(_, p)| p)
            .sum()
    }

    /// The loss that is not exceeded with the given `probability`
    /// (`confidenceLevel`).
    ///
    /// # Errors
    /// Returns an error if the probability is not in `[0, 1]`.
    pub fn percentile(&self, probability: Probability) -> Result<Real> {
        check_probability(probability)?;
        Ok(self
            .segments()
            .find(|segment| probability <= segment.end.0)
            .map_or_else(
                || self.maximum(),
                |segment| segment.loss_at(probability.max(segment.start.0)),
            ))
    }

    /// The average of the percentiles above `probability`
    /// (`expectedShortfall`).
    ///
    /// # Errors
    /// Returns an error if the probability is not in `[0, 1]`.
    pub fn expected_shortfall(&self, probability: Probability) -> Result<Real> {
        self.tranche_expected_shortfall(0.0, Real::INFINITY, probability)
    }

    /// The same for the losses of the tranche from `attachment` to
    /// `detachment`.
    ///
    /// # Errors
    /// Returns an error if the probability is not in `[0, 1]`.
    pub fn tranche_expected_shortfall(
        &self,
        attachment: Real,
        detachment: Real,
        probability: Probability,
    ) -> Result<Real> {
        check_probability(probability)?;
        ql_require!(
            attachment.is_finite()
                && (detachment.is_finite() || detachment == Real::INFINITY)
                && detachment >= attachment,
            "invalid tranche bounds: [{attachment}, {detachment}]"
        );
        let size = detachment - attachment;
        let tranche = |loss: Real| (loss - attachment).clamp(0.0, size);
        // its integral over the loss
        let integral = |loss: Real| {
            let hit = tranche(loss);
            let beyond = loss - attachment - size;
            0.5 * hit * hit + if beyond > 0.0 { size * beyond } else { 0.0 }
        };
        if probability >= 1.0 {
            return Ok(tranche(self.maximum()));
        }
        let mut total = 0.0;
        let mut covered = probability;
        for segment in self.segments() {
            let (end, end_loss) = segment.end;
            if end <= covered {
                continue;
            }
            let start_loss = segment.loss_at(covered);
            let rise = end_loss - start_loss;
            total += (end - covered)
                * if rise > 0.0 {
                    (integral(end_loss) - integral(start_loss)) / rise
                } else {
                    tranche(start_loss)
                };
            covered = end;
        }
        // the rounding in the sum of the probabilities
        total += (1.0 - covered).max(0.0) * tranche(self.maximum());
        Ok(total / (1.0 - probability))
    }

    /// The losses of the tranche from `attachment` to `detachment`
    /// (`tranche`).
    ///
    /// # Errors
    /// Returns an error unless `0 <= attachment < detachment`.
    pub fn tranche(&self, attachment: Real, detachment: Real) -> Result<Self> {
        ql_require!(
            0.0 <= attachment && attachment < detachment,
            "invalid attachment/detachment amounts: {attachment}, {detachment}"
        );
        Ok(Self::from_points(
            self.points
                .iter()
                .map(|&(loss, p)| ((loss - attachment).clamp(0.0, detachment - attachment), p))
                .collect(),
        ))
    }

    /// The losses of this portfolio and of another independent of it
    /// together (`ManipulateDistribution::convolve`).
    #[must_use]
    pub fn convolve(&self, other: &Self) -> Self {
        Self::from_points(
            self.points
                .iter()
                .flat_map(|(a, p)| other.points.iter().map(move |(b, q)| (a + b, p * q)))
                .collect(),
        )
    }

    fn maximum(&self) -> Real {
        self.points[self.points.len() - 1].0
    }

    /// The straight lines of the percentile as a function of the probability,
    /// the first of which is flat.
    fn segments(&self) -> impl Iterator<Item = Segment> + '_ {
        let mut previous = (0.0, self.points[0].0);
        self.points.iter().map(move |&(loss, p)| {
            let end = (previous.0 + p, loss);
            Segment {
                start: std::mem::replace(&mut previous, end),
                end,
            }
        })
    }
}

/// A line between two probabilities and their percentiles.
struct Segment {
    start: (Probability, Real),
    end: (Probability, Real),
}

impl Segment {
    fn loss_at(&self, probability: Probability) -> Real {
        let ((p0, l0), (p1, l1)) = (self.start, self.end);
        if p1 > p0 {
            l1 - (l1 - l0) * (p1 - probability) / (p1 - p0)
        } else {
            l1
        }
    }
}

fn check_names(volumes: &[Real], probabilities: &[Probability]) -> Result<()> {
    ql_require!(
        volumes.iter().all(|v| *v >= 0.0 && v.is_finite()),
        "loss volumes must not be negative"
    );
    probabilities.iter().try_for_each(|&p| check_probability(p))
}

/// Checks that `probability` is one.
pub(super) fn check_probability(probability: Probability) -> Result<()> {
    ql_require!(
        (0.0..=1.0).contains(&probability),
        "probability ({probability}) must be in [0, 1]"
    );
    Ok(())
}

/// The probability of exactly `n` of a number of independent events with the
/// given `probabilities` (`QuantLib::ProbabilityOfNEvents`).
pub fn probability_of_n_events(n: Size, probabilities: &[Probability]) -> Probability {
    let mut counts = Vec::with_capacity(probabilities.len() + 1);
    default_count_probabilities(probabilities.iter().copied(), &mut counts);
    counts.get(n).copied().unwrap_or(0.0)
}

/// The probability of at least `n` of a number of independent events with the
/// given `probabilities` (`QuantLib::ProbabilityOfAtLeastNEvents`, and
/// `BinomialProbabilityOfAtLeastNEvents` if they are all the same).
pub fn probability_of_at_least_n_events(n: Size, probabilities: &[Probability]) -> Probability {
    let mut counts = Vec::with_capacity(probabilities.len() + 1);
    default_count_probabilities(probabilities.iter().copied(), &mut counts);
    counts.iter().skip(n).rev().sum()
}
