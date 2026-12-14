//! Monte Carlo default models (`ql/experimental/credit/{randomdefaultlatentmodel,
//! randomlosslatentmodel}.hpp`).

use rustingale_core::{BigNatural, Integer, Probability, Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::functions::{DEFAULT_BETA_ACCURACY, incomplete_beta};
use rustingale_math::randomnumbers::SobolRsg;
use rustingale_time::Date;

use super::basket::{Basket, DefaultCountModel, TrancheLossModel, TrancheRiskModel};
use super::conditional_loss_model::ConditionalLossModel;
use super::constant_loss_model::ConstantLossModel;
use super::loss_distribution::{LossDistribution, check_probability};
use super::loss_distribution_model::loss_from_fraction;
use super::spot_recovery_model::SpotRecoveryModel;
use crate::math::{Copula, FactorSampler, InverseFactorSampler, LatentModel};

/// C++'s default seed.
const DEFAULT_SEED: BigNatural = 2_863_311_530;
/// For the binomial distribution, which takes of the order of the root of the
/// number of scenarios.
const MAX_BETA_ITERATIONS: Integer = 100_000;
/// What a position in the order statistics may exceed a whole number by from
/// rounding.
const POSITION_ROUNDING: Real = 1.0e-9;

/// A statistic of a simulation with the interval that its true value is in
/// with a given probability.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConfidenceInterval {
    /// The estimate.
    pub value: Real,
    /// The lower end of the interval.
    pub lower: Real,
    /// The upper end of the interval.
    pub upper: Real,
}

/// Defaults of the names in a set of scenarios drawn from a latent-variable
/// model (`QuantLib::RandomDefaultLM` and, with random recoveries,
/// `QuantLib::RandomLossLM`).
///
/// A scenario holds the default probability at which each name defaults: it
/// has defaulted by a date if its curve has reached that probability. The
/// scenarios are drawn once, when the model is built, and serve any basket
/// and date. C++ instead turns the probabilities into default times, rounded
/// to days and only up to 4050 days ahead, and draws again for a new basket.
///
/// The statistics are those of the scenarios themselves, without the
/// histograms that C++ goes through. Those with an error or a confidence
/// interval take the scenarios for independent, which those of a Sobol
/// sequence are not: they tend to be better than that.
#[derive(Debug, Clone)]
pub struct SimulatedDefaultModel {
    recoveries: Vec<Real>,
    /// The probabilities at which the names default, scenario by scenario.
    levels: Vec<Probability>,
    /// The recoveries if they do, unless always the same.
    scenario_recoveries: Option<Vec<Real>>,
}

impl SimulatedDefaultModel {
    /// Draws the given number of `scenarios` from `model` with a Sobol
    /// sequence and C++'s default seed.
    ///
    /// # Errors
    /// Returns an error if there are no scenarios.
    pub fn new<C: Copula>(model: &ConstantLossModel<C>, scenarios: Size) -> Result<Self> {
        Self::with_seed(model, scenarios, DEFAULT_SEED)
    }

    /// Draws the given number of `scenarios` from `model` with a Sobol
    /// sequence started from `seed`.
    ///
    /// # Errors
    /// Returns an error if there are no scenarios.
    pub fn with_seed<C: Copula>(
        model: &ConstantLossModel<C>,
        scenarios: Size,
        seed: BigNatural,
    ) -> Result<Self> {
        let sampler = sobol_sampler(model.latent_model(), seed)?;
        Self::with_sampler(model, scenarios, sampler)
    }

    /// Draws the given number of `scenarios` from `model` with `sampler`.
    ///
    /// # Errors
    /// Returns an error if there are no scenarios or the sampler does not fit
    /// the model.
    pub fn with_sampler<C: Copula>(
        model: &ConstantLossModel<C>,
        scenarios: Size,
        sampler: impl FactorSampler<C>,
    ) -> Result<Self> {
        let latent = model.latent_model();
        let names = latent.size();
        let mut levels = Vec::with_capacity(scenarios * names);
        draw(latent, scenarios, sampler, |variables| {
            levels.extend(
                variables
                    .iter()
                    .enumerate()
                    .map(|(name, &y)| latent.copula().cumulative_latent(y, name)),
            );
        })?;
        Ok(Self {
            recoveries: model.recovery_rates().to_vec(),
            levels,
            scenario_recoveries: None,
        })
    }

    /// Draws the given number of `scenarios` of defaults and recoveries from
    /// `model` with a Sobol sequence and C++'s default seed.
    ///
    /// # Errors
    /// Returns an error if there are no scenarios.
    pub fn with_random_recoveries<C: Copula>(
        model: &SpotRecoveryModel<C>,
        scenarios: Size,
    ) -> Result<Self> {
        let sampler = sobol_sampler(model.latent_model(), DEFAULT_SEED)?;
        Self::with_random_recoveries_and_sampler(model, scenarios, sampler)
    }

    /// Draws the given number of `scenarios` of defaults and recoveries from
    /// `model` with `sampler`.
    ///
    /// # Errors
    /// Returns an error if there are no scenarios or the sampler does not fit
    /// the model.
    pub fn with_random_recoveries_and_sampler<C: Copula>(
        model: &SpotRecoveryModel<C>,
        scenarios: Size,
        sampler: impl FactorSampler<C>,
    ) -> Result<Self> {
        let latent = model.latent_model();
        let names = model.recovery_rates().len();
        let mut levels = Vec::with_capacity(scenarios * names);
        let mut scenario_recoveries = Vec::with_capacity(scenarios * names);
        draw(latent, scenarios, sampler, |variables| {
            let (defaults, recoveries) = variables.split_at(names);
            for (name, (&default, &recovery)) in defaults.iter().zip(recoveries).enumerate() {
                levels.push(latent.copula().cumulative_latent(default, name));
                scenario_recoveries.push(model.recovery(name, default, recovery));
            }
        })?;
        Ok(Self {
            recoveries: model.recovery_rates().to_vec(),
            levels,
            scenario_recoveries: Some(scenario_recoveries),
        })
    }

    /// The number of scenarios.
    pub fn scenarios(&self) -> Size {
        self.levels.len() / self.recoveries.len()
    }

    /// What each scenario is worth for `f`, given the positions of the names
    /// that have defaulted by `date` with their losses.
    fn statistic<'a, F>(
        &'a self,
        basket: &Basket,
        date: Date,
        mut f: F,
    ) -> Result<impl Iterator<Item = Real> + use<'a, F>>
    where
        F: FnMut(&mut dyn Iterator<Item = (Size, Real)>) -> Real,
    {
        let size = self.recoveries.len();
        basket.check_size(size)?;
        let names: Vec<_> = basket
            .default_probabilities(date)?
            .into_iter()
            .zip(basket.names())
            .map(|(p, name)| (p, name.notional()))
            .collect();
        Ok(self
            .levels
            .chunks_exact(size)
            .enumerate()
            .map(move |(scenario, levels)| {
                let recoveries = self
                    .scenario_recoveries
                    .as_ref()
                    .map_or(&self.recoveries[..], |all| &all[scenario * size..][..size]);
                let mut defaulted = levels
                    .iter()
                    .zip(&names)
                    .zip(recoveries)
                    .enumerate()
                    .filter(|(_, ((level, (p, _)), _))| *level <= p)
                    .map(|(name, ((_, (_, notional)), recovery))| {
                        (name, notional * (1.0 - recovery))
                    });
                f(&mut defaulted)
            }))
    }

    /// The loss of the portfolio in each scenario.
    fn losses<'a>(
        &'a self,
        basket: &Basket,
        date: Date,
    ) -> Result<impl Iterator<Item = Real> + use<'a>> {
        self.statistic(basket, date, |defaulted| {
            defaulted.map(|(_, loss)| loss).sum()
        })
    }

    /// The loss of the tranche in each scenario, in increasing order.
    fn sorted_tranche_losses(&self, basket: &Basket, date: Date) -> Result<Vec<Real>> {
        let mut losses: Vec<_> = self
            .losses(basket, date)?
            .map(|loss| basket.tranche_loss(loss))
            .collect();
        losses.sort_by(Real::total_cmp);
        Ok(losses)
    }

    /// When each name of `basket` defaults in each scenario, if by `horizon`,
    /// as the time from the start of its curve
    /// (`QuantLib::GaussianRandomDefaultModel`).
    ///
    /// With the Mersenne twister in an [`InverseFactorSampler`] these are the
    /// times that C++ sets in its `Pool`, where a name that does not default gets a time
    /// beyond the horizon.
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    pub fn default_times(&self, basket: &Basket, horizon: Date) -> Result<Vec<Vec<Option<Time>>>> {
        basket.check_size(self.recoveries.len())?;
        let probabilities = basket.default_probabilities(horizon)?;
        self.levels
            .chunks_exact(basket.size())
            .map(|levels| {
                levels
                    .iter()
                    .zip(&probabilities)
                    .zip(basket.names())
                    .map(|((&level, &p), name)| {
                        (level <= p)
                            .then(|| name.default_time(level, horizon))
                            .transpose()
                    })
                    .collect()
            })
            .collect()
    }

    /// The distribution of the losses of the whole portfolio of `basket` up
    /// to `date` (`lossDistribution`).
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    pub fn loss_distribution(&self, basket: &Basket, date: Date) -> Result<LossDistribution> {
        let probability = 1.0 / self.scenarios() as Real;
        Ok(LossDistribution::from_points(
            self.losses(basket, date)?
                .map(|loss| (loss, probability))
                .collect(),
        ))
    }

    /// The expected loss of the tranche of `basket` up to `date`, with the
    /// interval around it of the given `confidence`
    /// (`expectedTrancheLossInterval`).
    ///
    /// # Errors
    /// Returns an error if the confidence is not strictly between 0 and 1,
    /// the model does not fit the basket or a curve cannot be evaluated.
    pub fn expected_tranche_loss_interval(
        &self,
        basket: &Basket,
        date: Date,
        confidence: Probability,
    ) -> Result<ConfidenceInterval> {
        check_confidence(confidence)?;
        let losses = self
            .losses(basket, date)?
            .map(|loss| basket.tranche_loss(loss));
        let (value, error) = mean_and_error(losses);
        let width =
            error * InverseCumulativeNormal::try_standard_value(Real::midpoint(1.0, confidence))?;
        Ok(ConfidenceInterval {
            value,
            lower: value - width,
            upper: value + width,
        })
    }

    /// The percentile of the losses of the tranche of `basket` up to `date`,
    /// with the interval of at least the given `confidence` between two of
    /// the simulated losses (`percentileAndInterval`).
    ///
    /// See P. Glasserman, "Monte Carlo methods in financial engineering",
    /// Springer (2003), section 9.1.2. If there are too few scenarios beyond
    /// the percentile, the interval goes up to the nearest limit of the
    /// losses of the tranche.
    ///
    /// # Errors
    /// Returns an error if the confidence or the probability is not strictly
    /// between 0 and 1, the model does not fit the basket or a curve cannot
    /// be evaluated.
    pub fn percentile_interval(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
        confidence: Probability,
    ) -> Result<ConfidenceInterval> {
        check_confidence(confidence)?;
        ql_require!(
            probability > 0.0 && probability < 1.0,
            "percentile ({probability}) must be strictly between 0 and 1"
        );
        let losses = self.sorted_tranche_losses(basket, date)?;
        let tail = 0.5 * (1.0 - confidence);
        // the k-th loss is below the percentile if at least k are, the
        // number of which is binomial
        let at_least = |k: Size| -> Result<Probability> {
            incomplete_beta(
                k as Real,
                (losses.len() + 1 - k) as Real,
                probability,
                DEFAULT_BETA_ACCURACY,
                MAX_BETA_ITERATIONS,
            )
        };
        // the greatest k with that probability at least 1 - tail, and the
        // least one with it at most tail; 0 and one past the end if none
        let below = partition(1, losses.len() + 1, |k| Ok(at_least(k)? >= 1.0 - tail))? - 1;
        let above = partition(1, losses.len() + 1, |k| Ok(at_least(k)? > tail))?;
        Ok(ConfidenceInterval {
            value: losses[position(losses.len(), probability)],
            lower: if below == 0 { 0.0 } else { losses[below - 1] },
            upper: losses
                .get(above - 1)
                .copied()
                .unwrap_or_else(|| basket.tranche_notional()),
        })
    }

    /// The probability that each name of `basket` defaults by `date` and is
    /// the `n`th to do so, counting from one (`probsBeingNthEvent`).
    ///
    /// # Errors
    /// Returns an error if `n` is zero or above the number of names, the
    /// model does not fit the basket or a curve cannot be evaluated.
    pub fn probabilities_of_being_nth(
        &self,
        basket: &Basket,
        n: Size,
        date: Date,
    ) -> Result<Vec<Probability>> {
        ql_require!(
            (1..=basket.size()).contains(&n),
            "no default number {n} in a basket of {} names",
            basket.size()
        );
        basket.check_size(self.recoveries.len())?;
        let probabilities = basket.default_probabilities(date)?;
        let mut counts = vec![0_u32; basket.size()];
        let mut defaults = Vec::with_capacity(basket.size());
        for levels in self.levels.chunks_exact(basket.size()) {
            defaults.clear();
            for (name, (&level, &p)) in levels.iter().zip(&probabilities).enumerate() {
                if level <= p {
                    defaults.push((0.0, name, level));
                }
            }
            if defaults.len() < n {
                continue;
            }
            for (time, name, level) in &mut defaults {
                *time = basket.names()[*name].default_time(*level, date)?;
            }
            defaults.sort_by(|a, b| a.0.total_cmp(&b.0));
            counts[defaults[n - 1].1] += 1;
        }
        Ok(counts
            .into_iter()
            .map(|count| Real::from(count) / self.scenarios() as Real)
            .collect())
    }

    /// The correlation of the defaults of the names `i` and `j` of `basket`
    /// by `date` (`defaultCorrelation`).
    ///
    /// # Errors
    /// Returns an error if there is no such name, the model does not fit the
    /// basket, a curve cannot be evaluated, or a name defaults in all the
    /// scenarios or in none.
    pub fn default_correlation(
        &self,
        basket: &Basket,
        date: Date,
        i: Size,
        j: Size,
    ) -> Result<Real> {
        basket.check_size(self.recoveries.len())?;
        ql_require!(
            i < basket.size() && j < basket.size(),
            "no names {i} and {j} in a basket of {}",
            basket.size()
        );
        let (p_i, p_j) = (
            basket.names()[i].default_probability(date)?,
            basket.names()[j].default_probability(date)?,
        );
        let (mut first, mut second, mut both) = (0_u32, 0_u32, 0_u32);
        for levels in self.levels.chunks_exact(basket.size()) {
            let (a, b) = (levels[i] <= p_i, levels[j] <= p_j);
            first += u32::from(a);
            second += u32::from(b);
            both += u32::from(a && b);
        }
        let scenarios = self.scenarios() as Real;
        let [first, second, both] = [first, second, both].map(|n| Real::from(n) / scenarios);
        let variance = first * (1.0 - first) * second * (1.0 - second);
        ql_require!(
            variance > 0.0,
            "a name defaults in all the scenarios or in none"
        );
        Ok((both - first * second) / variance.sqrt())
    }

    /// What each name of `basket` contributes to the losses of its tranche
    /// that reach `loss` up to `date`, as a fraction of them, with the
    /// interval of the given `confidence` (`splitVaRAndError`).
    ///
    /// The loss that the tranche bears is shared among the names that have
    /// defaulted in the order in which they did: those that only used up the
    /// attachment amount contribute nothing. The fractions are averages over
    /// the scenarios with such losses.
    ///
    /// # Errors
    /// Returns an error if the loss is not positive, it is not reached in at
    /// least two scenarios, the confidence is not strictly between 0 and 1,
    /// the model does not fit the basket or a curve cannot be evaluated.
    pub fn split_loss(
        &self,
        basket: &Basket,
        date: Date,
        loss: Real,
        confidence: Probability,
    ) -> Result<Vec<ConfidenceInterval>> {
        ql_require!(loss > 0.0, "loss to split ({loss}) must be positive");
        check_confidence(confidence)?;
        let losses: Vec<Real> = self.losses(basket, date)?.collect();
        let probabilities = basket.default_probabilities(date)?;
        let size = basket.size();
        // the rounding of the sums of losses
        let threshold = loss * (1.0 - 1.0e-12);
        let mut shares = vec![Vec::new(); size];
        for (scenario, &total) in losses.iter().enumerate() {
            let tranche_loss = basket.tranche_loss(total);
            if tranche_loss < threshold {
                continue;
            }
            let range = scenario * size..(scenario + 1) * size;
            let recoveries = self
                .scenario_recoveries
                .as_ref()
                .map_or(&self.recoveries[..], |all| &all[range.clone()]);
            let mut defaults = Vec::new();
            for (name, &level) in self.levels[range].iter().enumerate() {
                if level <= probabilities[name] {
                    defaults.push((basket.names()[name].default_time(level, date)?, name));
                }
            }
            defaults.sort_by(|a, b| a.0.total_cmp(&b.0));
            for share in &mut shares {
                share.push(0.0);
            }
            let mut sum = 0.0;
            let mut borne = 0.0;
            for (_, name) in defaults {
                sum += basket.names()[name].notional() * (1.0 - recoveries[name]);
                let next = basket.tranche_loss(sum);
                if let Some(share) = shares[name].last_mut() {
                    *share = (next - borne) / tranche_loss;
                }
                borne = next;
            }
        }
        ql_require!(
            shares[0].len() > 1,
            "the tranche loses {loss} in fewer than two scenarios"
        );
        let quantile =
            InverseCumulativeNormal::try_standard_value(Real::midpoint(1.0, confidence))?;
        Ok(shares
            .into_iter()
            .map(|shares| {
                let (value, error) = mean_and_error(shares.into_iter());
                ConfidenceInterval {
                    value,
                    lower: value - quantile * error,
                    upper: value + quantile * error,
                }
            })
            .collect())
    }
}

fn sobol_sampler<C: Copula>(
    latent: &LatentModel<C>,
    seed: BigNatural,
) -> Result<InverseFactorSampler> {
    Ok(InverseFactorSampler::new(SobolRsg::with_seed(
        latent.factor_count() + latent.size(),
        seed,
    )?))
}

/// Calls `visit` with the latent variables of each scenario.
fn draw<C: Copula>(
    latent: &LatentModel<C>,
    scenarios: Size,
    mut sampler: impl FactorSampler<C>,
    mut visit: impl FnMut(&[Real]),
) -> Result<()> {
    ql_require!(scenarios > 0, "no scenarios");
    let mut factors = vec![0.0; latent.factor_count() + latent.size()];
    let mut variables = vec![0.0; latent.size()];
    for _ in 0..scenarios {
        sampler.sample(latent, &mut factors)?;
        let (systemic, idiosyncratic) = factors.split_at(latent.factor_count());
        for (i, (variable, &z)) in variables.iter_mut().zip(idiosyncratic).enumerate() {
            *variable = latent.latent_value(i, systemic, z);
        }
        visit(&variables);
    }
    Ok(())
}

fn check_confidence(confidence: Probability) -> Result<()> {
    ql_require!(
        confidence > 0.0 && confidence < 1.0,
        "confidence ({confidence}) must be strictly between 0 and 1"
    );
    Ok(())
}

/// The position among `size` sorted values of their percentile: the least
/// value that is not exceeded with the given `probability`.
fn position(size: Size, probability: Probability) -> Size {
    let rank = (size as Real * probability - POSITION_ROUNDING).ceil();
    (rank.max(1.0) as Size).min(size) - 1
}

/// The first number from `low` for which `f` is false, or `high`, with `f`
/// true up to a point.
fn partition(low: Size, high: Size, f: impl Fn(Size) -> Result<bool>) -> Result<Size> {
    let (mut low, mut high) = (low, high);
    while low < high {
        let middle = usize::midpoint(low, high);
        if f(middle)? {
            low = middle + 1;
        } else {
            high = middle;
        }
    }
    Ok(low)
}

/// The mean of the `values` and its standard error.
fn mean_and_error(values: impl Iterator<Item = Real>) -> (Real, Real) {
    let (mut count, mut mean, mut squares) = (0.0, 0.0, 0.0);
    for value in values {
        count += 1.0;
        let change = value - mean;
        mean += change / count;
        squares += change * (value - mean);
    }
    let variance = if count > 1.0 {
        squares / (count - 1.0)
    } else {
        0.0
    };
    (mean, (variance / count).sqrt())
}

impl TrancheLossModel for SimulatedDefaultModel {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        let total: Real = self
            .losses(basket, date)?
            .map(|loss| basket.tranche_loss(loss))
            .sum();
        Ok(total / self.scenarios() as Real)
    }
}

impl TrancheRiskModel for SimulatedDefaultModel {
    fn probability_over_loss(
        &self,
        basket: &Basket,
        date: Date,
        fraction: Real,
    ) -> Result<Probability> {
        // the rounding of the sums of losses
        let threshold = loss_from_fraction(basket, fraction)? + 1.0e-12 * basket.notional();
        let count = self
            .losses(basket, date)?
            .filter(|&loss| loss > threshold)
            .count();
        Ok(count as Real / self.scenarios() as Real)
    }

    fn percentile(&self, basket: &Basket, date: Date, probability: Probability) -> Result<Real> {
        check_probability(probability)?;
        let losses = self.sorted_tranche_losses(basket, date)?;
        Ok(losses[position(losses.len(), probability)])
    }

    fn expected_shortfall(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
    ) -> Result<Real> {
        check_probability(probability)?;
        let losses = self.sorted_tranche_losses(basket, date)?;
        let position = position(losses.len(), probability);
        let percentile = losses[position];
        let beyond = losses.len() as Real * (1.0 - probability);
        if beyond <= POSITION_ROUNDING {
            return Ok(percentile);
        }
        // the percentile takes part only as far as it is beyond the
        // probability
        let excess: Real = losses[position..]
            .iter()
            .map(|loss| loss - percentile)
            .sum();
        Ok(percentile + excess / beyond)
    }
}

impl DefaultCountModel for SimulatedDefaultModel {
    fn probability_of_at_least(&self, basket: &Basket, n: Size, date: Date) -> Result<Probability> {
        let total: Real = self
            .statistic(
                basket,
                date,
                |defaulted| {
                    if defaulted.count() >= n { 1.0 } else { 0.0 }
                },
            )?
            .sum();
        Ok(total / self.scenarios() as Real)
    }

    fn recoveries(&self) -> &[Real] {
        &self.recoveries
    }
}
