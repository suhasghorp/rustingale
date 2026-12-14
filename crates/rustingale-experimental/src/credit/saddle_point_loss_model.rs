//! Saddle-point approximation of the losses
//! (`ql/experimental/credit/saddlepointlossmodel.hpp`).

use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;

use rustingale_core::{Probability, Real, Result, ql_require};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::solvers1d::Brent;
use rustingale_time::Date;

use super::basket::{Basket, CreditName, TrancheLossModel, TrancheRiskModel};
use super::conditional_loss_model::ConditionalLossModel;
use super::loss_distribution::check_probability;
use super::loss_distribution_model::loss_from_fraction;

/// Names that default with a probability this close to one are sure to.
const CERTAIN: Probability = 1.0 - 1.0e-14;
/// Relative distance from the ends of the attainable losses.
const EDGE: Real = 1.0e-12;
/// How much the terms of high order may multiply or divide the first one.
const LARGEST_CORRECTION: Real = 2.0;
/// Accuracy of percentiles, as a fraction of the tranche.
const PERCENTILE_ACCURACY: Real = 1.0e-9;

/// Losses approximated, given the systemic factors, from the cumulant
/// generating function of their sum at its saddle point
/// (`QuantLib::SaddlePointLossModel`).
///
/// It is fast for large portfolios and accurate in the tail. It takes the
/// losses for continuous, so it is poor for losses below that of a single
/// name. See R. Martin, K. Thompson and C. Browne, "Taking to the saddle",
/// Risk (June 2001), 91-94; R. Martin, "The saddlepoint method and portfolio
/// optionalities", Risk (December 2006), 93-95; and A. Antonov, S. Mechkov
/// and T. Misirpashaev, "Analytical techniques for synthetic CDOs and credit
/// default risk measures", NumeriX (2005), for the terms of high order.
///
/// Where C++ deviates from the papers this follows them: the corrections of
/// high order are complete, where C++ has commented out half of them as
/// unstable (with a factor missing); the expected loss of a tranche is that
/// of the distribution of the losses, not the tranche of their conditional
/// expectation; the expected shortfall is of the tranche, not of the
/// portfolio; and the split of a loss weighs each value of the factors by the
/// density of the loss there. The corrections are limited to a factor of two,
/// since they diverge when a few names make up the loss.
///
/// With a model of random recoveries, each name loses its expected loss given
/// default and the factors.
#[derive(Debug, Clone)]
pub struct SaddlePointLossModel<M> {
    model: Arc<M>,
}

/// The basket at a date.
struct Portfolio<'a, M> {
    model: &'a M,
    notionals: Vec<Real>,
    thresholds: Vec<Option<Real>>,
}

/// The portfolio given the factors.
#[derive(Default)]
struct Conditional {
    /// The probability and the loss of each name that may or may not default.
    names: Vec<(Probability, Real)>,
    /// The loss of those sure to.
    certain: Real,
    expected: Real,
    maximum: Real,
}

/// The cumulant generating function and its derivatives at the saddle point.
struct Saddle {
    point: Real,
    /// `K(s) - s x`.
    exponent: Real,
    second: Real,
    third: Real,
    fourth: Real,
}

impl<M: ConditionalLossModel> SaddlePointLossModel<M> {
    /// Losses of the defaults and recoveries given by `model`.
    pub const fn new(model: Arc<M>) -> Self {
        Self { model }
    }

    fn portfolio(&self, basket: &Basket, date: Date) -> Result<Portfolio<'_, M>> {
        Ok(Portfolio {
            model: &self.model,
            notionals: basket.names().iter().map(CreditName::notional).collect(),
            thresholds: self.model.default_thresholds(basket, date)?,
        })
    }

    /// The probability that the whole portfolio of `basket` loses more than
    /// `loss` up to `date` (`probOverPortfLoss`).
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    pub fn probability_over_portfolio_loss(
        &self,
        basket: &Basket,
        date: Date,
        loss: Real,
    ) -> Result<Probability> {
        self.portfolio(basket, date)?.probability_over(loss)
    }

    /// The probability density of the losses of the whole portfolio of
    /// `basket` up to `date` at `loss` (`probDensity`; C++'s is for the loss
    /// as a fraction of the notional).
    ///
    /// # Errors
    /// Returns an error if the model does not fit the basket or a curve
    /// cannot be evaluated.
    pub fn loss_density(&self, basket: &Basket, date: Date, loss: Real) -> Result<Real> {
        self.portfolio(basket, date)?
            .expected_value(|given| given.density(loss))
    }

    /// The expected loss of each name given that the whole portfolio of
    /// `basket` loses `loss` up to `date`; they add up to it
    /// (`splitVaRLevel`).
    ///
    /// # Errors
    /// Returns an error if the portfolio cannot lose that amount, the model
    /// does not fit the basket or a curve cannot be evaluated.
    pub fn split_loss(&self, basket: &Basket, date: Date, loss: Real) -> Result<Vec<Real>> {
        let portfolio = self.portfolio(basket, date)?;
        let names = basket.size();
        let mut given = Conditional::default();
        let mut weighted =
            self.model
                .latent_model()
                .expected_values(names + 1, |factors, values| {
                    portfolio.condition(factors, &mut given);
                    values.fill(0.0);
                    let Some(saddle) = given.saddle(loss) else {
                        return;
                    };
                    let density = saddle.density();
                    values[names] = density;
                    for (name, value) in values[..names].iter_mut().enumerate() {
                        let (p, own_loss) = portfolio.name(name, factors);
                        *value = density * own_loss * tilted(p, own_loss * saddle.point);
                    }
                })?;
        let density = weighted.pop().unwrap_or_default();
        ql_require!(density > 0.0, "the portfolio cannot lose {loss}");
        // the terms of each name add up to the loss at every node
        for value in &mut weighted {
            *value /= density;
        }
        Ok(weighted)
    }
}

impl<M: ConditionalLossModel> Portfolio<'_, M> {
    /// The probability of default of `name` and its loss given the
    /// `factors`.
    fn name(&self, name: usize, factors: &[Real]) -> (Probability, Real) {
        let threshold = self.thresholds[name];
        let recovery = self.model.conditional_recovery(name, threshold, factors);
        (
            self.model
                .conditional_default_probability(name, threshold, factors),
            self.notionals[name] * (1.0 - recovery),
        )
    }

    fn condition(&self, factors: &[Real], given: &mut Conditional) {
        given.names.clear();
        given.certain = 0.0;
        for name in 0..self.notionals.len() {
            let (p, loss) = self.name(name, factors);
            if p >= CERTAIN {
                given.certain += loss;
            } else if p > 0.0 && loss > 0.0 {
                given.names.push((p, loss));
            }
        }
        given.expected = given.certain + given.names.iter().map(|(p, loss)| p * loss).sum::<Real>();
        given.maximum = given.certain + given.names.iter().map(|(_, loss)| loss).sum::<Real>();
    }

    fn expected_value(&self, f: impl Fn(&Conditional) -> Real) -> Result<Real> {
        let mut given = Conditional::default();
        self.model.latent_model().expected_value(|factors| {
            self.condition(factors, &mut given);
            f(&given)
        })
    }

    fn probability_over(&self, loss: Real) -> Result<Probability> {
        self.expected_value(|given| given.probability_over(loss))
            // the rounding of the integral
            .map(|p| p.clamp(0.0, 1.0))
    }

    /// The expected loss between two amounts.
    fn expected_loss_between(&self, from: Real, to: Real) -> Result<Real> {
        self.expected_value(|given| (given.excess(from) - given.excess(to)).clamp(0.0, to - from))
    }
}

/// The probability of default `p` after weighing a default by `exp(x)`.
fn tilted(p: Probability, x: Real) -> Probability {
    if p <= 0.0 {
        0.0
    } else {
        p / (p + (1.0 - p) * (-x).exp())
    }
}

impl Conditional {
    /// The saddle point for `loss`, if it is strictly between the least and
    /// the greatest that can be lost.
    fn saddle(&self, loss: Real) -> Option<Saddle> {
        let range = self.maximum - self.certain;
        let target = loss - self.certain;
        if target <= EDGE * range || target >= (1.0 - EDGE) * range {
            return None;
        }
        // the expected loss with the defaults weighed by exp(s loss), which
        // increases with s, and its derivative
        let tilted_loss = |s: Real| {
            self.names
                .iter()
                .fold((0.0, 0.0), |(first, second), &(p, w)| {
                    let p = tilted(p, w * s);
                    (first + w * p, second + w * w * p * (1.0 - p))
                })
        };
        let largest = self.names.iter().map(|(_, w)| *w).fold(0.0, Real::max);
        let (mut low, mut high) = (0.0, 0.0);
        let mut step = 1.0 / largest;
        if tilted_loss(0.0).0 < target {
            loop {
                high += step;
                if tilted_loss(high).0 >= target {
                    break;
                }
                low = high;
                step *= 2.0;
            }
        } else {
            loop {
                low -= step;
                if tilted_loss(low).0 <= target {
                    break;
                }
                high = low;
                step *= 2.0;
            }
        }
        // Newton's method, kept inside the bracket
        let mut s = Real::midpoint(low, high);
        for _ in 0..100 {
            let (value, slope) = tilted_loss(s);
            if value < target {
                low = s;
            } else {
                high = s;
            }
            let newton = s - (value - target) / slope;
            let next = if newton > low && newton < high {
                newton
            } else {
                Real::midpoint(low, high)
            };
            let change = (next - s).abs();
            s = next;
            if change * largest <= 1.0e-13 * (1.0 + s.abs() * largest) {
                break;
            }
        }

        let mut saddle = Saddle {
            point: s,
            exponent: -s * target,
            second: 0.0,
            third: 0.0,
            fourth: 0.0,
        };
        for &(p, w) in &self.names {
            let x = w * s;
            saddle.exponent += if x > 0.0 {
                x + (p + (1.0 - p) * (-x).exp()).ln()
            } else {
                (p * x.exp_m1()).ln_1p()
            };
            let tilted = tilted(p, x);
            let variance = tilted * (1.0 - tilted);
            saddle.second += w * w * variance;
            saddle.third += w.powi(3) * variance * (1.0 - 2.0 * tilted);
            saddle.fourth += w.powi(4) * variance * (1.0 - 6.0 * variance);
        }
        Some(saddle)
    }

    fn probability_over(&self, loss: Real) -> Probability {
        if loss < self.certain {
            return 1.0;
        }
        if loss <= self.certain + EDGE * (self.maximum - self.certain) {
            // that of any default
            let none: Probability = self.names.iter().map(|(p, _)| 1.0 - p).product();
            return 1.0 - none;
        }
        self.saddle(loss).map_or(0.0, |saddle| {
            if saddle.point >= 0.0 {
                saddle.tail().probability
            } else {
                1.0 - saddle.mirrored().tail().probability
            }
        })
    }

    /// The expected value of what is lost above `loss`.
    fn excess(&self, loss: Real) -> Real {
        match self.saddle(loss) {
            Some(saddle) if saddle.point >= 0.0 => saddle.tail().excess,
            Some(saddle) => self.expected - loss + saddle.mirrored().tail().excess,
            None => (self.expected - loss).max(0.0),
        }
    }

    fn density(&self, loss: Real) -> Real {
        self.saddle(loss).map_or(0.0, |saddle| saddle.density())
    }
}

/// What lies beyond a loss.
struct Tail {
    probability: Probability,
    excess: Real,
}

impl Saddle {
    /// The saddle point of the opposite of the loss.
    fn mirrored(&self) -> Self {
        Self {
            point: -self.point,
            third: -self.third,
            ..*self
        }
    }

    fn density(&self) -> Real {
        let k2 = self.second;
        let correction = 1.0 + self.fourth / (8.0 * k2 * k2)
            - 5.0 * self.third * self.third / (24.0 * k2.powi(3));
        self.exponent.exp() / (2.0 * PI * k2).sqrt()
            * correction.clamp(LARGEST_CORRECTION.recip(), LARGEST_CORRECTION)
    }

    /// The probability of a larger loss and the expected excess over it, for
    /// a saddle point that is not negative.
    ///
    /// With the losses weighed by `exp(s loss)` their density around the
    /// saddle point is the normal one `f` plus terms in its derivatives,
    /// `-K3/6 f''' + K4/24 f'''' + K3^2/72 f''''''`; here are the integrals of
    /// each, undoing the weight, and those of it times the excess.
    fn tail(&self) -> Tail {
        let Self {
            point: s,
            second: k2,
            third: k3,
            fourth: k4,
            ..
        } = *self;
        let f = 1.0 / (2.0 * PI * k2).sqrt();
        let i0 = mills_ratio(s * k2.sqrt());
        let i3 = s.powi(3) * i0 - f * (s * s - 1.0 / k2);
        let i4 = s * i3;
        let i6 = s.powi(6) * i0 - f * (s.powi(5) - s.powi(3) / k2 + 3.0 * s / (k2 * k2));

        // the opposites of the derivatives of the above with respect to s
        let j0 = k2 * (f - s * i0);
        let j3 = s.powi(3) * j0 - 3.0 * s * s * i0 + 2.0 * s * f;
        let j4 = s * j3 - i3;
        let j6 = s.powi(6) * j0 - 6.0 * s.powi(5) * i0
            + f * (5.0 * s.powi(4) - 3.0 * s * s / k2 + 3.0 / (k2 * k2));

        let corrected = |first: Real, third: Real, fourth: Real, sixth: Real| {
            let total = first - k3 / 6.0 * third + k4 / 24.0 * fourth + k3 * k3 / 72.0 * sixth;
            total.clamp(first / LARGEST_CORRECTION, first * LARGEST_CORRECTION)
        };
        let weight = self.exponent.exp();
        Tail {
            probability: (weight * corrected(i0, i3, i4, i6)).min(1.0),
            excess: weight * corrected(j0.max(0.0), j3, j4, j6),
        }
    }
}

/// `exp(z^2/2)` times the normal probability above `z >= 0`.
fn mills_ratio(z: Real) -> Real {
    if z < 8.0 {
        return (0.5 * z * z).exp() * CumulativeNormalDistribution::standard().value(-z);
    }
    let inverse = 1.0 / (z * z);
    let series = 1.0
        - inverse
            * (1.0
                - 3.0
                    * inverse
                    * (1.0 - 5.0 * inverse * (1.0 - 7.0 * inverse * (1.0 - 9.0 * inverse))));
    series / (z * PI.sqrt() * SQRT_2)
}

impl<M: ConditionalLossModel> TrancheLossModel for SaddlePointLossModel<M> {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        self.portfolio(basket, date)?
            .expected_loss_between(basket.attachment_amount(), basket.detachment_amount())
    }
}

impl<M: ConditionalLossModel> TrancheRiskModel for SaddlePointLossModel<M> {
    fn probability_over_loss(
        &self,
        basket: &Basket,
        date: Date,
        fraction: Real,
    ) -> Result<Probability> {
        let loss = loss_from_fraction(basket, fraction)?;
        self.portfolio(basket, date)?.probability_over(loss)
    }

    fn percentile(&self, basket: &Basket, date: Date, probability: Probability) -> Result<Real> {
        check_probability(probability)?;
        let portfolio = self.portfolio(basket, date)?;
        let size = basket.tranche_notional();
        let excess = |fraction: Real| -> Result<Real> {
            let loss = basket.attachment_amount() + fraction * size;
            Ok(portfolio.probability_over(loss)? - (1.0 - probability))
        };
        if excess(0.0)? <= 0.0 {
            return Ok(0.0);
        }
        if excess(1.0)? >= 0.0 {
            return Ok(size);
        }
        let mut error = None;
        let solution = Brent::new().solve_with_bracket(
            |fraction| match excess(fraction) {
                Ok(value) => value,
                Err(e) => {
                    error.get_or_insert(e);
                    Real::NAN
                }
            },
            PERCENTILE_ACCURACY,
            0.5,
            0.0,
            1.0,
        );
        error.map_or(solution, Err).map(|fraction| fraction * size)
    }

    fn expected_shortfall(
        &self,
        basket: &Basket,
        date: Date,
        probability: Probability,
    ) -> Result<Real> {
        let percentile = self.percentile(basket, date, probability)?;
        if probability >= 1.0 {
            return Ok(percentile);
        }
        let above = self.portfolio(basket, date)?.expected_loss_between(
            basket.attachment_amount() + percentile,
            basket.detachment_amount(),
        )?;
        Ok((percentile + above / (1.0 - probability)).min(basket.tranche_notional()))
    }
}
