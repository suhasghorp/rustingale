//! Backward induction on a Gaussian 1-d model's grid, shared by the swaption
//! engines of `ql/pricingengines/swaption/gaussian1d*swaptionengine.cpp`.

use std::sync::Arc;

use rustingale_core::{OptionType, QlError, Real, Result, Size, Spread, Time};
use rustingale_math::interpolations::{BoundaryCondition, CubicInterpolation, DerivativeApprox};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use super::gaussian1d::{Gaussian1dModel, integrate_gaussian_cubic_payoff};

/// How a pricer integrates over a Gaussian 1-d model's state.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Gaussian1dIntegration {
    /// Grid points on each side of the centre.
    pub points: Size,
    /// Standard deviations covered on each side.
    pub std_devs: Real,
    /// Whether to add what lies beyond the grid.
    pub extrapolate_payoff: bool,
    /// Whether the payoff is taken as flat there, on both sides, instead of
    /// following its last polynomial on the side where the option pays.
    pub flat_payoff_extrapolation: bool,
}

impl Default for Gaussian1dIntegration {
    /// QuantLib's defaults: 64 points over 7 standard deviations, following
    /// the payoff beyond them.
    fn default() -> Self {
        Self {
            points: 64,
            std_devs: 7.0,
            extrapolate_payoff: true,
            flat_payoff_extrapolation: false,
        }
    }
}

/// Which exercise probabilities a Gaussian 1-d swaption engine gives
/// (`Gaussian1dSwaptionEngine::Probabilities`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExerciseProbabilityKind {
    /// In the model's own measure.
    Naive,
    /// As the undiscounted prices of digital options: in the forward measure
    /// of each exercise date.
    Digital,
}

/// What a Gaussian 1-d engine discounts with: the model's curve unless
/// another is given, and a spread over it.
#[derive(Clone, Default)]
pub struct Gaussian1dDiscounting {
    /// The curve, if not the model's.
    pub curve: Option<Arc<dyn YieldTermStructure>>,
    /// The spread (an option-adjusted spread, for a bond), continuously
    /// compounded with the model curve's day counter.
    pub spread: Spread,
}

impl std::fmt::Debug for Gaussian1dDiscounting {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dDiscounting")
            .field("has_curve", &self.curve.is_some())
            .field("spread", &self.spread)
            .finish()
    }
}

impl Gaussian1dDiscounting {
    /// What the spread discounts by over `time`.
    pub fn spread_factor(&self, time: Time) -> Real {
        (-self.spread * time).exp()
    }

    /// The value on `date` of one paid on `pay_date`, `model` being in the
    /// state `y`.
    ///
    /// # Errors
    /// Returns an error if the model cannot give it.
    pub fn zerobond<M: Gaussian1dModel + ?Sized>(
        &self,
        model: &M,
        pay_date: Date,
        date: Date,
        y: Real,
    ) -> Result<Real> {
        let bond = model.zerobond_date(pay_date, Some(date), y, self.curve.as_ref())?;
        if self.spread == 0.0 {
            return Ok(bond);
        }
        let day_counter = model.term_structure().day_counter();
        Ok(bond * self.spread_factor(day_counter.year_fraction(date, pay_date)))
    }
}

/// Values on the standardized grid of a Gaussian 1-d model, rolled back from
/// one date to another.
pub struct Gaussian1dRollback<'a, M: ?Sized> {
    model: &'a M,
    integration: Gaussian1dIntegration,
    option_type: OptionType,
    z: Vec<Real>,
}

impl<M: ?Sized> std::fmt::Debug for Gaussian1dRollback<'_, M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dRollback")
            .field("integration", &self.integration)
            .field("option_type", &self.option_type)
            .finish_non_exhaustive()
    }
}

impl<'a, M: Gaussian1dModel + ?Sized> Gaussian1dRollback<'a, M> {
    /// A rollback on `model` of an option paying in high states (`Call`) or
    /// in low ones (`Put`), which is where its payoff is followed beyond the
    /// grid.
    ///
    /// # Errors
    /// Returns an error if the grid cannot be built.
    pub fn new(
        model: &'a M,
        integration: Gaussian1dIntegration,
        option_type: OptionType,
    ) -> Result<Self> {
        let z = model
            .y_grid_standard(integration.std_devs, integration.points)?
            .as_slice()
            .to_vec();
        Ok(Self {
            model,
            integration,
            option_type,
            z,
        })
    }

    /// The grid: the standardized states the values are at.
    pub fn states(&self) -> &[Real] {
        &self.z
    }

    fn spline(&self, values: &[Real]) -> Result<CubicInterpolation> {
        CubicInterpolation::new(
            self.z.clone(),
            values.to_vec(),
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::Lagrange,
            0.0,
            BoundaryCondition::Lagrange,
            0.0,
        )
    }

    /// The expectation at time `to`, in each state of `at`, of `values` on
    /// the grid at time `from`. Values and result are divided by the model's
    /// numeraire.
    ///
    /// # Errors
    /// Returns an error if a grid or an interpolation cannot be built.
    pub fn roll(&self, values: &[Real], from: Time, to: Time, at: &[Real]) -> Result<Vec<Real>> {
        // a common case: nothing has been worth anything yet
        if values.iter().all(|&v| v == 0.0) {
            return Ok(vec![0.0; at.len()]);
        }
        let payoff = self.spline(values)?;
        at.iter()
            .map(|&y| {
                let grid = self.model.y_grid(
                    self.integration.std_devs,
                    self.integration.points,
                    from,
                    to,
                    y,
                )?;
                let conditional = grid
                    .as_slice()
                    .iter()
                    .map(|&y| payoff.value_with_extrapolation(y, true))
                    .collect::<Result<Vec<_>>>()?;
                integrate_gaussian_cubic_payoff(
                    &self.z,
                    &conditional,
                    self.integration.extrapolate_payoff,
                    self.integration.flat_payoff_extrapolation,
                    self.option_type,
                )
            })
            .collect()
    }

    /// The value today of exercising on the best of `dates`, which must be
    /// increasing and after the model's reference date, and the
    /// probabilities of exercising on each if asked for.
    ///
    /// `exercise_value` gives what exercising is worth, for the index of a
    /// date, the date, and the state then.
    ///
    /// # Errors
    /// Returns an error if there are no dates, or if a value cannot be
    /// computed.
    pub fn bermudan(
        &self,
        dates: &[Date],
        discounting: &Gaussian1dDiscounting,
        probabilities: Option<ExerciseProbabilityKind>,
        mut exercise_value: impl FnMut(Size, Date, Real) -> Result<Real>,
    ) -> Result<(Real, Vec<Real>)> {
        let model = self.model;
        let curve = discounting.curve.as_ref();
        let mut probabilities =
            probabilities.map(|kind| ExerciseProbabilities::new(kind, dates.len()));
        let mut values = Vec::new();
        let mut from = None;
        for (exercise, &date) in dates.iter().enumerate().rev() {
            let time = model.term_structure().time_from_reference(date);
            values = match from {
                None => vec![0.0; self.z.len()],
                Some(from) => self.roll_spreaded(&values, from, time, &self.z, discounting)?,
            };
            if let Some(p) = &mut probabilities {
                let factor = from.map_or(1.0, |from| discounting.spread_factor(from - time));
                p.roll(self, from, time, &self.z, factor)?;
            }
            for (k, (value, &y)) in values.iter_mut().zip(&self.z).enumerate() {
                let numeraire = model.numeraire(time, y, curve)?;
                let exercised = exercise_value(exercise, date, y)? / numeraire;
                if let Some(p) = &mut probabilities {
                    let unit = model.zerobond(time, 0.0, 0.0, curve)? * numeraire;
                    p.record(exercise, k, exercised >= *value, 1.0 / unit);
                }
                *value = value.max(exercised);
            }
            from = Some(time);
        }
        let last = from.ok_or_else(|| QlError::InvalidArgument("no exercise left".into()))?;
        let numeraire = model.numeraire(0.0, 0.0, curve)?;
        let value = self.roll_spreaded(&values, last, 0.0, &[0.0], discounting)?[0] * numeraire;
        let probabilities = match probabilities {
            None => Vec::new(),
            Some(mut p) => {
                let factor = discounting.spread_factor(last);
                p.roll(self, Some(last), 0.0, &[0.0], factor)?;
                p.finish(numeraire)
            }
        };
        Ok((value, probabilities))
    }

    /// As [`Self::roll`], also discounting at the spread of `discounting`.
    ///
    /// # Errors
    /// See [`Self::roll`].
    pub fn roll_spreaded(
        &self,
        values: &[Real],
        from: Time,
        to: Time,
        at: &[Real],
        discounting: &Gaussian1dDiscounting,
    ) -> Result<Vec<Real>> {
        let factor = discounting.spread_factor(from - to);
        let mut rolled = self.roll(values, from, to, at)?;
        for value in &mut rolled {
            *value *= factor;
        }
        Ok(rolled)
    }
}

/// The probabilities of exercising on each date and, last, of not exercising
/// at all, as they are rolled back with an option's value.
#[derive(Debug, Clone)]
pub struct ExerciseProbabilities {
    kind: ExerciseProbabilityKind,
    /// One set of values on the grid for each exercise, and one for none.
    values: Vec<Vec<Real>>,
}

impl ExerciseProbabilities {
    /// Probabilities for `exercises` dates, the last one to come.
    pub fn new(kind: ExerciseProbabilityKind, exercises: Size) -> Self {
        Self {
            kind,
            values: vec![Vec::new(); exercises + 1],
        }
    }

    /// Rolls the probabilities back, each multiplied by `factor`; with no
    /// time to roll `from`, they start at zero.
    ///
    /// # Errors
    /// See [`Gaussian1dRollback::roll`].
    pub fn roll<M: Gaussian1dModel + ?Sized>(
        &mut self,
        rollback: &Gaussian1dRollback<'_, M>,
        from: Option<Time>,
        to: Time,
        at: &[Real],
        factor: Real,
    ) -> Result<()> {
        for values in &mut self.values {
            *values = match from {
                None => vec![0.0; at.len()],
                Some(from) => {
                    let mut rolled = rollback.roll(values, from, to, at)?;
                    for v in &mut rolled {
                        *v *= factor;
                    }
                    rolled
                }
            };
        }
        Ok(())
    }

    /// Records whether the option is exercised on the `exercise`-th date, in
    /// the `state`-th state of those rolled back to. `unit_value` is
    /// 1 / (P(0, t) N(t, y)), what a payment of one in the forward measure of
    /// that date is worth.
    pub fn record(&mut self, exercise: Size, state: Size, exercised: bool, unit_value: Real) {
        let unit = match self.kind {
            ExerciseProbabilityKind::Naive => 1.0,
            ExerciseProbabilityKind::Digital => unit_value,
        };
        let never = self.values.len() - 1;
        if exercise + 1 == never {
            self.values[never][state] = unit;
        }
        if exercised {
            self.values[exercise][state] = unit;
            for later in &mut self.values[exercise + 1..] {
                later[state] = 0.0;
            }
        }
    }

    /// The probabilities, once rolled back to today's only state;
    /// `numeraire` is the model's today.
    pub fn finish(&self, numeraire: Real) -> Vec<Real> {
        let factor = match self.kind {
            ExerciseProbabilityKind::Naive => 1.0,
            ExerciseProbabilityKind::Digital => numeraire,
        };
        self.values
            .iter()
            .map(|v| v.first().copied().unwrap_or(0.0) * factor)
            .collect()
    }
}
