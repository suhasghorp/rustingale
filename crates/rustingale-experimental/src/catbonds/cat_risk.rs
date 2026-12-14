//! Catastrophe risk (`ql/experimental/catbonds/catrisk.{hpp,cpp}`).

use rustingale_core::{BigNatural, Integer, Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{Date, DayCounter, Period, TimeUnit, Year};

/// A catastrophe: when it happens and the loss it causes.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CatEvent {
    /// The date of the event.
    pub date: Date,
    /// The loss.
    pub loss: Real,
}

impl CatEvent {
    /// An event on `date` causing `loss`.
    pub const fn new(date: Date, loss: Real) -> Self {
        Self { date, loss }
    }
}

/// The scenarios of a [`CatRisk`] over some period: each item is one path,
/// the events of the period in date order (`QuantLib::CatSimulation`).
pub type CatSimulation<'a> = Box<dyn Iterator<Item = Result<Vec<CatEvent>>> + Send + 'a>;

/// A source of catastrophe scenarios (`QuantLib::CatRisk`).
pub trait CatRisk: Send + Sync {
    /// The scenarios for the period from `start` to `end`, both included.
    ///
    /// # Errors
    /// Returns an error if `end` is before `start`.
    fn simulation(&self, start: Date, end: Date) -> Result<CatSimulation<'_>>;
}

fn check_period(start: Date, end: Date) -> Result<()> {
    ql_require!(
        start <= end,
        "period end ({end}) must not be before its start ({start})"
    );
    Ok(())
}

/// The events observed over some years (`QuantLib::EventSet`).
///
/// The history is cut into periods as long as the one simulated; each makes
/// one path, so that there are only as many paths as periods.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct EventSet {
    events: Vec<CatEvent>,
    events_start: Date,
    events_end: Date,
}

impl EventSet {
    /// The `events`, in any order, observed from `events_start` to
    /// `events_end`.
    ///
    /// # Errors
    /// Returns an error if the history ends before it starts, an event is
    /// outside it, or a loss is negative or not finite.
    pub fn new(mut events: Vec<CatEvent>, events_start: Date, events_end: Date) -> Result<Self> {
        check_period(events_start, events_end)?;
        for event in &events {
            ql_require!(
                (events_start..=events_end).contains(&event.date),
                "event date ({}) outside the history ({events_start} to {events_end})",
                event.date
            );
            ql_require!(
                event.loss >= 0.0 && event.loss.is_finite(),
                "loss ({}) must be finite and not negative",
                event.loss
            );
        }
        events.sort_by_key(|event| event.date);
        Ok(Self {
            events,
            events_start,
            events_end,
        })
    }

    /// The events, in date order.
    pub fn events(&self) -> &[CatEvent] {
        &self.events
    }
}

impl CatRisk for EventSet {
    fn simulation(&self, start: Date, end: Date) -> Result<CatSimulation<'_>> {
        Ok(Box::new(EventSetSimulation::new(self, start, end)?))
    }
}

/// The paths of an [`EventSet`] (`QuantLib::EventSetSimulation`).
///
/// The periods start on the day and month of the simulated one, the first at
/// or after the start of the history. An event on the day where a period
/// ends and the next one starts belongs to the former only.
///
/// Deviation: a 29 February becomes the 28th in common years, where C++
/// fails to build the period.
#[derive(Debug, Clone)]
pub struct EventSetSimulation<'a> {
    remaining: &'a [CatEvent],
    events_end: Date,
    start: Date,
    end: Date,
    /// Years from the simulated period to the next one in the history.
    shift: Year,
    /// Years between two periods of the history.
    step: Year,
}

fn add_years(date: Date, years: Year) -> Result<Date> {
    date.checked_add_period(Period::new(years, TimeUnit::Years))
}

impl<'a> EventSetSimulation<'a> {
    fn new(set: &'a EventSet, start: Date, end: Date) -> Result<Self> {
        check_period(start, end)?;
        let years = end.year() - start.year();
        let step = if years == 0 || add_years(start, years)? < end {
            years + 1
        } else {
            years
        };
        let mut shift = set.events_start.year() - start.year();
        if add_years(start, shift)? < set.events_start {
            shift += 1;
        }
        Ok(Self {
            remaining: &set.events,
            events_end: set.events_end,
            start,
            end,
            shift,
            step,
        })
    }

    fn next_path(&mut self) -> Result<Option<Vec<CatEvent>>> {
        let period_end = add_years(self.end, self.shift)?;
        if period_end > self.events_end {
            return Ok(None);
        }
        let period_start = add_years(self.start, self.shift)?;
        let first = self.remaining.partition_point(|e| e.date < period_start);
        let last = self.remaining.partition_point(|e| e.date <= period_end);
        let path = self.remaining[first..last]
            .iter()
            .map(|e| Ok(CatEvent::new(add_years(e.date, -self.shift)?, e.loss)))
            .collect::<Result<_>>()?;
        self.remaining = &self.remaining[last..];
        self.shift += self.step;
        Ok(Some(path))
    }
}

impl Iterator for EventSetSimulation<'_> {
    type Item = Result<Vec<CatEvent>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_path().transpose()
    }
}

/// Events arriving as a Poisson process, with losses following a beta
/// distribution (`QuantLib::BetaRisk`).
///
/// Deviations:
/// - C++ draws the time of each event from the start of the period instead
///   of from the previous event, so that the number of events does not
///   follow the Poisson distribution, and events can be out of order. Here
///   the times between events add up.
/// - The events are drawn from this crate's generators, so the paths differ
///   from C++'s, which also depend on its standard library.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BetaRisk {
    max_loss: Real,
    intensity: Real,
    alpha: Real,
    beta: Real,
    seed: BigNatural,
}

impl BetaRisk {
    /// The seed used unless [`Self::with_seed`] sets another: that of a
    /// default-constructed `std::mt19937`.
    pub const DEFAULT_SEED: BigNatural = 5489;

    /// One event every `years` years on average, whose loss is between 0 and
    /// `max_loss` with the given mean and standard deviation.
    ///
    /// # Errors
    /// Returns an error if `years`, `mean` or `std_dev` is not positive, the
    /// mean is not below the maximum, or no beta distribution has such a
    /// standard deviation.
    pub fn new(max_loss: Real, years: Real, mean: Real, std_dev: Real) -> Result<Self> {
        ql_require!(
            years > 0.0 && years.is_finite(),
            "average time between events ({years}) must be positive and finite"
        );
        ql_require!(mean > 0.0, "mean loss ({mean}) must be positive");
        ql_require!(
            mean < max_loss && max_loss.is_finite(),
            "mean {mean} of the loss distribution must be less than the maximum loss {max_loss}"
        );
        ql_require!(
            std_dev > 0.0,
            "standard deviation ({std_dev}) must be positive"
        );
        let normalized_mean = mean / max_loss;
        let normalized_var = (std_dev / max_loss).powi(2);
        let max_var = normalized_mean * (1.0 - normalized_mean);
        ql_require!(
            normalized_var < max_var,
            "standard deviation of {std_dev} is impossible to achieve in a beta distribution \
             with mean {mean}"
        );
        let nu = max_var / normalized_var - 1.0;
        Ok(Self {
            max_loss,
            intensity: 1.0 / years,
            alpha: normalized_mean * nu,
            beta: (1.0 - normalized_mean) * nu,
            seed: Self::DEFAULT_SEED,
        })
    }

    /// The seed of the simulations; 0 takes a random one.
    #[must_use]
    pub const fn with_seed(mut self, seed: BigNatural) -> Self {
        self.seed = seed;
        self
    }
}

impl CatRisk for BetaRisk {
    fn simulation(&self, start: Date, end: Date) -> Result<CatSimulation<'_>> {
        Ok(Box::new(BetaRiskSimulation::new(*self, start, end)?))
    }
}

/// The paths of a [`BetaRisk`], without end
/// (`QuantLib::BetaRiskSimulation`).
#[derive(Debug, Clone)]
pub struct BetaRiskSimulation {
    risk: BetaRisk,
    start: Date,
    days: Integer,
    year_fraction: Time,
    rng: MersenneTwisterUniformRng,
}

impl BetaRiskSimulation {
    fn new(risk: BetaRisk, start: Date, end: Date) -> Result<Self> {
        check_period(start, end)?;
        let day_counter = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
        Ok(Self {
            risk,
            start,
            days: end - start,
            year_fraction: day_counter.year_fraction(start, end),
            rng: MersenneTwisterUniformRng::new(risk.seed),
        })
    }

    /// The time to the next event.
    fn exponential(&mut self) -> Time {
        -self.rng.next_real().ln() / self.risk.intensity
    }

    /// The logarithm of a draw from the gamma distribution of unit scale,
    /// by Marsaglia and Tsang's method.
    fn ln_gamma(&mut self, shape: Real) -> Real {
        if shape < 1.0 {
            // G(a) = G(a + 1) U^(1/a); the logarithm does not underflow
            let boost = self.rng.next_real().ln() / shape;
            return self.ln_gamma(shape + 1.0) + boost;
        }
        let d = shape - 1.0 / 3.0;
        let c = 1.0 / (9.0 * d).sqrt();
        loop {
            let x = InverseCumulativeNormal::standard_value(self.rng.next_real());
            let t = 1.0 + c * x;
            if t <= 0.0 {
                continue;
            }
            let v = t.powi(3);
            let ln_v = v.ln();
            if self.rng.next_real().ln() < d.mul_add(1.0 - v + ln_v, 0.5 * x * x) {
                return d.ln() + ln_v;
            }
        }
    }

    /// A loss: X/(X+Y) of the maximum, for gamma variates X and Y.
    fn loss(&mut self) -> Real {
        let ln_x = self.ln_gamma(self.risk.alpha);
        let ln_y = self.ln_gamma(self.risk.beta);
        self.risk.max_loss / (1.0 + (ln_y - ln_x).exp())
    }

    fn next_path(&mut self) -> Result<Vec<CatEvent>> {
        let mut path = Vec::new();
        let mut time = self.exponential();
        while time < self.year_fraction {
            let days = (time / self.year_fraction * Real::from(self.days)).round() as Integer;
            let date = self.start.checked_add_days(days)?;
            path.push(CatEvent::new(date, self.loss()));
            time += self.exponential();
        }
        Ok(path)
    }
}

impl Iterator for BetaRiskSimulation {
    type Item = Result<Vec<CatEvent>>;

    fn next(&mut self) -> Option<Self::Item> {
        Some(self.next_path())
    }

    fn size_hint(&self) -> (Size, Option<Size>) {
        (Size::MAX, None)
    }
}
