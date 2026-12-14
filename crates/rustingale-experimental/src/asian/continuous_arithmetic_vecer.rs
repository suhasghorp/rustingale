//! Vecer's finite-difference engine for continuous arithmetic average-price
//! Asian options
//! (`ql/experimental/exoticoptions/continuousarithmeticasianvecerengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, QlError, Rate, Real, Result, Size, StrikedPayoff, StrikedTypePayoff,
    Time, ql_require,
};
use rustingale_engines::AnalyticEuropeanEngine;
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::Array;
use rustingale_methods::finitedifferences::TridiagonalOperator;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, ExerciseType, Frequency};

/// Rates this close are taken as equal, and times this close to the end of
/// the average as its end.
const EPSILON: Real = 0.00001;

/// Prices European options on the continuous arithmetic average of the
/// underlying with Vecer's one-dimensional equation, by a Crank-Nicolson
/// scheme (`QuantLib::ContinuousArithmeticAsianVecerEngine`;
/// <http://www.stat.columbia.edu/~vecer/asian-vecer.pdf>).
///
/// The average runs to expiry from a start date on or after the evaluation
/// date (the risk-free curve's reference date): the option's own, or else the
/// engine's ([`with_start_date`](Self::with_start_date)), or else the
/// evaluation date. Seasoned options are an error, so there is no current
/// average to give, as C++ does without reading it. Rates are zero rates to
/// expiry, and the volatility the one at the strike.
#[derive(Debug, Clone)]
pub struct ContinuousArithmeticAsianVecerEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    start_date: Option<Date>,
    time_steps: Size,
    asset_steps: Size,
    z_min: Real,
    z_max: Real,
}

impl ContinuousArithmeticAsianVecerEngine {
    /// Engine on `process` with C++'s defaults: 100 steps in time, and 100 in
    /// the asset variable from -1 to 1.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            start_date: None,
            time_steps: 100,
            asset_steps: 100,
            z_min: -1.0,
            z_max: 1.0,
        }
    }

    /// Averages from `start_date` when the option has no start date of its
    /// own.
    #[must_use]
    pub const fn with_start_date(mut self, start_date: Date) -> Self {
        self.start_date = Some(start_date);
        self
    }

    /// Sets the steps in time and in the asset variable.
    ///
    /// # Errors
    /// Returns an error without a step in time or with less than two in the
    /// asset variable.
    pub fn with_grid(mut self, time_steps: Size, asset_steps: Size) -> Result<Self> {
        ql_require!(
            time_steps > 0 && asset_steps > 1,
            "at least 1 time step and 2 asset steps required"
        );
        self.time_steps = time_steps;
        self.asset_steps = asset_steps;
        Ok(self)
    }

    /// Sets the range of the asset variable, the replicating portfolio over
    /// the spot.
    ///
    /// # Errors
    /// Returns an error if zero, where the option is at the money, is not in
    /// the range, or the range is empty.
    pub fn with_range(mut self, z_min: Real, z_max: Real) -> Result<Self> {
        ql_require!(
            z_min <= 0.0 && z_max >= 0.0 && z_min < z_max,
            "strike (0 for vecer fixed strike asian)  not on Grid"
        );
        self.z_min = z_min;
        self.z_max = z_max;
        Ok(self)
    }

    /// A call per unit of spot, `z` being today's portfolio over the spot.
    fn solve(&self, z: Real, variance_rate: Real, average: &Averaging) -> Result<Real> {
        ql_require!(z >= self.z_min && z <= self.z_max, "spot not on grid");
        let last = self.asset_steps;
        let h = (self.z_max - self.z_min) / last as Real;
        let k = average.end / self.time_steps as Real;
        let node = |i: Size| self.z_min + i as Real * h;
        // half a step in time of the diffusion at a node
        let diffusion = |i: Size, t: Time| {
            let distance = node(i) - (-average.dividend * t).exp() * average.holding(t);
            0.25 * k * variance_rate * distance * distance / (h * h)
        };

        let mut u: Array = (0..=last).map(|i| node(i).max(0.0)).collect();
        for step in 0..self.time_steps {
            // the explicit half: zero at the bottom, a slope of one on top
            let t = average.end - step as Real * k;
            let mut rhs = Array::new(last + 1);
            for i in 1..last {
                rhs[i] = u[i] + diffusion(i, t) * (u[i - 1] - 2.0 * u[i] + u[i + 1]);
            }
            // the implicit half
            let t = average.end - (step + 1) as Real * k;
            let mut operator = TridiagonalOperator::with_size(last + 1)?;
            operator.set_first_row(1.0, 0.0)?;
            for i in 1..last {
                let a = diffusion(i, t);
                operator.set_mid_row(i, -a, 1.0 + 2.0 * a, -a)?;
            }
            operator.set_last_row(-1.0, 1.0)?;
            rhs[last] = h;
            u = operator.solve_for(&rhs)?;
        }
        let below = (((z - self.z_min) / h) as Size).min(last - 1);
        Ok(u[below] + (u[below + 1] - u[below]) * (z - node(below)) / h)
    }
}

/// The averaging period, in years from today, and the rates.
struct Averaging {
    start: Time,
    end: Time,
    rate: Rate,
    dividend: Rate,
}

impl Averaging {
    /// What to hold of the asset at `t` to replicate the average (C++
    /// `cont_strategy`).
    fn holding(&self, t: Time) -> Real {
        if (t - self.end).abs() < EPSILON {
            return 0.0;
        }
        let carry = self.rate - self.dividend;
        let averaged = self.end - t.max(self.start);
        let growth = if carry.abs() >= EPSILON {
            (1.0 - (-carry * averaged).exp()) / carry
        } else {
            averaged
        };
        (self.dividend * (t - self.end)).exp() * growth / (self.end - self.start)
    }
}

/// The continuous zero rate of `curve` to `date` on its own day counter.
fn zero_rate(curve: &dyn YieldTermStructure, date: Date) -> Result<Rate> {
    Ok(curve
        .zero_rate(
            date,
            curve.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

impl PricingEngine<ContinuousAveragingAsianOption> for ContinuousArithmeticAsianVecerEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousAveragingAsianOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let risk_free = process.risk_free_rate();
        let today = risk_free.reference_date();
        let maturity = option.exercise().last_date()?;
        if maturity < today {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            option.average_type() == AverageType::Arithmetic,
            "not an Arithmetic average option"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let start_date = option.start_date().or(self.start_date).unwrap_or(today);
        ql_require!(start_date >= today, "Seasoned Asian not yet implemented");
        ql_require!(
            start_date <= maturity,
            "Average Start must be before Average End"
        );

        let day_counter = risk_free.day_counter();
        let average = Averaging {
            start: day_counter.year_fraction(today, start_date),
            end: day_counter.year_fraction(today, maturity),
            rate: zero_rate(risk_free.as_ref(), maturity)?,
            dividend: zero_rate(process.dividend_yield().as_ref(), maturity)?,
        };
        if average.end - average.start < 0.001 {
            // all but a vanilla option
            let vanilla = VanillaOption::new(*payoff, option.exercise().clone());
            let engine = AnalyticEuropeanEngine::new(Arc::clone(&self.process));
            return Ok(OptionResults::from_value(engine.calculate(&vanilla)?.value));
        }

        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let strike = payoff.strike();
        let volatility = process
            .black_volatility()
            .black_vol(maturity, strike, false)?;
        let discount = (-average.rate * average.end).exp();
        let z = average.holding(0.0) - discount * strike / spot;
        let call = spot * self.solve(z, volatility * volatility, &average)?;
        let value = match payoff.option_type() {
            OptionType::Call => call,
            // the portfolio replicates the average less the strike
            OptionType::Put => call - spot * z,
        };
        Ok(OptionResults::from_value(value))
    }
}
