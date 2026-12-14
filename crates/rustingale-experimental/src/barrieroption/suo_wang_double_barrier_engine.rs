//! Suo and Wang's analytic engine for double-barrier options
//! (`ql/experimental/barrieroption/suowangdoublebarrierengine.{hpp,cpp}`).

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff,
    ql_require,
};
use rustingale_engines::AnalyticEuropeanEngine;
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{ExerciseType, Frequency};

/// Prices European double knock-in and knock-out calls and puts with a
/// series over the images of the spot in the barriers
/// (`QuantLib::SuoWangDoubleBarrierEngine`; W. Suo and Y. Wang, "Barrier
/// Option Pricing").
///
/// The series runs over `n = -series..=series` (C++ leaves the last term
/// out). A knock-in is the European option minus the knock-out. The rebate is
/// left out of the value, as in C++; the additional results hold the
/// knock-out and knock-in prices (`barrierOut`, `barrierIn`), the European
/// one (`vanilla`) and the value of receiving the rebate at maturity should
/// a barrier be touched (`rebateIn`).
///
/// # Differences from C++
///
/// For a strike outside the barriers C++ gives the knock-out a meaningless
/// value; here the payoff is limited to the prices between the barriers, so
/// that an option that can't end in the money is worth nothing. C++'s
/// `rebateIn` isn't a price (a rebate of 2 can come to -9.57), and is replaced
/// with the rebate times the probability of touching a barrier, discounted.
#[derive(Debug, Clone)]
pub struct SuoWangDoubleBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    series: Size,
}

impl SuoWangDoubleBarrierEngine {
    /// Engine on `process`, with C++'s five terms on each side of the series.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process, series: 5 }
    }

    /// Sums the series over `n = -series..=series`.
    #[must_use]
    pub const fn with_series(mut self, series: Size) -> Self {
        self.series = series;
        self
    }
}

/// The market and the option's terms.
struct Inputs {
    spot: Real,
    strike: Real,
    option_type: OptionType,
    lo: Real,
    hi: Real,
    /// `sigma sqrt(T)`.
    std_dev: Real,
    /// The drift of the spot's logarithm over the option's life.
    drift: Real,
    /// `2 mu / sigma^2`, with `mu` the yearly drift of the spot's logarithm.
    power: Real,
    discount: Real,
    dividend_discount: Real,
}

impl PricingEngine<DoubleBarrierOption> for SuoWangDoubleBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let exercise = option.exercise();
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "this engine handles only european options"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();
        ql_require!(strike > 0.0, "strike must be positive");
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");
        ql_require!(
            option.barrier_lo() > 0.0,
            "the lower barrier must be positive"
        );
        let knock_in = match option.barrier_type() {
            DoubleBarrierType::KnockIn => true,
            DoubleBarrierType::KnockOut => false,
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki => {
                return Err(QlError::InvalidArgument(
                    "only KnockIn and KnockOut options supported".into(),
                ));
            }
        };

        let time = process.time(last_date)?;
        ql_require!(
            time > 0.0,
            "the option expires today: the formulas need a positive time to expiry"
        );
        let volatility = process
            .black_volatility()
            .black_vol_time(time, strike, false)?;
        ql_require!(volatility > 0.0, "the formulas need a positive volatility");
        let rate = |curve: &dyn rustingale_termstructures::yields::YieldTermStructure| {
            curve
                .zero_rate_time(time, Compounding::Continuous, Frequency::NoFrequency, false)
                .map(|r| r.rate())
        };
        let risk_free = process.risk_free_rate().as_ref();
        let dividends = process.dividend_yield().as_ref();
        let mu = rate(risk_free)? - rate(dividends)? - volatility * volatility / 2.0;
        let inputs = Inputs {
            spot,
            strike,
            option_type: payoff.option_type(),
            lo: option.barrier_lo(),
            hi: option.barrier_hi(),
            std_dev: volatility * time.sqrt(),
            drift: mu * time,
            power: 2.0 * mu / (volatility * volatility),
            discount: risk_free.discount_time(time, false)?,
            dividend_discount: dividends.discount_time(time, false)?,
        };

        let vanilla = AnalyticEuropeanEngine::new(Arc::clone(&self.process))
            .calculate(&VanillaOption::new(*payoff, exercise.clone()))?
            .value;
        let barrier_out = inputs.knock_out(self.series);
        let barrier_in = vanilla - barrier_out;
        let rebate_in = option.rebate() * inputs.discount * inputs.touch(self.series);
        Ok(OptionResults {
            additional_results: BTreeMap::from([
                ("vanilla".to_owned(), vanilla),
                ("barrierOut".to_owned(), barrier_out),
                ("barrierIn".to_owned(), barrier_in),
                ("rebateIn".to_owned(), rebate_in),
            ]),
            ..OptionResults::from_value(if knock_in { barrier_in } else { barrier_out })
        })
    }
}

fn series_terms(series: Size) -> impl Iterator<Item = Real> {
    let series = i32::try_from(series).unwrap_or(i32::MAX);
    (-series..=series).map(Real::from)
}

fn phi(x: Real) -> Real {
    CumulativeNormalDistribution::standard().value(x)
}

impl Inputs {
    /// The knock-out price: the payoff between the barriers under the
    /// density of the paths that stay inside them.
    fn knock_out(&self, series: Size) -> Real {
        let Self {
            spot,
            lo,
            hi,
            power,
            ..
        } = *self;
        let strike = self.strike.clamp(lo, hi);
        let (from, to) = match self.option_type {
            OptionType::Call => (strike, hi),
            OptionType::Put => (lo, strike),
        };
        // the discounted price and probability, between `from` and `to` at
        // maturity, of a spot moved to `image`
        let asset = |image: Real| {
            let d = |level: Real| ((image / level).ln() + self.drift) / self.std_dev + self.std_dev;
            self.dividend_discount * image * (phi(d(from)) - phi(d(to)))
        };
        let cash = |image: Real| {
            let d = |level: Real| ((image / level).ln() + self.drift) / self.std_dev;
            self.discount * self.strike * (phi(d(from)) - phi(d(to)))
        };
        let value: Real = series_terms(series)
            .map(|n| {
                let ratio = (lo / hi).powf(2.0 * n);
                let direct = spot * ratio;
                let reflected = hi * hi / spot * ratio;
                (lo / hi).powf(n * power)
                    * ((asset(direct) - cash(direct))
                        - (hi / spot).powf(power) * (asset(reflected) - cash(reflected)))
            })
            .sum();
        self.option_type.sign() * value
    }

    /// The probability that a barrier is touched by maturity.
    fn touch(&self, series: Size) -> Real {
        let h = (self.hi / self.spot).ln() / self.std_dev;
        let l = (self.lo / self.spot).ln() / self.std_dev;
        1.0 - no_touch(h, l, self.drift / self.std_dev, series)
    }
}

/// The probability that a Brownian motion with drift `tilt` stays between
/// `l` and `h` for a unit of time.
pub(super) fn no_touch(h: Real, l: Real, tilt: Real, series: Size) -> Real {
    series_terms(series)
        .map(|j| {
            let shift = 2.0 * j * (h - l) - tilt;
            let weight = -2.0 * j * tilt * (h - l);
            weight.exp() * (phi(h + shift) - phi(l + shift))
                - (weight + 2.0 * tilt * h).exp() * (phi(-h + shift) - phi(l - 2.0 * h + shift))
        })
        .sum()
}
