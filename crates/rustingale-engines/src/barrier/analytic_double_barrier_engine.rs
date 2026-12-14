//! Analytic engine for double-barrier European options
//! (`ql/pricingengines/barrier/analyticdoublebarrierengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, Time,
    ql_require,
};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine,
};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{ExerciseType, Frequency};

use crate::BlackCalculator;
use crate::vanilla::expired_results;

/// Prices European double knock-in and knock-out calls and puts with flat
/// barriers, monitored continuously, with Ikeda and Kunitomo's series
/// (`QuantLib::AnalyticDoubleBarrierEngine`; "Pricing options with curved
/// boundaries", *Mathematical Finance* 2, 1992; Haug, *Option Pricing
/// Formulas*, 2nd ed., p. 156).
///
/// The series runs over `n = -series..=series` (C++'s default is 5; see
/// [`with_series`](Self::with_series)). A knock-in is the Black value minus
/// the knock-out, floored at zero. The formula holds only for a strike
/// between the barriers; the rebate is ignored, and KIKO and KOKI options
/// are an error. Only the value is given.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticDoubleBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    series: Size,
}

impl AnalyticDoubleBarrierEngine {
    /// Engine on `process`, with C++'s five terms on each side of the series.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process, series: 5 }
    }

    /// Sums the series over `n = -series..=series` (C++ `series`).
    #[must_use]
    pub const fn with_series(mut self, series: Size) -> Self {
        self.series = series;
        self
    }
}

/// The market and contract inputs of the series.
#[derive(Debug, Clone, Copy)]
struct Inputs {
    spot: Real,
    strike: Real,
    barrier_lo: Real,
    barrier_hi: Real,
    residual_time: Time,
    std_dev: Real,
    /// `2b/σ² + 1`, with `b = r - q`.
    mu1: Real,
    /// `(b + σ²/2) T / (σ√T)`.
    bsigma: Real,
    risk_free_discount: Real,
    dividend_yield: Real,
}

impl PricingEngine<DoubleBarrierOption> for AnalyticDoubleBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let exercise = option.exercise();
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "this engine handles only european options"
        );
        let payoff = option.payoff();
        let StrikedPayoff::PlainVanilla(vanilla_payoff) = payoff else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = vanilla_payoff.strike();
        ql_require!(strike > 0.0, "strike must be positive");
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier(s) already touched");
        let barrier_type = option.barrier_type();
        if matches!(
            barrier_type,
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki
        ) {
            return Err(QlError::InvalidArgument(format!(
                "unsupported double-barrier type: {barrier_type}"
            )));
        }

        let residual_time = process.time(last_date)?;
        ql_require!(
            residual_time > 0.0,
            "the option expires today: the formulas need a positive time to expiry"
        );
        let volatility = process
            .black_volatility()
            .black_vol_time(residual_time, strike, false)?;
        let volatility_squared = volatility * volatility;
        let std_dev = volatility * residual_time.sqrt();
        let risk_free = process.risk_free_rate();
        let dividends = process.dividend_yield();
        let r = zero_rate(risk_free.as_ref(), residual_time)?;
        let q = zero_rate(dividends.as_ref(), residual_time)?;
        let cost_of_carry = r - q;
        let risk_free_discount = risk_free.discount_time(residual_time, false)?;
        let inputs = Inputs {
            spot,
            strike,
            barrier_lo: option.barrier_lo(),
            barrier_hi: option.barrier_hi(),
            residual_time,
            std_dev,
            mu1: 2.0 * cost_of_carry / volatility_squared + 1.0,
            bsigma: (cost_of_carry + volatility_squared / 2.0) * residual_time / std_dev,
            risk_free_discount,
            dividend_yield: q,
        };

        let option_type = vanilla_payoff.option_type();
        let knock_out = match option_type {
            OptionType::Call => call_ko(&inputs, self.series),
            OptionType::Put => put_ko(&inputs, self.series),
        };
        let value = if barrier_type == DoubleBarrierType::KnockIn {
            // the knock-in is the vanilla option minus the knock-out
            let forward =
                spot * dividends.discount_time(residual_time, false)? / risk_free_discount;
            let vanilla =
                BlackCalculator::with_payoff(payoff, forward, std_dev, risk_free_discount)?
                    .value()
                    .max(0.0);
            (vanilla - knock_out).max(0.0)
        } else {
            knock_out
        };
        Ok(OptionResults::from_value(value))
    }
}

/// The continuously compounded zero rate of `curve` to time `t`.
pub(crate) fn zero_rate(curve: &dyn YieldTermStructure, t: Time) -> Result<Real> {
    Ok(curve
        .zero_rate_time(t, Compounding::Continuous, Frequency::NoFrequency, false)?
        .rate())
}

/// One term's barrier powers: `(U^n / L^n, L^(n+1) / (U^n S), L^(2n),
/// U^(2n), L^(2n+2))`, computed as C++ does.
fn powers(inputs: &Inputs, n: Real) -> (Real, Real, Real, Real, Real) {
    let (lo, hi, spot) = (inputs.barrier_lo, inputs.barrier_hi, inputs.spot);
    (
        hi.powf(n) / lo.powf(n),
        lo.powf(n + 1.0) / (hi.powf(n) * spot),
        lo.powf(2.0 * n),
        hi.powf(2.0 * n),
        lo.powf(2.0 * n + 2.0),
    )
}

/// The terms `n = -series..=series`.
fn series_terms(series: Size) -> impl Iterator<Item = Real> {
    let series = i64::try_from(series).unwrap_or(i64::MAX);
    (-series..=series).map(|n| n as Real)
}

/// C++'s `callKO`: the double knock-out call, floored at zero.
fn call_ko(inputs: &Inputs, series: Size) -> Real {
    let f = CumulativeNormalDistribution::standard();
    let Inputs {
        spot,
        strike,
        barrier_hi,
        std_dev,
        mu1,
        bsigma,
        ..
    } = *inputs;
    let (mut acc1, mut acc2) = (0.0, 0.0);
    for n in series_terms(series) {
        let (ratio, reflected, l2n, u2n, l2n2) = powers(inputs, n);
        let d1 = (spot * u2n / (strike * l2n)).ln() / std_dev + bsigma;
        let d2 = (spot * u2n / (barrier_hi * l2n)).ln() / std_dev + bsigma;
        let d3 = (l2n2 / (strike * spot * u2n)).ln() / std_dev + bsigma;
        let d4 = (l2n2 / (barrier_hi * spot * u2n)).ln() / std_dev + bsigma;

        acc1 += ratio.powf(mu1) * (f.value(d1) - f.value(d2))
            - reflected.powf(mu1) * (f.value(d3) - f.value(d4));
        acc2 += ratio.powf(mu1 - 2.0) * (f.value(d1 - std_dev) - f.value(d2 - std_dev))
            - reflected.powf(mu1 - 2.0) * (f.value(d3 - std_dev) - f.value(d4 - std_dev));
    }
    let rend = (-inputs.dividend_yield * inputs.residual_time).exp();
    let kov = spot * rend * acc1 - strike * inputs.risk_free_discount * acc2;
    kov.max(0.0)
}

/// C++'s `putKO`: the double knock-out put, floored at zero.
fn put_ko(inputs: &Inputs, series: Size) -> Real {
    let f = CumulativeNormalDistribution::standard();
    let Inputs {
        spot,
        strike,
        barrier_lo,
        std_dev,
        mu1,
        bsigma,
        ..
    } = *inputs;
    let (mut acc1, mut acc2) = (0.0, 0.0);
    for n in series_terms(series) {
        let (ratio, reflected, l2n, u2n, l2n2) = powers(inputs, n);
        let y1 = (spot * u2n / barrier_lo.powf(2.0 * n + 1.0)).ln() / std_dev + bsigma;
        let y2 = (spot * u2n / (strike * l2n)).ln() / std_dev + bsigma;
        let y3 = (l2n2 / (barrier_lo * spot * u2n)).ln() / std_dev + bsigma;
        let y4 = (l2n2 / (strike * spot * u2n)).ln() / std_dev + bsigma;

        acc1 += ratio.powf(mu1 - 2.0) * (f.value(y1 - std_dev) - f.value(y2 - std_dev))
            - reflected.powf(mu1 - 2.0) * (f.value(y3 - std_dev) - f.value(y4 - std_dev));
        acc2 += ratio.powf(mu1) * (f.value(y1) - f.value(y2))
            - reflected.powf(mu1) * (f.value(y3) - f.value(y4));
    }
    let rend = (-inputs.dividend_yield * inputs.residual_time).exp();
    let kov = strike * inputs.risk_free_discount * acc1 - spot * rend * acc2;
    kov.max(0.0)
}
