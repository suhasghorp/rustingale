//! Analytic engine for discrete geometric average-price Asian options on a
//! Heston process (`ql/experimental/asian/analytic_discr_geom_av_price_heston.{hpp,cpp}`).
//!
//! It is here and not in `rustingale-experimental` because
//! [`McDiscreteArithmeticAPHestonEngine`](super::McDiscreteArithmeticAPHestonEngine)
//! takes its control variate from it, as in C++.

use std::collections::BTreeMap;
use std::sync::Arc;

use num_complex::Complex64;
use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, QlError, Real, Result, Size, StrikedPayoff,
    StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{
    AverageType, DiscreteAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::integrals::DecayingFourierIntegral;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::processes::HestonProcess;
use rustingale_time::{Date, ExerciseType};

use crate::vanilla::expired_results;

/// Prices European options on the geometric average of the fixings of a
/// Heston process
/// (`QuantLib::AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`; B.
/// Kim, J. Kim, J. Kim and I. S. Wee, "A Recursive Method for Discretely
/// Monitored Geometric Asian Option Prices", *Bull. Korean Math. Soc.* 53,
/// 733-749, 2016).
///
/// Rates and dividends may depend on time. Past fixings are taken from the
/// option. An option on the arithmetic average is priced as the unseasoned
/// geometric one over its fixings to come, the control variate of
/// [`McDiscreteArithmeticAPHestonEngine`](super::McDiscreteArithmeticAPHestonEngine).
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
///
/// # Differences from C++
///
/// - C++ takes the principal value of logarithms whose argument winds around
///   zero, and is wrong when fixings are years apart: with one fixing in 10
///   years it gives 36.17 for an option worth 31.84. Here the logarithm is
///   continuous.
/// - C++ tests `kappa² = 2 sigma²` for a limit that belongs elsewhere, and
///   prices models that meet it wrongly (3.95 instead of 10.09).
/// - C++ stops the Fourier integral at 100 (`xiRightLimit`), too early for
///   averages that vary little: some seasoned puts come out negative. Here
///   it runs until the integrand has died out.
/// - A fixing today is known, and once no others are left so is the payoff.
#[derive(Debug, Clone)]
pub struct AnalyticDiscreteGeometricAveragePriceAsianHestonEngine {
    process: Arc<HestonProcess>,
}

impl AnalyticDiscreteGeometricAveragePriceAsianHestonEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<HestonProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<DiscreteAveragingAsianOption>
    for AnalyticDiscreteGeometricAveragePriceAsianHestonEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &DiscreteAveragingAsianOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let reference_date = process.risk_free_rate().reference_date();
        let exercise_date = option.exercise().last_date()?;
        if exercise_date < reference_date {
            return Ok(expired_results());
        }
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let averaging = option.averaging(reference_date)?;
        let (log_product, past_fixings) = match option.average_type() {
            AverageType::Geometric => (averaging.running_accumulator.ln(), averaging.past_fixings),
            // used as a control variate
            AverageType::Arithmetic => (0.0, 0),
        };
        let average = LogAverage::new(process, &averaging.fixing_dates, log_product, past_fixings)?;
        let discount = process.risk_free_rate().discount(exercise_date, false)?;
        average.price(payoff, discount)
    }
}

/// The logarithm of the geometric average, `known + Σ ln S(t) / fixings` over
/// the fixing times to come.
struct LogAverage<'a> {
    process: &'a HestonProcess,
    /// What the past fixings and today's give.
    known: Real,
    /// All the fixings.
    fixings: Size,
    /// The fixings after today, in order.
    times: Vec<Time>,
    /// The mean of the part to come, but for the variance's share.
    drift: Real,
}

impl<'a> LogAverage<'a> {
    fn new(
        process: &'a HestonProcess,
        fixing_dates: &[Date],
        mut log_product: Real,
        past_fixings: Size,
    ) -> Result<Self> {
        let spot = process.s0().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let log_spot = spot.ln();
        let mut fixings = past_fixings;
        let mut times = Vec::with_capacity(fixing_dates.len());
        let mut drift = 0.0;
        for &date in fixing_dates {
            let t = process.time(date)?;
            if t > 0.0 {
                let growth = process.dividend_yield().discount(date, false)?
                    / process.risk_free_rate().discount(date, false)?;
                drift += log_spot + growth.ln();
                times.push(t);
                fixings += 1;
            } else if t == 0.0 {
                log_product += log_spot;
                fixings += 1;
            }
        }
        ql_require!(fixings > 0, "no fixings given");
        times.sort_by(Real::total_cmp);
        let n = fixings as Real;
        Ok(Self {
            process,
            known: log_product / n,
            fixings,
            times,
            drift: drift / n,
        })
    }

    fn price(&self, payoff: &PlainVanillaPayoff, discount: Real) -> Result<OptionResults> {
        let known = self.known.exp();
        if self.times.is_empty() {
            return Ok(OptionResults::from_value(discount * payoff.value(known)));
        }
        let strike = payoff.strike();
        ql_require!(strike > 0.0, "strike must be positive");
        // the known part scales the strike (eq. 6)
        let adjusted_strike = strike / known;
        let (forward_part, integral) =
            fourier_terms(adjusted_strike, |s| Ok(self.characteristic(s)))?;
        let undiscounted = match payoff.option_type() {
            OptionType::Call => integral + forward_part,
            OptionType::Put => integral - forward_part,
        };
        Ok(OptionResults {
            additional_results: BTreeMap::from([
                ("dcf".to_owned(), discount),
                ("strike".to_owned(), strike),
                ("adjustedStrike".to_owned(), adjusted_strike),
                ("prefactor".to_owned(), known),
                ("term1".to_owned(), forward_part),
                ("term2".to_owned(), integral),
            ]),
            ..OptionResults::from_value(discount * known * undiscounted)
        })
    }

    /// `E[exp(s X)]`, `X` being the part of the average to come (C++ `Phi`,
    /// eq. 21, at `w = 0`; the time after the last fixing then drops out).
    fn characteristic(&self, s: Complex64) -> Complex64 {
        let (v0, rho) = (self.process.v0(), self.process.rho());
        let (kappa, theta) = (self.process.kappa(), self.process.theta());
        let sigma = self.process.sigma();
        let sigma2 = sigma * sigma;
        let n = self.fixings as Real;
        let left = self.times.len() as Real;

        // back from the last fixing: the variance's coefficient `omega`
        // before each fixing, and the logarithms of F
        let omega_fixing = s * (rho / (sigma * n));
        let mut omega = Complex64::new(0.0, 0.0);
        let mut log_f = Complex64::new(0.0, 0.0);
        let mut weight = 0.0;
        let mut total_time = 0.0;
        for (i, &t) in self.times.iter().enumerate().rev() {
            let dt = if i == 0 { t } else { t - self.times[i - 1] };
            total_time += t;
            weight += 1.0 / n;
            omega += omega_fixing;
            let u = s * weight;
            let z = u * ((2.0 * rho * kappa - sigma) / (2.0 * sigma))
                + u * u * (0.5 * (1.0 - rho * rho));
            let root = (kappa * kappa - 2.0 * sigma2 * z).sqrt();
            let slope = kappa - sigma2 * omega;
            let (log_step, ratio) = riccati_step(root, slope, dt);
            log_f += log_step;
            omega = (kappa - 2.0 * ratio) / sigma2;
        }
        let last = self.times.last().copied().unwrap_or_default();
        let mean = s * (self.drift - rho / sigma * (v0 * left + kappa * theta * total_time) / n);
        (mean + omega * v0 + (kappa * last - 2.0 * log_f) * (kappa * theta / sigma2)).exp()
    }
}

/// For `F(t) = cosh(root t / 2) + slope sinh(root t / 2) / root` (eq. 11), the
/// logarithm of `F(t)`, continuous from 0 at `t = 0`, and `F'(t) / F(t)`.
fn riccati_step(root: Complex64, slope: Complex64, t: Time) -> (Complex64, Complex64) {
    let x = root * (0.5 * t);
    if x.norm() < 1e-4 {
        // to the fourth order in x
        let x2 = x * x;
        let sinh_ratio = 0.5 * t * (1.0 + x2 / 6.0);
        let cosh = 1.0 + 0.5 * x2;
        let f = cosh + slope * sinh_ratio;
        let df = 0.5 * root * root * sinh_ratio + 0.5 * slope * cosh;
        return (f.ln(), df / f);
    }
    // with exp(x) taken out of the hyperbolic functions, as the real part of
    // the root is not negative, the rest doesn't wind around zero
    let decay: Complex64 = (x * -2.0).exp();
    let (cosh, sinh) = (0.5 * (1.0 + decay), 0.5 * (1.0 - decay));
    let f = cosh + slope * sinh / root;
    let df = 0.5 * (root * sinh + slope * cosh);
    (x + f.ln(), df / f)
}

/// The halves of an undiscounted option on `exp(X)` given
/// `characteristic(s) = E[exp(s X)]` (Kim and Wee's eq. 29): a call is worth
/// their sum, and a put the second less the first.
///
/// # Errors
/// Returns an error if `characteristic` does.
pub fn fourier_terms(
    strike: Real,
    characteristic: impl Fn(Complex64) -> Result<Complex64>,
) -> Result<(Real, Real)> {
    let log_strike = strike.ln();
    let forward = characteristic(Complex64::new(1.0, 0.0))?.re;
    let integral = DecayingFourierIntegral::new()?.integrate(|xi| {
        let i_xi = Complex64::new(0.0, xi);
        let spread = characteristic(1.0 + i_xi)? - strike * characteristic(i_xi)?;
        Ok(spread * (-i_xi * log_strike).exp() / i_xi)
    })?;
    Ok((0.5 * (forward - strike), integral / std::f64::consts::PI))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn riccati_step_solves_its_equation() {
        // F'' = root²/4 F, F(0) = 1, F'(0) = slope/2, by small steps of the
        // logarithm's derivative r' = root²/4 - r²
        let (root, slope) = (Complex64::new(1.3, -6.0), Complex64::new(0.4, 2.0));
        let steps = 200_000;
        let t = 5.0;
        let h = t / f64::from(steps);
        let (mut r, mut log_f) = (0.5 * slope, Complex64::new(0.0, 0.0));
        let q = root * root * 0.25;
        for _ in 0..steps {
            let middle = r + 0.5 * h * (q - r * r);
            r += h * (q - middle * middle);
            log_f += h * middle;
        }
        let (log, ratio) = riccati_step(root, slope, t);
        assert!((log - log_f).norm() < 1e-6, "{log} vs {log_f}");
        assert!((ratio - r).norm() < 1e-6, "{ratio} vs {r}");
        assert!(log.im.abs() > std::f64::consts::PI, "{log}");
    }

    #[test]
    fn riccati_step_is_continuous_at_a_zero_root() {
        let slope = Complex64::new(0.4, 2.0);
        let (below, above) = (
            riccati_step(Complex64::new(0.999_999e-4, 0.0), slope, 2.0),
            riccati_step(Complex64::new(1.000_001e-4, 0.0), slope, 2.0),
        );
        assert!((below.0 - above.0).norm() < 1e-11);
        assert!((below.1 - above.1).norm() < 1e-11);
    }
}
