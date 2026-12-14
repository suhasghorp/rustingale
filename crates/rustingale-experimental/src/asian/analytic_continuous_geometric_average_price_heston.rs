//! Analytic engine for continuous geometric average-price Asian options on a
//! Heston process (`ql/experimental/asian/analytic_cont_geom_av_price_heston.{hpp,cpp}`).

use std::collections::BTreeMap;
use std::sync::Arc;

use num_complex::Complex64;
use rustingale_core::{
    OptionType, Payoff, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, Time, ql_require,
};
use rustingale_engines::asian::fourier_terms;
use rustingale_instruments::{
    AverageType, ContinuousAveragingAsianOption, OptionResults, PricingEngine,
};
use rustingale_math::integrals::GaussLegendreIntegration;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::processes::HestonProcess;
use rustingale_time::ExerciseType;

/// Prices European options on the geometric average of a Heston process from
/// today to expiry
/// (`QuantLib::AnalyticContinuousGeometricAveragePriceAsianHestonEngine`; B.
/// Kim and I. S. Wee, "Pricing of geometric Asian options under Heston's
/// stochastic volatility model", *Quantitative Finance* 14:10, 1795-1809,
/// 2014).
///
/// Rates and dividends may depend on time. Seasoned options are an error.
/// The evaluation date is the risk-free curve's reference date.
///
/// # Differences from C++
///
/// The paper sums a power series in time for a function `F` and its
/// derivative, and C++ stops it at 50 terms (`summationCutoff`). `F` solves a
/// linear differential equation, so here the series is restarted along the
/// way, to full accuracy. The logarithm of `F` is then followed
/// continuously, where C++ takes its principal value: from about 10 years
/// C++'s prices are off, 18.25 for an option worth 17.43. As in
/// [`AnalyticDiscreteGeometricAveragePriceAsianHestonEngine`](rustingale_engines::AnalyticDiscreteGeometricAveragePriceAsianHestonEngine),
/// the Fourier integral runs until it has died out instead of stopping at 100
/// (`xiRightLimit`). Only the results `dcf`, `qf`, `s0`, `strike`,
/// `expiryTime`, `term1` and `term2` are given besides the value.
#[derive(Debug, Clone)]
pub struct AnalyticContinuousGeometricAveragePriceAsianHestonEngine {
    process: Arc<HestonProcess>,
}

impl AnalyticContinuousGeometricAveragePriceAsianHestonEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<HestonProcess>) -> Self {
        Self { process }
    }
}

impl PricingEngine<ContinuousAveragingAsianOption>
    for AnalyticContinuousGeometricAveragePriceAsianHestonEngine
{
    type Results = OptionResults;

    fn calculate(&self, option: &ContinuousAveragingAsianOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let (risk_free, dividends) = (process.risk_free_rate(), process.dividend_yield());
        let exercise_date = option.exercise().last_date()?;
        if exercise_date < risk_free.reference_date() {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            option.average_type() == AverageType::Geometric,
            "not a geometric average option"
        );
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European Option"
        );
        ql_require!(
            option.start_date().is_none(),
            "seasoned options are not handled"
        );
        let StrikedPayoff::PlainVanilla(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();
        let spot = process.s0().value()?;
        ql_require!(spot > 0.0, "negative or null underlying");
        let maturity = process.time(exercise_date)?;
        if maturity <= 0.0 {
            return Ok(OptionResults::from_value(payoff.value(spot)));
        }
        ql_require!(strike > 0.0, "strike must be positive");

        // the mean of the forward's logarithm over the option's life
        let growth = |t: Time| -> Result<Real> {
            Ok((dividends.discount_time(t, false)? / risk_free.discount_time(t, false)?).ln())
        };
        let quadrature = GaussLegendreIntegration::new(128)?;
        let mut mean_growth = 0.0;
        for (&x, &w) in quadrature.x().iter().zip(quadrature.weights().iter()) {
            mean_growth += 0.5 * w * growth(0.5 * maturity * (x + 1.0))?;
        }
        let log_average = LogAverage {
            process,
            maturity,
            mean: spot.ln() + mean_growth,
        };
        let (forward_part, integral) =
            fourier_terms(strike, |s| Ok(log_average.characteristic(s)))?;
        let undiscounted = match payoff.option_type() {
            OptionType::Call => integral + forward_part,
            OptionType::Put => integral - forward_part,
        };
        let discount = risk_free.discount_time(maturity, false)?;
        Ok(OptionResults {
            additional_results: BTreeMap::from([
                ("dcf".to_owned(), discount),
                ("qf".to_owned(), dividends.discount_time(maturity, false)?),
                ("s0".to_owned(), spot),
                ("strike".to_owned(), strike),
                ("expiryTime".to_owned(), maturity),
                ("term1".to_owned(), forward_part),
                ("term2".to_owned(), integral),
            ]),
            ..OptionResults::from_value(discount * undiscounted)
        })
    }
}

/// The logarithm of the average to `maturity`.
struct LogAverage<'a> {
    process: &'a HestonProcess,
    maturity: Time,
    /// The mean, but for the variance's share.
    mean: Real,
}

impl LogAverage<'_> {
    /// `E[exp(s X)]` (C++ `Phi`, eq. 25, at `w = 0`).
    fn characteristic(&self, s: Complex64) -> Complex64 {
        let (v0, rho) = (self.process.v0(), self.process.rho());
        let (kappa, theta) = (self.process.kappa(), self.process.theta());
        let (sigma, t) = (self.process.sigma(), self.maturity);
        let sigma2 = sigma * sigma;

        // eq. 13; F'' = p(t) F with p of the second degree, from the
        // recursion of eq. 21
        let z1 = s * s * ((1.0 - rho * rho) / (2.0 * t * t));
        let z2 = s * ((2.0 * rho * kappa - sigma) / (2.0 * sigma * t));
        let z3 = s * (rho / (sigma * t)) - 0.5 * kappa * kappa / sigma2;
        let p = [z3, z2, z1].map(|z| z * (-0.5 * sigma2));
        let (log_f, ratio) = log_and_ratio(p, 0.5 * kappa, t);

        let drift = s * (self.mean - rho / sigma * (v0 + 0.5 * kappa * theta * t));
        let variance = (kappa * v0 + kappa * kappa * theta * t) / sigma2;
        (drift + variance - (ratio * v0 + log_f * (kappa * theta)) * (2.0 / sigma2)).exp()
    }
}

/// For the solution of `F'' = (p[0] + p[1] t + p[2] t²) F` with `F(0) = 1` and
/// `F'(0) = slope`, the logarithm of `F(t)`, continuous from 0, and
/// `F'(t) / F(t)`.
fn log_and_ratio(p: [Complex64; 3], slope: Real, t: Time) -> (Complex64, Complex64) {
    const MAX_TERMS: i32 = 60;
    let size = p[0].norm() + p[1].norm() * t + p[2].norm() * t * t;
    // short enough for the series to converge fast, and for F not to turn
    // by more than half a circle
    let steps = (2.0 * t * size.sqrt().max(slope.abs())).ceil().max(1.0);
    let h = t / steps;
    let mut log_f = Complex64::new(0.0, 0.0);
    let mut ratio = Complex64::new(slope, 0.0);
    let mut start = 0.0;
    for _ in 0..steps as usize {
        // p around the start of the step, in units of the step
        let h2 = h * h;
        let q0 = (p[0] + p[1] * start + p[2] * (start * start)) * h2;
        let q1 = (p[1] + p[2] * (2.0 * start)) * (h2 * h);
        let q2 = p[2] * (h2 * h2);
        // the last four terms of the series, the latest first
        let zero = Complex64::new(0.0, 0.0);
        let mut terms = [ratio * h, Complex64::new(1.0, 0.0), zero, zero];
        let mut f = terms[0] + terms[1];
        let mut df = terms[0];
        for n in 2..MAX_TERMS {
            let n = Real::from(n);
            let term = (q0 * terms[1] + q1 * terms[2] + q2 * terms[3]) / (n * (n - 1.0));
            f += term;
            df += term * n;
            terms = [term, terms[0], terms[1], terms[2]];
            let last = terms[0].norm().max(terms[1].norm()).max(terms[2].norm());
            if last * n < 1e-17 * f.norm() {
                break;
            }
        }
        log_f += f.ln();
        ratio = df / (f * h);
        start += h;
    }
    (log_f, ratio)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn solves_its_equation() {
        // with a constant coefficient F is a hyperbolic cosine and sine
        let root = Complex64::new(0.7, 3.0);
        let zero = Complex64::new(0.0, 0.0);
        let (log_f, ratio) = log_and_ratio([root * root, zero, zero], 0.3, 4.0);
        let x = root * 4.0;
        let f = x.cosh() + 0.3 * x.sinh() / root;
        let df = root * x.sinh() + 0.3 * x.cosh();
        assert!((log_f.exp() / f - 1.0).norm() < 1e-12);
        assert!((ratio - df / f).norm() < 1e-12);
        // 3 * 4 radians, not the principal value
        assert!((log_f.im - 12.0).abs() < 1.0, "{log_f}");

        // exp(a t + b t²/2) solves F'' = (a² + b + 2 a b t + b² t²) F
        let (a, b) = (0.4, Complex64::new(0.3, 2.0));
        let p = [a * a + b, 2.0 * a * b, b * b];
        let (log_f, ratio) = log_and_ratio(p, a, 3.0);
        assert!((log_f - (a * 3.0 + b * 4.5)).norm() < 1e-11, "{log_f}");
        assert!((ratio - (a + b * 3.0)).norm() < 1e-11, "{ratio}");
    }
}
