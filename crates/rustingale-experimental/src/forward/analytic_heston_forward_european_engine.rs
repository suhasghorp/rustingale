//! Semi-analytic engine for forward-start European options on a Heston process
//! (`ql/experimental/forward/analytichestonforwardeuropeanengine.{hpp,cpp}`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::{Arc, RwLock};

use num_complex::Complex64;
use rustingale_core::{OptionType, QlError, Real, Result, StrikedPayoff, Time, ql_require};
use rustingale_instruments::{ForwardVanillaOption, OptionResults, PricingEngine};
use rustingale_math::integrals::{
    DecayingFourierIntegral, GaussLegendreIntegration, non_central_chi_squared_pdf,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::{AnalyticHestonPricer, HestonModel};
use rustingale_models::processes::HestonProcess;
use rustingale_time::ExerciseType;

/// Prices forward-start European options, struck at the moneyness times the
/// spot on the reset date, on a Heston process
/// (`QuantLib::AnalyticHestonForwardEuropeanEngine`; S. Kruse, "On the
/// Pricing of Forward Starting Options under Stochastic Volatility", 2003).
///
/// The price given the variance on the reset date is Heston's; it is
/// integrated over that variance's distribution, a scaled noncentral
/// chi-squared one. With the reset today this is the vanilla option.
///
/// # Differences from C++
///
/// - C++ integrates the variance from 0 to at least 2 on 128 points, and
///   gives NaN for a reset a day or two away, when the variance is all but
///   known. Here the range is around the distribution, and an error is
///   returned if it doesn't add up to one.
/// - C++ fails when `kappa <= rho sigma` (at times with NaN), which is
///   allowed here, and refuses any `sigma` up to 0.1.
/// - The Fourier integral runs until it has died out, instead of stopping at
///   100; the result `phiRightLimit` is not given, nor `nuRightLimit`.
#[derive(Debug, Clone)]
pub struct AnalyticHestonForwardEuropeanEngine {
    process: Arc<HestonProcess>,
}

impl AnalyticHestonForwardEuropeanEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<HestonProcess>) -> Self {
        Self { process }
    }

    /// The process from the reset date on, with a spot of one, at `variance`.
    fn restarted(&self, variance: Real) -> Result<AnalyticHestonPricer> {
        let p = self.process.as_ref();
        let process = HestonProcess::new(
            Arc::clone(p.risk_free_rate()),
            Arc::clone(p.dividend_yield()),
            Arc::clone(p.s0()),
            variance,
            p.kappa(),
            p.theta(),
            p.sigma(),
            p.rho(),
        );
        let model = HestonModel::new(Arc::new(process))?;
        Ok(AnalyticHestonPricer::new(Arc::new(RwLock::new(model))))
    }
}

impl PricingEngine<ForwardVanillaOption> for AnalyticHestonForwardEuropeanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &ForwardVanillaOption) -> Result<OptionResults> {
        let process = self.process.as_ref();
        let (risk_free, dividends) = (process.risk_free_rate(), process.dividend_yield());
        let expiry = option.exercise().last_date()?;
        if expiry < risk_free.reference_date() {
            return Ok(OptionResults::expired());
        }
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "not an European option"
        );
        ql_require!(
            matches!(option.payoff(), StrikedPayoff::PlainVanilla(_)),
            "non plain vanilla payoff given"
        );
        let reset_time = process.time(option.reset_date())?;
        let expiry_time = process.time(expiry)?;
        ql_require!(reset_time >= 0.0, "Reset Date cannot be in the past");
        let tenor = expiry_time - reset_time;
        ql_require!(tenor > 0.0, "the reset must be before expiry");
        let moneyness = option.moneyness();
        ql_require!(moneyness > 0.0, "moneyness must be positive");
        let spot = process.s0().value()?;

        let discount = risk_free.discount_time(expiry_time, false)?;
        let dividend_discount = dividends.discount_time(expiry_time, false)?;
        let expiry_ratio = discount / dividend_discount;
        let reset_ratio = risk_free.discount_time(reset_time, false)?
            / dividends.discount_time(reset_time, false)?;

        // the strike over the forward seen from the reset
        let log_strike = (moneyness * expiry_ratio / reset_ratio).ln();
        let probabilities = Probabilities {
            integral: DecayingFourierIntegral::new()?,
            log_strike,
            tenor,
        };
        let (p1, p2) = if reset_time > 0.0 {
            ResetVariance::new(process, reset_time)
                .expectation(|variance| probabilities.given(&self.restarted(variance)?))?
        } else {
            probabilities.given(&self.restarted(process.v0())?)?
        };

        let forward = spot / expiry_ratio;
        let strike = moneyness * spot / reset_ratio;
        let value = match option.option_type() {
            OptionType::Call => forward * p1 - strike * p2,
            OptionType::Put => strike * (1.0 - p2) - forward * (1.0 - p1),
        };
        Ok(OptionResults {
            additional_results: BTreeMap::from([
                ("dcf".to_owned(), discount),
                ("qf".to_owned(), dividend_discount),
                ("expiryRatio".to_owned(), expiry_ratio),
                ("resetRatio".to_owned(), reset_ratio),
                ("moneyness".to_owned(), moneyness),
                ("s0".to_owned(), spot),
                ("fwd".to_owned(), forward),
                ("resetTime".to_owned(), reset_time),
                ("expiryTime".to_owned(), expiry_time),
                ("P1Hat".to_owned(), p1),
                ("P2Hat".to_owned(), p2),
            ]),
            ..OptionResults::from_value(discount * value)
        })
    }
}

/// The probabilities of exercise from the reset on, under the measures of
/// the asset and of the bond (C++ `P12Integrand`).
struct Probabilities {
    integral: DecayingFourierIntegral,
    log_strike: Real,
    tenor: Time,
}

impl Probabilities {
    fn given(&self, heston: &AnalyticHestonPricer) -> Result<(Real, Real)> {
        let probability = |shift: Real| -> Result<Real> {
            let integral = self.integral.integrate(|phi| {
                let i_phi = Complex64::new(0.0, phi);
                let chf = heston.chf(Complex64::new(phi, shift), self.tenor)?;
                Ok((-i_phi * self.log_strike).exp() / i_phi * chf)
            })?;
            Ok(0.5 + integral / PI)
        };
        Ok((probability(-1.0)?, probability(0.0)?))
    }
}

/// The variance on the reset date under the asset's measure: a noncentral
/// chi-squared variable over `scale` (Kruse's eq. 18, C++ `propagator`).
struct ResetVariance {
    degrees: Real,
    non_centrality: Real,
    scale: Real,
}

impl ResetVariance {
    fn new(process: &HestonProcess, reset_time: Time) -> Self {
        let sigma2 = process.sigma() * process.sigma();
        let speed = process.kappa() - process.rho() * process.sigma();
        let decay = speed * reset_time;
        let time = if decay.abs() < 1e-12 {
            reset_time
        } else {
            -(-decay).exp_m1() / speed
        };
        let scale = 4.0 / (sigma2 * time);
        Self {
            degrees: 4.0 * process.kappa() * process.theta() / sigma2,
            non_centrality: scale * (-decay).exp() * process.v0(),
            scale,
        }
    }

    /// The expectations of both values of `f`.
    fn expectation(&self, f: impl Fn(Real) -> Result<(Real, Real)>) -> Result<(Real, Real)> {
        let mean = self.degrees + self.non_centrality;
        let deviation = (2.0 * (mean + self.non_centrality)).sqrt();
        let low = (mean - 12.0 * deviation).max(0.0);
        // the tail is exponential when there are few degrees of freedom
        let high = mean + 12.0 * deviation + 60.0;
        // near zero the density goes as x^(degrees/2 - 1): a power of x makes
        // it smooth
        let power = if low > 0.0 {
            1.0
        } else {
            (4.0 / self.degrees).max(1.0)
        };
        // the panels meet at the mean and, towards zero, well below it
        let ends = [low, low + 0.02 * (mean - low), mean, high].map(|x| x.powf(1.0 / power));

        let quadrature = GaussLegendreIntegration::new(64)?;
        let (mut mass, mut first, mut second) = (0.0, 0.0, 0.0);
        for panel in ends.windows(2) {
            let (a, half) = (panel[0], 0.5 * (panel[1] - panel[0]));
            for (&node, &w) in quadrature.x().iter().zip(quadrature.weights().iter()) {
                let u = a + half * (node + 1.0);
                let x = u.powf(power);
                let density = non_central_chi_squared_pdf(self.degrees, self.non_centrality, x);
                let weight = half * w * density * power * x / u;
                // not worth a price
                if weight < 1e-18 {
                    continue;
                }
                let (value1, value2) = f(x / self.scale)?;
                mass += weight;
                first += weight * value1;
                second += weight * value2;
            }
        }
        if (mass - 1.0).abs() < 1e-6 {
            Ok((first, second))
        } else {
            Err(QlError::InvalidOperation(format!(
                "the distribution of the variance on the reset date adds up to {mass}"
            )))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reset_variance_has_its_moments() {
        for (degrees, non_centrality) in [
            (0.08, 0.3),
            (0.5, 5.0),
            (2.0, 0.01),
            (4.0, 340.0),
            (2.6, 2e5),
            (400.0, 30.0),
        ] {
            let variance = ResetVariance {
                degrees,
                non_centrality,
                scale: 1.0,
            };
            let (mass, _) = variance.expectation(|_| Ok((1.0, 0.0))).unwrap();
            assert!((mass - 1.0).abs() < 1e-8, "{degrees}: {mass}");
            let (mean, square) = variance.expectation(|x| Ok((x, x * x))).unwrap();
            let expected = degrees + non_centrality;
            let expected_square = expected * expected + 2.0 * (expected + non_centrality);
            assert!((mean / expected - 1.0).abs() < 1e-8, "{degrees}: {mean}");
            assert!(
                (square / expected_square - 1.0).abs() < 1e-8,
                "{degrees}: {square}"
            );
        }
    }
}
