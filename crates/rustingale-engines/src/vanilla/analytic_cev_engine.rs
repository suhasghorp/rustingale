//! Analytic engine for European options under the CEV model
//! (`ql/pricingengines/vanilla/analyticcevengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    OptionType, Payoff, Real, Result, StrikedPayoff, StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::NonCentralCumulativeChiSquareDistribution;
use rustingale_math::functions::incomplete_gamma::incomplete_gamma_function_default;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::ExerciseType;

use super::expired_results;

/// Undiscounted CEV option prices for the forward `df = alpha f^beta dW`,
/// absorbed at zero (`QuantLib::CEVCalculator`; Schroder, 1989).
///
/// The prices are non-central chi-squared probabilities, with the
/// incomplete gamma function for the mass absorbed at zero when
/// `delta = (1 - 2 beta) / (1 - beta)` is at least 2. C++ uses Boost's
/// non-central chi-squared distribution; here QuantLib's own (Ding's
/// series); the prices agree to about 1e-13.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CevCalculator {
    f0: Real,
    alpha: Real,
    beta: Real,
    delta: Real,
    x0: Real,
}

impl CevCalculator {
    /// Calculator for `f0`, `alpha`, `beta`.
    ///
    /// # Errors
    /// Returns an error if `beta` is one (C++ divides by zero).
    pub fn new(f0: Real, alpha: Real, beta: Real) -> Result<Self> {
        ql_require!((beta - 1.0).abs() > 0.0, "beta can not be one");
        let mut calculator = Self {
            f0,
            alpha,
            beta,
            delta: (1.0 - 2.0 * beta) / (1.0 - beta),
            x0: 0.0,
        };
        calculator.x0 = calculator.x(f0);
        Ok(calculator)
    }

    /// The transformed variable `f^(2 (1 - beta)) / (alpha (1 - beta))^2`.
    fn x(&self, f: Real) -> Real {
        let scale = self.alpha * (1.0 - self.beta);
        f.powf(2.0 * (1.0 - self.beta)) / (scale * scale)
    }

    /// The undiscounted price of an option of `option_type` struck at
    /// `strike` expiring in `t`.
    ///
    /// # Errors
    /// Returns an error if a chi-squared or gamma probability cannot be
    /// computed.
    pub fn value(&self, option_type: OptionType, strike: Real, t: Time) -> Result<Real> {
        let cdf = |df: Real, ncp: Real, x: Real| -> Result<Real> {
            NonCentralCumulativeChiSquareDistribution::new(df, ncp)?.try_value(x)
        };
        let (f0, x0, delta) = (self.f0, self.x0, self.delta);
        let k_tilde = self.x(strike);
        Ok(match (option_type, delta < 2.0) {
            (OptionType::Call, true) => {
                f0 * (1.0 - cdf(4.0 - delta, x0 / t, k_tilde / t)?)
                    - strike * cdf(2.0 - delta, k_tilde / t, x0 / t)?
            }
            (OptionType::Call, false) => {
                let g = incomplete_gamma_function_default(0.5 * delta - 1.0, x0 / (2.0 * t))?;
                f0 * (g - cdf(delta - 2.0, k_tilde / t, x0 / t)?)
                    - strike * cdf(delta, x0 / t, k_tilde / t)?
            }
            (OptionType::Put, true) => {
                -f0 * cdf(4.0 - delta, x0 / t, k_tilde / t)?
                    + strike * (1.0 - cdf(2.0 - delta, k_tilde / t, x0 / t)?)
            }
            (OptionType::Put, false) => {
                -f0 * cdf(delta - 2.0, k_tilde / t, x0 / t)?
                    + strike * (1.0 - cdf(delta, x0 / t, k_tilde / t)?)
            }
        })
    }
}

/// Prices European options on a CEV forward in closed form, discounted on
/// a curve (`QuantLib::AnalyticCEVEngine`).
///
/// Only the value is given. Deviations: C++ accepts any striked payoff and
/// prices it as a plain vanilla one; here other payoffs are an error. An
/// option whose exercise date is before the curve's reference date is
/// expired and worth nothing; one expiring on it is worth its intrinsic
/// value (C++ counts it as expired, and the formula is undefined there).
#[derive(Clone)]
pub struct AnalyticCevEngine {
    calculator: CevCalculator,
    discount_curve: Arc<dyn YieldTermStructure>,
}

impl std::fmt::Debug for AnalyticCevEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("AnalyticCevEngine")
            .field("calculator", &self.calculator)
            .finish_non_exhaustive()
    }
}

impl AnalyticCevEngine {
    /// Engine for `f0`, `alpha`, `beta`, discounting on `discount_curve`.
    ///
    /// # Errors
    /// Returns an error if `beta` is one.
    pub fn new(
        f0: Real,
        alpha: Real,
        beta: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        Ok(Self {
            calculator: CevCalculator::new(f0, alpha, beta)?,
            discount_curve,
        })
    }
}

impl PricingEngine<VanillaOption> for AnalyticCevEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::European,
            "not an European option"
        );
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(rustingale_core::QlError::InvalidArgument(
                "non-plain payoff given".to_owned(),
            ));
        };
        let curve = &self.discount_curve;
        let exercise_date = exercise.last_date()?;
        if exercise_date < curve.reference_date() {
            return Ok(expired_results());
        }
        let t = curve
            .day_counter()
            .year_fraction(curve.reference_date(), exercise_date);
        if t <= 0.0 {
            return Ok(OptionResults::from_value(payoff.value(self.calculator.f0)));
        }
        let value = self
            .calculator
            .value(payoff.option_type(), payoff.strike(), t)?
            * curve.discount(exercise_date, false)?;
        Ok(OptionResults::from_value(value))
    }
}
