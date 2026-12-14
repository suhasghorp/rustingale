//! Fast-Fourier-transform engines for European options
//! (`ql/experimental/variancegamma/fftengine.{hpp,cpp}`, `fftvanillaengine`
//! and `fftvariancegammaengine`).

use std::collections::BTreeMap;
use std::f64::consts::PI;
use std::sync::Arc;

use num_complex::Complex64;
use rustingale_core::{
    DiscountFactor, OptionType, Payoff, Real, Result, Size, StrikedPayoff, Time, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::FastFourierTransform;
use rustingale_math::interpolations::LinearInterpolation;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, ExerciseType};

use super::VarianceGammaProcess;

/// Carr and Madan's damping of the call price.
const ALPHA: Real = 1.25;
/// The grid reaches at least this far from the spot, in log-strike. The
/// periodicity of the transform adds an error of about `exp(-ALPHA * 16)`,
/// 2e-9, times the spot.
const MIN_HALF_WIDTH: Real = 16.0;
/// ... and this far beyond the strikes.
const STRIKE_MARGIN: Real = 8.0;
const MAX_ORDER: Size = 24;
const DEFAULT_LOG_STRIKE_SPACING: Real = 0.001;

/// What the transform needs to know of one expiry.
struct Expiry<F> {
    discount: DiscountFactor,
    dividend_discount: DiscountFactor,
    /// Characteristic function of the log-return, without the growth due to
    /// the curves.
    characteristic: F,
}

/// The common part of the engines: Carr and Madan's method.
struct FftPricer<'a> {
    spot: Real,
    risk_free: &'a dyn YieldTermStructure,
    dividend: &'a dyn YieldTermStructure,
    spacing: Real,
}

impl FftPricer<'_> {
    /// Prices `options` in their order, with one transform for each expiry.
    fn price<F, G>(
        &self,
        options: &[VanillaOption],
        characteristic: G,
    ) -> Result<Vec<OptionResults>>
    where
        F: Fn(Complex64) -> Complex64,
        G: Fn(Date, Time) -> Result<F>,
    {
        ql_require!(self.spot > 0.0, "negative or null underlying given");
        let reference = self.risk_free.reference_date();
        let mut results = vec![OptionResults::expired(); options.len()];
        let mut by_expiry: BTreeMap<Date, Vec<Size>> = BTreeMap::new();
        for (i, option) in options.iter().enumerate() {
            ql_require!(
                option.exercise().exercise_type() == ExerciseType::European,
                "not an European Option"
            );
            ql_require!(
                matches!(option.payoff(), StrikedPayoff::PlainVanilla(_)),
                "non-plain payoff given"
            );
            ql_require!(
                option.strike() > 0.0,
                "strike ({}) must be positive",
                option.strike()
            );
            by_expiry
                .entry(option.exercise().last_date()?)
                .or_default()
                .push(i);
        }
        for (date, indexes) in by_expiry.range(reference..) {
            let t = self.risk_free.day_counter().year_fraction(reference, *date);
            if t <= 0.0 {
                for &i in indexes {
                    results[i] = OptionResults::from_value(options[i].payoff().value(self.spot));
                }
                continue;
            }
            let expiry = Expiry {
                discount: self.risk_free.discount(*date, false)?,
                dividend_discount: self.dividend.discount(*date, false)?,
                characteristic: characteristic(*date, t)?,
            };
            let reach = indexes
                .iter()
                .map(|&i| (options[i].strike() / self.spot).ln().abs())
                .fold(0.0, Real::max);
            let calls = self.call_prices(&expiry, reach)?;
            for &i in indexes {
                let strike = options[i].strike();
                let call = calls.value(strike)?;
                results[i] = OptionResults::from_value(match options[i].option_type() {
                    OptionType::Call => call,
                    OptionType::Put => {
                        call - self.spot * expiry.dividend_discount + strike * expiry.discount
                    }
                });
            }
        }
        Ok(results)
    }

    /// Call prices as a function of the strike, up to `reach` from the spot
    /// in log-strike.
    fn call_prices<F>(&self, expiry: &Expiry<F>, reach: Real) -> Result<LinearInterpolation>
    where
        F: Fn(Complex64) -> Complex64,
    {
        let half_width = MIN_HALF_WIDTH.max(reach + STRIKE_MARGIN);
        let order = (2.0 * half_width / self.spacing).log2().ceil().max(1.0) as Size;
        ql_require!(
            order <= MAX_ORDER,
            "log-strike spacing ({}) too small",
            self.spacing
        );
        let n = 1_usize << order;
        // Carr and Madan's equations 20 and 23
        let b = n as Real * self.spacing / 2.0;
        let eta = 2.0 * PI / (self.spacing * n as Real);
        let carry = (expiry.dividend_discount / expiry.discount).ln();

        let input: Vec<Complex64> = (0..n)
            .map(|j| {
                let v = eta * j as Real;
                // Simpson's rule
                let weight = match j {
                    0 => 1.0,
                    _ if j % 2 == 1 => 4.0,
                    _ => 2.0,
                } * eta
                    / 3.0;
                let u = Complex64::new(v, -(ALPHA + 1.0));
                let phi = (Complex64::i() * u * carry).exp() * (expiry.characteristic)(u);
                let denominator =
                    Complex64::new(ALPHA * ALPHA + ALPHA - v * v, (2.0 * ALPHA + 1.0) * v);
                Complex64::from_polar(weight * expiry.discount, b * v) * phi / denominator
            })
            .collect();
        let transform = FastFourierTransform::new(order)?.transform_vec(&input)?;

        let (strikes, prices) = transform
            .iter()
            .enumerate()
            .map(|(i, y)| {
                let k = self.spacing * i as Real - b;
                (
                    self.spot * k.exp(),
                    self.spot * (-ALPHA * k).exp() / PI * y.re,
                )
            })
            .unzip();
        LinearInterpolation::new(strikes, prices)
    }
}

fn check_spacing(spacing: Real) -> Result<()> {
    ql_require!(
        spacing > 0.0 && spacing <= 1.0,
        "log-strike spacing ({spacing}) must be positive and not above 1"
    );
    Ok(())
}

fn single(results: Vec<OptionResults>) -> Result<OptionResults> {
    let mut results = results;
    results
        .pop()
        .ok_or_else(|| rustingale_core::QlError::InvalidOperation("no result".to_owned()))
}

/// Prices European options under Black-Scholes with the fast Fourier
/// transform (`QuantLib::FFTVanillaEngine`), after Carr and Madan (1998).
///
/// One transform gives the prices of all the strikes of an expiry:
/// [`Self::calculate_all`] prices many options at little more than the cost
/// of one, and replaces C++'s `precalculate`, which stores the prices in the
/// engine. Only the value is provided.
///
/// Deviations from C++, for both transform engines:
/// - The grid of strikes is centred on the spot and at least 16 wide on each
///   side, in logs. C++ centres it on a strike of 1 with a width that
///   depends on the largest strike, which gives wrong prices if that is
///   small: 0.178 instead of 0.259 for a spot of 5, 0.88 instead of 0.052
///   for a spot of 1.
/// - Only plain-vanilla payoffs are accepted; C++ prices any other one, for
///   example a digital, as a vanilla option of the same strike.
/// - An option expiring on the reference date is worth its payoff.
///
/// C++ also requires a `BlackConstantVol`, whose day counter it ignores. Here
/// the volatility may depend on time, and its own variance to the expiry is
/// used.
#[derive(Debug, Clone)]
pub struct FftVanillaEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    log_strike_spacing: Real,
}

impl FftVanillaEngine {
    /// Engine for `process`, with C++'s default spacing of 0.001 between the
    /// log-strikes.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            log_strike_spacing: DEFAULT_LOG_STRIKE_SPACING,
        }
    }

    /// Sets the spacing of the log-strikes, between which prices are
    /// interpolated linearly.
    ///
    /// # Errors
    /// Returns an error if `spacing` is not in (0, 1].
    pub fn with_log_strike_spacing(mut self, spacing: Real) -> Result<Self> {
        check_spacing(spacing)?;
        self.log_strike_spacing = spacing;
        Ok(self)
    }

    /// Prices `options`, in their order.
    ///
    /// # Errors
    /// Returns an error if the volatility may depend on the strike (see
    /// [`GeneralizedBlackScholesProcess::strike_independent`]), if an option
    /// is not European and plain-vanilla with a positive strike, or if the
    /// market data cannot be evaluated.
    pub fn calculate_all(&self, options: &[VanillaOption]) -> Result<Vec<OptionResults>> {
        let process = &self.process;
        ql_require!(
            process.is_strike_independent(),
            "volatility independent of the strike required"
        );
        let spot = process.state_variable().value()?;
        FftPricer {
            spot,
            risk_free: process.risk_free_rate().as_ref(),
            dividend: process.dividend_yield().as_ref(),
            spacing: self.log_strike_spacing,
        }
        .price(options, |date, _| {
            let variance = process
                .black_volatility()
                .black_variance(date, spot, false)?;
            Ok(move |u: Complex64| (-0.5 * variance * u * (u + Complex64::i())).exp())
        })
    }
}

impl PricingEngine<VanillaOption> for FftVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        single(self.calculate_all(std::slice::from_ref(option))?)
    }
}

/// Prices European options under a [`VarianceGammaProcess`] with the fast
/// Fourier transform (`QuantLib::FFTVarianceGammaEngine`).
///
/// See [`FftVanillaEngine`] for the method and the deviations from C++.
#[derive(Debug, Clone)]
pub struct FftVarianceGammaEngine {
    process: Arc<VarianceGammaProcess>,
    log_strike_spacing: Real,
}

impl FftVarianceGammaEngine {
    /// Engine for `process`, with C++'s default spacing of 0.001 between the
    /// log-strikes.
    pub const fn new(process: Arc<VarianceGammaProcess>) -> Self {
        Self {
            process,
            log_strike_spacing: DEFAULT_LOG_STRIKE_SPACING,
        }
    }

    /// Sets the spacing of the log-strikes, between which prices are
    /// interpolated linearly.
    ///
    /// # Errors
    /// Returns an error if `spacing` is not in (0, 1].
    pub fn with_log_strike_spacing(mut self, spacing: Real) -> Result<Self> {
        check_spacing(spacing)?;
        self.log_strike_spacing = spacing;
        Ok(self)
    }

    /// Prices `options`, in their order.
    ///
    /// # Errors
    /// Returns an error if the moment of order 2.25 of the underlying, which
    /// the method needs, is infinite (C++ does not check), if an option is
    /// not European and plain-vanilla with a positive strike, or if the
    /// market data cannot be evaluated.
    pub fn calculate_all(&self, options: &[VanillaOption]) -> Result<Vec<OptionResults>> {
        let process = &self.process;
        ql_require!(
            process.moment_base(ALPHA + 1.0) > 0.0,
            "the moment of order {} of the underlying is infinite",
            ALPHA + 1.0
        );
        let (sigma, nu, theta) = (process.sigma(), process.nu(), process.theta());
        let omega = process.martingale_drift();
        FftPricer {
            spot: process.s0().value()?,
            risk_free: process.risk_free_rate().as_ref(),
            dividend: process.dividend_yield().as_ref(),
            spacing: self.log_strike_spacing,
        }
        .price(options, |_, t| {
            Ok(move |u: Complex64| {
                let iu = Complex64::i() * u;
                let base = 1.0 - iu * theta * nu + 0.5 * sigma * sigma * nu * u * u;
                (iu * omega * t - base.ln() * (t / nu)).exp()
            })
        })
    }
}

impl PricingEngine<VanillaOption> for FftVarianceGammaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        single(self.calculate_all(std::slice::from_ref(option))?)
    }
}
