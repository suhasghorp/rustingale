//! Analytic engine for European single-barrier options
//! (`ql/pricingengines/barrier/analyticbarrierengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, QlError, Real, Result, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{BarrierOption, BarrierType, OptionResults, PricingEngine};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, ExerciseType, Frequency};

use crate::vanilla::expired_results;

/// Prices European barrier options with a plain-vanilla payoff in closed form
/// (`QuantLib::AnalyticBarrierEngine`; Haug, *Option Pricing Formulas*,
/// sections 2.10.1–2.10.2).
///
/// The rebate of a knock-out is paid when the barrier is hit; that of a
/// knock-in at expiry if the barrier was never hit. Only the value is given.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticBarrierEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticBarrierEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    /// The process.
    pub const fn process(&self) -> &Arc<GeneralizedBlackScholesProcess> {
        &self.process
    }
}

/// The market seen from the option: the terms of C++'s helper functions.
struct Formulas {
    spot: Real,
    strike: Real,
    barrier: Real,
    rebate: Real,
    std_dev: Real,
    volatility: Real,
    risk_free_rate: Real,
    risk_free_discount: Real,
    dividend_discount: Real,
    mu: Real,
    f: CumulativeNormalDistribution,
}

/// `p * n`, zero when `n` is: `p` may overflow where `n` underflows, and the
/// limit of the product is zero.
pub(super) fn times(p: Real, n: Real) -> Real {
    if n == 0.0 { 0.0 } else { p * n }
}

fn zero_rate(curve: &dyn YieldTermStructure, maturity: Date) -> Result<Real> {
    Ok(curve
        .zero_rate(
            maturity,
            curve.day_counter(),
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate())
}

impl Formulas {
    fn mu_sigma(&self) -> Real {
        (1.0 + self.mu) * self.std_dev
    }

    /// `φ (S D_q N(φ x) - K D_r N(φ (x - σ√T)))`: Haug's A and B.
    fn forward_terms(&self, phi: Real, x: Real) -> Real {
        let n1 = self.f.value(phi * x);
        let n2 = self.f.value(phi * (x - self.std_dev));
        phi * (self.spot * self.dividend_discount * n1 - self.strike * self.risk_free_discount * n2)
    }

    fn a(&self, phi: Real) -> Real {
        let x1 = (self.spot / self.strike).ln() / self.std_dev + self.mu_sigma();
        self.forward_terms(phi, x1)
    }

    fn b(&self, phi: Real) -> Real {
        let x2 = (self.spot / self.barrier).ln() / self.std_dev + self.mu_sigma();
        self.forward_terms(phi, x2)
    }

    /// `φ (S D_q (H/S)^(2μ+2) N(η y) - K D_r (H/S)^(2μ) N(η (y - σ√T)))`:
    /// Haug's C and D, the reflected terms.
    fn reflected_terms(&self, eta: Real, phi: Real, y: Real) -> Real {
        let hs = self.barrier / self.spot;
        let pow0 = hs.powf(2.0 * self.mu);
        let pow1 = pow0 * hs * hs;
        let n1 = self.f.value(eta * y);
        let n2 = self.f.value(eta * (y - self.std_dev));
        phi * (self.spot * self.dividend_discount * times(pow1, n1)
            - self.strike * self.risk_free_discount * times(pow0, n2))
    }

    fn c(&self, eta: Real, phi: Real) -> Real {
        let hs = self.barrier / self.spot;
        let y1 = (self.barrier * hs / self.strike).ln() / self.std_dev + self.mu_sigma();
        self.reflected_terms(eta, phi, y1)
    }

    fn d(&self, eta: Real, phi: Real) -> Real {
        let y2 = (self.barrier / self.spot).ln() / self.std_dev + self.mu_sigma();
        self.reflected_terms(eta, phi, y2)
    }

    /// The knock-in rebate, paid at expiry.
    fn e(&self, eta: Real) -> Real {
        if self.rebate <= 0.0 {
            return 0.0;
        }
        let pow0 = (self.barrier / self.spot).powf(2.0 * self.mu);
        let x2 = (self.spot / self.barrier).ln() / self.std_dev + self.mu_sigma();
        let y2 = (self.barrier / self.spot).ln() / self.std_dev + self.mu_sigma();
        let n1 = self.f.value(eta * (x2 - self.std_dev));
        let n2 = self.f.value(eta * (y2 - self.std_dev));
        self.rebate * self.risk_free_discount * (n1 - times(pow0, n2))
    }

    /// The knock-out rebate, paid at the hit.
    fn f(&self, eta: Real) -> Real {
        if self.rebate <= 0.0 {
            return 0.0;
        }
        let m = self.mu;
        let vol = self.volatility;
        let lambda = (m * m + 2.0 * self.risk_free_rate / (vol * vol)).sqrt();
        let hs = self.barrier / self.spot;
        let pow_plus = hs.powf(m + lambda);
        let pow_minus = hs.powf(m - lambda);
        let sigma_sqrt_t = self.std_dev;
        let z = (self.barrier / self.spot).ln() / sigma_sqrt_t + lambda * sigma_sqrt_t;
        let n1 = self.f.value(eta * z);
        let n2 = self.f.value(eta * (z - 2.0 * lambda * sigma_sqrt_t));
        self.rebate * (times(pow_plus, n1) + times(pow_minus, n2))
    }

    fn value(&self, option_type: OptionType, barrier_type: BarrierType) -> Real {
        let above = self.strike >= self.barrier;
        match (option_type, barrier_type) {
            (OptionType::Call, BarrierType::DownIn) if above => self.c(1.0, 1.0) + self.e(1.0),
            (OptionType::Call, BarrierType::DownIn) => {
                self.a(1.0) - self.b(1.0) + self.d(1.0, 1.0) + self.e(1.0)
            }
            (OptionType::Call, BarrierType::UpIn) if above => self.a(1.0) + self.e(-1.0),
            (OptionType::Call, BarrierType::UpIn) => {
                self.b(1.0) - self.c(-1.0, 1.0) + self.d(-1.0, 1.0) + self.e(-1.0)
            }
            (OptionType::Call, BarrierType::DownOut) if above => {
                self.a(1.0) - self.c(1.0, 1.0) + self.f(1.0)
            }
            (OptionType::Call, BarrierType::DownOut) => {
                self.b(1.0) - self.d(1.0, 1.0) + self.f(1.0)
            }
            (OptionType::Call, BarrierType::UpOut) if above => self.f(-1.0),
            (OptionType::Call, BarrierType::UpOut) => {
                self.a(1.0) - self.b(1.0) + self.c(-1.0, 1.0) - self.d(-1.0, 1.0) + self.f(-1.0)
            }
            (OptionType::Put, BarrierType::DownIn) if above => {
                self.b(-1.0) - self.c(1.0, -1.0) + self.d(1.0, -1.0) + self.e(1.0)
            }
            (OptionType::Put, BarrierType::DownIn) => self.a(-1.0) + self.e(1.0),
            (OptionType::Put, BarrierType::UpIn) if above => {
                self.a(-1.0) - self.b(-1.0) + self.d(-1.0, -1.0) + self.e(-1.0)
            }
            (OptionType::Put, BarrierType::UpIn) => self.c(-1.0, -1.0) + self.e(-1.0),
            (OptionType::Put, BarrierType::DownOut) if above => {
                self.a(-1.0) - self.b(-1.0) + self.c(1.0, -1.0) - self.d(1.0, -1.0) + self.f(1.0)
            }
            (OptionType::Put, BarrierType::DownOut) => self.f(1.0),
            (OptionType::Put, BarrierType::UpOut) if above => {
                self.b(-1.0) - self.d(-1.0, -1.0) + self.f(-1.0)
            }
            (OptionType::Put, BarrierType::UpOut) => {
                self.a(-1.0) - self.c(-1.0, -1.0) + self.f(-1.0)
            }
        }
    }
}

impl PricingEngine<BarrierOption> for AnalyticBarrierEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let risk_free = process.risk_free_rate();
        let maturity = option.exercise().last_date()?;
        if maturity < risk_free.reference_date() {
            return Ok(expired_results());
        }
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let strike = payoff.strike();
        ql_require!(strike > 0.0, "strike must be positive");
        ql_require!(
            option.exercise().exercise_type() == ExerciseType::European,
            "only european style option are supported"
        );
        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");

        let black_vol = process.black_volatility();
        let dividend_yield = process.dividend_yield();
        let volatility = black_vol.black_vol(maturity, strike, false)?;
        let std_dev = black_vol.black_variance(maturity, strike, false)?.sqrt();
        let risk_free_rate = zero_rate(risk_free.as_ref(), maturity)?;
        let dividend_rate = zero_rate(dividend_yield.as_ref(), maturity)?;
        let formulas = Formulas {
            spot,
            strike,
            barrier: option.barrier(),
            rebate: option.rebate(),
            std_dev,
            volatility,
            risk_free_rate,
            risk_free_discount: risk_free.discount(maturity, false)?,
            dividend_discount: dividend_yield.discount(maturity, false)?,
            mu: (risk_free_rate - dividend_rate) / (volatility * volatility) - 0.5,
            f: CumulativeNormalDistribution::standard(),
        };
        Ok(OptionResults::from_value(
            formulas.value(payoff.option_type(), option.barrier_type()),
        ))
    }
}
