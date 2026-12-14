//! Analytic engine for double-barrier binary options
//! (`ql/pricingengines/barrier/analyticdoublebarrierbinaryengine.{hpp,cpp}`).

use std::f64::consts::PI;
use std::sync::Arc;

use rustingale_core::{
    Compounding, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require,
};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, OptionResults, PricingEngine,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::{ExerciseType, Frequency};

use crate::vanilla::expired_results;

/// Prices cash-or-nothing double-barrier options, monitored continuously from
/// today, with Hui's series (`QuantLib::AnalyticDoubleBarrierBinaryEngine`;
/// C. H. Hui, "One-touch double barrier binary option values", *Applied
/// Financial Economics* 6, 1996; Haug, *Option Pricing Formulas*, 2nd ed.,
/// p. 180).
///
/// A double knock-out pays the cash at expiry if neither barrier was touched;
/// a double knock-in pays it at expiry if either was; both need a European
/// exercise. In a KIKO (KOKI) option the lower (upper) barrier knocks in and
/// pays at the hit, while the other knocks out; both need an American
/// exercise from today. The strike and the rebate are ignored.
///
/// Only the value is given, except when the spot is already on or beyond a
/// barrier: then the option is worth nothing or the undiscounted cash, with
/// zero delta, gamma, vega and rho, as in C++.
///
/// The evaluation date is the risk-free curve's reference date; an option
/// whose last exercise date is before it is expired and worth nothing.
#[derive(Debug, Clone)]
pub struct AnalyticDoubleBarrierBinaryEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

impl AnalyticDoubleBarrierBinaryEngine {
    /// Engine on `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }
}

/// Terms of the series shared by both formulas.
#[derive(Debug, Clone, Copy)]
struct SeriesInputs {
    spot: Real,
    variance: Real,
    cash: Real,
    barrier_lo: Real,
    barrier_hi: Real,
    /// `-(2b/σ² - 1) / 2`.
    alpha: Real,
    /// `-(2b/σ² - 1)² / 4 - 2r/σ²`.
    beta: Real,
}

/// C++ caps the knock-in/knock-out series at 100 terms.
const MAX_ITERATION_AT_EXPIRY: Size = 100;
/// C++ caps the KIKO/KOKI series at 1000 terms.
const MAX_ITERATION_KIKO: Size = 1000;
/// The last term must be below this for the series to count as converged.
const REQUIRED_CONVERGENCE: Real = 1e-8;

/// The value of an option already knocked in or out: the cash or nothing,
/// with zero delta, gamma, vega and rho (C++ leaves theta unset).
fn degenerate(value: Real) -> OptionResults {
    let zero = Some(0.0);
    OptionResults {
        delta: zero,
        gamma: zero,
        vega: zero,
        rho: zero,
        ..OptionResults::from_value(value)
    }
}

impl PricingEngine<DoubleBarrierOption> for AnalyticDoubleBarrierBinaryEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &DoubleBarrierOption) -> Result<OptionResults> {
        let process = &self.process;
        let exercise = option.exercise();
        let last_date = exercise.last_date()?;
        if last_date < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let barrier_type = option.barrier_type();
        match barrier_type {
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki => {
                ql_require!(
                    exercise.exercise_type() == ExerciseType::American,
                    "KIKO/KOKI options must have American exercise"
                );
                ql_require!(
                    exercise.date(0)? <= process.black_volatility().reference_date(),
                    "American option with window exercise not handled yet"
                );
            }
            DoubleBarrierType::KnockIn | DoubleBarrierType::KnockOut => {
                ql_require!(
                    exercise.exercise_type() == ExerciseType::European,
                    "non-European exercise given"
                );
            }
        }
        let StrikedPayoff::CashOrNothing(payoff) = option.payoff() else {
            return Err(QlError::InvalidArgument(
                "a cash-or-nothing payoff must be given".into(),
            ));
        };
        let cash = payoff.cash_payoff();

        let spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let variance =
            process
                .black_volatility()
                .black_variance(last_date, payoff.strike(), false)?;
        let (barrier_lo, barrier_hi) = (option.barrier_lo(), option.barrier_hi());
        ql_require!(barrier_lo > 0.0, "positive low barrier value required");
        ql_require!(barrier_hi > 0.0, "positive high barrier value required");
        ql_require!(barrier_lo < barrier_hi, "barrier_lo must be < barrier_hi");

        // degenerate cases: already knocked in or out
        let (below, above) = (spot <= barrier_lo, spot >= barrier_hi);
        let knocked = match barrier_type {
            DoubleBarrierType::KnockOut => (below || above).then_some(0.0),
            DoubleBarrierType::KnockIn => (below || above).then_some(cash),
            DoubleBarrierType::Kiko if above => Some(0.0),
            DoubleBarrierType::Kiko if below => Some(cash),
            DoubleBarrierType::Koki if below => Some(0.0),
            DoubleBarrierType::Koki if above => Some(cash),
            DoubleBarrierType::Kiko | DoubleBarrierType::Koki => None,
        };
        if let Some(value) = knocked {
            return Ok(degenerate(value));
        }

        ql_require!(variance >= 0.0, "negative variance not allowed");
        let residual_time = process.time(last_date)?;
        ql_require!(residual_time > 0.0, "expiration time must be > 0");
        let zero_rate = |curve: &dyn rustingale_termstructures::yields::YieldTermStructure| {
            Ok::<_, QlError>(
                curve
                    .zero_rate_time(
                        residual_time,
                        Compounding::Continuous,
                        Frequency::NoFrequency,
                        false,
                    )?
                    .rate(),
            )
        };
        let r = zero_rate(process.risk_free_rate().as_ref())?;
        let q = zero_rate(process.dividend_yield().as_ref())?;
        let sigma_sq = variance / residual_time;
        let drift_term = 2.0 * (r - q) / sigma_sq - 1.0;
        let inputs = SeriesInputs {
            spot,
            variance,
            cash,
            barrier_lo,
            barrier_hi,
            alpha: -0.5 * drift_term,
            beta: -0.25 * drift_term * drift_term - 2.0 * r / sigma_sq,
        };

        let value = match barrier_type {
            DoubleBarrierType::KnockOut => payoff_at_expiry(&inputs)?.max(0.0),
            DoubleBarrierType::KnockIn => {
                let discount = process.risk_free_rate().discount(last_date, false)?;
                ql_require!(discount > 0.0, "positive discount required");
                (cash * discount - payoff_at_expiry(&inputs)?).max(0.0)
            }
            DoubleBarrierType::Kiko => payoff_kiko(&inputs)?,
            DoubleBarrierType::Koki => payoff_kiko(&SeriesInputs {
                barrier_lo: barrier_hi,
                barrier_hi: barrier_lo,
                ..inputs
            })?,
        };
        Ok(OptionResults::from_value(value))
    }
}

/// The double knock-out value (C++'s `payoffAtExpiry`, before the knock-in
/// parity and the floor at zero).
///
/// # Errors
/// Returns an error if the last term is not below `1e-8`: for large `|α|`
/// the series converges very slowly (see Hui).
fn payoff_at_expiry(inputs: &SeriesInputs) -> Result<Real> {
    let SeriesInputs {
        spot,
        variance,
        cash,
        barrier_lo,
        barrier_hi,
        alpha,
        beta,
    } = *inputs;
    let z = (barrier_hi / barrier_lo).ln();
    let factor = 2.0 * PI * cash / (z * z);
    let lo_alpha = (spot / barrier_lo).powf(alpha);
    let hi_alpha = (spot / barrier_hi).powf(alpha);
    let log_s_l = (spot / barrier_lo).ln();

    let mut total = 0.0;
    let mut term = 0.0;
    let mut sign = 1.0;
    for i in 1..MAX_ITERATION_AT_EXPIRY {
        // (-1)^i
        sign = -sign;
        let n = i as Real;
        let k = n * PI / z;
        let term1 = (lo_alpha - sign * hi_alpha) / (alpha * alpha + k * k);
        let term2 = (k * log_s_l).sin();
        let term3 = (-0.5 * (k * k - beta) * variance).exp();
        term = factor * n * term1 * term2 * term3;
        total += term;
    }
    check_convergence(term)?;
    Ok(total)
}

/// The KIKO value (C++'s `payoffKIKO`); a KOKI option is the same with the
/// barriers swapped.
///
/// # Errors
/// Returns an error if the last term is not below `1e-8`.
fn payoff_kiko(inputs: &SeriesInputs) -> Result<Real> {
    let SeriesInputs {
        spot,
        variance,
        cash,
        barrier_lo,
        barrier_hi,
        alpha,
        beta,
    } = *inputs;
    let z = (barrier_hi / barrier_lo).ln();
    let log_s_l = (spot / barrier_lo).ln();

    let mut total = 0.0;
    let mut term = 0.0;
    for i in 1..MAX_ITERATION_KIKO {
        let n = i as Real;
        let k = n * PI / z;
        let factor = k * k - beta;
        let term1 = (beta - k * k * (-0.5 * factor * variance).exp()) / factor;
        let term2 = (k * log_s_l).sin();
        term = (2.0 / (n * PI)) * term1 * term2;
        total += term;
    }
    total += 1.0 - log_s_l / z;
    total *= cash * (spot / barrier_lo).powf(alpha);
    check_convergence(term)?;
    Ok(total.max(0.0))
}

fn check_convergence(last_term: Real) -> Result<()> {
    ql_require!(
        last_term.abs() < REQUIRED_CONVERGENCE,
        "serie did not converge sufficiently fast"
    );
    Ok(())
}
