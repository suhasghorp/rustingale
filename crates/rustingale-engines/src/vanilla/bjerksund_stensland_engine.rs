//! Bjerksund and Stensland (1993) American approximation with analytic Greeks
//! (`ql/pricingengines/vanilla/bjerksundstenslandengine.{hpp,cpp}`).

use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;

use libm::erfc;
use rustingale_core::{
    DiscountFactor, OptionType, QL_EPSILON, QlError, Real, Result, StrikedPayoff,
    StrikedTypePayoff, Time, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::TermStructure;
use rustingale_time::{Date, ExerciseType};

use super::analytic_european_engine::expired_results;
use crate::BlackCalculator;

const SQRT_PI: Real = 1.772_453_850_905_516;

fn sq(x: Real) -> Real {
    x * x
}

/// The `φ` function of Bjerksund and Stensland (1993).
fn phi(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let n = CumulativeNormalDistribution::default();
    let lambda = -rt + gamma * bt + 0.5 * gamma * (gamma - 1.0) * v;
    let d = -((s / h).ln() + (bt + (gamma - 0.5) * v)) / v.sqrt();
    let kappa = 2.0 * bt / v + (2.0 * gamma - 1.0);
    lambda.exp() * (n.value(d) - (i / s).powf(kappa) * n.value(d - 2.0 * (i / s).ln() / v.sqrt()))
}

/// `∂φ/∂S`.
fn phi_s(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    let p = (i / s).powf(2.0 * (gamma + bt / v));
    (bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * ((-(p
            / ((sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v)).exp()
                * i))
            - 1.0 / ((sq(2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (8.0 * v)).exp() * s))
            / (SQRT_2 * SQRT_PI * sv)
            + (p * (2.0 * bt + (-1.0 + 2.0 * gamma) * v)
                * erfc(
                    (2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv),
                ))
                / (2.0 * i * v))
}

/// `∂²φ/∂S²`.
fn phi_ss(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    let ex = (sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v)).exp();
    let ey = (sq(2.0 * bt + (-1.0 + 2.0 * gamma) * v + 2.0 * lsh) / (8.0 * v)).exp();
    let p = (i / s).powf(2.0 * (gamma + bt / v));
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * ((SQRT_2 * i * v * sv) / ey
            + (2.0 * SQRT_2 * p * s * sv * (2.0 * bt + (-1.0 + 2.0 * gamma) * v)) / ex
            - 2.0
                * PI.sqrt()
                * p
                * s
                * (bt + gamma * v)
                * (2.0 * bt + (-1.0 + 2.0 * gamma) * v)
                * erfc(
                    (2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv),
                )
            + (SQRT_2 * i * sv * (bt + (-0.5 + gamma) * v + lsh)) / ey
            - (p * s * sv * (2.0 * bt - 3.0 * v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh))
                / (SQRT_2 * ex)))
        / (2.0 * i * SQRT_PI * sq(s * v))
}

/// `∂φ/∂γ`.
fn phi_gamma(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    let p = (i / s).powf(-1.0 + 2.0 * gamma + (2.0 * bt) / v);
    let e1 = (-sq(2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (8.0 * v)).exp();
    let e2 = (sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v)).exp();
    let term1 = ((-e1 + p / e2) * sv) / (SQRT_2 * SQRT_PI);
    let term2 = ((2.0 * bt + (-1.0 + 2.0 * gamma) * v)
        * erfc((2.0 * bt + (-1.0 + 2.0 * gamma) * v + 2.0 * lsh) / (2.0 * SQRT_2 * sv)))
        / 4.0;
    let term3 = (p
        * erfc((2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv))
        * (2.0 * bt + (-1.0 + 2.0 * gamma) * v + 4.0 * lis))
        / 4.0;
    (bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp() * (term1 + term2 - term3)
}

/// `∂φ/∂H`.
fn phi_h(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * (i / (sq(2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (8.0 * v)).exp()
            - ((i / s).powf(2.0 * (gamma + bt / v)) * s)
                / (sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * (i / s).ln() + 2.0 * lsh)
                    / (8.0 * v))
                    .exp()))
        / (h * i * (2.0 * PI).sqrt() * v.sqrt())
}

/// `∂φ/∂I`.
fn phi_i(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * (i / s).powf(2.0 * (gamma + bt / v))
        * s
        * ((2.0 * (2.0 / PI).sqrt())
            / ((sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v)).exp()
                * sv)
            + (1.0 - 2.0 * gamma - (2.0 * bt) / v)
                * erfc(
                    (2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv),
                )))
        / (2.0 * i * i)
}

/// `∂φ/∂(rT)`.
fn phi_rt(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * (-(i * erfc((2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (2.0 * (2.0 * v).sqrt())))
            + (i / s).powf(2.0 * (gamma + bt / v))
                * s
                * erfc(
                    (2.0 * bt - v + 2.0 * gamma * v + 4.0 * (i / s).ln() + 2.0 * lsh)
                        / (2.0 * (2.0 * v).sqrt()),
                )))
        / (2.0 * i)
}

/// `∂φ/∂(bT)`.
fn phi_bt(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    let p = (i / s).powf(2.0 * (gamma + bt / v));
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * (SQRT_2
            * (-(i / (sq(2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (8.0 * v)).exp())
                + (p * s)
                    / (sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v))
                        .exp())
            * sv
            + gamma
                * i
                * PI.sqrt()
                * v
                * erfc((2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (2.0 * SQRT_2 * sv))
            - SQRT_PI
                * p
                * s
                * erfc(
                    (2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv),
                )
                * (gamma * v + 2.0 * lis)))
        / (2.0 * i * PI.sqrt() * v)
}

/// `∂φ/∂v` (with respect to the variance).
fn phi_v(s: Real, gamma: Real, h: Real, i: Real, rt: Real, bt: Real, v: Real) -> Real {
    let lsh = (s / h).ln();
    let lis = (i / s).ln();
    let sv = v.sqrt();
    let er = erfc((2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (2.0 * SQRT_2 * sv));
    let p = (i / s).powf(-1.0 + 2.0 * gamma + (2.0 * bt) / v);
    ((bt * gamma - rt + ((-1.0 + gamma) * gamma * v) / 2.0).exp()
        * (((-1.0 + gamma)
            * gamma
            * (i * erfc((2.0 * bt - v + 2.0 * gamma * v + 2.0 * lsh) / (2.0 * SQRT_2 * sv))
                - (i / s).powf(2.0 * (gamma + bt / v)) * s * er))
            / (2.0 * i)
            + (2.0 * bt * p * er * lis) / (v * v)
            + (2.0 * bt + v - 2.0 * gamma * v + 2.0 * lsh)
                / (2.0
                    * (sq(2.0 * bt + (-1.0 + 2.0 * gamma) * v + 2.0 * lsh) / (8.0 * v)).exp()
                    * SQRT_2
                    * SQRT_PI
                    * v
                    * sv)
            - (p * (2.0 * bt + v - 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh))
                / (2.0
                    * (sq(2.0 * bt - v + 2.0 * gamma * v + 4.0 * lis + 2.0 * lsh) / (8.0 * v))
                        .exp()
                    * SQRT_2
                    * SQRT_PI
                    * v
                    * sv)))
        / 2.0
}

/// How the Bjerksund-Stensland engine priced an option (C++ `exerciseType`
/// additional result).
const EXERCISE_TYPE: &str = "exerciseType";

/// Prices American options with the Bjerksund and Stensland (1993) approximation
/// (`QuantLib::BjerksundStenslandApproximationEngine`).
///
/// Calls are priced directly and puts through put-call symmetry. Value and the
/// analytic delta, gamma, rho, dividend rho, vega, theta, theta per day and
/// strike sensitivity are provided; the additional results are `strikeGamma`
/// and the label `exerciseType` (`"American"`, `"European"` or `"Immediate"`,
/// read with [`OptionResults::additional_label`]). The double-boundary case
/// `r < q < 0` for a call is rejected; payoff at expiry is not handled.
#[derive(Debug, Clone)]
pub struct BjerksundStenslandApproximationEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
}

/// Year fraction from `ts`'s reference date to `maturity` in its day counter.
fn ts_time(ts: &dyn TermStructure, maturity: Date) -> Time {
    ts.day_counter()
        .year_fraction(ts.reference_date(), maturity)
}

fn with_exercise_type(mut results: OptionResults, exercise_type: &str) -> OptionResults {
    results
        .additional_labels
        .insert(EXERCISE_TYPE.to_owned(), exercise_type.to_owned());
    results
}

impl BjerksundStenslandApproximationEngine {
    /// Engine for `process`.
    pub const fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self { process }
    }

    fn european_call_results(
        &self,
        s: Real,
        x: Real,
        rf_d: DiscountFactor,
        d_d: DiscountFactor,
        variance: Real,
        maturity: Date,
    ) -> Result<OptionResults> {
        let p = &self.process;
        let black =
            BlackCalculator::new(OptionType::Call, x, s * d_d / rf_d, variance.sqrt(), rf_d)?;
        let gamma = black.gamma(s)?;
        let t_vol = ts_time(p.black_volatility().as_ref(), maturity);
        let results = OptionResults {
            delta: Some(black.delta(s)?),
            gamma: Some(gamma),
            rho: Some(black.rho(ts_time(p.risk_free_rate().as_ref(), maturity))?),
            dividend_rho: Some(black.dividend_rho(ts_time(p.dividend_yield().as_ref(), maturity))?),
            vega: Some(black.vega(t_vol)?),
            theta: Some(black.theta(s, t_vol)?),
            theta_per_day: Some(black.theta_per_day(s, t_vol)?),
            strike_sensitivity: Some(black.strike_sensitivity()),
            additional_results: [("strikeGamma".to_owned(), gamma * sq(s / x))].into(),
            ..OptionResults::from_value(black.value())
        };
        Ok(with_exercise_type(results, "European"))
    }

    fn immediate_exercise(s: Real, x: Real) -> OptionResults {
        let delta = if s >= x { 1.0 } else { 0.0 };
        let zero = Some(0.0);
        let results = OptionResults {
            delta: Some(delta),
            gamma: zero,
            rho: zero,
            dividend_rho: zero,
            vega: zero,
            theta: zero,
            theta_per_day: zero,
            strike_sensitivity: Some(-delta),
            additional_results: [("strikeGamma".to_owned(), 0.0)].into(),
            ..OptionResults::from_value((s - x).max(0.0))
        };
        with_exercise_type(results, "Immediate")
    }

    #[expect(
        clippy::too_many_lines,
        reason = "transcribes the C++ closed-form Greeks"
    )]
    #[expect(clippy::many_single_char_names, reason = "the paper's notation")]
    fn american_call_approximation(
        &self,
        s: Real,
        x: Real,
        rf_d: DiscountFactor,
        d_d: DiscountFactor,
        variance: Real,
        maturity: Date,
    ) -> Result<OptionResults> {
        let european = self.european_call_results(s, x, rf_d, d_d, variance, maturity)?;
        let v = variance;
        let bt = (d_d / rf_d).ln();
        let rt = (1.0 / rf_d).ln();

        // with q = 0 the radicand is a perfect square, so rounding can take it just
        // below zero where r = -variance/2
        let radicand = (sq(bt / v - 0.5) + 2.0 * rt / v).max(0.0);
        let beta = (0.5 - bt / v) + radicand.sqrt();
        let b_infinity = beta / (beta - 1.0) * x;
        #[expect(
            clippy::float_cmp,
            reason = "exact check matching QuantLib C++ (q = 0)"
        )]
        let b0 = if bt == rt {
            x
        } else {
            x.max(rt / (rt - bt) * x)
        };
        let ht = -(bt + 2.0 * v.sqrt()) * b0 / (b_infinity - b0);

        // as beta tends to 1 the perpetual boundary runs to infinity, and I and
        // its derivatives tend to limits in a = (bT + 2 sqrt(v)) B0
        let infinite_boundary = (beta - 1.0).abs() < 1e-8;
        let a = (bt + 2.0 * v.sqrt()) * b0;
        let i = if infinite_boundary {
            b0 + a
        } else {
            b0 + (b_infinity - b0) * (1.0 - ht.exp())
        };

        let fwd = s * d_d / rf_d;
        let q = (i / fwd).ln() / v.sqrt();

        let results = if s >= i {
            Self::immediate_exercise(s, x)
        } else if q > 12.5 {
            // a run-away exercise boundary: the European Greeks are more accurate
            european.clone()
        } else {
            let f = |g: Real, h: Real| phi(s, g, h, i, rt, bt, v);
            let fs = |g: Real, h: Real| phi_s(s, g, h, i, rt, bt, v);
            let fss = |g: Real, h: Real| phi_ss(s, g, h, i, rt, bt, v);
            let fh = |g: Real| phi_h(s, g, i, i, rt, bt, v);
            let fi = |g: Real, h: Real| phi_i(s, g, h, i, rt, bt, v);
            let fbt = |g: Real, h: Real| phi_bt(s, g, h, i, rt, bt, v);
            let frt = |g: Real, h: Real| phi_rt(s, g, h, i, rt, bt, v);
            let fv = |g: Real, h: Real| phi_v(s, g, h, i, rt, bt, v);
            let fgamma = phi_gamma(s, beta, i, i, rt, bt, v);

            let pow_beta = (s / i).powf(beta);
            let phi_beta = f(beta, i);
            let value = (i - x) * pow_beta * (1.0 - phi_beta) + s * f(1.0, i)
                - s * f(1.0, x)
                - x * f(0.0, i)
                + x * f(0.0, x);

            let delta = (i - x) * (s / i).powf(beta - 1.0) * beta / i * (1.0 - phi_beta)
                - (i - x) * pow_beta * fs(beta, i)
                + f(1.0, i)
                + s * fs(1.0, i)
                - f(1.0, x)
                - s * fs(1.0, x)
                - x * fs(0.0, i)
                + x * fs(0.0, x);

            let p = &self.process;
            let ref_date = p.risk_free_rate().reference_date();
            let qdc = p.dividend_yield().day_counter();
            let tq = qdc.year_fraction(ref_date, maturity);
            let root = (sq(bt / v - 0.5) + 2.0 * rt / v).sqrt();

            // dividend rho
            let beta_dq = tq * (1.0 / v - 1.0 / (2.0 * root) * 2.0 * (bt / v - 0.5) / v);
            let b_infinity_dq = -x / sq(beta - 1.0) * beta_dq;
            let b0_dq = if d_d <= rf_d {
                0.0
            } else {
                x * rf_d.ln() / sq(d_d.ln()) * tq
            };
            let ht_dq = tq * b0 / (b_infinity - b0)
                - (bt + 2.0 * v.sqrt())
                    * (b0_dq * (b_infinity - b0) - b0 * (b_infinity_dq - b0_dq))
                    / sq(b_infinity - b0);
            let i_dq = if infinite_boundary {
                b0_dq - tq * b0 + (bt + 2.0 * v.sqrt()) * b0_dq - sq(a) * beta_dq / (2.0 * x)
            } else {
                b0_dq + (b_infinity_dq - b0_dq) * (1.0 - ht.exp())
                    - (b_infinity - b0) * ht.exp() * ht_dq
            };
            let dividend_rho = (i_dq * pow_beta
                + (i - x) * pow_beta * (beta_dq * (s / i).ln() - beta * 1.0 / i * i_dq))
                * (1.0 - phi_beta)
                - (i - x)
                    * pow_beta
                    * (fh(beta) * i_dq + fi(beta, i) * i_dq + fgamma * beta_dq - fbt(beta, i) * tq)
                + s * (fh(1.0) * i_dq + fi(1.0, i) * i_dq - fbt(1.0, i) * tq)
                - s * (fi(1.0, x) * i_dq - fbt(1.0, x) * tq)
                - x * (fh(0.0) * i_dq + fi(0.0, i) * i_dq - fbt(0.0, i) * tq)
                + x * (fi(0.0, x) * i_dq - fbt(0.0, x) * tq);

            // rho
            let rdc = p.risk_free_rate().day_counter();
            let tr = rdc.year_fraction(ref_date, maturity);
            let beta_dr =
                tr * (-1.0 / v + 1.0 / (2.0 * root) * 2.0 * ((bt / v - 0.5) / v + 1.0 / v));
            let b_infinity_dr = -x / sq(beta - 1.0) * beta_dr;
            let b0_dr = if d_d <= rf_d { 0.0 } else { -x * tr / d_d.ln() };
            let ht_dr = -tr * b0 / (b_infinity - b0)
                - (bt + 2.0 * v.sqrt())
                    * (b0_dr * (b_infinity - b0) - b0 * (b_infinity_dr - b0_dr))
                    / sq(b_infinity - b0);
            let i_dr = if infinite_boundary {
                b0_dr + tr * b0 + (bt + 2.0 * v.sqrt()) * b0_dr - sq(a) * beta_dr / (2.0 * x)
            } else {
                b0_dr + (b_infinity_dr - b0_dr) * (1.0 - ht.exp())
                    - (b_infinity - b0) * ht.exp() * ht_dr
            };
            let rho = (i_dr * pow_beta
                + (i - x) * pow_beta * (beta_dr * (s / i).ln() - beta / i * i_dr))
                * (1.0 - phi_beta)
                - (i - x)
                    * pow_beta
                    * (fh(beta) * i_dr
                        + fi(beta, i) * i_dr
                        + fgamma * beta_dr
                        + frt(beta, i) * tr
                        + fbt(beta, i) * tr)
                + s * (fh(1.0) * i_dr + fi(1.0, i) * i_dr + frt(1.0, i) * tr + fbt(1.0, i) * tr)
                - s * (fi(1.0, x) * i_dr + frt(1.0, x) * tr + fbt(1.0, x) * tr)
                - x * (fh(0.0) * i_dr + fi(0.0, i) * i_dr + frt(0.0, i) * tr + fbt(0.0, i) * tr)
                + x * (fi(0.0, x) * i_dr + frt(0.0, x) * tr + fbt(0.0, x) * tr);

            // vega
            let vdc = p.black_volatility().day_counter();
            let tv = vdc.year_fraction(ref_date, maturity);
            let variance_dv = 2.0 * (v * tv).sqrt();
            let beta_dv = bt / sq(v) * variance_dv
                - 1.0 / (2.0 * root)
                    * (2.0 * (bt / v - 0.5) * bt * variance_dv / sq(v)
                        + 2.0 * rt / sq(v) * variance_dv);
            let b_infinity_dv = -x / sq(beta - 1.0) * beta_dv;
            let ht_dv = -1.0 / v.sqrt() * variance_dv * b0 / (b_infinity - b0)
                + (bt + 2.0 * v.sqrt()) * b0 / sq(b_infinity - b0) * b_infinity_dv;
            let i_dv = if infinite_boundary {
                variance_dv / v.sqrt() * b0 - sq(a) * beta_dv / (2.0 * x)
            } else {
                b_infinity_dv * (1.0 - ht.exp()) - (b_infinity - b0) * ht.exp() * ht_dv
            };
            let vega = (i_dv * pow_beta
                + (i - x) * pow_beta * (beta_dv * (s / i).ln() - beta / i * i_dv))
                * (1.0 - phi_beta)
                - (i - x)
                    * pow_beta
                    * (fh(beta) * i_dv
                        + fi(beta, i) * i_dv
                        + fgamma * beta_dv
                        + fv(beta, i) * variance_dv)
                + s * (fh(1.0) * i_dv + fi(1.0, i) * i_dv + fv(1.0, i) * variance_dv)
                - s * (fi(1.0, x) * i_dv + fv(1.0, x) * variance_dv)
                - x * (fh(0.0) * i_dv + fi(0.0, i) * i_dv + fv(0.0, i) * variance_dv)
                + x * (fi(0.0, x) * i_dv + fv(0.0, x) * variance_dv);

            let gamma = (i - x) * (s / i).powf(beta - 2.0) * beta * (beta - 1.0) / sq(i)
                * (1.0 - phi_beta)
                - 2.0 * (i - x) * (s / i).powf(beta - 1.0) * beta / i * fs(beta, i)
                - (i - x) * pow_beta * fss(beta, i)
                + 2.0 * fs(1.0, i)
                + s * fss(1.0, i)
                - 2.0 * fs(1.0, x)
                - s * fss(1.0, x)
                - x * fss(0.0, i)
                + x * fss(0.0, x);

            let vol = (v / tv).sqrt();
            let tomorrow = ref_date + 1;
            let dtq = qdc.year_fraction(ref_date, maturity) - qdc.year_fraction(tomorrow, maturity);
            let dtr = rdc.year_fraction(ref_date, maturity) - rdc.year_fraction(tomorrow, maturity);
            let dtv = vdc.year_fraction(ref_date, maturity) - vdc.year_fraction(tomorrow, maturity);
            let theta_per_day = -(0.5 * vega * vol / tv * dtv
                + rho * rt / (tr * tr) * dtr
                + dividend_rho * (rt - bt) / (tq * tq) * dtq);

            with_exercise_type(
                OptionResults {
                    delta: Some(delta),
                    gamma: Some(gamma),
                    rho: Some(rho),
                    dividend_rho: Some(dividend_rho),
                    vega: Some(vega),
                    theta: Some(365.0 * theta_per_day),
                    theta_per_day: Some(theta_per_day),
                    strike_sensitivity: Some(value / x - s / x * delta),
                    additional_results: [("strikeGamma".to_owned(), gamma * sq(s / x))].into(),
                    ..OptionResults::from_value(value)
                },
                "American",
            )
        };

        // the European value is a lower bound
        Ok(if results.value < european.value {
            european
        } else {
            results
        })
    }
}

impl PricingEngine<VanillaOption> for BjerksundStenslandApproximationEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let exercise = option.exercise();
        ql_require!(
            exercise.exercise_type() == ExerciseType::American,
            "not an American Option"
        );
        ql_require!(!exercise.payoff_at_expiry(), "payoff at expiry not handled");
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(QlError::InvalidArgument("non-plain payoff given".into()));
        };
        let process = &self.process;
        let maturity = exercise.last_date()?;
        if maturity < process.risk_free_rate().reference_date() {
            return Ok(expired_results());
        }
        let variance =
            process
                .black_volatility()
                .black_variance(maturity, payoff.strike(), false)?;
        let mut dividend_discount = process.dividend_yield().discount(maturity, false)?;
        let mut risk_free_discount = process.risk_free_rate().discount(maturity, false)?;
        let mut spot = process.state_variable().value()?;
        ql_require!(spot > 0.0, "negative or null underlying given");
        let mut strike = payoff.strike();

        let is_put = payoff.option_type() == OptionType::Put;
        if is_put {
            // put-call symmetry
            std::mem::swap(&mut spot, &mut strike);
            std::mem::swap(&mut risk_free_discount, &mut dividend_discount);
        }
        ql_require!(
            !(dividend_discount > 1.0 && risk_free_discount > dividend_discount),
            "double-boundary case r<q<0 for a call given"
        );

        let mut results = if dividend_discount >= 1.0 && dividend_discount >= risk_free_discount {
            self.european_call_results(
                spot,
                strike,
                risk_free_discount,
                dividend_discount,
                variance,
                maturity,
            )?
        } else {
            // early exercise can be optimal
            self.american_call_approximation(
                spot,
                strike,
                risk_free_discount,
                dividend_discount,
                variance,
                maturity,
            )?
        };

        // immediate exercise is a lower bound
        if results.value < (spot - strike) * (1.0 + 10.0 * QL_EPSILON) {
            results = Self::immediate_exercise(spot, strike);
        }

        if is_put {
            std::mem::swap(&mut results.delta, &mut results.strike_sensitivity);
            let strike_gamma = results.additional_results.get("strikeGamma").copied();
            if let Some(gamma) = results.gamma {
                results
                    .additional_results
                    .insert("strikeGamma".to_owned(), gamma);
            }
            results.gamma = strike_gamma;
            std::mem::swap(&mut results.rho, &mut results.dividend_rho);
            let tr = ts_time(process.risk_free_rate().as_ref(), maturity);
            let tq = ts_time(process.dividend_yield().as_ref(), maturity);
            results.rho = results.rho.map(|rho| rho * tr / tq);
            results.dividend_rho = results.dividend_rho.map(|rho| rho * tq / tr);
        }
        Ok(results)
    }
}
