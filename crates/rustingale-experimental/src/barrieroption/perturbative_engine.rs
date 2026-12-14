//! Perturbative engine for up-and-out puts
//! (`ql/experimental/barrieroption/perturbativebarrieroptionengine.{hpp,cpp}`).

use std::f64::consts::{PI, SQRT_2};
use std::sync::Arc;

use rustingale_core::{
    Compounding, OptionType, QlError, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, Time,
    ql_require,
};
use rustingale_instruments::{BarrierOption, BarrierType, OptionResults, PricingEngine};
use rustingale_math::distributions::{
    BivariateCumulativeNormalDistributionWe04DP, CumulativeNormalDistribution,
    TrivariateCumulativeNormalDistribution,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{ExerciseType, Frequency};

/// `2 sqrt(pi)`.
const TWO_SQRT_PI: Real = 3.544_907_701_811_032;

/// How far the expansion of [`PerturbativeBarrierOptionEngine`] goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PerturbationOrder {
    /// The closed formula for rates and volatility in constant proportion.
    Zeroth,
    /// With the first correction, a single integral over time.
    First,
    /// With the second correction, a double integral over time: much slower.
    Second,
}

/// Prices European up-and-out puts with rates and volatility that depend on
/// time (`QuantLib::PerturbativeBarrierOptionEngine`, which refers to
/// <http://www.econ.univpm.it/recchioni/finance/w3/>).
///
/// With `b(t)` the cost of carry and `s(t)` the volatility, the price has a
/// closed formula when `b = gamma s^2 / 2` for a constant `gamma`. The
/// engine starts from that formula, with `gamma` matching the two over the
/// option's life, and corrects it for `b - gamma s^2 / 2` to first or second
/// order. [`with_zero_gamma`](Self::with_zero_gamma) starts from `gamma = 0`
/// instead.
///
/// The volatility is read at the spot for all strikes. No rebate; only the
/// value is given.
///
/// # Differences from C++
///
/// The second correction is wrong in QuantLib 1.44: for constant rates, where
/// the price is known, it leaves an error of the second order in the rates
/// instead of the third. Corrected here are the trivariate normal
/// distribution (see [`TrivariateCumulativeNormalDistribution`]); the
/// derivatives of C++'s `D_E` (two square roots taken once too often, and one
/// of its two uses replaced with `D_E` itself) and of `D_F` (an exponent with
/// the wrong time).
///
/// Both corrections also use C++'s private bivariate normal distribution,
/// which squares a term it should take the square root of, and is off by up
/// to 4e-3 for correlations just above 0.925. The library's distribution is
/// used here, which moves the first order by up to about 2e-6 for a spot of
/// 100. The zeroth order is as in C++.
#[derive(Debug, Clone)]
pub struct PerturbativeBarrierOptionEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    order: PerturbationOrder,
    zero_gamma: bool,
    points: Size,
    inner_points: Size,
}

impl PerturbativeBarrierOptionEngine {
    /// Engine to `order`, with C++'s 1000 points for the integral over time
    /// and 100 for the inner one of the second order.
    pub const fn new(
        process: Arc<GeneralizedBlackScholesProcess>,
        order: PerturbationOrder,
    ) -> Self {
        Self {
            process,
            order,
            zero_gamma: false,
            points: 1000,
            inner_points: 100,
        }
    }

    /// Expands around no cost of carry, `gamma = 0`.
    #[must_use]
    pub const fn with_zero_gamma(mut self, zero_gamma: bool) -> Self {
        self.zero_gamma = zero_gamma;
        self
    }

    /// Integrates over time on `points` points, and on `inner_points` for the
    /// second order's inner integral.
    ///
    /// # Errors
    /// Returns an error if either is zero.
    pub fn with_points(mut self, points: Size, inner_points: Size) -> Result<Self> {
        ql_require!(
            points > 0 && inner_points > 0,
            "integration point counts must be positive"
        );
        self.points = points;
        self.inner_points = inner_points;
        Ok(self)
    }
}

impl PricingEngine<BarrierOption> for PerturbativeBarrierOptionEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BarrierOption) -> Result<OptionResults> {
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
        ql_require!(
            option.barrier_type() == BarrierType::UpOut,
            "this engine only manages up-and-out options"
        );
        ql_require!(
            option.rebate() == 0.0,
            "this engine does not manage non-null rebates"
        );
        let payoff = match option.payoff() {
            StrikedPayoff::PlainVanilla(payoff) if payoff.option_type() == OptionType::Put => {
                payoff
            }
            _ => {
                return Err(QlError::InvalidArgument(
                    "this engine only manages put options".into(),
                ));
            }
        };
        let strike = payoff.strike();
        ql_require!(strike > 0.0, "strike must be positive");
        let spot = process.x0();
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(!option.triggered(spot), "barrier touched");
        let maturity = process.time(last_date)?;
        ql_require!(
            maturity > 0.0,
            "the option expires today: the formulas need a positive time to expiry"
        );

        let market = Market {
            process,
            spot,
            maturity,
        };
        let tt = market.half_variance(0.0)?;
        ql_require!(tt > 0.0, "the formulas need a positive variance");
        let gamma = if self.zero_gamma {
            0.0
        } else {
            market.total_carry()? / tt
        };
        let expansion = Expansion {
            market,
            strike,
            barrier: option.barrier(),
            gamma,
            x: (spot / option.barrier()).ln(),
            x_star: (strike / option.barrier()).ln().min(0.0),
            tt,
        };
        let mut value = expansion.zeroth();
        if self.order >= PerturbationOrder::First {
            value += expansion.first(self.points)?;
        }
        if self.order >= PerturbationOrder::Second {
            value += expansion.second(self.points, self.inner_points)?;
        }
        let discount = process.risk_free_rate().discount_time(maturity, false)?;
        Ok(OptionResults::from_value(discount * value))
    }
}

/// The rates and volatility over the life of the option.
#[derive(Clone, Copy)]
struct Market<'a> {
    process: &'a GeneralizedBlackScholesProcess,
    spot: Real,
    maturity: Time,
}

impl Market<'_> {
    /// Half the variance from `t` to maturity.
    fn half_variance(&self, t: Time) -> Result<Real> {
        Ok(0.5
            * self
                .process
                .black_volatility()
                .black_forward_variance_time(t, self.maturity, self.spot, true)?)
    }

    /// The continuous forward rate of `curve` from `t1` to `t2`.
    fn forward(curve: &dyn YieldTermStructure, t1: Time, t2: Time) -> Result<Real> {
        Ok(curve
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                false,
            )?
            .rate())
    }

    /// The cost of carry from `t1` to `t2`.
    fn carry(&self, t1: Time, t2: Time) -> Result<Real> {
        Ok(
            Self::forward(self.process.risk_free_rate().as_ref(), t1, t2)?
                - Self::forward(self.process.dividend_yield().as_ref(), t1, t2)?,
        )
    }

    /// The cost of carry integrated over the option's life.
    fn total_carry(&self) -> Result<Real> {
        Ok(self.carry(0.0, self.maturity)? * self.maturity)
    }

    /// The perturbation at `t`: the cost of carry less `gamma` times half the
    /// variance rate.
    fn perturbation(&self, gamma: Real, t: Time) -> Result<Real> {
        let volatility = self
            .process
            .black_volatility()
            .black_forward_vol_time(t, t, self.spot, true)?;
        Ok(self.carry(t, t)? - gamma * 0.5 * volatility * volatility)
    }
}

/// The terms of the expansion, undiscounted (C++ `BarrierUPD`).
struct Expansion<'a> {
    market: Market<'a>,
    strike: Real,
    barrier: Real,
    gamma: Real,
    /// `ln(S / H)`.
    x: Real,
    /// `min(0, ln(K / H))`.
    x_star: Real,
    /// Half the variance to maturity.
    tt: Real,
}

impl Expansion<'_> {
    /// The zeroth order.
    fn zeroth(&self) -> Real {
        let (x, gamma, tt) = (self.x, self.gamma, self.tt);
        let std_dev = (2.0 * tt).sqrt();
        let minus = self.x_star + (1.0 - gamma) * tt;
        let plus = self.x_star - (1.0 + gamma) * tt;
        self.strike
            * (phi((minus - x) / std_dev) - ((1.0 - gamma) * x).exp() * phi((minus + x) / std_dev))
            - self.barrier
                * (gamma * tt).exp()
                * (x.exp() * phi((plus - x) / std_dev)
                    - (-gamma * x).exp() * phi((plus + x) / std_dev))
    }

    /// `H exp((1 + gamma) x*/2) - K exp(-(1 - gamma) x*/2)`, zero for strikes
    /// below the barrier.
    fn barrier_factor(&self) -> Real {
        self.barrier * (Real::midpoint(1.0, self.gamma) * self.x_star).exp()
            - self.strike * (-0.5 * (1.0 - self.gamma) * self.x_star).exp()
    }

    /// The correction of the first order.
    fn first(&self, points: Size) -> Result<Real> {
        let (x, gamma, x_star) = (self.x, self.gamma, self.x_star);
        let dt = self.market.maturity / points as Real;
        let mut sum = 0.0;
        for i in 0..points {
            let t = dt * (i as Real + 0.5);
            let p = self.market.half_variance(t)?;
            let kernel = FirstKernel {
                p,
                tt: self.tt,
                gamma,
            };
            let barrier = self.barrier * (gamma * p).exp();
            let odd_l = |b, c| kernel.l(x, b, c) - kernel.l(-x, b, c);
            let odd_f = |b| kernel.f(x, b) - kernel.f(-x, b);
            let e = kernel.e(x, x_star) + kernel.e(x, -x_star)
                - kernel.e(-x, x_star)
                - kernel.e(-x, -x_star);

            let term = self.barrier_factor() * e
                + self.strike * (1.0 - gamma) * (odd_l(gamma - 1.0, -x_star) - odd_f(gamma - 1.0))
                - barrier * odd_l(-(gamma + 1.0), x_star)
                + barrier * gamma * (odd_l(gamma + 1.0, -x_star) - odd_f(gamma + 1.0));
            sum += self.market.perturbation(gamma, t)? * term;
        }
        Ok((0.5 * (1.0 - gamma) * x).exp() * sum * dt / TWO_SQRT_PI)
    }

    /// The correction of the second order.
    fn second(&self, points: Size, inner_points: Size) -> Result<Real> {
        let (x, gamma, x_star) = (self.x, self.gamma, self.x_star);
        let maturity = self.market.maturity;
        let dt = maturity / points as Real;
        let mut sum = 0.0;
        for i in 0..points {
            let t = dt * (i as Real + 0.5);
            let p = self.market.half_variance(t)?;
            let inner_dt = (maturity - t) / inner_points as Real;
            let mut inner_sum = 0.0;
            for j in 0..inner_points {
                let inner_t = t + inner_dt * (j as Real + 0.5);
                let s = self.market.half_variance(inner_t)?;
                let kernel = SecondKernel::new(s, p, self.tt, gamma);
                let barrier = self.barrier * (gamma * s).exp();
                // a function and its derivative, both taken odd in x
                let odd = |f: &dyn Fn(Real) -> (Real, Real)| {
                    let ((up, d_up), (down, d_down)) = (f(x), f(-x));
                    0.5 * (1.0 - gamma) * (down - up) + (d_up - d_down)
                };
                let odd_l = |b, c| odd(&|a| (kernel.dl(a, b, c), kernel.ddl(a, b, c)));
                let odd_f = |b| odd(&|a| (kernel.df(a, b), kernel.ddf(a, b)));
                let odd_e = |b| odd(&|a| (kernel.de(a, b), kernel.dde(a, b)));

                let mut term = self.strike
                    * (1.0 - gamma)
                    * (odd_l(gamma - 1.0, -x_star) - odd_f(gamma - 1.0))
                    - barrier * odd_l(-1.0 - gamma, x_star);
                if gamma != 0.0 {
                    term += barrier * gamma * (odd_l(1.0 + gamma, -x_star) - odd_f(1.0 + gamma));
                }
                let barrier_factor = self.barrier_factor();
                if barrier_factor != 0.0 {
                    term += barrier_factor * (odd_e(x_star) + odd_e(-x_star));
                }
                inner_sum += self.market.perturbation(gamma, inner_t)? * term;
            }
            sum += self.market.perturbation(gamma, t)? * inner_sum * inner_dt;
        }
        Ok((0.5 * (1.0 - gamma) * x).exp() * sum * dt)
    }
}

/// The standard normal distribution.
fn phi(x: Real) -> Real {
    CumulativeNormalDistribution::standard().value(x)
}

/// The standard normal density.
fn density(x: Real) -> Real {
    (-0.5 * x * x).exp() / (2.0 * PI).sqrt()
}

/// The bivariate distribution; the correlations here are ratios of times in
/// order, within `[-1, 1]` up to rounding.
fn bivariate(x: Real, y: Real, rho: Real) -> Real {
    BivariateCumulativeNormalDistributionWe04DP::new(rho.clamp(-1.0, 1.0))
        .map_or(Real::NAN, |d| d.value(x, y))
}

/// The functions of the first order at half variances `p < tt` to maturity.
struct FirstKernel {
    p: Real,
    tt: Real,
    gamma: Real,
}

impl FirstKernel {
    /// `exp((b^2 - (1 - gamma)^2) (tt - p) / 4)`.
    fn growth(&self, b: Real) -> Real {
        ((b * b - (1.0 - self.gamma).powi(2)) * (self.tt - self.p) / 4.0).exp()
    }

    /// C++ `ff`.
    fn f(&self, a: Real, b: Real) -> Real {
        let remaining = self.tt - self.p;
        let limit = (b * remaining - a) / (2.0 * remaining).sqrt();
        TWO_SQRT_PI * (-0.5 * a * b).exp() * self.growth(b) * phi(limit)
    }

    /// C++ `v`.
    fn e(&self, a: Real, b: Real) -> Real {
        let Self { p, tt, gamma } = *self;
        let limit = -(p * (a - b) + b * tt) / (2.0 * p * tt * (tt - p)).sqrt();
        phi(limit) * gaussian(a - b, tt, gamma)
    }

    /// C++ `llold`.
    fn l(&self, a: Real, b: Real, c: Real) -> Real {
        let (tt, remaining) = (self.tt, self.tt - self.p);
        let x = (-a + b * remaining) / (2.0 * remaining).sqrt();
        let y = (-a + b * tt + c) / (2.0 * tt).sqrt();
        TWO_SQRT_PI
            * (-0.5 * a * b).exp()
            * self.growth(b)
            * bivariate(x, y, (remaining / tt).sqrt())
    }
}

/// `exp(-d^2 / (4 tt) - (1 - gamma)^2 tt / 4) / sqrt(tt)`.
fn gaussian(distance: Real, tt: Real, gamma: Real) -> Real {
    (-distance * distance / (4.0 * tt) - (1.0 - gamma).powi(2) * tt / 4.0).exp() / tt.sqrt()
}

/// The functions of the second order at half variances `s < p < tt` to
/// maturity, and their derivatives with respect to the first argument.
struct SecondKernel {
    s: Real,
    p: Real,
    tt: Real,
    gamma: Real,
    /// `sqrt(2 (tt - p))`.
    root_p: Real,
    /// `sqrt(2 (tt - s))`.
    root_s: Real,
    /// `sqrt(2 tt)`.
    root_t: Real,
    /// `sqrt((tt - p) / (tt - s))`, `sqrt((tt - p) / tt)` and
    /// `sqrt((tt - s) / tt)`.
    rho: [Real; 3],
}

impl SecondKernel {
    fn new(s: Real, p: Real, tt: Real, gamma: Real) -> Self {
        Self {
            s,
            p,
            tt,
            gamma,
            root_p: (2.0 * (tt - p)).sqrt(),
            root_s: (2.0 * (tt - s)).sqrt(),
            root_t: (2.0 * tt).sqrt(),
            rho: [
                ((tt - p) / (tt - s)).sqrt(),
                ((tt - p) / tt).sqrt(),
                ((tt - s) / tt).sqrt(),
            ],
        }
    }

    /// `exp((b^2 - (1 - gamma)^2) (tt - s) / 4)`.
    fn growth(&self, b: Real) -> Real {
        ((b * b - (1.0 - self.gamma).powi(2)) * (self.tt - self.s) / 4.0).exp()
    }

    /// The limits and the correlation of [`de`](Self::de).
    fn e_limits(&self, a: Real, b: Real) -> (Real, Real, Real) {
        let Self { s, p, tt, .. } = *self;
        (
            (a * p + b * (tt - p)) / (2.0 * tt * p * (tt - p)).sqrt(),
            (a * s + b * (tt - s)) / (2.0 * tt * s * (tt - s)).sqrt(),
            (s * (tt - p) / (p * (tt - s))).sqrt(),
        )
    }

    /// C++ `dvv`.
    fn de(&self, a: Real, b: Real) -> Real {
        let (x, y, rho) = self.e_limits(a, b);
        let (x_minus, y_minus, _) = self.e_limits(a, -b);
        (gaussian(a - b, self.tt, self.gamma) * (bivariate(x, y, rho) - phi(x))
            + gaussian(a + b, self.tt, self.gamma) * bivariate(x_minus, y_minus, rho))
            / TWO_SQRT_PI
    }

    /// The derivative of [`de`](Self::de) (C++ `ddvv`).
    fn dde(&self, a: Real, b: Real) -> Real {
        let Self { s, p, tt, .. } = *self;
        let (x, y, rho) = self.e_limits(a, b);
        let (x_minus, y_minus, _) = self.e_limits(a, -b);
        // the limits' slopes, and the normal distribution of each limit given
        // the other
        let slope_x = (p / (2.0 * tt * (tt - p))).sqrt();
        let slope_y = (s / (2.0 * tt * (tt - s))).sqrt();
        let given_x = phi(-b * ((p - s) / (2.0 * p * s)).sqrt());
        let given_y = phi(a * ((p - s) / (2.0 * (tt - p) * (tt - s))).sqrt());

        let plus = gaussian(a - b, tt, self.gamma)
            * (-(a - b) / (2.0 * tt) * (bivariate(x, y, rho) - phi(x))
                - slope_x * density(x) * given_x
                + slope_y * density(y) * given_y);
        let minus = gaussian(a + b, tt, self.gamma)
            * (-(a + b) / (2.0 * tt) * bivariate(x_minus, y_minus, rho)
                + slope_x * density(x_minus) * given_x
                + slope_y * density(y_minus) * given_y);
        (plus + minus) / TWO_SQRT_PI
    }

    /// The limits of [`df`](Self::df).
    fn f_limits(&self, a: Real, b: Real) -> (Real, Real) {
        (
            (a + b * (self.tt - self.p)) / self.root_p,
            (a + b * (self.tt - self.s)) / self.root_s,
        )
    }

    /// C++ `dff`.
    fn df(&self, a: Real, b: Real) -> Real {
        let rho = self.rho[0];
        let (x, y) = self.f_limits(a, b);
        let (x_minus, y_minus) = self.f_limits(a, -b);
        let half = 0.5 * a * b;
        self.growth(b)
            * (half.exp() * bivariate(x, y, rho)
                + (-half).exp() * (bivariate(x_minus, y_minus, rho) - phi(x_minus)))
    }

    /// The derivative of [`df`](Self::df) (C++ `ddff`).
    fn ddf(&self, a: Real, b: Real) -> Real {
        let Self { s, p, tt, .. } = *self;
        let rho = self.rho[0];
        let (x, y) = self.f_limits(a, b);
        let (x_minus, y_minus) = self.f_limits(a, -b);
        let half = 0.5 * a * b;
        let given_x = phi(b * (p - s).sqrt() / SQRT_2);
        let given_y = phi(a * ((p - s) / (2.0 * (tt - p) * (tt - s))).sqrt());

        let plus = 0.5 * b * bivariate(x, y, rho)
            + density(x) * given_x / self.root_p
            + density(y) * given_y / self.root_s;
        let minus = -0.5 * b * (bivariate(x_minus, y_minus, rho) - phi(x_minus))
            - density(x_minus) * given_x / self.root_p
            + density(y_minus) * given_y / self.root_s;
        self.growth(b) * (half.exp() * plus + (-half).exp() * minus)
    }

    /// The limits and correlations of the two trivariate distributions of
    /// [`dl`](Self::dl).
    fn l_limits(&self, a: Real, b: Real, c: Real) -> [([Real; 3], [Real; 3]); 2] {
        let Self { s, p, tt, .. } = *self;
        let [r12, r13, r23] = self.rho;
        [
            (
                [
                    (a + b * (tt - p)) / self.root_p,
                    (a + b * (tt - s)) / self.root_s,
                    (a + b * tt + c) / self.root_t,
                ],
                [r12, r13, r23],
            ),
            (
                [
                    (a - b * (tt - p)) / self.root_p,
                    (-a + b * (tt - s)) / self.root_s,
                    (-a + b * tt + c) / self.root_t,
                ],
                [-r12, -r13, r23],
            ),
        ]
    }

    /// C++ `dll`.
    fn dl(&self, a: Real, b: Real, c: Real) -> Real {
        let [(limits, rho), (limits_minus, rho_minus)] = self.l_limits(a, b, c);
        let half = 0.5 * a * b;
        self.growth(b)
            * (half.exp() * trivariate(limits, rho)
                - (-half).exp() * trivariate(limits_minus, rho_minus))
    }

    /// The derivative of [`dl`](Self::dl) (C++ `ddll`).
    fn ddl(&self, a: Real, b: Real, c: Real) -> Real {
        let [(limits, rho), (limits_minus, rho_minus)] = self.l_limits(a, b, c);
        let half = 0.5 * a * b;
        let slopes = [1.0 / self.root_p, 1.0 / self.root_s, 1.0 / self.root_t];
        let along = |limits, rho, signs: [Real; 3]| {
            let gradient = trivariate_gradient(limits, rho);
            (0..3)
                .map(|i| signs[i] * slopes[i] * gradient[i])
                .sum::<Real>()
        };
        let plus = 0.5 * b * trivariate(limits, rho) + along(limits, rho, [1.0, 1.0, 1.0]);
        let minus = 0.5 * b * trivariate(limits_minus, rho_minus)
            - along(limits_minus, rho_minus, [1.0, -1.0, -1.0]);
        self.growth(b) * (half.exp() * plus + (-half).exp() * minus)
    }
}

/// The trivariate distribution with correlations `[r12, r13, r23]`.
fn trivariate([x1, x2, x3]: [Real; 3], [r12, r13, r23]: [Real; 3]) -> Real {
    TrivariateCumulativeNormalDistribution::new(r12, r13, r23)
        .map_or(Real::NAN, |d| d.value(x1, x2, x3))
}

/// The trivariate distribution's derivative with respect to each limit (C++
/// `derivn3`).
fn trivariate_gradient([x1, x2, x3]: [Real; 3], [r12, r13, r23]: [Real; 3]) -> [Real; 3] {
    // the other two variables given the first, with the first's correlations
    // to them and theirs
    let partial = |x: Real, (y, ry): (Real, Real), (z, rz): (Real, Real), ryz: Real| {
        let (sy, sz) = ((1.0 - ry * ry).sqrt(), (1.0 - rz * rz).sqrt());
        density(x)
            * bivariate(
                (y - ry * x) / sy,
                (z - rz * x) / sz,
                (ryz - ry * rz) / (sy * sz),
            )
    };
    [
        partial(x1, (x2, r12), (x3, r13), r23),
        partial(x2, (x1, r12), (x3, r23), r13),
        partial(x3, (x1, r13), (x2, r23), r12),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The derivatives against differences, for `gamma` zero and not: what
    /// shows C++'s slips.
    #[test]
    fn derivatives() {
        for gamma in [0.0, 0.4, -0.7] {
            let kernel = SecondKernel::new(0.013, 0.02, 0.05, gamma);
            let h = 1e-5;
            let check = |name: &str, f: &dyn Fn(Real) -> Real, df: &dyn Fn(Real) -> Real| {
                for a in [-0.21, -0.02, 0.05, 0.3] {
                    let expected = (f(a + h) - f(a - h)) / (2.0 * h);
                    let calculated = df(a);
                    assert!(
                        (calculated - expected).abs() < 1e-6 * expected.abs().max(1.0),
                        "{name}, gamma {gamma}, a {a}: {calculated} against {expected}"
                    );
                }
            };
            for b in [-0.15, 0.0, 0.08] {
                check("e", &|a| kernel.de(a, b), &|a| kernel.dde(a, b));
            }
            for b in [gamma - 1.0, gamma + 1.0] {
                check("f", &|a| kernel.df(a, b), &|a| kernel.ddf(a, b));
                for c in [0.0, 0.1] {
                    check("l", &|a| kernel.dl(a, b, c), &|a| kernel.ddl(a, b, c));
                }
            }
        }
    }
}
