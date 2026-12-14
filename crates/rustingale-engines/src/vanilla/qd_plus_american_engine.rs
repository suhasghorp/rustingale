//! QD+ American engine and the put-call-parity scaffolding it shares with the QD
//! fixed-point engine (`ql/pricingengines/vanilla/qdplusamericanengine.{hpp,cpp}`).

use std::cell::Cell;
use std::sync::Arc;

use rustingale_core::{
    OptionType, Payoff, QL_EPSILON, QL_MAX_REAL, QlError, Rate, Real, Result, Size,
    StrikedTypePayoff, Time, Volatility, close, close_enough, ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::array::Array;
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator, TanhSinhIntegral};
use rustingale_math::interpolations::{ChebyshevInterpolation, PointsType};
use rustingale_math::solvers1d::{Brent, DerivSolver1D, Newton, Ridder};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_time::ExerciseType;

use super::analytic_european_engine::expired_results;
use crate::BlackCalculator;

/// The market of an American option reduced to flat parameters
/// (`QdPutCallParityEngine::calculate`), then priced as a put through
/// `calculate_put` (a call by put-call symmetry). The value is floored at the
/// exercise value.
pub(crate) fn qd_put_call_parity_results(
    process: &GeneralizedBlackScholesProcess,
    option: &VanillaOption,
    calculate_put: impl Fn(Real, Real, Rate, Rate, Volatility, Time) -> Result<Real>,
) -> Result<OptionResults> {
    let exercise = option.exercise();
    ql_require!(
        exercise.exercise_type() == ExerciseType::American,
        "not an American option"
    );
    let payoff = option.payoff();
    let s = process.x0();
    ql_require!(s >= 0.0, "negative underlying given");
    let maturity = exercise.last_date()?;
    if maturity < process.risk_free_rate().reference_date() {
        return Ok(expired_results());
    }
    let t = process.time(maturity)?;
    if t <= 0.0 {
        // expiring today: only immediate exercise is left (C++ reports such an
        // option as expired, with value 0)
        return Ok(OptionResults::from_value(payoff.value(s)));
    }
    let k = payoff.strike();
    let r = -process.risk_free_rate().discount(maturity, false)?.ln() / t;
    let q = -process.dividend_yield().discount(maturity, false)?.ln() / t;
    let vol = process.black_volatility().black_vol_time(t, k, false)?;
    ql_require!(k >= 0.0, "zero or positive strike is required");
    ql_require!(vol >= 0.0, "zero or positive volatility is required");

    let value = match payoff.option_type() {
        OptionType::Put => put_with_edge_cases(s, k, r, q, vol, t, &calculate_put)?,
        OptionType::Call => put_with_edge_cases(k, s, q, r, vol, t, &calculate_put)?,
    };
    // the holder can always exercise
    Ok(OptionResults::from_value(value.max(payoff.value(s))))
}

/// `QdPutCallParityEngine::calculatePutWithEdgeCases`.
#[expect(clippy::many_single_char_names, reason = "the C++ notation")]
fn put_with_edge_cases(
    s: Real,
    k: Real,
    r: Rate,
    q: Rate,
    vol: Volatility,
    t: Time,
    calculate_put: &impl Fn(Real, Real, Rate, Rate, Volatility, Time) -> Result<Real>,
) -> Result<Real> {
    if close(k, 0.0) {
        return Ok(0.0);
    }
    if close(s, 0.0) {
        return Ok(k.max(k * (-r * t).exp()));
    }
    if r <= 0.0 && r <= q {
        return Ok(european_put(s, k, r, q, vol, t)?.max(0.0));
    }
    if close(vol, 0.0) {
        let intrinsic = |t: Real| (k * (-r * t).exp() - s * (-q * t).exp()).max(0.0);
        let npv0 = intrinsic(0.0);
        let npv_t = intrinsic(t);
        let extrem_t = if close_enough(r, q) {
            QL_MAX_REAL
        } else {
            (r * k / (q * s)).ln() / (r - q)
        };
        return Ok(if extrem_t > 0.0 && extrem_t < t {
            npv0.max(npv_t).max(intrinsic(extrem_t))
        } else {
            npv0.max(npv_t)
        });
    }
    calculate_put(s, k, r, q, vol, t)
}

/// Black value of a European put on flat parameters.
pub(crate) fn european_put(
    s: Real,
    k: Real,
    r: Rate,
    q: Rate,
    vol: Volatility,
    t: Time,
) -> Result<Real> {
    Ok(BlackCalculator::new(
        OptionType::Put,
        k,
        s * ((r - q) * t).exp(),
        vol * t.sqrt(),
        (-r * t).exp(),
    )?
    .value())
}

/// Integrand of the early-exercise premium of a put in `z = √t`, given the
/// exercise boundary as a Chebyshev interpolation of `ln(B/x_max)²`
/// (`detail::QdPlusAddOnValue`).
pub(crate) struct QdPlusAddOnValue<'a> {
    pub(crate) t: Time,
    pub(crate) s: Real,
    pub(crate) k: Real,
    pub(crate) r: Rate,
    pub(crate) q: Rate,
    pub(crate) vol: Volatility,
    pub(crate) x_max: Real,
    pub(crate) q_z: &'a ChebyshevInterpolation,
    n_cdf: CumulativeNormalDistribution,
}

impl<'a> QdPlusAddOnValue<'a> {
    #[expect(clippy::too_many_arguments, reason = "the C++ constructor's arguments")]
    pub(crate) fn new(
        t: Time,
        s: Real,
        k: Real,
        r: Rate,
        q: Rate,
        vol: Volatility,
        x_max: Real,
        q_z: &'a ChebyshevInterpolation,
    ) -> Self {
        Self {
            t,
            s,
            k,
            r,
            q,
            vol,
            x_max,
            q_z,
            n_cdf: CumulativeNormalDistribution::default(),
        }
    }

    /// The integrand at `z`; NaN if the boundary cannot be evaluated.
    pub(crate) fn value(&self, z: Real) -> Real {
        let t = z * z;
        let Ok(q_t) = self
            .q_z
            .value_with_extrapolation(2.0 * ((self.t - t).max(0.0) / self.t).sqrt() - 1.0, true)
        else {
            return f64::NAN;
        };
        let b_t = self.x_max * (-q_t.max(0.0).sqrt()).exp();
        let dr = (-self.r * t).exp();
        let dq = (-self.q * t).exp();
        let v = self.vol * t.sqrt();

        if v >= QL_EPSILON {
            if b_t > QL_EPSILON {
                let dp = (self.s * dq / (b_t * dr)).ln() / v + 0.5 * v;
                2.0 * z
                    * (self.r * self.k * dr * self.n_cdf.value(-dp + v)
                        - self.q * self.s * dq * self.n_cdf.value(-dp))
            } else {
                0.0
            }
        } else if close_enough(self.s * dq, b_t * dr) {
            z * (self.r * self.k * dr - self.q * self.s * dq)
        } else if b_t * dr > self.s * dq {
            2.0 * z * (self.r * self.k * dr - self.q * self.s * dq)
        } else {
            0.0
        }
    }

    /// The early-exercise premium, `∫₀^√T value(z) dz`.
    pub(crate) fn integrate(&self, integrator: &dyn Integrator) -> Result<Real> {
        let premium = integrator.integrate(&|z| self.value(z), 0.0, self.t.sqrt())?;
        ql_require!(
            !premium.is_nan(),
            "early exercise premium cannot be computed"
        );
        Ok(premium)
    }
}

/// Root-finding scheme for the QD+ exercise boundary
/// (`QdPlusAmericanEngine::SolverType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QdPlusSolverType {
    /// Brent's method.
    Brent,
    /// Newton's method.
    Newton,
    /// Ridder's method.
    Ridder,
    /// Halley's method (falls back to Brent if it does not converge).
    #[default]
    Halley,
    /// Super-Halley method (falls back to Brent if it does not converge).
    SuperHalley,
}

/// The QD+ boundary equation at time to maturity `tau`, with its first and
/// second derivatives in the spot (`QdPlusBoundaryEvaluator`).
struct QdPlusBoundaryEvaluator {
    tau: Time,
    k: Real,
    sigma2: Real,
    v: Real,
    r: Rate,
    q: Rate,
    dr: Real,
    dq: Real,
    lambda: Real,
    alpha: Real,
    beta: Real,
    x_max: Real,
    x_min: Real,
    n_cdf: CumulativeNormalDistribution,
    n_pdf: NormalDistribution,
}

/// Quantities of the boundary equation that depend on the spot.
struct BoundaryTerms {
    dp: Real,
    dm: Real,
    cdf_dp: Real,
    pdf_dp: Real,
    npv: Real,
    theta: Real,
    charm: Real,
}

impl QdPlusBoundaryEvaluator {
    #[expect(clippy::many_single_char_names, reason = "the C++ notation")]
    fn new(s: Real, k: Real, r: Rate, q: Rate, sigma: Volatility, tau: Time) -> Result<Self> {
        let sigma2 = sigma * sigma;
        let v = sigma * tau.sqrt();
        let dr = (-r * tau).exp();
        let dq = (-q * tau).exp();
        let ddr = if (r * tau).abs() > 1e-5 {
            r / (1.0 - dr)
        } else {
            1.0 / (tau * (1.0 - 0.5 * r * tau * (1.0 - r * tau / 3.0)))
        };
        let omega = 2.0 * (r - q) / sigma2;
        let root = ((omega - 1.0) * (omega - 1.0) + 8.0 * ddr / sigma2).sqrt();
        let lambda = 0.5 * (-(omega - 1.0) - root);
        let lambda_prime = 2.0 * ddr * ddr / (sigma2 * root);
        let alpha = 2.0 * dr / (sigma2 * (2.0 * lambda + omega - 1.0));
        let beta = alpha * (ddr + lambda_prime / (2.0 * lambda + omega - 1.0)) - lambda;
        let x_max = QdPlusAmericanEngine::x_max(k, r, q)?;
        let x_min = QL_EPSILON * 1e4 * f64::midpoint(k, s).min(x_max);
        Ok(Self {
            tau,
            k,
            sigma2,
            v,
            r,
            q,
            dr,
            dq,
            lambda,
            alpha,
            beta,
            x_max,
            x_min,
            n_cdf: CumulativeNormalDistribution::default(),
            n_pdf: NormalDistribution::default(),
        })
    }

    fn terms(&self, s: Real) -> BoundaryTerms {
        let s = s.max(QL_EPSILON);
        let dp = (s * self.dq / (self.k * self.dr)).ln() / self.v + 0.5 * self.v;
        let dm = dp - self.v;
        let cdf_dp = self.n_cdf.value(-dp);
        let cdf_dm = self.n_cdf.value(-dm);
        let pdf_dp = self.n_pdf.value(dp);
        BoundaryTerms {
            dp,
            dm,
            cdf_dp,
            pdf_dp,
            npv: self.dr * self.k * cdf_dm - s * self.dq * cdf_dp,
            theta: self.r * self.k * self.dr * cdf_dm
                - self.q * s * self.dq * cdf_dp
                - self.sigma2 * s / (2.0 * self.v) * self.dq * pdf_dp,
            charm: -self.dq
                * (pdf_dp * ((self.r - self.q) / self.v - dm / (2.0 * self.tau)) + self.q * cdf_dp),
        }
    }

    fn value(&self, s: Real) -> Real {
        let t = self.terms(s);
        if close_enough(self.k - s, t.npv) {
            (1.0 - self.dq * t.cdf_dp) * s + self.alpha * t.theta / self.dr
        } else {
            let c0 =
                -self.beta - self.lambda + self.alpha * t.theta / (self.dr * (self.k - s - t.npv));
            (1.0 - self.dq * t.cdf_dp) * s + (self.lambda + c0) * (self.k - s - t.npv)
        }
    }

    fn derivative(&self, s: Real) -> Real {
        let t = self.terms(s);
        1.0 - self.dq * t.cdf_dp
            + self.dq / self.v * t.pdf_dp
            + self.beta * (1.0 - self.dq * t.cdf_dp)
            + self.alpha / self.dr * t.charm
    }

    fn second_derivative(&self, s: Real) -> Real {
        let t = self.terms(s);
        let gamma = t.pdf_dp * self.dq / (self.v * s);
        let colour = gamma
            * (self.q + (self.r - self.q) * t.dp / self.v + (1.0 - t.dp * t.dm) / (2.0 * self.tau));
        self.dq * (t.pdf_dp / (s * self.v) - t.pdf_dp * t.dp / (s * self.v * self.v))
            + self.beta * gamma
            + self.alpha / self.dr * colour
    }
}

/// Bracketing solvers [`QdPlusAmericanEngine`] can fall back on.
#[derive(Clone, Copy)]
enum BracketSolver {
    Brent,
    Newton,
    Ridder,
}

/// QD+ approximation of the put exercise boundary (Li 2009), the part of
/// [`QdPlusAmericanEngine`] that needs no market.
///
/// The defaults are C++'s: 8 interpolation points, Halley's method, accuracy
/// 1e-6, and at most 100 evaluations for Brent, Newton and Ridder, 10 for the
/// Halley methods.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct QdPlusBoundary {
    interpolation_points: Size,
    solver: QdPlusSolverType,
    eps: Real,
    max_iter: Option<Size>,
}

impl Default for QdPlusBoundary {
    fn default() -> Self {
        Self {
            interpolation_points: 8,
            solver: QdPlusSolverType::Halley,
            eps: 1e-6,
            max_iter: None,
        }
    }
}

impl QdPlusBoundary {
    /// Number of Chebyshev nodes of the boundary interpolation.
    #[must_use]
    pub const fn with_interpolation_points(mut self, interpolation_points: Size) -> Self {
        self.interpolation_points = interpolation_points;
        self
    }

    /// Root-finding scheme.
    #[must_use]
    pub const fn with_solver(mut self, solver: QdPlusSolverType) -> Self {
        self.solver = solver;
        self
    }

    /// Accuracy of the boundary and of the premium integration.
    #[must_use]
    pub const fn with_eps(mut self, eps: Real) -> Self {
        self.eps = eps;
        self
    }

    /// Maximum number of boundary-equation evaluations.
    #[must_use]
    pub const fn with_max_iter(mut self, max_iter: Size) -> Self {
        self.max_iter = Some(max_iter);
        self
    }

    /// Maximum number of evaluations (C++ default depends on the solver).
    pub const fn max_iter(&self) -> Size {
        match self.max_iter {
            Some(max_iter) => max_iter,
            None => match self.solver {
                QdPlusSolverType::Brent | QdPlusSolverType::Newton | QdPlusSolverType::Ridder => {
                    100
                }
                QdPlusSolverType::Halley | QdPlusSolverType::SuperHalley => 10,
            },
        }
    }

    /// The put exercise boundary at time to maturity `tau`, with the number of
    /// boundary-equation evaluations it took
    /// (`QdPlusAmericanEngine::putExerciseBoundaryAtTau`).
    ///
    /// # Errors
    /// Returns an error if the root search fails.
    #[expect(clippy::too_many_arguments, reason = "the C++ signature")]
    #[expect(clippy::many_single_char_names, reason = "the C++ notation")]
    pub fn put_exercise_boundary_at_tau(
        &self,
        s: Real,
        k: Real,
        r: Rate,
        q: Rate,
        vol: Volatility,
        _t: Time,
        tau: Time,
    ) -> Result<(Size, Real)> {
        if tau < QL_EPSILON {
            return Ok((0, QdPlusAmericanEngine::x_max(k, r, q)?));
        }
        let eval = QdPlusBoundaryEvaluator::new(s, k, r, q, vol, tau)?;
        let evaluations = Cell::new(0);
        let x = match self.solver {
            QdPlusSolverType::Brent => self.build_in_solver(
                &eval,
                &evaluations,
                BracketSolver::Brent,
                s,
                self.max_iter(),
                None,
            )?,
            QdPlusSolverType::Newton => self.build_in_solver(
                &eval,
                &evaluations,
                BracketSolver::Newton,
                s,
                self.max_iter(),
                None,
            )?,
            QdPlusSolverType::Ridder => self.build_in_solver(
                &eval,
                &evaluations,
                BracketSolver::Ridder,
                s,
                self.max_iter(),
                None,
            )?,
            QdPlusSolverType::Halley | QdPlusSolverType::SuperHalley => {
                let mut x = eval.x_max;
                let mut fx;
                let mut converged;
                loop {
                    let x_old = x;
                    evaluations.set(evaluations.get() + 1);
                    fx = eval.value(x);
                    let f_prime = eval.derivative(x);
                    let lf = fx * eval.second_derivative(x) / (f_prime * f_prime);
                    let step = if self.solver == QdPlusSolverType::Halley {
                        1.0 / (1.0 - 0.5 * lf) * fx / f_prime
                    } else {
                        (1.0 + 0.5 * lf / (1.0 - lf)) * fx / f_prime
                    };
                    x = eval.x_min.max(x - step);
                    converged = (x - x_old).abs() < 0.5 * self.eps;
                    if converged || evaluations.get() >= self.max_iter() {
                        break;
                    }
                }
                if !converged && !close(fx.abs(), 0.0) {
                    x = self.build_in_solver(
                        &eval,
                        &evaluations,
                        BracketSolver::Brent,
                        s,
                        10 * self.max_iter(),
                        Some(x),
                    )?;
                }
                x
            }
        };
        Ok((evaluations.get(), x))
    }

    /// `QdPlusAmericanEngine::buildInSolver`: brackets the root above `x_min`
    /// and solves with `solver`.
    fn build_in_solver(
        &self,
        eval: &QdPlusBoundaryEvaluator,
        evaluations: &Cell<Size>,
        solver: BracketSolver,
        s: Real,
        max_iter: Size,
        guess: Option<Real>,
    ) -> Result<Real> {
        let f = |x: Real| {
            evaluations.set(evaluations.get() + 1);
            eval.value(x)
        };
        let fx_min = f(eval.x_min);
        let mut x_max = f64::midpoint(eval.x_max, s).max(eval.x_max);
        while f(x_max) * fx_min > 0.0 && evaluations.get() < self.max_iter() {
            x_max *= 2.0;
        }
        let mut guess = guess.unwrap_or_else(|| f64::midpoint(x_max, s));
        if guess >= x_max {
            guess = next_toward(x_max, false);
        } else if guess <= eval.x_min {
            guess = next_toward(eval.x_min, true);
        }
        match solver {
            BracketSolver::Brent => {
                let mut solver = Brent::default();
                solver.set_max_evaluations(max_iter);
                solver.set_lower_bound(eval.x_min);
                solver.solve_with_bracket(f, self.eps, guess, eval.x_min, x_max)
            }
            BracketSolver::Ridder => {
                let mut solver = Ridder::default();
                solver.set_max_evaluations(max_iter);
                solver.set_lower_bound(eval.x_min);
                solver.solve_with_bracket(f, self.eps, guess, eval.x_min, x_max)
            }
            BracketSolver::Newton => {
                let mut solver = Newton::default();
                DerivSolver1D::set_max_evaluations(&mut solver, max_iter);
                DerivSolver1D::set_lower_bound(&mut solver, eval.x_min);
                DerivSolver1D::solve_with_bracket(
                    &solver,
                    (f, |x: Real| eval.derivative(x)),
                    self.eps,
                    guess,
                    eval.x_min,
                    x_max,
                )
            }
        }
    }

    /// The put exercise boundary over `[0, T]` as a Chebyshev interpolation of
    /// `ln(B(τ)/x_max)²` in `z = 2√(τ/T) - 1`
    /// (`QdPlusAmericanEngine::getPutExerciseBoundary`).
    ///
    /// # Errors
    /// Returns an error if the boundary cannot be computed at a node.
    #[expect(clippy::many_single_char_names, reason = "the C++ notation")]
    pub fn put_exercise_boundary(
        &self,
        s: Real,
        k: Real,
        r: Rate,
        q: Rate,
        vol: Volatility,
        t: Time,
    ) -> Result<ChebyshevInterpolation> {
        let x_max = QdPlusAmericanEngine::x_max(k, r, q)?;
        let nodes = ChebyshevInterpolation::compute_nodes(
            self.interpolation_points,
            PointsType::SecondKind,
        )?;
        let mut y = Array::new(nodes.len());
        for (i, &z) in nodes.iter().enumerate() {
            let tau = 0.25 * t * (1.0 + z) * (1.0 + z);
            let boundary = self
                .put_exercise_boundary_at_tau(s, k, r, q, vol, t, tau)?
                .1;
            y[i] = (boundary / x_max).ln().powi(2);
        }
        ChebyshevInterpolation::from_values(&y, PointsType::SecondKind)
    }

    /// `QdPlusAmericanEngine::calculatePut`.
    #[expect(clippy::many_single_char_names, reason = "the C++ notation")]
    fn calculate_put(
        &self,
        s: Real,
        k: Real,
        r: Rate,
        q: Rate,
        vol: Volatility,
        t: Time,
    ) -> Result<Real> {
        ql_require!(
            !(r < 0.0 && q < r),
            "double-boundary case q<r<0 for a put option is given"
        );
        let q_z = self.put_exercise_boundary(s, k, r, q, vol, t)?;
        let x_max = QdPlusAmericanEngine::x_max(k, r, q)?;
        let add_on_value = QdPlusAddOnValue::new(t, s, k, r, q, vol, x_max, &q_z);
        // C++ uses tanh-sinh when Boost provides it, as current Boost does
        let add_on = add_on_value.integrate(&TanhSinhIntegral::new(
            self.eps,
            15,
            rustingale_core::QL_MIN_POSITIVE_REAL * 4.0,
        )?)?;
        ql_require!(
            add_on > -10.0 * self.eps,
            "negative early exercise value {add_on}"
        );
        Ok(european_put(s, k, r, q, vol, t)?.max(0.0) + add_on.max(0.0))
    }
}

/// Prices American options with the QD+ approximation of the exercise boundary
/// (Li 2009) and the integral representation of the early-exercise premium
/// (`QuantLib::QdPlusAmericanEngine`).
///
/// Calls are priced as puts through put-call symmetry; the value is floored at
/// the exercise value. Value only. The double-boundary case `q < r < 0` for a
/// put is rejected.
#[derive(Debug, Clone)]
pub struct QdPlusAmericanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    boundary: QdPlusBoundary,
}

impl QdPlusAmericanEngine {
    /// Engine for `process` with C++'s defaults.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Self {
        Self {
            process,
            boundary: QdPlusBoundary::default(),
        }
    }

    /// Boundary approximation settings.
    #[must_use]
    pub const fn with_boundary(mut self, boundary: QdPlusBoundary) -> Self {
        self.boundary = boundary;
        self
    }

    /// The upper limit of the put exercise boundary, from Table 2 of Andersen and
    /// Lake (2021) (`QdPlusAmericanEngine::xMax`); 0 where the put is European.
    ///
    /// # Errors
    /// Returns an error for NaN rates.
    #[expect(
        clippy::if_same_then_else,
        reason = "one branch per row of the paper's table"
    )]
    pub fn x_max(k: Real, r: Rate, q: Rate) -> Result<Real> {
        Ok(if r > 0.0 && q > 0.0 {
            k * (r / q).min(1.0)
        } else if r > 0.0 && q <= 0.0 {
            k
        } else if r == 0.0 && q < 0.0 {
            k
        } else if r == 0.0 && q >= 0.0 {
            // European
            0.0
        } else if r < 0.0 && q >= 0.0 {
            // European
            0.0
        } else if r < 0.0 && q < r {
            // double boundary
            k
        } else if r < 0.0 && r <= q && q < 0.0 {
            // European
            0.0
        } else {
            return Err(QlError::InvalidArgument(format!(
                "x_max: no case for r={r}, q={q}"
            )));
        })
    }
}

impl PricingEngine<VanillaOption> for QdPlusAmericanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        qd_put_call_parity_results(&self.process, option, |s, k, r, q, vol, t| {
            self.boundary.calculate_put(s, k, r, q, vol, t)
        })
    }
}

/// Gauss-Lobatto integration as C++ uses it without Boost's tanh-sinh
/// (`GaussLobattoIntegral(100000, QL_MAX_REAL, 0.1 eps)`).
///
/// # Errors
/// Returns an error if `eps` is not positive.
pub fn qd_gauss_lobatto_integrator(eps: Real) -> Result<GaussLobattoIntegral> {
    GaussLobattoIntegral::new(100_000, QL_MAX_REAL, Some(0.1 * eps), true)
}

/// The next representable number after `x` toward `+∞` (`up`) or `-∞`
/// (C++ `std::nextafter`; `f64::next_up`/`next_down` need Rust 1.86).
fn next_toward(x: Real, up: bool) -> Real {
    if x.is_nan() || (x.is_infinite() && (x > 0.0) == up) {
        return x;
    }
    if x == 0.0 {
        let tiny = f64::from_bits(1);
        return if up { tiny } else { -tiny };
    }
    let bits = x.to_bits();
    f64::from_bits(if (x > 0.0) == up { bits + 1 } else { bits - 1 })
}
