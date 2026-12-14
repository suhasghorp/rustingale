//! QD+ fixed-point American engine of Andersen, Lake and Offengenden
//! (`ql/pricingengines/vanilla/qdfpamericanengine.{hpp,cpp}`).

use std::fmt;
use std::sync::Arc;

use rustingale_core::{
    QL_EPSILON, QL_MIN_POSITIVE_REAL, Rate, Real, Result, Size, Time, Volatility, close_enough,
    ql_require,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::array::Array;
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::integrals::{GaussLegendreIntegrator, Integrator, TanhSinhIntegral};
use rustingale_math::interpolations::ChebyshevInterpolation;
use rustingale_models::processes::GeneralizedBlackScholesProcess;

use super::qd_plus_american_engine::{
    QdPlusAddOnValue, QdPlusAmericanEngine, QdPlusBoundary, QdPlusSolverType, european_put,
    qd_put_call_parity_results,
};

/// Integration and iteration settings of [`QdFpAmericanEngine`]
/// (`QuantLib::QdFpIterationScheme` and its implementations).
///
/// One partial Jacobi-Newton step is followed by `m - 1` naive fixed-point
/// steps on a boundary interpolated at `n` Chebyshev nodes. The fixed-point
/// integrals and the final premium integral each use their own integrator;
/// a Gauss-Legendre fixed-point integrator is evaluated directly on its nodes.
#[derive(Clone)]
pub struct QdFpIterationScheme {
    chebyshev_nodes: Size,
    naive_fixed_point_steps: Size,
    fixed_point_integrator: Arc<dyn Integrator>,
    /// Nodes and weights of a Gauss-Legendre fixed-point integrator.
    legendre_nodes: Option<(Array, Array)>,
    exercise_boundary_integrator: Arc<dyn Integrator>,
}

impl fmt::Debug for QdFpIterationScheme {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("QdFpIterationScheme")
            .field("chebyshev_nodes", &self.chebyshev_nodes)
            .field("naive_fixed_point_steps", &self.naive_fixed_point_steps)
            .field("legendre", &self.legendre_nodes.is_some())
            .finish_non_exhaustive()
    }
}

/// C++ `TanhSinhIntegral(eps)`.
fn tanh_sinh(eps: Real) -> Result<TanhSinhIntegral> {
    TanhSinhIntegral::new(eps, 15, QL_MIN_POSITIVE_REAL * 4.0)
}

impl QdFpIterationScheme {
    /// Gauss-Legendre of order `l` in every fixed-point step and of order `p` for
    /// the premium; `m` steps; `n` Chebyshev nodes (`QdFpLegendreScheme`).
    ///
    /// # Errors
    /// Returns an error if `m` or `n` is zero or a quadrature cannot be built.
    pub fn legendre(l: Size, m: Size, n: Size, p: Size) -> Result<Self> {
        let premium: Arc<dyn Integrator> = Arc::new(GaussLegendreIntegrator::new(p)?);
        Self::legendre_with_premium(l, m, n, premium)
    }

    /// Gauss-Legendre of order `l` in every fixed-point step and tanh-sinh with
    /// accuracy `eps` for the premium (`QdFpLegendreTanhSinhScheme`).
    ///
    /// # Errors
    /// Returns an error if `m` or `n` is zero or an integrator cannot be built.
    pub fn legendre_tanh_sinh(l: Size, m: Size, n: Size, eps: Real) -> Result<Self> {
        let premium: Arc<dyn Integrator> = Arc::new(tanh_sinh(eps)?);
        Self::legendre_with_premium(l, m, n, premium)
    }

    fn legendre_with_premium(
        l: Size,
        m: Size,
        n: Size,
        premium: Arc<dyn Integrator>,
    ) -> Result<Self> {
        ql_require!(m > 0, "at least one fixed point iteration step is needed");
        ql_require!(n > 0, "at least one interpolation point is needed");
        let legendre = GaussLegendreIntegrator::new(l)?;
        let quadrature = legendre.get_integration();
        let nodes = (quadrature.x().clone(), quadrature.weights().clone());
        Ok(Self {
            chebyshev_nodes: n,
            naive_fixed_point_steps: m - 1,
            fixed_point_integrator: Arc::new(legendre),
            legendre_nodes: Some(nodes),
            exercise_boundary_integrator: premium,
        })
    }

    /// Tanh-sinh with accuracy `eps` everywhere (`QdFpTanhSinhIterationScheme`).
    ///
    /// # Errors
    /// Returns an error if `m` is zero or the integrator cannot be built.
    pub fn tanh_sinh(m: Size, n: Size, eps: Real) -> Result<Self> {
        let integrator: Arc<dyn Integrator> = Arc::new(tanh_sinh(eps)?);
        Self::custom(m, n, Arc::clone(&integrator), integrator)
    }

    /// Any integrators: `fixed_point` within the iteration, `exercise_boundary`
    /// for the premium (a user-defined C++ `QdFpIterationScheme`).
    ///
    /// # Errors
    /// Returns an error if `m` is zero.
    pub fn custom(
        m: Size,
        n: Size,
        fixed_point: Arc<dyn Integrator>,
        exercise_boundary: Arc<dyn Integrator>,
    ) -> Result<Self> {
        ql_require!(m > 0, "at least one fixed point iteration step is needed");
        Ok(Self {
            chebyshev_nodes: n,
            naive_fixed_point_steps: m - 1,
            fixed_point_integrator: fixed_point,
            legendre_nodes: None,
            exercise_boundary_integrator: exercise_boundary,
        })
    }

    /// `QdFpAmericanEngine::fastScheme`: Legendre `(7, 2, 7, 27)`.
    ///
    /// # Errors
    /// Returns an error if a quadrature cannot be built.
    pub fn fast() -> Result<Self> {
        Self::legendre(7, 2, 7, 27)
    }

    /// `QdFpAmericanEngine::accurateScheme`: Legendre-tanh-sinh `(25, 5, 13, 1e-8)`.
    ///
    /// # Errors
    /// Returns an error if an integrator cannot be built.
    pub fn accurate() -> Result<Self> {
        Self::legendre_tanh_sinh(25, 5, 13, 1e-8)
    }

    /// `QdFpAmericanEngine::highPrecisionScheme`: tanh-sinh `(10, 30, 1e-10)`.
    ///
    /// # Errors
    /// Returns an error if the integrator cannot be built.
    pub fn high_precision() -> Result<Self> {
        Self::tanh_sinh(10, 30, 1e-10)
    }

    /// Number of Chebyshev nodes of the exercise boundary.
    pub const fn number_of_chebyshev_interpolation_nodes(&self) -> Size {
        self.chebyshev_nodes
    }

    /// Number of naive (Richardson) fixed-point steps.
    pub const fn number_of_naive_fixed_point_steps(&self) -> Size {
        self.naive_fixed_point_steps
    }

    /// Number of partial Jacobi-Newton steps (always 1).
    pub const fn number_of_jacobi_newton_fixed_point_steps(&self) -> Size {
        1
    }

    /// Integrator of the fixed-point equation.
    pub fn fixed_point_integrator(&self) -> &dyn Integrator {
        self.fixed_point_integrator.as_ref()
    }

    /// Integrator of the early-exercise premium.
    pub fn exercise_boundary_to_price_integrator(&self) -> &dyn Integrator {
        self.exercise_boundary_integrator.as_ref()
    }
}

/// Fixed-point form of the boundary equation (`QdFpAmericanEngine::FixedPointEquation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum QdFpFixedPointEquation {
    /// FP-A of Andersen, Lake and Offengenden.
    FpA,
    /// FP-B of Andersen, Lake and Offengenden.
    FpB,
    /// FP-A if `|r - q| < 0.001`, FP-B otherwise.
    #[default]
    Auto,
}

/// `1/√(2π)`.
const INV_SQRT_2PI: Real = 0.398_942_280_401_432_7;

/// The fixed-point equation `B = f(τ, B)` with its numerator `N`, denominator
/// `D` and their derivatives in `B` (`DqFpEquation_A`, `DqFpEquation_B`).
struct DqFpEquation<'a> {
    form_a: bool,
    k: Real,
    r: Rate,
    q: Rate,
    vol: Volatility,
    integrator: &'a dyn Integrator,
    legendre: Option<&'a (Array, Array)>,
    n_pdf: NormalDistribution,
    n_cdf: CumulativeNormalDistribution,
}

impl DqFpEquation<'_> {
    fn d(&self, t: Time, z: Real) -> (Real, Real) {
        let v = self.vol * t.sqrt();
        let m = (z.ln() + (self.r - self.q) * t) / v + 0.5 * v;
        (m, m - v)
    }

    /// `(N, D, f)` at `(τ, b)` for the boundary `boundary`.
    fn f(&self, tau: Time, b: Real, boundary: &dyn Fn(Time) -> Real) -> Result<(Real, Real, Real)> {
        if self.form_a {
            self.f_a(tau, b, boundary)
        } else {
            self.f_b(tau, b, boundary)
        }
    }

    /// `(N', D')` at `(τ, b)`.
    fn nd_dd(&self, tau: Time, b: Real) -> (Real, Real) {
        if self.form_a {
            self.nd_dd_a(tau, b)
        } else {
            let (dp, dm) = self.d(tau, b / self.k);
            let denominator = b * self.vol * tau.sqrt();
            (
                self.n_pdf.value(dm) / denominator,
                self.n_pdf.value(dp) / denominator,
            )
        }
    }

    /// Value of the fixed point when `τ` vanishes, given whether `b` lies at,
    /// above or below the strike.
    fn limit_value(&self, alpha: Real, at_or_above: bool) -> Real {
        if at_or_above {
            alpha
        } else if close_enough(self.q, 0.0) {
            alpha * self.r * (if self.q < 0.0 { -1.0 } else { 1.0 }) / QL_EPSILON
        } else {
            alpha * self.r / self.q
        }
    }

    fn f_a(
        &self,
        tau: Time,
        b: Real,
        boundary: &dyn Fn(Time) -> Real,
    ) -> Result<(Real, Real, Real)> {
        let (k, r, q, vol) = (self.k, self.r, self.q, self.vol);
        let v = vol * tau.sqrt();
        let (n, d) = if tau < QL_EPSILON * QL_EPSILON {
            if close_enough(b, k) {
                let n = INV_SQRT_2PI / v;
                (n, n + 0.5)
            } else {
                (0.0, if b > k { 1.0 } else { 0.0 })
            }
        } else {
            let stv = tau.sqrt() / vol;
            let (k12, k3) = if let Some((x_i, w_i)) = self.legendre {
                let mut k12 = 0.0;
                let mut k3 = 0.0;
                for i in (0..x_i.len()).rev() {
                    let y = x_i[i];
                    let m = 0.25 * tau * (1.0 + y) * (1.0 + y);
                    let (dp, dm) = self.d(m, b / boundary(tau - m));
                    k12 += w_i[i]
                        * (q * tau - q * m).exp()
                        * (0.5 * tau * (y + 1.0) * self.n_cdf.value(dp)
                            + stv * self.n_pdf.value(dp));
                    k3 += w_i[i] * stv * (r * tau - r * m).exp() * self.n_pdf.value(dm);
                }
                (k12, k3)
            } else {
                let at_start = |y: Real, df: Real, m: Real| -> Option<Real> {
                    (y <= 5.0 * QL_EPSILON - 1.0).then(|| {
                        if close_enough(b, boundary(tau - m)) {
                            df * stv * INV_SQRT_2PI
                        } else {
                            0.0
                        }
                    })
                };
                let k12 = self.integrator.integrate(
                    &|y| {
                        let m = 0.25 * tau * (1.0 + y) * (1.0 + y);
                        let df = (q * tau - q * m).exp();
                        at_start(y, df, m).unwrap_or_else(|| {
                            let dp = self.d(m, b / boundary(tau - m)).0;
                            df * (0.5 * tau * (y + 1.0) * self.n_cdf.value(dp)
                                + stv * self.n_pdf.value(dp))
                        })
                    },
                    -1.0,
                    1.0,
                )?;
                let k3 = self.integrator.integrate(
                    &|y| {
                        let m = 0.25 * tau * (1.0 + y) * (1.0 + y);
                        let df = (r * tau - r * m).exp();
                        at_start(y, df, m).unwrap_or_else(|| {
                            df * stv * self.n_pdf.value(self.d(m, b / boundary(tau - m)).1)
                        })
                    },
                    -1.0,
                    1.0,
                )?;
                (k12, k3)
            };
            let (dp, dm) = self.d(tau, b / k);
            (
                self.n_pdf.value(dm) / v + r * k3,
                self.n_pdf.value(dp) / v + self.n_cdf.value(dp) + q * k12,
            )
        };

        let alpha = k * (-(r - q) * tau).exp();
        let fv = if tau < QL_EPSILON * QL_EPSILON {
            if close_enough(b, k) {
                alpha
            } else if b > k {
                0.0
            } else {
                self.limit_value(alpha, false)
            }
        } else {
            alpha * n / d
        };
        Ok((n, d, fv))
    }

    fn nd_dd_a(&self, tau: Time, b: Real) -> (Real, Real) {
        let (r, q, vol) = (self.r, self.q, self.vol);
        if tau < QL_EPSILON * QL_EPSILON {
            if close_enough(b, self.k) {
                let sq_tau = tau.sqrt();
                let vol2 = vol * vol;
                let dd = INV_SQRT_2PI
                    * (-(0.5 * vol2 + r - q) / (b * vol * vol2 * sq_tau)
                        + 1.0 / (b * vol * sq_tau));
                let nd = INV_SQRT_2PI * (-0.5 * vol2 + r - q) / (b * vol * vol2 * sq_tau);
                (nd, dd)
            } else {
                (0.0, 0.0)
            }
        } else {
            let (dp, dm) = self.d(tau, b / self.k);
            let dd = -self.n_pdf.value(dp) * dp / (b * vol * vol * tau)
                + self.n_pdf.value(dp) / (b * vol * tau.sqrt());
            let nd = -self.n_pdf.value(dm) * dm / (b * vol * vol * tau);
            (nd, dd)
        }
    }

    fn f_b(
        &self,
        tau: Time,
        b: Real,
        boundary: &dyn Fn(Time) -> Real,
    ) -> Result<(Real, Real, Real)> {
        let (k, r, q) = (self.k, self.r, self.q);
        let (n, d) = if tau < QL_EPSILON * QL_EPSILON {
            if close_enough(b, k) {
                (0.5, 0.5)
            } else if b < k {
                (0.0, 0.0)
            } else {
                (1.0, 1.0)
            }
        } else {
            let (ni, di) = if let Some((x_i, w_i)) = self.legendre {
                let c = 0.5 * tau;
                let mut ni = 0.0;
                let mut di = 0.0;
                for i in (0..x_i.len()).rev() {
                    let u = c * x_i[i] + c;
                    let (dp, dm) = self.d(tau - u, b / boundary(u));
                    ni += w_i[i] * (r * u).exp() * self.n_cdf.value(dm);
                    di += w_i[i] * (q * u).exp() * self.n_cdf.value(dp);
                }
                (ni * c, di * c)
            } else {
                let at_end = |u: Real, df: Real| -> Option<Real> {
                    (u >= tau * (1.0 - 5.0 * QL_EPSILON)).then(|| {
                        let b_u = boundary(u);
                        if close_enough(b, b_u) {
                            0.5 * df
                        } else {
                            df * (if b < b_u { 0.0 } else { 1.0 })
                        }
                    })
                };
                let ni = self.integrator.integrate(
                    &|u| {
                        let df = (r * u).exp();
                        at_end(u, df).unwrap_or_else(|| {
                            df * self.n_cdf.value(self.d(tau - u, b / boundary(u)).1)
                        })
                    },
                    0.0,
                    tau,
                )?;
                let di = self.integrator.integrate(
                    &|u| {
                        let df = (q * u).exp();
                        at_end(u, df).unwrap_or_else(|| {
                            df * self.n_cdf.value(self.d(tau - u, b / boundary(u)).0)
                        })
                    },
                    0.0,
                    tau,
                )?;
                (ni, di)
            };
            let (dp, dm) = self.d(tau, b / k);
            (self.n_cdf.value(dm) + r * ni, self.n_cdf.value(dp) + q * di)
        };

        let alpha = k * (-(r - q) * tau).exp();
        let fv = if tau < QL_EPSILON * QL_EPSILON {
            self.limit_value(alpha, close_enough(b, k) || b > k)
        } else {
            alpha * n / d
        };
        Ok((n, d, fv))
    }
}

/// Prices American options with the QD+ fixed-point method of Andersen, Lake
/// and Offengenden (2015), extended to negative rates by Andersen and Lake
/// (2021) (`QuantLib::QdFpAmericanEngine`).
///
/// The QD+ boundary seeds a fixed-point iteration on the exercise boundary;
/// the premium is integrated from the result. Calls are priced as puts through
/// put-call symmetry; the value is floored at the exercise value. Value only.
/// The double-boundary case `q < r < 0` for a put is rejected.
#[derive(Debug, Clone)]
pub struct QdFpAmericanEngine {
    process: Arc<GeneralizedBlackScholesProcess>,
    scheme: QdFpIterationScheme,
    equation: QdFpFixedPointEquation,
}

impl QdFpAmericanEngine {
    /// Engine for `process` with C++'s defaults: the accurate scheme and the
    /// automatic choice of equation.
    ///
    /// # Errors
    /// Returns an error if the default scheme cannot be built.
    pub fn new(process: Arc<GeneralizedBlackScholesProcess>) -> Result<Self> {
        Ok(Self {
            process,
            scheme: QdFpIterationScheme::accurate()?,
            equation: QdFpFixedPointEquation::Auto,
        })
    }

    /// Iteration and integration scheme.
    #[must_use]
    pub fn with_scheme(mut self, scheme: QdFpIterationScheme) -> Self {
        self.scheme = scheme;
        self
    }

    /// Fixed-point equation.
    #[must_use]
    pub const fn with_equation(mut self, equation: QdFpFixedPointEquation) -> Self {
        self.equation = equation;
        self
    }

    /// `QdFpAmericanEngine::calculatePut`.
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
        let x_max = QdPlusAmericanEngine::x_max(k, r, q)?;
        let n = self.scheme.number_of_chebyshev_interpolation_nodes();
        let mut interp = QdPlusBoundary::default()
            .with_interpolation_points(n + 1)
            .with_solver(QdPlusSolverType::Halley)
            .with_eps(1e-8)
            .put_exercise_boundary(s, k, r, q, vol, t)?;

        let x: Vec<Real> = interp
            .nodes()
            .iter()
            .map(|z| 0.5 * t.sqrt() * (1.0 + z))
            .collect();
        let h = |fv: Real| (fv / x_max).ln().powi(2);

        let form_a = self.equation == QdFpFixedPointEquation::FpA
            || (self.equation == QdFpFixedPointEquation::Auto && (r - q).abs() < 0.001);
        let eqn = DqFpEquation {
            form_a,
            k,
            r,
            q,
            vol,
            integrator: self.scheme.fixed_point_integrator(),
            legendre: self.scheme.legendre_nodes.as_ref(),
            n_pdf: NormalDistribution::default(),
            n_cdf: CumulativeNormalDistribution::default(),
        };

        let mut y = Array::new(x.len());
        for _ in 0..self.scheme.number_of_jacobi_newton_fixed_point_steps() {
            {
                let boundary = boundary_fn(&interp, x_max, t);
                for i in 1..x.len() {
                    let tau = x[i] * x[i];
                    let b = boundary(tau);
                    let (big_n, big_d, fv) = eqn.f(tau, b, &boundary)?;
                    y[i] = if tau < QL_EPSILON {
                        h(fv)
                    } else {
                        let (nd, dd) = eqn.nd_dd(tau, b);
                        let fd = k
                            * (-(r - q) * tau).exp()
                            * (nd / big_d - dd * big_n / (big_d * big_d));
                        h(b - (fv - b) / (fd - 1.0))
                    };
                }
            }
            interp.update_y(&y)?;
        }
        for _ in 0..self.scheme.number_of_naive_fixed_point_steps() {
            {
                let boundary = boundary_fn(&interp, x_max, t);
                for i in 1..x.len() {
                    let tau = x[i] * x[i];
                    y[i] = h(eqn.f(tau, boundary(tau), &boundary)?.2);
                }
            }
            interp.update_y(&y)?;
        }

        let add_on = QdPlusAddOnValue::new(t, s, k, r, q, vol, x_max, &interp)
            .integrate(self.scheme.exercise_boundary_to_price_integrator())?;
        Ok(european_put(s, k, r, q, vol, t)?.max(0.0) + add_on.max(0.0))
    }
}

/// The exercise boundary `B(τ)` from its interpolation; NaN if it cannot be
/// evaluated.
fn boundary_fn(
    interp: &ChebyshevInterpolation,
    x_max: Real,
    t: Time,
) -> impl Fn(Time) -> Real + '_ {
    move |tau: Time| {
        let z = 2.0 * (tau.abs() / t).sqrt() - 1.0;
        interp
            .value_with_extrapolation(z, true)
            .map_or(f64::NAN, |v| x_max * (-v.max(0.0).sqrt()).exp())
    }
}

impl PricingEngine<VanillaOption> for QdFpAmericanEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        qd_put_call_parity_results(&self.process, option, |s, k, r, q, vol, t| {
            self.calculate_put(s, k, r, q, vol, t)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::INV_SQRT_2PI;
    use std::f64::consts::PI;

    #[test]
    fn inv_sqrt_2pi() {
        assert!((INV_SQRT_2PI - 1.0 / (2.0 * PI).sqrt()).abs() < 1e-16);
    }
}
