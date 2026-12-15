//! Fourier pricer of the rough Heston model
//! (`ql/pricingengines/vanilla/analyticroughhestonengine.{hpp,cpp}`).

use std::cell::RefCell;
use std::sync::{Arc, PoisonError, RwLock};

use num_complex::Complex64;
use rustingale_core::constants::M_PI;
use rustingale_core::{OptionType, Quote, Real, Result, Size, Time, ql_require};
use rustingale_math::ode::{
    FractionalAdamsComplexWorkspace, FractionalAdamsPlan, FractionalKernelApproximation,
    RiemannLiouvilleWeights,
};
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::Date;

use super::analytic_pricers::{FourierIntegration, andersen_piterbarg_integration_limit};
use super::heston_model_helper::HestonOptionPricer;
use super::rough_heston_model::RoughHestonModel;

const I: Complex64 = Complex64::new(0.0, 1.0);

/// How the fractional Riccati equation of the rough Heston model is solved
/// (`QuantLib::AnalyticRoughHestonEngine::Approximation`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum RiccatiApproximation {
    /// The predictor-corrector scheme of Diethelm, Ford and Freed: the
    /// reference, at a cost quadratic in the number of time steps.
    #[default]
    AdamsPredictorCorrector,
    /// The (3, 3) rational approximation of Gatheral and Radoicic (2019), a
    /// closed form that matches the solution at short and long times. It is
    /// best for the strongly negative correlations of equity indices and
    /// small Hurst exponents.
    Pade,
    /// Abi Jaber's lifted model (2019): the kernel is a sum of `factors`
    /// exponentials, which gives as many classical Riccati equations. It
    /// converges to the Adams solution as `factors` grows.
    Lifted {
        /// The number of exponentials; C++'s default is 20.
        factors: Size,
    },
}

/// Fourier pricer of European options under the rough Heston model
/// (`QuantLib::AnalyticRoughHestonEngine`).
///
/// The characteristic function has the form of the classical Heston one,
/// its Riccati equation replaced by a fractional one, which is solved as
/// [`RiccatiApproximation`] says. Prices are Andersen-Piterbarg integrals
/// with a Black-Scholes control variate.
///
/// The pricer reads the model's parameters on each call. Unlike in C++ no
/// values of the characteristic function are kept between calls: pricing
/// many strikes at one maturity solves the equation again for each.
#[derive(Debug, Clone)]
pub struct AnalyticRoughHestonPricer {
    model: Arc<RwLock<RoughHestonModel>>,
    integration: FourierIntegration,
    time_steps: Size,
    andersen_piterbarg_epsilon: Real,
    alpha: Real,
    approximation: RiccatiApproximation,
}

impl AnalyticRoughHestonPricer {
    /// Pricer with C++'s defaults: 128-point Gauss-Laguerre quadrature, 256
    /// time steps and the Adams scheme.
    #[must_use]
    pub const fn new(model: Arc<RwLock<RoughHestonModel>>) -> Self {
        Self {
            model,
            integration: FourierIntegration::GaussLaguerre(128),
            time_steps: 256,
            andersen_piterbarg_epsilon: 1.0e-25,
            alpha: -0.5,
            approximation: RiccatiApproximation::AdamsPredictorCorrector,
        }
    }

    /// Uses `integration` for the Fourier integral.
    #[must_use]
    pub const fn with_integration(mut self, integration: FourierIntegration) -> Self {
        self.integration = integration;
        self
    }

    /// Uses `time_steps` steps up to the maturity, both to solve the
    /// Riccati equation and to integrate its solution.
    ///
    /// The Adams scheme diverges at frequencies beyond about
    /// `0.35 time_steps / maturity`, where the integrand is taken as zero.
    ///
    /// # Errors
    /// Returns an error if `time_steps` is zero.
    pub fn with_time_steps(mut self, time_steps: Size) -> Result<Self> {
        ql_require!(time_steps > 0, "at least one time step required");
        self.time_steps = time_steps;
        Ok(self)
    }

    /// Solves the Riccati equation by `approximation`.
    ///
    /// # Errors
    /// Returns an error for a lifted model without factors.
    pub fn with_approximation(mut self, approximation: RiccatiApproximation) -> Result<Self> {
        ql_require!(
            approximation != RiccatiApproximation::Lifted { factors: 0 },
            "at least one lifted factor required"
        );
        self.approximation = approximation;
        Ok(self)
    }

    /// Uses the payoff dampening exponent `alpha` (default -1/2).
    ///
    /// # Errors
    /// Returns an error if `alpha` is not in `(-1, 0)`, where the moments
    /// needed are finite.
    pub fn with_alpha(mut self, alpha: Real) -> Result<Self> {
        ql_require!(
            alpha > -1.0 && alpha < 0.0,
            "alpha ({alpha}) must be in (-1, 0)"
        );
        self.alpha = alpha;
        Ok(self)
    }

    /// Cuts adaptive integrations off where the integrand falls below
    /// `epsilon` (default 1e-25).
    ///
    /// # Errors
    /// Returns an error if `epsilon` is not positive.
    pub fn with_andersen_piterbarg_epsilon(mut self, epsilon: Real) -> Result<Self> {
        ql_require!(epsilon > 0.0, "epsilon ({epsilon}) must be positive");
        self.andersen_piterbarg_epsilon = epsilon;
        Ok(self)
    }

    /// The model priced.
    #[must_use]
    pub const fn model(&self) -> &Arc<RwLock<RoughHestonModel>> {
        &self.model
    }

    fn solver(&self, t: Time) -> Result<RiccatiSolver> {
        let dynamics = {
            let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
            Dynamics {
                kappa: model.kappa(),
                theta: model.theta(),
                sigma: model.sigma(),
                rho: model.rho(),
                v0: model.v0(),
                order: model.hurst() + 0.5,
            }
        };
        RiccatiSolver::new(dynamics, self.approximation, self.time_steps, t)
    }

    /// The characteristic function `E[exp(i z ln(S_t / F_t))]` of the log
    /// forward moneyness.
    ///
    /// # Errors
    /// Returns an error if `t` is not positive or the Padé approximation is
    /// singular at `z`.
    pub fn chf(&self, z: Complex64, t: Time) -> Result<Complex64> {
        Ok(self.ln_chf(z, t)?.exp())
    }

    /// Logarithm of [`Self::chf`].
    ///
    /// # Errors
    /// As [`Self::chf`].
    pub fn ln_chf(&self, z: Complex64, t: Time) -> Result<Complex64> {
        self.solver(t)?.ln_chf(z)
    }

    /// The solution `h(z, t)` of the fractional Riccati equation.
    ///
    /// # Errors
    /// As [`Self::chf`].
    pub fn riccati_solution(&self, z: Complex64, t: Time) -> Result<Complex64> {
        self.solver(t)?.solution(z)
    }
}

impl HestonOptionPricer for AnalyticRoughHestonPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let solver = self.solver(tau)?;
        let (spot, risk_free, dividend) = {
            let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
            let process = model.process();
            (
                process.s0().value()?,
                process.risk_free_rate().discount_time(tau, false)?,
                process.dividend_yield().discount_time(tau, false)?,
            )
        };
        ql_require!(spot > 0.0, "negative or null underlying given");
        ql_require!(strike > 0.0, "strike ({strike}) must be positive");
        let forward = spot * dividend / risk_free;

        // the control variate: Black-Scholes with the model's alpha moment
        let moment = solver.ln_chf(Complex64::new(0.0, self.alpha))?.exp().re;
        ql_require!(
            moment > 0.0,
            "invalid characteristic function value; try to increase the number of fractional \
             Riccati time steps"
        );
        let average_variance = -8.0 * moment.ln() / tau;
        let total_variance = average_variance * tau;
        let control_variate = black_formula(
            OptionType::Call,
            strike,
            forward,
            total_variance.sqrt(),
            1.0,
            0.0,
        )?;

        // the decay of the characteristic function along the contour
        let Dynamics {
            kappa,
            theta,
            sigma,
            rho,
            v0,
            order,
        } = solver.dynamics;
        let c_inf = (1.0 - rho * rho).sqrt() / sigma
            * (v0 * tau.powf(1.0 - order) / libm::tgamma(2.0 - order) + kappa * theta * tau);
        let max_bound = match self.integration {
            FourierIntegration::GaussLaguerre(_)
            | FourierIntegration::GaussLegendre(_)
            | FourierIntegration::GaussChebyshev(_)
            | FourierIntegration::GaussChebyshev2nd(_) => None,
            _ => {
                let epsilon = self.andersen_piterbarg_epsilon * M_PI
                    / ((strike * forward).sqrt() * risk_free);
                Some(andersen_piterbarg_integration_limit(
                    c_inf, epsilon, v0, tau,
                )?)
            }
        };
        let scaling = (0.25 / (0.5 * total_variance).sqrt()).clamp(0.25, 1000.0);

        let log_moneyness = (forward / strike).ln();
        let failure = RefCell::new(None);
        let integral = self.integration.calculate_scaled(
            c_inf,
            |u| {
                let z = Complex64::new(u, -self.alpha);
                let z_prime = Complex64::new(u, -self.alpha - 1.0);
                let black = (-0.5 * total_variance * (z_prime * (z_prime + I))).exp();
                let phi = match solver.ln_chf(z_prime) {
                    Ok(ln_phi) => ln_phi.exp(),
                    Err(error) => {
                        failure.borrow_mut().get_or_insert(error);
                        return 0.0;
                    }
                };
                // The Adams scheme diverges once the time grid is too coarse
                // for the oscillation. The exact function is at most 1 in
                // modulus and decays exponentially, so it is zero there.
                let phi = if phi.is_finite() && phi.norm_sqr() <= 1.0 {
                    phi
                } else {
                    Complex64::new(0.0, 0.0)
                };
                (Complex64::new(0.0, u * log_moneyness).exp() * (black - phi) / (z * z_prime)).re
            },
            max_bound,
            scaling,
        )?;
        if let Some(error) = failure.into_inner() {
            return Err(error);
        }

        let correction = forward / M_PI * (self.alpha * log_moneyness).exp() * integral;
        let call = control_variate + correction;
        Ok(risk_free
            * match option_type {
                OptionType::Call => call,
                OptionType::Put => call - (forward - strike),
            })
    }
}

/// `1 / Γ(x)`, zero at the poles.
fn reciprocal_gamma(x: Real) -> Real {
    #[expect(clippy::float_cmp, reason = "the poles are exact integers")]
    if x <= 0.0 && x == x.floor() {
        0.0
    } else {
        1.0 / libm::tgamma(x)
    }
}

/// The model's parameters; `order` is `H + 1/2`.
#[derive(Debug, Clone, Copy)]
struct Dynamics {
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    v0: Real,
    order: Real,
}

/// Coefficients of the Riccati equation `D^a h = c0 + c1 h + c2 h^2`.
#[derive(Debug, Clone, Copy)]
struct RiccatiCoefficients {
    c0: Complex64,
    c1: Complex64,
    c2: Real,
}

impl RiccatiCoefficients {
    fn value(self, h: Complex64) -> Complex64 {
        self.c0 + (self.c1 + self.c2 * h) * h
    }
}

impl Dynamics {
    fn riccati_coefficients(&self, z: Complex64) -> RiccatiCoefficients {
        RiccatiCoefficients {
            c0: -0.5 * z * (z + I),
            c1: I * (self.rho * self.sigma) * z - self.kappa,
            c2: 0.5 * self.sigma * self.sigma,
        }
    }
}

/// Solver of the Riccati equation up to one maturity; it holds what does
/// not depend on the frequency.
#[derive(Debug)]
struct RiccatiSolver {
    dynamics: Dynamics,
    maturity: Time,
    time_steps: Size,
    method: Method,
}

#[derive(Debug)]
enum Method {
    Adams {
        plan: FractionalAdamsPlan,
        workspace: RefCell<FractionalAdamsComplexWorkspace>,
        weights: SolutionWeights,
    },
    Pade {
        /// `sigma t^a` on the time grid.
        grid: Vec<Real>,
        weights: SolutionWeights,
    },
    Lifted(LiftedGrid),
}

impl RiccatiSolver {
    fn new(
        dynamics: Dynamics,
        approximation: RiccatiApproximation,
        time_steps: Size,
        maturity: Time,
    ) -> Result<Self> {
        ql_require!(maturity > 0.0, "maturity must be positive");
        let order = dynamics.order;
        let dt = maturity / time_steps as Real;
        let method = match approximation {
            RiccatiApproximation::AdamsPredictorCorrector => Method::Adams {
                plan: FractionalAdamsPlan::new(order, maturity, time_steps)?,
                workspace: RefCell::new(FractionalAdamsComplexWorkspace::new(time_steps)),
                weights: SolutionWeights::new(order, time_steps)?,
            },
            RiccatiApproximation::Pade => Method::Pade {
                grid: (0..=time_steps)
                    .map(|j| dynamics.sigma * (j as Real * dt).powf(order))
                    .collect(),
                weights: SolutionWeights::new(order, time_steps)?,
            },
            RiccatiApproximation::Lifted { factors } => {
                let kernel = FractionalKernelApproximation::new(order, factors, maturity)?;
                Method::Lifted(LiftedGrid::new(&kernel, dt))
            }
        };
        Ok(Self {
            dynamics,
            maturity,
            time_steps,
            method,
        })
    }

    fn dt(&self) -> Time {
        self.maturity / self.time_steps as Real
    }

    fn solve_adams(
        &self,
        plan: &FractionalAdamsPlan,
        workspace: &RefCell<FractionalAdamsComplexWorkspace>,
        z: Complex64,
    ) {
        let riccati = self.dynamics.riccati_coefficients(z);
        let mut ws = workspace.borrow_mut();
        plan.solve_complex_into(|_, h| riccati.value(h), Complex64::new(0.0, 0.0), &mut ws);
    }

    /// `h(z, t)` at the maturity.
    fn solution(&self, z: Complex64) -> Result<Complex64> {
        match &self.method {
            Method::Adams {
                plan, workspace, ..
            } => {
                self.solve_adams(plan, workspace, z);
                Ok(workspace.borrow().y()[self.time_steps])
            }
            Method::Pade { .. } => {
                let y = self.dynamics.sigma * self.maturity.powf(self.dynamics.order);
                Ok(PadeApproximant::new(&self.dynamics, z)?.value(y))
            }
            Method::Lifted(grid) => {
                let riccati = self.dynamics.riccati_coefficients(z);
                Ok(grid.solve(riccati, self.time_steps, self.dt()).psi)
            }
        }
    }

    /// `κθ I¹h + v0 I^{1-a}h`.
    fn ln_chf(&self, z: Complex64) -> Result<Complex64> {
        let Dynamics {
            kappa, theta, v0, ..
        } = self.dynamics;
        let (h, weights) = match &self.method {
            Method::Adams {
                plan,
                workspace,
                weights,
            } => {
                self.solve_adams(plan, workspace, z);
                let ws = workspace.borrow();
                let h = ws.y();
                return Ok(kappa * theta * weights.unit.integrate(h, self.dt())?
                    + v0 * weights.fractional.integrate(h, self.dt())?);
            }
            Method::Pade { grid, weights } => {
                let pade = PadeApproximant::new(&self.dynamics, z)?;
                (
                    grid.iter().map(|&y| pade.value(y)).collect::<Vec<_>>(),
                    weights,
                )
            }
            // I^{1-a}h = I^{1-a} I^a F(h) = I¹ F(h)
            Method::Lifted(grid) => {
                let riccati = self.dynamics.riccati_coefficients(z);
                let s = grid.solve(riccati, self.time_steps, self.dt());
                return Ok(v0 * s.f_integral + kappa * theta * s.psi_integral);
            }
        };
        Ok(kappa * theta * weights.unit.integrate(&h, self.dt())?
            + v0 * weights.fractional.integrate(&h, self.dt())?)
    }
}

/// Weights of the integrals of orders 1 and `1 - a` of the solution.
#[derive(Debug)]
struct SolutionWeights {
    unit: RiemannLiouvilleWeights,
    fractional: RiemannLiouvilleWeights,
}

impl SolutionWeights {
    fn new(order: Real, steps: Size) -> Result<Self> {
        Ok(Self {
            unit: RiemannLiouvilleWeights::new(1.0, steps)?,
            fractional: RiemannLiouvilleWeights::new(1.0 - order, steps)?,
        })
    }
}

/// `h = (p1 y + p2 y² + p3 y³) / (1 + q1 y + q2 y² + q3 y³)` in
/// `y = sigma t^a`, matching the short-time series and the long-time limit
/// of the solution.
#[derive(Debug, Default)]
struct PadeApproximant {
    p: [Complex64; 3],
    q: [Complex64; 3],
}

impl PadeApproximant {
    fn new(dynamics: &Dynamics, z: Complex64) -> Result<Self> {
        let Dynamics {
            kappa,
            sigma,
            rho,
            order: a,
            ..
        } = *dynamics;
        let RiccatiCoefficients { c0, c1, c2 } = dynamics.riccati_coefficients(z);
        // at z = 0 and z = -i the solution is zero, and the system below
        // degenerate
        if c0.norm() < 1.0e-14 {
            return Ok(Self::default());
        }

        // short times: h = sum_k beta_k y^k
        let gamma = libm::tgamma;
        let b1 = c0 * reciprocal_gamma(1.0 + a);
        let b2 = c1 * b1 * (gamma(1.0 + a) / gamma(1.0 + 2.0 * a));
        let b3 = (c1 * b2 + c2 * b1 * b1) * (gamma(1.0 + 2.0 * a) / gamma(1.0 + 3.0 * a));
        let beta1 = b1 / sigma;
        let beta2 = b2 / (sigma * sigma);
        let beta3 = b3 / (sigma * sigma * sigma);

        // long times: h = sum_k gamma_k y^{-k}, gamma_0 being the attracting
        // root of the Riccati quadratic
        let w = kappa / sigma - I * (rho * z);
        let root = (z * (z + I) + w * w).sqrt();
        ql_require!(
            root.norm() > 1.0e-8,
            "Pade approximation is singular at z = {z}; use the Adams scheme"
        );
        let gamma0 = (w - root) / sigma;
        let gamma1 = -gamma0 * reciprocal_gamma(1.0 - a) / root;
        let gamma2 = gamma0 * reciprocal_gamma(1.0 - 2.0 * a) / (root * root)
            + 0.5 * sigma * gamma1 * gamma1 / root;

        // Cramer's rule for the denominator
        let columns = [
            [gamma0, -beta1, -beta2],
            [gamma1, gamma0, -beta1],
            [gamma2, gamma1, gamma0],
        ];
        let rhs = [beta1, beta2, beta3];
        let det = determinant(&columns);
        ql_require!(
            det.norm() > 1.0e-12,
            "Pade denominator system is ill-conditioned at z = {z}; use the Adams scheme"
        );
        let [q1, q2, q3] = [0, 1, 2].map(|i| {
            let mut replaced = columns;
            replaced[i] = rhs;
            determinant(&replaced) / det
        });
        Ok(Self {
            p: [beta1, beta2 + beta1 * q1, beta3 + beta2 * q1 + beta1 * q2],
            q: [q1, q2, q3],
        })
    }

    fn value(&self, y: Real) -> Complex64 {
        let [p1, p2, p3] = self.p;
        let [q1, q2, q3] = self.q;
        y * (p1 + y * (p2 + y * p3)) / (1.0 + y * (q1 + y * (q2 + y * q3)))
    }
}

/// Determinant of the matrix with columns `a`, `b` and `c`.
fn determinant([a, b, c]: &[[Complex64; 3]; 3]) -> Complex64 {
    a[0] * (b[1] * c[2] - c[1] * b[2]) - b[0] * (a[1] * c[2] - c[1] * a[2])
        + c[0] * (a[1] * b[2] - b[1] * a[2])
}

/// `sum_m (-theta)^m / (m + p)!` for `p = 1, 2, 3`, the weights of the
/// exponential integrator.
fn phi_functions(theta: Real) -> [Real; 3] {
    if theta >= 1.0 {
        let e = (-theta).exp_m1();
        return [
            -e / theta,
            (theta + e) / (theta * theta),
            (0.5 * theta * theta - theta - e) / (theta * theta * theta),
        ];
    }
    // the closed forms cancel for small theta
    [(1.0, 1.0), (2.0, 0.5), (3.0, 1.0 / 6.0)].map(|(p, first): (Real, Real)| {
        let mut term = first;
        let mut sum = term;
        for m in 1..24 {
            term *= -theta / (Real::from(m) + p);
            sum += term;
            if term.abs() <= 1.0e-18 * sum.abs() {
                break;
            }
        }
        sum
    })
}

/// One exponential `c exp(-x t)` of the lifted kernel over a time step.
#[derive(Debug, Clone, Copy)]
struct LiftedFactor {
    c: Real,
    /// `exp(-x dt)`.
    decay: Real,
    /// Weights of the Riccati right-hand side at both ends of the step.
    start: Real,
    end: Real,
    /// `c (1 - exp(-x dt)) / x`.
    response: Real,
}

/// The lifted kernel on the time grid: each factor's decay is integrated
/// exactly, and the right-hand side as linear over a step.
#[derive(Debug)]
struct LiftedGrid {
    factors: Vec<LiftedFactor>,
    /// Sum of the factors' responses.
    response: Real,
    /// Weights of the right-hand side, and of its change over the step, in
    /// the integral of the solution.
    level: Real,
    change: Real,
}

#[derive(Debug)]
struct LiftedSolution {
    psi: Complex64,
    f_integral: Complex64,
    psi_integral: Complex64,
}

impl LiftedGrid {
    fn new(kernel: &FractionalKernelApproximation, dt: Time) -> Self {
        let (mut response, mut level, mut change) = (0.0, 0.0, 0.0);
        let factors = kernel
            .weights()
            .iter()
            .zip(kernel.rates().iter())
            .map(|(&c, &x)| {
                let theta = x * dt;
                let [p1, p2, p3] = phi_functions(theta);
                let factor = LiftedFactor {
                    c,
                    decay: (-theta).exp(),
                    start: dt * (p1 - p2),
                    end: dt * p2,
                    response: c * dt * p1,
                };
                response += factor.response;
                level += c * dt * dt * p2;
                change += c * dt * dt * p3;
                factor
            })
            .collect();
        Self {
            factors,
            response,
            level,
            change,
        }
    }

    fn solve(&self, riccati: RiccatiCoefficients, steps: Size, dt: Time) -> LiftedSolution {
        let zero = Complex64::new(0.0, 0.0);
        let mut factors = vec![zero; self.factors.len()];
        let mut psi = zero;
        let mut f = riccati.value(psi);
        let mut f_integral = zero;
        let mut psi_integral = zero;
        for _ in 0..steps {
            // predictor: a constant right-hand side over the step
            let decayed: Complex64 = self
                .factors
                .iter()
                .zip(&factors)
                .map(|(k, &value)| k.c * k.decay * value)
                .sum();
            let f_predicted = riccati.value(decayed + self.response * f);

            let mut step_integral = zero;
            psi = zero;
            for (k, value) in self.factors.iter().zip(&mut factors) {
                step_integral += k.response * *value;
                *value = k.decay * *value + k.start * f + k.end * f_predicted;
                psi += k.c * *value;
            }
            let f_next = riccati.value(psi);
            f_integral += 0.5 * dt * (f + f_next);
            psi_integral += step_integral + self.level * f + self.change * (f_next - f);
            f = f_next;
        }
        LiftedSolution {
            psi,
            f_integral,
            psi_integral,
        }
    }
}
