//! GARCH(1,1) volatility model and maximum-likelihood calibration matching
//! `ql/models/volatility/garch.{hpp,cpp}`.

use crate::volatility::VolatilityCompositor;
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, Real, Result, Size, Volatility, ql_require};
use rustingale_math::autocovariance::autocovariances_centered;
use rustingale_math::optimization::{
    Constraint, CostFunction, EndCriteria, LeastSquareProblem, NonLinearLeastSquare,
    OptimizationMethod, Problem, Simplex,
};
use rustingale_math::{Array, Matrix};
use rustingale_time::TimeSeries;

const TOL_LEVEL: Real = 1.0e-8;

/// Initial-guess / calibration strategy for [`Garch11`] (`QuantLib::Garch11::Mode`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum Garch11Mode {
    /// Initial guess via moment matching on `mean(r2)`, `acf(0)`, and `acf(1)`.
    MomentMatchingGuess,
    /// Initial guess estimating $\gamma = \alpha + \beta$ from `acf(i+1) = gamma * acf(i)`.
    GammaGuess,
    /// Picks whichever of the two initial guesses gives lower initial negative log-likelihood.
    #[default]
    BestOfTwo,
    /// Runs optimization from both initial guesses and selects the better optimum.
    DoubleOptimization,
}

#[derive(Debug, Clone, Copy)]
struct Garch11Constraint {
    gamma_lower: Real,
    gamma_upper: Real,
}

impl Constraint for Garch11Constraint {
    fn test(&self, x: &Array) -> bool {
        if x.len() < 3 {
            return false;
        }
        x[0] > 0.0
            && x[1] >= 0.0
            && x[2] >= 0.0
            && x[1] + x[2] < self.gamma_upper
            && x[1] + x[2] >= self.gamma_lower
    }
}

struct Garch11CostFunction<'a> {
    r2: &'a [Volatility],
}

impl CostFunction for Garch11CostFunction<'_> {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut retval = 0.0;
        let mut sigma2 = 0.0;
        let mut u2 = 0.0;
        for &r2 in self.r2 {
            sigma2 = x[0] + x[1] * u2 + x[2] * sigma2;
            u2 = r2;
            retval += sigma2.ln() + u2 / sigma2;
        }
        Ok(retval / (2.0 * self.r2.len() as Real))
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let mut retval = Array::new(self.r2.len());
        let mut sigma2 = 0.0;
        let mut u2 = 0.0;
        let denom = 2.0 * self.r2.len() as Real;
        for (i, &r2) in self.r2.iter().enumerate() {
            sigma2 = x[0] + x[1] * u2 + x[2] * sigma2;
            u2 = r2;
            retval[i] = (sigma2.ln() + u2 / sigma2) / denom;
        }
        Ok(retval)
    }

    fn gradient(&self, grad: &mut Array, x: &Array) -> Result<()> {
        for g in grad.iter_mut() {
            *g = 0.0;
        }
        let mut sigma2 = 0.0;
        let mut u2 = 0.0;
        let mut sigma2_prev = sigma2;
        let mut u2_prev = u2;
        let norm = 2.0 * self.r2.len() as Real;
        for &r2 in self.r2 {
            sigma2 = x[0] + x[1] * u2 + x[2] * sigma2;
            u2 = r2;
            let w = (sigma2 - u2) / (sigma2 * sigma2);
            grad[0] += w;
            grad[1] += u2_prev * w;
            grad[2] += sigma2_prev * w;
            u2_prev = u2;
            sigma2_prev = sigma2;
        }
        for g in grad.iter_mut() {
            *g /= norm;
        }
        Ok(())
    }

    fn value_and_gradient(&self, grad: &mut Array, x: &Array) -> Result<Real> {
        for g in grad.iter_mut() {
            *g = 0.0;
        }
        let mut retval = 0.0;
        let mut sigma2 = 0.0;
        let mut u2 = 0.0;
        let mut sigma2_prev = sigma2;
        let mut u2_prev = u2;
        let norm = 2.0 * self.r2.len() as Real;
        for &r2 in self.r2 {
            sigma2 = x[0] + x[1] * u2 + x[2] * sigma2;
            u2 = r2;
            retval += sigma2.ln() + u2 / sigma2;
            let w = (sigma2 - u2) / (sigma2 * sigma2);
            grad[0] += w;
            grad[1] += u2_prev * w;
            grad[2] += sigma2_prev * w;
            u2_prev = u2;
            sigma2_prev = sigma2;
        }
        for g in grad.iter_mut() {
            *g /= norm;
        }
        Ok(retval / norm)
    }
}

struct FitAcfProblem {
    a2: Real,
    acf: Array,
    idx: Vec<Size>,
}

impl LeastSquareProblem for FitAcfProblem {
    fn size(&self) -> Size {
        self.idx.len()
    }

    fn target_and_value(&self, x: &Array, target: &mut Array, fct2fit: &mut Array) -> Result<()> {
        let a4 = self.acf[0] + self.a2 * self.a2;
        let gamma = x[0];
        let beta = x[1];
        target[0] = self.a2 * self.a2 / a4;
        fct2fit[0] = (1.0 - 3.0 * gamma * gamma - 2.0 * beta * beta + 4.0 * beta * gamma)
            / (3.0 * (1.0 - gamma * gamma));
        target[1] = self.acf[1] / a4;
        fct2fit[1] = gamma * (1.0 - fct2fit[0]) - beta;
        for i in 2..self.idx.len() {
            let lag = self.idx[i];
            target[i] = self.acf[lag] / a4;
            fct2fit[i] = gamma.powi((lag as i32) - 1) * fct2fit[1];
        }
        Ok(())
    }

    fn target_value_and_gradient(
        &self,
        x: &Array,
        grad_fct2fit: &mut Matrix,
        target: &mut Array,
        fct2fit: &mut Array,
    ) -> Result<()> {
        let a4 = self.acf[0] + self.a2 * self.a2;
        let gamma = x[0];
        let beta = x[1];
        target[0] = self.a2 * self.a2 / a4;
        let w1 = 1.0 - 3.0 * gamma * gamma - 2.0 * beta * beta + 4.0 * beta * gamma;
        let w2 = 1.0 - gamma * gamma;
        fct2fit[0] = w1 / (3.0 * w2);
        grad_fct2fit[(0, 0)] =
            (2.0 / 3.0) * ((2.0 * beta - 3.0 * gamma) * w2 + 2.0 * w1 * gamma) / (w2 * w2);
        grad_fct2fit[(0, 1)] = (4.0 / 3.0) * (gamma - beta) / w2;
        target[1] = self.acf[1] / a4;
        fct2fit[1] = gamma * (1.0 - fct2fit[0]) - beta;
        grad_fct2fit[(1, 0)] = (1.0 - fct2fit[0]) - gamma * grad_fct2fit[(0, 0)];
        grad_fct2fit[(1, 1)] = -gamma * grad_fct2fit[(0, 1)] - 1.0;
        for i in 2..self.idx.len() {
            let lag = self.idx[i];
            target[i] = self.acf[lag] / a4;
            let pow_w1 = gamma.powi((lag as i32) - 1);
            fct2fit[i] = pow_w1 * fct2fit[1];
            grad_fct2fit[(i, 0)] =
                ((lag - 1) as Real) * (pow_w1 / gamma) * fct2fit[1] + pow_w1 * grad_fct2fit[(1, 0)];
            grad_fct2fit[(i, 1)] = pow_w1 * grad_fct2fit[(1, 1)];
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
struct FitAcfConstraint {
    gamma_lower: Real,
    gamma_upper: Real,
}

impl Constraint for FitAcfConstraint {
    fn test(&self, x: &Array) -> bool {
        if x.len() < 2 {
            return false;
        }
        x[0] >= self.gamma_lower && x[0] < self.gamma_upper && x[1] >= 0.0 && x[1] <= x[0]
    }
}

fn initial_guess1(acf: &Array, mean_r2: Real) -> (Real, Real, Real, Real) {
    let a21 = acf[1];
    let a4 = acf[0] + mean_r2 * mean_r2;
    let a = mean_r2 * mean_r2 / a4;
    let b = a21 / a4;

    let gamma_lower = if a <= 1.0 / 3.0 - TOL_LEVEL {
        ((1.0 - 3.0 * a) / (3.0 - 3.0 * a)).sqrt() + TOL_LEVEL
    } else {
        TOL_LEVEL
    };
    let constraints = Garch11Constraint {
        gamma_lower,
        gamma_upper: 1.0 - TOL_LEVEL,
    };

    let mut gamma = gamma_lower + (1.0 - gamma_lower) * 0.5;
    let mut beta = gamma.min((gamma * (1.0 - a) - b).max(0.0));
    let mut alpha = gamma - beta;
    let mut omega = mean_r2 * (1.0 - gamma);

    if (a - 0.5).abs() < QL_EPSILON {
        gamma = gamma_lower.max(-(1.0 + 4.0 * b * b) / (4.0 * b));
        beta = gamma.min((gamma * (1.0 - a) - b).max(0.0));
        alpha = gamma - beta;
        omega = mean_r2 * (1.0 - gamma);
    } else if a > 1.0 - QL_EPSILON {
        gamma = gamma_lower.max(-(1.0 + b * b) / (2.0 * b));
        beta = gamma.min((gamma * (1.0 - a) - b).max(0.0));
        alpha = gamma - beta;
        omega = mean_r2 * (1.0 - gamma);
    } else {
        let d_disc = (3.0 * a - 1.0) * (2.0 * b * b + (1.0 - a) * (2.0 * a - 1.0));
        if d_disc >= 0.0 {
            let d = d_disc.sqrt();
            let mut root_b = (b - d) / (2.0 * a - 1.0);
            let mut g = 0.0;
            if (TOL_LEVEL..=1.0 - TOL_LEVEL).contains(&root_b) {
                g = (root_b + b) / (1.0 - a);
            }
            if g < gamma_lower {
                root_b = (b + d) / (2.0 * a - 1.0);
                if (TOL_LEVEL..=1.0 - TOL_LEVEL).contains(&root_b) {
                    g = (root_b + b) / (1.0 - a);
                }
            }
            if g >= gamma_lower {
                gamma = g;
                beta = gamma.min((gamma * (1.0 - a) - b).max(0.0));
                alpha = gamma - beta;
                omega = mean_r2 * (1.0 - gamma);
            }
        }
    }

    let n_cov = acf.len() - 1;
    let mut idx = Vec::new();
    for i in 0..=n_cov {
        if i < 2 || (acf[i] > 0.0 && acf[i - 1] > 0.0 && acf[i - 1] > acf[i]) {
            idx.push(i);
        }
    }

    let c = FitAcfConstraint {
        gamma_lower,
        gamma_upper: 1.0 - TOL_LEVEL,
    };
    let mut nnls = NonLinearLeastSquare::new(&c, 1e-4, 100);
    nnls.set_initial_value(Array::from_slice(&[gamma, beta]));
    let pr = FitAcfProblem {
        a2: mean_r2,
        acf: acf.clone(),
        idx,
    };
    if let Ok(x) = nnls.perform(&pr) {
        let guess = Array::from_slice(&[mean_r2 * (1.0 - x[0]), x[0] - x[1], x[1]]);
        if constraints.test(&guess) {
            omega = guess[0];
            alpha = guess[1];
            beta = guess[2];
        }
    }

    (gamma_lower, alpha, beta, omega)
}

fn initial_guess2(acf: &Array, mean_r2: Real) -> (Real, Real, Real, Real) {
    let a21 = acf[1];
    let a4 = acf[0] + mean_r2 * mean_r2;
    let a = mean_r2 * mean_r2 / a4;
    let b = a21 / a4;
    let gamma_lower = if a <= 1.0 / 3.0 - TOL_LEVEL {
        ((1.0 - 3.0 * a) / (3.0 - 3.0 * a)).sqrt() + TOL_LEVEL
    } else {
        TOL_LEVEL
    };
    let constraints = Garch11Constraint {
        gamma_lower,
        gamma_upper: 1.0 - TOL_LEVEL,
    };

    let mut gamma = 0.0;
    let mut nn = 0usize;
    let mut idx = Vec::new();
    let n_cov = acf.len() - 1;
    for i in 0..=n_cov {
        if i < 2 {
            idx.push(i);
        }
        if i > 1 && acf[i] > 0.0 && acf[i - 1] > 0.0 && acf[i - 1] > acf[i] {
            gamma += acf[i] / acf[i - 1];
            nn += 1;
            idx.push(i);
        }
    }
    if nn > 0 {
        gamma /= nn as Real;
    }
    if gamma < gamma_lower {
        gamma = gamma_lower;
    }
    let mut beta = gamma.min((gamma * (1.0 - a) - b).max(0.0));
    let mut omega = mean_r2 * (1.0 - gamma);
    let mut alpha = 0.0;

    let c = FitAcfConstraint {
        gamma_lower,
        gamma_upper: 1.0 - TOL_LEVEL,
    };
    let mut nnls = NonLinearLeastSquare::new(&c, 1e-4, 100);
    nnls.set_initial_value(Array::from_slice(&[gamma, beta]));
    let pr = FitAcfProblem {
        a2: mean_r2,
        acf: acf.clone(),
        idx,
    };
    if let Ok(x) = nnls.perform(&pr) {
        let guess = Array::from_slice(&[mean_r2 * (1.0 - x[0]), x[0] - x[1], x[1]]);
        if constraints.test(&guess) {
            omega = guess[0];
            alpha = guess[1];
            beta = guess[2];
        }
    }

    (gamma_lower, alpha, beta, omega)
}

/// GARCH(1,1) volatility model (`QuantLib::Garch11`).
///
/// Models conditional variance via:
/// $$\sigma_n^2 = \omega + \alpha r_{n-1}^2 + \beta \sigma_{n-1}^2$$
/// where $\omega = \gamma V_L$ with $\gamma = 1 - \alpha - \beta$.
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Garch11 {
    alpha: Real,
    beta: Real,
    gamma: Real,
    vl: Real,
    log_likelihood: Real,
    mode: Garch11Mode,
}

impl Garch11 {
    /// Creates a `Garch11` model with explicit parameters `(alpha, beta, vl)`.
    pub fn new(alpha: Real, beta: Real, vl: Real) -> Self {
        Self {
            alpha,
            beta,
            gamma: 1.0 - alpha - beta,
            vl,
            log_likelihood: 0.0,
            mode: Garch11Mode::BestOfTwo,
        }
    }

    /// Creates and calibrates a `Garch11` model on `quote_series` using `mode`.
    pub fn from_time_series(
        quote_series: &TimeSeries<Volatility>,
        mode: Garch11Mode,
    ) -> Result<Self> {
        let mut model = Self {
            alpha: 0.0,
            beta: 0.0,
            gamma: 0.0,
            vl: 0.0,
            log_likelihood: 0.0,
            mode,
        };
        model.calibrate(quote_series)?;
        Ok(model)
    }

    /// Returns the ARCH innovation coefficient $\alpha$.
    #[must_use]
    pub const fn alpha(&self) -> Real {
        self.alpha
    }

    /// Returns the GARCH persistence coefficient $\beta$.
    #[must_use]
    pub const fn beta(&self) -> Real {
        self.beta
    }

    /// Returns the long-run weight $\gamma = 1 - \alpha - \beta$.
    #[must_use]
    pub const fn gamma(&self) -> Real {
        self.gamma
    }

    /// Returns the constant variance intercept $\omega = \gamma V_L$.
    #[must_use]
    pub fn omega(&self) -> Real {
        self.vl * self.gamma
    }

    /// Returns the long-run variance $V_L$.
    #[must_use]
    pub const fn lt_vol(&self) -> Real {
        self.vl
    }

    /// Returns the calibrated negative-cost log-likelihood value.
    #[must_use]
    pub const fn log_likelihood(&self) -> Real {
        self.log_likelihood
    }

    /// Returns the calibration mode.
    #[must_use]
    pub const fn mode(&self) -> Garch11Mode {
        self.mode
    }

    /// Updates the calibration mode.
    pub const fn set_mode(&mut self, mode: Garch11Mode) {
        self.mode = mode;
    }

    /// Computes the one-step variance forecast $\gamma V_L + \alpha r^2 + \beta \sigma^2$.
    #[must_use]
    pub fn forecast(&self, r: Real, sigma2: Real) -> Real {
        self.gamma * self.vl + self.alpha * r * r + self.beta * sigma2
    }

    /// Computes conditional volatility series for explicit `(alpha, beta, omega)` parameters.
    pub fn calculate_with_params(
        quote_series: &TimeSeries<Volatility>,
        alpha: Real,
        beta: Real,
        omega: Real,
    ) -> Result<TimeSeries<Volatility>> {
        ql_require!(
            quote_series.len() >= 2,
            "quote series must have at least 2 entries for GARCH calculation"
        );
        let mut retval = TimeSeries::new();
        let mut iter = quote_series.iter();
        let (first_date, first_val) = iter
            .next()
            .ok_or_else(|| rustingale_core::QlError::MissingData("empty series".into()))?;
        let mut u = *first_val;
        let mut sigma2 = u * u;
        let mut prev_date = *first_date;
        let mut last_date = *first_date;
        for (&date, &val) in iter {
            sigma2 = omega + alpha * u * u + beta * sigma2;
            retval.insert(date, sigma2.sqrt());
            u = val;
            prev_date = last_date;
            last_date = date;
        }
        sigma2 = omega + alpha * u * u + beta * sigma2;
        let step = last_date - prev_date;
        retval.insert(last_date + step, sigma2.sqrt());
        Ok(retval)
    }

    /// Converts return values into squared returns $r_i^2$ and returns `(mean_r2, r2)`.
    #[must_use]
    pub fn to_r2(values: &[Volatility]) -> (Real, Vec<Volatility>) {
        let mut r2 = Vec::with_capacity(values.len());
        let mut mean_r2 = 0.0;
        let mut w = 1.0;
        for &v in values {
            let u2 = v * v;
            mean_r2 = (1.0 - w) * mean_r2 + w * u2;
            r2.push(u2);
            w /= w + 1.0;
        }
        (mean_r2, r2)
    }

    /// Evaluates the normalized negative Gaussian log-likelihood cost on `values`.
    #[must_use]
    pub fn cost_function(values: &[Volatility], alpha: Real, beta: Real, omega: Real) -> Real {
        if values.is_empty() {
            return 0.0;
        }
        let mut retval = 0.0;
        let mut u2 = 0.0;
        let mut sigma2 = 0.0;
        for &v in values {
            sigma2 = omega + alpha * u2 + beta * sigma2;
            u2 = v * v;
            retval += sigma2.ln() + u2 / sigma2;
        }
        retval / (2.0 * values.len() as Real)
    }

    /// Calibrates the GARCH(1,1) parameters on `quote_series` using an explicit optimizer and criteria.
    pub fn calibrate_with_method(
        &mut self,
        quote_series: &TimeSeries<Volatility>,
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
    ) -> Result<()> {
        let values = quote_series.values();
        self.calibrate_slice_with_method(&values, method, end_criteria)
    }

    /// Calibrates the GARCH(1,1) parameters on `quote_series` using an explicit optimizer,
    /// criteria, and `initial_guess = [omega, alpha, beta]`.
    pub fn calibrate_with_guess(
        &mut self,
        quote_series: &TimeSeries<Volatility>,
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        initial_guess: &Array,
    ) -> Result<()> {
        let values = quote_series.values();
        self.calibrate_slice_with_guess(&values, method, end_criteria, initial_guess)
    }

    /// Calibrates the GARCH(1,1) parameters from a raw slice of return observations.
    pub fn calibrate_slice(&mut self, values: &[Volatility]) -> Result<()> {
        let end_criteria = EndCriteria::with_all(10000, 500, TOL_LEVEL, TOL_LEVEL, TOL_LEVEL)?;
        let mut method = Simplex::new(0.001);
        self.calibrate_slice_with_method(values, &mut method, &end_criteria)
    }

    /// Calibrates the GARCH(1,1) parameters from a raw slice of returns using an explicit
    /// optimizer and stopping criteria.
    pub fn calibrate_slice_with_method(
        &mut self,
        values: &[Volatility],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
    ) -> Result<()> {
        let (mean_r2, r2) = Self::to_r2(values);
        let (opt_val, alpha, beta, omega) =
            Self::calibrate_r2(self.mode, &r2, mean_r2, method, end_criteria)?;
        self.alpha = alpha;
        self.beta = beta;
        self.gamma = 1.0 - alpha - beta;
        self.vl = omega / self.gamma;
        self.log_likelihood = match opt_val {
            Some(v) => -v,
            None => -Self::cost_function(values, self.alpha, self.beta, self.omega()),
        };
        Ok(())
    }

    /// Calibrates the GARCH(1,1) parameters from a raw slice of returns using an explicit
    /// optimizer, stopping criteria, and initial guess `[omega, alpha, beta]`.
    pub fn calibrate_slice_with_guess(
        &mut self,
        values: &[Volatility],
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
        initial_guess: &Array,
    ) -> Result<()> {
        let (_, r2) = Self::to_r2(values);
        let constraints = Garch11Constraint {
            gamma_lower: 0.0,
            gamma_upper: 1.0 - TOL_LEVEL,
        };
        let (f_val, alpha, beta, omega) =
            Self::calibrate_r2_constrained(&r2, method, &constraints, end_criteria, initial_guess)?;
        self.alpha = alpha;
        self.beta = beta;
        self.gamma = 1.0 - alpha - beta;
        self.vl = omega / self.gamma;
        self.log_likelihood = -f_val;
        Ok(())
    }

    /// Calibrates GARCH(1,1) on squared returns `r2` with known `mean_r2`.
    pub fn calibrate_r2(
        mode: Garch11Mode,
        r2: &[Volatility],
        mean_r2: Real,
        method: &mut dyn OptimizationMethod,
        end_criteria: &EndCriteria,
    ) -> Result<(Option<Real>, Real, Real, Real)> {
        let data_size = r2.len() as Real;
        ql_require!(
            r2.len() >= 4,
            "data series is too short to fit GARCH model (len = {})",
            r2.len()
        );
        ql_require!(mean_r2 > 0.0, "data series is constant");

        let max_lag = (data_size.sqrt()) as Size;
        let mut tmp = vec![0.0; r2.len()];
        for (dst, &src) in tmp.iter_mut().zip(r2.iter()) {
            *dst = src - mean_r2;
        }
        let acf = autocovariances_centered(&tmp, max_lag)?;
        ql_require!(acf[0] > 0.0, "data series is constant");

        let cost = Garch11CostFunction { r2 };
        let mut gamma_lower = 0.0;

        let mut opt1 = Array::new(3);
        let mut f_cost1 = QL_MAX_REAL;
        if mode != Garch11Mode::GammaGuess {
            let (gl, a1, b1, o1) = initial_guess1(&acf, mean_r2);
            gamma_lower = gl;
            opt1[0] = o1;
            opt1[1] = a1;
            opt1[2] = b1;
            f_cost1 = cost.value(&opt1)?;
        }

        let mut opt2 = Array::new(3);
        let mut f_cost2 = QL_MAX_REAL;
        if mode != Garch11Mode::MomentMatchingGuess {
            let (gl, a2, b2, o2) = initial_guess2(&acf, mean_r2);
            gamma_lower = gl;
            opt2[0] = o2;
            opt2[1] = a2;
            opt2[2] = b2;
            f_cost2 = cost.value(&opt2)?;
        }

        let constraints = Garch11Constraint {
            gamma_lower,
            gamma_upper: 1.0 - TOL_LEVEL,
        };

        if mode == Garch11Mode::DoubleOptimization {
            let mut val1 = None;
            if let Ok((f_val, alpha, beta, omega)) =
                Self::calibrate_r2_constrained(r2, method, &constraints, end_criteria, &opt1)
            {
                opt1[0] = omega;
                opt1[1] = alpha;
                opt1[2] = beta;
                if constraints.test(&opt1) {
                    f_cost1 = f_cost1.min(cost.value(&opt1)?);
                }
                val1 = Some(f_val);
            } else {
                f_cost1 = QL_MAX_REAL;
            }

            let mut val2 = None;
            if let Ok((f_val, alpha, beta, omega)) =
                Self::calibrate_r2_constrained(r2, method, &constraints, end_criteria, &opt2)
            {
                opt2[0] = omega;
                opt2[1] = alpha;
                opt2[2] = beta;
                if constraints.test(&opt2) {
                    f_cost2 = f_cost2.min(cost.value(&opt2)?);
                }
                val2 = Some(f_val);
            } else {
                f_cost2 = QL_MAX_REAL;
            }

            if f_cost1 <= f_cost2 {
                Ok((val1, opt1[1], opt1[2], opt1[0]))
            } else {
                Ok((val2, opt2[1], opt2[2], opt2[0]))
            }
        } else {
            let start = if f_cost1 <= f_cost2 { &opt1 } else { &opt2 };
            if let Ok((f_val, alpha, beta, omega)) =
                Self::calibrate_r2_constrained(r2, method, &constraints, end_criteria, start)
            {
                Ok((Some(f_val), alpha, beta, omega))
            } else {
                Ok((None, start[1], start[2], start[0]))
            }
        }
    }

    fn calibrate_r2_constrained(
        r2: &[Volatility],
        method: &mut dyn OptimizationMethod,
        constraints: &dyn Constraint,
        end_criteria: &EndCriteria,
        init_guess: &Array,
    ) -> Result<(Real, Real, Real, Real)> {
        let cost = Garch11CostFunction { r2 };
        let mut problem = Problem::new(&cost, constraints, init_guess.clone());
        let _ = method.minimize(&mut problem, end_criteria)?;
        let optimum = problem.current_value();
        Ok((problem.function_value(), optimum[1], optimum[2], optimum[0]))
    }
}

impl VolatilityCompositor for Garch11 {
    fn calculate(
        &self,
        volatility_series: &TimeSeries<Volatility>,
    ) -> Result<TimeSeries<Volatility>> {
        Self::calculate_with_params(volatility_series, self.alpha(), self.beta(), self.omega())
    }

    fn calibrate(&mut self, volatility_series: &TimeSeries<Volatility>) -> Result<()> {
        let values = volatility_series.values();
        self.calibrate_slice(&values)
    }
}
