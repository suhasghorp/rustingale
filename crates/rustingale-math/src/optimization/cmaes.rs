//! Covariance Matrix Adaptation Evolution Strategy (CMA-ES) optimizer
//! matching `ql/math/optimization/cmaes.{hpp,cpp}`.

use crate::array::{Array, dot_product, norm2};
use crate::distributions::InverseCumulativeNormal;
use crate::matrix::{Matrix, outer_product};
use crate::matrix_utilities::cholesky_decomposition;
use crate::optimization::end_criteria::{EndCriteria, EndCriteriaType};
use crate::optimization::method::OptimizationMethod;
use crate::optimization::problem::Problem;
use crate::randomnumbers::MersenneTwisterUniformRng;
use rustingale_core::{BigNatural, QL_EPSILON, QL_MAX_REAL, Real, Result, Size, ql_require};

/// Configuration for [`Cmaes`].
#[derive(Debug, Clone, PartialEq)]
pub struct CmaesConfiguration {
    /// Population size $\lambda$ (`0` uses default $4 + \lfloor 3 \ln n \rfloor$).
    pub population_size: Size,
    /// Initial step size $\sigma$ in parameter-space units (default `0.3`).
    pub sigma: Real,
    /// RNG seed (`0` draws from [`SeedGenerator`](crate::randomnumbers::SeedGenerator)).
    pub seed: BigNatural,
    /// Optional lower bounds overriding the problem constraint.
    pub lower_bound: Array,
    /// Optional upper bounds overriding the problem constraint.
    pub upper_bound: Array,
    /// Optional initial mean overriding `problem.current_value()`.
    pub initial_mean: Array,
}

impl Default for CmaesConfiguration {
    fn default() -> Self {
        Self {
            population_size: 0,
            sigma: 0.3,
            seed: 0,
            lower_bound: Array::default(),
            upper_bound: Array::default(),
            initial_mean: Array::default(),
        }
    }
}

impl CmaesConfiguration {
    /// Creates a default `CmaesConfiguration`.
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets `population_size`.
    pub fn with_population_size(mut self, n: Size) -> Self {
        self.population_size = n;
        self
    }

    /// Sets `sigma` (must be positive).
    pub fn with_sigma(mut self, s: Real) -> Result<Self> {
        ql_require!(s > 0.0, "sigma must be positive");
        self.sigma = s;
        Ok(self)
    }

    /// Sets `seed`.
    pub fn with_seed(mut self, s: BigNatural) -> Self {
        self.seed = s;
        self
    }

    /// Sets explicit box bounds `(lo, up)`.
    pub fn with_bounds(mut self, lo: Array, up: Array) -> Self {
        self.lower_bound = lo;
        self.upper_bound = up;
        self
    }

    /// Sets `initial_mean`.
    pub fn with_initial_mean(mut self, m: Array) -> Self {
        self.initial_mean = m;
        self
    }
}

/// Covariance Matrix Adaptation Evolution Strategy (`QuantLib::Cmaes`).
#[derive(Debug, Clone)]
pub struct Cmaes {
    configuration: CmaesConfiguration,
    rng: MersenneTwisterUniformRng,
}

/// Alias matching `CMAES` naming.
pub type CMAES = Cmaes;

impl Default for Cmaes {
    fn default() -> Self {
        Self::new(CmaesConfiguration::default())
    }
}

impl Cmaes {
    /// Creates a `Cmaes` optimizer with the given [`CmaesConfiguration`].
    pub fn new(configuration: CmaesConfiguration) -> Self {
        let rng = MersenneTwisterUniformRng::new(configuration.seed);
        Self { configuration, rng }
    }

    /// Returns a reference to the configuration.
    pub const fn configuration(&self) -> &CmaesConfiguration {
        &self.configuration
    }

    /// Solves lower-triangular system $L t = b$.
    fn forward_substitution(l: &Matrix, b: &Array) -> Array {
        let n = b.len();
        let mut t = Array::new(n);
        for i in 0..n {
            let mut dot = 0.0;
            for j in 0..i {
                dot += l[(i, j)] * t[j];
            }
            t[i] = (b[i] - dot) / l[(i, i)];
        }
        t
    }
}

impl OptimizationMethod for Cmaes {
    #[expect(
        clippy::too_many_lines,
        reason = "direct port of QuantLib C++ algorithm"
    )]
    fn minimize(
        &mut self,
        problem: &mut Problem<'_>,
        end_criteria: &EndCriteria,
    ) -> Result<EndCriteriaType> {
        let mut ec_type = EndCriteriaType::None;
        problem.reset();

        let n = problem.current_value().len();
        ql_require!(n >= 1, "CMA-ES needs at least one dimension");

        let lambda = if self.configuration.population_size != 0 {
            self.configuration.population_size
        } else {
            4 + (3.0 * (n as Real).ln()).floor() as Size
        };
        ql_require!(lambda >= 2, "CMA-ES population size must be at least 2");

        let mu = lambda / 2;

        let mut weights = Array::new(mu);
        for i in 0..mu {
            weights[i] = f64::midpoint(lambda as Real, 1.0).ln() - ((i + 1) as Real).ln();
        }
        let w_sum: Real = weights.iter().sum();
        weights /= w_sum;

        let mu_eff = 1.0 / dot_product(&weights, &weights);
        let nf = n as Real;
        let c_sigma = (mu_eff + 2.0) / (nf + mu_eff + 5.0);
        let d_sigma = 1.0 + 2.0 * (((mu_eff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + c_sigma;
        let cc = (4.0 + mu_eff / nf) / (nf + 4.0 + 2.0 * mu_eff / nf);
        let c1 = 2.0 / ((nf + 1.3).powi(2) + mu_eff);
        let c_mu =
            (1.0 - c1).min(2.0 * (mu_eff - 2.0 + 1.0 / mu_eff) / ((nf + 2.0).powi(2) + mu_eff));
        let chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));

        let p_sigma_gain = (c_sigma * (2.0 - c_sigma) * mu_eff).sqrt();
        let p_cov_gain = (cc * (2.0 - cc) * mu_eff).sqrt();

        let mut mean = if self.configuration.initial_mean.is_empty() {
            problem.current_value().clone()
        } else {
            self.configuration.initial_mean.clone()
        };
        ql_require!(
            mean.len() == n,
            "initial mean size does not match problem dimension"
        );

        let mut sigma = self.configuration.sigma;
        let mut cov = Matrix::identity(n);
        let mut p_sigma = Array::new(n);
        let mut p_cov = Array::new(n);

        let lo = if self.configuration.lower_bound.is_empty() {
            problem.constraint().lower_bound(problem.current_value())
        } else {
            self.configuration.lower_bound.clone()
        };
        let up = if self.configuration.upper_bound.is_empty() {
            problem.constraint().upper_bound(problem.current_value())
        } else {
            self.configuration.upper_bound.clone()
        };
        ql_require!(
            lo.len() == n && up.len() == n,
            "bound size does not match problem dimension"
        );

        let mut best_x = mean.clone();
        let mut best_f = QL_MAX_REAL;

        let icn = InverseCumulativeNormal::default();

        let max_resample: Size = 10;
        let gamma = 1.0;
        let degenerate_scale = 1e-12;
        let pivot_floor = QL_EPSILON.sqrt();

        let mut x_samples = vec![Array::new(n); lambda];
        let mut y_samples = vec![Array::new(n); lambda];
        let mut f_samples = vec![0.0; lambda];
        let mut order: Vec<Size> = (0..lambda).collect();

        let mut g: Size = 0;
        let mut stat_state: Size = 0;
        let mut f_old = QL_MAX_REAL;

        while !end_criteria.check_max_iterations(g, &mut ec_type) {
            let mut l = cholesky_decomposition(&cov, true)?;
            for i in 0..n {
                if l[(i, i)].partial_cmp(&pivot_floor) != Some(std::cmp::Ordering::Greater) {
                    l[(i, i)] = pivot_floor;
                    for j in (i + 1)..n {
                        l[(j, i)] = 0.0;
                    }
                }
            }

            let mut z = Array::new(n);
            let mut y = Array::new(n);
            let mut x = Array::new(n);
            let mut x_clamped = Array::new(n);

            for k in 0..lambda {
                let mut is_feasible = false;
                for _attempt in 0..max_resample {
                    for zi in &mut z {
                        *zi = icn.value(self.rng.next().value);
                    }
                    y = &l * &z;
                    x = &mean + &(&y * sigma);

                    is_feasible = problem.constraint().test(&x);
                    if is_feasible {
                        for i in 0..n {
                            if x[i] < lo[i] || x[i] > up[i] {
                                is_feasible = false;
                                break;
                            }
                        }
                    }
                    if is_feasible {
                        break;
                    }
                }

                y_samples[k] = y.clone();
                if is_feasible {
                    f_samples[k] = problem.value(&x)?;
                    x_samples[k] = x.clone();
                } else {
                    for i in 0..n {
                        x_clamped[i] = x[i].clamp(lo[i], up[i]);
                    }
                    let excess = &x - &x_clamped;
                    let penalty = gamma * dot_product(&excess, &excess);
                    f_samples[k] = problem.value(&x_clamped)? + penalty;
                    x_samples[k] = x_clamped.clone();
                }
            }

            for (idx, item) in order.iter_mut().enumerate() {
                *item = idx;
            }
            order.sort_by(|&a, &b| f_samples[a].total_cmp(&f_samples[b]));

            let mut yw = Array::new(n);
            for i in 0..mu {
                yw += &(&y_samples[order[i]] * weights[i]);
            }

            mean += &(&yw * sigma);

            if f_samples[order[0]] < best_f {
                best_f = f_samples[order[0]];
                best_x = x_samples[order[0]].clone();
            }

            let c_inv_sqrt_yw = Self::forward_substitution(&l, &yw);

            p_sigma = &(&p_sigma * (1.0 - c_sigma)) + &(&c_inv_sqrt_yw * p_sigma_gain);
            let p_sigma_norm = norm2(&p_sigma);

            let h_sigma_lhs =
                p_sigma_norm / (1.0 - (1.0 - c_sigma).powf(2.0 * ((g + 1) as Real))).sqrt();
            let h_sigma = if h_sigma_lhs < (1.4 + 2.0 / (nf + 1.0)) * chi_n {
                1.0
            } else {
                0.0
            };

            p_cov = &(&p_cov * (1.0 - cc)) + &(&yw * (h_sigma * p_cov_gain));

            let delta_h = (1.0 - h_sigma) * cc * (2.0 - cc);

            let mut rank_mu = Matrix::zeros(n, n);
            for i in 0..mu {
                let yi = &y_samples[order[i]];
                rank_mu += &(outer_product(yi, yi) * weights[i]);
            }

            cov = &(&cov * (1.0 - c1 - c_mu))
                + &((outer_product(&p_cov, &p_cov) + &(&cov * delta_h)) * c1)
                + &(rank_mu * c_mu);

            sigma *= ((c_sigma / d_sigma) * (p_sigma_norm / chi_n - 1.0)).exp();

            let mut max_variance: Real = 0.0;
            for i in 0..n {
                max_variance = max_variance.max(cov[(i, i)]);
            }

            if sigma * max_variance.sqrt() < degenerate_scale {
                ec_type = EndCriteriaType::StationaryFunctionValue;
                break;
            }

            if end_criteria.check_stationary_function_value(
                f_old,
                best_f,
                &mut stat_state,
                &mut ec_type,
            ) {
                break;
            }

            f_old = best_f;
            g += 1;
        }

        problem.set_current_value(best_x);
        problem.set_function_value(best_f);
        Ok(ec_type)
    }
}
