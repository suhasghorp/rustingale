//! Stochastic volatility processes scaling a market model's covariance
//! (`ql/models/marketmodels/evolvers/marketmodelvolprocess.hpp` and
//! `evolvers/volprocesses/squarerootandersen.{hpp,cpp}`).

use std::fmt;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::CumulativeNormalDistribution;

/// Volatility multiplier evolved alongside the rates, driven by its own variates
/// (`QuantLib::MarketModelVolProcess`).
pub trait MarketModelVolProcess: Send + Sync + fmt::Debug {
    /// Number of Gaussian variates consumed per evolution step.
    fn variates_per_step(&self) -> Size;
    /// Number of steps (as the C++ reports it).
    fn number_steps(&self) -> Size;
    /// Restarts at the initial state.
    fn next_path(&mut self);
    /// Evolves one step from `variates` and returns the step weight.
    fn next_step(&mut self, variates: &[Real]) -> Real;
    /// Volatility multiplier over the last step.
    ///
    /// # Errors
    /// Returns an error before the first step.
    fn step_sd(&self) -> Result<Real>;
    /// Current state variables.
    fn state_variables(&self) -> Vec<Real>;
    /// Number of state variables.
    fn number_state_variables(&self) -> Size;
    /// Boxed copy.
    fn boxed_clone(&self) -> Box<dyn MarketModelVolProcess>;
}

impl Clone for Box<dyn MarketModelVolProcess> {
    fn clone(&self) -> Self {
        self.boxed_clone()
    }
}

/// Square-root (CIR) variance evolved with Andersen's quadratic-exponential scheme
/// (`QuantLib::SquareRootAndersen`).
///
/// As in QuantLib, `exp(−k·dt)` is only filled in from the second evolution step on, so
/// the sub-steps of the first step use zero; this is kept for parity with the C++ results.
#[derive(Debug, Clone)]
pub struct SquareRootAndersen {
    theta: Real,
    k: Real,
    epsilon: Real,
    v0: Real,
    number_sub_steps: Size,
    dt: Vec<Time>,
    e_minus_k_dt: Vec<Real>,
    w1: Real,
    w2: Real,
    psi_c: Real,
    v: Real,
    current_step: Size,
    sub_step: Size,
    v_path: Vec<Real>,
    normal_cdf: CumulativeNormalDistribution,
}

impl SquareRootAndersen {
    /// Creates the process with `number_sub_steps` sub-steps per evolution step; the
    /// step variance averages the sub-step end points with weights `w1`, `w2`, and
    /// `cut_point` switches between the quadratic and exponential branches.
    ///
    /// # Errors
    /// Returns an error if `evolution_times` is empty or not strictly increasing.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        mean_level: Real,
        reversion_speed: Real,
        vol_var: Real,
        v0: Real,
        evolution_times: &[Time],
        number_sub_steps: Size,
        w1: Real,
        w2: Real,
        cut_point: Real,
    ) -> Result<Self> {
        ql_require!(!evolution_times.is_empty(), "no evolution times given");
        let total = evolution_times.len() * number_sub_steps;
        let mut dt = vec![0.0; total];
        let mut e_minus_k_dt = vec![0.0; total];
        dt[..number_sub_steps].fill(evolution_times[0] / number_sub_steps as Real);
        for (i, w) in evolution_times.windows(2).enumerate() {
            let step_dt = (w[1] - w[0]) / number_sub_steps as Real;
            ql_require!(step_dt > 0.0, "Steps must be of positive size.");
            let range = (i + 1) * number_sub_steps..(i + 2) * number_sub_steps;
            dt[range.clone()].fill(step_dt);
            e_minus_k_dt[range].fill((-reversion_speed * step_dt).exp());
        }
        let mut v_path = vec![0.0; total + 1];
        v_path[0] = v0;
        Ok(Self {
            theta: mean_level,
            k: reversion_speed,
            epsilon: vol_var,
            v0,
            number_sub_steps,
            dt,
            e_minus_k_dt,
            w1,
            w2,
            psi_c: cut_point,
            v: v0,
            current_step: 0,
            sub_step: 0,
            v_path,
            normal_cdf: CumulativeNormalDistribution::standard(),
        })
    }

    fn do_one_sub_step(&self, vt: Real, z: Real, j: Size) -> Real {
        let e = self.e_minus_k_dt[j];
        let (theta, eps2, k) = (self.theta, self.epsilon * self.epsilon, self.k);
        let m = theta + (vt - theta) * e;
        let s2 = vt * eps2 * e * (1.0 - e) / k + theta * eps2 * (1.0 - e) * (1.0 - e) / (2.0 * k);
        let psi = s2 / (m * m);
        if psi <= self.psi_c {
            let psi_inv = 1.0 / psi;
            let b2 = 2.0 * psi_inv - 1.0 + (2.0 * psi_inv * (2.0 * psi_inv - 1.0)).sqrt();
            let b = b2.sqrt();
            let a = m / (1.0 + b2);
            a * (b + z) * (b + z)
        } else {
            let p = (psi - 1.0) / (psi + 1.0);
            let beta = (1.0 - p) / m;
            let u = self.normal_cdf.value(z);
            if u < p {
                0.0
            } else {
                ((1.0 - p) / (1.0 - u)).ln() / beta
            }
        }
    }
}

impl MarketModelVolProcess for SquareRootAndersen {
    fn variates_per_step(&self) -> Size {
        self.number_sub_steps
    }
    fn number_steps(&self) -> Size {
        self.dt.len() * self.number_sub_steps
    }
    fn next_path(&mut self) {
        self.v = self.v0;
        self.current_step = 0;
        self.sub_step = 0;
    }
    fn next_step(&mut self, variates: &[Real]) -> Real {
        for &z in &variates[..self.number_sub_steps] {
            self.v = self.do_one_sub_step(self.v, z, self.sub_step);
            self.sub_step += 1;
            self.v_path[self.sub_step] = self.v;
        }
        self.current_step += 1;
        1.0
    }
    fn step_sd(&self) -> Result<Real> {
        ql_require!(
            self.current_step > 0,
            "nextStep must be called before stepSd"
        );
        let start = (self.current_step - 1) * self.number_sub_steps;
        let variance: Real = (start..start + self.number_sub_steps)
            .map(|k| self.w1 * self.v_path[k] + self.w2 * self.v_path[k + 1])
            .sum::<Real>()
            / self.number_sub_steps as Real;
        Ok(variance.sqrt())
    }
    fn state_variables(&self) -> Vec<Real> {
        vec![self.v]
    }
    fn number_state_variables(&self) -> Size {
        1
    }
    fn boxed_clone(&self) -> Box<dyn MarketModelVolProcess> {
        Box::new(self.clone())
    }
}
