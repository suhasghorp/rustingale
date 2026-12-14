//! Risk-neutral terminal log-spot density calculator for the Heston model
//! (`QuantLib::HestonRNDCalculator`).
//!
//! Reference: A. Dragulescu, V. Yakovenko (2002), "Probability distribution of
//! returns in the Heston model with stochastic volatility".

use crate::processes::GeneralizedBlackScholesProcess;
use crate::processes::heston::HestonProcess;
use crate::rnd::bsm::BsmRndCalculator;
use crate::rnd::{InvCdfHelper, RiskNeutralDensityCalculator};
use num_complex::Complex64;
use rustingale_core::constants::M_TWOPI;
use rustingale_core::{QL_EPSILON, Real, Result, Size, Time};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_time::Calendar;
use rustingale_time::calendars::NullCalendar;
use std::sync::Arc;

/// Risk-neutral log-spot ($x = \ln S$) density calculator for [`HestonProcess`]
/// (`QuantLib::HestonRNDCalculator`).
#[derive(Clone, Debug)]
pub struct HestonRndCalculator {
    process: Arc<HestonProcess>,
    x0: Real,
    integration_eps: Real,
    max_integration_iterations: Size,
}

impl HestonRndCalculator {
    /// Creates a `HestonRndCalculator` with custom integration tolerance and max evaluations.
    pub fn with_params(
        process: Arc<HestonProcess>,
        integration_eps: Real,
        max_integration_iterations: Size,
    ) -> Result<Self> {
        let x0 = process.s0().value()?.ln();
        Ok(Self {
            process,
            x0,
            integration_eps,
            max_integration_iterations,
        })
    }

    /// Creates a `HestonRndCalculator` with QuantLib's defaults (`eps = 1e-6`, `max_iter = 10000`).
    pub fn new(process: Arc<HestonProcess>) -> Result<Self> {
        Self::with_params(process, 1.0e-6, 10_000)
    }

    fn x_t(&self, x: Real, t: Time) -> Result<Real> {
        let dr = self.process.risk_free_rate().discount_time(t, false)?;
        let dq = self.process.dividend_yield().discount_time(t, false)?;
        Ok(x - self.x0 + (dr / dq).ln())
    }

    fn c_inf(&self, t: Time) -> Real {
        let rho = self.process.rho();
        let sigma = self.process.sigma();
        let v0 = self.process.v0();
        let kappa = self.process.kappa();
        let theta = self.process.theta();
        10.0_f64.min(0.0001_f64.max((1.0 - rho * rho).sqrt() / sigma)) * (v0 + kappa * theta * t)
    }

    fn phi(&self, p_x: Real, x_t: Real, t: Time) -> Complex64 {
        let kappa = self.process.kappa();
        let theta = self.process.theta();
        let sigma = self.process.sigma();
        let rho = self.process.rho();
        let v0 = self.process.v0();
        let sigma2 = sigma * sigma;

        let g = Complex64::new(kappa, rho * sigma * p_x);
        let o = (g * g + Complex64::new(p_x * p_x, -p_x) * sigma2).sqrt();
        let gamma_ratio = (g - o) / (g + o);
        let exp_ot = (-o * t).exp();

        2.0 * (Complex64::new(0.0, p_x * x_t)
            - Complex64::new(p_x * p_x, -p_x) * v0
                / (g + o * (Complex64::from(1.0) + exp_ot) / (Complex64::from(1.0) - exp_ot))
            + ((g - o) * t
                - 2.0
                    * ((Complex64::from(1.0) - gamma_ratio * exp_ot)
                        / (Complex64::from(1.0) - gamma_ratio))
                        .ln())
                * (kappa * theta / sigma2))
            .exp()
    }
}

impl RiskNeutralDensityCalculator for HestonRndCalculator {
    fn pdf(&self, x: Real, t: Time) -> Result<Real> {
        let x_t = self.x_t(x, t)?;
        let c_inf = self.c_inf(t);
        let integrator = GaussLobattoIntegral::with_defaults(
            self.max_integration_iterations,
            0.1 * self.integration_eps,
        )?;
        let val = integrator.integrate(
            &|u| {
                if u < QL_EPSILON {
                    0.0
                } else {
                    let u_x = -u.ln() / c_inf;
                    (self.phi(u_x, x_t, t) / (u * c_inf)).re
                }
            },
            0.0,
            1.0,
        )?;
        Ok(val / M_TWOPI)
    }

    fn cdf(&self, x: Real, t: Time) -> Result<Real> {
        let x_t = self.x_t(x, t)?;
        let c_inf = self.c_inf(t);
        let integrator = GaussLobattoIntegral::with_defaults(
            self.max_integration_iterations,
            0.1 * self.integration_eps,
        )?;
        let val = integrator.integrate(
            &|p_x| {
                if p_x < QL_EPSILON {
                    0.0
                } else {
                    let u_x = QL_EPSILON.max(-p_x.ln() / c_inf);
                    (self.phi(u_x, x_t, t) / (Complex64::new(0.0, u_x) * (p_x * c_inf))).re
                }
            },
            0.0,
            1.0,
        )?;
        Ok(val / M_TWOPI + 0.5)
    }

    fn invcdf(&self, p: Real, t: Time) -> Result<Real> {
        let v0 = self.process.v0();
        let kappa = self.process.kappa();
        let theta = self.process.theta();
        let exp_vol = (theta + (v0 - theta) * (1.0 - (-kappa * t).exp()) / (t * kappa)).sqrt();

        let rf = self.process.risk_free_rate();
        let vol_ts = Arc::new(BlackConstantVol::new(
            rf.reference_date(),
            Calendar::from(NullCalendar::new()),
            exp_vol,
            rf.day_counter().clone(),
        ));
        let bsm = Arc::new(GeneralizedBlackScholesProcess::with_constant_vol(
            Arc::clone(self.process.s0()),
            Arc::clone(self.process.dividend_yield()),
            Arc::clone(rf),
            vol_ts,
        )?);
        let guess = BsmRndCalculator::new(bsm).invcdf(p, t)?;
        InvCdfHelper::with_default_step(
            self,
            guess,
            0.1 * self.integration_eps,
            self.max_integration_iterations,
        )
        .inverse_cdf(p, t)
    }
}
