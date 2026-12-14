//! Finite-difference engine for vanilla options under the SABR model
//! (`ql/pricingengines/vanilla/fdsabrvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, QlError, Real, Result, Size, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::interpolations::validate_sabr_parameters;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, Fdm1dMesher, Fdm2DimSolver, FdmBoundaryCondition,
    FdmBoundaryConditionSet, FdmBoundarySide, FdmCellAveragingInnerValue, FdmInnerValueCalculator,
    FdmMesher, FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc,
};
use rustingale_models::finitedifferences::{
    FdmCev1dMesher, FdmSabrOp, fdm_discount_dirichlet_boundary, vanilla_step_conditions,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::expired_results;

/// Prices vanilla options on a SABR forward by finite differences
/// (`QuantLib::FdSabrVanillaEngine`).
///
/// The forward's grid is [`FdmCev1dMesher`] for the volatility's upper
/// quartile, concentrated at the strike; the log volatility's is
/// concentrated at `ln alpha` and spans the `eps` quantiles. Both forward
/// boundaries are the payoff there, discounted. European, American and
/// Bermudan exercise are handled; only the value is given, as in C++.
///
/// An option whose exercise date is before the curve's reference date is
/// expired and worth nothing; one expiring on it is worth its intrinsic
/// value (C++ counts it as expired, and the grid is undefined there).
#[derive(Clone)]
pub struct FdSabrVanillaEngine {
    f0: Real,
    alpha: Real,
    beta: Real,
    nu: Real,
    rho: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    t_grid: Size,
    f_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    scaling_factor: Real,
    eps: Real,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdSabrVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdSabrVanillaEngine")
            .field("f0", &self.f0)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("nu", &self.nu)
            .field("rho", &self.rho)
            .field("t_grid", &self.t_grid)
            .field("f_grid", &self.f_grid)
            .field("x_grid", &self.x_grid)
            .finish_non_exhaustive()
    }
}

impl FdSabrVanillaEngine {
    /// Engine for the SABR parameters, discounting on `discount_curve`,
    /// with C++'s defaults: 50 time steps, 400 forward and 50 volatility
    /// grid points, no damping, scaling factor 1, `eps` 1e-4, Hundsdorfer.
    ///
    /// # Errors
    /// Returns an error if the parameters are not valid SABR parameters or
    /// `beta` is not below 1.
    pub fn new(
        f0: Real,
        alpha: Real,
        beta: Real,
        nu: Real,
        rho: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        // as in C++, beta is checked separately: it must lie in [0, 1)
        validate_sabr_parameters(alpha, 0.5, nu, rho)?;
        ql_require!(
            beta < 1.0,
            "beta must be smaller than 1.0: {beta} not allowed"
        );
        Ok(Self {
            f0,
            alpha,
            beta,
            nu,
            rho,
            discount_curve,
            t_grid: 50,
            f_grid: 400,
            x_grid: 50,
            damping_steps: 0,
            scaling_factor: 1.0,
            eps: 1e-4,
            scheme: FdmSchemeDesc::hundsdorfer(),
        })
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `f_grid` forward grid points.
    #[must_use]
    pub const fn with_f_grid(mut self, f_grid: Size) -> Self {
        self.f_grid = f_grid;
        self
    }

    /// Uses `x_grid` log-volatility grid points.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.x_grid = x_grid;
        self
    }

    /// Takes `damping_steps` implicit Euler steps before the scheme's.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Scales both grids' ranges by `scaling_factor`.
    #[must_use]
    pub const fn with_scaling_factor(mut self, scaling_factor: Real) -> Self {
        self.scaling_factor = scaling_factor;
        self
    }

    /// Bounds the grids at the `eps` and `1 - eps` quantiles.
    #[must_use]
    pub const fn with_eps(mut self, eps: Real) -> Self {
        self.eps = eps;
        self
    }

    /// Uses `scheme` for time stepping.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }
}

impl PricingEngine<VanillaOption> for FdSabrVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let payoff = *option.payoff();
        let r_ts = &self.discount_curve;
        let dc = r_ts.day_counter();
        let reference_date = r_ts.reference_date();
        let exercise = option.exercise();
        let maturity_date = exercise.last_date()?;
        if maturity_date < reference_date {
            return Ok(expired_results());
        }
        let maturity_time = dc.year_fraction(reference_date, maturity_date);
        if maturity_time <= 0.0 {
            return Ok(OptionResults::from_value(payoff.value(self.f0)));
        }

        let normal = InverseCumulativeNormal::standard();
        let upper_alpha = self.alpha * (self.nu * maturity_time.sqrt() * normal.value(0.75)).exp();
        let cev_mesher = FdmCev1dMesher::new(
            self.f_grid,
            self.f0,
            upper_alpha,
            self.beta,
            maturity_time,
            self.eps,
            self.scaling_factor,
            Some((payoff.strike(), 0.025)),
        )?;
        let locations = cev_mesher.locations();
        let (lower_bound, upper_bound) = (locations[0], locations[locations.len() - 1]);

        let log_alpha = self.alpha.ln();
        let log_drift = -0.5 * self.nu * self.nu * maturity_time;
        let vol_range =
            self.nu * maturity_time.sqrt() * normal.value(1.0 - self.eps) * self.scaling_factor;
        let x_mesher = Concentrating1dMesher::single_point(
            log_alpha + log_drift - vol_range,
            log_alpha + log_drift + vol_range,
            self.x_grid,
            Some((log_alpha, 0.1)),
            false,
        )?;
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(vec![
            Arc::new(cev_mesher),
            Arc::new(x_mesher),
        ])?);

        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(FdmCellAveragingInnerValue::new(
                Arc::new(move |f| payoff.value(f)),
                Arc::clone(&mesher),
                0,
            ));
        let conditions =
            vanilla_step_conditions(&[], exercise, &mesher, &calculator, reference_date, dc)?;

        let boundaries: Vec<Arc<dyn FdmBoundaryCondition>> = vec![
            Arc::new(fdm_discount_dirichlet_boundary(
                mesher.as_ref(),
                Arc::clone(r_ts),
                maturity_time,
                payoff.value(upper_bound),
                0,
                FdmBoundarySide::Upper,
            )?),
            Arc::new(fdm_discount_dirichlet_boundary(
                mesher.as_ref(),
                Arc::clone(r_ts),
                maturity_time,
                payoff.value(lower_bound),
                0,
                FdmBoundarySide::Lower,
            )?),
        ];

        let desc = FdmSolverDesc {
            mesher: Arc::clone(&mesher),
            bc_set: FdmBoundaryConditionSet::new(boundaries),
            condition: Arc::new(conditions),
            calculator,
            maturity: maturity_time,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let op = FdmSabrOp::new(&mesher, Arc::clone(r_ts), self.beta, self.nu, self.rho)?;
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;
        if !(lower_bound..=upper_bound).contains(&self.f0) {
            return Err(QlError::InvalidArgument(
                "the forward lies outside the grid".to_owned(),
            ));
        }
        Ok(OptionResults::from_value(
            solver.interpolate_at(self.f0, log_alpha)?,
        ))
    }
}
