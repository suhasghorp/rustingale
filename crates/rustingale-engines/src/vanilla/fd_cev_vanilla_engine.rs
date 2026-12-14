//! Finite-difference engine for vanilla options under the CEV model
//! (`ql/pricingengines/vanilla/fdcevvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Payoff, Real, Result, Size, StrikedPayoff, StrikedTypePayoff, ql_require};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_methods::finitedifferences::{
    Fdm1DimSolver, FdmBoundaryCondition, FdmBoundaryConditionSet, FdmBoundarySide,
    FdmCellAveragingInnerValue, FdmInnerValueCalculator, FdmMesher, FdmMesherComposite,
    FdmSchemeDesc, FdmSolverDesc, FdmTimeDepDirichletBoundary,
};
use rustingale_models::finitedifferences::{
    FdmCev1dMesher, FdmCevOp, fdm_discount_dirichlet_boundary, vanilla_step_conditions,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::CevCalculator;
use super::expired_results;

/// Prices vanilla options on a CEV forward by finite differences
/// (`QuantLib::FdCEVVanillaEngine`).
///
/// The grid is [`FdmCev1dMesher`], concentrated at the strike. The upper
/// boundary takes the closed-form price of an option on the boundary's
/// forward, with at least a day to expiry; when the forward can reach zero
/// (`delta < 2`), the lower boundary is the payoff there, discounted.
/// European, American and Bermudan exercise are handled. Value, delta,
/// gamma and theta are given. Deviation: C++ accepts any striked payoff,
/// though its upper boundary prices a plain vanilla one; here other payoffs
/// are an error. An option whose exercise date is before the curve's
/// reference date is expired and worth nothing; one expiring on it is
/// worth its intrinsic value, without greeks (C++ counts it as expired,
/// and the grid is undefined there).
#[derive(Clone)]
pub struct FdCevVanillaEngine {
    f0: Real,
    alpha: Real,
    beta: Real,
    discount_curve: Arc<dyn YieldTermStructure>,
    t_grid: Size,
    x_grid: Size,
    damping_steps: Size,
    scaling_factor: Real,
    eps: Real,
    scheme: FdmSchemeDesc,
}

impl std::fmt::Debug for FdCevVanillaEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdCevVanillaEngine")
            .field("f0", &self.f0)
            .field("alpha", &self.alpha)
            .field("beta", &self.beta)
            .field("t_grid", &self.t_grid)
            .field("x_grid", &self.x_grid)
            .field("damping_steps", &self.damping_steps)
            .field("scaling_factor", &self.scaling_factor)
            .field("eps", &self.eps)
            .field("scheme", &self.scheme)
            .finish_non_exhaustive()
    }
}

impl FdCevVanillaEngine {
    /// Engine for `f0`, `alpha`, `beta`, discounting on `discount_curve`,
    /// with C++'s defaults: 50 time steps, 400 grid points, no damping,
    /// scaling factor 1, `eps` 1e-4, Douglas.
    pub fn new(
        f0: Real,
        alpha: Real,
        beta: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            f0,
            alpha,
            beta,
            discount_curve,
            t_grid: 50,
            x_grid: 400,
            damping_steps: 0,
            scaling_factor: 1.0,
            eps: 1e-4,
            scheme: FdmSchemeDesc::douglas(),
        }
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Uses `x_grid` grid points.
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

    /// Scales the grid's bounds out (upper) and in (lower) by `scaling_factor`.
    #[must_use]
    pub const fn with_scaling_factor(mut self, scaling_factor: Real) -> Self {
        self.scaling_factor = scaling_factor;
        self
    }

    /// Bounds the grid at the `eps` and `1 - eps` quantiles.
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

impl PricingEngine<VanillaOption> for FdCevVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &VanillaOption) -> Result<OptionResults> {
        let StrikedPayoff::PlainVanilla(payoff) = *option.payoff() else {
            return Err(rustingale_core::QlError::InvalidArgument(
                "non-plain payoff given".to_owned(),
            ));
        };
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

        let cev_mesher = FdmCev1dMesher::new(
            self.x_grid,
            self.f0,
            self.alpha,
            self.beta,
            maturity_time,
            self.eps,
            self.scaling_factor,
            Some((payoff.strike(), 0.1)),
        )?;
        let locations = rustingale_methods::finitedifferences::Fdm1dMesher::locations(&cev_mesher);
        let (lower_bound, upper_bound) = (locations[0], locations[locations.len() - 1]);
        let mesher: Arc<dyn FdmMesher> =
            Arc::new(FdmMesherComposite::from_1d(Arc::new(cev_mesher))?);

        let calculator: Arc<dyn FdmInnerValueCalculator> =
            Arc::new(FdmCellAveragingInnerValue::new(
                Arc::new(move |f| payoff.value(f)),
                Arc::clone(&mesher),
                0,
            ));
        let conditions =
            vanilla_step_conditions(&[], exercise, &mesher, &calculator, reference_date, dc)?;

        // the upper boundary prices an option on the boundary's forward
        let upper = CevCalculator::new(upper_bound, self.alpha, self.beta)?;
        let curve = Arc::clone(r_ts);
        let upper_price = move |t: Real| {
            let time_to_expiry = (1.0 / 365.0_f64).max(maturity_time - t);
            let discount = |t| curve.discount_time(t, false).unwrap_or(Real::NAN);
            // NaN if the price cannot be computed: the solution shows it
            discount(maturity_time) / discount(t)
                * upper
                    .value(payoff.option_type(), payoff.strike(), time_to_expiry)
                    .unwrap_or(Real::NAN)
        };
        let mut boundaries: Vec<Arc<dyn FdmBoundaryCondition>> =
            vec![Arc::new(FdmTimeDepDirichletBoundary::new(
                mesher.as_ref(),
                upper_price,
                0,
                FdmBoundarySide::Upper,
            )?)];
        let delta = (1.0 - 2.0 * self.beta) / (1.0 - self.beta);
        if delta < 2.0 {
            boundaries.push(Arc::new(fdm_discount_dirichlet_boundary(
                mesher.as_ref(),
                Arc::clone(r_ts),
                maturity_time,
                payoff.value(lower_bound),
                0,
                FdmBoundarySide::Lower,
            )?));
        }

        let desc = FdmSolverDesc {
            mesher: Arc::clone(&mesher),
            bc_set: FdmBoundaryConditionSet::new(boundaries),
            condition: Arc::new(conditions),
            calculator,
            maturity: maturity_time,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let op = FdmCevOp::new(&mesher, Arc::clone(r_ts), self.alpha, self.beta, 0)?;
        let solver = Fdm1DimSolver::new(&desc, self.scheme, Box::new(op))?;
        ql_require!(
            (lower_bound..=upper_bound).contains(&self.f0),
            "the forward lies outside the grid"
        );
        Ok(OptionResults {
            delta: Some(solver.derivative_x(self.f0)?),
            gamma: Some(solver.derivative_xx(self.f0)?),
            theta: solver.theta_at(self.f0)?,
            ..OptionResults::from_value(solver.interpolate_at(self.f0)?)
        })
    }
}
