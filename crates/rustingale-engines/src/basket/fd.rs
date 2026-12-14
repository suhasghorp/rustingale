//! Finite-difference engines for basket options on Black-Scholes assets:
//! two assets on their log prices
//! (`ql/pricingengines/basket/fd2dblackscholesvanillaengine.{hpp,cpp}`) and
//! any number on their principal components
//! (`fdndimblackscholesvanillaengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_instruments::{BasketOption, BasketPayoff, OptionResults, PricingEngine};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::matrix_utilities::{SymmetricSchurDecomposition, get_covariance};
use rustingale_math::{Array, Matrix};
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, Fdm2DimSolver, FdmBoundaryConditionSet, FdmInnerValueCalculator,
    FdmLinearOpIterator, FdmMesher, FdmMesherComposite, FdmNdimSolver, FdmSchemeDesc,
    FdmSolverDesc, Predefined1dMesher,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_models::finitedifferences::{
    Fdm2dBlackScholesOp, FdmBlackScholesMesherParams, FdmBlackScholesVolatility, FdmWienerOp,
    fdm_black_scholes_mesher, vanilla_step_conditions,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::ExerciseType;

use super::extractor;
use crate::vanilla::expired_results;

/// The basket payoff on the exponentials of the mesh coordinates (C++
/// `FdmLogBasketInnerValue`).
struct FdmLogBasketInnerValue {
    payoff: BasketPayoff,
    mesher: Arc<dyn FdmMesher>,
}

impl FdmInnerValueCalculator for FdmLogBasketInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        let prices: Vec<Real> = (0..self.mesher.layout().dim().len())
            .map(|i| self.mesher.location(iter, i).exp())
            .collect();
        self.payoff.value(&prices)
    }
}

/// Prices European, American and Bermudan options on two Black-Scholes
/// assets by finite differences on their log prices
/// (`QuantLib::Fd2dBlackScholesVanillaEngine`).
///
/// Defaults as in C++: a 100 × 100 grid concentrated at the spots, 50 time
/// steps, no damping steps, the Hundsdorfer scheme and Black volatility.
/// The results are the value, delta and gamma (summed over both assets,
/// the cross gamma twice) and theta.
#[derive(Clone, Debug)]
pub struct Fd2dBlackScholesVanillaEngine {
    p1: Arc<GeneralizedBlackScholesProcess>,
    p2: Arc<GeneralizedBlackScholesProcess>,
    correlation: Real,
    x_grid: Size,
    y_grid: Size,
    t_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
    volatility: FdmBlackScholesVolatility,
}

impl Fd2dBlackScholesVanillaEngine {
    /// The engine on `p1` and `p2` correlated by `correlation`.
    pub fn new(
        p1: Arc<GeneralizedBlackScholesProcess>,
        p2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
    ) -> Self {
        Self {
            p1,
            p2,
            correlation,
            x_grid: 100,
            y_grid: 100,
            t_grid: 50,
            damping_steps: 0,
            scheme: FdmSchemeDesc::hundsdorfer(),
            volatility: FdmBlackScholesVolatility::Black,
        }
    }

    /// Uses `x_grid` points for the first asset and `y_grid` for the second.
    #[must_use]
    pub const fn with_grid(mut self, x_grid: Size, y_grid: Size) -> Self {
        self.x_grid = x_grid;
        self.y_grid = y_grid;
        self
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Starts with `damping_steps` implicit Euler steps.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Uses `scheme`.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }

    /// Takes the volatility as `volatility` says.
    #[must_use]
    pub const fn with_volatility(mut self, volatility: FdmBlackScholesVolatility) -> Self {
        self.volatility = volatility;
        self
    }
}

impl PricingEngine<BasketOption> for Fd2dBlackScholesVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let (p1, p2) = (&self.p1, &self.p2);
        let exercise = option.exercise();
        let risk_free = p1.risk_free_rate();
        let maturity_date = exercise.last_date()?;
        if maturity_date < risk_free.reference_date() {
            return Ok(expired_results());
        }
        if maturity_date == risk_free.reference_date() {
            return extractor::expiry_day_results(&[Arc::clone(p1), Arc::clone(p2)], option);
        }

        // 1. Mesher: each asset's, concentrated at its spot
        let maturity = p1.time(maturity_date)?;
        let asset_mesher = |process: &GeneralizedBlackScholesProcess,
                            size: Size|
         -> Result<Arc<dyn Fdm1dMesher>> {
            let params = FdmBlackScholesMesherParams {
                c_point: Some((process.x0(), 0.1)),
                ..FdmBlackScholesMesherParams::default()
            };
            Ok(Arc::new(fdm_black_scholes_mesher(
                size,
                process,
                maturity,
                process.x0(),
                &params,
                &[],
            )?))
        };
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            asset_mesher(p1, self.x_grid)?,
            asset_mesher(p2, self.y_grid)?,
        )?);

        // 2. Calculator and step conditions
        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmLogBasketInnerValue {
            payoff: option.payoff().clone(),
            mesher: Arc::clone(&mesher),
        });
        let conditions = vanilla_step_conditions(
            &[],
            exercise,
            &mesher,
            &calculator,
            risk_free.reference_date(),
            risk_free.day_counter(),
        )?;

        // 3. Solver, no boundary conditions
        let desc = FdmSolverDesc {
            mesher: Arc::clone(&mesher),
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };
        let op = match self.volatility {
            FdmBlackScholesVolatility::Black => {
                Fdm2dBlackScholesOp::new(&mesher, Arc::clone(p1), Arc::clone(p2), self.correlation)?
            }
            FdmBlackScholesVolatility::Local {
                illegal_local_vol_overwrite,
            } => Fdm2dBlackScholesOp::with_local_vol(
                &mesher,
                Arc::clone(p1),
                Arc::clone(p2),
                self.correlation,
                illegal_local_vol_overwrite,
            )?,
        };
        let solver = Fdm2DimSolver::new(&desc, self.scheme, Box::new(op))?;

        // 4. Results in the asset prices (C++ `Fdm2dBlackScholesSolver`)
        let (u, v) = (p1.x0(), p2.x0());
        let (x, y) = (u.ln(), v.ln());
        let delta_x = solver.derivative_x(x, y)? / u;
        let delta_y = solver.derivative_y(x, y)? / v;
        let gamma_x = (solver.derivative_xx(x, y)? - solver.derivative_x(x, y)?) / (u * u);
        let gamma_y = (solver.derivative_yy(x, y)? - solver.derivative_y(x, y)?) / (v * v);
        let gamma_xy = solver.derivative_xy(x, y)? / (u * v);
        Ok(OptionResults {
            delta: Some(delta_x + delta_y),
            gamma: Some(gamma_x + gamma_y + 2.0 * gamma_xy),
            theta: solver.theta_at(x, y)?,
            ..OptionResults::from_value(solver.interpolate_at(x, y)?)
        })
    }
}

/// The basket payoff on the principal components of the log prices (C++
/// `detail::FdmPCABasketInnerValue`): the prices are
/// `exp(Q x - v t / 2 + ln S0) q(t) / r(t)`, `Q` the covariance's
/// eigenvectors and `v` the variances, with `q` and `r` the dividend and
/// risk-free discount factors.
struct FdmPcaBasketInnerValue {
    payoff: BasketPayoff,
    mesher: Arc<dyn FdmMesher>,
    log_s0: Array,
    variances: Array,
    q_ts: Vec<Arc<dyn YieldTermStructure>>,
    r_ts: Arc<dyn YieldTermStructure>,
    q: Matrix,
}

impl FdmInnerValueCalculator for FdmPcaBasketInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        let n = self.log_s0.len();
        let rf = self.r_ts.discount_time(t, false)?;
        let x = Array::from_vec((0..n).map(|i| self.mesher.location(iter, i)).collect());
        let qx = &self.q * &x;
        let prices = (0..n)
            .map(|i| {
                let qf = self.q_ts[i].discount_time(t, false)?;
                Ok((qx[i] - 0.5 * self.variances[i] * t + self.log_s0[i]).exp() * qf / rf)
            })
            .collect::<Result<Vec<Real>>>()?;
        self.payoff.value(&prices)
    }
}

/// Prices European, American and Bermudan options on any number of
/// correlated Black-Scholes assets by finite differences on the principal
/// components of their log prices (`QuantLib::FdndimBlackScholesVanillaEngine`).
///
/// Each component gets a grid of `1.3 sqrt(lambda T)` times the normal
/// quantiles from `1e-4` to `1 - 1e-4`. With one grid size the largest
/// component gets it and the others `size (lambda / lambda_max)^0.1`, at
/// least 4. Defaults as in C++: 50 time steps, no damping steps, the Douglas
/// scheme. Only the value is given.
///
/// C++ stops at four assets, a compile-time limit of its solver; here any
/// number is allowed.
#[derive(Clone, Debug)]
pub struct FdndimBlackScholesVanillaEngine {
    processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
    correlation: Matrix,
    x_grids: Vec<Size>,
    t_grid: Size,
    damping_steps: Size,
    scheme: FdmSchemeDesc,
}

impl FdndimBlackScholesVanillaEngine {
    /// The engine on `processes` correlated by `correlation`, the largest
    /// principal component on `x_grid` points.
    ///
    /// # Errors
    /// Returns an error if no process is given or the correlation matrix
    /// does not match them.
    pub fn new(
        processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
        correlation: Matrix,
        x_grid: Size,
    ) -> Result<Self> {
        Self::with_grids(processes, correlation, vec![x_grid])
    }

    /// The engine with `x_grids[i]` points for the `i`-th principal
    /// component.
    ///
    /// # Errors
    /// As [`Self::new`], and if there is neither one grid size nor one per
    /// process.
    pub fn with_grids(
        processes: Vec<Arc<GeneralizedBlackScholesProcess>>,
        correlation: Matrix,
        x_grids: Vec<Size>,
    ) -> Result<Self> {
        ql_require!(!processes.is_empty(), "no Black-Scholes process is given.");
        ql_require!(
            correlation.rows() == correlation.columns() && correlation.rows() == processes.len(),
            "correlation matrix has the wrong size."
        );
        ql_require!(
            x_grids.len() == 1 || x_grids.len() == processes.len(),
            "wrong number of xGrids is given."
        );
        Ok(Self {
            processes,
            correlation,
            x_grids,
            t_grid: 50,
            damping_steps: 0,
            scheme: FdmSchemeDesc::douglas(),
        })
    }

    /// Uses `t_grid` time steps.
    #[must_use]
    pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
        self.t_grid = t_grid;
        self
    }

    /// Starts with `damping_steps` implicit Euler steps.
    #[must_use]
    pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
        self.damping_steps = damping_steps;
        self
    }

    /// Uses `scheme`.
    #[must_use]
    pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
        self.scheme = scheme;
        self
    }

    /// The grid of the `i`-th principal component, of variance `lambda`.
    fn component_mesher(
        &self,
        i: Size,
        lambda: Real,
        largest: Real,
        sqrt_t: Real,
    ) -> Result<Arc<dyn Fdm1dMesher>> {
        const EPS: Real = 1e-4;
        let size = if self.x_grids.len() > 1 {
            self.x_grids[i]
        } else {
            ((self.x_grids[0] as Real * (lambda / largest).powf(0.1)) as Size).max(4)
        };
        ql_require!(size >= 4, "minimum grid size is four");
        let step = (1.0 - 2.0 * EPS) / (size - 1) as Real;
        let inverse = InverseCumulativeNormal::standard();
        let x: Vec<Real> = (0..size)
            .map(|j| 1.3 * lambda.sqrt() * sqrt_t * inverse.value(EPS + j as Real * step))
            .collect();
        Ok(Arc::new(Predefined1dMesher::new(&x)?))
    }
}

impl PricingEngine<BasketOption> for FdndimBlackScholesVanillaEngine {
    type Results = OptionResults;

    fn calculate(&self, option: &BasketOption) -> Result<OptionResults> {
        let first = &self.processes[0];
        let exercise = option.exercise();
        let r_ts = Arc::clone(first.risk_free_rate());
        let maturity_date = exercise.last_date()?;
        if maturity_date < r_ts.reference_date() {
            return Ok(expired_results());
        }
        if maturity_date == r_ts.reference_date() {
            return extractor::expiry_day_results(&self.processes, option);
        }
        let maturity = first.time(maturity_date)?;
        let sqrt_t = maturity.sqrt();

        // the covariance's principal components
        let vols = self
            .processes
            .iter()
            .map(|p| {
                Ok(p.black_volatility()
                    .black_variance(maturity_date, p.x0(), false)?
                    .sqrt()
                    / sqrt_t)
            })
            .collect::<Result<Vec<Real>>>()?;
        let schur = SymmetricSchurDecomposition::new(&get_covariance(&vols, &self.correlation)?)?;
        let (q, lambdas) = (schur.eigenvectors(), schur.eigenvalues());

        let meshers = (0..self.processes.len())
            .map(|i| self.component_mesher(i, lambdas[i], lambdas[0], sqrt_t))
            .collect::<Result<Vec<_>>>()?;
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(meshers)?);

        let calculator: Arc<dyn FdmInnerValueCalculator> = Arc::new(FdmPcaBasketInnerValue {
            payoff: option.payoff().clone(),
            mesher: Arc::clone(&mesher),
            log_s0: Array::from_vec(self.processes.iter().map(|p| p.x0().ln()).collect()),
            variances: Array::from_vec(vols.iter().map(|v| v * v).collect()),
            q_ts: self
                .processes
                .iter()
                .map(|p| Arc::clone(p.dividend_yield()))
                .collect(),
            r_ts: Arc::clone(&r_ts),
            q: q.clone(),
        });
        let conditions = vanilla_step_conditions(
            &[],
            exercise,
            &mesher,
            &calculator,
            r_ts.reference_date(),
            r_ts.day_counter(),
        )?;
        let desc = FdmSolverDesc {
            mesher: Arc::clone(&mesher),
            bc_set: FdmBoundaryConditionSet::default(),
            condition: Arc::new(conditions),
            calculator,
            maturity,
            time_steps: self.t_grid,
            damping_steps: self.damping_steps,
        };

        // European options are discounted after the rollback, the others
        // during it
        let is_european = exercise.exercise_type() == ExerciseType::European;
        let op = FdmWienerOp::new(&mesher, (!is_european).then(|| Arc::clone(&r_ts)), lambdas)?;
        let solver = FdmNdimSolver::new(&desc, self.scheme, Box::new(op))?;
        let mut value = solver.interpolate_at(&vec![0.0; self.processes.len()])?;
        if is_european {
            value *= extractor::interest_rate_discount(&self.processes, maturity_date)?;
        }
        Ok(OptionResults::from_value(value))
    }
}
