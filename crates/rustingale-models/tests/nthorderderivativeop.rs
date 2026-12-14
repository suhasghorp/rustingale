//! Port of the Heston pricing cases of `test-suite/nthorderderivativeop.cpp`
//! (`testHigherOrderHestonOptionPricing`, `testHigherOrderAndRichardsonExtrapolation`).
//! The operator-level cases are in `crates/rustingale-methods/tests/nthorderderivativeop.rs`.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, QlError, Quote, Real, Result, SimpleQuote, Size, Time};
use rustingale_math::functions::RichardsonExtrapolation;
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::BicubicSpline;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_math::optimization::{
    CostFunction, EndCriteria, LevenbergMarquardt, NoConstraint, OptimizationMethod, Problem,
};
use rustingale_math::{Array, Matrix};
use rustingale_methods::finitedifferences::second_derivative_op;
use rustingale_methods::{
    Concentrating1dMesher, Fdm1dMesher, FdmBackwardSolver, FdmBoundaryConditionSet, FdmLinearOp,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmSchemeDesc, NthOrderDerivativeOp,
    Predefined1dMesher, TripleBandLinearOp,
};
use rustingale_models::finitedifferences::{
    FdmHestonVarianceMesher, FdmHestonVarianceMesherParams,
};
use rustingale_models::processes::HestonProcess;
use rustingale_models::{AnalyticHestonPricer, HestonModel, HestonOptionPricer};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeUnit};

/// Grid and scheme of one pricing run (the C++ test's `GridSetup`).
#[derive(Debug, Clone, Copy)]
struct GridSetup {
    alpha: Real,
    density: Real,
    cell_avg: bool,
    mid_point: bool,
    n_points: Size,
    t_grid: Size,
    y_grid: Size,
    v_grid: Size,
    scheme: FdmSchemeDesc,
}

/// Heston operator in the forward variable built from `n_points`-point
/// derivative stencils as one sparse matrix (the C++ test's `FdmHestonNthOrderOp`).
/// It cannot be split, so only fully implicit or explicit schemes work with it.
struct FdmHestonNthOrderOp {
    map: SparseMatrix,
    preconditioner: TripleBandLinearOp,
}

impl FdmHestonNthOrderOp {
    fn new(n_points: Size, process: &HestonProcess, mesher: &Arc<dyn FdmMesher>) -> Result<Self> {
        let layout = mesher.layout();
        let n = layout.size();
        let theta = process.theta();
        let vv = mesher.locations(1);
        let mut variance_values = 0.5 * &vv;
        let last = layout.dim()[0] - 1;
        for iter in layout {
            let c = iter.coordinates()[0];
            if c == 0 || c == last {
                variance_values[iter.index()] = 0.0;
            }
        }
        let v = SparseMatrix::from_diagonal(&variance_values);
        let u = SparseMatrix::from_diagonal(&vv);
        let r_v = SparseMatrix::from_diagonal(&(&variance_values - 0.5 * theta));
        let theta_minus_u = SparseMatrix::from_diagonal(&(theta - &vv));

        let nth = |direction, order| -> Result<SparseMatrix> {
            NthOrderDerivativeOp::new(direction, order, n_points, mesher.as_ref())?.to_matrix()
        };
        let (dx, dxx, dv, dvv) = (nth(0, 1)?, nth(0, 2)?, nth(1, 1)?, nth(1, 2)?);
        let (kappa, sigma, rho) = (process.kappa(), process.sigma(), process.rho());

        let cross = dx.sparse_prod(&dv)?.sum(&dv.sparse_prod(&dx)?)?;
        let map = r_v
            .scaled(-1.0)
            .sparse_prod(&dx)?
            .sum(&v.sparse_prod(&dxx)?)?
            .sum(&u.sparse_prod(&cross)?.scaled(0.5 * rho * sigma))?
            .sum(&u.sparse_prod(&dvv)?.scaled(0.5 * sigma * sigma))?
            .sum(&theta_minus_u.sparse_prod(&dv)?.scaled(kappa))?;
        let preconditioner =
            second_derivative_op(0, mesher)?.mult(&Array::from_elem(n, 0.5 * theta))?;
        Ok(Self {
            map,
            preconditioner,
        })
    }
}

fn splitting_not_supported() -> QlError {
    QlError::InvalidOperation("operator splitting is not supported".into())
}

impl FdmLinearOp for FdmHestonNthOrderOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.map.prod(r)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        Ok(self.map.clone())
    }
}

impl FdmLinearOpComposite for FdmHestonNthOrderOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, _t1: Time, _t2: Time) -> Result<()> {
        Ok(())
    }

    fn apply_mixed(&self, _r: &Array) -> Result<Array> {
        Err(splitting_not_supported())
    }

    fn apply_direction(&self, _direction: Size, _r: &Array) -> Result<Array> {
        Err(splitting_not_supported())
    }

    fn solve_splitting(&self, _direction: Size, _r: &Array, _dt: Real) -> Result<Array> {
        Err(splitting_not_supported())
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.preconditioner.solve_splitting(r, dt, 1.0)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map.clone()])
    }
}

/// Analytic Heston price minus the finite-difference price of a European put
/// at each strike (the C++ test's `priceReport`).
#[allow(clippy::too_many_lines)]
fn price_report(setup: &GridSetup, strikes: &[Real]) -> Result<Array> {
    let today = Date::new(2, Month::May, 2018)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let maturity = today.checked_add_period(Period::new(1, TimeUnit::Years))?;
    let t = dc.year_fraction(today, maturity);

    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.05, dc.clone())?);
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(today, 0.0, dc)?);
    let s = 100.0_f64;
    let vol = 0.2_f64;
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s));
    let process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        s0,
        vol * vol,
        1.0,
        vol * vol,
        0.2,
        -0.75,
    ));
    let pricer = AnalyticHestonPricer::with_laguerre(
        Arc::new(RwLock::new(HestonModel::new(Arc::clone(&process))?)),
        192,
    );

    let std_dev = vol * t.sqrt();
    let df = q_ts.discount(maturity, false)? / r_ts.discount(maturity, false)?;
    let y = s.ln();
    let (y_min, y_max) = (y - setup.alpha * std_dev, y + setup.alpha * std_dev);
    let variance_mesher: Arc<dyn Fdm1dMesher> = Arc::new(FdmHestonVarianceMesher::new(
        setup.v_grid,
        &process,
        1.0,
        &FdmHestonVarianceMesherParams::default(),
    )?);

    let mut diffs = Array::new(strikes.len());
    for (k, &strike) in strikes.iter().enumerate() {
        let special_point = (strike / df).ln() + 0.5 * vol * vol * t;
        let mut loc = Concentrating1dMesher::single_point(
            y_min,
            y_max,
            setup.y_grid,
            Some((special_point, setup.density)),
            false,
        )?
        .locations()
        .to_vec();
        if setup.mid_point {
            if let Some(i) =
                (0..loc.len() - 1).find(|&i| loc[i] < special_point && loc[i + 1] >= special_point)
            {
                let offset = (special_point - 0.5 * (loc[i + 1] - loc[i])) - loc[i];
                for l in &mut loc {
                    *l += offset;
                }
            }
        }
        let x_mesher: Arc<dyn Fdm1dMesher> = Arc::new(Predefined1dMesher::new(&loc)?);
        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_2d(
            Arc::clone(&x_mesher),
            Arc::clone(&variance_mesher),
        )?);

        let layout = mesher.layout();
        let g = mesher.locations(0);
        let s_t = (&g - 0.5 * vol * vol * t).exp() * df;
        let payoff = move |spot: Real| (strike - spot).max(0.0);
        let mut rhs = Array::new(layout.size());
        for iter in layout {
            let idx = iter.index();
            let nx = iter.coordinates()[0];
            let crosses_strike = || {
                let (idxm1, idxp1) = (
                    layout.neighbourhood(&iter, 0, -1),
                    layout.neighbourhood(&iter, 0, 1),
                );
                let crosses = (s_t[idx] < strike && s_t[idxp1] >= strike)
                    || (s_t[idxm1] < strike && s_t[idx] >= strike);
                crosses.then_some((idxm1, idxp1))
            };
            let averaged = if nx != 0 && nx != setup.y_grid - 1 && setup.cell_avg {
                crosses_strike()
            } else {
                None
            };
            rhs[idx] = match averaged {
                Some((idxm1, idxp1)) => {
                    let g_min = Real::midpoint(g[idxm1], g[idx]);
                    let g_max = Real::midpoint(g[idxp1], g[idx]);
                    let f = |x: Real| payoff((x - 0.5 * vol * vol * t).exp() * df);
                    GaussLobattoIntegral::with_defaults(1000, 1e-12)?.integrate(&f, g_min, g_max)?
                        / (g_max - g_min)
                }
                None => payoff(s_t[idx]),
            };
        }

        let op = FdmHestonNthOrderOp::new(setup.n_points, &process, &mesher)?;
        FdmBackwardSolver::new(
            Box::new(op),
            FdmBoundaryConditionSet::default(),
            None,
            setup.scheme,
        )
        .rollback(&mut rhs, t, 0.0, setup.t_grid, 1)?;
        let rhs = rhs * r_ts.discount(maturity, false)?;

        let dim = layout.dim();
        let values = Matrix::from_fn(dim[1], dim[0], |j, i| rhs[i + j * dim[0]]);
        let interpolation = BicubicSpline::new(
            x_mesher.locations().to_vec(),
            variance_mesher.locations().to_vec(),
            values,
        )?;
        let fdm_price = interpolation.value(y, process.v0())?;
        let npv = pricer.npv(OptionType::Put, strike, maturity, t)?;
        diffs[k] = npv - fdm_price;
    }
    Ok(diffs)
}

/// Mispricings as a function of `(alpha, density)` (the C++ test's
/// `FdmMispricingCostFunction`); a failed run scores `[1000, 1000]`, as in C++.
struct FdmMispricingCostFunction {
    setup: GridSetup,
    strikes: Vec<Real>,
}

impl CostFunction for FdmMispricingCostFunction {
    fn values(&self, x: &Array) -> Result<Array> {
        let setup = GridSetup {
            alpha: x[0],
            density: x[1],
            ..self.setup
        };
        Ok(price_report(&setup, &self.strikes).unwrap_or_else(|_| Array::from_elem(2, 1000.0)))
    }
}

fn rms(a: &Array) -> Real {
    (a.iter().map(|x| x * x).sum::<Real>() / a.len() as Real).sqrt()
}

#[test]
fn test_higher_order_heston_option_pricing() {
    let strikes = vec![50.0, 75.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0];
    let init_setup = GridSetup {
        alpha: 3.87773,
        density: 0.043847,
        cell_avg: true,
        mid_point: false,
        n_points: 5,
        t_grid: 21,
        y_grid: 20,
        v_grid: 11,
        scheme: FdmSchemeDesc::crank_nicolson(),
    };
    let cost = FdmMispricingCostFunction {
        setup: init_setup,
        strikes: strikes.clone(),
    };
    let constraint = NoConstraint;
    let mut problem = Problem::new(
        &cost,
        &constraint,
        Array::from_vec(vec![init_setup.alpha, init_setup.density]),
    );
    LevenbergMarquardt::default()
        .minimize(
            &mut problem,
            &EndCriteria::new(400, Some(40), 1.0e-4, 1.0e-4, Some(1.0e-4)).unwrap(),
        )
        .unwrap();
    let optimum = problem.current_value();

    let optimal_setup = GridSetup {
        alpha: optimum[0],
        density: optimum[1],
        y_grid: init_setup.y_grid / 2,
        ..init_setup
    };
    let ac = rms(&price_report(&optimal_setup, &strikes).unwrap());
    let ap = rms(&price_report(&init_setup, &strikes).unwrap());
    let convergence = (ac / ap).log2();
    assert!(
        convergence >= 3.6,
        "convergence order too low: measured {convergence}, expected 4.0 (tolerance 0.4)"
    );
}

/// Absolute mispricing of the at-the-money put with `1/h` spot points.
fn price_quality(h: Real) -> Real {
    let setup = GridSetup {
        alpha: 5.50966,
        density: 0.0130581,
        cell_avg: true,
        mid_point: false,
        n_points: 5,
        t_grid: 401,
        y_grid: (1.0 / h) as Size,
        v_grid: 21,
        scheme: FdmSchemeDesc::crank_nicolson(),
    };
    price_report(&setup, &[100.0]).unwrap()[0].abs()
}

#[test]
fn test_higher_order_and_richardson_extrapolation() {
    let n1 = price_quality(1.0 / 25.0);
    let n3 = RichardsonExtrapolation::new(price_quality, 1.0 / 25.0, Some(4.0))
        .extrapolate(2.0)
        .unwrap()
        .abs();
    let r2 = (n1 / n3).log2();
    assert!(
        r2 >= 4.9,
        "convergence order too low with Richardson extrapolation: measured {r2}, expected 5.0 \
         (tolerance 0.1)"
    );
}
