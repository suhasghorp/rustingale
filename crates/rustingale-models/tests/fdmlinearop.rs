//! Port of the cases of `test-suite/fdmlinearop.cpp` that need `rustingale-models`
//! (processes, and FDM pieces that live next to them). The process-free cases are in
//! `crates/rustingale-methods/tests/fdmlinearop.rs`.

use std::sync::{Arc, RwLock};

use rustingale_cashflows::{Dividend, FixedDividend};
use rustingale_core::{Quote, Rate, Real, SimpleQuote, Size, Time, Volatility};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{DiscreteSimpsonIntegral, DiscreteTrapezoidIntegral};
use rustingale_math::interpolations::{BilinearInterpolation, MonotonicCubicNaturalSpline};
use rustingale_math::{Array, Matrix};
use rustingale_methods::finitedifferences::{
    Fdm3DimSolver, FdmNdimSolver, FdmSolverDesc, FdmStepConditionComposite, Uniform1dMesher,
};
use rustingale_methods::{
    Concentrating1dMesher, Fdm1dMesher, FdmAmericanStepCondition, FdmBackwardSolver,
    FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary, FdmInnerValueCalculator,
    FdmLinearOpComposite, FdmLinearOpLayout, FdmLogInnerValue, FdmMesher, FdmMesherComposite,
    FdmSchemeDesc, FiniteDifferenceModel, HundsdorferScheme, StepCondition, UniformGridMesher,
};
use rustingale_models::FdmMesherIntegral;
use rustingale_models::finitedifferences::{
    FdmBlackScholesMesherParams, FdmBlackScholesOp, FdmDividendHandler, FdmHestonHullWhiteOp,
    FdmHestonOp, FdmHestonSolver, FdmHestonVarianceMesher, FdmHestonVarianceMesherParams,
    fdm_black_scholes_mesher,
};
use rustingale_models::processes::{
    GeneralizedBlackScholesProcess, HestonProcess, HullWhiteForwardProcess, HullWhiteProcess,
    HybridHestonHullWhiteProcess,
};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::ZeroCurve;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};

/// `θ = 1/2 + √3/6`, the Hundsdorfer theta of the C++ Heston cases.
fn hundsdorfer_theta() -> Real {
    0.5 + 3.0_f64.sqrt() / 6.0
}

fn flat_rate(today: Date, r: Rate) -> Arc<dyn YieldTermStructure> {
    flat_rate_dc(today, r, DayCounter::new(Actual365Fixed::new()))
}

fn flat_rate_dc(today: Date, r: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc).unwrap())
}

/// Black-Scholes process with flat curves and volatility (`q`, `r`, `vol`).
fn bs_process(
    today: Date,
    spot: Real,
    q: Rate,
    r: Rate,
    vol: Volatility,
    dc: DayCounter,
) -> GeneralizedBlackScholesProcess {
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
    let vol_ts = Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        vol,
        dc.clone(),
    ));
    GeneralizedBlackScholesProcess::new(
        s0,
        flat_rate_dc(today, q, dc.clone()),
        flat_rate_dc(today, r, dc),
        vol_ts,
    )
}

/// The Heston process of the C++ barrier, American and express cases.
fn heston_process() -> HestonProcess {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    HestonProcess::new(
        flat_rate(today, 0.05),
        flat_rate(today, 0.0),
        s0,
        0.04,
        2.5,
        0.04,
        0.66,
        -0.8,
    )
}

/// Bilinear interpolation of the solution `rhs` on a 2-D `(ln S, v)` mesher, as
/// `f(v, ln S)`.
fn interpolate_solution(mesher: &dyn FdmMesher, rhs: &Array) -> BilinearInterpolation {
    let dim = mesher.layout().dim();
    let ret = Matrix::from_fn(dim[0], dim[1], |i, j| rhs[i + j * dim[0]]);
    let tx: Vec<Real> = (0..dim[0]).map(|i| mesher.locations(0)[i]).collect();
    let ty: Vec<Real> = (0..dim[1])
        .map(|j| mesher.locations(1)[j * dim[0]])
        .collect();
    BilinearInterpolation::new(ty, tx, ret).unwrap()
}

/// Rolls `rhs` back from 1 to 0 in 50 Hundsdorfer steps under `FdmHestonOp`.
fn rollback_heston(
    mesher: &Arc<dyn FdmMesher>,
    rhs: &mut Array,
    bc_set: FdmBoundaryConditionSet,
    condition: Option<&dyn StepCondition>,
) {
    let op: Box<dyn FdmLinearOpComposite> =
        Box::new(FdmHestonOp::new(mesher, &heston_process(), None, 1.0).unwrap());
    let scheme =
        HundsdorferScheme::new(hundsdorfer_theta(), 0.5, Arc::new(RwLock::new(op)), bc_set);
    FiniteDifferenceModel::new(scheme, Vec::new())
        .rollback(rhs, 1.0, 0.0, 50, condition)
        .unwrap();
}

fn heston_mesher(dim: [Size; 2], x_max: Real) -> Arc<dyn FdmMesher> {
    let layout = FdmLinearOpLayout::new(dim.to_vec()).unwrap();
    Arc::new(UniformGridMesher::new(layout, &[(3.8, x_max), (0.0, 1.0)]).unwrap())
}

#[test]
fn test_fdm_heston_barrier() {
    let mesher = heston_mesher([200, 100], 4.905_274_778);
    let mut rhs = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        rhs[iter.index()] = (mesher.location(&iter, 0).exp() - 100.0).max(0.0);
    }
    let bc_set = FdmBoundaryConditionSet::new(vec![Arc::new(
        FdmDirichletBoundary::new(mesher.as_ref(), 0.0, 0, FdmBoundarySide::Upper).unwrap(),
    )]);
    rollback_heston(&mesher, &mut rhs, bc_set, None);

    let f = interpolate_solution(mesher.as_ref(), &rhs);
    let (x, v0) = (100.0_f64, 0.04);
    let npv = f.value(v0, x.ln()).unwrap();
    let up = f.value(v0, (x + 1.0).ln()).unwrap();
    let down = f.value(v0, (x - 1.0).ln()).unwrap();
    let delta = 0.5 * (up - down);
    let gamma = up + down - 2.0 * npv;

    for (what, calculated, expected) in [
        ("PV", npv, 9.049_016),
        ("delta", delta, 0.511_285),
        ("gamma", gamma, -0.034_296),
    ] {
        assert!(
            (calculated - expected).abs() <= 1e-6,
            "Heston barrier {what}: calculated {calculated}, expected {expected}"
        );
    }
}

#[test]
fn test_fdm_heston_american() {
    let mesher = heston_mesher([200, 100], 220.0_f64.ln());
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(|s| (100.0 - s).max(0.0));
    let mut rhs = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        rhs[iter.index()] = payoff(mesher.location(&iter, 0).exp());
    }
    let condition = FdmAmericanStepCondition::new(
        Arc::clone(&mesher),
        Arc::new(FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0)),
        0.0,
    );
    rollback_heston(
        &mesher,
        &mut rhs,
        FdmBoundaryConditionSet::default(),
        Some(&condition),
    );

    let npv = interpolate_solution(mesher.as_ref(), &rhs)
        .value(0.04, 100.0_f64.ln())
        .unwrap();
    let expected = 5.641_648;
    assert!(
        (npv - expected).abs() <= 1e-6,
        "Heston American PV: calculated {npv}, expected {expected}"
    );
}

#[test]
fn test_fdm_mesher_integral() {
    let concentrating = |start, end, size, point| -> Arc<dyn Fdm1dMesher> {
        Arc::new(Concentrating1dMesher::single_point(start, end, size, Some(point), false).unwrap())
    };
    let mesher = FdmMesherComposite::from_3d(
        concentrating(-1.0, 1.6, 21, (0.0, 0.1)),
        concentrating(-3.0, 4.0, 11, (1.0, 0.01)),
        concentrating(-2.0, 1.0, 5, (0.5, 0.1)),
    )
    .unwrap();

    let mut f = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        let (x, y, z) = (
            mesher.location(&iter, 0),
            mesher.location(&iter, 1),
            mesher.location(&iter, 2),
        );
        f[iter.index()] = x * x + 3.0 * y * y - 3.0 * z * z + 2.0 * x * y - x * z - 3.0 * y * z
            + 4.0 * x
            - y
            - 3.0 * z
            + 2.0;
    }
    let tol = 1e-12;

    // Simpson's rule is exact for this quadratic
    let expected_simpson = 876.512;
    let simpson = FdmMesherIntegral::new(&mesher, |x: &Array, y: &Array| {
        DiscreteSimpsonIntegral.value(x, y)
    })
    .integrate(&f)
    .unwrap();
    assert!(
        (simpson - expected_simpson).abs() <= tol * expected_simpson,
        "Simpson: calculated {simpson}, expected {expected_simpson}"
    );

    let expected_trapezoid: Real = 917.014_820_915_326_3;
    let trapezoid = FdmMesherIntegral::new(&mesher, |x: &Array, y: &Array| {
        DiscreteTrapezoidIntegral.value(x, y)
    })
    .integrate(&f)
    .unwrap();
    assert!(
        (trapezoid - expected_trapezoid).abs() <= tol * expected_trapezoid,
        "trapezoid: calculated {trapezoid}, expected {expected_trapezoid}"
    );
}

/// Price and gamma of a European cash-or-nothing put paying `cash` below
/// `strike`, from the Black formula (C++ uses `AnalyticEuropeanEngine`, a Phase 6
/// engine, which evaluates the same formula).
fn cash_or_nothing_put(
    spot: Real,
    strike: Real,
    cash: Real,
    r: Rate,
    q: Rate,
    vol: Volatility,
    t: Time,
) -> (Real, Real) {
    let std_dev = vol * t.sqrt();
    let forward = spot * ((r - q) * t).exp();
    let d2 = (forward / strike).ln() / std_dev - 0.5 * std_dev;
    let discount = (-r * t).exp();
    let n = CumulativeNormalDistribution::default();
    let density = (-0.5 * d2 * d2).exp() / (2.0 * std::f64::consts::PI).sqrt();
    let price = cash * discount * n.value(-d2);
    let gamma = cash * discount * density * (d2 / std_dev + 1.0) / (spot * spot * std_dev);
    (price, gamma)
}

#[test]
fn test_crank_nicolson_with_damping() {
    let dc = DayCounter::new(Actual360::new());
    let today = Date::new(28, Month::March, 2004).unwrap();
    let (spot, strike, cash) = (100.0, 100.0, 10.0);
    let (r, q, vol) = (0.06, 0.06, 0.35);
    let maturity: Time = 0.75;
    let process = bs_process(today, spot, q, r, vol, dc);
    let (expected_pv, expected_gamma) =
        cash_or_nothing_put(spot, strike, cash, r, q, vol, maturity);

    // implicit damping steps, then Douglas (C++: "Crank-Nicolson")
    let (cs_steps, damping_steps, x_grid) = (25, 3, 400);
    let params = FdmBlackScholesMesherParams {
        c_point: Some((strike, 0.01)),
        ..FdmBlackScholesMesherParams::default()
    };
    let equity_mesher: Arc<dyn Fdm1dMesher> = Arc::new(
        fdm_black_scholes_mesher(x_grid, &process, maturity, strike, &params, &[]).unwrap(),
    );
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(equity_mesher).unwrap());
    let op = FdmBlackScholesOp::new(&mesher, &process, strike, 0).unwrap();
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> =
        Arc::new(move |s| if s < strike { cash } else { 0.0 });
    let calculator = FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0);

    let mut rhs = Array::new(mesher.layout().size());
    let mut x = Vec::with_capacity(mesher.layout().size());
    for iter in mesher.layout() {
        rhs[iter.index()] = calculator.avg_inner_value(&iter, maturity).unwrap();
        x.push(mesher.location(&iter, 0));
    }
    FdmBackwardSolver::new(
        Box::new(op),
        FdmBoundaryConditionSet::default(),
        None,
        FdmSchemeDesc::douglas(),
    )
    .rollback(&mut rhs, maturity, 0.0, cs_steps, damping_steps)
    .unwrap();

    let spline = MonotonicCubicNaturalSpline::new(x, rhs.as_slice().to_vec()).unwrap();
    let ln_s = spot.ln();
    let calculated_pv = spline.value(ln_s).unwrap();
    let calculated_gamma = (spline.second_derivative(ln_s).unwrap()
        - spline.derivative(ln_s).unwrap())
        / (spot * spot);
    let rel_tol = 2e-3;
    assert!(
        (calculated_pv - expected_pv).abs() <= rel_tol * expected_pv,
        "digital PV: calculated {calculated_pv}, expected {expected_pv}"
    );
    assert!(
        (calculated_gamma - expected_gamma).abs() <= rel_tol * expected_gamma,
        "digital gamma: calculated {calculated_gamma}, expected {expected_gamma}"
    );
}

fn mesher_bounds(mesher: &dyn Fdm1dMesher) -> (Real, Real) {
    let loc = mesher.locations();
    (loc[0].exp(), loc[loc.len() - 1].exp())
}

#[test]
fn test_high_interest_rate_black_scholes_mesher() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(11, Month::February, 2018).unwrap();
    let (spot, r, q, v) = (100.0, 0.21, 0.02, 0.25);
    let process = bs_process(today, spot, q, r, v, dc);
    let (maturity, strike, eps, scale_factor): (Time, Real, Real, Real) = (2.0, 100.0, 0.05, 2.5);
    let norm_inv_eps = 1.644_853_63;
    let params = FdmBlackScholesMesherParams {
        eps,
        scale_factor,
        ..FdmBlackScholesMesherParams::default()
    };
    let mesher = fdm_black_scholes_mesher(10, &process, maturity, strike, &params, &[]).unwrap();
    let (calculated_min, calculated_max) = mesher_bounds(&mesher);

    let spread = norm_inv_eps * scale_factor * v * maturity.sqrt();
    let minimum = spot * (-spread).exp();
    let maximum = spot
        / process
            .risk_free_rate()
            .discount_time(maturity, false)
            .unwrap()
        * process
            .dividend_yield()
            .discount_time(maturity, false)
            .unwrap()
        * spread.exp();
    let rel_tol = 1e-7;
    assert!(
        (calculated_max - maximum).abs() <= rel_tol * maximum,
        "upper bound: calculated {calculated_max}, expected {maximum}"
    );
    assert!(
        (calculated_min - minimum).abs() <= rel_tol * minimum,
        "lower bound: calculated {calculated_min}, expected {minimum}"
    );
}

#[test]
fn test_low_volatility_high_discrete_dividend_black_scholes_mesher() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(28, Month::January, 2018).unwrap();
    let spot = 100.0;
    let process = bs_process(today, spot, 0.07, 0.16, 0.0, dc);
    let first_div_date = today
        .checked_add_period(Period::new(7, TimeUnit::Months))
        .unwrap();
    let second_div_date = today
        .checked_add_period(Period::new(11, TimeUnit::Months))
        .unwrap();
    let (first_div, second_div) = (10.0, 5.0);
    let dividends: Vec<Arc<dyn Dividend>> = vec![
        Arc::new(FixedDividend::new(first_div, first_div_date)),
        Arc::new(FixedDividend::new(second_div, second_div_date)),
    ];
    let params = FdmBlackScholesMesherParams {
        eps: 0.0001,
        scale_factor: 1.5,
        ..FdmBlackScholesMesherParams::default()
    };
    let mesher = fdm_black_scholes_mesher(5, &process, 1.0, 100.0, &params, &dividends).unwrap();
    let (calculated_min, calculated_max) = mesher_bounds(&mesher);

    let growth = |d: Date| {
        process.dividend_yield().discount(d, false).unwrap()
            / process.risk_free_rate().discount(d, false).unwrap()
    };
    let maximum = spot * growth(first_div_date);
    let minimum =
        (1.0 - first_div / (spot * growth(first_div_date))) * spot * growth(second_div_date)
            - second_div;
    let rel_tol = 1e5 * rustingale_core::QL_EPSILON;
    assert!(
        (calculated_max - maximum).abs() <= rel_tol * maximum,
        "upper bound: calculated {calculated_max}, expected {maximum}"
    );
    assert!(
        (calculated_min - minimum).abs() <= rel_tol * minimum,
        "lower bound: calculated {calculated_min}, expected {minimum}"
    );
}

/// Pays `redemption[i]` at `exercise_times[i]` where the spot is above
/// `trigger_levels[i]` (the C++ test's `FdmHestonExpressCondition`).
struct FdmHestonExpressCondition {
    redemptions: Vec<Real>,
    trigger_levels: Vec<Real>,
    exercise_times: Vec<Time>,
    mesher: Arc<dyn FdmMesher>,
}

impl StepCondition for FdmHestonExpressCondition {
    fn apply_to(&self, a: &mut Array, t: Time) -> rustingale_core::Result<()> {
        #[allow(clippy::float_cmp)] // stopping times are these exact values
        if let Some(k) = self.exercise_times.iter().position(|&e| e == t) {
            for iter in self.mesher.layout() {
                if self.mesher.location(&iter, 0).exp() > self.trigger_levels[k] {
                    a[iter.index()] = self.redemptions[k];
                }
            }
        }
        Ok(())
    }
}

#[test]
fn test_fdm_heston_express() {
    let mesher = heston_mesher([200, 100], 220.0_f64.ln());
    let process = heston_process();
    let evaluation_date = Date::new(28, Month::March, 2004).unwrap();
    let exercise_times = vec![0.333, 0.666];

    let dividends: Vec<Arc<dyn Dividend>> = vec![Arc::new(FixedDividend::new(
        2.5,
        evaluation_date
            .checked_add_period(Period::new(6, TimeUnit::Months))
            .unwrap(),
    ))];
    let r_ts = process.risk_free_rate();
    let dividend_condition = Arc::new(
        FdmDividendHandler::new(
            &dividends,
            Arc::clone(&mesher),
            r_ts.reference_date(),
            r_ts.day_counter(),
            0,
        )
        .unwrap(),
    );
    let express_condition = Arc::new(FdmHestonExpressCondition {
        redemptions: vec![108.0, 108.0],
        trigger_levels: vec![100.0, 100.0],
        exercise_times: exercise_times.clone(),
        mesher: Arc::clone(&mesher),
    });
    let condition = Arc::new(FdmStepConditionComposite::new(
        &[exercise_times, dividend_condition.dividend_times().to_vec()],
        vec![express_condition, dividend_condition],
    ));
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(|s| {
        (if s >= 100.0 { 108.0 } else { 100.0 }) - if s <= 75.0 { 100.0 - s } else { 0.0 }
    });
    let desc = FdmSolverDesc {
        mesher: Arc::clone(&mesher),
        bc_set: FdmBoundaryConditionSet::default(),
        condition,
        calculator: Arc::new(FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0)),
        maturity: 1.0,
        time_steps: 50,
        damping_steps: 0,
    };
    let solver = FdmHestonSolver::new(
        &process,
        &desc,
        FdmSchemeDesc::hundsdorfer(),
        None,
        1.0,
        None,
    )
    .unwrap();

    let (s, v0) = (100.0, 0.04);
    for (what, calculated, expected, tol) in [
        ("PV", solver.value_at(s, v0).unwrap(), 101.027, 0.01),
        ("delta", solver.delta_at(s, v0).unwrap(), 0.4181, 0.001),
        ("gamma", solver.gamma_at(s, v0).unwrap(), -0.0400, 0.001),
        (
            "mean-variance delta",
            solver.mean_variance_delta_at(s, v0).unwrap(),
            0.6602,
            0.001,
        ),
        (
            "mean-variance gamma",
            solver.mean_variance_gamma_at(s, v0).unwrap(),
            -0.0316,
            0.001,
        ),
    ] {
        assert!(
            (calculated - expected).abs() <= tol,
            "express certificate {what}: calculated {calculated}, expected {expected}"
        );
    }
}

/// The C++ test's `createHestonHullWhite`.
fn create_heston_hull_white(today: Date, maturity: Time) -> HybridHestonHullWhiteProcess {
    let dc = DayCounter::new(Actual365Fixed::new());
    let dates: Vec<Date> = (0..=25)
        .map(|i| {
            today
                .checked_add_period(Period::new(i, TimeUnit::Years))
                .unwrap()
        })
        .collect();
    let zero = |rate: Rate| -> Arc<dyn YieldTermStructure> {
        Arc::new(ZeroCurve::new(dates.clone(), vec![rate; dates.len()], dc.clone()).unwrap())
    };
    let r_ts = zero(0.05);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let v0 = 0.04;
    let heston = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        zero(0.02),
        s0,
        v0,
        1.0,
        v0 * 0.75,
        0.4,
        -0.7,
    ));
    let hw = Arc::new(
        HullWhiteForwardProcess::new(r_ts, 0.00883, 0.01)
            .unwrap()
            .with_forward_measure_time(maturity),
    );
    HybridHestonHullWhiteProcess::new(heston, hw, -0.7).unwrap()
}

/// The C++ test's `createSolverDesc`: a call struck at 160 on a
/// `(ln S, v, r)` mesher.
fn create_solver_desc(
    dim: [Size; 3],
    process: &HybridHestonHullWhiteProcess,
    maturity: Time,
) -> FdmSolverDesc {
    let meshers: Vec<Arc<dyn Fdm1dMesher>> = vec![
        Arc::new(Uniform1dMesher::new(22.0_f64.ln(), 440.0_f64.ln(), dim[0]).unwrap()),
        Arc::new(
            FdmHestonVarianceMesher::new(
                dim[1],
                process.heston_process(),
                maturity,
                &FdmHestonVarianceMesherParams::default(),
            )
            .unwrap(),
        ),
        Arc::new(Uniform1dMesher::new(-0.15, 0.15, dim[2]).unwrap()),
    ];
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(meshers).unwrap());
    let payoff: Arc<dyn Fn(Real) -> Real + Send + Sync> = Arc::new(|s| (s - 160.0).max(0.0));
    FdmSolverDesc {
        calculator: Arc::new(FdmLogInnerValue::new(payoff, Arc::clone(&mesher), 0)),
        mesher,
        bc_set: FdmBoundaryConditionSet::default(),
        condition: Arc::new(FdmStepConditionComposite::new(&[], Vec::new())),
        maturity,
        time_steps: 100,
        damping_steps: 0,
    }
}

#[test]
fn test_fdm_heston_hull_white_op() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let exercise_date = Date::new(28, Month::March, 2012).unwrap();
    let maturity = DayCounter::new(Actual365Fixed::new()).year_fraction(today, exercise_date);
    let dim = [51, 31, 31];

    let joint = create_heston_hull_white(today, maturity);
    let desc = create_solver_desc(dim, &joint, maturity);
    let mesher = Arc::clone(&desc.mesher);
    let hw_fwd = joint.hull_white_process();
    let heston = joint.heston_process();
    let hw = HullWhiteProcess::new(
        Arc::clone(heston.risk_free_rate()),
        hw_fwd.a(),
        hw_fwd.sigma(),
    )
    .unwrap();
    let make_op = || -> Box<dyn FdmLinearOpComposite> {
        Box::new(FdmHestonHullWhiteOp::new(&mesher, heston, &hw, joint.eta()).unwrap())
    };

    let mut rhs = Array::new(mesher.layout().size());
    for iter in mesher.layout() {
        rhs[iter.index()] = desc.calculator.avg_inner_value(&iter, maturity).unwrap();
    }
    let scheme = HundsdorferScheme::new(
        hundsdorfer_theta(),
        0.5,
        Arc::new(RwLock::new(make_op())),
        FdmBoundaryConditionSet::default(),
    );
    FiniteDifferenceModel::new(scheme, Vec::new())
        .rollback(&mut rhs, maturity, 0.0, desc.time_steps, None)
        .unwrap();

    let axis = |d: usize| -> Vec<Real> {
        let spacing = mesher.layout().spacing()[d];
        (0..dim[d])
            .map(|i| mesher.locations(d)[i * spacing])
            .collect()
    };
    let (tx, ty, tr) = (axis(0), axis(1), axis(2));
    let (x0, v0, r0) = (100.0_f64, heston.v0(), 0.0);
    let y: Vec<Real> = (0..dim[2])
        .map(|k| {
            let ret = Matrix::from_fn(dim[0], dim[1], |i, j| {
                rhs[i + j * dim[0] + k * dim[0] * dim[1]]
            });
            rustingale_math::interpolations::BicubicSpline::new(ty.clone(), tx.clone(), ret)
                .unwrap()
                .value(v0, x0.ln())
                .unwrap()
        })
        .collect();
    let direct_calc = MonotonicCubicNaturalSpline::new(tr, y)
        .unwrap()
        .value(r0)
        .unwrap();

    let x = [x0.ln(), v0, r0];
    let solver3d = Fdm3DimSolver::new(&desc, FdmSchemeDesc::hundsdorfer(), make_op()).unwrap();
    let solver_calc = solver3d.interpolate_at(x[0], x[1], x[2]).unwrap();
    let solver_theta = solver3d.theta_at(x[0], x[1], x[2]).unwrap().unwrap();
    assert!(
        (direct_calc - solver_calc).abs() <= 1e-4,
        "3-D solver PV: {solver_calc}, direct {direct_calc}"
    );

    let solver_nd = FdmNdimSolver::new(&desc, FdmSchemeDesc::hundsdorfer(), make_op()).unwrap();
    let solver_nd_calc = solver_nd.interpolate_at(&x).unwrap();
    let solver_nd_theta = solver_nd.theta_at(mesher.as_ref(), &x).unwrap().unwrap();
    assert!(
        (solver_nd_calc - solver_calc).abs() <= 1e-4,
        "N-dim solver PV: {solver_nd_calc}, 3-D {solver_calc}"
    );
    assert!(
        (solver_nd_theta - solver_theta).abs() <= 1e-4,
        "N-dim solver theta: {solver_nd_theta}, 3-D {solver_theta}"
    );

    // C++ precomputed this with MCHestonHullWhiteEngine (tolerance 0.025)
    let (expected, tol) = (4.73, 0.025);
    assert!(
        (direct_calc - expected).abs() <= 3.0 * tol,
        "Heston Hull-White PV: calculated {direct_calc}, MC {expected}"
    );
}
