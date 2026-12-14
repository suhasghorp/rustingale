//! The Bates finite-difference engine: the part of
//! `test-suite/batesmodel.cpp` that uses it, and values printed by a
//! reference program built on QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_cashflows::Dividend;
use rustingale_cashflows::dividend_vector;
use rustingale_core::OptionType::Put;
use rustingale_core::{PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{BatesEngine, FdBatesVanillaEngine};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::Array;
use rustingale_methods::finitedifferences::{
    FdmBoundaryConditionSet, FdmBoundarySide, FdmDirichletBoundary, FdmLinearOp,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmTimeDepDirichletBoundary,
    Uniform1dMesher,
};
use rustingale_models::equity::{AnalyticBatesPricer, BatesModel};
use rustingale_models::finitedifferences::{FdmBatesOp, FdmBlackScholesFwdOp};
use rustingale_models::processes::{BatesProcess, GeneralizedBlackScholesProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

fn today() -> Date {
    Date::new(30, Month::March, 2007).unwrap()
}

fn flat(rate: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, dc.clone()).unwrap())
}

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, tolerance {tolerance:e}"
    );
}

/// Process of the reference program.
fn process() -> Arc<BatesProcess> {
    let dc = DayCounter::new(Actual365Fixed::new());
    Arc::new(BatesProcess::new(
        flat(0.05, &dc),
        flat(0.02, &dc),
        SimpleQuote::new(100.0).into_arc(),
        0.04,
        2.0,
        0.05,
        0.4,
        -0.6,
        1.5,
        -0.1,
        0.15,
    ))
}

struct HestonModelData {
    name: &'static str,
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    r: Real,
    q: Real,
}

const HESTON_MODELS: [HestonModelData; 4] = [
    HestonModelData {
        name: "'t Hout case 1",
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma: 0.3,
        rho: -0.9,
        r: 0.025,
        q: 0.0,
    },
    HestonModelData {
        name: "Ikonen-Toivanen",
        v0: 0.0625,
        kappa: 5.0,
        theta: 0.16,
        sigma: 0.9,
        rho: 0.1,
        r: 0.1,
        q: 0.0,
    },
    HestonModelData {
        name: "Kahl-Jaeckel",
        v0: 0.16,
        kappa: 1.0,
        theta: 0.16,
        sigma: 2.0,
        rho: -0.8,
        r: 0.0,
        q: 0.0,
    },
    HestonModelData {
        name: "Equity case",
        v0: 0.07,
        kappa: 2.0,
        theta: 0.04,
        sigma: 0.55,
        rho: -0.8,
        r: 0.03,
        q: 0.035,
    },
];

#[test]
fn test_analytic_vs_fd_pricing() {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise = Exercise::european(Date::new(30, Month::March, 2012).unwrap());
    let option = VanillaOption::new(PlainVanillaPayoff::new(Put, 100.0), exercise);
    for m in HESTON_MODELS {
        let process = Arc::new(BatesProcess::new(
            flat(m.r, &dc),
            flat(m.q, &dc),
            SimpleQuote::new(100.0).into_arc(),
            m.v0,
            m.kappa,
            m.theta,
            m.sigma,
            m.rho,
            2.0,
            -0.2,
            0.1,
        ));
        let model = Arc::new(RwLock::new(BatesModel::new(process).unwrap()));
        let expected = BatesEngine::new(AnalyticBatesPricer::new(Arc::clone(&model), 160))
            .calculate(&option)
            .unwrap()
            .value;
        let calculated = FdBatesVanillaEngine::new(model)
            .with_t_grid(50)
            .with_x_grid(100)
            .with_v_grid(30)
            .calculate(&option)
            .unwrap()
            .value;
        close(calculated, expected, 0.2, m.name);
    }
}

#[test]
fn fd_bates_engine_matches_cpp() {
    let model = Arc::new(RwLock::new(BatesModel::new(process()).unwrap()));
    let dividends = dividend_vector(&[today() + 100], &[3.0]).unwrap();
    let expiry = today() + 365;
    let european = Exercise::european(expiry);
    let american = Exercise::american(today(), expiry, false).unwrap();
    let none: Vec<Arc<dyn Dividend>> = Vec::new();
    let cases = [
        (
            "European",
            &european,
            &none,
            [
                12.288_292_596_6,
                -0.410_034_864_348,
                0.013_621_123_872_5,
                -4.115_824_111_7,
            ],
        ),
        (
            "European with a dividend",
            &european,
            &dividends,
            [
                13.668_922_710_1,
                -0.452_176_070_645,
                0.014_591_195_107_8,
                -4.114_001_883_71,
            ],
        ),
        (
            "American",
            &american,
            &none,
            [
                12.865_919_408_5,
                -0.437_914_850_268,
                0.014_937_236_866_6,
                -4.800_381_247_71,
            ],
        ),
        (
            "American with a dividend",
            &american,
            &dividends,
            [
                14.306_788_775_5,
                -0.481_643_221_541,
                0.016_003_609_253_7,
                -4.616_544_344_67,
            ],
        ),
    ];
    for (name, exercise, dividends, [npv, delta, gamma, theta]) in cases {
        let results = FdBatesVanillaEngine::new(Arc::clone(&model))
            .with_dividends(dividends.clone())
            .with_t_grid(50)
            .with_x_grid(80)
            .with_v_grid(30)
            .with_damping_steps(if dividends.is_empty() { 0 } else { 2 })
            .calculate(&VanillaOption::new(
                PlainVanillaPayoff::new(Put, 105.0),
                exercise.clone(),
            ))
            .unwrap();
        close(results.value, npv, 1e-8, name);
        close(results.delta.unwrap(), delta, 1e-8, name);
        close(results.gamma.unwrap(), gamma, 1e-8, name);
        close(results.theta.unwrap(), theta, 1e-7, name);
    }
}

#[test]
fn expired_options_are_worth_their_exercise_value_or_nothing() {
    let engine =
        FdBatesVanillaEngine::new(Arc::new(RwLock::new(BatesModel::new(process()).unwrap())));
    let value = |expiry| {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(Put, 105.0),
            Exercise::european(expiry),
        );
        engine.calculate(&option).unwrap().value
    };
    close(value(today()), 5.0, 0.0, "expiring today");
    close(value(today() - 1), 0.0, 0.0, "expired");
}

fn spot_axis() -> Arc<Uniform1dMesher> {
    Arc::new(Uniform1dMesher::new(60.0_f64.ln(), 160.0_f64.ln(), 11).unwrap())
}

fn wave(n: usize) -> Array {
    (0..n)
        .map(|i| (0.3 * i as Real).sin() + 0.01 * i as Real)
        .collect()
}

#[test]
fn bates_operator_with_a_boundary_matches_cpp() {
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_2d(
            spot_axis(),
            Arc::new(Uniform1dMesher::new(0.01, 0.2, 4).unwrap()),
        )
        .unwrap(),
    );
    let upper = FdmDirichletBoundary::new(mesher.as_ref(), 0.5, 0, FdmBoundarySide::Upper).unwrap();
    let boundaries = FdmBoundaryConditionSet::new(vec![Arc::new(upper)]);
    let mut op = FdmBatesOp::new(&mesher, &process(), &boundaries, 12, None).unwrap();
    op.set_time(0.2, 0.3).unwrap();

    let u = wave(mesher.layout().size());
    let applied = op.apply(&u).unwrap();
    let mixed = op.apply_mixed(&u).unwrap();
    for (i, a, m) in [
        (0, 0.183_281_466_255, -0.246_660_446_429),
        (5, -2.697_650_042_58, -0.267_620_644_016),
        (10, -0.178_824_405_618, 0.294_602_205_487),
        (17, 6.008_671_597_47, 0.160_512_435_68),
        (32, 1.303_249_886_08, 0.611_298_116_53),
        (43, -7.654_605_301_19, -5.206_300_202_2),
    ] {
        close(applied[i], a, 1e-10, &format!("apply, {i}"));
        close(mixed[i], m, 1e-10, &format!("apply_mixed, {i}"));
    }
    assert!(op.to_matrix_decomp().is_err());

    // only Dirichlet boundaries with a constant value say what is beyond
    let moving =
        FdmTimeDepDirichletBoundary::new(mesher.as_ref(), |t| t, 0, FdmBoundarySide::Upper)
            .unwrap();
    let boundaries = FdmBoundaryConditionSet::new(vec![Arc::new(moving)]);
    assert!(FdmBatesOp::new(&mesher, &process(), &boundaries, 12, None).is_err());
}

#[test]
fn black_scholes_forward_operator_matches_cpp() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let process = GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        flat(0.02, &dc),
        flat(0.05, &dc),
        Arc::new(BlackConstantVol::new(
            today(),
            Calendar::new(NullCalendar::new()),
            0.25,
            dc,
        )),
    );
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(spot_axis()).unwrap());
    let u = wave(11);
    for mut op in [
        FdmBlackScholesFwdOp::new(&mesher, &process, 100.0, 0).unwrap(),
        FdmBlackScholesFwdOp::with_local_vol(&mesher, &process, None, 0).unwrap(),
    ] {
        op.set_time(0.2, 0.3).unwrap();
        let applied = op.apply(&u).unwrap();
        let solved = op.solve_splitting(0, &u, -0.1).unwrap();
        for (i, a, s) in [
            (0, 0.003_893_646_699, 0.000_378_713_878_141),
            (4, -0.268_953_606_357, 0.945_898_947_199),
            (10, -0.003_520_743_688_64, 0.240_782_212_409),
        ] {
            close(applied[i], a, 1e-11, &format!("apply, {i}"));
            close(solved[i], s, 1e-11, &format!("solve, {i}"));
        }
        assert!(op.apply_mixed(&u).unwrap().iter().all(|&x| x == 0.0));
    }
}
