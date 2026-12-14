//! Engine cases of `test-suite/hybridhestonhullwhiteprocess.cpp`.
//!
//! The process, bond and analytic-pricer cases are in
//! `crates/rustingale-models/tests/hybridhestonhullwhiteprocess.rs`; these
//! need the engines of `rustingale-engines`.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, PlainVanillaPayoff, QL_EPSILON, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticBsmHullWhiteEngine, AnalyticEuropeanEngine, AnalyticHestonEngine,
    AnalyticHestonHullWhiteEngine, FdHestonHullWhiteVanillaEngine, FdHestonVanillaEngine,
    McAccuracy, McHestonHullWhiteEngine, McTimeSteps, vanilla_implied_volatility,
};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{
    ForwardMeasureProcess1D, GeneralizedBlackScholesProcess, HestonProcess,
    HullWhiteForwardProcess, HullWhiteProcess, HybridHestonHullWhiteDiscretization,
    HybridHestonHullWhiteProcess,
};
use rustingale_models::shortrate::HullWhite;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};

fn flat_rate(today: Date, r: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap())
}

fn flat_vol(today: Date, v: Real, dc: &DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        v,
        dc.clone(),
    ))
}

fn bsm(
    s0: Real,
    q_ts: &Arc<dyn YieldTermStructure>,
    r_ts: &Arc<dyn YieldTermStructure>,
    vol: Arc<BlackConstantVol>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(s0).into_arc(),
        Arc::clone(q_ts),
        Arc::clone(r_ts),
        vol,
    ))
}

fn heston_model(process: HestonProcess) -> Arc<RwLock<HestonModel>> {
    Arc::new(RwLock::new(HestonModel::new(Arc::new(process)).unwrap()))
}

/// The C++ `schemes` table: name, scheme.
fn schemes() -> [(&'static str, FdmSchemeDesc); 5] {
    [
        ("HV2", FdmSchemeDesc::hundsdorfer()),
        ("HV1", FdmSchemeDesc::modified_hundsdorfer()),
        ("CS", FdmSchemeDesc::craig_sneyd()),
        ("MCS", FdmSchemeDesc::modified_craig_sneyd()),
        ("DS", FdmSchemeDesc::douglas()),
    ]
}

/// Strikes of `testBsmHullWhitePricing` and `testSpatialDiscretizatinError`.
const STRIKES: [Real; 13] = [
    75.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0, 125.0, 130.0, 140.0, 150.0,
];

/// C++ `makeVanillaOption`: a call expiring `maturity · 365` days from today.
fn make_call(today: Date, strike: Real, maturity: Real) -> VanillaOption {
    VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Call, strike),
        today + (maturity * 365.0) as i32,
    )
}

/// C++ `makeHestonProcess`: spot 100, flat Actual/365 curves.
fn make_heston_process(
    today: Date,
    (v0, kappa, theta, sigma, rho, r, q): (Real, Real, Real, Real, Real, Real, Real),
) -> HestonProcess {
    let dc = DayCounter::new(Actual365Fixed::new());
    HestonProcess::new(
        flat_rate(today, r, &dc),
        flat_rate(today, q, &dc),
        SimpleQuote::new(100.0).into_arc(),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    )
}

/// The Greeks of `testBsmHullWhiteEngine`, which need `AnalyticEuropeanEngine`
/// (the implied-volatility and price checks are in the models tests): the
/// BSM-Hull-White option has the delta, gamma, theta and vega of the Black
/// option at the implied volatility.
#[test]
fn test_bsm_hull_white_engine_greeks() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(15, Month::May, 2025).unwrap();
    let maturity = today + Period::new(20, TimeUnit::Years);
    let q_ts = flat_rate(today, 0.04, &dc);
    let r_ts = flat_rate(today, 0.0525, &dc);
    let process = bsm(100.0, &q_ts, &r_ts, flat_vol(today, 0.25, &dc));
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), 0.00883, 0.00526).unwrap());
    let fwd =
        100.0 * q_ts.discount(maturity, false).unwrap() / r_ts.discount(maturity, false).unwrap();
    let option = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, fwd), maturity);

    let tol = 1e-8;
    let expected_vol = [
        0.217_064_577,
        0.243_995_801,
        0.256_402_830,
        0.268_236_596,
        0.290_461_343,
    ];
    for (rho, expected) in [-0.75, -0.25, 0.0, 0.25, 0.75]
        .into_iter()
        .zip(expected_vol)
    {
        let hw =
            AnalyticBsmHullWhiteEngine::new(rho, Arc::clone(&process), Arc::clone(&hull_white))
                .calculate(&option)
                .unwrap();
        let comp_process = bsm(100.0, &q_ts, &r_ts, flat_vol(today, expected, &dc));
        let comp = AnalyticEuropeanEngine::new(Arc::clone(&comp_process))
            .calculate(&option)
            .unwrap();
        let implied =
            vanilla_implied_volatility(&option, hw.value, &comp_process, 1e-10, 100, 1e-7, 4.0)
                .unwrap();
        assert!(
            (implied - expected).abs() <= tol,
            "rho {rho}: implied vol {implied} vs {expected}"
        );
        let npv = hw.value;
        assert!(
            ((comp.value - npv) / npv).abs() <= tol,
            "rho {rho}: npv {npv} vs {}",
            comp.value
        );
        assert!(
            (comp.delta.unwrap() - hw.delta.unwrap()).abs() <= tol,
            "rho {rho}: delta"
        );
        for (greek, c, h) in [
            ("gamma", comp.gamma, hw.gamma),
            ("theta", comp.theta, hw.theta),
            ("vega", comp.vega, hw.vega),
        ] {
            let (c, h) = (c.unwrap(), h.unwrap());
            assert!(
                ((c - h) / npv).abs() <= tol,
                "rho {rho}: {greek} {h} vs {c}"
            );
        }
    }
}

#[test]
fn test_fdm_heston_hull_white_engine() {
    let today = Date::new(28, Month::March, 2004).unwrap();
    let exercise_date = Date::new(28, Month::March, 2012).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let r_ts = flat_rate(today, 0.05, &dc);
    let q_ts = flat_rate(today, 0.02, &dc);
    let vol = 0.30;
    let v0 = vol * vol;
    let model = heston_model(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        v0,
        1.0,
        v0,
        0.000_001,
        0.0,
    ));
    let stoch_process = bsm(100.0, &q_ts, &r_ts, flat_vol(today, vol, &dc));
    let hw_process = Arc::new(HullWhiteProcess::new(Arc::clone(&r_ts), 0.00883, 0.01).unwrap());
    let hw_model =
        Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap());

    for corr in [-0.85, 0.5] {
        for strike in [75.0, 120.0, 160.0] {
            let option = VanillaOption::european(
                PlainVanillaPayoff::new(OptionType::Call, strike),
                exercise_date,
            );
            let calculated = FdHestonHullWhiteVanillaEngine::new(
                Arc::clone(&model),
                Arc::clone(&hw_process),
                corr,
            )
            .with_t_grid(50)
            .with_x_grid(200)
            .with_v_grid(10)
            .with_r_grid(15)
            .calculate(&option)
            .unwrap();
            let expected = AnalyticBsmHullWhiteEngine::new(
                corr,
                Arc::clone(&stoch_process),
                Arc::clone(&hw_model),
            )
            .calculate(&option)
            .unwrap();
            for (greek, c, e, tol) in [
                ("npv", calculated.value, expected.value, 0.01),
                (
                    "delta",
                    calculated.delta.unwrap(),
                    expected.delta.unwrap(),
                    0.001,
                ),
                (
                    "gamma",
                    calculated.gamma.unwrap(),
                    expected.gamma.unwrap(),
                    0.001,
                ),
            ] {
                assert!(
                    (c - e).abs() <= tol,
                    "corr {corr}, strike {strike}: {greek} {c} vs {e}"
                );
            }
        }
    }
}

#[test]
fn test_bsm_hull_white_pricing() {
    let today = Date::new(27, Month::December, 2004).unwrap();
    let maturity = 5.0;
    let equity_ir_corr = -0.4;
    let time_steps_per_year = 20.0;
    // "BSM-HW Model"
    let (v0, kappa, theta, sigma, rho, r, q) = (0.09, 1.0, 0.09, QL_EPSILON, 0.0, 0.04, 0.03);
    // "EUR-2003"
    let (hw_a, hw_sigma) = (0.00883, 0.00631);
    let hp = make_heston_process(today, (v0, kappa, theta, sigma, rho, r, q));
    let r_ts = Arc::clone(hp.risk_free_rate());
    let q_ts = Arc::clone(hp.dividend_yield());
    let model = heston_model(hp);
    let hw_process = Arc::new(HullWhiteProcess::new(Arc::clone(&r_ts), hw_a, hw_sigma).unwrap());
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_a, hw_sigma).unwrap());
    let bsm_process = bsm(
        100.0,
        &q_ts,
        &r_ts,
        flat_vol(today, theta.sqrt(), r_ts.day_counter()),
    );
    let bsmhw = AnalyticBsmHullWhiteEngine::new(equity_ir_corr, bsm_process, hull_white);

    let tol_with_cv = [2e-4, 2e-4, 2e-4, 2e-4, 0.01];
    let tol_without_cv = [5e-3, 5e-3, 5e-3, 5e-3, 0.02];
    let options: Vec<VanillaOption> = STRIKES
        .iter()
        .map(|&k| make_call(today, k, maturity))
        .collect();
    let expected: Vec<Real> = options
        .iter()
        .map(|o| bsmhw.calculate(o).unwrap().value)
        .collect();
    for ((name, scheme), (tol_cv, tol_no_cv)) in schemes()
        .into_iter()
        .zip(tol_with_cv.into_iter().zip(tol_without_cv))
    {
        for control_variate in [true, false] {
            let engine = FdHestonHullWhiteVanillaEngine::new(
                Arc::clone(&model),
                Arc::clone(&hw_process),
                equity_ir_corr,
            )
            .with_t_grid((maturity * time_steps_per_year) as usize)
            .with_x_grid(400)
            .with_v_grid(2)
            .with_r_grid(10)
            .with_damping_steps(0)
            .with_control_variate(control_variate)
            .with_scheme(scheme)
            .with_multiple_strikes(STRIKES.to_vec());
            // C++ prices the first strike, then reads the others off its cache
            let calculated = engine.calculate_strikes(&options[0]).unwrap();
            let avg_price_diff = calculated
                .iter()
                .zip(&expected)
                .map(|(c, e)| (e - c.value).abs())
                .sum::<Real>()
                / STRIKES.len() as Real;
            let tol = if control_variate { tol_cv } else { tol_no_cv };
            assert!(
                avg_price_diff <= tol,
                "scheme {name}, control variate {control_variate}: average error {avg_price_diff} > {tol}"
            );
        }
    }
}

#[test]
fn test_spatial_discretization_error() {
    let today = Date::new(27, Month::December, 2004).unwrap();
    let maturity = 1.0;
    let time_steps_per_year = 40.0;
    let tol = [0.02, 0.02, 0.02, 0.02, 0.05];
    // name, v0, kappa, theta, sigma, rho, r, q
    let heston_models = [
        ("'t Hout case 1", (0.04, 1.5, 0.04, 0.3, -0.9, 0.025, 0.0)),
        ("'t Hout case 2", (0.12, 3.0, 0.12, 0.04, 0.6, 0.01, 0.04)),
        (
            "'t Hout case 3",
            (0.0707, 0.6067, 0.0707, 0.2928, -0.7571, 0.03, 0.0),
        ),
        (
            "'t Hout case 4",
            (0.06, 2.5, 0.06, 0.5, -0.1, 0.0507, 0.0469),
        ),
        ("Ikonen-Toivanen", (0.0625, 5.0, 0.16, 0.9, 0.1, 0.1, 0.0)),
        ("Kahl-Jaeckel", (0.16, 1.0, 0.16, 2.0, -0.8, 0.0, 0.0)),
        ("Equity case", (0.07, 2.0, 0.04, 0.55, -0.8, 0.03, 0.035)),
        (
            "high correlation",
            (0.07, 1.0, 0.04, 0.55, 0.995, 0.02, 0.04),
        ),
        (
            "low Vol-Of-Vol",
            (0.07, 1.0, 0.04, 0.001, -0.75, 0.04, 0.03),
        ),
        ("kappaEqSigRho", (0.07, 0.4, 0.04, 0.5, 0.8, 0.03, 0.03)),
    ];
    let options: Vec<VanillaOption> = STRIKES
        .iter()
        .map(|&k| make_call(today, k, maturity))
        .collect();
    for (&(name, scheme), tol) in schemes().iter().zip(tol) {
        for &(model_name, params) in &heston_models {
            let model = heston_model(make_heston_process(today, params));
            let analytic = AnalyticHestonEngine::with_laguerre(Arc::clone(&model), 172);
            let fd = FdHestonVanillaEngine::new(Arc::clone(&model))
                .with_t_grid((maturity * time_steps_per_year) as usize)
                .with_x_grid(200)
                .with_v_grid(40)
                .with_damping_steps(0)
                .with_scheme(scheme)
                .with_multiple_strikes(STRIKES.to_vec());
            let calculated = fd.calculate_strikes(&options[0]).unwrap();
            let avg_price_diff = options
                .iter()
                .zip(&calculated)
                .map(|(o, c)| (analytic.calculate(o).unwrap().value - c.value).abs())
                .sum::<Real>()
                / STRIKES.len() as Real;
            assert!(
                avg_price_diff <= tol,
                "scheme {name}, model {model_name}: average error {avg_price_diff} > {tol}"
            );
        }
    }
}

/// Today for the cases C++ runs on `Date::todaysDate()`.
fn mc_today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

/// A zero curve on `today + i·period` for `i` in `0..=n`, with rate `rate(i)`.
fn zero_curve(
    today: Date,
    n: i32,
    unit: TimeUnit,
    rate: impl Fn(Real) -> Real,
    dc: &DayCounter,
) -> Arc<dyn YieldTermStructure> {
    let dates = (0..=n).map(|i| today + Period::new(i, unit)).collect();
    let rates = (0..=n).map(|i| rate(Real::from(i))).collect();
    Arc::new(ZeroCurve::new(dates, rates, dc.clone()).unwrap())
}

fn hw_forward_process(
    r_ts: &Arc<dyn YieldTermStructure>,
    a: Real,
    sigma: Real,
    forward_measure_time: Real,
) -> Arc<HullWhiteForwardProcess> {
    let mut process = HullWhiteForwardProcess::new(Arc::clone(r_ts), a, sigma).unwrap();
    process.set_forward_measure_time(forward_measure_time);
    Arc::new(process)
}

/// C++ `MakeMCHestonHullWhiteEngine<PseudoRandom>` with antithetic variates,
/// an absolute tolerance and seed 42.
fn mc_engine(
    process: HybridHestonHullWhiteProcess,
    steps: usize,
    control_variate: bool,
    tolerance: Real,
) -> McHestonHullWhiteEngine<PseudoRandom> {
    McHestonHullWhiteEngine::<PseudoRandom>::new(
        Arc::new(process),
        McTimeSteps::Total(steps),
        McAccuracy::Tolerance {
            tolerance,
            max_samples: None,
        },
    )
    .unwrap()
    .with_antithetic_variate(true)
    .with_control_variate(control_variate)
    .with_seed(42)
}

/// `testMcVanillaPricing` with the engine (the models tests run a hand-written
/// simulation of the joint process instead).
#[test]
fn test_mc_vanilla_pricing() {
    let dc = DayCounter::new(Actual360::new());
    let today = mc_today();
    let r_ts = zero_curve(
        today,
        40,
        TimeUnit::Years,
        |i| 0.03 + 0.0003 * (i / 4.0).sin().exp(),
        &dc,
    );
    let q_ts = zero_curve(
        today,
        40,
        TimeUnit::Years,
        |i| 0.02 + 0.0001 * (i / 5.0).sin().exp(),
        &dc,
    );
    let maturity = today + Period::new(20, TimeUnit::Years);
    let bsm_process = bsm(100.0, &q_ts, &r_ts, flat_vol(today, 0.25, &dc));
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        0.0625,
        0.5,
        0.0625,
        1e-5,
        0.3,
    ));
    let hw_process = hw_forward_process(&r_ts, 0.01, 0.01, dc.year_fraction(today, maturity));
    let hw_model =
        Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap());
    let tol = 0.05;
    for corr in [-0.9, -0.5, 0.0, 0.5, 0.9] {
        let option =
            VanillaOption::european(PlainVanillaPayoff::new(OptionType::Put, 100.0), maturity);
        let joint = HybridHestonHullWhiteProcess::new(
            Arc::clone(&heston_process),
            Arc::clone(&hw_process),
            corr,
        )
        .unwrap();
        let result = mc_engine(joint, 1, true, tol).calculate(&option).unwrap();
        let expected =
            AnalyticBsmHullWhiteEngine::new(corr, Arc::clone(&bsm_process), Arc::clone(&hw_model))
                .calculate(&option)
                .unwrap()
                .value;
        let (calculated, error) = (result.value, result.error_estimate.unwrap());
        let bound = if corr == 0.0 { 1e-4 } else { 3.0 * error };
        assert!(
            (calculated - expected).abs() <= bound,
            "corr {corr}: calculated {calculated}, error {error}, expected {expected}"
        );
    }
}

#[test]
fn test_mc_pure_heston_pricing() {
    let dc = DayCounter::new(Actual360::new());
    let today = mc_today();
    let r_ts = zero_curve(
        today,
        100,
        TimeUnit::Months,
        |i| 0.02 + 0.0002 * (i / 10.0).sin().exp(),
        &dc,
    );
    let q_ts = zero_curve(
        today,
        100,
        TimeUnit::Months,
        |i| 0.02 + 0.0001 * (i / 20.0).sin().exp(),
        &dc,
    );
    let maturity = today + Period::new(2, TimeUnit::Years);
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        0.08,
        1.5,
        0.0625,
        0.5,
        -0.8,
    ));
    let hw_process = hw_forward_process(
        &r_ts,
        0.1,
        1e-8,
        dc.year_fraction(today, maturity + Period::new(1, TimeUnit::Years)),
    );
    let analytic = AnalyticHestonEngine::new(Arc::new(RwLock::new(
        HestonModel::new(Arc::clone(&heston_process)).unwrap(),
    )));
    let tol = 0.001;
    for corr in [-0.45, 0.45, 0.25] {
        for strike in [100.0, 75.0, 50.0, 150.0] {
            let joint = HybridHestonHullWhiteProcess::with_discretization(
                Arc::clone(&heston_process),
                Arc::clone(&hw_process),
                corr,
                HybridHestonHullWhiteDiscretization::Euler,
            )
            .unwrap();
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(OptionType::Put, strike), maturity);
            let expected = analytic.calculate(&option).unwrap().value;
            let result = mc_engine(joint, 2, true, tol).calculate(&option).unwrap();
            let (calculated, error) = (result.value, result.error_estimate.unwrap());
            let diff = (calculated - expected).abs();
            assert!(
                diff <= 3.0 * error || diff <= tol,
                "corr {corr}, strike {strike}: calculated {calculated}, error {error}, expected {expected}"
            );
        }
    }
}

#[test]
fn test_analytic_heston_hull_white_pricing() {
    let dc = DayCounter::new(Actual360::new());
    let today = mc_today();
    let r_ts = zero_curve(
        today,
        40,
        TimeUnit::Years,
        |i| 0.03 + 0.0001 * (i / 4.0).sin().exp(),
        &dc,
    );
    let q_ts = zero_curve(
        today,
        40,
        TimeUnit::Years,
        |i| 0.02 + 0.0002 * (i / 3.0).sin().exp(),
        &dc,
    );
    let maturity = today + Period::new(5, TimeUnit::Years);
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        0.08,
        1.5,
        0.0625,
        0.5,
        -0.8,
    ));
    let heston_model = Arc::new(RwLock::new(
        HestonModel::new(Arc::clone(&heston_process)).unwrap(),
    ));
    let hw_process = hw_forward_process(&r_ts, 0.01, 0.01, dc.year_fraction(today, maturity));
    let hull_white =
        Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap());
    let analytic = AnalyticHestonHullWhiteEngine::new(heston_model, hull_white, 128);
    let tol = 0.002;
    for option_type in [OptionType::Put, OptionType::Call] {
        for strike in [80.0, 120.0] {
            let joint = HybridHestonHullWhiteProcess::with_discretization(
                Arc::clone(&heston_process),
                Arc::clone(&hw_process),
                0.0,
                HybridHestonHullWhiteDiscretization::Euler,
            )
            .unwrap();
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), maturity);
            let result = mc_engine(joint, 1, true, tol).calculate(&option).unwrap();
            let expected = analytic.calculate(&option).unwrap().value;
            let (calculated, error) = (result.value, result.error_estimate.unwrap());
            let diff = (calculated - expected).abs();
            assert!(
                diff <= 3.0 * error || diff <= tol,
                "{option_type:?} {strike}: calculated {calculated}, error {error}, expected {expected}"
            );
        }
    }
}

#[test]
fn test_discretization_error() {
    let dc = DayCounter::new(Actual360::new());
    let today = mc_today();
    let curve = |i: Real| 0.04 + 0.0001 * i.sin().exp();
    let r_ts = zero_curve(today, 31, TimeUnit::Years, curve, &dc);
    let q_ts = zero_curve(today, 31, TimeUnit::Years, curve, &dc);
    let maturity = today + Period::new(10, TimeUnit::Years);
    let v = 0.25;
    let bsm_process = bsm(100.0, &q_ts, &r_ts, flat_vol(today, v, &dc));
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        v * v,
        1.0,
        v * v,
        1e-6,
        -0.4,
    ));
    let hw_process = hw_forward_process(&r_ts, 0.01, 0.01, 20.147_222_222_222_222);
    let hw_model =
        Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap());
    let tol = 0.05;
    for corr in [-0.85, 0.5] {
        for strike in [50.0, 100.0, 125.0] {
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(OptionType::Put, strike), maturity);
            let expected = AnalyticBsmHullWhiteEngine::new(
                corr,
                Arc::clone(&bsm_process),
                Arc::clone(&hw_model),
            )
            .calculate(&option)
            .unwrap()
            .value;
            // the default (BSM-Hull-White) discretization, no control variate
            let joint = HybridHestonHullWhiteProcess::new(
                Arc::clone(&heston_process),
                Arc::clone(&hw_process),
                corr,
            )
            .unwrap();
            let result = mc_engine(joint, 1, false, tol).calculate(&option).unwrap();
            let (calculated, error) = (result.value, result.error_estimate.unwrap());
            let diff = (calculated - expected).abs();
            assert!(
                diff <= 3.0 * error || diff <= 1e-5,
                "corr {corr}, strike {strike}: calculated {calculated}, error {error}, expected {expected}"
            );
        }
    }
}

mod calibration {
    use std::sync::{Arc, RwLock};

    use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Real, Result, SimpleQuote, Time};
    use rustingale_engines::{AnalyticBsmHullWhiteEngine, FdHestonHullWhiteVanillaEngine};
    use rustingale_instruments::{PricingEngine, VanillaOption, implied_volatility};
    use rustingale_math::Array;
    use rustingale_math::optimization::{Constraint, EndCriteria, LevenbergMarquardt};
    use rustingale_models::equity::HestonModel;
    use rustingale_models::processes::{
        GeneralizedBlackScholesProcess, HestonProcess, HullWhiteProcess,
    };
    use rustingale_models::shortrate::HullWhite;
    use rustingale_models::{
        AnalyticHestonPricer, CalibratedModel, CalibrationErrorType, CalibrationHelper,
        HestonModelHelper, HestonOptionPricer, calibrate_model,
    };
    use rustingale_termstructures::yields::YieldTermStructure;
    use rustingale_time::calendars::Target;
    use rustingale_time::daycounters::Actual365Fixed;
    use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};

    use super::{flat_rate, flat_vol};

    /// `rho² + equity/short-rate correlation² <= 1`
    /// (C++ `HestonHullWhiteCorrelationConstraint`).
    struct HestonHullWhiteCorrelationConstraint {
        equity_short_rate_corr: Real,
    }

    impl Constraint for HestonHullWhiteCorrelationConstraint {
        fn test(&self, params: &Array) -> bool {
            let rho = params[3];
            rho * rho + self.equity_short_rate_corr * self.equity_short_rate_corr <= 1.0
        }
    }

    /// Prices a calibration helper's option with a vanilla engine (C++
    /// `helper->setPricingEngine(engine)`).
    struct EnginePricer(FdHestonHullWhiteVanillaEngine, Arc<dyn YieldTermStructure>);

    impl HestonOptionPricer for EnginePricer {
        fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
            Arc::clone(&self.1)
        }

        fn npv(
            &self,
            option_type: OptionType,
            strike: Real,
            maturity_date: Date,
            _tau: Time,
        ) -> Result<Real> {
            let option = VanillaOption::european(
                PlainVanillaPayoff::new(option_type, strike),
                maturity_date,
            );
            Ok(self.0.calculate(&option)?.value)
        }
    }

    #[test]
    #[expect(clippy::too_many_lines, reason = "C++'s two-stage calibration")]
    fn test_heston_hull_white_calibration() {
        let dc = DayCounter::new(Actual365Fixed::new());
        let calendar = Calendar::new(Target::new());
        let today = Date::new(28, Month::March, 2004).unwrap();
        let r_ts = flat_rate(today, 0.05, &dc);
        let hw_process =
            Arc::new(HullWhiteProcess::new(Arc::clone(&r_ts), 0.00883, 0.00631).unwrap());
        let hull_white_model = Arc::new(
            HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap(),
        );
        let q_ts = flat_rate(today, 0.02, &dc);
        let s0: Arc<dyn Quote> = SimpleQuote::new(100.0).into_arc();

        // starting point of the pure Heston calibration
        let start_v0 = 0.2 * 0.2;
        let heston_process = Arc::new(HestonProcess::new(
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
            Arc::clone(&s0),
            start_v0,
            0.5,
            start_v0,
            0.25,
            -0.5,
        ));
        let mut analytic_model = Arc::new(RwLock::new(
            HestonModel::new(Arc::clone(&heston_process)).unwrap(),
        ));
        let analytic_pricer: Arc<dyn HestonOptionPricer> = Arc::new(
            AnalyticHestonPricer::with_laguerre(Arc::clone(&analytic_model), 164),
        );
        let equity_short_rate_corr = -0.5;
        let strikes = [50.0, 75.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0];
        let maturities: [Real; 9] = [1.0 / 12.0, 3.0 / 12.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0];
        #[rustfmt::skip]
        let vol = [
            0.482627,0.407617,0.366682,0.340110,0.314266,0.280241,0.252471,0.325552,
            0.464811,0.393336,0.354664,0.329758,0.305668,0.273563,0.244024,0.244886,
            0.441864,0.375618,0.340464,0.318249,0.297127,0.268839,0.237972,0.225553,
            0.407506,0.351125,0.322571,0.305173,0.289034,0.267361,0.239315,0.213761,
            0.366761,0.326166,0.306764,0.295279,0.284765,0.270592,0.250702,0.222928,
            0.345671,0.314748,0.300259,0.291744,0.283971,0.273475,0.258503,0.235683,
            0.324512,0.303631,0.293981,0.288338,0.283193,0.276248,0.266271,0.250506,
            0.311278,0.296340,0.289481,0.285482,0.281840,0.276924,0.269856,0.258609,
            0.303219,0.291534,0.286187,0.283073,0.280239,0.276414,0.270926,0.262173,
        ];
        let helper = |maturity: Period, strike: Real, vol: Real| {
            HestonModelHelper::with_spot_quote(
                maturity,
                &calendar,
                Arc::clone(&s0),
                strike,
                SimpleQuote::new(vol).into_arc(),
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                CalibrationErrorType::PriceError,
            )
            .unwrap()
        };
        let months = |t: Real| Period::new((t * 12.0).round() as i32, TimeUnit::Months);

        let mut options = Vec::new();
        for (i, &t) in maturities.iter().enumerate() {
            let maturity = months(t);
            let exercise_date = today + maturity;
            for (j, &strike) in strikes.iter().enumerate() {
                let option_type = if strike * r_ts.discount_time(t, false).unwrap()
                    >= s0.value().unwrap() * q_ts.discount_time(t, false).unwrap()
                {
                    OptionType::Call
                } else {
                    OptionType::Put
                };
                let v = vol[i * strikes.len() + j];
                let market_value = helper(maturity, strike, v).market_value();
                // Improve the quality of the starting point for the full
                // Heston-Hull-White calibration: the vol at which the
                // Black-Scholes-Hull-White price is the market one
                let dummy_option = VanillaOption::european(
                    PlainVanillaPayoff::new(option_type, strike),
                    exercise_date,
                );
                let vt = implied_volatility(market_value, 1e-8, 100, 0.0001, 10.0, |sigma| {
                    let process = Arc::new(GeneralizedBlackScholesProcess::new(
                        Arc::clone(&s0),
                        Arc::clone(&q_ts),
                        Arc::clone(&r_ts),
                        flat_vol(today, sigma, &dc),
                    ));
                    Ok(AnalyticBsmHullWhiteEngine::new(
                        equity_short_rate_corr,
                        process,
                        Arc::clone(&hull_white_model),
                    )
                    .calculate(&dummy_option)?
                    .value)
                })
                .unwrap();
                options
                    .push(helper(maturity, strike, vt).with_pricer(Arc::clone(&analytic_pricer)));
            }
        }
        let constraint: Arc<dyn Constraint> = Arc::new(HestonHullWhiteCorrelationConstraint {
            equity_short_rate_corr,
        });
        let end_criteria = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-4, Some(1.0e-8)).unwrap();
        let mut om = LevenbergMarquardt::new(1e-6, 1e-8, 1e-8, false);
        calibrate_model(
            &mut analytic_model,
            &mut options,
            &mut om,
            &end_criteria,
            Some(Arc::clone(&constraint)),
            &[],
            &[],
        )
        .unwrap();

        let params = analytic_model.read().unwrap().params();
        let mut fdm_model = Arc::new(RwLock::new(HestonModel::new(heston_process).unwrap()));
        fdm_model.write().unwrap().set_params(&params).unwrap();
        let mut options = Vec::new();
        for (i, &t) in maturities.iter().enumerate() {
            let t_grid = (t * 5.0).max(5.0) as usize;
            let engine = FdHestonHullWhiteVanillaEngine::new(
                Arc::clone(&fdm_model),
                Arc::clone(&hw_process),
                equity_short_rate_corr,
            )
            .with_t_grid(t_grid)
            .with_x_grid(45)
            .with_v_grid(11)
            .with_r_grid(5)
            .with_damping_steps(0)
            .with_control_variate(true)
            .with_multiple_strikes(strikes.to_vec());
            let pricer: Arc<dyn HestonOptionPricer> =
                Arc::new(EnginePricer(engine, Arc::clone(&r_ts)));
            for j in 0..strikes.len() {
                // C++ starts each maturity with the middle strike, which its
                // cache then prices the others from
                let js = (j + (strikes.len() - 1) / 2) % strikes.len();
                options.push(
                    helper(months(t), strikes[js], vol[i * strikes.len() + js])
                        .with_pricer(Arc::clone(&pricer)),
                );
            }
        }
        let mut vm = LevenbergMarquardt::new(1e-6, 1e-2, 1e-2, false);
        calibrate_model(
            &mut fdm_model,
            &mut options,
            &mut vm,
            &end_criteria,
            Some(constraint),
            &[],
            &[],
        )
        .unwrap();

        let model = fdm_model.read().unwrap();
        let rel_tol = 0.01;
        for (name, calculated, expected) in [
            ("v0", model.v0(), 0.12),
            ("theta", model.theta(), 0.09),
            ("kappa", model.kappa(), 2.0),
            ("sigma", model.sigma(), 0.5),
            ("rho", model.rho(), -0.75),
        ] {
            assert!(
                ((calculated - expected) / expected).abs() <= rel_tol,
                "{name}: calculated {calculated}, expected {expected}"
            );
        }
    }
}

/// Rust-only: the multiple-strike results (C++'s cache) carry the right
/// Greeks. With a vanishing vol of vol the Heston model is Black-Scholes, so
/// every strike's value, delta and gamma read off one solve must match the
/// analytic Black-Scholes ones.
#[test]
fn test_multiple_strike_greeks() {
    let today = Date::new(27, Month::December, 2004).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let process = make_heston_process(today, (0.09, 1.0, 0.09, 1e-6, 0.0, 0.04, 0.03));
    let bsm_process = bsm(
        100.0,
        process.dividend_yield(),
        process.risk_free_rate(),
        flat_vol(today, 0.3, &dc),
    );
    let engine = FdHestonVanillaEngine::new(heston_model(process))
        .with_t_grid(100)
        .with_x_grid(400)
        .with_v_grid(3)
        .with_multiple_strikes(STRIKES.to_vec());
    let calculated = engine
        .calculate_strikes(&make_call(today, 100.0, 1.0))
        .unwrap();
    let analytic = AnalyticEuropeanEngine::new(bsm_process);
    for (&strike, c) in STRIKES.iter().zip(&calculated) {
        let e = analytic.calculate(&make_call(today, strike, 1.0)).unwrap();
        for (greek, c, e, tol) in [
            ("value", c.value, e.value, 2e-2),
            ("delta", c.delta.unwrap(), e.delta.unwrap(), 1e-3),
            ("gamma", c.gamma.unwrap(), e.gamma.unwrap(), 1e-4),
        ] {
            assert!((c - e).abs() <= tol, "strike {strike}: {greek} {c} vs {e}");
        }
    }
}
