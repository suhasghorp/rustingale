//! The cases of `test-suite/hestonmodel.cpp` that need engines, and the
//! engines on the models' semi-analytic pricers against values printed by
//! a reference program built on QuantLib 1.44. The other cases are in
//! `rustingale-models`.

use std::sync::{Arc, RwLock};

use rustingale_cashflows::dividend_vector;
use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticBlackVasicekEngine, AnalyticGjrGarchEngine, AnalyticH1HwEngine, AnalyticHestonEngine,
    AnalyticPdfHestonEngine, AnalyticPtdHestonEngine, BatesDetJumpEngine,
    BatesDoubleExpDetJumpEngine, BatesDoubleExpEngine, BatesEngine, CosHestonEngine,
    ExponentialFittingHestonEngine, FdBlackScholesVanillaEngine, FdHestonBarrierEngine,
    FdHestonVanillaEngine, HestonExpansionEngine,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::optimization::{BoundaryConstraint, PositiveConstraint};
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_models::calibration::ConstantParameter;
use rustingale_models::equity::{
    AnalyticBatesDetJumpPricer, AnalyticBatesDoubleExpDetJumpPricer, AnalyticBatesDoubleExpPricer,
    AnalyticBatesPricer, AnalyticGjrGarchPricer, AnalyticH1HwPricer, AnalyticHestonPricer,
    AnalyticPtdHestonPricer, BatesDetJumpModel, BatesDoubleExpDetJumpModel, BatesDoubleExpModel,
    BatesModel, ComplexLogFormula, CosHestonPricer, ExponentialFittingHestonPricer,
    FourierIntegration, GjrGarchModel, HestonBlackVolSurface, HestonExpansionFormula,
    HestonExpansionPricer, HestonModel, PiecewiseTimeDependentHestonModel,
};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::{
    BatesProcess, GeneralizedBlackScholesProcess, GjrGarchProcess, HestonProcess,
};
use rustingale_models::{HullWhite, Vasicek};
use rustingale_termstructures::volatility::{BlackConstantVol, BlackVolTermStructure};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

type Curve = Arc<dyn YieldTermStructure>;

fn date(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn flat(today: Date, rate: Real, dc: &DayCounter) -> Curve {
    Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn isda() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

/// A process with `[v0, kappa, theta, sigma, rho]`.
fn process(r_ts: &Curve, q_ts: &Curve, spot: Real, p: [Real; 5]) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        Arc::clone(r_ts),
        Arc::clone(q_ts),
        SimpleQuote::new(spot).into_arc(),
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
    ))
}

fn model(r_ts: &Curve, q_ts: &Curve, spot: Real, p: [Real; 5]) -> Arc<RwLock<HestonModel>> {
    Arc::new(RwLock::new(
        HestonModel::new(process(r_ts, q_ts, spot, p)).unwrap(),
    ))
}

fn black_scholes(
    r_ts: &Curve,
    q_ts: &Curve,
    spot: Real,
    volatility: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(spot).into_arc(),
        Arc::clone(q_ts),
        Arc::clone(r_ts),
        volatility,
    ))
}

fn constant_vol(today: Date, volatility: Real, dc: &DayCounter) -> Arc<dyn BlackVolTermStructure> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        volatility,
        dc.clone(),
    ))
}

fn european(option_type: OptionType, strike: Real, maturity: Date) -> VanillaOption {
    VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), maturity)
}

fn value(
    engine: &dyn PricingEngine<VanillaOption, Results = OptionResults>,
    option: &VanillaOption,
) -> Real {
    engine.calculate(option).unwrap().value
}

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, tolerance {tolerance:e}"
    );
}

#[test]
fn test_fd_barrier_vs_cached() {
    let today = date(15, Month::May, 2025);
    let dc = DayCounter::new(Actual360::new());
    let model = model(
        &flat(today, 0.08, &dc),
        &flat(today, 0.04, &dc),
        100.0,
        [0.0625, 1.0, 0.0625, 0.001, 0.0],
    );
    let engine = FdHestonBarrierEngine::new(model)
        .with_t_grid(200)
        .with_x_grid(400)
        .with_v_grid(100);
    for (barrier_type, expected) in [
        (BarrierType::DownOut, 9.0246),
        (BarrierType::DownIn, 7.7627),
    ] {
        let option = BarrierOption::new(
            barrier_type,
            95.0,
            3.0,
            PlainVanillaPayoff::new(Call, 90.0),
            Exercise::european(today + 180),
        );
        let calculated = engine.calculate(&option).unwrap().value;
        close(calculated, expected, 1e-3, &format!("{barrier_type:?}"));
    }
}

#[test]
fn test_fd_vanilla_vs_cached() {
    let today = date(27, Month::December, 2004);
    let model = model(
        &flat(today, 0.7, &isda()),
        &flat(today, 0.4, &isda()),
        1.05,
        [0.3, 1.16, 0.2, 0.8, 0.8],
    );
    let engine = FdHestonVanillaEngine::new(model)
        .with_t_grid(100)
        .with_x_grid(200)
        .with_v_grid(100);
    let option = european(Put, 1.05, date(28, Month::March, 2005));
    close(value(&engine, &option), 0.06325, 1e-4, "European put");
}

#[test]
fn test_fd_vanilla_with_dividends_vs_cached() {
    let today = date(27, Month::December, 2004);
    let maturity = date(28, Month::March, 2006);
    let model = model(
        &flat(today, 0.05, &isda()),
        &flat(today, 0.0, &isda()),
        100.0,
        [0.04, 1.0, 0.04, 0.001, 0.0],
    );
    let dates = [
        date(27, Month::March, 2005),
        date(27, Month::September, 2005),
        date(27, Month::March, 2006),
    ];
    let engine = FdHestonVanillaEngine::new(model)
        .with_dividends(dividend_vector(&dates, &[1.0; 3]).unwrap())
        .with_t_grid(200)
        .with_x_grid(400)
        .with_v_grid(100);
    // C++'s value, by two independent frameworks
    let option = european(Call, 95.0, maturity);
    close(value(&engine, &option), 12.946, 5e-3, "with dividends");
}

#[test]
fn test_fd_american() {
    let today = date(27, Month::December, 2004);
    let (r_ts, q_ts) = (flat(today, 0.05, &isda()), flat(today, 0.03, &isda()));
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 95.0),
        Exercise::american(today, date(28, Month::March, 2006), false).unwrap(),
    );
    let engine =
        FdHestonVanillaEngine::new(model(&r_ts, &q_ts, 100.0, [0.04, 1.0, 0.04, 0.001, 0.0]))
            .with_t_grid(200)
            .with_x_grid(400)
            .with_v_grid(100);
    let reference = FdBlackScholesVanillaEngine::new(black_scholes(
        &r_ts,
        &q_ts,
        100.0,
        constant_vol(today, 0.2, &isda()),
    ))
    .with_t_grid(200)
    .with_x_grid(400);
    close(
        value(&engine, &option),
        value(&reference, &option),
        1e-3,
        "American put",
    );
}

#[test]
fn test_multiple_strikes_engine() {
    let today = date(27, Month::December, 2004);
    let maturity = date(28, Month::March, 2006);
    let model = model(
        &flat(today, 0.06, &isda()),
        &flat(today, 0.02, &isda()),
        1.05,
        [0.16, 2.5, 0.09, 0.8, -0.8],
    );
    let strikes = [1.0, 0.5, 0.75, 1.5, 2.0];
    let single = FdHestonVanillaEngine::new(model)
        .with_t_grid(20)
        .with_x_grid(400)
        .with_v_grid(50);
    let results = single
        .clone()
        .with_multiple_strikes(strikes.to_vec())
        .calculate_strikes(&european(Put, strikes[0], maturity))
        .unwrap();
    for (strike, calculated) in strikes.into_iter().zip(results) {
        let expected = single.calculate(&european(Put, strike, maturity)).unwrap();
        let check = |calculated: Real, expected: Real, what: &str| {
            close(
                calculated,
                expected,
                5e-3 * expected.abs(),
                &format!("{what} at {strike}"),
            );
        };
        check(calculated.value, expected.value, "value");
        check(calculated.delta.unwrap(), expected.delta.unwrap(), "delta");
        check(calculated.gamma.unwrap(), expected.gamma.unwrap(), "gamma");
        check(calculated.theta.unwrap(), expected.theta.unwrap(), "theta");
    }
}

#[test]
fn test_local_vol_from_heston_model() {
    let today = date(28, Month::June, 2021);
    let year = today + Period::new(1, TimeUnit::Years);
    let zero = |dates: Vec<Date>, rates: Vec<Real>| -> Curve {
        Arc::new(ZeroCurve::new(dates, rates, a365()).unwrap())
    };
    let r_ts = zero(
        vec![today, today + 90, today + 180, year],
        vec![0.075, 0.05, 0.075, 0.1],
    );
    let q_ts = zero(vec![today, today + 90, year], vec![0.06, 0.04, 0.12]);
    let model = model(&r_ts, &q_ts, 100.0, [0.1, 1.0, 0.16, 0.8, -0.75]);
    let pricer = |order| {
        AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::OptimalCV,
            FourierIntegration::GaussLaguerre(order),
            1e-25,
            -0.5,
        )
        .unwrap()
    };
    let option = european(Call, 120.0, year);
    let expected = value(&AnalyticHestonEngine::with_pricer(pricer(192)), &option);
    let surface = HestonBlackVolSurface::with_pricer(Arc::clone(&model), pricer(24)).unwrap();
    let engine =
        FdBlackScholesVanillaEngine::new(black_scholes(&r_ts, &q_ts, 100.0, Arc::new(surface)))
            .with_t_grid(25)
            .with_x_grid(125)
            .with_damping_steps(1)
            .with_scheme(FdmSchemeDesc::douglas())
            .with_volatility(FdmBlackScholesVolatility::Local {
                illegal_local_vol_overwrite: Some(0.4),
            });
    close(
        value(&engine, &option),
        expected,
        0.002,
        "by local volatility",
    );
}

#[test]
fn test_analytic_pdf_heston_engine() {
    let today = date(5, Month::January, 2014);
    let maturity = date(5, Month::July, 2014);
    let t = Real::from(maturity - today) / 365.0;
    let r_ts = flat(today, 0.07, &a365());
    let model = model(
        &r_ts,
        &flat(today, 0.185, &a365()),
        100.0,
        [0.1, 4.0, 0.05, 1.0, -0.5],
    );
    let tolerance = 1e-6;
    let engine = AnalyticPdfHestonEngine::new(Arc::clone(&model), tolerance);
    let reference = AnalyticHestonEngine::with_laguerre(model, 178);
    for i in 0..8 {
        let strike = 40.0 + 20.0 * Real::from(i);
        let option = european(Call, strike, maturity);
        close(
            value(&engine, &option),
            value(&reference, &option),
            3.0 * tolerance,
            &format!("call {strike}"),
        );
    }
    let discount = r_ts.discount(maturity, false).unwrap();
    for i in 0..15 {
        let strike = 40.0 + 10.0 * Real::from(i);
        let digital =
            VanillaOption::european(CashOrNothingPayoff::new(Call, strike, 1.0), maturity);
        let eps = 0.01;
        let call = |strike| value(&reference, &european(Call, strike, maturity));
        let expected = (call(strike - eps) - call(strike + eps)) / (2.0 * eps);
        close(
            value(&engine, &digital),
            expected,
            tolerance,
            &format!("digital {strike}"),
        );
        close(
            engine.cdf(strike, t).unwrap(),
            1.0 - expected / discount,
            tolerance,
            &format!("distribution at {strike}"),
        );
    }
}

fn parameter(value: Real) -> rustingale_models::calibration::Parameter {
    ConstantParameter::with_value(value, Arc::new(PositiveConstraint))
        .unwrap()
        .into_parameter()
}

/// A one-year call and put, struck at 105, against C++'s.
fn check_pair(
    engine: &dyn PricingEngine<VanillaOption, Results = OptionResults>,
    call: Real,
    put: Real,
    what: &str,
) {
    let maturity = date(13, Month::March, 2021);
    for (option_type, expected) in [(Call, call), (Put, put)] {
        close(
            value(engine, &european(option_type, 105.0, maturity)),
            expected,
            1e-9,
            &format!("{what} {option_type:?}"),
        );
    }
    // expired and American options
    let expired = european(Call, 105.0, date(12, Month::March, 2020));
    assert!(value(engine, &expired).abs() < 1e-300, "{what}");
    let american = VanillaOption::new(
        PlainVanillaPayoff::new(Call, 105.0),
        Exercise::american(date(13, Month::March, 2020), maturity, false).unwrap(),
    );
    assert!(engine.calculate(&american).is_err(), "{what}");
}

#[test]
#[expect(clippy::too_many_lines, reason = "one engine after the other")]
fn pricer_engines_match_cpp() {
    let today = date(13, Month::March, 2020);
    let (r_ts, q_ts) = (flat(today, 0.05, &a365()), flat(today, 0.02, &a365()));
    let p = [0.04, 1.5, 0.05, 0.4, -0.6];
    let quote = || SimpleQuote::new(100.0).into_arc();

    let heston = model(&r_ts, &q_ts, 100.0, p);
    let (call, put) = (6.731_201_716_601_731, 8.590_423_958_501_141);
    check_pair(
        &CosHestonEngine::new(CosHestonPricer::new(Arc::clone(&heston), 16.0, 200)),
        call,
        put,
        "cosines",
    );
    let (call, put) = (6.731_201_716_881_046, 8.590_423_958_780_473);
    check_pair(
        &ExponentialFittingHestonEngine::new(ExponentialFittingHestonPricer::new(Arc::clone(
            &heston,
        ))),
        call,
        put,
        "exponential fitting",
    );
    check_pair(
        &HestonExpansionEngine::new(HestonExpansionPricer::new(
            Arc::clone(&heston),
            HestonExpansionFormula::Lpp3,
        )),
        6.692_796_156_563_695,
        8.552_018_398_463_122,
        "expansion",
    );
    let correlation =
        ConstantParameter::with_value(-0.6, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))
            .unwrap()
            .into_parameter();
    let time_dependent = PiecewiseTimeDependentHestonModel::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        quote(),
        0.04,
        parameter(0.05),
        parameter(1.5),
        parameter(0.4),
        correlation,
        TimeGrid::new(2.0, 4).unwrap(),
    )
    .unwrap();
    check_pair(
        &AnalyticPtdHestonEngine::new(AnalyticPtdHestonPricer::new(
            Arc::new(RwLock::new(time_dependent)),
            144,
        )),
        6.731_201_716_881_024,
        8.590_423_958_780_441,
        "time-dependent",
    );

    let jumps = Arc::new(BatesProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        quote(),
        p[0],
        p[1],
        p[2],
        p[3],
        p[4],
        0.3,
        -0.05,
        0.1,
    ));
    check_pair(
        &BatesEngine::new(AnalyticBatesPricer::new(
            Arc::new(RwLock::new(BatesModel::new(Arc::clone(&jumps)).unwrap())),
            144,
        )),
        7.099_487_741_530_361,
        8.958_709_983_429_777,
        "Bates",
    );
    check_pair(
        &BatesDetJumpEngine::new(AnalyticBatesDetJumpPricer::new(
            Arc::new(RwLock::new(
                BatesDetJumpModel::new(jumps, 1.0, 0.1).unwrap(),
            )),
            144,
        )),
        7.010_985_506_531_611,
        8.870_207_748_431_028,
        "Bates, deterministic jumps",
    );
    let heston_process = process(&r_ts, &q_ts, 100.0, p);
    let double = BatesDoubleExpModel::new(Arc::clone(&heston_process), 0.1, 0.1, 0.1, 0.5).unwrap();
    let (call, put) = (6.907_190_983_481_172, 8.766_413_225_380_596);
    check_pair(
        &BatesDoubleExpEngine::new(AnalyticBatesDoubleExpPricer::new(
            Arc::new(RwLock::new(double)),
            144,
        )),
        call,
        put,
        "double exponential",
    );
    let double =
        BatesDoubleExpDetJumpModel::new(heston_process, 0.1, 0.1, 0.1, 0.5, 1.0, 0.1).unwrap();
    check_pair(
        &BatesDoubleExpDetJumpEngine::new(AnalyticBatesDoubleExpDetJumpPricer::new(
            Arc::new(RwLock::new(double)),
            144,
        )),
        call,
        put,
        "double exponential, deterministic jumps",
    );

    let garch = GjrGarchProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        quote(),
        0.04 / 252.0,
        2e-6,
        0.024,
        0.93,
        0.059,
        0.1,
    );
    check_pair(
        &AnalyticGjrGarchEngine::new(AnalyticGjrGarchPricer::new(Arc::new(RwLock::new(
            GjrGarchModel::new(Arc::new(garch)).unwrap(),
        )))),
        6.579_181_424_665_384,
        8.475_962_447_258_709,
        "GJR-GARCH",
    );
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), 0.1, 0.01).unwrap());
    let calmer = model(&r_ts, &q_ts, 100.0, [0.04, 1.5, 0.05, 0.3, -0.6]);
    check_pair(
        &AnalyticH1HwEngine::new(AnalyticH1HwPricer::new(calmer, hull_white, 0.3, 144).unwrap()),
        7.038_537_478_380_427,
        8.897_759_720_279_836,
        "H1-HW",
    );

    // the density cuts the tails off
    let density = AnalyticPdfHestonEngine::new(heston, 1e-8);
    let maturity = date(13, Month::March, 2021);
    for (option_type, expected, tolerance) in [
        (Call, 6.731_201_716_881, 1e-6),
        (Put, 8.590_423_958_78, 3e-3),
    ] {
        close(
            value(&density, &european(option_type, 105.0, maturity)),
            expected,
            tolerance,
            "density",
        );
    }
    assert!(
        density
            .calculate(&VanillaOption::new(
                PlainVanillaPayoff::new(Call, 105.0),
                Exercise::american(today, maturity, false).unwrap(),
            ))
            .is_err()
    );
}

#[test]
fn black_vasicek_engine_matches_cpp() {
    let today = date(13, Month::March, 2020);
    let (r_ts, q_ts) = (flat(today, 0.05, &a365()), flat(today, 0.0, &a365()));
    let vasicek = Arc::new(Vasicek::new(0.03, 0.3, 0.05, 0.02, 0.0).unwrap());
    let process = black_scholes(&r_ts, &q_ts, 100.0, constant_vol(today, 0.2, &a365()));
    let cases = [
        (-0.5, 365, 5.221_243_351_920_663, 11.685_862_060_412_589),
        (-0.5, 3650, 36.524_455_718_902_296, 8.452_584_659_377_305),
        (0.0, 365, 5.399_756_049_451_483, 11.864_374_757_943_409),
        (0.0, 3650, 38.597_239_021_227_64, 10.525_367_961_702_646),
        (0.7, 365, 5.643_595_927_551_537, 12.108_214_636_043_463),
        (0.7, 3650, 41.202_104_678_683_71, 13.130_233_619_158_709),
    ];
    for (correlation, days, call, put) in cases {
        let engine = AnalyticBlackVasicekEngine::new(
            Arc::clone(&process),
            Arc::clone(&vasicek),
            correlation,
        );
        for (option_type, expected) in [(Call, call), (Put, put)] {
            close(
                value(&engine, &european(option_type, 110.0, today + days)),
                expected,
                1e-10,
                &format!("{option_type:?}, correlation {correlation}, {days} days"),
            );
        }
    }

    // a dividend yield lowers the spot, which C++ forgets
    let maturity = today + 365;
    let paying = black_scholes(
        &r_ts,
        &flat(today, 0.03, &a365()),
        100.0,
        constant_vol(today, 0.2, &a365()),
    );
    let lower = black_scholes(
        &r_ts,
        &q_ts,
        100.0 * (-0.03_f64).exp(),
        constant_vol(today, 0.2, &a365()),
    );
    let price = |process: &Arc<GeneralizedBlackScholesProcess>| {
        let engine =
            AnalyticBlackVasicekEngine::new(Arc::clone(process), Arc::clone(&vasicek), 0.3);
        value(&engine, &european(Call, 110.0, maturity))
    };
    close(price(&paying), price(&lower), 1e-12, "dividends");
    let engine = AnalyticBlackVasicekEngine::new(process, vasicek, 0.3);
    let digital = VanillaOption::european(CashOrNothingPayoff::new(Call, 110.0, 1.0), maturity);
    assert!(engine.calculate(&digital).is_err());
    assert!(value(&engine, &european(Call, 110.0, today + -1)).abs() < 1e-300);
}
