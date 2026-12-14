//! Port of QuantLib `test-suite/normalclvmodel.cpp`.

use std::sync::{Arc, RwLock};

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, QL_EPSILON, Rate, Real, SimpleQuote,
    Volatility,
};
use rustingale_engines::{
    AnalyticDoubleBarrierBinaryEngine, AnalyticEuropeanEngine, AnalyticHestonEngine,
    vanilla_implied_volatility,
};
use rustingale_experimental::{FdOrnsteinUhlenbeckVanillaEngine, NormalClvModel};
use rustingale_instruments::{
    DoubleBarrierOption, DoubleBarrierType, PricingEngine, VanillaOption,
};
use rustingale_math::randomnumbers::{LowDiscrepancy, SobolBrownianBridgeRsg};
use rustingale_methods::StochasticProcess1D;
use rustingale_methods::montecarlo::PathGenerator;
use rustingale_models::equity::{HestonBlackVolSurface, HestonModel};
use rustingale_models::processes::{
    GeneralizedBlackScholesProcess, HestonProcess, OrnsteinUhlenbeckProcess,
};
use rustingale_models::rnd::{BsmRndCalculator, HestonRndCalculator, RiskNeutralDensityCalculator};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVolTermStructure, SabrVolTermStructure,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

fn curve(today: Date, rate: Rate, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
}

fn process(
    spot: Real,
    q: &Arc<dyn YieldTermStructure>,
    r: &Arc<dyn YieldTermStructure>,
    volatility: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(spot).into_arc(),
        Arc::clone(q),
        Arc::clone(r),
        volatility,
    ))
}

fn flat_vol(today: Date, volatility: Volatility, dc: &DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        volatility,
        dc.clone(),
    ))
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn june() -> Date {
    Date::new(22, Month::June, 2016).unwrap()
}

/// Any process: the distribution of the asset does not depend on it.
fn some_kernel() -> OrnsteinUhlenbeckProcess {
    OrnsteinUhlenbeckProcess::new(1.0, 0.2, 0.0, 0.0).unwrap()
}

#[test]
fn test_bs_cumulative_distribution_function() {
    let (today, dc) = (june(), a365());
    let maturity = today + Period::new(6, TimeUnit::Months);
    let (q, r) = (curve(today, 0.05, &dc), curve(today, 0.1, &dc));
    let bs = process(100.0, &q, &r, flat_vol(today, 0.25, &dc));
    let model = NormalClvModel::new(Arc::clone(&bs), some_kernel(), vec![], 5).unwrap();
    let rnd = BsmRndCalculator::new(bs);
    let t = dc.year_fraction(today, maturity);
    for i in 1..40 {
        let x = 10.0 * Real::from(i);
        let difference = model.cdf(maturity, x).unwrap() - rnd.cdf(x.ln(), t).unwrap();
        assert!(difference.abs() <= 1.0e5 * QL_EPSILON, "{x}: {difference}");
        if (40.0..250.0).contains(&x) {
            let q = model.cdf(maturity, x).unwrap();
            assert!((model.inv_cdf(maturity, q).unwrap() - x).abs() < 1.0e-6);
        }
    }
    // no maturities to map
    assert!(model.mapping().is_err());
}

#[test]
fn test_heston_cumulative_distribution_function() {
    let (today, dc) = (june(), a365());
    let maturity = today + Period::new(1, TimeUnit::Years);
    let (q, r) = (curve(today, 0.05, &dc), curve(today, 0.1, &dc));
    let heston = Arc::new(HestonProcess::new(
        Arc::clone(&r),
        Arc::clone(&q),
        SimpleQuote::new(100.0).into_arc(),
        0.01,
        2.0,
        0.09,
        0.4,
        -0.75,
    ));
    let surface = HestonBlackVolSurface::new(Arc::new(RwLock::new(
        HestonModel::new(Arc::clone(&heston)).unwrap(),
    )))
    .unwrap();
    let bs = process(100.0, &q, &r, Arc::new(surface));
    let model = NormalClvModel::new(bs, some_kernel(), vec![], 5).unwrap();
    let rnd = HestonRndCalculator::new(heston).unwrap();
    let t = dc.year_fraction(today, maturity);
    for i in 0..16 {
        let x = 10.0 + 25.0 * Real::from(i);
        let difference = model.cdf(maturity, x).unwrap() - rnd.cdf(x.ln(), t).unwrap();
        assert!(difference.abs() <= 1.0e-6, "{x}: {difference}");
    }
}

/// The market of Grzelak's example: a SABR smile.
fn sabr_process() -> Arc<GeneralizedBlackScholesProcess> {
    let today = june();
    let dc = DayCounter::new(Actual360::new());
    let sabr = SabrVolTermStructure::new(0.2, 0.5, 0.2, -0.9, 1.0, 0.03, today, dc.clone());
    process(
        1.0,
        &curve(today, 0.0, &dc),
        &curve(today, 0.03, &dc),
        Arc::new(sabr),
    )
}

fn grzelak_kernel() -> OrnsteinUhlenbeckProcess {
    OrnsteinUhlenbeckProcess::new(1.3, 0.25, 1.0, 0.1).unwrap()
}

fn grzelak_dates() -> Vec<Date> {
    [18, 90, 180, 360, 720].map(|days| june() + days).to_vec()
}

/// Grzelak, *The CLV Framework* (2015).
#[test]
fn test_illustrative_1d_example() {
    let kernel = grzelak_kernel();
    let model = NormalClvModel::new(sabr_process(), kernel, grzelak_dates(), 4).unwrap();
    let g = model.mapping().unwrap();
    let cases = [
        (
            18,
            [1.070, 0.984, 0.903, 0.817],
            [1.104, 1.035, 0.969, 0.895],
        ),
        (
            180,
            [0.879, 0.668, 0.472, 0.261],
            [1.328, 1.122, 0.911, 0.668],
        ),
        (
            720,
            [0.528, 0.282, 0.052, -0.194],
            [1.657, 1.283, 0.854, 0.339],
        ),
    ];
    for (days, x, s) in cases {
        let date = june() + days;
        let t = Real::from(days) / 360.0;
        let calculated_x = model.collocation_points_x(date).unwrap();
        let calculated_s = model.collocation_points_y(date).unwrap();
        for j in 0..4 {
            assert!((calculated_x[j] - x[j]).abs() <= 1.0e-3, "{days}, {j}");
            assert!((calculated_s[j] - s[j]).abs() <= 1.0e-3, "{days}, {j}");
            let c = [2.3344, 0.7420, -0.7420, -2.3344][j];
            let x = kernel.expectation(0.0, 1.0, t) + kernel.std_deviation(0.0, 1.0, t) * c;
            assert!((g.value(t, x).unwrap() - s[j]).abs() <= 1.0e-3);
        }
    }
}

/// Collocation points and mapping of QuantLib 1.44, inside and outside the
/// maturities.
#[test]
fn test_mapping_against_quantlib() {
    let x = [
        1.0094384746293674,
        0.81966438079844073,
        0.65139400968336703,
        0.488288388486462,
        0.3200180173713883,
        0.13024392354046155,
    ];
    #[rustfmt::skip]
    let cases = [
        (None, [1.4446445677581301, 1.2725983128203062, 1.1052862713366165, 0.92984272242914234, 0.73712326656468119, 0.51225760725518443],
         [-0.13770594791938104, 0.91970490709896457, 0.51128424581134424, 1.0114739217459894, 0.88117752228535251, 1.5473653420781093, 1.4264293499659992, 2.2040044876147449]),
        // C++ gives the points in increasing order here
        (Some(0.999), [1.4177366784513272, 1.2557740104648085, 1.0993278453872815, 0.93622632123502625, 0.75770340567656647, 0.54896448610741766],
         [-0.13592101815073754, 0.91970489969756464, 0.51122126771174692, 1.0114738884622583, 0.88117916352555681, 1.5472529095534995, 1.4265310062714529, 2.1935480791899571]),
    ];
    for (p_max, y, values) in cases {
        let mut model =
            NormalClvModel::new(sabr_process(), grzelak_kernel(), grzelak_dates(), 6).unwrap();
        if let Some(p_max) = p_max {
            model = model.with_max_probability(p_max).unwrap();
        }
        let date = june() + 180;
        let calculated_x = model.collocation_points_x(date).unwrap();
        let calculated_y = model.collocation_points_y(date).unwrap();
        let g = model.mapping().unwrap();
        for i in 0..6 {
            if p_max.is_none() {
                assert!((calculated_x[i] - x[i]).abs() < 1.0e-12);
            }
            assert!((calculated_y[i] - y[i]).abs() < 1.0e-8, "{calculated_y:?}");
            // the points are mapped to each other
            let mapped = g.value(0.5, calculated_x[i]).unwrap();
            assert!((mapped - calculated_y[i]).abs() < 1.0e-12);
        }
        let points = [0.02, 0.1, 0.8, 2.5]
            .into_iter()
            .flat_map(|t| [(t, 0.3), (t, 0.9)]);
        for ((t, x), expected) in points.zip(values) {
            let calculated = g.value(t, x).unwrap();
            assert!(
                (calculated - expected).abs() < 1.0e-6,
                "g({t}, {x}): {calculated} against {expected}"
            );
        }
        assert!(g.value(0.0, 1.0).is_err());
    }
}

#[test]
fn bad_models_are_refused() {
    let new = |dates, order| NormalClvModel::new(sabr_process(), some_kernel(), dates, order);
    assert!(new(vec![june() + 90, june() + 18], 4).is_err());
    assert!(new(grzelak_dates(), 1).is_err());
    let model = new(vec![june(), june() + 18], 4).unwrap();
    assert!(model.mapping().is_err());
    for p_max in [0.5, 1.0, Real::NAN] {
        assert!(model.clone().with_max_probability(p_max).is_err());
    }
}

#[test]
fn test_monte_carlo_bs_option_pricing() {
    let (today, dc) = (june(), a365());
    let maturity = today + Period::new(1, TimeUnit::Years);
    let t = dc.year_fraction(today, maturity);
    let (q, r) = (curve(today, 0.04, &dc), curve(today, 0.1, &dc));
    let bs = process(100.0, &q, &r, flat_vol(today, 0.25, &dc));
    let kernel = OrnsteinUhlenbeckProcess::new(2.3, 0.35, 100.0, 100.0).unwrap();
    let dates = vec![today + Period::new(6, TimeUnit::Months), maturity];
    let g = NormalClvModel::new(Arc::clone(&bs), kernel, dates, 8)
        .unwrap()
        .mapping()
        .unwrap();

    let payoff = PlainVanillaPayoff::new(OptionType::Call, 110.0);
    let option = VanillaOption::european(payoff, maturity);
    let expected = AnalyticEuropeanEngine::new(bs)
        .calculate(&option)
        .unwrap()
        .value;

    let samples = 32_767;
    let mut sequence = LowDiscrepancy::make_sequence_generator(1, 23_455).unwrap();
    let sum: Real = (0..samples)
        .map(|_| {
            let dw = sequence.next_sequence().value[0];
            let s = g.value(t, kernel.evolve(0.0, 100.0, t, dw)).unwrap();
            (s - 110.0).max(0.0)
        })
        .sum();
    let calculated = sum / Real::from(samples) * r.discount(maturity, false).unwrap();
    assert!(
        (calculated - expected).abs() <= 0.01,
        "Monte Carlo: {calculated} against {expected}"
    );

    let calculated = FdOrnsteinUhlenbeckVanillaEngine::new(kernel, r)
        .with_underlying(move |x| g.value(t, x).unwrap_or(Real::NAN))
        .with_t_grid(50)
        .with_x_grid(800)
        .calculate(&option)
        .unwrap()
        .value;
    assert!(
        (calculated - expected).abs() <= 0.01,
        "finite differences: {calculated} against {expected}"
    );
}

/// The finite-difference engine on the process itself, against QuantLib
/// 1.44.
#[test]
fn fd_ornstein_uhlenbeck_engine_matches_quantlib() {
    let today = june();
    let dc = DayCounter::new(Actual360::new());
    let expiry = today + 360;
    let engine = FdOrnsteinUhlenbeckVanillaEngine::new(grzelak_kernel(), curve(today, 0.03, &dc))
        .with_t_grid(60)
        .with_x_grid(120)
        .with_damping_steps(2);
    let european = || Exercise::european(expiry);
    let american = || Exercise::american(today, expiry, false).unwrap();
    #[rustfmt::skip]
    let cases = [
        (european(), 0.5, [0.17237642722711305, -0.18401692465875055, -0.23235045013329134]),
        (european(), 0.7, [0.35081348005366741, -0.23554282035613466, -0.27463350735377012]),
        (american(), 0.5, [0.17330140603326305, -0.1850496783801584, -0.23774463092283016]),
        (american(), 0.7, [0.35181238883852539, -0.23667819122431827, -0.28041590183095044]),
    ];
    for (exercise, strike, [value, delta, theta]) in cases {
        let option = VanillaOption::new(PlainVanillaPayoff::new(OptionType::Put, strike), exercise);
        let results = engine.calculate(&option).unwrap();
        assert!((results.value - value).abs() < 1.0e-11, "{}", results.value);
        assert!((results.delta.unwrap() - delta).abs() < 1.0e-9);
        assert!(results.gamma.unwrap().abs() < 1.0e-9);
        assert!((results.theta.unwrap() - theta).abs() < 1.0e-9);
    }

    // expired, and expiring today
    let payoff = PlainVanillaPayoff::new(OptionType::Put, 1.5);
    let price = |date| {
        let option = VanillaOption::european(payoff, date);
        engine.calculate(&option).unwrap().value
    };
    assert_eq!(price(today - 1), 0.0);
    assert_eq!(price(today), 0.5);
}

/// Double no-touch options against Black-Scholes, as in figure 8.8 of
/// Clark, *Foreign Exchange Option Pricing*.
#[test]
#[expect(clippy::too_many_lines, reason = "ported QuantLib testMoustacheGraph")]
fn test_moustache_graph() {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let today = Date::new(5, Month::August, 2016).unwrap();
    let maturity = today + Period::new(1, TimeUnit::Years);
    let t = dc.year_fraction(today, maturity);
    let (q, r) = (curve(today, 0.01, &dc), curve(today, 0.02, &dc));
    let theta: Real = 0.06;
    let heston = Arc::new(RwLock::new(
        HestonModel::new(Arc::new(HestonProcess::new(
            Arc::clone(&r),
            Arc::clone(&q),
            SimpleQuote::new(100.0).into_arc(),
            0.09,
            1.0,
            theta,
            0.8,
            -0.8,
        )))
        .unwrap(),
    ));
    let surface = HestonBlackVolSurface::new(Arc::clone(&heston)).unwrap();

    let atm = VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 100.0), maturity);
    let atm_value = AnalyticHestonEngine::new(heston)
        .calculate(&atm)
        .unwrap()
        .value;
    let flat = process(100.0, &q, &r, flat_vol(today, theta.sqrt(), &dc));
    let atm_vol =
        vanilla_implied_volatility(&atm, atm_value, &flat, 1.0e-4, 100, 1.0e-7, 4.0).unwrap();
    let analytic = AnalyticDoubleBarrierBinaryEngine::new(process(
        100.0,
        &q,
        &r,
        flat_vol(today, atm_vol, &dc),
    ));

    let mut dates = vec![today + Period::new(2, TimeUnit::Weeks)];
    while dates[dates.len() - 1] < maturity {
        dates.push(dates[dates.len() - 1] + Period::new(2, TimeUnit::Weeks));
    }
    let kernel = OrnsteinUhlenbeckProcess::new(-0.8, 0.15, 100.0, 100.0).unwrap();
    let g = NormalClvModel::new(process(100.0, &q, &r, Arc::new(surface)), kernel, dates, 8)
        .unwrap()
        .mapping()
        .unwrap();

    let expected = [
        0.0093023407,
        0.090099067,
        0.13903052,
        0.11206888,
        0.059511722,
        0.016627484,
        -0.0091168814,
        -0.020725808,
        -0.022513829,
        -0.020280851,
        -0.015967361,
        -0.011476705,
        -0.0071604902,
        -0.003219595,
        -0.00014875974,
        0.0049910036,
        0.0034770584,
        0.0023821554,
    ];
    let barriers: Vec<(Real, Real)> = (0..18)
        .map(|i| 10.0 + 5.0 * Real::from(i))
        .map(|distance| ((100.0 - distance).max(1.0e-2), 100.0 + distance))
        .collect();

    let steps = 200;
    let samples = 100_000;
    let grid = TimeGrid::new(t, steps).unwrap();
    let mut paths = PathGenerator::new(
        Arc::new(kernel),
        grid.clone(),
        SobolBrownianBridgeRsg::with_factors_and_steps(1, steps).unwrap(),
        false,
    )
    .unwrap();
    let mut survivors = vec![0; barriers.len()];
    for _ in 0..samples {
        let path = &paths.next_path().unwrap().value;
        let (mut low, mut high) = (Real::MAX, Real::MIN);
        for j in 1..=steps {
            let s = g.value(grid[j], path.value(j)).unwrap();
            low = low.min(s);
            high = high.max(s);
        }
        for (count, &(lower, upper)) in survivors.iter_mut().zip(&barriers) {
            *count += i32::from(low > lower && high < upper);
        }
    }

    let discount = r.discount(maturity, false).unwrap();
    for ((count, (lower, upper)), expected) in survivors.into_iter().zip(barriers).zip(expected) {
        let option = DoubleBarrierOption::new(
            DoubleBarrierType::KnockOut,
            lower,
            upper,
            0.0,
            CashOrNothingPayoff::new(OptionType::Call, 0.0, 1.0),
            Exercise::european(maturity),
        );
        let black = analytic.calculate(&option).unwrap().value;
        let calculated = discount * Real::from(count) / Real::from(samples) - black;
        assert!(
            (calculated - expected).abs() <= 1.0e-5,
            "barriers {lower} and {upper}: {calculated} against {expected}"
        );
    }
}
