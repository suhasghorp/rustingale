//! Port of QuantLib `test-suite/cliquetoption.cpp`: the analytic cliquet and
//! performance engines against Haug and against finite differences, and
//! the Monte Carlo performance engine against the analytic one.
//!
//! C++ reprices one option after setting quotes; here each scenario builds its
//! own immutable market. C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{OptionType, PercentageStrikePayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticCliquetEngine, AnalyticPerformanceEngine, McAccuracy, McPerformanceEngine,
};
use rustingale_instruments::{CliquetOption, Instrument, OptionResults, PricingEngine};
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Frequency, Month, Period, TimeUnit};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// Flat Black-Scholes-Merton market on `reference`, all curves Actual/360.
fn process_on(
    reference: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(reference, q, dc()).unwrap()),
            Arc::new(FlatForward::continuous(reference, r, dc()).unwrap()),
            Arc::new(BlackConstantVol::new(
                reference,
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

fn process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    process_on(today(), s, q, r, v)
}

fn cliquet(
    option_type: OptionType,
    moneyness: Real,
    resets: &[Date],
    maturity: Date,
) -> CliquetOption {
    CliquetOption::new(
        PercentageStrikePayoff::new(option_type, moneyness),
        Exercise::european(maturity),
        resets.to_vec(),
    )
    .unwrap()
}

/// Reset dates every `tenor` from today, up to but excluding `maturity`.
fn resets(tenor: Period, maturity: Date) -> Vec<Date> {
    std::iter::successors(Some(today() + tenor), |&d| Some(d + tenor))
        .take_while(|&d| d < maturity)
        .collect()
}

/// Haug's cliquet (p. 37): spot 60, q 4%, r 8%, vol 30%, a call at 110%
/// reset in 90 days and maturing in 360; 4.4064 to 1e-4.
#[test]
fn test_values() {
    let option = cliquet(Call, 1.1, &[today() + 90], today() + 360);
    let calculated = AnalyticCliquetEngine::new(process(60.0, 0.04, 0.08, 0.30))
        .calculate(&option)
        .unwrap()
        .value;
    assert!((calculated - 4.4064).abs() <= 1e-4, "{calculated}");
}

/// The engine's Greeks against central differences, relative to the spot,
/// within 1e-5: calls and puts at 90%, 100% and 110%, over one and two
/// years reset semiannually and quarterly, on q 4-6%, r 1-15% and vols 11%,
/// 50% and 120%. Theta reprices the market a day earlier and later with
/// the same reset dates, as C++ moves its evaluation date.
fn test_option_greeks<E: PricingEngine<CliquetOption, Results = OptionResults>>(
    engine: impl Fn(Arc<GeneralizedBlackScholesProcess>) -> E,
) {
    let tolerance = 1.0e-5;
    let u = 100.0;
    for option_type in [Call, Put] {
        for moneyness in [0.9, 1.0, 1.1] {
            for length in [1, 2] {
                for frequency in [Frequency::Semiannual, Frequency::Quarterly] {
                    let maturity = today() + Period::new(length, TimeUnit::Years);
                    let tenor = Period::from_frequency(frequency).unwrap();
                    let option =
                        cliquet(option_type, moneyness, &resets(tenor, maturity), maturity);
                    for q in [0.04, 0.05, 0.06] {
                        for r in [0.01, 0.05, 0.15] {
                            for v in [0.11, 0.50, 1.20] {
                                let price =
                                    |reference: Date, u: Real, q: Real, r: Real, v: Real| {
                                        engine(process_on(reference, u, q, r, v))
                                            .calculate(&option)
                                            .unwrap()
                                    };
                                let results = price(today(), u, q, r, v);
                                if results.value <= u * 1.0e-5 {
                                    continue;
                                }
                                let du = u * 1.0e-4;
                                let (up, down) = (
                                    price(today(), u + du, q, r, v),
                                    price(today(), u - du, q, r, v),
                                );
                                let (dr, dq, dv) = (r * 1.0e-4, q * 1.0e-4, v * 1.0e-4);
                                let central = |p: Real, m: Real, h: Real| (p - m) / (2.0 * h);
                                let dt = dc().year_fraction(today() - 1, today() + 1);
                                let expected = [
                                    ("delta", central(up.value, down.value, du)),
                                    ("gamma", central(up.delta.unwrap(), down.delta.unwrap(), du)),
                                    (
                                        "theta",
                                        (price(today() + 1, u, q, r, v).value
                                            - price(today() - 1, u, q, r, v).value)
                                            / dt,
                                    ),
                                    (
                                        "rho",
                                        central(
                                            price(today(), u, q, r + dr, v).value,
                                            price(today(), u, q, r - dr, v).value,
                                            dr,
                                        ),
                                    ),
                                    (
                                        "divRho",
                                        central(
                                            price(today(), u, q + dq, r, v).value,
                                            price(today(), u, q - dq, r, v).value,
                                            dq,
                                        ),
                                    ),
                                    (
                                        "vega",
                                        central(
                                            price(today(), u, q, r, v + dv).value,
                                            price(today(), u, q, r, v - dv).value,
                                            dv,
                                        ),
                                    ),
                                ];
                                let calculated = [
                                    results.delta,
                                    results.gamma,
                                    results.theta,
                                    results.rho,
                                    results.dividend_rho,
                                    results.vega,
                                ];
                                for ((greek, expected), calculated) in
                                    expected.into_iter().zip(calculated)
                                {
                                    let calculated = calculated.unwrap();
                                    let error = (expected - calculated).abs() / u;
                                    assert!(
                                        error <= tolerance,
                                        "{greek} {option_type:?} {moneyness} {length}y {frequency:?} q {q} r {r} v {v}: {calculated} vs {expected}"
                                    );
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_greeks() {
    test_option_greeks(AnalyticCliquetEngine::new);
}

#[test]
fn test_performance_greeks() {
    test_option_greeks(AnalyticPerformanceEngine::new);
}

/// The Monte Carlo performance engine (pseudo-random, Brownian bridge,
/// tolerance 5e-3, seed 42) against the analytic one, within 1.5e-2: calls
/// and puts at 90% and 110%, over two and four semiannual or quarterly
/// periods, on q 4% and 6%, r 1% and 10%, vols 10% and 90%.
#[test]
fn test_mc_performance() {
    for option_type in [Call, Put] {
        for moneyness in [0.9, 1.1] {
            for length in [2, 4] {
                for frequency in [Frequency::Semiannual, Frequency::Quarterly] {
                    let tenor = Period::from_frequency(frequency).unwrap();
                    let maturity = today() + tenor * length;
                    let option =
                        cliquet(option_type, moneyness, &resets(tenor, maturity), maturity);
                    for q in [0.04, 0.06] {
                        for r in [0.01, 0.10] {
                            for v in [0.10, 0.90] {
                                let process = process(100.0, q, r, v);
                                let reference =
                                    AnalyticPerformanceEngine::new(Arc::clone(&process))
                                        .calculate(&option)
                                        .unwrap()
                                        .value;
                                let value = McPerformanceEngine::<PseudoRandom>::new(
                                    process,
                                    McAccuracy::Tolerance {
                                        tolerance: 5.0e-3,
                                        max_samples: None,
                                    },
                                )
                                .unwrap()
                                .with_brownian_bridge(true)
                                .with_seed(42)
                                .calculate(&option)
                                .unwrap()
                                .value;
                                assert!(
                                    (reference - value).abs() <= 1.5e-2,
                                    "{option_type:?} {moneyness} {length} {frequency:?} q {q} r {r} v {v}: {value} vs {reference}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Sloped zero curves (r from 3% to 6%, q from 1% to 3% over two years) and
/// Black vols 20%, 25%, 22% and 30% at 90, 180, 360 and 720 days.
fn sloped_process() -> Arc<GeneralizedBlackScholesProcess> {
    let curve = |rates: [Real; 4]| {
        let dates = [0, 180, 360, 720].map(|d| today() + d).to_vec();
        Arc::new(ZeroCurve::new(dates, rates.to_vec(), dc()).unwrap())
    };
    let vols = BlackVarianceCurve::new(
        today(),
        &[90, 180, 360, 720].map(|d| today() + d),
        &[0.2, 0.25, 0.22, 0.3],
        dc(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    // C++ picks `LocalVolCurve` from the vol's type; here its constructor
    Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(100.0).into_arc(),
        curve([0.01, 0.015, 0.02, 0.03]),
        curve([0.03, 0.04, 0.05, 0.06]),
        Arc::new(vols),
    ))
}

/// Both analytic engines against QuantLib 1.44 to 1e-12 (value, delta,
/// gamma, theta, rho, dividend rho, vega): on a flat market (spot 60, q 4%,
/// r 8%, vol 30%) and on sloped curves with a term structure of volatility.
#[test]
fn analytic_against_cpp() {
    // (type, moneyness, reset days, maturity days)
    let options = [
        (Call, 1.1, vec![90], 360),
        (Put, 0.9, vec![60, 150, 300], 500),
        (Call, 0.95, vec![100, 400], 700),
    ];
    #[rustfmt::skip]
    let flat = [
        [4.406454339365002, 0.073440905656083216, 0.0, 0.17625817357460052, 16.222801043795474, -20.629255383160473, 19.770420015612533],
        [0.072710156435193657, 0.0, 0.0, 0.005816812514815496, 0.24951215216379405, -0.32222230859898771, 0.3262283508268069],
        [4.8509904611945807, 0.080849841019909635, 0.0, 0.19403961844778339, -18.530014422578198, 13.762314202519459, 33.088863992557059],
        [0.079119146619294117, 0.0, 0.0, 0.00632953172954353, -0.34451207800333394, 0.26708105366594909, 0.54010108997355555],
        [16.933375029988596, 0.28222291716647596, 0.0, 0.6773350011995436, 49.130954618116832, -74.883806696577977, 37.225255710646493],
        [0.27460564149763944, 0.0, 0.0, 0.021968451319811177, 0.60986246608548944, -1.0255863075279006, 0.60367559368598234],
    ];
    #[rustfmt::skip]
    let sloped = [
        [4.8411663949769235, 0.048411663949769423, 0.0, 0.10892624388698084, 25.472653394068129, -30.313819789045052, 32.705392767988535],
        [0.048140112793681966, 0.0, 0.0, 0.0026477062036525064, 0.24126269129685213, -0.28940280409053409, 0.32521941374422481],
        [6.8660838142464566, 0.068660838142464556, 0.0, 0.18575047051311294, -28.902781885957257, 21.443749115923211, 52.853829739435447],
        [0.067507325553361947, 0.0, 0.0, 0.0039249334030462433, -0.32588549145942158, 0.25277505129713251, 0.5209549947861053],
        [28.348338415890407, 0.28348338415890439, 0.0, 0.93962232409595636, 82.978987837503126, -127.59774250764345, 63.795090667256972],
        [0.27752671702003728, 0.0, 0.0, 0.017795204389007505, 0.61040934738479069, -1.0456769304360876, 0.62550798590447698],
    ];
    for (market, expected) in [
        (process(60.0, 0.04, 0.08, 0.3), flat),
        (sloped_process(), sloped),
    ] {
        let mut expected = expected.iter();
        for (option_type, moneyness, reset_days, maturity) in &options {
            let resets: Vec<Date> = reset_days.iter().map(|&d| today() + d).collect();
            let option = cliquet(*option_type, *moneyness, &resets, today() + *maturity);
            let cliquet = AnalyticCliquetEngine::new(Arc::clone(&market))
                .calculate(&option)
                .unwrap();
            let performance = AnalyticPerformanceEngine::new(Arc::clone(&market))
                .calculate(&option)
                .unwrap();
            for (engine, results) in [("cliquet", cliquet), ("performance", performance)] {
                let calculated = [
                    results.value,
                    results.delta.unwrap(),
                    results.gamma.unwrap(),
                    results.theta.unwrap(),
                    results.rho.unwrap(),
                    results.dividend_rho.unwrap(),
                    results.vega.unwrap(),
                ];
                for (calculated, expected) in calculated.into_iter().zip(expected.next().unwrap()) {
                    assert!(
                        (calculated - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                        "{engine} {option_type:?} {moneyness}: {calculated} vs {expected}"
                    );
                }
            }
        }
    }
}

/// The Monte Carlo engine against QuantLib 1.44 to 1e-12: a quarterly
/// call at 90% over a year on spot 100, q 4%, r 1%, vol 90% (Brownian
/// bridge, tolerance 5e-3, seed 42), and a put at 110% reset at 100, 300
/// and 500 days, maturing at 700, on the sloped market (10000 pseudo-random
/// samples, seed 7; 1000 low-discrepancy antithetic samples).
#[test]
fn mc_against_cpp() {
    let maturity = today() + Period::new(12, TimeUnit::Months);
    let quarterly = resets(Period::new(3, TimeUnit::Months), maturity);
    assert_eq!(
        quarterly.iter().map(|&d| d - today()).collect::<Vec<_>>(),
        [90, 182, 274]
    );
    let option = cliquet(Call, 0.9, &quarterly, maturity);
    let results = McPerformanceEngine::<PseudoRandom>::new(
        process(100.0, 0.04, 0.01, 0.9),
        McAccuracy::Tolerance {
            tolerance: 5e-3,
            max_samples: None,
        },
    )
    .unwrap()
    .with_brownian_bridge(true)
    .with_seed(42)
    .calculate(&option)
    .unwrap();
    let close = |calculated: Real, expected: Real| (calculated - expected).abs() <= 1e-12;
    assert!(
        close(results.value, 0.65169569858203791),
        "{}",
        results.value
    );
    assert!(close(
        results.error_estimate.unwrap(),
        0.0049584714677116202
    ));

    let option = cliquet(
        Put,
        1.1,
        &[100, 300, 500].map(|d| today() + d),
        today() + 700,
    );
    let results =
        McPerformanceEngine::<PseudoRandom>::new(sloped_process(), McAccuracy::Samples(10000))
            .unwrap()
            .with_seed(7)
            .calculate(&option)
            .unwrap();
    assert!(
        close(results.value, 0.39537170964885243),
        "{}",
        results.value
    );
    assert!(close(
        results.error_estimate.unwrap(),
        0.0023661517925962147
    ));
    let results =
        McPerformanceEngine::<LowDiscrepancy>::new(sloped_process(), McAccuracy::Samples(1000))
            .unwrap()
            .with_antithetic_variate(true)
            .with_seed(7)
            .calculate(&option)
            .unwrap();
    assert!(
        close(results.value, 0.39552454844242663),
        "{}",
        results.value
    );
    assert_eq!(results.error_estimate, None);
}

/// A smile: Black vols at strikes 80 to 120 and 90 to 720 days, `0.2 +
/// 0.03 |2 - i| + 0.01 j - 0.005 i` at strike `i` and date `j`, on spot 100,
/// q 2%, r 5%. Both analytic engines read the vol at the moneyness times
/// the spot; against QuantLib 1.44 to 1e-12 (value and vega).
#[test]
fn analytic_on_smile_against_cpp() {
    let strikes = vec![80.0, 90.0, 100.0, 110.0, 120.0];
    let mut matrix = Matrix::zeros(5, 4);
    for i in 0..5 {
        for j in 0..4 {
            #[expect(clippy::cast_precision_loss, reason = "small indices")]
            let (x, y) = (i as Real, j as Real);
            matrix[(i, j)] = 0.2 + 0.03 * (2.0 - x).abs() + 0.01 * y - 0.005 * x;
        }
    }
    let surface = BlackVarianceSurface::new(
        today(),
        Calendar::new(NullCalendar::new()),
        &[90, 180, 360, 720].map(|d| today() + d),
        strikes,
        &matrix,
        dc(),
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();
    let market = Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        Arc::new(FlatForward::continuous(today(), 0.02, dc()).unwrap()),
        Arc::new(FlatForward::continuous(today(), 0.05, dc()).unwrap()),
        Arc::new(surface),
    ));
    // (type, moneyness, reset days, maturity days, [cliquet value, vega],
    // [performance value, vega])
    #[rustfmt::skip]
    let cases = [
        (Call, 1.1, vec![90], 360, [5.2698323915419323, 32.872546124778104], [0.052304564928000022, 0.32626924262178414]),
        (Put, 0.9, vec![60, 150, 300], 500, [5.9792792611604693, 52.507263819149927], [0.058773137123684455, 0.51670431322200838]),
        (Call, 0.95, vec![100, 400], 700, [24.52936478460267, 63.671699479902969], [0.24023620366180831, 0.62368357304122168]),
    ];
    for (option_type, moneyness, reset_days, maturity, cliquet_expected, performance_expected) in
        cases
    {
        let resets: Vec<Date> = reset_days.iter().map(|&d| today() + d).collect();
        let option = cliquet(option_type, moneyness, &resets, today() + maturity);
        let cliquet = AnalyticCliquetEngine::new(Arc::clone(&market))
            .calculate(&option)
            .unwrap();
        let performance = AnalyticPerformanceEngine::new(Arc::clone(&market))
            .calculate(&option)
            .unwrap();
        for (engine, results, expected) in [
            ("cliquet", cliquet, cliquet_expected),
            ("performance", performance, performance_expected),
        ] {
            for (calculated, expected) in [results.value, results.vega.unwrap()]
                .into_iter()
                .zip(expected)
            {
                assert!(
                    (calculated - expected).abs() <= 1e-12 * expected.abs().max(1.0),
                    "{engine} {option_type:?} {moneyness}: {calculated} vs {expected}"
                );
            }
        }
    }
}

/// An option expiring today is not expired; its reset dates are past, so
/// every engine errors.
#[test]
fn expiring_today() {
    let option = cliquet(Call, 1.0, &[today() - 90], today());
    let market = process(100.0, 0.04, 0.05, 0.2);
    assert!(
        AnalyticCliquetEngine::new(Arc::clone(&market))
            .calculate(&option)
            .is_err()
    );
    assert!(
        AnalyticPerformanceEngine::new(Arc::clone(&market))
            .calculate(&option)
            .is_err()
    );
    let mc = McPerformanceEngine::<PseudoRandom>::new(market, McAccuracy::Samples(10)).unwrap();
    assert!(mc.calculate(&option).is_err());
}

fn err<T: std::fmt::Debug>(result: rustingale_core::Result<T>) -> String {
    result.unwrap_err().to_string()
}

/// The constructor's checks; expiry follows the exercise date.
#[test]
fn construction_errors() {
    let payoff = PercentageStrikePayoff::new(Call, 1.0);
    let european = Exercise::european(today() + 360);
    let new = |payoff, exercise, resets: &[i32]| {
        CliquetOption::new(
            payoff,
            exercise,
            resets.iter().map(|&d| today() + d).collect(),
        )
    };
    let american = Exercise::american(today(), today() + 360, false).unwrap();
    assert!(err(new(payoff, american, &[90])).contains("not an European option"));
    assert!(
        err(new(
            PercentageStrikePayoff::new(Call, 0.0),
            european.clone(),
            &[90]
        ))
        .contains("negative or zero moneyness given")
    );
    assert!(err(new(payoff, european.clone(), &[])).contains("no reset dates given"));
    assert!(
        err(new(payoff, european.clone(), &[90, 360]))
            .contains("reset date greater or equal to maturity")
    );
    assert!(err(new(payoff, european.clone(), &[180, 90])).contains("unsorted reset dates"));
    assert!(err(new(payoff, european.clone(), &[90, 90])).contains("unsorted reset dates"));
    let option = new(payoff, european, &[90, 180]).unwrap();
    assert_eq!(option.payoff(), payoff);
    assert_eq!(option.reset_dates(), [today() + 90, today() + 180]);
    assert_eq!(option.exercise().last_date().unwrap(), today() + 360);
    assert!(!option.is_expired(today() + 360).unwrap());
    assert!(option.is_expired(today() + 361).unwrap());
}

/// Past expiry the option is worth nothing, with zero Greeks, for all three
/// engines.
#[test]
fn expired_options() {
    let option = cliquet(Call, 1.0, &[today() - 100], today() - 1);
    let market = process(100.0, 0.04, 0.05, 0.2);
    let mc = McPerformanceEngine::<PseudoRandom>::new(Arc::clone(&market), McAccuracy::Samples(10))
        .unwrap();
    for results in [
        AnalyticCliquetEngine::new(Arc::clone(&market))
            .calculate(&option)
            .unwrap(),
        AnalyticPerformanceEngine::new(Arc::clone(&market))
            .calculate(&option)
            .unwrap(),
        mc.calculate(&option).unwrap(),
    ] {
        assert_eq!(results.value, 0.0);
        assert_eq!(results.delta, Some(0.0));
    }
}

/// The engines' errors: a null spot, a period already started (its start
/// is before today), a reset date today for the Monte Carlo engine (C++'s
/// path pricer finds the path a node short), and a tolerance without an
/// error estimate.
#[test]
fn engine_errors() {
    let option = cliquet(Call, 1.0, &[today() + 90], today() + 180);
    let null_spot = process(0.0, 0.04, 0.05, 0.2);
    assert!(
        err(AnalyticCliquetEngine::new(Arc::clone(&null_spot)).calculate(&option))
            .contains("negative or null underlying")
    );
    assert!(
        err(AnalyticPerformanceEngine::new(null_spot).calculate(&option))
            .contains("negative or null underlying")
    );

    let market = process(100.0, 0.04, 0.05, 0.2);
    let started = cliquet(Call, 1.0, &[today() - 10, today() + 90], today() + 180);
    assert!(
        AnalyticCliquetEngine::new(Arc::clone(&market))
            .calculate(&started)
            .is_err()
    );
    assert!(
        AnalyticPerformanceEngine::new(Arc::clone(&market))
            .calculate(&started)
            .is_err()
    );

    let today_reset = cliquet(Call, 1.0, &[today(), today() + 90], today() + 180);
    let mc = McPerformanceEngine::<PseudoRandom>::new(Arc::clone(&market), McAccuracy::Samples(10))
        .unwrap();
    assert!(err(mc.calculate(&today_reset)).contains("discounts/options mismatch"));
    assert!(
        err(McPerformanceEngine::<LowDiscrepancy>::new(
            market,
            McAccuracy::Tolerance {
                tolerance: 1e-3,
                max_samples: None
            }
        ))
        .contains("does not allow an error estimate")
    );
}
