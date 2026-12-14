//! Port of QuantLib `test-suite/variancegamma.cpp`, and of `testFFTEngines`
//! of `europeanoption.cpp`.

use std::sync::Arc;

use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::AnalyticEuropeanEngine;
use rustingale_experimental::variancegamma::{
    FftVanillaEngine, FftVarianceGammaEngine, VarianceGammaEngine, VarianceGammaProcess,
};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Thirty360, Thirty360Convention};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use OptionType::{Call, Put};

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat(today: Date, rate: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
}

/// Spot, dividend yield, risk-free rate, sigma, nu and theta.
type ProcessData = [Real; 6];

fn vg_process([s, q, r, sigma, nu, theta]: ProcessData) -> Arc<VarianceGammaProcess> {
    Arc::new(
        VarianceGammaProcess::new(
            SimpleQuote::new(s).into_arc(),
            flat(today(), q, &dc()),
            flat(today(), r, &dc()),
            sigma,
            nu,
            theta,
        )
        .unwrap(),
    )
}

fn bs_process(s: Real, q: Real, r: Real, v: Real) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            flat(today(), q, &dc()),
            flat(today(), r, &dc()),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                v,
                dc(),
            )),
        )
        .unwrap(),
    )
}

fn option(option_type: OptionType, strike: Real, days: i32) -> VanillaOption {
    VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), today() + days)
}

#[track_caller]
fn check(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: {calculated}, expected {expected} within {tolerance}"
    );
}

#[test]
fn test_variance_gamma() {
    let processes = [
        [6000.0, 0.00, 0.05, 0.20, 0.05, -0.50],
        [6000.0, 0.02, 0.05, 0.15, 0.01, -0.50],
    ];
    let mut options: Vec<VanillaOption> = (0..21)
        .map(|i| option(Call, 5550.0 + 50.0 * Real::from(i), 360))
        .collect();
    options.push(option(Put, 5550.0, 360));
    let results = [
        [
            955.1637, 922.7529, 890.9872, 859.8739, 829.4197, 799.6303, 770.5104, 742.0640,
            714.2943, 687.2032, 660.7921, 635.0613, 610.0103, 585.6379, 561.9416, 538.9186,
            516.5649, 494.8760, 473.8464, 453.4700, 433.7400, 234.4870,
        ],
        [
            732.8705, 698.5542, 665.1404, 632.6498, 601.1002, 570.5068, 540.8824, 512.2367,
            484.5766, 457.9064, 432.2273, 407.5381, 383.8346, 361.1102, 339.3559, 318.5599,
            298.7087, 279.7864, 261.7751, 244.6552, 228.4057, 130.9974,
        ],
    ];
    let tolerance = 0.01;
    for (data, expected) in processes.into_iter().zip(results) {
        let process = vg_process(data);
        let analytic = VarianceGammaEngine::new(Arc::clone(&process));
        let fft = FftVarianceGammaEngine::new(process)
            .calculate_all(&options)
            .unwrap();
        assert_eq!(fft.len(), options.len());
        for ((option, fft), expected) in options.iter().zip(&fft).zip(expected) {
            let what = format!("{data:?} K={}", option.strike());
            let calculated = analytic.calculate(option).unwrap().npv();
            check(calculated, expected, tolerance, &format!("analytic {what}"));
            check(fft.npv(), expected, tolerance, &format!("fft {what}"));
        }
    }
}

/// C++ only checks that the calculation ends. Its price, 1.806, is wrong; the
/// right one is checked here with the transform engine and put-call parity.
#[test]
fn test_singularity_at_zero() {
    let valuation = Date::new(1, Month::January, 2017).unwrap();
    let maturity = Date::new(10, Month::January, 2017).unwrap();
    let dc = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let process = Arc::new(
        VarianceGammaProcess::new(
            SimpleQuote::new(100.0).into_arc(),
            flat(valuation, 0.0, &dc),
            flat(valuation, 0.05, &dc),
            0.12,
            0.2,
            -0.14,
        )
        .unwrap(),
    );
    let engine = VarianceGammaEngine::new(Arc::clone(&process));
    let price = |t| {
        let option = VanillaOption::european(PlainVanillaPayoff::new(t, 98.0), maturity);
        let fft = FftVarianceGammaEngine::new(Arc::clone(&process));
        let value = engine.calculate(&option).unwrap().npv();
        check(value, fft.calculate(&option).unwrap().npv(), 1e-4, "fft");
        value
    };
    let discount = (-0.05_f64 * 9.0 / 360.0).exp();
    check(
        price(Call) - price(Put),
        100.0 - 98.0 * discount,
        2e-5,
        "parity",
    );
}

/// `testFFTEngines` of `europeanoption.cpp`.
#[test]
fn test_fft_engines() {
    let spot = 100.0;
    let options: Vec<_> = [Call, Put]
        .into_iter()
        .flat_map(|t| [75.0, 100.0, 125.0].map(|k| option(t, k, 360)))
        .collect();
    for q in [0.00, 0.05] {
        for r in [0.01, 0.05, 0.15] {
            for v in [0.11, 0.50, 1.20] {
                let process = bs_process(spot, q, r, v);
                let analytic = AnalyticEuropeanEngine::new(Arc::clone(&process));
                let engine = FftVanillaEngine::new(process);
                let all = engine.calculate_all(&options).unwrap();
                for (option, result) in options.iter().zip(all) {
                    let what =
                        format!("{} K={} {q} {r} {v}", option.option_type(), option.strike());
                    let expected = analytic.calculate(option).unwrap().npv();
                    let single = engine.calculate(option).unwrap().npv();
                    // C++ tolerates 1% of the spot
                    check(single, expected, 1e-4, &what);
                    check(result.npv(), single, 1e-9, &what);
                }
            }
        }
    }
}

/// Not in QuantLib's suite: prices of QuantLib 1.44's integration engine with
/// an accuracy of 1e-9.
#[test]
fn analytic_prices_match_quantlib() {
    let index = [6000.0, 0.02, 0.05, 0.15, 0.01, -0.5];
    let stock = [100.0, 0.02, 0.05, 0.2, 0.3, -0.1];
    for (data, option, expected) in [
        (
            [6000.0, 0.0, 0.05, 0.2, 0.05, -0.5],
            option(Call, 6000.0, 360),
            687.203_178_340_221,
        ),
        (index, option(Put, 5550.0, 360), 131.002_412_574_709),
        (stock, option(Call, 110.0, 180), 2.224_284_433_881_55),
        (stock, option(Put, 90.0, 180), 1.670_843_151_132_85),
    ] {
        let engine = VarianceGammaEngine::new(vg_process(data));
        let default = engine.calculate(&option).unwrap().npv();
        check(default, expected, 1e-5, "default accuracy");
        let precise = engine.with_absolute_error(1e-10).unwrap();
        let value = precise.calculate(&option).unwrap().npv();
        check(value, expected, 1e-7, "high accuracy");
    }
}

/// Not in QuantLib's suite: as the clock loses its randomness the price tends
/// to that of Black-Scholes. C++'s integration fails from nu = 0.002.
#[test]
fn small_variance_rate_tends_to_black_scholes() {
    let option = option(Call, 100.0, 360);
    let expected = AnalyticEuropeanEngine::new(bs_process(100.0, 0.02, 0.05, 0.2))
        .calculate(&option)
        .unwrap()
        .npv();
    for nu in [2e-3, 1e-4, 1e-6] {
        let process = vg_process([100.0, 0.02, 0.05, 0.2, nu, -0.1]);
        let value = VarianceGammaEngine::new(Arc::clone(&process))
            .calculate(&option)
            .unwrap()
            .npv();
        check(value, expected, 5.0 * nu + 1e-4, &format!("nu={nu}"));
        let fft = FftVarianceGammaEngine::new(process)
            .calculate(&option)
            .unwrap();
        check(value, fft.npv(), 1e-4, &format!("fft, nu={nu}"));
    }
}

/// Not in QuantLib's suite: the prices are proportional to the spot. C++'s
/// transform gives 0.85 instead of 0.022 for a spot of 1.
#[test]
fn transform_does_not_depend_on_the_scale() {
    for scale in [1e-4, 0.01, 1.0, 5.0, 1e6] {
        let value = FftVarianceGammaEngine::new(vg_process([scale, 0.02, 0.05, 0.2, 0.3, -0.1]))
            .calculate(&option(Call, 1.1 * scale, 180))
            .unwrap();
        check(value.npv() / scale, 0.022_242_844_3, 1e-6, "variance gamma");
        let value = FftVanillaEngine::new(bs_process(scale, 0.02, 0.05, 0.3))
            .calculate(&option(Call, 1.1 * scale, 180))
            .unwrap();
        check(value.npv() / scale, 0.051_873_717_26, 1e-6, "Black-Scholes");
    }
}

/// Not in QuantLib's suite: strikes far from the spot widen the grid. (The
/// damping multiplies rounding errors at very low strikes.)
#[test]
fn transform_with_extreme_strikes() {
    let engine = FftVanillaEngine::new(bs_process(100.0, 0.0, 0.05, 0.2));
    let low = engine.calculate(&option(Call, 0.01, 360)).unwrap().npv();
    check(low, 100.0 - 0.01 * (-0.05_f64).exp(), 1e-4, "low strike");
    let high = engine.calculate(&option(Call, 1e9, 360)).unwrap().npv();
    check(high, 0.0, 1e-4, "high strike");
}

/// Not in QuantLib's suite: several expiries in one call, in the order given.
#[test]
fn transform_keeps_the_order_of_the_options() {
    let process = bs_process(100.0, 0.02, 0.05, 0.3);
    let options = [
        option(Call, 100.0, 360),
        option(Put, 90.0, 30),
        option(Call, 100.0, -1),
        option(Put, 110.0, 360),
        option(Call, 95.0, 0),
        option(Call, 105.0, 30),
    ];
    let analytic = AnalyticEuropeanEngine::new(Arc::clone(&process));
    let engine = FftVanillaEngine::new(process);
    let results = engine.calculate_all(&options).unwrap();
    for (option, result) in options.iter().zip(results) {
        let expected = analytic.calculate(option).unwrap().npv();
        check(result.npv(), expected, 1e-4, &format!("{option:?}"));
    }
    assert_eq!(engine.calculate_all(&[]).unwrap().len(), 0);
}

/// Not in QuantLib's suite: C++ requires a constant volatility.
#[test]
fn transform_accepts_a_term_structure_of_volatility() {
    let curve = BlackVarianceCurve::new(
        today(),
        &[today() + 180, today() + 360],
        &[0.2, 0.3],
        dc(),
        true,
        BlackVolTimeExtrapolation::FlatVolatility,
    )
    .unwrap();
    let process = Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(100.0).into_arc(),
        flat(today(), 0.0, &dc()),
        flat(today(), 0.05, &dc()),
        Arc::new(curve),
    ));
    let option = option(Call, 100.0, 360);
    let expected = AnalyticEuropeanEngine::new(bs_process(100.0, 0.0, 0.05, 0.3))
        .calculate(&option)
        .unwrap();
    let value = FftVanillaEngine::new(Arc::clone(&process))
        .calculate(&option)
        .unwrap();
    check(value.npv(), expected.npv(), 1e-4, "term structure");

    let unknown = Arc::new((*process).clone().strike_independent(false));
    assert!(FftVanillaEngine::new(unknown).calculate(&option).is_err());
}

/// Not in QuantLib's suite.
#[test]
fn variance_gamma_expiry() {
    let engine = VarianceGammaEngine::new(vg_process([100.0, 0.02, 0.05, 0.2, 0.3, -0.1]));
    let npv = |days| engine.calculate(&option(Call, 90.0, days)).unwrap().npv();
    check(npv(-1), 0.0, 0.0, "expired");
    check(npv(0), 10.0, 0.0, "expiring today");
}

/// Not in QuantLib's suite: the probability of exercise, from a digital
/// option, is minus the slope of the call price in the strike.
#[test]
fn variance_gamma_digital() {
    let engine = VarianceGammaEngine::new(vg_process([100.0, 0.02, 0.05, 0.2, 0.3, -0.1]))
        .with_absolute_error(1e-10)
        .unwrap();
    let call = |k| engine.calculate(&option(Call, k, 180)).unwrap().npv();
    let digital =
        VanillaOption::european(CashOrNothingPayoff::new(Call, 105.0, 1.0), today() + 180);
    let expected = (call(104.99) - call(105.01)) / 0.02;
    let value = engine.calculate(&digital).unwrap().npv();
    check(value, expected, 1e-5, "digital");
}

/// Not in QuantLib's suite.
#[test]
fn bad_inputs() {
    let process = |sigma, nu, theta| {
        VarianceGammaProcess::new(
            SimpleQuote::new(100.0).into_arc(),
            flat(today(), 0.0, &dc()),
            flat(today(), 0.05, &dc()),
            sigma,
            nu,
            theta,
        )
    };
    assert!(process(0.0, 0.1, 0.0).is_err());
    assert!(process(0.2, 0.0, 0.0).is_err());
    assert!(process(Real::NAN, 0.1, 0.0).is_err());
    assert!(process(0.2, 0.1, Real::NAN).is_err());
    // infinite mean
    assert!(process(0.2, 1.0, 0.98).is_err());

    // finite mean, infinite moment of order 2.25
    let heavy = Arc::new(process(0.2, 1.0, 0.5).unwrap());
    let call = option(Call, 100.0, 360);
    assert!(
        VarianceGammaEngine::new(Arc::clone(&heavy))
            .calculate(&call)
            .is_ok()
    );
    assert!(FftVarianceGammaEngine::new(heavy).calculate(&call).is_err());

    let vg = Arc::new(process(0.2, 0.1, 0.0).unwrap());
    let analytic = VarianceGammaEngine::new(Arc::clone(&vg));
    assert!(analytic.clone().with_absolute_error(0.0).is_err());
    let fft = FftVarianceGammaEngine::new(vg);
    assert!(fft.clone().with_log_strike_spacing(0.0).is_err());
    let too_fine = fft.clone().with_log_strike_spacing(1e-9).unwrap();
    assert!(too_fine.calculate(&call).is_err());

    let american = VanillaOption::new(
        PlainVanillaPayoff::new(Call, 100.0),
        Exercise::american(today(), today() + 360, false).unwrap(),
    );
    assert!(analytic.calculate(&american).is_err());
    assert!(fft.calculate(&american).is_err());
    // C++'s transform prices a digital as a vanilla option
    let digital =
        VanillaOption::european(CashOrNothingPayoff::new(Call, 100.0, 1.0), today() + 360);
    assert!(fft.calculate(&digital).is_err());
    assert!(fft.calculate(&option(Call, 0.0, 360)).is_err());
}
