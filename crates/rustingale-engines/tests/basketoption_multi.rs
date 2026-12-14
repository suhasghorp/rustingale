//! Port of QuantLib `test-suite/basketoption.cpp`, increment 4: the
//! multi-asset analytic engines (Choi, Deng-Li-Zhou, single-factor
//! Black-Scholes-Merton) and the Gaussian-copula spread engine.
//!
//! Besides C++'s checks, values are checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    BjerksundStenslandSpreadEngine, ChoiBasketEngine, DengLiZhouBasketEngine,
    Fd2dBlackScholesVanillaEngine, FdndimBlackScholesVanillaEngine, GaussianCopulaSpreadEngine,
    KirkEngine, McAccuracy, McEuropeanBasketEngine, McTimeSteps, OperatorSplittingSpreadEngine,
    PearsonSpreadEngine, SingleFactorBsmBasketEngine, SplittingOrder, SumExponentialsRootSolver,
    SumExponentialsStrategy,
};
use rustingale_instruments::{BasketOption, BasketPayoff, OptionResults, PricingEngine};
use rustingale_math::Matrix;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{LowDiscrepancy, MersenneTwisterUniformRng, SobolRsg};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVolTermStructure, PiecewiseBlackVarianceSurface, SmileSection,
    SviSmileSection,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual365Fixed, year_fraction_to_date};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use OptionType::{Call, Put};

/// Agreement with QuantLib 1.44's values.
const QUANTLIB_TOLERANCE: Real = 1e-10;

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn date(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn flat_rate(reference: Date, rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, a365()).unwrap())
}

fn flat_vol(reference: Date, vol: Real) -> Arc<dyn BlackVolTermStructure> {
    Arc::new(BlackConstantVol::new(
        reference,
        Calendar::new(NullCalendar::new()),
        vol,
        a365(),
    ))
}

fn process(
    s: Real,
    q: &Arc<dyn YieldTermStructure>,
    r: &Arc<dyn YieldTermStructure>,
    vol: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(s).into_arc(),
        Arc::clone(q),
        Arc::clone(r),
        vol,
    ))
}

/// Processes on flat curves sharing the risk-free one.
fn processes(
    today: Date,
    spots: &[Real],
    vols: &[Real],
    q: &[Real],
    r_ts: &Arc<dyn YieldTermStructure>,
) -> Vec<Arc<GeneralizedBlackScholesProcess>> {
    spots
        .iter()
        .zip(vols)
        .zip(q)
        .map(|((&s, &v), &q)| process(s, &flat_rate(today, q), r_ts, flat_vol(today, v)))
        .collect()
}

fn results(
    engine: &impl PricingEngine<BasketOption, Results = OptionResults>,
    option: &BasketOption,
) -> OptionResults {
    engine.calculate(option).unwrap()
}

fn value(
    engine: &impl PricingEngine<BasketOption, Results = OptionResults>,
    option: &BasketOption,
) -> Real {
    results(engine, option).value
}

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}, tolerance {tolerance:e}"
    );
}

/// `|a - b| <= tolerance * max(|b|, 1)`.
fn assert_rel(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    assert_close(
        what,
        calculated,
        expected,
        tolerance * expected.abs().max(1.0),
    );
}

fn matrix(rows: &[&[Real]]) -> Matrix {
    let n = rows.len();
    let mut m = Matrix::zeros(n, n);
    for (i, row) in rows.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            m[(i, j)] = x;
        }
    }
    m
}

/// The sample standard deviation (C++ `IncrementalStatistics`).
fn standard_deviation(x: &[Real]) -> Real {
    let n = x.len() as Real;
    let mean = x.iter().sum::<Real>() / n;
    (x.iter().map(|v| (v - mean).powi(2)).sum::<Real>() / (n - 1.0)).sqrt()
}

/// C++ `testSingleFactorBsmBasketEngine`: against a one-factor Sobol
/// simulation, within a tenth of its error estimate, and QuantLib's values
/// and boundary roots `d`. Spots and volatilities may be negative.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "C++'s seven cases with their simulation"
)]
fn test_single_factor_bsm_basket_engine() {
    // spots, volatilities, dividend yields, rate, weights, type, QuantLib's
    // value and d
    type Case = (
        &'static [Real],
        &'static [Real],
        &'static [Real],
        Real,
        &'static [Real],
        OptionType,
        Real,
        Option<Real>,
    );
    const CASES: [Case; 7] = [
        (
            &[200.0, 50.0, -125.0],
            &[0.4, 0.3, -0.5],
            &[0.03, 0.075, 0.04],
            0.05,
            &[0.5, 0.25, 1.0],
            Call,
            47.158287770243305,
            Some(0.087370032950079543),
        ),
        (
            &[200.0, 50.0, -125.0],
            &[0.4, 0.3, -0.5],
            &[0.03, 0.075, 0.04],
            0.05,
            &[0.5, 0.25, 1.0],
            Put,
            46.510606600677029,
            Some(0.087370032950079543),
        ),
        (
            &[100.0, 50.0],
            &[0.4, -0.3],
            &[0.03, 0.075],
            0.025,
            &[1.0, -2.0],
            Put,
            27.682283498494563,
            Some(0.017520306522402208),
        ),
        (
            &[100.0, 50.0],
            &[0.4, -0.3],
            &[0.03, 0.075],
            0.025,
            &[1.0, -2.0],
            Call,
            33.938049567026873,
            Some(0.017520306522402208),
        ),
        (
            &[100.0],
            &[0.4],
            &[0.03],
            0.045,
            &[1.0],
            Call,
            19.400095084783377,
            Some(-0.19929348668638586),
        ),
        (
            &[100.0, 50.0, 100.0, 150.0],
            &[0.4, 0.0, 0.2, 0.1],
            &[0.03, 0.05, 0.02, 0.0],
            0.045,
            &[1.0, 2.0, 1.0, 1.0],
            Call,
            42.120227563410459,
            Some(-7.5176512468124942e-05),
        ),
        (
            &[100.0, 50.0],
            &[0.0, 0.0],
            &[0.03, 0.05],
            0.055,
            &[1.0, 1.95],
            Call,
            4.2052096033921291,
            None,
        ),
    ];
    let today = date(3, Month::July, 2024);
    let maturity = today + months(18);
    let sqrt_dt = a365().year_fraction(today, maturity).sqrt();
    for (u, vols, q, r, weights, option_type, quantlib, quantlib_d) in CASES {
        let r_ts = flat_rate(today, r);
        let ps = processes(today, u, vols, q, &r_ts);
        let strike: Real = weights.iter().zip(u).map(|(w, s)| w * s).sum();
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let option = BasketOption::new(
            BasketPayoff::average(payoff, weights.to_vec()),
            Exercise::european(maturity),
        );
        let calculated = results(&SingleFactorBsmBasketEngine::new(ps.clone()), &option);
        let case = format!("{option_type:?} on {u:?}");

        let df = r_ts.discount(maturity, false).unwrap();
        let f: Vec<Real> = (0..ps.len())
            .map(|i| {
                weights[i] * u[i] * ps[i].dividend_yield().discount(maturity, false).unwrap() / df
                    * (-0.5
                        * ps[i]
                            .black_volatility()
                            .black_variance(maturity, 0.0, false)
                            .unwrap())
                    .exp()
            })
            .collect();
        let mut rsg = SobolRsg::default_for_dim(1).unwrap();
        let inverse = InverseCumulativeNormal::standard();
        let samples: Vec<Real> = (0..10_000)
            .map(|_| {
                let z = sqrt_dt * inverse.value(rsg.next_sequence().value[0]);
                let s: Real = f.iter().zip(vols).map(|(f, v)| f * (v * z).exp()).sum();
                df * payoff.value(s)
            })
            .collect();
        let n = samples.len() as Real;
        let expected = samples.iter().sum::<Real>() / n;
        let error_estimate = standard_deviation(&samples) / n.sqrt();
        assert_close(
            &case,
            calculated.value,
            expected,
            (0.1 * error_estimate).max(1e-10),
        );

        assert_rel(
            &format!("{case} vs QuantLib"),
            calculated.value,
            quantlib,
            QUANTLIB_TOLERANCE,
        );
        let d = calculated.additional_result("d");
        match quantlib_d {
            Some(q) => assert_rel(
                &format!("{case} d vs QuantLib"),
                d.unwrap(),
                q,
                QUANTLIB_TOLERANCE,
            ),
            None => assert!(d.is_err(), "{case}: no d at zero volatility"),
        }
    }
}

/// C++ `testRootOfSumExponentials`: the four solvers agree with an accurate
/// Brent root on 10,000 random equations, within 15 evaluations each on
/// average; and the two errors.
#[test]
fn test_root_of_sum_exponentials() {
    let err = |a: Vec<Real>, sig: Vec<Real>| {
        SumExponentialsRootSolver::new(a, sig, 0.0)
            .unwrap()
            .root(1e6 * Real::EPSILON, SumExponentialsStrategy::Brent)
            .unwrap_err()
            .to_string()
    };
    assert!(
        err(vec![2.0, 3.0, 4.0], vec![0.2, 0.4, -0.1]).contains("a*sig should not be negative")
    );
    assert!(
        err(vec![2.0, -3.0, 4.0], vec![0.2, -0.4, -0.1]).contains("a*sig should not be negative")
    );
    assert!(err(vec![2.0, 3.0, 4.0], vec![0.2, 0.4, 0.1]).contains("non-positive strikes"));
    assert!(SumExponentialsRootSolver::new(vec![1.0], vec![], 1.0).is_err());

    // Rust-only: the function, its derivatives and their evaluation counts
    let solver = SumExponentialsRootSolver::new(vec![1.0, 2.0], vec![0.3, 0.5], 4.0).unwrap();
    let (e1, e2) = (0.15_f64.exp(), 0.25_f64.exp());
    assert_close("f", solver.value(0.5), e1 + 2.0 * e2 - 4.0, 1e-15);
    assert_close("f'", solver.derivative(0.5), 0.3 * e1 + e2, 1e-15);
    assert_close(
        "f''",
        solver.second_derivative(0.5),
        0.09 * e1 + 0.5 * e2,
        1e-15,
    );
    solver.value(0.0);
    assert_eq!(
        (
            solver.function_count(),
            solver.derivative_count(),
            solver.second_derivative_count()
        ),
        (2, 1, 1)
    );

    let mut mt = MersenneTwisterUniformRng::new(42);
    for strategy in [
        SumExponentialsStrategy::Brent,
        SumExponentialsStrategy::Newton,
        SumExponentialsStrategy::Ridder,
        SumExponentialsStrategy::Halley,
    ] {
        let n = 10_000;
        let tol = 1e8 * Real::EPSILON;
        let acc = 1e-4 * tol;
        let mut count = 0;
        let mut diffs = Vec::with_capacity(n);
        for _ in 0..n {
            let m = (mt.next_int32() % 10) as usize + 1;
            let offset = if mt.next_real() < 0.3 { -1.0 } else { 0.0 };
            let mut a = vec![0.0; m];
            let mut sig = vec![0.0; m];
            for j in 0..m {
                a[j] = mt.next_real() + offset;
                sig[j] = 1.0_f64.copysign(a[j]) * mt.next_real();
            }
            let at = |x: Real| {
                SumExponentialsRootSolver::new(a.clone(), sig.clone(), 0.0)
                    .unwrap()
                    .value(x)
            };
            let (k_min, k_max) = (at(-10.0), at(10.0));
            let k = (k_max - k_min) * mt.next_real() + k_min;
            let x_value = SumExponentialsRootSolver::new(a.clone(), sig.clone(), k)
                .unwrap()
                .root(acc, SumExponentialsStrategy::Brent)
                .unwrap();
            let solver = SumExponentialsRootSolver::new(a, sig, k).unwrap();
            let x_root = solver.root(tol, strategy).unwrap();
            diffs.push(x_value - x_root);
            count += solver.function_count()
                + solver.derivative_count()
                + solver.second_derivative_count();
        }
        assert!(count <= 15 * n, "{strategy:?}: {count} evaluations");
        let stdev = standard_deviation(&diffs);
        assert!(stdev <= 10.0 * tol, "{strategy:?}: stdev {stdev}");
    }
}

/// C++ `testDengLiZhouVsPDE`: a put on a four-asset basket with one long
/// asset, within 0.05 of the n-dimensional PDE.
#[test]
fn test_deng_li_zhou_vs_pde() {
    let today = date(25, Month::March, 2024);
    let r_ts = flat_rate(today, 0.05);
    let ps = processes(
        today,
        &[50.0, 11.0, 55.0, 200.0],
        &[0.2, 0.6, 0.4, 0.3],
        &[0.075, 0.05, 0.08, 0.04],
        &r_ts,
    );
    let mut rho = Matrix::zeros(4, 4);
    for i in 0..4 {
        for j in i..4 {
            let x = (-0.5 * (i as Real - j as Real).abs()
                - if i == j { 0.0 } else { 0.02 * (i + j) as Real })
            .exp();
            rho[(i, j)] = x;
            rho[(j, i)] = x;
        }
    }
    let option = BasketOption::new(
        BasketPayoff::average(
            PlainVanillaPayoff::new(Put, 5.0),
            vec![-1.0, -5.0, -2.0, 1.0],
        ),
        Exercise::european(today + months(6)),
    );
    let calculated = value(
        &DengLiZhouBasketEngine::new(ps.clone(), rho.clone()).unwrap(),
        &option,
    );
    let expected = value(
        &FdndimBlackScholesVanillaEngine::new(ps, rho, 20)
            .unwrap()
            .with_t_grid(10),
        &option,
    );
    assert_close("Deng-Li-Zhou vs PDE", calculated, expected, 0.05);
    assert_rel(
        "Deng-Li-Zhou vs QuantLib",
        calculated,
        27.606789961125862,
        QUANTLIB_TOLERANCE,
    );
    assert_rel(
        "PDE vs QuantLib",
        expected,
        27.575494409027726,
        QUANTLIB_TOLERANCE,
    );
}

/// C++ `testDengLiZhouWithNegativeStrike`, and the put (Rust-only) on the
/// same basket.
#[test]
fn test_deng_li_zhou_with_negative_strike() {
    let today = date(27, Month::May, 2024);
    let r_ts = flat_rate(today, 0.03);
    let ps = processes(
        today,
        &[220.0, 105.0, 45.0, 1e-12],
        &[0.4, 0.25, 0.3, 0.25],
        &[0.04, 0.075, 0.05, 0.1],
        &r_ts,
    );
    let rho = matrix(&[
        &[1.0, 0.8, -0.2, 0.0],
        &[0.8, 1.0, 0.3, 0.3],
        &[-0.2, 0.3, 1.0, 0.0],
        &[0.0, 0.3, 0.0, 1.0],
    ]);
    let engine = DengLiZhouBasketEngine::new(ps, rho).unwrap();
    for (option_type, quantlib) in [(Call, 3.3441183557464456), (Put, 8.0186421833928421)] {
        let option = BasketOption::new(
            BasketPayoff::average(
                PlainVanillaPayoff::new(option_type, -2.0),
                vec![0.5, -2.0, 2.0, -0.75],
            ),
            Exercise::european(today + months(6)),
        );
        let calculated = value(&engine, &option);
        if option_type == Call {
            assert_close("call", calculated, 3.34412, 1e-5);
        }
        assert_rel(
            &format!("{option_type:?} vs QuantLib"),
            calculated,
            quantlib,
            QUANTLIB_TOLERANCE,
        );
    }
}

/// A spread on three assets with a zero strike (Rust-only), against
/// QuantLib: no riskless asset is added for it.
#[test]
fn test_deng_li_zhou_with_zero_strike() {
    let today = date(27, Month::May, 2024);
    let r_ts = flat_rate(today, 0.05);
    let ps = processes(
        today,
        &[100.0, 95.0, 20.0],
        &[0.2, 0.3, 0.25],
        &[0.02, 0.01, 0.03],
        &r_ts,
    );
    let rho = matrix(&[&[1.0, 0.6, 0.2], &[0.6, 1.0, -0.1], &[0.2, -0.1, 1.0]]);
    let engine = DengLiZhouBasketEngine::new(ps, rho).unwrap();
    for (option_type, quantlib) in [(Call, 3.8318081638505781), (Put, 9.2071677651130095)] {
        let option = BasketOption::new(
            BasketPayoff::average(
                PlainVanillaPayoff::new(option_type, 0.0),
                vec![1.0, -1.0, -0.5],
            ),
            Exercise::european(today + months(6)),
        );
        assert_rel(
            &format!("{option_type:?} vs QuantLib"),
            value(&engine, &option),
            quantlib,
            QUANTLIB_TOLERANCE,
        );
    }
}

/// C++ `testGoldenChoiBasketEngineExample`: PyFENG's values for a put and a
/// call on a four-asset basket, and the forward deltas against bumped
/// spots; also without the forward deltas and without the control
/// variate, against QuantLib.
#[test]
fn test_golden_choi_basket_engine_example() {
    // QuantLib's values: plain, with forward deltas, with the control
    // variate; then the forward deltas
    const QUANTLIB: [([Real; 3], [Real; 4]); 2] = [
        (
            [15.920082615408592, 15.920082615408592, 15.920082615407573],
            [
                -0.29999929380802848,
                1.0363541682059672,
                0.37402891255760623,
                -1.6547201724831067,
            ],
        ),
        (
            [22.361224527823001, 22.361224527823001, 22.361224527819125],
            [
                0.62793484433058655,
                -0.81951410807126301,
                -0.55390522558100874,
                2.0570163800713535,
            ],
        ),
    ];
    let today = date(26, Month::September, 2024);
    let r_ts = flat_rate(today, 0.05);
    let maturity = today + months(18);
    let spots = [100.0, 50.0, 75.0, 25.0];
    let q = [0.075, 0.035, 0.08, 0.02];
    let vols = [0.45, 0.4, 0.35, 0.2];
    let rho = matrix(&[
        &[1.0, 0.2, 0.3, 0.0],
        &[0.2, 1.0, -0.3, 0.1],
        &[0.3, -0.3, 1.0, 0.7],
        &[0.0, 0.1, 0.7, 1.0],
    ]);
    let engine = |spots: &[Real]| {
        ChoiBasketEngine::new(processes(today, spots, &vols, &q, &r_ts), rho.clone())
            .unwrap()
            .with_lambda(7.0)
            .unwrap()
            .with_max_integration_steps(10_000)
    };
    let expected = [15.92008513388834, 22.36122704630282];
    for ((option_type, expected), (quantlib, quantlib_deltas)) in
        [Put, Call].into_iter().zip(expected).zip(QUANTLIB)
    {
        let option = BasketOption::new(
            BasketPayoff::average(
                PlainVanillaPayoff::new(option_type, 20.0),
                vec![1.0, -2.0, -1.0, 4.0],
            ),
            Exercise::european(maturity),
        );
        let plain = value(&engine(&spots), &option);
        let with_delta = results(&engine(&spots).with_forward_delta(), &option);
        let calculated = results(&engine(&spots).with_control_variate(), &option);
        assert_close(
            &format!("{option_type:?}"),
            calculated.value,
            expected,
            1e-5,
        );
        for (x, q) in [plain, with_delta.value, calculated.value]
            .into_iter()
            .zip(quantlib)
        {
            // as close as the quadrature allows: the direction of the
            // first factor, flipped for assets against the basket, moves
            // the value by about 1e-11
            assert_rel(&format!("{option_type:?} vs QuantLib"), x, q, 1e-12);
        }

        for k in 0..4 {
            let bumped = |factor: Real| {
                let mut s = spots;
                s[k] *= factor;
                value(&engine(&s).with_control_variate(), &option)
            };
            let (up, down) = (bumped(1.001), bumped(0.999));
            let delta_spot = (up - down) / (0.002 * spots[k]);
            let r = r_ts.discount(maturity, false).unwrap();
            let delta_fwd =
                delta_spot / flat_rate(today, q[k]).discount(maturity, false).unwrap() * r;
            let name = format!("forwardDelta {k}");
            let calculated_delta = calculated.additional_result(&name).unwrap();
            assert_close(
                &format!("{option_type:?} {name}"),
                calculated_delta,
                delta_fwd,
                5e-5,
            );
            assert_rel(
                &format!("{option_type:?} {name} vs QuantLib"),
                calculated_delta,
                quantlib_deltas[k],
                QUANTLIB_TOLERANCE,
            );
            assert_eq!(
                with_delta.additional_result(&name).unwrap(),
                calculated_delta
            );
        }
    }
}

/// A benchmark set of C++ `testSpreadAndBasketBenchmarks`; a correlation
/// of one entry is the flat correlation.
struct Benchmark {
    underlyings: Vec<Real>,
    volatilities: Vec<Real>,
    q: Vec<Real>,
    r: Real,
    rhos: Vec<Vec<Vec<Real>>>,
    weights: Vec<Real>,
    maturities: Vec<Real>,
    strikes: Vec<Real>,
    option_type: OptionType,
    reference: Vec<Real>,
}

fn flat(rho: &[Real]) -> Vec<Vec<Vec<Real>>> {
    rho.iter().map(|&r| vec![vec![r]]).collect()
}

#[allow(clippy::too_many_lines)]
fn benchmarks() -> Vec<Benchmark> {
    let b = |underlyings: &[Real],
             volatilities: &[Real],
             q: &[Real],
             r: Real,
             rhos: Vec<Vec<Vec<Real>>>,
             weights: &[Real],
             maturities: &[Real],
             strikes: &[Real],
             option_type: OptionType,
             reference: &[Real]| Benchmark {
        underlyings: underlyings.to_vec(),
        volatilities: volatilities.to_vec(),
        q: q.to_vec(),
        r,
        rhos,
        weights: weights.to_vec(),
        maturities: maturities.to_vec(),
        strikes: strikes.to_vec(),
        option_type,
        reference: reference.to_vec(),
    };
    let tenths: Vec<Real> = (1..=10).map(|i| 0.4 * Real::from(i)).collect();
    let milevsky = vec![
        vec![1.00, 0.35, 0.10, 0.27, 0.04, 0.17, 0.71],
        vec![0.35, 1.00, 0.39, 0.27, 0.50, -0.08, 0.15],
        vec![0.10, 0.39, 1.00, 0.53, 0.70, -0.23, 0.09],
        vec![0.27, 0.27, 0.53, 1.00, 0.46, -0.22, 0.32],
        vec![0.04, 0.50, 0.70, 0.46, 1.00, -0.29, 0.13],
        vec![0.17, -0.08, -0.23, -0.22, -0.29, 1.00, -0.03],
        vec![0.71, 0.15, 0.09, 0.32, 0.13, -0.03, 1.00],
    ];
    let deng = vec![
        vec![1.0, 0.2, 0.8],
        vec![0.2, 1.0, 0.4],
        vec![0.8, 0.4, 1.0],
    ];
    let mut eleven_weights = vec![-1.0; 11];
    eleven_weights[0] = 11.0;
    vec![
        // Dempster and Hong [2002], Hurd and Zhou [2010]
        b(
            &[100.0, 96.0],
            &[0.2, 0.1],
            &[0.05, 0.05],
            0.1,
            flat(&[0.5]),
            &[1.0, -1.0],
            &[1.0],
            &tenths,
            Put,
            &[
                4.86947800209290982,
                5.03394599708595702,
                5.20170697959426764,
                5.37275466121791023,
                5.54708103391874285,
                5.72467640414054557,
                5.90552942907314105,
                6.08962715491644957,
                6.27695505699956779,
                6.46749708160964865,
            ],
        ),
        b(
            &[100.0, 96.0],
            &[0.2, 0.1],
            &[0.05, 0.05],
            0.1,
            flat(&[0.5]),
            &[1.0, -1.0],
            &[1.0],
            &tenths,
            Call,
            &[
                8.312460732881519,
                8.114993760660171,
                7.920819775954081,
                7.729932490363331,
                7.542323895849758,
                7.35798429885716,
                7.176902356575362,
                6.999065115204262,
                6.824458050072985,
                6.653065107468672,
            ],
        ),
        // Choi [2018]
        b(
            &[200.0, 100.0],
            &[0.15, 0.3],
            &[0.0, 0.0],
            0.0,
            flat(&[-0.9, -0.7, -0.5, -0.3, -0.1, 0.1, 0.3, 0.5, 0.7, 0.9]),
            &[1.0, -1.0],
            &[1.0],
            &[100.0],
            Call,
            &[
                23.1398673777858619,
                21.9077989170003313,
                20.5982705317786383,
                19.1954201364940467,
                17.6770248596142956,
                16.0102190445729207,
                14.1425869461427691,
                11.9804918293938165,
                9.32094392217566181,
                5.47927202785675949,
            ],
        ),
        // Chi-Fai Lo [2016]
        b(
            &[110.0, 90.0],
            &[0.3, 0.2],
            &[0.0, 0.0],
            0.05,
            flat(&[0.6]),
            &[1.0, -1.0],
            &[1.0, 2.0, 3.0, 4.0, 5.0],
            &[10.0, 20.0, 60.0],
            Call,
            &[
                16.1049476565509657,
                10.9766115516406035,
                1.83123363415313212,
                20.2228932552954817,
                15.6927477228442918,
                5.41564349607575757,
                23.4547216033491992,
                19.3375645886881351,
                8.93714184429789604,
                26.1938805393685357,
                22.4110876517984252,
                12.2205433053952373,
                28.6052191202546133,
                25.1093443516670014,
                15.2670988551783733,
            ],
        ),
        b(
            &[110.0, 90.0],
            &[0.3, 0.2],
            &[0.03, 0.02],
            0.05,
            flat(&[0.9, 0.7, 0.5, 0.3, 0.1, -0.1, -0.3, -0.5, -0.7, -0.9]),
            &[1.0, -1.0],
            &[1.0],
            &[20.0],
            Put,
            &[
                7.40655995328727013,
                9.57965665828979596,
                11.3257533225283407,
                12.8253504634935833,
                14.1588257209597579,
                15.3703653131104065,
                16.4873731315140475,
                17.5282444792535337,
                18.5060419239761167,
                19.4304406116564437,
            ],
        ),
        // Krekel et al [2004], Caldana et al. [2016]
        b(
            &[100.0; 4],
            &[0.4; 4],
            &[0.0; 4],
            0.0,
            flat(&[0.5]),
            &[0.25; 4],
            &[5.0],
            &[
                50.0, 60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0, 150.0,
            ],
            Call,
            &[
                54.3101760503818554,
                47.4811264983728805,
                41.5225192321721579,
                36.3517843455707421,
                31.8768031971830865,
                28.0073695445039341,
                24.6605295130931736,
                21.7625788671709337,
                19.2493294434234272,
                17.0655419939919533,
                15.1640102889333352,
            ],
        ),
        b(
            &[100.0; 4],
            &[0.4; 4],
            &[0.0; 4],
            0.0,
            flat(&[-0.1, 0.1, 0.3, 0.5, 0.8, 0.95]),
            &[0.25; 4],
            &[5.0],
            &[100.0],
            Call,
            &[
                17.756916333753729,
                21.6920964834602223,
                25.029299237118412,
                28.0073695445038631,
                32.0412264523680363,
                33.9186874338078042,
            ],
        ),
        b(
            &[100.0; 4],
            &[0.05, 0.05, 0.05, 1.0],
            &[0.0; 4],
            0.0,
            flat(&[0.5]),
            &[0.25; 4],
            &[5.0],
            &[100.0],
            Call,
            &[19.4590949762084549],
        ),
        b(
            &[100.0; 4],
            &[0.4, 0.4, 0.4, 1.0],
            &[0.0; 4],
            0.0,
            flat(&[0.5]),
            &[0.25; 4],
            &[5.0],
            &[100.0],
            Call,
            &[36.048540687480191],
        ),
        b(
            &[100.0; 4],
            &[0.8, 0.8, 0.8, 1.0],
            &[0.0; 4],
            0.0,
            flat(&[0.5]),
            &[0.25; 4],
            &[5.0],
            &[100.0],
            Put,
            &[56.7772198387342684],
        ),
        // Milevsky and Posner [1998], Zhou and Wang [2008]
        b(
            &[100.0; 7],
            &[0.1155, 0.2068, 0.1453, 0.1799, 0.1559, 0.1462, 0.1568],
            &[0.0169, 0.0239, 0.0136, 0.0192, 0.0081, 0.0362, 0.0166],
            0.063,
            vec![milevsky],
            &[0.10, 0.15, 0.15, 0.05, 0.20, 0.10, 0.25],
            &[0.5, 1.0, 2.0, 3.0],
            &[80.0, 100.0, 120.0],
            Call,
            &[
                21.6065524428379092,
                3.88986167789384707,
                0.0238386363683683114,
                23.1411626921050093,
                6.2216810431377656,
                0.353558402011174056,
                26.0424328294544232,
                10.2156011934593263,
                2.05700439027528237,
                28.6992602369071967,
                13.7425580125613358,
                4.45783894060629216,
            ],
        ),
        // Deng, Li and Zhou [2008]
        b(
            &[150.0, 60.0, 50.0],
            &[0.3; 3],
            &[0.0; 3],
            0.05,
            vec![deng.clone()],
            &[1.0, -1.0, -1.0],
            &[0.25],
            &[30.0, 35.0, 40.0, 45.0, 50.0],
            Call,
            &[
                13.5670355467464869,
                10.3469714924350296,
                7.65022045034505815,
                5.48080150445291903,
                3.80525160380840344,
            ],
        ),
        b(
            &[150.0, 60.0, 50.0],
            &[0.6; 3],
            &[0.0; 3],
            0.05,
            vec![deng],
            &[1.0, -1.0, -1.0],
            &[0.25],
            &[30.0, 35.0, 40.0, 45.0, 50.0],
            Call,
            &[
                20.187167856927644,
                17.4567855185085179,
                15.0073026904179034,
                12.8307539528848373,
                10.9140154840369128,
            ],
        ),
        b(
            &[10.0; 11],
            &[0.3; 11],
            &[0.0; 11],
            0.05,
            flat(&[0.4]),
            &eleven_weights,
            &[0.25],
            &[0.0, 5.0, 10.0, 15.0, 20.0],
            Call,
            &[
                11.5795246248372834,
                8.11486124233140238,
                5.36890684802773066,
                3.35146299782513601,
                1.97711593318812251,
            ],
        ),
        // new
        b(
            &[80.0, 120.0, 100.0, 100.0],
            &[0.3, 0.4, 0.2, 0.35],
            &[0.01, 0.03, 0.07, 0.04],
            0.03,
            vec![vec![
                vec![1.0, 0.5, 0.35, 0.35],
                vec![0.5, 1.0, 0.5, 0.6],
                vec![0.35, 0.5, 1.0, -0.1],
                vec![0.35, 0.6, -0.1, 1.0],
            ]],
            &[2.0, 1.0, -1.0, -1.5],
            &[1.5],
            &[
                -10.0, -5.0, 5.0, 10.0, 15.0, 20.0, 25.0, 30.0, 35.0, 40.0, 45.0,
            ],
            Put,
            &[
                8.261706095014931,
                9.48942603546257,
                12.36147376566713,
                14.01364513745725,
                15.81293112893055,
                17.75999586876829,
                19.85432452565376,
                22.09433488973327,
                24.47750315548787,
                27.00049629189819,
                29.65930486322155,
            ],
        ),
    ]
}

/// The engines of `test_spread_and_basket_benchmarks`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BenchmarkEngine {
    Choi,
    ChoiControlVariate,
    DengLiZhou,
    Pearson,
    Kirk,
    BjerksundStensland,
    OperatorSplittingFirst,
    OperatorSplittingSecond,
    QuasiMonteCarlo,
}

impl BenchmarkEngine {
    const fn is_spread(self) -> bool {
        matches!(
            self,
            Self::Pearson
                | Self::Kirk
                | Self::BjerksundStensland
                | Self::OperatorSplittingFirst
                | Self::OperatorSplittingSecond
        )
    }

    fn engine(
        self,
        p: &[Arc<GeneralizedBlackScholesProcess>],
        rho: &Matrix,
    ) -> Box<dyn PricingEngine<BasketOption, Results = OptionResults>> {
        let pair = || (Arc::clone(&p[0]), Arc::clone(&p[1]), rho[(0, 1)]);
        let choi = || {
            ChoiBasketEngine::new(p.to_vec(), rho.clone())
                .unwrap()
                .with_lambda(20.0)
                .unwrap()
                .with_max_integration_steps(2 << 12)
        };
        match self {
            Self::Choi => Box::new(choi()),
            Self::ChoiControlVariate => Box::new(choi().with_control_variate()),
            Self::DengLiZhou => {
                Box::new(DengLiZhouBasketEngine::new(p.to_vec(), rho.clone()).unwrap())
            }
            Self::Pearson => {
                let (a, b, r) = pair();
                Box::new(PearsonSpreadEngine::new(a, b, r))
            }
            Self::Kirk => {
                let (a, b, r) = pair();
                Box::new(KirkEngine::new(a, b, r))
            }
            Self::BjerksundStensland => {
                let (a, b, r) = pair();
                Box::new(BjerksundStenslandSpreadEngine::new(a, b, r))
            }
            Self::OperatorSplittingFirst => {
                let (a, b, r) = pair();
                Box::new(OperatorSplittingSpreadEngine::new(
                    a,
                    b,
                    r,
                    SplittingOrder::First,
                ))
            }
            Self::OperatorSplittingSecond => {
                let (a, b, r) = pair();
                Box::new(OperatorSplittingSpreadEngine::new(
                    a,
                    b,
                    r,
                    SplittingOrder::Second,
                ))
            }
            Self::QuasiMonteCarlo => Box::new(
                McEuropeanBasketEngine::<LowDiscrepancy>::new(
                    p.to_vec(),
                    rho,
                    McTimeSteps::Total(1),
                    McAccuracy::Samples(4096 - 1),
                )
                .unwrap()
                .with_seed(12345),
            ),
        }
    }
}

/// C++ `testSpreadAndBasketBenchmarks`: each engine's root mean square
/// error against the literature's values, at most five times C++'s; and
/// every price against QuantLib's.
///
/// C++'s quasi-Monte Carlo engine draws Sobol Brownian-bridge paths
/// (`SobolBrownianBridgeRsg`, Joe-Kuo D7 directions), which the port's
/// basket engine cannot take; it uses the plain Sobol `LowDiscrepancy`
/// generator instead, against QuantLib's prices with that generator, and
/// keeps C++'s error bound.
///
/// Where the assets are equal and equally correlated, the covariance has a
/// repeated eigenvalue. Any basis of its eigenspace is then as good as
/// another, and the one found depends on the last bits of the arithmetic.
/// The Choi engine's Gauss-Hermite grid and the Monte Carlo engine's
/// correlated draws (`pseudo_sqrt` without the back-rotation) follow that
/// basis, so those prices agree with QuantLib's to 1e-6 and 5e-3 relative
/// (Choi with eleven assets; Sobol Monte Carlo with four and eleven). In
/// QuantLib itself, changing one correlation by 1e-15 moves the
/// eleven-asset Choi price by 7e-5.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s engine and benchmark loops")]
fn test_spread_and_basket_benchmarks() {
    let today = date(26, Month::September, 2024);
    let engines: [(BenchmarkEngine, Real, &[Real]); 9] = [
        (BenchmarkEngine::Choi, 0.000182177, &CHOI_QUANTLIB),
        (
            BenchmarkEngine::ChoiControlVariate,
            0.000228738,
            &CHOI_CV_QUANTLIB,
        ),
        (
            BenchmarkEngine::DengLiZhou,
            0.0629703,
            &DENG_LI_ZHOU_QUANTLIB,
        ),
        (BenchmarkEngine::Pearson, 0.0005, &PEARSON_QUANTLIB),
        (BenchmarkEngine::Kirk, 0.030673, &KIRK_QUANTLIB),
        (BenchmarkEngine::QuasiMonteCarlo, 0.28862, &QMC_QUANTLIB),
        (
            BenchmarkEngine::BjerksundStensland,
            0.0222423,
            &BJERKSUND_STENSLAND_QUANTLIB,
        ),
        (
            BenchmarkEngine::OperatorSplittingFirst,
            0.00406318,
            &OS_FIRST_QUANTLIB,
        ),
        (
            BenchmarkEngine::OperatorSplittingSecond,
            0.000317259,
            &OS_SECOND_QUANTLIB,
        ),
    ];
    let benchmarks = benchmarks();
    for (kind, expected_rmse, quantlib) in engines {
        let mut diffs = Vec::new();
        let mut quantlib = quantlib.iter();
        for b in &benchmarks {
            let n = b.underlyings.len();
            if kind.is_spread() && b.weights != [1.0, -1.0] {
                continue;
            }
            if kind == BenchmarkEngine::DengLiZhou
                && !(b.weights.iter().any(|&w| w < 0.0) && b.weights.iter().any(|&w| w > 0.0))
            {
                continue;
            }
            let r_ts = flat_rate(today, b.r);
            let ps = processes(
                today,
                &b.underlyings,
                &b.volatilities[..n],
                &b.q[..n],
                &r_ts,
            );
            // equal assets with a flat correlation: see the doc comment
            let degenerate = n > 2
                && b.rhos[0].len() == 1
                && b.volatilities[..n]
                    .iter()
                    .all(|v| v.total_cmp(&b.volatilities[0]).is_eq());
            let tolerance = match kind {
                BenchmarkEngine::Choi | BenchmarkEngine::ChoiControlVariate if degenerate => 1e-5,
                BenchmarkEngine::QuasiMonteCarlo if degenerate => 5e-3,
                _ => QUANTLIB_TOLERANCE,
            };
            let mut calculated = Vec::new();
            for cor in &b.rhos {
                let mut rho = Matrix::identity(n);
                for i in 0..n {
                    for j in 0..n {
                        rho[(i, j)] = if cor.len() == n {
                            cor[i][j]
                        } else if i == j {
                            1.0
                        } else {
                            cor[0][0]
                        };
                    }
                }
                for &t in &b.maturities {
                    let maturity = year_fraction_to_date(&a365(), today, t);
                    let engine = kind.engine(&ps, &rho);
                    for &k in &b.strikes {
                        let payoff = PlainVanillaPayoff::new(b.option_type, k);
                        let basket = if kind.is_spread() {
                            BasketPayoff::spread(payoff)
                        } else {
                            BasketPayoff::average(payoff, b.weights.clone())
                        };
                        let option = BasketOption::new(basket, Exercise::european(maturity));
                        let price = engine.calculate(&option).unwrap().value;
                        let q = *quantlib.next().unwrap();
                        assert_rel(
                            &format!("{kind:?} K={k} t={t} vs QuantLib"),
                            price,
                            q,
                            tolerance,
                        );
                        calculated.push(price);
                    }
                }
            }
            diffs.extend(calculated.iter().zip(&b.reference).map(|(c, r)| r - c));
        }
        assert!(quantlib.next().is_none(), "{kind:?}: prices left over");
        let rmse = (diffs.iter().map(|d| d * d).sum::<Real>() / diffs.len() as Real).sqrt();
        assert!(
            rmse / expected_rmse <= 5.0,
            "{kind:?}: RMSE {rmse}, expected {expected_rmse}"
        );
    }
}

fn copula_processes(
    today: Date,
    r_ts: &Arc<dyn YieldTermStructure>,
    smiles: [(Real, Arc<SviSmileSection>); 2],
    maturity: Date,
) -> [Arc<GeneralizedBlackScholesProcess>; 2] {
    smiles.map(|(spot, smile)| {
        let smile: Arc<dyn SmileSection> = smile;
        let vol: Arc<dyn BlackVolTermStructure> = Arc::new(
            PiecewiseBlackVarianceSurface::new(today, &[maturity], vec![smile], a365()).unwrap(),
        );
        process(spot, r_ts, r_ts, vol)
    })
}

fn spread(option_type: OptionType, strike: Real, maturity: Date) -> BasketOption {
    BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(option_type, strike)),
        Exercise::european(maturity),
    )
}

/// C++ `testGaussianCopulaSpreadEngineFlatVol`: put-call parity, and the
/// exchange option against Bjerksund-Stensland (Margrabe).
#[test]
fn test_gaussian_copula_spread_engine_flat_vol() {
    let today = date(1, Month::March, 2025);
    let maturity = today + months(12);
    let r_ts = flat_rate(today, 0.05);
    let p1 = process(100.0, &r_ts, &r_ts, flat_vol(today, 0.2));
    let p2 = process(96.0, &r_ts, &r_ts, flat_vol(today, 0.25));
    let engine = GaussianCopulaSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.5).unwrap();

    let call = value(&engine, &spread(Call, 3.0, maturity));
    let put = value(&engine, &spread(Put, 3.0, maturity));
    let df = r_ts.discount(maturity, false).unwrap();
    let fwd = (call - put) / df;
    assert_close("parity", fwd, 100.0 - 96.0 - 3.0, 1e-3 * 100.0);

    let exchange = spread(Call, 0.0, maturity);
    let copula = value(&engine, &exchange);
    let margrabe = value(&BjerksundStenslandSpreadEngine::new(p1, p2, 0.5), &exchange);
    assert_close("exchange", copula, margrabe, 1e-3 * 100.0);

    for (x, q) in [call, put, copula].into_iter().zip([
        8.9333547674595906,
        7.9821253424686951,
        10.536208412923273,
    ]) {
        assert_rel("vs QuantLib", x, q, QUANTLIB_TOLERANCE);
    }
}

/// C++ `testGaussianCopulaSpreadEngineSVI`: SVI smiles, against the 2-D
/// PDE with local volatility, within 0.5% of the first forward.
///
/// The PDE agrees with QuantLib's to 1e-7 relative, not to the last
/// digits: `LocalVolSurface` takes finite differences with log-strike steps
/// down to 1e-6, which turn last-bit differences in the variance surface
/// into differences of that size.
#[test]
fn test_gaussian_copula_spread_engine_svi() {
    const LOCAL_VOL_TOLERANCE: Real = 1e-7;
    // QuantLib's copula and PDE values
    const QUANTLIB: [[Real; 2]; 4] = [
        [12.499151089008571, 12.515403310779989],
        [11.441809388168682, 11.419846599005798],
        [9.4018587161153899, 9.4210840594959908],
        [7.6906248824407637, 7.6804094607769899],
    ];
    let today = date(1, Month::March, 2025);
    let maturity = today + months(12);
    let r_ts = flat_rate(today, 0.05);
    let df = r_ts.discount(maturity, false).unwrap();
    let (fwd1, fwd2) = (100.0 / df, 96.0 / df);
    let t = a365().year_fraction(today, maturity);
    let smile =
        |f: Real, params: [Real; 5]| Arc::new(SviSmileSection::from_time(t, f, &params).unwrap());
    let [p1, p2] = copula_processes(
        today,
        &r_ts,
        [
            (100.0, smile(fwd1, [0.04, 0.10, 0.30, -0.40, 0.0])),
            (96.0, smile(fwd2, [0.02, 0.08, 0.25, -0.30, 0.0])),
        ],
        maturity,
    );
    let copula = GaussianCopulaSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.5).unwrap();
    let pde = Fd2dBlackScholesVanillaEngine::new(p1, p2, 0.5)
        .with_grid(100, 100)
        .with_t_grid(50)
        .with_volatility(FdmBlackScholesVolatility::Local {
            illegal_local_vol_overwrite: None,
        });
    for (strike, [q_copula, q_pde]) in [-2.0, 0.0, 4.0, 8.0].into_iter().zip(QUANTLIB) {
        let option = spread(Call, strike, maturity);
        let copula_npv = value(&copula, &option);
        let pde_npv = value(&pde, &option);
        assert_close(&format!("K={strike}"), copula_npv, pde_npv, 5e-3 * fwd1);
        assert_rel(
            &format!("K={strike} copula vs QuantLib"),
            copula_npv,
            q_copula,
            QUANTLIB_TOLERANCE,
        );
        assert_rel(
            &format!("K={strike} PDE vs QuantLib"),
            pde_npv,
            q_pde,
            LOCAL_VOL_TOLERANCE,
        );
    }
}

/// C++ `testGaussianCopulaSpreadEngineParityAcrossVols`: put-call parity
/// with fat-winged SVI smiles at four volatility levels.
#[test]
fn test_gaussian_copula_spread_engine_parity_across_vols() {
    // QuantLib's call and put
    const QUANTLIB: [[Real; 2]; 4] = [
        [4.3338557762970389, 4.3338553819026986],
        [6.2832495022640291, 6.2835241396343573],
        [9.7421232494923906, 9.7423296373464634],
        [13.402164726496624, 13.403508840909632],
    ];
    let today = date(1, Month::March, 2025);
    let maturity = today + months(12);
    let t = a365().year_fraction(today, maturity);
    let r_ts = flat_rate(today, 0.0);
    for (c, [q_call, q_put]) in [0.7, 1.0, 1.5, 2.0].into_iter().zip(QUANTLIB) {
        let smile = |f: Real, params: [Real; 5]| {
            Arc::new(SviSmileSection::from_time(t, f, &params).unwrap())
        };
        let [p1, p2] = copula_processes(
            today,
            &r_ts,
            [
                (
                    50.0,
                    smile(50.0, [c * c * 0.1125, c * c * 0.10, 0.10, 0.525, 0.0]),
                ),
                (
                    30.0,
                    smile(30.0, [c * c * 0.08, c * c * 0.10, 0.10, 0.18, 0.0]),
                ),
            ],
            maturity,
        );
        let engine = GaussianCopulaSpreadEngine::new(p1, p2, 0.5).unwrap();
        let call = value(&engine, &spread(Call, 20.0, maturity));
        let put = value(&engine, &spread(Put, 20.0, maturity));
        let fwd = (call - put) / r_ts.discount(maturity, false).unwrap();
        assert!(
            (fwd - (50.0 - 30.0 - 20.0)).abs() / 50.0 <= 1e-4,
            "c={c}: forward {fwd}"
        );
        assert_rel(
            &format!("c={c} call vs QuantLib"),
            call,
            q_call,
            QUANTLIB_TOLERANCE,
        );
        assert_rel(
            &format!("c={c} put vs QuantLib"),
            put,
            q_put,
            QUANTLIB_TOLERANCE,
        );
    }
}

/// The engines' argument checks and expired options.
#[test]
#[expect(clippy::too_many_lines, reason = "one check per engine and error")]
fn test_multi_asset_engine_errors_and_expiry() {
    let today = date(26, Month::September, 2024);
    let r_ts = flat_rate(today, 0.05);
    let ps = processes(today, &[100.0, 90.0], &[0.3, 0.2], &[0.0, 0.0], &r_ts);
    let rho = matrix(&[&[1.0, 0.5], &[0.5, 1.0]]);
    let maturity = today + months(6);
    let msg = |e: rustingale_core::QlError| e.to_string();

    assert!(
        msg(ChoiBasketEngine::new(vec![], Matrix::identity(1)).unwrap_err())
            .contains("No Black-Scholes process")
    );
    assert!(
        msg(ChoiBasketEngine::new(ps.clone(), Matrix::identity(3)).unwrap_err())
            .contains("same size")
    );
    assert!(
        msg(ChoiBasketEngine::new(ps.clone(), rho.clone())
            .unwrap()
            .with_lambda(0.0)
            .unwrap_err())
        .contains("lambda must be positive")
    );
    assert!(
        msg(DengLiZhouBasketEngine::new(vec![], Matrix::identity(1)).unwrap_err())
            .contains("No Black-Scholes process")
    );
    assert!(
        msg(DengLiZhouBasketEngine::new(ps.clone(), Matrix::identity(3)).unwrap_err())
            .contains("same size")
    );
    assert!(
        msg(
            GaussianCopulaSpreadEngine::new(Arc::clone(&ps[0]), Arc::clone(&ps[1]), 1.5)
                .unwrap_err()
        )
        .contains("correlation must be in [-1, 1]")
    );
    let other = process(
        90.0,
        &flat_rate(today, 0.0),
        &flat_rate(today, 0.05),
        flat_vol(today, 0.2),
    );
    assert!(
        msg(GaussianCopulaSpreadEngine::new(Arc::clone(&ps[0]), other, 0.5).unwrap_err())
            .contains("must share the risk-free")
    );

    let choi = ChoiBasketEngine::new(ps.clone(), rho.clone()).unwrap();
    let dlz = DengLiZhouBasketEngine::new(ps.clone(), rho.clone()).unwrap();
    let single = SingleFactorBsmBasketEngine::new(ps.clone());
    let copula =
        GaussianCopulaSpreadEngine::new(Arc::clone(&ps[0]), Arc::clone(&ps[1]), 0.5).unwrap();
    let error =
        |engine: &dyn PricingEngine<BasketOption, Results = OptionResults>,
         option: &BasketOption| { engine.calculate(option).unwrap_err().to_string() };

    let american = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 5.0)),
        Exercise::american(today, maturity, false).unwrap(),
    );
    for engine in [
        &choi as &dyn PricingEngine<BasketOption, Results = OptionResults>,
        &dlz,
        &single,
    ] {
        assert!(
            error(engine, &american).contains("European exercise")
                || error(engine, &american).contains("average basket payoff")
        );
    }
    assert!(error(&copula, &american).contains("not a European exercise"));

    let max = BasketOption::new(
        BasketPayoff::max(PlainVanillaPayoff::new(Call, 5.0)),
        Exercise::european(maturity),
    );
    assert!(error(&choi, &max).contains("average or spread basket payoff expected"));
    assert!(error(&dlz, &max).contains("average or spread basket payoff expected"));
    assert!(error(&single, &max).contains("average basket payoff expected"));
    assert!(error(&copula, &max).contains("spread payoff expected"));

    let three = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Call, 5.0), vec![1.0, 1.0, 1.0]),
        Exercise::european(maturity),
    );
    for engine in [
        &choi as &dyn PricingEngine<BasketOption, Results = OptionResults>,
        &dlz,
        &single,
    ] {
        assert!(error(engine, &three).contains("wrong number of weights"));
    }

    let long_only = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Call, 5.0), vec![1.0, 1.0]),
        Exercise::european(maturity),
    );
    assert!(error(&dlz, &long_only).contains("at least one negative asset weight"));
    let short_only = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Put, 5.0), vec![-1.0, -1.0]),
        Exercise::european(maturity),
    );
    assert!(error(&dlz, &short_only).contains("at least one positive asset weight"));
    assert!(error(&single, &short_only).contains("a*sig should not be negative"));

    let digital = BasketOption::new(
        BasketPayoff::spread(rustingale_core::CashOrNothingPayoff::new(Call, 5.0, 1.0)),
        Exercise::european(maturity),
    );
    assert!(error(&copula, &digital).contains("non-plain payoff given"));
    assert!(error(&choi, &digital).contains("non-plain vanilla payoff given"));

    let expired = spread(Call, 5.0, today - 1);
    for engine in [
        &choi as &dyn PricingEngine<BasketOption, Results = OptionResults>,
        &dlz,
        &copula,
    ] {
        assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    }
    let expired_average = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Call, 5.0), vec![1.0, 1.0]),
        Exercise::european(today - 1),
    );
    assert_eq!(value(&single, &expired_average), 0.0);

    // Rust-only: on the expiry day the option is alive, worth its payoff
    // on today's spots (C++'s instrument counts it as expired)
    let today_spread = spread(Call, 5.0, today);
    let today_average = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Call, 5.0), vec![1.0, 1.0]),
        Exercise::european(today),
    );
    for (name, engine, option, intrinsic) in [
        (
            "Choi",
            &choi as &dyn PricingEngine<BasketOption, Results = OptionResults>,
            &today_spread,
            5.0,
        ),
        ("Deng-Li-Zhou", &dlz, &today_spread, 5.0),
        ("Gaussian copula", &copula, &today_spread, 5.0),
        ("single factor", &single, &today_average, 185.0),
    ] {
        assert_close(
            name,
            engine.calculate(option).unwrap().value,
            intrinsic,
            1e-12,
        );
    }
}
/// QuantLib's prices for `test_spread_and_basket_benchmarks`, one constant per engine,
/// in the order the test prices them.
const CHOI_QUANTLIB: [Real; 113] = [
    4.8694780020928938,
    5.0339459970859437,
    5.2017069795942552,
    5.372754661217896,
    5.5470810339187286,
    5.7246764041405296,
    5.9055294290731286,
    6.0896271549164345,
    6.2769550569995536,
    6.4674970816096389,
    8.3124607328815223,
    8.1149937606601714,
    7.9208197759540804,
    7.7299324903633284,
    7.5423238958497585,
    7.3579842988571595,
    7.1769023565753569,
    6.9990651152042629,
    6.8244580500729848,
    6.6530651074686684,
    23.139867377785873,
    21.907798917000328,
    20.598270531778631,
    19.195420136494054,
    17.677024859614292,
    16.010219044572924,
    14.142586946142774,
    11.980491829393818,
    9.3209439221756689,
    5.4792720278567613,
    16.104947656550966,
    10.976611551640607,
    1.8312336341531368,
    20.222893255295485,
    15.692747722844299,
    5.4156434960757673,
    23.454721603349213,
    19.337564588688153,
    8.9371418442979138,
    26.193880539368553,
    22.411087651798436,
    12.220543305395248,
    28.605219120254628,
    25.109344351667023,
    15.267098855178389,
    7.4065599532872444,
    9.5796566582898013,
    11.325753322528321,
    12.82535046349361,
    14.158825720959744,
    15.370365313110428,
    16.487373131514033,
    17.528244479253566,
    18.506041923976138,
    19.430440611656479,
    54.310176057013379,
    47.481126499582153,
    41.522519228199336,
    36.351784338244471,
    31.876803188610452,
    28.007369536401917,
    24.660529506579412,
    21.762578862798954,
    19.249329441311946,
    17.065541993968775,
    15.164010290660071,
    17.756916261813227,
    21.692096440514174,
    25.029299233964561,
    28.007369536401917,
    32.041226457253664,
    33.918662762292257,
    19.459003604316706,
    36.048548222015,
    56.77718852287633,
    21.606552442230488,
    3.8898617258428794,
    0.023838604122699867,
    23.141162707504826,
    6.2216812832668058,
    0.35355795690014913,
    26.042433055852943,
    10.215602385919084,
    2.0570022575857601,
    28.699260852674904,
    13.742561034787162,
    4.4578354180590418,
    13.567035546746474,
    10.346971492435012,
    7.6502204503450617,
    5.4808015044529066,
    3.8052516038084012,
    20.187167856927587,
    17.456785518508479,
    15.007302690417891,
    12.8307539528848,
    10.914015484036934,
    11.578835225471213,
    8.1139303214586178,
    5.3679016092724074,
    3.3505433590047144,
    1.9763796340792079,
    8.2617060954309451,
    9.4894260357504532,
    12.361473765710933,
    14.013645137396509,
    15.812931128781955,
    17.759995868550131,
    19.854324525385596,
    22.094334889435643,
    24.477503155181576,
    27.000496291602651,
    29.659304862955405,
];

const CHOI_CV_QUANTLIB: [Real; 113] = [
    4.8694780020926922,
    5.0339459970857421,
    5.2017069795940545,
    5.3727546612176953,
    5.5470810339185288,
    5.7246764041403306,
    5.9055294290729305,
    6.0896271549162373,
    6.2769550569993573,
    6.4674970816094444,
    8.3124607328811582,
    8.1149937606598073,
    7.9208197759537162,
    7.7299324903629651,
    7.5423238958493952,
    7.3579842988567972,
    7.1769023565749954,
    6.9990651152039023,
    6.824458050072626,
    6.6530651074683105,
    23.139867377782643,
    21.907798916997255,
    20.598270531775729,
    19.195420136491016,
    17.677024859611322,
    16.010219044569887,
    14.142586946139895,
    11.980491829391184,
    9.3209439221730843,
    5.479272027854404,
    16.104947656550035,
    10.976611551639769,
    1.831233634152835,
    20.222893255294402,
    15.692747722843279,
    5.4156434960751607,
    23.454721603348009,
    19.337564588686998,
    8.9371418442970896,
    26.193880539367257,
    22.411087651797178,
    12.220543305394262,
    28.605219120253242,
    25.109344351665669,
    15.267098855177267,
    7.4065599532873989,
    9.5796566582898439,
    11.325753322528289,
    12.825350463493502,
    14.158825720959596,
    15.3703653131102,
    16.487373131513781,
    17.528244479253264,
    18.506041923975779,
    19.430440611656081,
    54.310176057001385,
    47.48112649957082,
    41.522519228188713,
    36.35178433823458,
    31.876803188601293,
    28.007369536393465,
    24.660529506571628,
    21.762578862791802,
    19.249329441305381,
    17.065541993962754,
    15.164010290654549,
    17.756916261806118,
    21.692096440507385,
    25.029299233956351,
    28.007369536393465,
    32.041226457273325,
    33.918671516877573,
    19.459017577663747,
    36.048548222097722,
    56.777188522339394,
    21.606552443362265,
    3.8898617265703779,
    0.023838604134450013,
    23.141162716623707,
    6.221681289637341,
    0.35355795766104214,
    26.042433128189916,
    10.215602441878314,
    2.0570022771566614,
    28.699261094770776,
    13.742561234320913,
    4.4578355202221722,
    13.567035546743501,
    10.346971492432324,
    7.6502204503427205,
    5.4808015044509455,
    3.8052516038068229,
    20.187167856924336,
    17.456785518505388,
    15.00730269041498,
    12.830753952882088,
    10.914015484034429,
    11.578487745530236,
    8.1136448876626304,
    5.3676838147616985,
    3.3503892646263727,
    1.9762783071249874,
    8.2617060954295223,
    9.4894260357489948,
    12.361473765709457,
    14.013645137395049,
    15.812931128780532,
    17.759995868548764,
    19.8543245253843,
    22.094334889434435,
    24.477503155180475,
    27.000496291601671,
    29.659304862954556,
];

const DENG_LI_ZHOU_QUANTLIB: [Real; 81] = [
    4.8694780014228769,
    5.0339459944893861,
    5.2017069739269672,
    5.3727546514329347,
    5.5470810190520083,
    5.7246763832976839,
    5.9055294014172404,
    6.0896271196570808,
    6.2769550133829881,
    6.4674970289100244,
    8.3124607322113491,
    8.114993758063477,
    7.9208197702866627,
    7.729932480578249,
    7.5423238809829414,
    7.3579842780142357,
    7.1769023289194109,
    6.9990650799448701,
    6.824458006456382,
    6.6530650547690371,
    23.140281976344269,
    21.907965022329556,
    20.598301970213065,
    19.195455031818156,
    17.67722855847245,
    16.010786604367141,
    14.143736945920274,
    11.982398573292279,
    9.3231277224530942,
    5.4659289031699032,
    16.104940362850044,
    10.976589384381647,
    1.8311696518288603,
    20.222839157441975,
    15.692618973711113,
    5.4154368654543106,
    23.454562432712649,
    19.33720261605658,
    8.936606754785327,
    26.193547258771012,
    22.410333737383141,
    12.219395000769538,
    28.604636139901871,
    25.108014575989955,
    15.264969632961257,
    7.4065559493562034,
    9.5796332034807818,
    11.325731447331336,
    12.82533615600088,
    14.158817627161788,
    15.370361156476918,
    16.48737115248062,
    17.528243623432175,
    18.506041752945379,
    19.430441171834715,
    13.566982895134856,
    10.346948360967097,
    7.6502200327779377,
    5.4808267409902953,
    3.8053053288293803,
    20.186870312601734,
    17.456640616214756,
    15.007334029513192,
    12.830986985422996,
    10.914458255929169,
    11.579532492706669,
    8.1148627804460176,
    5.3689016501492759,
    3.351452699016495,
    1.9771032005125324,
    8.1689227927657413,
    9.3624549851646321,
    12.194226062022878,
    13.843459809382978,
    15.639652766287341,
    17.583352774828541,
    19.673989889811793,
    21.909998868093481,
    24.28894195127144,
    26.807627586539112,
    29.462223372774851,
];

const PEARSON_QUANTLIB: [Real; 55] = [
    4.8694780020927038,
    5.0339459970857448,
    5.20170697959405,
    5.3727546612176855,
    5.5470810339185093,
    5.7246764041403058,
    5.9055294290728932,
    6.0896271549161929,
    6.2769550569993013,
    6.4674970816093804,
    8.3124607328811795,
    8.114993760659841,
    7.9208197759537553,
    7.7299324903630149,
    7.5423238958494485,
    7.3579842988568558,
    7.1769023565750656,
    6.999065115203976,
    6.8244580500727077,
    6.6530651074683949,
    23.139867377784572,
    21.907798916999184,
    20.598270531778045,
    19.195420136494043,
    17.677024859613461,
    16.010219044572153,
    14.142586946142204,
    11.980491829393335,
    9.3209439221752639,
    5.479272027856541,
    16.104947656550252,
    10.976611551640163,
    1.8312336341530671,
    20.222893255294572,
    15.692747722843576,
    5.4156434960754796,
    23.454721603348109,
    19.337564588687222,
    8.9371418442974271,
    26.193880539367257,
    22.411087651797313,
    12.220543305394559,
    28.60521912025315,
    25.10934435166569,
    15.26709885517748,
    7.4065599532869673,
    9.5796566582893998,
    11.325753322527792,
    12.825350463492885,
    14.158825720958957,
    15.37036531310954,
    16.487373131513088,
    17.52824447925294,
    18.506041923975118,
    19.430440611655563,
];

const KIRK_QUANTLIB: [Real; 55] = [
    4.8694779203754379,
    5.0339456720519644,
    5.2017062542540575,
    5.3727533855485392,
    5.5470790670640913,
    5.7246736164449956,
    5.9055257039412403,
    6.0896223904926421,
    6.276949167663652,
    6.4674899992853234,
    8.312460651163903,
    8.1149934356260509,
    7.9208190506137592,
    7.729931214693857,
    7.5423219289950145,
    7.3579815111615483,
    7.1768986314434109,
    6.9990603507804137,
    6.8244521607370716,
    6.6530580251443361,
    23.247601256274919,
    21.998254864283417,
    20.671494111856468,
    19.251316469655531,
    17.715265571378492,
    16.030061763440784,
    14.142481719742761,
    11.957057621157896,
    9.2653687857116473,
    5.3513689479727127,
    16.104470078032413,
    10.975171115780396,
    1.837359067901819,
    20.221602892096339,
    15.688960637587227,
    5.4235063755093069,
    23.452516911373383,
    19.331102758162281,
    8.9417216333669423,
    26.19074581742105,
    22.401854791006702,
    12.218970856152913,
    28.601185746325729,
    25.097378482351363,
    15.257643117418169,
    7.4123449120533431,
    9.5789013458161616,
    11.324430022001135,
    12.825461581513204,
    14.16136173273215,
    15.375950190449332,
    16.496464469948126,
    17.541211066101098,
    18.523198912544029,
    19.452067485741981,
];

const BJERKSUND_STENSLAND_QUANTLIB: [Real; 55] = [
    4.8694779208430372,
    5.0339456750879945,
    5.2017062621694512,
    5.3727533989038498,
    5.5470790828305949,
    5.7246736262964868,
    5.9055256926837085,
    6.089622334638042,
    6.2769490341522927,
    6.4674897443599253,
    8.31246065163152,
    8.1149934386620792,
    7.9208190585291538,
    7.7299312280491677,
    7.5423219447615368,
    7.3579815210130448,
    7.1768986201858755,
    6.999060294925826,
    6.8244520272257043,
    6.6530577702189397,
    23.124906630498486,
    21.894239452881976,
    20.58513845771634,
    19.181525551880952,
    17.660852491182936,
    15.989724274371127,
    14.114766177408711,
    11.940298047603186,
    9.2575664993238505,
    5.349864862678622,
    16.104470342146964,
    10.975129952159518,
    1.8288975878963369,
    20.221603835277921,
    15.688868933275833,
    5.407041828628123,
    23.452518094736117,
    19.330972070097477,
    8.9204479509572909,
    26.190745733232479,
    22.40170148598396,
    12.194789329513402,
    28.601181884202155,
    25.097218719389083,
    15.231818306510753,
    7.4056028318573999,
    9.5781576221459375,
    11.324374071599365,
    12.824265686803363,
    14.158031213010025,
    15.369803987826145,
    16.486974560158497,
    17.527937932250708,
    18.505760636262444,
    19.430122932224556,
];

const OS_FIRST_QUANTLIB: [Real; 55] = [
    4.869478001823019,
    5.0339459960352535,
    5.2017069773254896,
    5.3727546574059701,
    5.5470810283838672,
    5.7246763968763963,
    5.9055294202696089,
    6.0896271449771495,
    6.2769550465542974,
    6.4674970715216746,
    8.3124607326114894,
    8.1149937596093391,
    7.9208197736851913,
    7.7299324865512888,
    7.542323890314802,
    7.3579842915929472,
    7.1769023477717759,
    6.9990651052649326,
    6.8244580396276966,
    6.65306509738069,
    23.125269079568188,
    21.898581058855846,
    20.593923276829589,
    19.195383703848041,
    17.680676336627787,
    16.016853765123592,
    14.151393268497142,
    11.99052943321434,
    9.3312663791432229,
    5.4927842558275586,
    16.104943447854442,
    10.976621520281135,
    1.8312304819099487,
    20.222874827359117,
    15.692774614806881,
    5.4160965910040897,
    23.454676716011114,
    19.33760645637911,
    8.9384310008144645,
    26.193795821710843,
    22.411134520939822,
    12.222945627475285,
    28.605080954350946,
    25.109379225361188,
    15.270818756785063,
    7.4081938402090959,
    9.5797821652422144,
    11.325754066437598,
    12.825319807020913,
    14.15857865970335,
    15.369662032074215,
    16.485975624210315,
    17.525931177162583,
    18.502610298115766,
    19.425706204529938,
];

const OS_SECOND_QUANTLIB: [Real; 55] = [
    4.8694780020246871,
    5.0339459968198224,
    5.201706979015885,
    5.3727546602362501,
    5.5470810324725237,
    5.7246764022037091,
    5.9055294266591156,
    6.0896271520812739,
    6.2769550538441088,
    6.4674970782807035,
    8.3124607328131574,
    8.114993760393908,
    7.9208197753755876,
    7.729932489381568,
    7.5423238944034585,
    7.35798429692026,
    7.1769023541612826,
    6.999065112369057,
    6.824458046917508,
    6.6530651041397189,
    23.14047393680438,
    21.908249679848655,
    20.598555827325356,
    19.195527645340878,
    17.676938856746787,
    16.009919674944804,
    14.142050701478469,
    11.979700036277851,
    9.3199501195948571,
    5.479023687497822,
    16.104946581346617,
    10.976613218145767,
    1.8312418437435125,
    20.22288869868952,
    15.692754976170361,
    5.4156938154783569,
    23.454710916540982,
    19.337581238617567,
    8.9372626269291739,
    26.193861069374876,
    22.411116791311215,
    12.220758460340466,
    28.605188323080682,
    25.109388190576372,
    15.267430306185929,
    7.4068642942964384,
    9.5796720341970971,
    11.325752370063549,
    12.825325966030006,
    14.15873315414286,
    15.370154941595437,
    16.486996668656776,
    17.527656493355639,
    18.505199899080949,
    19.429304658509668,
];

const QMC_QUANTLIB: [Real; 113] = [
    4.8668123635409204,
    5.0313245194518812,
    5.1987241334675414,
    5.3697218631743908,
    5.5438349326848506,
    5.721263452877821,
    5.9023675709406147,
    6.086640962365248,
    6.2743044933521404,
    6.464933646354516,
    8.3000406589019597,
    8.1026178475985589,
    7.9080824943998218,
    7.7171452568922785,
    7.5293233591883473,
    7.3448169121669631,
    7.1639860630153436,
    6.9863244872255912,
    6.8120530509980952,
    6.6407472367861242,
    23.11679903005372,
    21.885019889660104,
    20.57671595278368,
    19.174886827719945,
    17.657742425509799,
    15.992733579864449,
    14.12691789374723,
    11.967319931858031,
    9.3105215158083912,
    5.4720422694808395,
    16.078555617822492,
    10.951189692438156,
    1.8085294637699045,
    20.17349402717721,
    15.64249685877631,
    5.3682976451639091,
    23.380303837124472,
    19.258355556685405,
    8.8606810961486211,
    26.08792204228067,
    22.301791882369749,
    12.116538851751317,
    28.460009042419344,
    24.966710469787401,
    15.128255400439969,
    7.4034030834165874,
    9.5793896844450011,
    11.321352582375146,
    12.819318777841071,
    14.153461072512835,
    15.363321550108287,
    16.480278939592928,
    17.519681385448017,
    18.496461311332439,
    19.417182099781908,
    54.180073579470182,
    47.345473358576349,
    41.390772137345017,
    36.210473713991732,
    31.736293227872142,
    27.869088983192629,
    24.521251278393631,
    21.636660174395576,
    19.12525913685927,
    16.947649027429058,
    15.049501815110066,
    17.674670820515871,
    21.598752481962812,
    24.952060339456001,
    27.869088983192629,
    31.851607978332872,
    33.675573824227293,
    21.850906207567149,
    38.299348649035316,
    56.785932727339691,
    21.604143631697756,
    3.8852553664303784,
    0.020596116861940971,
    23.134825668887057,
    6.2127036653970649,
    0.34987090158282946,
    26.033447181015593,
    10.205436324932593,
    2.0454392216609536,
    28.685022542263088,
    13.728054296194228,
    4.4422044178323015,
    13.547543176499017,
    10.332082016222788,
    7.6364184634694983,
    5.4624024937479554,
    3.7903468143990002,
    20.156294436800298,
    17.426919461335423,
    14.97354919693414,
    12.79732196372635,
    10.874324240419092,
    11.539620471237178,
    8.0780250096885453,
    5.3441584009459815,
    3.313351838662336,
    1.9544998847101902,
    8.2347669586660768,
    9.4618348426277894,
    12.303615788978238,
    13.937695007441141,
    15.719997663838173,
    17.656512026653292,
    19.757850674670582,
    22.015240869544179,
    24.408792024344429,
    26.938162225068194,
    29.608944379513108,
];
