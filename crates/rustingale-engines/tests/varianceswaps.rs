//! Port of QuantLib `test-suite/varianceswaps.cpp`: the replicating and Monte
//! Carlo variance swap engines against Demeterfi, Derman, Kamal and Zou.
//!
//! C++ prices on today's date; here on 8 December 2026.

use std::sync::Arc;

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{OptionType, PlainVanillaPayoff, Position, Real, SimpleQuote};
use rustingale_engines::{
    McAccuracy, McTimeSteps, McVarianceSwapEngine, ReplicatingVarianceSwapEngine,
};
use rustingale_instruments::{
    Instrument, InstrumentResults, PricingEngine, VarianceSwap, VarianceSwapResults,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTermStructure, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Month};

fn dc() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

/// `today + round(365 t)` days (C++ `timeToDays(t, 365)`).
fn time_to_days(t: Real) -> Date {
    #[expect(clippy::cast_possible_truncation, reason = "a day count")]
    let days = (t * 365.0).round() as i32;
    today() + days
}

fn flat(rate: Real) -> Arc<FlatForward> {
    Arc::new(FlatForward::continuous(today(), rate, dc()).unwrap())
}

fn null_calendar() -> Calendar {
    Calendar::new(NullCalendar::new())
}

/// Spot 100 on flat `q` and `r` and the given volatility.
fn process(
    q: Real,
    r: Real,
    vol: Arc<dyn BlackVolTermStructure>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        flat(q),
        flat(r),
        vol,
    ))
}

/// DKZ's put and call strikes and Black vols: puts from 50 to 100 at 30%
/// down to 20%, calls from 100 to 135 at 20% down to 13%.
fn dkz_strikes() -> (Vec<Real>, Vec<Real>, Vec<Real>, Vec<Real>) {
    let puts: Vec<Real> = (0..11).map(|i| 50.0 + 5.0 * Real::from(i)).collect();
    let put_vols: Vec<Real> = (0..11).map(|i| 0.30 - 0.01 * Real::from(i)).collect();
    let calls: Vec<Real> = (0..8).map(|i| 100.0 + 5.0 * Real::from(i)).collect();
    let call_vols: Vec<Real> = (0..8).map(|i| 0.20 - 0.01 * Real::from(i)).collect();
    (puts, put_vols, calls, call_vols)
}

/// DKZ's market: spot 100, q 0, r 5%, the strikes' vols on one surface at
/// the swap's maturity, and the replicating engine on them (dk 5).
fn dkz_engine(maturity: Date) -> ReplicatingVarianceSwapEngine {
    let (puts, put_vols, calls, call_vols) = dkz_strikes();
    let strikes: Vec<Real> = puts.iter().chain(&calls[1..]).copied().collect();
    let vols: Vec<Real> = put_vols.iter().chain(&call_vols[1..]).copied().collect();
    let mut matrix = Matrix::zeros(strikes.len(), 1);
    for (i, v) in vols.into_iter().enumerate() {
        matrix[(i, 0)] = v;
    }
    let surface = BlackVarianceSurface::new(
        today(),
        null_calendar(),
        &[maturity],
        strikes,
        &matrix,
        dc(),
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();
    ReplicatingVarianceSwapEngine::new(process(0.0, 0.05, Arc::new(surface)), 5.0, calls, puts)
        .unwrap()
}

/// DKZ's replicated variance, with the maturity corrected from 0.25 to
/// 0.246575 years (1 January to 1 April 1999): 0.04189 to 1e-4.
#[test]
fn test_replicating_variance_swap() {
    let maturity = time_to_days(0.246575);
    let swap = VarianceSwap::new(Position::Long, 0.04, 50000.0, today(), maturity).unwrap();
    let calculated = dkz_engine(maturity)
        .calculate(&swap)
        .unwrap()
        .variance()
        .unwrap();
    assert!((calculated - 0.04189).abs() <= 1e-4, "{calculated}");
}

/// The variance curve's market: spot 100, q 0, r 5%, Black vols 10% at
/// 0.1 years and 20% at 0.246575. C++ picks `LocalVolCurve` from the vol's
/// type; here its constructor.
fn curve_process() -> Arc<GeneralizedBlackScholesProcess> {
    let curve = BlackVarianceCurve::new(
        today(),
        &[time_to_days(0.1), time_to_days(0.246575)],
        &[0.1, 0.2],
        dc(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(100.0).into_arc(),
        flat(0.0),
        flat(0.05),
        Arc::new(curve),
    ))
}

/// The Monte Carlo engine (250 steps a year, 1023 pseudo-random samples,
/// seed 42) on a variance curve whose total variance to maturity is that of
/// a flat 20%: 0.04 to 3e-4.
#[test]
fn test_mc_variance_swap() {
    let maturity = time_to_days(0.246575);
    let swap = VarianceSwap::new(Position::Long, 0.04, 50000.0, today(), maturity).unwrap();
    let calculated = McVarianceSwapEngine::<PseudoRandom>::new(
        curve_process(),
        McTimeSteps::PerYear(250),
        McAccuracy::Samples(1023),
    )
    .unwrap()
    .with_seed(42)
    .calculate(&swap)
    .unwrap()
    .variance()
    .unwrap();
    assert!((calculated - 0.04).abs() <= 3e-4, "{calculated}");
}

fn close(calculated: Real, expected: Real) -> bool {
    (calculated - expected).abs() <= 1e-12 * expected.abs().max(1.0)
}

fn check_weights(results: &VarianceSwapResults, expected: &[(OptionType, Real, Real)]) {
    assert_eq!(results.option_weights.len(), expected.len());
    for ((payoff, weight), &(option_type, strike, expected)) in
        results.option_weights.iter().zip(expected)
    {
        assert_eq!(*payoff, PlainVanillaPayoff::new(option_type, strike));
        assert!(
            close(*weight, expected),
            "{option_type:?} {strike}: {weight} vs {expected}"
        );
    }
}

/// The replicating engine against QuantLib 1.44 to 1e-12: variance, value
/// and option weights on DKZ's data, and on irregular strikes (unsorted,
/// a duplicate call, dk 7) for a short swap on a flat 25% vol with
/// dividends.
#[test]
fn replicating_against_cpp() {
    let maturity = today() + 90;
    let swap = VarianceSwap::new(Position::Long, 0.04, 50000.0, today(), maturity).unwrap();
    let results = dkz_engine(maturity).calculate(&swap).unwrap();
    assert!(close(results.variance().unwrap(), 0.041888574232405738));
    assert!(close(results.value, 93.271669134338396));
    assert!(close(results.npv(), 93.271669134338396));
    assert_eq!(results.error_estimate, None);
    #[rustfmt::skip]
    check_weights(&results, &[
        (Call, 100.0, 0.0019626225695880141), (Call, 105.0, 0.0036826854004746415),
        (Call, 110.0, 0.0033551660816960021), (Call, 115.0, 0.0030694847799723601),
        (Call, 120.0, 0.0028188056131883497), (Call, 125.0, 0.0025976342175353974),
        (Call, 130.0, 0.0024015137209265902), (Call, 135.0, 0.0022267981838663756),
        (Put, 100.0, 0.0020980108953598223), (Put, 95.0, 0.0044999258319763143),
        (Put, 90.0, 0.0050146012796917026), (Put, 85.0, 0.0056229596062996531),
        (Put, 80.0, 0.0063492144542880123), (Put, 75.0, 0.0072259461223281377),
        (Put, 70.0, 0.0082978299705383715), (Put, 65.0, 0.0096274598432548944),
        (Put, 60.0, 0.011304730223884604), (Put, 55.0, 0.013462502343838854),
        (Put, 50.0, 0.016303878162346755),
    ]);

    let vol = Arc::new(BlackConstantVol::new(today(), null_calendar(), 0.25, dc()));
    let engine = ReplicatingVarianceSwapEngine::new(
        process(0.02, 0.04, vol),
        7.0,
        vec![120.0, 98.0, 105.0, 105.0],
        vec![60.0, 98.0, 10.0, 80.0],
    )
    .unwrap();
    let swap = VarianceSwap::new(Position::Short, 0.05, 1000.0, today(), today() + 200).unwrap();
    let results = engine.calculate(&swap).unwrap();
    assert!(close(results.variance().unwrap(), 0.067111211634929113));
    assert!(close(results.value, -16.740251546307309));
    #[rustfmt::skip]
    check_weights(&results, &[
        (Call, 98.0, 0.0012700435409875733), (Call, 105.0, 0.0034822155462289192),
        (Call, 120.0, 0.0029300668120542999), (Put, 98.0, 0.0039069954068118567),
        (Put, 80.0, 0.011350084856454497), (Put, 60.0, 0.078296463031197985),
        (Put, 10.0, 0.49698737814487576),
    ]);
}

/// The Monte Carlo engine against QuantLib 1.44 to 1e-12: on the variance
/// curve (250 steps a year, 1023 samples, seed 42; a short swap on 20
/// steps with Brownian bridge, antithetic variates and a tolerance;
/// low-discrepancy on 10 steps), where every path has the same variance as
/// the local vol does not depend on the spot; and on a smile, where it
/// does (30 steps, 500 samples, seed 11; to 1e-10 relative, as the Dupire
/// local vol rounds differently).
#[test]
fn mc_against_cpp() {
    let maturity = time_to_days(0.246575);
    let long = VarianceSwap::new(Position::Long, 0.04, 50000.0, today(), maturity).unwrap();
    let results = McVarianceSwapEngine::<PseudoRandom>::new(
        curve_process(),
        McTimeSteps::PerYear(250),
        McAccuracy::Samples(1023),
    )
    .unwrap()
    .with_seed(42)
    .calculate(&long)
    .unwrap();
    assert!(close(results.variance().unwrap(), 0.040215021322123942));
    assert!(close(results.value, 10.619332441290872));
    assert!(results.error_estimate.unwrap().abs() <= 1e-11);
    assert_eq!(results.option_weights, []);

    let short = VarianceSwap::new(Position::Short, 0.03, 100.0, today(), maturity).unwrap();
    let results = McVarianceSwapEngine::<PseudoRandom>::new(
        curve_process(),
        McTimeSteps::Total(20),
        McAccuracy::Tolerance {
            tolerance: 2.0,
            max_samples: None,
        },
    )
    .unwrap()
    .with_brownian_bridge(true)
    .with_antithetic_variate(true)
    .with_seed(3)
    .calculate(&short)
    .unwrap();
    assert!(close(results.variance().unwrap(), 0.03876886792452866));
    assert!(close(results.value, -0.86614222910104466));
    let results = McVarianceSwapEngine::<LowDiscrepancy>::new(
        curve_process(),
        McTimeSteps::Total(10),
        McAccuracy::Samples(511),
    )
    .unwrap()
    .with_seed(3)
    .calculate(&short)
    .unwrap();
    assert!(close(results.variance().unwrap(), 0.036971698113207267));
    assert!(close(results.value, -0.68862733437936541));
    assert_eq!(results.error_estimate, None);

    let mut matrix = Matrix::zeros(5, 3);
    for i in 0..5 {
        for j in 0..3 {
            #[expect(clippy::cast_precision_loss, reason = "small indices")]
            let (x, y) = (i as Real, j as Real);
            matrix[(i, j)] = 0.2 + 0.04 * (2.0 - x).abs() + 0.01 * y;
        }
    }
    let smile = BlackVarianceSurface::new(
        today(),
        null_calendar(),
        &[60, 120, 240].map(|d| today() + d),
        vec![70.0, 85.0, 100.0, 115.0, 130.0],
        &matrix,
        dc(),
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
    )
    .unwrap();
    let swap = VarianceSwap::new(Position::Long, 0.05, 1000.0, today(), today() + 180).unwrap();
    let results = McVarianceSwapEngine::<PseudoRandom>::new(
        process(0.01, 0.03, Arc::new(smile)),
        McTimeSteps::Total(30),
        McAccuracy::Samples(500),
    )
    .unwrap()
    .with_seed(11)
    .calculate(&swap)
    .unwrap();
    // the smile's Dupire local vol rounds differently: 8e-12 relative
    let near = |calculated: Real, expected: Real| (calculated / expected - 1.0).abs() <= 1e-10;
    assert!(near(results.variance().unwrap(), 0.078364916633557685));
    assert!(near(results.value, 27.948360265341634));
    assert!(near(results.error_estimate.unwrap(), 1.430084266494438));
}

fn err<T: std::fmt::Debug>(result: rustingale_core::Result<T>) -> String {
    result.unwrap_err().to_string()
}

/// The constructors' checks; a swap expires on its maturity.
#[test]
fn construction_errors() {
    let maturity = today() + 90;
    assert!(
        err(VarianceSwap::new(
            Position::Long,
            0.0,
            1.0,
            today(),
            maturity
        ))
        .contains("negative or null strike given")
    );
    assert!(
        err(VarianceSwap::new(
            Position::Long,
            0.04,
            0.0,
            today(),
            maturity
        ))
        .contains("negative or null notional given")
    );
    let swap = VarianceSwap::new(Position::Short, 0.04, 10.0, today() - 5, maturity).unwrap();
    assert_eq!(swap.position(), Position::Short);
    assert_eq!((swap.strike(), swap.notional()), (0.04, 10.0));
    assert_eq!(
        (swap.start_date(), swap.maturity_date()),
        (today() - 5, maturity)
    );
    assert!(!swap.is_expired(maturity - 1).unwrap());
    assert!(swap.is_expired(maturity).unwrap());

    let vol = || Arc::new(BlackConstantVol::new(today(), null_calendar(), 0.2, dc()));
    let engine = |calls: Vec<Real>, puts: Vec<Real>| {
        ReplicatingVarianceSwapEngine::new(process(0.0, 0.05, vol()), 5.0, calls, puts)
    };
    assert!(err(engine(vec![], vec![100.0])).contains("no strike(s) given"));
    assert!(err(engine(vec![100.0], vec![])).contains("no strike(s) given"));
    assert!(err(engine(vec![100.0], vec![0.0, 100.0])).contains("min put strike must be positive"));
    assert!(err(engine(vec![100.0], vec![5.0, 100.0])).contains("min put strike must exceed dk"));
    assert!(
        err(engine(vec![105.0], vec![50.0, 100.0])).contains("min call and max put strikes differ")
    );
    assert!(engine(vec![100.0], vec![5.1, 100.0]).is_ok());
    assert!(
        err(McVarianceSwapEngine::<LowDiscrepancy>::new(
            process(0.0, 0.05, vol()),
            McTimeSteps::Total(10),
            McAccuracy::Tolerance {
                tolerance: 1e-3,
                max_samples: None
            },
        ))
        .contains("does not allow an error estimate")
    );
}

/// A swap maturing today has expired: worth nothing, with no variance.
#[test]
fn expired_swaps() {
    let swap = VarianceSwap::new(Position::Long, 0.04, 50000.0, today() - 90, today()).unwrap();
    let mc = McVarianceSwapEngine::<PseudoRandom>::new(
        curve_process(),
        McTimeSteps::Total(10),
        McAccuracy::Samples(10),
    )
    .unwrap();
    for results in [
        dkz_engine(today() + 90).calculate(&swap).unwrap(),
        mc.calculate(&swap).unwrap(),
    ] {
        assert_eq!(results.value, 0.0);
        assert_eq!(results.npv(), 0.0);
        assert_eq!(results.variance, None);
        assert!(err(results.variance()).contains("result not available"));
    }
}
