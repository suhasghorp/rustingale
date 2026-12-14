//! Port of QuantLib `test-suite/perpetualfutures.cpp`.
//!
//! C++ prices on `Date::todaysDate()`; here on 8 December 2026, the date
//! QuantLib's values below were computed on.

use std::sync::Arc;

use rustingale_core::{Quote, Rate, Real, SimpleQuote, Spread, Time};
use rustingale_engines::{DiscountingPerpetualFuturesEngine, FundingInterpolation};
use rustingale_instruments::{
    Instrument, PerpetualFutures, PerpetualFuturesFundingType, PerpetualFuturesPayoffType,
    PricingEngine,
};
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeUnit};

use PerpetualFuturesFundingType::{FundingWithCurrentSpot, FundingWithPreviousSpot};
use PerpetualFuturesPayoffType::{Inverse, Linear, Quanto};

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn dc() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn flat(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, dc()).unwrap())
}

struct Case {
    payoff: PerpetualFuturesPayoffType,
    funding: PerpetualFuturesFundingType,
    frequency: Period,
    s: Real,
    r: Rate,
    q: Rate,
    times: Vec<Time>,
    k: Vec<Rate>,
    i_diff: Vec<Spread>,
    interpolation: FundingInterpolation,
}

impl Case {
    fn constant(
        payoff: PerpetualFuturesPayoffType,
        funding: PerpetualFuturesFundingType,
        frequency: Period,
        k: Rate,
        i_diff: Spread,
    ) -> Self {
        Self {
            payoff,
            funding,
            frequency,
            s: 10000.0,
            r: 0.04,
            q: 0.02,
            times: vec![0.0],
            k: vec![k],
            i_diff: vec![i_diff],
            interpolation: FundingInterpolation::PiecewiseConstant,
        }
    }

    fn trade(&self) -> PerpetualFutures {
        PerpetualFutures::new(self.payoff)
            .with_funding_type(self.funding)
            .with_funding_frequency(self.frequency)
            .with_calendar(Calendar::new(NullCalendar::new()))
            .with_day_counter(dc())
    }

    fn engine(&self) -> DiscountingPerpetualFuturesEngine {
        let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(self.s));
        DiscountingPerpetualFuturesEngine::new(
            flat(self.r),
            flat(self.q),
            spot,
            self.times.clone(),
            self.k.clone(),
            self.i_diff.clone(),
            today(),
        )
        .unwrap()
        .with_funding_interpolation(self.interpolation)
    }

    fn npv(&self) -> Real {
        self.engine().calculate(&self.trade()).unwrap().value
    }
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

/// The analytic values of Ackerer, Hugonnier and Jermann (2024) for
/// constant parameters: equation (12), the end of section 3, and
/// propositions 2 to 4.
fn analytic(case: &Case) -> Real {
    let (s, r, q, k, i) = (case.s, case.r, case.q, case.k[0], case.i_diff[0]);
    let dt = match case.frequency.units() {
        TimeUnit::Years => Real::from(case.frequency.length()),
        TimeUnit::Months => Real::from(case.frequency.length()) / 12.0,
        unit => panic!("unexpected unit {unit:?}"),
    };
    let (er, eq) = ((r * dt).exp(), (q * dt).exp());
    if case.frequency.length() > 0 {
        match (case.payoff, case.funding) {
            (Linear, FundingWithPreviousSpot) => s * (k - i) * eq / (eq - er + k * eq),
            (Linear, FundingWithCurrentSpot) => s * (k - i) * er / (eq - er + k * er),
            (Inverse, FundingWithPreviousSpot) => s * (er - eq + k * er) / (k - i) / er,
            (Inverse, FundingWithCurrentSpot) => s * (er - eq + k * eq) / (k - i) / eq,
            (Quanto, _) => unreachable!(),
        }
    } else {
        match case.payoff {
            Linear => s * (k - i) / (q - r + k),
            Inverse => s * (r - q + k) / (k - i),
            Quanto => unreachable!(),
        }
    }
}

/// C++ `testPerpetualFuturesValues`: discrete and continuous funding
/// against the analytic forms, and against QuantLib's values.
#[test]
fn test_perpetual_futures_values() {
    let cases = [
        (
            Case::constant(Linear, FundingWithPreviousSpot, months(3), 0.01, 0.005),
            10025.104585107936,
        ),
        (
            Case::constant(Linear, FundingWithCurrentSpot, months(3), 0.01, 0.005),
            9975.1037517583845,
        ),
        (
            Case::constant(Inverse, FundingWithPreviousSpot, months(3), 0.01, 0.005),
            29975.041614645372,
        ),
        (
            Case::constant(Inverse, FundingWithCurrentSpot, months(3), 0.01, 0.005),
            30025.041718812423,
        ),
        (
            Case::constant(Linear, FundingWithPreviousSpot, months(3), 0.01, 0.005),
            10025.104585107936,
        ),
        // continuous funding
        (
            Case::constant(Linear, FundingWithPreviousSpot, months(0), 0.2, 0.005),
            10833.334902393559,
        ),
        (
            Case::constant(Inverse, FundingWithPreviousSpot, months(0), 0.2, 0.005),
            11282.048841016982,
        ),
    ];
    for (case, quantlib) in &cases {
        let calculated = case.npv();
        let expected = analytic(case);
        let what = format!("{} {} every {}", case.payoff, case.funding, case.frequency);
        let error = (calculated / expected - 1.0).abs();
        assert!(
            error <= 1e-6,
            "{what}: {calculated} vs analytic {expected}, error {error:e}"
        );
        assert!(
            ((calculated - quantlib) / quantlib).abs() <= 1e-10,
            "{what}: {calculated} vs QuantLib {quantlib}"
        );
    }
}

/// Other frequencies, and funding curves under each interpolation
/// (Rust-only), against QuantLib's values.
#[test]
fn test_against_quantlib() {
    let hours = Period::new(8, TimeUnit::Hours);
    let day = Period::new(1, TimeUnit::Days);
    let week = Period::new(1, TimeUnit::Weeks);
    let year = Period::new(1, TimeUnit::Years);
    let mut cases = vec![
        (
            Case::constant(Linear, FundingWithCurrentSpot, hours, 0.0001, 0.00002),
            9786.1412984127892,
        ),
        (
            Case::constant(Inverse, FundingWithPreviousSpot, day, 0.001, 0.0001),
            11719.472688147913,
        ),
        (
            Case::constant(Linear, FundingWithCurrentSpot, week, 0.002, 0.0005),
            9277.683704893323,
        ),
        (
            Case::constant(Linear, FundingWithPreviousSpot, year, 0.05, 0.01),
            13423.422407429482,
        ),
    ];
    let curves = [
        (
            FundingInterpolation::PiecewiseConstant,
            9956.1169433544619,
            15800.306634761215,
        ),
        (
            FundingInterpolation::Linear,
            10296.56528611771,
            16754.079153776729,
        ),
        (
            FundingInterpolation::CubicSpline,
            6599.305806763391,
            17393.158917092027,
        ),
    ];
    for (interpolation, quarterly, monthly) in curves {
        for (payoff, funding, frequency, quantlib) in [
            (Linear, FundingWithCurrentSpot, months(3), quarterly),
            (Inverse, FundingWithPreviousSpot, months(1), monthly),
        ] {
            let mut case = Case::constant(payoff, funding, frequency, 0.0, 0.0);
            case.times = vec![0.0, 1.0, 3.0, 10.0];
            case.k = vec![0.01, 0.012, 0.015, 0.02];
            case.i_diff = vec![0.005, 0.004, 0.006, 0.005];
            case.interpolation = interpolation;
            cases.push((case, quantlib));
        }
    }
    for (case, quantlib) in &cases {
        let calculated = case.npv();
        assert!(
            ((calculated - quantlib) / quantlib).abs() <= 1e-10,
            "{} {} every {} ({:?}): {calculated} vs QuantLib {quantlib}",
            case.payoff,
            case.funding,
            case.frequency,
            case.interpolation
        );
    }
}

/// Funding every few minutes, seconds, milliseconds and microseconds
/// (Rust-only), summed over a short horizon, against QuantLib's values.
#[test]
fn test_sub_hour_funding_against_quantlib() {
    let cases = [
        (
            Linear,
            FundingWithCurrentSpot,
            Period::new(30, TimeUnit::Minutes),
            0.5,
            1e-5,
            2e-6,
            9030.9271708474298,
        ),
        (
            Inverse,
            FundingWithPreviousSpot,
            Period::new(45, TimeUnit::Seconds),
            0.01,
            1e-6,
            2e-7,
            12856.735154609361,
        ),
        (
            Linear,
            FundingWithPreviousSpot,
            Period::new(250, TimeUnit::Milliseconds),
            1e-4,
            1e-7,
            2e-8,
            8012.7040542362338,
        ),
        (
            Inverse,
            FundingWithCurrentSpot,
            Period::new(700, TimeUnit::Microseconds),
            1e-6,
            1e-7,
            2e-8,
            12500.055505554143,
        ),
    ];
    for (payoff, funding, frequency, max_t, k, i_diff, quantlib) in cases {
        let case = Case::constant(payoff, funding, frequency, k, i_diff);
        let calculated = case
            .engine()
            .with_max_t(max_t)
            .calculate(&case.trade())
            .unwrap()
            .value;
        assert!(
            ((calculated - quantlib) / quantlib).abs() <= 1e-10,
            "{payoff} {funding} every {frequency}: {calculated} vs QuantLib {quantlib}"
        );
    }
}

/// The instrument's defaults and the engine's checks (Rust-only).
#[test]
fn test_defaults_and_errors() {
    let trade = PerpetualFutures::new(Linear);
    assert_eq!(trade.funding_type(), FundingWithCurrentSpot);
    assert_eq!(trade.funding_frequency(), Period::new(8, TimeUnit::Hours));
    assert!(!trade.is_expired(today()).unwrap());
    // C++'s enum names
    let names: Vec<String> = [Linear, Inverse, Quanto]
        .iter()
        .map(ToString::to_string)
        .chain(
            [FundingWithPreviousSpot, FundingWithCurrentSpot]
                .iter()
                .map(ToString::to_string),
        )
        .collect();
    assert_eq!(
        names,
        [
            "Linear",
            "Inverse",
            "Quanto",
            "FundingWithPreviousSpot",
            "FundingWithCurrentSpot"
        ]
    );

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let engine = |t: Vec<Time>, k: Vec<Rate>, i: Vec<Spread>| {
        DiscountingPerpetualFuturesEngine::new(
            flat(0.04),
            flat(0.02),
            Arc::clone(&spot),
            t,
            k,
            i,
            today(),
        )
    };
    for (t, k, i, message) in [
        (vec![], vec![0.01], vec![0.0], "fundingTimes is empty"),
        (vec![0.0], vec![], vec![0.0], "fundingRates is empty"),
        (vec![0.0], vec![0.01], vec![], "interestRateDiffs is empty"),
        (
            vec![0.0, 1.0],
            vec![0.01],
            vec![0.0],
            "fundingTimes and fundingRates must have the same size",
        ),
        (
            vec![0.0],
            vec![0.01],
            vec![0.0, 0.0],
            "fundingTimes and interestRateDiffs must have the same size",
        ),
    ] {
        let error = engine(t, k, i).unwrap_err().to_string();
        assert!(error.contains(message), "{error}");
    }

    let engine = engine(vec![0.0], vec![0.01], vec![0.0]).unwrap();
    let error = engine
        .calculate(&PerpetualFutures::new(Quanto))
        .unwrap_err()
        .to_string();
    assert!(
        error.contains("Only Linear and Inverse payoffs are supported"),
        "{error}"
    );

    let negative = DiscountingPerpetualFuturesEngine::new(
        flat(0.04),
        flat(0.02),
        Arc::clone(&spot),
        vec![0.0],
        vec![-0.01],
        vec![0.0],
        today(),
    )
    .unwrap();
    let error = negative.calculate(&trade).unwrap_err().to_string();
    assert!(
        error.contains("fundingRate at max time is negative"),
        "{error}"
    );
}

/// Continuous funding on a funding curve (Rust-only), against QuantLib's
/// values; past the last funding time, the funding rate is extrapolated
/// flat. Backward-flat funding with a linear payoff is left out: its
/// integral diverges, and neither library converges.
#[test]
fn test_continuous_funding_curve_against_quantlib() {
    let cases = [
        (
            FundingInterpolation::PiecewiseConstant,
            Inverse,
            27513.318932894199,
        ),
        (FundingInterpolation::Linear, Linear, 36908.358436558527),
        (FundingInterpolation::Linear, Inverse, 16423.10867237582),
        (
            FundingInterpolation::CubicSpline,
            Linear,
            -150742.97282418818,
        ),
        (
            FundingInterpolation::CubicSpline,
            Inverse,
            -5612.0354659188088,
        ),
    ];
    for (interpolation, payoff, quantlib) in cases {
        let mut case = Case::constant(
            payoff,
            FundingWithCurrentSpot,
            Period::new(0, TimeUnit::Days),
            0.0,
            0.0,
        );
        case.times = vec![0.0, 1.0, 3.0, 10.0];
        case.k = vec![0.01, 0.012, 0.015, 0.02];
        case.i_diff = vec![0.005, 0.004, 0.006, 0.005];
        case.interpolation = interpolation;
        let calculated = case.npv();
        assert!(
            ((calculated - quantlib) / quantlib).abs() <= 1e-10,
            "{payoff} continuous ({interpolation:?}): {calculated} vs QuantLib {quantlib}"
        );
    }
}
