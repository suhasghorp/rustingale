//! Port of QuantLib `test-suite/basketoption.cpp` (increments 1 and 2: the
//! basket option, the two-asset analytic engines and the Monte Carlo ones).
//!
//! Besides C++'s checks, values are checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44.

use std::sync::Arc;

use rustingale_core::{CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    BjerksundStenslandSpreadEngine, KirkEngine, McAccuracy, McAmericanBasketEngine,
    McEuropeanBasketEngine, McTimeSteps, OperatorSplittingSpreadEngine, PearsonSpreadEngine,
    SplittingOrder, StulzEngine,
};
use rustingale_instruments::{BasketOption, BasketPayoff, OptionResults, PricingEngine};
use rustingale_math::Matrix;
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_methods::montecarlo::PolynomialType;
use rustingale_models::processes::{BlackProcess, GeneralizedBlackScholesProcess};
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, year_fraction_to_date};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use BasketKind::{Max, Min, Spread};
use OptionType::{Call, Put};

/// Agreement with QuantLib 1.44's values of the closed-form engines.
const TOLERANCE: Real = 1e-13;

/// C++ `100 * QL_EPSILON`.
const HUNDRED_EPSILON: Real = 100.0 * Real::EPSILON;

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat_rate(reference: Date, rate: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, dc.clone()).unwrap())
}

fn flat_vol(reference: Date, vol: Real, dc: &DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        reference,
        Calendar::new(NullCalendar::new()),
        vol,
        dc.clone(),
    ))
}

/// A Black-Scholes-Merton process on flat curves.
fn bsm(
    reference: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            flat_rate(reference, q, dc),
            flat_rate(reference, r, dc),
            flat_vol(reference, v, dc),
        )
        .unwrap(),
    )
}

/// A Black process on forward `f` discounted by `r`.
fn black(
    f: Real,
    r: &Arc<dyn YieldTermStructure>,
    v: Arc<BlackConstantVol>,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        BlackProcess::with_constant_vol(SimpleQuote::new(f).into_arc(), Arc::clone(r), v)
            .unwrap()
            .into_inner(),
    )
}

fn spread_option(option_type: OptionType, strike: Real, maturity: Date) -> BasketOption {
    BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(option_type, strike)),
        Exercise::european(maturity),
    )
}

fn value(
    engine: &impl PricingEngine<BasketOption, Results = OptionResults>,
    option: &BasketOption,
) -> Real {
    engine.calculate(option).unwrap().value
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

#[derive(Clone, Copy, Debug)]
enum BasketKind {
    Min,
    Max,
    Spread,
}

/// A row of C++ `testEuroTwoValues`.
type EuroTwoCase = (
    BasketKind,
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

/// C++ `testEuroTwoValues`' data: `(basket, type, strike, s1, s2, q1, q2,
/// r, t, v1, v2, rho, published, tolerance, QuantLib 1.44's value)`.
#[rustfmt::skip]
const EURO_TWO_VALUES: [EuroTwoCase; 57] = [
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 10.898, 1.0e-3, 10.897355401531692),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 8.483, 1.0e-3, 8.482457344427349),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 6.844, 1.0e-3, 6.8433171091418066),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 5.531, 1.0e-3, 5.5303952760556889),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 4.413, 1.0e-3, 4.4124993732380364),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.70, 0.00, 4.981, 1.0e-3, 4.9809331164167752),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.30, 0.00, 4.159, 1.0e-3, 4.1588022861533789),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.10, 0.00, 2.597, 1.0e-3, 2.596973113286499),
    (Min, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.50, 0.10, 0.50, 4.030, 1.0e-3, 4.0297557464824001),
    (Max, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 17.565, 1.0e-3, 17.565154170439996),
    (Max, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 19.980, 1.0e-3, 19.980052227544341),
    (Max, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 21.619, 1.0e-3, 21.619192462829883),
    (Max, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 22.932, 1.0e-3, 22.932114295916001),
    (Max, Call, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 24.049, 1.1e-3, 24.050010198733652),
    (Max, Call, 100.0, 80.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 16.508, 1.0e-3, 16.508005764800764),
    (Max, Call, 100.0, 80.0, 80.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 8.049, 1.0e-3, 8.0493512666324278),
    (Max, Call, 100.0, 80.0, 120.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 30.141, 1.0e-3, 30.141206398319284),
    (Max, Call, 100.0, 120.0, 120.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 42.889, 1.0e-3, 42.889683659171446),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 11.369, 1.0e-3, 11.368658628987584),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 12.856, 1.0e-3, 12.855164007434784),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 13.890, 1.0e-3, 13.889798033261698),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 14.741, 1.0e-3, 14.740388361201727),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 15.485, 1.0e-3, 15.484828608610913),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 0.50, 0.30, 0.30, 0.10, 11.893, 1.0e-3, 11.892146956176706),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 0.25, 0.30, 0.30, 0.10, 8.881, 1.0e-3, 8.8801103023877932),
    (Min, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 2.00, 0.30, 0.30, 0.10, 19.268, 1.0e-3, 19.26740055391824),
    (Max, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.90, 7.339, 1.0e-3, 7.3397358431268884),
    (Max, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.70, 5.853, 1.0e-3, 5.8532304646796902),
    (Max, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.50, 4.818, 1.0e-3, 4.8185964388527758),
    (Max, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.30, 3.967, 1.1e-3, 3.9680061109127465),
    (Max, Put, 100.0, 100.0, 100.0, 0.00, 0.00, 0.05, 1.00, 0.30, 0.30, 0.10, 3.223, 1.0e-3, 3.2235658635035591),
    (Min, Call, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 4.8177, 1.0e-4, 4.8176659662013028),
    (Max, Call, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 11.6323, 1.0e-4, 11.632288844192878),
    (Min, Put, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 2.0376, 1.0e-4, 2.0375945312199795),
    (Max, Put, 98.0, 100.0, 105.0, 0.00, 0.00, 0.05, 0.50, 0.11, 0.16, 0.63, 0.5731, 1.0e-4, 0.57310303672738172),
    (Min, Call, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 2.9340, 1.0e-4, 2.9339407351702183),
    (Min, Put, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 3.5224, 1.0e-4, 3.5223722235051089),
    (Max, Call, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 8.0701, 1.0e-4, 8.0700771849680741),
    (Max, Put, 98.0, 100.0, 105.0, 0.06, 0.09, 0.05, 0.50, 0.11, 0.16, 0.63, 1.2181, 1.0e-4, 1.218099506860046),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, -0.5, 4.7530, 1.0e-3, 4.7530063039990846),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, 0.0, 3.7970, 1.0e-3, 3.7969603208891352),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.20, 0.5, 2.5537, 1.0e-3, 2.5536889154032991),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, -0.5, 5.4275, 1.0e-3, 5.4274921434688563),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, 0.0, 4.3712, 1.0e-3, 4.3712369692347544),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.25, 0.20, 0.5, 3.0086, 1.0e-3, 3.0086358565326123),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, -0.5, 5.4061, 1.0e-3, 5.4060793962259668),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, 0.0, 4.3451, 1.0e-3, 4.345132483112021),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.1, 0.20, 0.25, 0.5, 2.9723, 1.0e-3, 2.9722588756292669),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, -0.5, 10.7517, 1.0e-3, 10.751720130912309),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, 0.0, 8.7020, 1.0e-3, 8.7019835053709524),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.20, 0.5, 6.0257, 1.0e-3, 6.0257240150869267),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, -0.5, 12.1941, 1.0e-3, 12.194086713526675),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, 0.0, 9.9340, 1.0e-3, 9.9339711920694995),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.25, 0.20, 0.5, 7.0067, 1.0e-3, 7.0067151608995095),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, -0.5, 12.1483, 1.0e-3, 12.148342920898418),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, 0.0, 9.8780, 1.0e-3, 9.8780194567164106),
    (Spread, Call, 3.0, 122.0, 120.0, 0.0, 0.0, 0.10, 0.5, 0.20, 0.25, 0.5, 6.9284, 1.0e-3, 6.9283566868798268),
];

/// C++ `testEuroTwoValues` with the analytic engines: Stulz for the min and
/// max baskets, Kirk for the spreads (on futures). Its FD and Monte Carlo
/// checks come with those engines.
#[test]
fn test_euro_two_values() {
    let dc = a360();
    for (
        basket,
        option_type,
        strike,
        s1,
        s2,
        q1,
        q2,
        r,
        t,
        v1,
        v2,
        rho,
        expected,
        tolerance,
        quantlib,
    ) in EURO_TWO_VALUES
    {
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let exercise = Exercise::european(today() + (t * 360.0).round() as i32);
        let case = format!(
            "{basket:?} {option_type:?} K={strike} s=({s1},{s2}) q=({q1},{q2}) t={t} v=({v1},{v2}) rho={rho}"
        );
        let calculated = match basket {
            Min | Max => {
                let engine = StulzEngine::new(
                    bsm(today(), s1, q1, r, v1, &dc),
                    bsm(today(), s2, q2, r, v2, &dc),
                    rho,
                );
                let payoff = match basket {
                    Min => BasketPayoff::min(payoff),
                    _ => BasketPayoff::max(payoff),
                };
                value(&engine, &BasketOption::new(payoff, exercise))
            }
            Spread => {
                let r = flat_rate(today(), r, &dc);
                let engine = KirkEngine::new(
                    black(s1, &r, flat_vol(today(), v1, &dc)),
                    black(s2, &r, flat_vol(today(), v2, &dc)),
                    rho,
                );
                value(
                    &engine,
                    &BasketOption::new(BasketPayoff::spread(payoff), exercise),
                )
            }
        };
        assert_close(&case, calculated, expected, tolerance);
        assert_rel(
            &format!("{case} vs QuantLib"),
            calculated,
            quantlib,
            TOLERANCE,
        );
    }
}

/// C++ `testBjerksundStenslandSpreadEngine`: PyFENG's put, and call-put
/// parity.
#[test]
fn test_bjerksund_stensland_spread_engine() {
    let dc = a365();
    let today = Date::new(1, Month::March, 2024).unwrap();
    let maturity = today + Period::new(12, TimeUnit::Months);
    let r = flat_rate(today, 0.05, &dc);
    let (f1, f2, strike) = (100.0, 110.0, 5.0);
    let engine = BjerksundStenslandSpreadEngine::new(
        black(f1, &r, flat_vol(today, 0.25, &dc)),
        black(f2, &r, flat_vol(today, 0.35, &dc)),
        0.75,
    );
    let call = value(&engine, &spread_option(Call, strike, maturity));
    let put = value(&engine, &spread_option(Put, strike, maturity));
    assert_close("put", put, 17.850_835_947_276_213, HUNDRED_EPSILON);
    let fwd = (call - put) / r.discount(maturity, false).unwrap();
    assert_close("call-put parity", fwd, f1 - f2 - strike, HUNDRED_EPSILON);
}

/// C++ `testOperatorSplittingSpreadEngine`: Lo's first- and second-order
/// values.
#[test]
fn test_operator_splitting_spread_engine() {
    let dc = a365();
    let today = Date::new(1, Month::March, 2025).unwrap();
    let maturity = year_fraction_to_date(&dc, today, 1.0);
    let r = flat_rate(today, 0.05, &dc);
    let df = r.discount(maturity, false).unwrap();
    let dq1 = flat_rate(today, 0.03, &dc)
        .discount(maturity, false)
        .unwrap();
    let dq2 = flat_rate(today, 0.02, &dc)
        .discount(maturity, false)
        .unwrap();
    let p1 = black(110.0 * dq1 / df, &r, flat_vol(today, 0.3, &dc));
    let p2 = black(90.0 * dq2 / df, &r, flat_vol(today, 0.2, &dc));
    let option = spread_option(Call, 20.0, maturity);
    #[rustfmt::skip]
    let cases = [
        (-0.9, 18.9323, 18.9361), (-0.7, 18.0092, 18.012), (-0.5, 17.0325, 17.0344),
        (-0.4, 16.5211, 16.5227), (-0.3, 15.9925, 15.9937), (-0.2, 15.4449, 15.4458),
        (-0.1, 14.8762, 14.8768), (0.0, 14.284, 14.2843), (0.1, 13.6651, 13.6654),
        (0.2, 13.016, 13.0161), (0.3, 12.3319, 12.3319), (0.4, 11.6067, 11.6067),
        (0.5, 10.8323, 10.8323), (0.7, 9.0863, 9.0862), (0.9, 6.9148, 6.9134),
    ];
    for (rho, first, second) in cases {
        let engine = |order| {
            OperatorSplittingSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), rho, order)
        };
        assert_close(
            &format!("rho={rho} first"),
            value(&engine(SplittingOrder::First), &option),
            first,
            1e-4,
        );
        assert_close(
            &format!("rho={rho} second"),
            value(&engine(SplittingOrder::Second), &option),
            second,
            5e-4,
        );
    }
}

/// C++ `testStrangSplittingSpreadEngineVsMathematica`: Kirk and both
/// orders against Mathematica, to 100 epsilon relative.
#[test]
fn test_strang_splitting_spread_engine_vs_mathematica() {
    let dc = a365();
    let today = Date::new(27, Month::May, 2024).unwrap();
    let r = flat_rate(today, 0.05, &dc);
    #[rustfmt::skip]
    let cases: [(Real, Real, Real, Real, Real, Real, Real); 15] = [
        (5.0, 20.0, 0.1, 0.6, 15.395_209_568_863_49, 15.396_411_791_907_07, 15.419_922_127_066_43),
        (10., 20.0, 0.1, 0.6, 22.915_371_362_581_91, 22.894_801_152_643_37, 22.959_195_109_283_65),
        (20., 20.0, 0.1, 0.6, 33.698_590_185_697_40, 33.596_979_494_814_67, 33.735_825_019_038_48),
        (1.0, 20.0, 0.3, 0.6, 10.975_171_115_780_4, 10.976_621_520_281_16, 10.976_613_218_145_79),
        (2.0, 20.0, 0.3, 0.6, 15.688_960_637_587_23, 15.692_774_614_806_88, 15.692_754_976_170_36),
        (3.0, 20.0, 0.3, 0.6, 19.331_102_758_162_26, 19.337_606_456_379_10, 19.337_581_238_617_56),
        (4.0, 20.0, 0.3, 0.6, 22.401_854_791_006_72, 22.411_134_520_939_83, 22.411_116_791_311_22),
        (5.0, 20.0, 0.3, 0.6, 25.097_378_482_351_37, 25.109_379_225_361_18, 25.109_388_190_576_36),
        (1.0, 10.0, 0.3, 0.6, 16.104_470_078_032_42, 16.104_943_447_854_43, 16.104_946_581_346_60),
        (1.0, 40.0, 0.3, 0.6, 4.657_519_189_575_983, 4.657_079_657_030_094, 4.656_973_008_981_588),
        (1.0, 60.0, 0.3, 0.6, 1.837_359_067_901_817, 1.831_230_481_909_945, 1.831_241_843_743_509),
        (1.0, 20.0, 0.5, 0.6, 18.798_384_472_148_84, 18.796_747_353_370_80, 18.796_545_518_253_91),
        (1.0, 20.0, 0.3, -0.9, 20.171_121_228_746_86, 20.147_803_674_195_82, 20.151_513_481_491_47),
        (1.0, 20.0, 0.3, 0.0, 15.380_362_081_574_81, 15.376_970_523_498_19, 15.377_281_799_789_61),
        (2.0, 20.0, 0.3, -0.5, 25.808_476_269_311_09, 25.773_234_350_099_42, 25.778_105_502_136_40),
    ];
    for (t, strike, vol1, rho, kirk, first, second) in cases {
        let maturity = year_fraction_to_date(&dc, today, t);
        let dr = r.discount(maturity, false).unwrap();
        let p1 = black(110.0 / dr, &r, flat_vol(today, vol1, &dc));
        let p2 = black(90.0 / dr, &r, flat_vol(today, 0.2, &dc));
        let option = spread_option(Call, strike, maturity);
        let case = format!("T={t} K={strike} vol1={vol1} rho={rho}");
        let os = |order| {
            OperatorSplittingSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), rho, order)
        };
        let kirk_engine = KirkEngine::new(Arc::clone(&p1), Arc::clone(&p2), rho);
        assert_close(
            &format!("{case} Kirk"),
            value(&kirk_engine, &option),
            kirk,
            HUNDRED_EPSILON * kirk,
        );
        assert_close(
            &format!("{case} first"),
            value(&os(SplittingOrder::First), &option),
            first,
            HUNDRED_EPSILON * first,
        );
        assert_close(
            &format!("{case} second"),
            value(&os(SplittingOrder::Second), &option),
            second,
            HUNDRED_EPSILON * second,
        );
    }
}

/// C++ `testNoDivByZeroOperatorSplitting`: where the Kirk dynamics vanish
/// the second-order term takes its limit, between its neighbours.
#[test]
fn test_no_div_by_zero_operator_splitting() {
    let dc = a365();
    let today = Date::new(5, Month::December, 2024).unwrap();
    let maturity = today + Period::new(18, TimeUnit::Months);
    let process = |spot: Real, vol: Real| bsm(today, spot, 0.0, 0.0, vol, &dc);
    let option = spread_option(Put, 50.0, maturity);
    let npv = |vol: Real| {
        let engine = OperatorSplittingSpreadEngine::new(
            process(160.0, 0.25 * 3.0),
            process(100.0, vol * 150.0 / 100.0),
            1.0 / 3.0,
            SplittingOrder::Second,
        );
        value(&engine, &option)
    };
    let eps = 1e-5;
    let expected = f64::midpoint(npv(0.25 + eps), npv(0.25 - eps));
    let calculated = npv(0.25);
    assert!(!calculated.is_nan());
    assert_close("at the limit", calculated, expected, 5e-8);

    // Rust-only: the limit branch against QuantLib 1.44 itself, on two
    // markets where `rho * vol1` equals Kirk's `vol2 * F2 / (F2 + K)`, and
    // one away from the limit; `(s1, v1, s2, v2, rho, K, put, call)`.
    let cases: [[Real; 8]; 3] = [
        [
            160.0,
            0.75,
            100.0,
            0.375,
            1.0 / 3.0,
            50.0,
            47.071_751_957_326_789,
            57.071_751_957_326_789,
        ],
        [
            120.0,
            0.6,
            100.0,
            0.36,
            0.5,
            20.0,
            29.959_630_275_770_721,
            29.959_630_275_770_721,
        ],
        [
            90.0,
            0.4,
            100.0,
            0.2,
            0.75,
            50.0,
            61.806_745_494_333_938,
            1.806_745_494_333_938_7,
        ],
    ];
    for [s1, v1, s2, v2, rho, strike, put, call] in cases {
        let engine = OperatorSplittingSpreadEngine::new(
            process(s1, v1),
            process(s2, v2),
            rho,
            SplittingOrder::Second,
        );
        for (option_type, expected) in [(Put, put), (Call, call)] {
            let option = spread_option(option_type, strike, maturity);
            assert_rel(
                &format!("{option_type:?} s1 {s1} K {strike}"),
                value(&engine, &option),
                expected,
                1e-12,
            );
        }
    }
}

/// C++ `testPearsonSpreadEngine`: call-put parity, and the exchange option
/// against Bjerksund-Stensland.
#[test]
fn test_pearson_spread_engine() {
    let dc = a365();
    let today = Date::new(1, Month::March, 2025).unwrap();
    let maturity = today + Period::new(12, TimeUnit::Months);
    let r = flat_rate(today, 0.05, &dc);
    let (f1, f2, strike) = (100.0, 110.0, 5.0);
    let (p1, p2) = (
        black(f1, &r, flat_vol(today, 0.25, &dc)),
        black(f2, &r, flat_vol(today, 0.35, &dc)),
    );
    let engine = PearsonSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.75);
    let call = value(&engine, &spread_option(Call, strike, maturity));
    let put = value(&engine, &spread_option(Put, strike, maturity));
    let fwd = (call - put) / r.discount(maturity, false).unwrap();
    assert_close("call-put parity", fwd, f1 - f2 - strike, 1e-10);
    let exchange = spread_option(Call, 0.0, maturity);
    let bs = BjerksundStenslandSpreadEngine::new(p1, p2, 0.75);
    assert_close(
        "exchange option",
        value(&engine, &exchange),
        value(&bs, &exchange),
        1e-6,
    );
}

/// QuantLib 1.44's `[Kirk, Bjerksund-Stensland, Pearson, first-order,
/// second-order]` on forwards 100 and 110 (vols 25% and 35%, r 5%, a year),
/// for calls then puts, strikes -20, 0 and 5, correlations -0.5, 0, 0.75.
#[rustfmt::skip]
const SPREAD_QUANTLIB: [[Real; 5]; 18] = [
    [26.169582899049658, 26.151380593511981, 26.157541480462861, 26.229288623628189, 26.180703836248735],
    [22.827210343602069, 22.781232823054747, 22.787578172932104, 22.846687001324277, 22.805496181869756],
    [15.905086818194469, 15.777930170153253, 15.787756629404262, 15.836471053457045, 15.800812526710345],
    [16.144138831320749, 16.144138831320753, 16.144138831320589, 16.144138831320745, 16.144138831320745],
    [12.660157560820224, 12.660157560820227, 12.660157560826514, 12.66015756082022, 12.66015756082022],
    [5.2250586514962682, 5.2250586514962754, 5.2250586514962976, 5.2250586514962754, 5.2250586514962754],
    [14.129802550949803, 14.094209360744538, 14.094369708084276, 14.088040089092674, 14.092260764724939],
    [10.710241219796133, 10.680974871111381, 10.68120263648129, 10.677017790238219, 10.679822596732352],
    [3.6086442707336595, 3.5823945797655021, 3.5830632015381774, 3.5816458386377565, 3.5825211801406196],
    [16.657288654042521, 16.639086348504843, 16.645480054211806, 16.716994378621052, 16.668409591241598],
    [13.314916098594921, 13.268938578047601, 13.275411924320348, 13.334392756317138, 13.293201936862618],
    [6.3927925731873252, 6.265635925146122, 6.2755136591147354, 6.3241768084499057, 6.2885182817032064],
    [25.656433076327893, 25.656433076327897, 25.656433076326866, 25.656433076327886, 25.656433076327886],
    [22.172451805827379, 22.172451805827379, 22.172451805834012, 22.172451805827357, 22.172451805827357],
    [14.737352896503415, 14.737352896503415, 14.737352896502625, 14.737352896503413, 14.737352896503413],
    [28.398243918460512, 28.362650728255243, 28.362811075594138, 28.356481456603383, 28.360702132235648],
    [24.978682587306849, 24.949416238622096, 24.949644003986354, 24.945459157748928, 24.948263964243061],
    [17.87708563824437, 17.850835947276213, 17.851504569048082, 17.850087206148466, 17.850962547651328],
];

/// All the spread engines against QuantLib 1.44, with negative and zero
/// strikes, both types and several correlations.
#[test]
fn test_spread_engines_match_quantlib() {
    let dc = a365();
    let r = flat_rate(today(), 0.05, &dc);
    let (p1, p2) = (
        black(100.0, &r, flat_vol(today(), 0.25, &dc)),
        black(110.0, &r, flat_vol(today(), 0.35, &dc)),
    );
    let maturity = today() + Period::new(12, TimeUnit::Months);
    let mut expected = SPREAD_QUANTLIB.iter();
    for option_type in [Call, Put] {
        for strike in [-20.0, 0.0, 5.0] {
            for rho in [-0.5, 0.0, 0.75] {
                let option = spread_option(option_type, strike, maturity);
                let (q1, q2) = (Arc::clone(&p1), Arc::clone(&p2));
                let values = [
                    value(
                        &KirkEngine::new(Arc::clone(&q1), Arc::clone(&q2), rho),
                        &option,
                    ),
                    value(
                        &BjerksundStenslandSpreadEngine::new(Arc::clone(&q1), Arc::clone(&q2), rho),
                        &option,
                    ),
                    value(
                        &PearsonSpreadEngine::new(Arc::clone(&q1), Arc::clone(&q2), rho),
                        &option,
                    ),
                    value(
                        &OperatorSplittingSpreadEngine::new(
                            Arc::clone(&q1),
                            Arc::clone(&q2),
                            rho,
                            SplittingOrder::First,
                        ),
                        &option,
                    ),
                    value(
                        &OperatorSplittingSpreadEngine::new(q1, q2, rho, SplittingOrder::default()),
                        &option,
                    ),
                ];
                let quantlib = expected.next().unwrap();
                for (name, (v, q)) in ["Kirk", "BS2014", "Pearson", "first", "second"]
                    .iter()
                    .zip(values.iter().zip(quantlib))
                {
                    // Pearson integrates to 1e-10 absolute
                    let tolerance = if *name == "Pearson" { 1e-10 } else { 1e-12 };
                    assert_rel(
                        &format!("{option_type:?} K={strike} rho={rho} {name}"),
                        *v,
                        *q,
                        tolerance,
                    );
                }
            }
        }
    }
}

/// The spread engines on Black-Scholes-Merton processes with dividend
/// yields, a coarse Pearson integration, and Stulz's max put with dividends,
/// against QuantLib 1.44.
#[test]
fn test_engines_with_dividends_match_quantlib() {
    let dc = a365();
    let p1 = bsm(today(), 105.0, 0.02, 0.05, 0.3, &dc);
    let p2 = bsm(today(), 95.0, 0.04, 0.05, 0.2, &dc);
    let maturity = today() + Period::new(9, TimeUnit::Months);
    let put = spread_option(Put, 8.0, maturity);
    let pearson = |iterations| {
        PearsonSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.4)
            .with_integration_tolerance(1e-6)
            .with_max_integration_iterations(iterations)
            .with_n_std(5.0)
    };
    assert_rel(
        "coarse Pearson",
        value(&pearson(1000), &put),
        8.229_965_389_673_482_8,
        1e-12,
    );
    let error = pearson(100).calculate(&put).unwrap_err().to_string();
    assert!(
        error.contains("max number of iterations reached"),
        "{error}"
    );
    assert_rel(
        "Kirk",
        value(
            &KirkEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.4),
            &put,
        ),
        8.229_744_818_291_001_4,
        TOLERANCE,
    );
    assert_rel(
        "BS2014",
        value(
            &BjerksundStenslandSpreadEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.4),
            &put,
        ),
        8.229_814_086_264_543_2,
        TOLERANCE,
    );
    assert_rel(
        "operator splitting",
        value(
            &OperatorSplittingSpreadEngine::new(
                Arc::clone(&p1),
                Arc::clone(&p2),
                0.4,
                SplittingOrder::Second,
            ),
            &put,
        ),
        8.229_975_929_870_335,
        TOLERANCE,
    );
    let max_put = BasketOption::new(
        BasketPayoff::max(PlainVanillaPayoff::new(Put, 100.0)),
        Exercise::european(maturity),
    );
    assert_rel(
        "Stulz max put",
        value(&StulzEngine::new(p1, p2, -0.3), &max_put),
        1.812_299_019_887_664_3,
        TOLERANCE,
    );
}

/// The engines' errors and expiry.
#[test]
fn test_engine_errors_and_expiry() {
    let dc = a365();
    let (p1, p2) = (
        bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
        bsm(today(), 100.0, 0.0, 0.05, 0.3, &dc),
    );
    let stulz = StulzEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.5);
    let kirk = KirkEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.5);
    let call = PlainVanillaPayoff::new(Call, 100.0);
    let in_a_year = Exercise::european(today() + 365);
    let american = Exercise::american(today(), today() + 365, false).unwrap();
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();

    let spread = BasketOption::new(BasketPayoff::spread(call), in_a_year.clone());
    assert!(err(stulz.calculate(&spread)).contains("unknown basket type"));
    assert!(
        err(kirk.calculate(&BasketOption::new(
            BasketPayoff::max(call),
            in_a_year.clone()
        )))
        .contains("spread payoff expected")
    );
    let digital = CashOrNothingPayoff::new(Call, 100.0, 1.0);
    assert!(
        err(stulz.calculate(&BasketOption::new(
            BasketPayoff::max(digital),
            in_a_year.clone()
        )))
        .contains("non-plain payoff given")
    );
    assert!(
        err(kirk.calculate(&BasketOption::new(
            BasketPayoff::spread(digital),
            in_a_year.clone()
        )))
        .contains("non-plain payoff given")
    );
    assert!(
        err(stulz.calculate(&BasketOption::new(
            BasketPayoff::min(call),
            american.clone()
        )))
        .contains("not an European Option")
    );
    assert!(
        err(kirk.calculate(&BasketOption::new(BasketPayoff::spread(call), american)))
            .contains("not an European exercise")
    );

    let expired = Exercise::european(today() - 1);
    assert_eq!(
        value(
            &stulz,
            &BasketOption::new(BasketPayoff::max(call), expired.clone())
        ),
        0.0
    );
    assert_eq!(
        value(
            &kirk,
            &BasketOption::new(BasketPayoff::spread(call), expired)
        ),
        0.0
    );
    // Rust-only: on the expiry day the instrument is not expired
    // (`is_expired` is `last date < today`), so the engines still price
    // it, at the intrinsic value.
    let today_exercise = Exercise::european(today());
    let on_expiry = [
        value(
            &stulz,
            &BasketOption::new(
                BasketPayoff::max(PlainVanillaPayoff::new(Put, 105.0)),
                today_exercise.clone(),
            ),
        ),
        value(
            &kirk,
            &BasketOption::new(
                BasketPayoff::spread(PlainVanillaPayoff::new(Call, -5.0)),
                today_exercise,
            ),
        ),
    ];
    for npv in on_expiry {
        assert_close("on the expiry day", npv, 5.0, 1e-12);
    }
    let debug = format!("{stulz:?} {kirk:?}");
    assert!(debug.contains("rho: 0.5"), "{debug}");
}

/// QuantLib 1.44's `MCEuropeanBasketEngine<PseudoRandom>` values and error
/// estimates on `EURO_TWO_VALUES`' rows (one step per year, 10000
/// samples, seed 42).
#[rustfmt::skip]
const EURO_TWO_MC: [[Real; 2]; 57] = [
    [10.463314845646291, 0.18754053918364708],
    [8.1251579784429282, 0.15965494035710354],
    [6.5358822642955534, 0.13820763493464419],
    [5.2676431897684299, 0.11932891039208098],
    [4.1989241925384739, 0.10179427883605484],
    [4.9203810871500684, 0.15896630965694433],
    [4.1363261833653135, 0.11333191181705998],
    [2.5648572737396447, 0.054485702031367683],
    [3.8682055342322434, 0.069445896219918687],
    [17.022989398337238, 0.24338549067119378],
    [19.441138670500258, 0.25586014754722525],
    [21.097246722596442, 0.2616756473257642],
    [22.438257919682915, 0.26455546370986888],
    [23.580217738261474, 0.26569970353129457],
    [16.126770854026745, 0.23029823762136623],
    [7.8187576028091526, 0.15455206323933154],
    [29.574111604686628, 0.31998138236657575],
    [42.155551912401293, 0.35476247624760943],
    [11.545236462022755, 0.13969513167464451],
    [13.040676689148718, 0.14390370167477343],
    [14.066910596388604, 0.14544634476424437],
    [14.907306927976579, 0.14568213939416547],
    [15.647235285107319, 0.14496794159906168],
    [12.018738921584466, 0.11350242903960572],
    [8.9758352832922181, 0.086028696900376983],
    [19.129924155472217, 0.17573981144485989],
    [7.4877028932084739, 0.11649141103189557],
    [5.9877420860007851, 0.1032845445842541],
    [4.9403430283571863, 0.092335196196030242],
    [4.080465639517139, 0.082036593237614405],
    [3.3161817470324904, 0.071928354128430558],
    [4.7107545654103538, 0.057366806801962079],
    [11.415478405791427, 0.097452169313971757],
    [2.0668909082133462, 0.037707081775169203],
    [0.58260572687610079, 0.01871872810775814],
    [2.8405790698740669, 0.045426527216860864],
    [3.570268130299652, 0.048850755759220307],
    [7.8944938724640901, 0.083641645391790101],
    [1.2500577549669907, 0.028076145628681329],
    [4.5903436256670869, 0.071926226633867774],
    [3.7163029247400625, 0.058799883400399267],
    [2.5274325950126082, 0.040628806920333202],
    [5.2426762977292807, 0.082604038878052927],
    [4.2599557272976174, 0.067806828584258877],
    [2.9595931451287529, 0.048189851453294262],
    [5.2245187176025292, 0.080510162841486488],
    [4.2686610637179383, 0.066226719505669829],
    [2.9640013268936776, 0.045992909551459932],
    [10.39212472407009, 0.15936024677412974],
    [8.4977169912899413, 0.13082822894393256],
    [5.9655550334016185, 0.092343584291382161],
    [11.78415653376663, 0.18502172429364772],
    [9.6592629562104975, 0.15284883434184807],
    [6.8923002633659243, 0.11151181632987359],
    [11.751818803433228, 0.17574307083423496],
    [9.6767351316625909, 0.14464283142750961],
    [6.910088359889464, 0.10180774720749421],
];

/// Correlation matrix with `rho` off the diagonal.
fn flat_correlation(n: usize, rho: Real) -> Matrix {
    let mut m = Matrix::identity(n);
    for i in 0..n {
        for j in 0..n {
            if i != j {
                m[(i, j)] = rho;
            }
        }
    }
    m
}

/// The value and error estimate.
fn mc_results(
    engine: &impl PricingEngine<BasketOption, Results = OptionResults>,
    option: &BasketOption,
) -> (Real, Option<Real>) {
    let results = engine.calculate(option).unwrap();
    (results.value, results.error_estimate)
}

/// C++ `testEuroTwoValues`' Monte Carlo check: within 1% of the first spot
/// of the published values, and QuantLib's own MC numbers path for path.
#[test]
fn test_euro_two_values_mc() {
    let dc = a360();
    for (row, [quantlib, quantlib_error]) in EURO_TWO_VALUES.iter().zip(EURO_TWO_MC) {
        let &(basket, option_type, strike, s1, s2, q1, q2, r, t, v1, v2, rho, expected, _, _) = row;
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let exercise = Exercise::european(today() + (t * 360.0).round() as i32);
        let (processes, payoff) = match basket {
            Min => (
                [
                    bsm(today(), s1, q1, r, v1, &dc),
                    bsm(today(), s2, q2, r, v2, &dc),
                ],
                BasketPayoff::min(payoff),
            ),
            Max => (
                [
                    bsm(today(), s1, q1, r, v1, &dc),
                    bsm(today(), s2, q2, r, v2, &dc),
                ],
                BasketPayoff::max(payoff),
            ),
            Spread => {
                let r = flat_rate(today(), r, &dc);
                (
                    [
                        black(s1, &r, flat_vol(today(), v1, &dc)),
                        black(s2, &r, flat_vol(today(), v2, &dc)),
                    ],
                    BasketPayoff::spread(payoff),
                )
            }
        };
        let engine = McEuropeanBasketEngine::<PseudoRandom>::new(
            processes.to_vec(),
            &flat_correlation(2, rho),
            McTimeSteps::PerYear(1),
            McAccuracy::Samples(10_000),
        )
        .unwrap()
        .with_seed(42);
        let (calculated, error) = mc_results(&engine, &BasketOption::new(payoff, exercise));
        let case = format!("{basket:?} {option_type:?} K={strike} t={t} rho={rho}");
        assert_close(&case, calculated, expected, 0.01 * s1);
        assert_rel(&format!("{case} vs QuantLib"), calculated, quantlib, 1e-12);
        assert_rel(
            &format!("{case} error estimate"),
            error.unwrap(),
            quantlib_error,
            1e-12,
        );
    }
}

/// Three assets at 40 with volatilities 20%, 30% and 50%, r = 5%.
fn barraquand_processes() -> Vec<Arc<GeneralizedBlackScholesProcess>> {
    let dc = a360();
    [0.2, 0.3, 0.5]
        .iter()
        .map(|&v| bsm(today(), 40.0, 0.0, 0.05, v, &dc))
        .collect()
}

/// A row of C++ `testBarraquandThreeValues`.
type BarraquandCase = (Real, i32, Real, Real, Real, Real, Real, Real);

/// C++ `testBarraquandThreeValues`' rows: `(strike, months of 30 days,
/// rho, published European, published American, QuantLib's European
/// (Sobol), QuantLib's American and its error estimate)`, all max puts.
#[rustfmt::skip]
const BARRAQUAND_THREE_VALUES: [BarraquandCase; 7] = [
    (35.0, 1, 0.0, 0.00, 0.00, 0.0, 6.1575562731663397e-05, 6.1575562731662936e-05),
    (40.0, 1, 0.0, 0.13, 0.23, 0.1314730646061367, 0.17155072637816468, 0.006225170447400943),
    (45.0, 1, 0.0, 2.26, 5.00, 2.259214015086096, 4.8522635949882842, 0.0049231500765016343),
    (40.0, 4, 0.0, 0.25, 0.44, 0.24982415916252862, 0.30723441920262673, 0.010978390994127511),
    (45.0, 4, 0.0, 1.55, 5.00, 1.5564856937232618, 4.7123620847861121, 0.01000289297404342),
    (45.0, 7, 0.0, 1.41, 5.00, 1.4140172340228405, 4.6126433691029414, 0.016382222581390441),
    (40.0, 7, 0.5, 0.91, 1.19, 0.91489859707262589, 1.0605404690814613, 0.030044444862717699),
];

/// C++ `testBarraquandThreeValues`: European max puts by quasi Monte Carlo
/// and American ones by least squares, within 1% of the first spot of
/// Barraquand and Martineau's values, and QuantLib's own numbers.
#[test]
fn test_barraquand_three_values() {
    let correlation = |rho| flat_correlation(3, rho);
    for (strike, months, rho, euro, american, quantlib_euro, quantlib_american, quantlib_error) in
        BARRAQUAND_THREE_VALUES
    {
        let payoff = BasketPayoff::max(PlainVanillaPayoff::new(Put, strike));
        let ex_date = today() + months * 30;
        let case = format!("K={strike} months={months} rho={rho}");

        let engine = McEuropeanBasketEngine::<LowDiscrepancy>::new(
            barraquand_processes(),
            &correlation(rho),
            McTimeSteps::PerYear(1),
            McAccuracy::Samples(8091),
        )
        .unwrap()
        .with_seed(42);
        let option = BasketOption::new(payoff.clone(), Exercise::european(ex_date));
        let (calculated, error) = mc_results(&engine, &option);
        assert!(
            error.is_none(),
            "{case}: Sobol numbers give no error estimate"
        );
        assert_close(&format!("{case} European"), calculated, euro, 0.4);
        assert_rel(
            &format!("{case} European vs QuantLib"),
            calculated,
            quantlib_euro,
            1e-12,
        );

        let engine = McAmericanBasketEngine::<PseudoRandom>::new(
            barraquand_processes(),
            &correlation(rho),
            McTimeSteps::Total(500),
            McAccuracy::Samples(1000),
        )
        .unwrap()
        .with_antithetic_variate(true)
        .with_calibration_samples(250)
        .with_seed(1);
        let option =
            BasketOption::new(payoff, Exercise::american(today(), ex_date, false).unwrap());
        let (calculated, error) = mc_results(&engine, &option);
        assert_close(&format!("{case} American"), calculated, american, 0.4);
        assert_rel(
            &format!("{case} American vs QuantLib"),
            calculated,
            quantlib_american,
            1e-12,
        );
        assert_rel(
            &format!("{case} error estimate"),
            error.unwrap(),
            quantlib_error,
            1e-12,
        );
    }
}

/// C++ `testTavellaValues`: an American max call on three correlated
/// assets with dividends, within 1% of the spot of Tavella's 18.082.
///
/// Seed 42 instead of C++'s 0, which draws a seed from the clock, so that
/// the value is reproducible and checked against QuantLib's.
#[test]
fn test_tavella_values() {
    let dc = a360();
    let processes = (0..3)
        .map(|_| bsm(today(), 100.0, 0.1, 0.05, 0.2, &dc))
        .collect();
    let correlation =
        Matrix::from_rows(&[&[1.0, -0.25, 0.25], &[-0.25, 1.0, 0.3], &[0.25, 0.3, 1.0]]).unwrap();
    let engine = McAmericanBasketEngine::<PseudoRandom>::new(
        processes,
        &correlation,
        McTimeSteps::Total(20),
        McAccuracy::Samples(10_000),
    )
    .unwrap()
    .with_antithetic_variate(true)
    .with_calibration_samples(2500)
    .with_seed(42);
    let option = BasketOption::new(
        BasketPayoff::max(PlainVanillaPayoff::new(Call, 100.0)),
        Exercise::american(today(), today() + 1080, false).unwrap(),
    );
    let (calculated, error) = mc_results(&engine, &option);
    assert_close("Tavella", calculated, 18.082, 1.0);
    assert_rel("Tavella vs QuantLib", calculated, 17.762951073368068, 1e-12);
    assert_rel(
        "Tavella error estimate",
        error.unwrap(),
        0.10556043724312666,
        1e-12,
    );
}

/// C++ `oneDataValues`: one-asset American puts, `(strike, spot, q, r, t,
/// vol, published value, QuantLib's value, its error estimate)`.
#[rustfmt::skip]
const ONE_D_VALUES: [[Real; 9]; 29] = [
    [100.00, 80.00, 0.0, 0.06, 0.5, 0.4, 21.6059, 21.59095136740423, 0.057647248381910023],
    [100.00, 85.00, 0.0, 0.06, 0.5, 0.4, 18.0374, 18.019304450864258, 0.049403750616283194],
    [100.00, 90.00, 0.0, 0.06, 0.5, 0.4, 14.9187, 14.862974564533948, 0.038140463310632519],
    [100.00, 95.00, 0.0, 0.06, 0.5, 0.4, 12.2314, 12.196312680797639, 0.035921519103103816],
    [100.00, 100.00, 0.0, 0.06, 0.5, 0.4, 9.9458, 9.8967466024717847, 0.039257171506589562],
    [100.00, 105.00, 0.0, 0.06, 0.5, 0.4, 8.0281, 7.9677141957584343, 0.0441426212315447],
    [100.00, 110.00, 0.0, 0.06, 0.5, 0.4, 6.4352, 6.383742187922433, 0.04884217081641605],
    [100.00, 115.00, 0.0, 0.06, 0.5, 0.4, 5.1265, 5.0626047375324621, 0.049410389851677346],
    [100.00, 120.00, 0.0, 0.06, 0.5, 0.4, 4.0611, 3.9824290276950318, 0.048710130978396833],
    [40.00, 36.00, 0.0, 0.06, 1.0, 0.2, 4.478, 4.4593461027346031, 0.014033307548511127],
    [40.00, 36.00, 0.0, 0.06, 2.0, 0.2, 4.84, 4.7988546558615743, 0.016015272237639731],
    [40.00, 36.00, 0.0, 0.06, 1.0, 0.4, 7.101, 7.0733584659384938, 0.018947340654289529],
    [40.00, 36.00, 0.0, 0.06, 2.0, 0.4, 8.508, 8.4702995522263844, 0.02374157689824942],
    [40.00, 38.00, 0.0, 0.06, 1.0, 0.2, 3.25, 3.242960354039945, 0.011463041943496354],
    [40.00, 38.00, 0.0, 0.06, 2.0, 0.2, 3.745, 3.7179157375981049, 0.014751244696025959],
    [40.00, 38.00, 0.0, 0.06, 1.0, 0.4, 6.148, 6.1277255457925568, 0.018306439114975401],
    [40.00, 38.00, 0.0, 0.06, 2.0, 0.4, 7.67, 7.6359385318218163, 0.022801266203411327],
    [40.00, 40.00, 0.0, 0.06, 1.0, 0.2, 2.314, 2.3064399092527808, 0.012173191497797959],
    [40.00, 40.00, 0.0, 0.06, 2.0, 0.2, 2.885, 2.8658988597932544, 0.015430472175545927],
    [40.00, 40.00, 0.0, 0.06, 1.0, 0.4, 5.312, 5.2957639562365202, 0.019659698381464124],
    [40.00, 40.00, 0.0, 0.06, 2.0, 0.4, 6.92, 6.8893210932731916, 0.02321534368078532],
    [40.00, 42.00, 0.0, 0.06, 1.0, 0.2, 1.617, 1.6067036734306148, 0.012429612148583714],
    [40.00, 42.00, 0.0, 0.06, 2.0, 0.2, 2.212, 2.2051014115559227, 0.015526894169806424],
    [40.00, 42.00, 0.0, 0.06, 1.0, 0.4, 4.582, 4.5650374811988641, 0.020945023429264579],
    [40.00, 42.00, 0.0, 0.06, 2.0, 0.4, 6.248, 6.226312486126039, 0.024500977973885927],
    [40.00, 44.00, 0.0, 0.06, 1.0, 0.2, 1.11, 1.0941337053193423, 0.012377657588464723],
    [40.00, 44.00, 0.0, 0.06, 2.0, 0.2, 1.69, 1.6686080751902355, 0.015337729718181025],
    [40.00, 44.00, 0.0, 0.06, 1.0, 0.4, 3.948, 3.9199597099995569, 0.022408377740630384],
    [40.00, 44.00, 0.0, 0.06, 2.0, 0.4, 5.647, 5.629517172671072, 0.025705352658657858],
];

/// An American max put on one asset, priced by the least-squares engine
/// with antithetic paths and a quarter of the samples for calibration
/// (seed 42 instead of C++'s clock-drawn 0, as in `test_tavella_values`).
fn one_d_american(row: &[Real; 9], samples: usize, steps: usize) -> (Real, Option<Real>) {
    let [strike, spot, q, r, t, vol, ..] = *row;
    let dc = a360();
    let engine = McAmericanBasketEngine::<PseudoRandom>::new(
        vec![bsm(today(), spot, q, r, vol, &dc)],
        &Matrix::identity(1),
        McTimeSteps::Total(steps),
        McAccuracy::Samples(samples),
    )
    .unwrap()
    .with_antithetic_variate(true)
    .with_calibration_samples(samples / 4)
    .with_seed(42);
    let option = BasketOption::new(
        BasketPayoff::max(PlainVanillaPayoff::new(Put, strike)),
        Exercise::american(today(), today() + (t * 360.0).round() as i32, false).unwrap(),
    );
    mc_results(&engine, &option)
}

/// C++ `testOneDAmericanValues` (its five slices): within 1% of the spot
/// of the published values, and QuantLib's own numbers.
#[test]
fn test_one_d_american_values() {
    for row in &ONE_D_VALUES {
        let [strike, spot, .., t, vol, expected, quantlib, quantlib_error] = *row;
        let case = format!("K={strike} S={spot} t={t} v={vol}");
        let (calculated, error) = one_d_american(row, 10_000, 52);
        assert_close(&case, calculated, expected, 0.01 * spot);
        assert_rel(&format!("{case} vs QuantLib"), calculated, quantlib, 1e-12);
        assert_rel(
            &format!("{case} error estimate"),
            error.unwrap(),
            quantlib_error,
            1e-12,
        );
    }
}

/// C++ `testOddSamples`: an odd number of antithetic samples.
#[test]
fn test_odd_samples() {
    let (calculated, error) = one_d_american(&ONE_D_VALUES[0], 10_001, 53);
    assert_close("odd samples", calculated, 21.6059, 0.01 * 80.0);
    assert_rel(
        "odd samples vs QuantLib",
        calculated,
        21.532877854353419,
        1e-12,
    );
    assert_rel(
        "odd samples error estimate",
        error.unwrap(),
        0.058938931056083797,
        1e-12,
    );
}

/// Rust-only: the Monte Carlo engines' errors.
#[test]
fn test_mc_engine_errors() {
    let dc = a360();
    let processes = || {
        vec![
            bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
            bsm(today(), 100.0, 0.0, 0.05, 0.3, &dc),
        ]
    };
    let correlation = flat_correlation(2, 0.5);
    let err = |result: rustingale_core::Result<OptionResults>| result.unwrap_err().to_string();
    let american = |processes| {
        McAmericanBasketEngine::<PseudoRandom>::new(
            processes,
            &correlation,
            McTimeSteps::Total(10),
            McAccuracy::Samples(100),
        )
        .unwrap()
        .with_seed(42)
        .with_calibration_samples(100)
    };
    let put = |strike| BasketPayoff::max(PlainVanillaPayoff::new(Put, strike));
    let in_a_year = today() + 360;

    assert!(
        McEuropeanBasketEngine::<LowDiscrepancy>::new(
            processes(),
            &correlation,
            McTimeSteps::Total(1),
            McAccuracy::Tolerance {
                tolerance: 0.01,
                max_samples: None
            },
        )
        .unwrap_err()
        .to_string()
        .contains("does not allow an error estimate")
    );
    assert!(
        McEuropeanBasketEngine::<PseudoRandom>::new(
            Vec::new(),
            &correlation,
            McTimeSteps::Total(1),
            McAccuracy::Samples(10),
        )
        .unwrap_err()
        .to_string()
        .contains("no processes given")
    );

    let engine = american(processes());
    let european = BasketOption::new(put(100.0), Exercise::european(in_a_year));
    assert!(err(engine.calculate(&european)).contains("wrong exercise given"));
    let at_expiry = BasketOption::new(
        put(100.0),
        Exercise::american(today(), in_a_year, true).unwrap(),
    );
    assert!(err(engine.calculate(&at_expiry)).contains("payoff at expiry not handled"));
    let option = BasketOption::new(
        put(100.0),
        Exercise::american(today(), in_a_year, false).unwrap(),
    );
    assert!(
        err(engine
            .clone()
            .with_basis_system(PolynomialType::Legendre)
            .calculate(&option))
        .contains("insufficient polynomial type")
    );
    let zero_strike = BasketOption::new(
        put(0.0),
        Exercise::american(today(), in_a_year, false).unwrap(),
    );
    assert!(err(engine.calculate(&zero_strike)).contains("zero strike"));
    let spread_of_three = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Put, 10.0)),
        Exercise::american(today(), in_a_year, false).unwrap(),
    );
    assert!(
        McAmericanBasketEngine::<PseudoRandom>::new(
            processes(),
            &Matrix::identity(3),
            McTimeSteps::Total(10),
            McAccuracy::Samples(100),
        )
        .unwrap_err()
        .to_string()
        .contains("mismatch between number of processes")
    );
    let three = McAmericanBasketEngine::<PseudoRandom>::new(
        vec![
            bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
            bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
            bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
        ],
        &Matrix::identity(3),
        McTimeSteps::Total(10),
        McAccuracy::Samples(100),
    )
    .unwrap();
    assert!(err(three.calculate(&spread_of_three)).contains("only defined for two underlyings"));
}

/// Rust-only: the Monte Carlo engines on expired options, and a Bermudan
/// option between the European and the American one.
#[test]
fn test_mc_engine_expiry_and_bermudan() {
    let dc = a360();
    let processes = || {
        vec![
            bsm(today(), 100.0, 0.0, 0.05, 0.2, &dc),
            bsm(today(), 100.0, 0.0, 0.05, 0.3, &dc),
        ]
    };
    let correlation = flat_correlation(2, 0.5);
    let american = |processes| {
        McAmericanBasketEngine::<PseudoRandom>::new(
            processes,
            &correlation,
            McTimeSteps::Total(10),
            McAccuracy::Samples(100),
        )
        .unwrap()
        .with_seed(42)
        .with_calibration_samples(100)
    };
    let put = |strike| BasketPayoff::max(PlainVanillaPayoff::new(Put, strike));
    let in_a_year = today() + 360;

    // expired options are worth nothing
    let engine = american(processes());
    let expired = today() - 1;
    assert_eq!(
        mc_results(
            &engine,
            &BasketOption::new(
                put(100.0),
                Exercise::american(expired - 10, expired, false).unwrap()
            )
        ),
        (0.0, Some(0.0))
    );
    let european_engine = McEuropeanBasketEngine::<PseudoRandom>::new(
        processes(),
        &correlation,
        McTimeSteps::Total(1),
        McAccuracy::Samples(10),
    )
    .unwrap();
    assert_eq!(
        mc_results(
            &european_engine,
            &BasketOption::new(put(100.0), Exercise::european(expired))
        ),
        (0.0, Some(0.0))
    );

    // a Bermudan option lies between the European and the American one
    let bermudan = BasketOption::new(
        put(110.0),
        Exercise::bermudan(vec![today() + 120, today() + 240, in_a_year], false).unwrap(),
    );
    let american_option = BasketOption::new(
        put(110.0),
        Exercise::american(today(), in_a_year, false).unwrap(),
    );
    let european_option = BasketOption::new(put(110.0), Exercise::european(in_a_year));
    let engine = american(processes())
        .with_calibration_samples(2000)
        .with_antithetic_variate(true);
    let european_engine = McEuropeanBasketEngine::<PseudoRandom>::new(
        processes(),
        &correlation,
        McTimeSteps::Total(10),
        McAccuracy::Samples(2000),
    )
    .unwrap()
    .with_seed(42)
    .with_antithetic_variate(true);
    let euro = mc_results(&european_engine, &european_option).0;
    let berm = mc_results(&engine, &bermudan).0;
    let results = engine.calculate(&american_option).unwrap();
    let amer = results.value;
    assert!(euro < berm && berm < amer, "{euro} < {berm} < {amer}");
    let probability = results.additional_result("exerciseProbability").unwrap();
    assert!(probability > 0.0 && probability < 1.0, "{probability}");
    let debug = format!("{engine:?} {european_engine:?}");
    assert!(debug.contains("seed: 42"), "{debug}");
}
