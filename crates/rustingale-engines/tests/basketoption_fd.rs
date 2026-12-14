//! Port of QuantLib `test-suite/basketoption.cpp`, increment 3: the
//! finite-difference engines on two assets' log prices and on any number of
//! assets' principal components.
//!
//! Besides C++'s checks, every value is checked against C++'s own, printed by
//! a reference program built on QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    BjerksundStenslandSpreadEngine, ChoiBasketEngine, Fd2dBlackScholesVanillaEngine,
    FdBlackScholesVanillaEngine, FdndimBlackScholesVanillaEngine, GaussianCopulaSpreadEngine,
    KirkEngine, OperatorSplittingSpreadEngine, PearsonSpreadEngine, SingleFactorBsmBasketEngine,
    SplittingOrder,
};
use rustingale_instruments::{
    BasketOption, BasketPayoff, OptionResults, PricingEngine, VanillaOption,
};
use rustingale_math::Matrix;
use rustingale_models::equity::{HestonBlackVolSurface, HestonModel};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::volatility::{BlackConstantVol, BlackVolTermStructure};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use BasketKind::{Max, Min, Spread};
use OptionType::{Call, Put};

/// Agreement with QuantLib 1.44's finite-difference values.
const QUANTLIB_TOLERANCE: Real = 1e-10;

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn date(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn flat_rate(reference: Date, rate: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(reference, rate, dc.clone()).unwrap())
}

fn flat_vol(reference: Date, vol: Real, dc: &DayCounter) -> Arc<dyn BlackVolTermStructure> {
    Arc::new(BlackConstantVol::new(
        reference,
        Calendar::new(NullCalendar::new()),
        vol,
        dc.clone(),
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

fn correlation(rho: &[&[Real]]) -> Matrix {
    let n = rho.len();
    let mut m = Matrix::zeros(n, n);
    for (i, row) in rho.iter().enumerate() {
        for (j, &x) in row.iter().enumerate() {
            m[(i, j)] = x;
        }
    }
    m
}

#[derive(Clone, Copy, Debug)]
enum BasketKind {
    Min,
    Max,
    Spread,
}

/// A row of C++ `testEuroTwoValues`: basket, type, strike, spots, dividend
/// yields, rate, maturity, volatilities, correlation, the published value,
/// then QuantLib's value, delta, gamma and theta with
/// `Fd2dBlackScholesVanillaEngine(p1, p2, rho, 50, 50, 15)`.
type EuroTwoFdCase = (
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
    [Real; 4],
);

const EURO_TWO_FD: [EuroTwoFdCase; 57] = [
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.9,
        10.898,
        [
            10.799687506247093,
            0.51885854039545753,
            0.01255426063472118,
            -5.8883967181296768,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.7,
        8.483,
        [
            8.4833940357060804,
            0.44635090597158489,
            0.012706964417953673,
            -4.6302204207833135,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.5,
        6.844,
        [
            6.8491140278478087,
            0.39216621494433412,
            0.012758070148141207,
            -3.7187470742651736,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        5.531,
        [
            5.535114486644142,
            0.34591958191701278,
            0.012791619297014112,
            -2.9809599536823277,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.1,
        4.413,
        [
            4.4155511356075623,
            0.30374282120098417,
            0.012822937251107919,
            -2.3565286805371488,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.5,
        0.7,
        0.0,
        4.981,
        [
            4.9748071352580077,
            0.21325465098917279,
            0.0052302111106171233,
            -1.5139312613081028,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.5,
        0.3,
        0.0,
        4.159,
        [
            4.1554573904391541,
            0.25378115018320391,
            0.0093735331414813369,
            -1.8840899638254724,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.5,
        0.1,
        0.0,
        2.597,
        [
            2.5975758790782604,
            0.30834778446917099,
            0.020186900566484069,
            -1.6412682629313875,
        ],
    ),
    (
        Min,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.5,
        0.1,
        0.5,
        4.03,
        [
            4.0334361990591114,
            0.39184500471439465,
            0.016854997395140171,
            -2.506363149461313,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.9,
        17.565,
        [
            17.651381360113543,
            0.7298823913737631,
            0.012750705007297004,
            -10.323234168559054,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.7,
        19.98,
        [
            19.967674830654552,
            0.80239002579763152,
            0.012598001224061857,
            -11.581410465904764,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.5,
        21.619,
        [
            21.601954838512828,
            0.85657471682488517,
            0.012546895493875453,
            -12.492883812421265,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        22.932,
        [
            22.915954379716485,
            0.90282134985220552,
            0.012513346345001926,
            -13.23067093300444,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.1,
        24.049,
        [
            24.035517730753071,
            0.94499811056823524,
            0.012482028390909271,
            -13.855102206148308,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        80.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        16.508,
        [
            16.50605918045143,
            0.76108575865630335,
            0.016191147047529005,
            -11.134450715989965,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        80.0,
        80.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        8.049,
        [
            8.0411835238686553,
            0.55437698356651011,
            0.021343949093022507,
            -9.3825156319481628,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        80.0,
        120.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        30.141,
        [
            30.135938472128554,
            0.90000977272895322,
            0.0094387817685201887,
            -10.400557861341394,
        ],
    ),
    (
        Max,
        Call,
        100.0,
        120.0,
        120.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        42.889,
        [
            42.857655607677309,
            1.067057042447634,
            0.0046521889435017331,
            -14.392005126133077,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.9,
        11.369,
        [
            11.38213964261336,
            -0.42442346120101926,
            0.012747298205384554,
            -4.189959429333884,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.7,
        12.856,
        [
            12.83019693673632,
            -0.4607052922699178,
            0.01271803947947053,
            -4.5968115555174212,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.5,
        13.89,
        [
            13.867157767996824,
            -0.48852739496076358,
            0.012734965050316172,
            -4.9296896298420485,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        14.741,
        [
            14.7205461519123,
            -0.51323744564901419,
            0.012759587507041389,
            -5.2207936790407183,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.1,
        15.485,
        [
            15.467145556707287,
            -0.53682290759866069,
            0.012788471551652242,
            -5.4837756163590479,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        0.5,
        0.3,
        0.3,
        0.1,
        11.893,
        [
            11.879611098464068,
            -0.59213651531484357,
            0.018476087788667439,
            -9.6348678408017339,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        0.25,
        0.3,
        0.3,
        0.1,
        8.881,
        [
            8.8712149722603648,
            -0.63254853997334259,
            0.026392556522444644,
            -15.544967439895441,
        ],
    ),
    (
        Min,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        2.0,
        0.3,
        0.3,
        0.1,
        19.268,
        [
            19.242236342584047,
            -0.46281401371150899,
            0.0086509070034506454,
            -2.6099908734951991,
        ],
    ),
    (
        Max,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.9,
        7.339,
        [
            7.3123149215428507,
            -0.32713670006848333,
            0.012552652626975244,
            -2.5044338517216138,
        ],
    ),
    (
        Max,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.7,
        5.853,
        [
            5.8642576274198976,
            -0.29085486899958424,
            0.012581911352889325,
            -2.0975817255387317,
        ],
    ),
    (
        Max,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.5,
        4.818,
        [
            4.827296796159402,
            -0.26303276630873762,
            0.012564985782043937,
            -1.764703651212794,
        ],
    ),
    (
        Max,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.3,
        3.967,
        [
            3.9739084122439281,
            -0.23832271562048762,
            0.0125403633253194,
            -1.4735996020137969,
        ],
    ),
    (
        Max,
        Put,
        100.0,
        100.0,
        100.0,
        0.0,
        0.0,
        0.05,
        1.0,
        0.3,
        0.3,
        0.1,
        3.223,
        [
            3.2273090074489508,
            -0.21473725367084062,
            0.012511479280708244,
            -1.2106176646959586,
        ],
    ),
    (
        Min,
        Call,
        98.0,
        100.0,
        105.0,
        0.0,
        0.0,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        4.8177,
        [
            4.8158761929755896,
            0.64129786151752355,
            0.042027922220419081,
            -4.2082514174027672,
        ],
    ),
    (
        Max,
        Call,
        98.0,
        100.0,
        105.0,
        0.0,
        0.0,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        11.6323,
        [
            11.627116412484801,
            0.90409159311798637,
            0.022983047929080389,
            -8.6612740000774711,
        ],
    ),
    (
        Min,
        Put,
        98.0,
        100.0,
        105.0,
        0.0,
        0.0,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        2.0376,
        [
            2.033124732491201,
            -0.3290076131567039,
            0.04218378696763217,
            -2.5211888550042678,
        ],
    ),
    (
        Max,
        Put,
        98.0,
        100.0,
        105.0,
        0.0,
        0.0,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        0.5731,
        [
            0.57046200338433517,
            -0.12563448185028228,
            0.022825556699880144,
            -0.78916653015819116,
        ],
    ),
    (
        Min,
        Call,
        98.0,
        100.0,
        105.0,
        0.06,
        0.09,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        2.934,
        [
            2.9340589798541656,
            0.46782075251621591,
            0.043981255690476041,
            -0.7969954187886229,
        ],
    ),
    (
        Min,
        Put,
        98.0,
        100.0,
        105.0,
        0.06,
        0.09,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        3.5224,
        [
            3.520038468721562,
            -0.46637430044581385,
            0.044122228484347582,
            -5.9494544574027985,
        ],
    ),
    (
        Max,
        Call,
        98.0,
        100.0,
        105.0,
        0.06,
        0.09,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        8.0701,
        [
            8.0618731338642053,
            0.76560344189089924,
            0.032925279170035023,
            -2.2649249996412615,
        ],
    ),
    (
        Max,
        Put,
        98.0,
        100.0,
        105.0,
        0.06,
        0.09,
        0.05,
        0.5,
        0.11,
        0.16,
        0.63,
        1.2181,
        [
            1.2124376878433214,
            -0.22667117432574699,
            0.032784799647324801,
            -2.4124841339245706,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.2,
        -0.5,
        4.753,
        [
            4.7506626350931747,
            0.043130088709183501,
            -5.1441517755212995e-05,
            -25.761406126584387,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.2,
        0.0,
        3.797,
        [
            3.7938227890999099,
            0.035311510969161575,
            -1.727772616355594e-05,
            -21.032770985080234,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.2,
        0.5,
        2.5537,
        [
            2.5499395916320267,
            0.025053380301479022,
            7.2559886364301218e-05,
            -14.903893978127106,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.25,
        0.2,
        -0.5,
        5.4275,
        [
            5.4251804761371574,
            0.048646506764526809,
            -9.8909749192133134e-06,
            -29.09635200496939,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.25,
        0.2,
        0.0,
        4.3712,
        [
            4.3682626991895681,
            0.03987202943349627,
            -6.1446464718617477e-06,
            -23.881936287697965,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.25,
        0.2,
        0.5,
        3.0086,
        [
            3.0048415557462671,
            0.028557684294154284,
            4.5063481805912575e-05,
            -17.179092322014785,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.25,
        -0.5,
        5.4061,
        [
            5.4035525827334396,
            0.048649351267622709,
            -2.3589238696976322e-05,
            -28.98863316535866,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.25,
        0.0,
        4.3451,
        [
            4.3418547268000633,
            0.039914074434617863,
            -2.6586230833791635e-06,
            -23.752400961701202,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.1,
        0.2,
        0.25,
        0.5,
        2.9723,
        [
            2.9682574532470634,
            0.02856267516269545,
            7.3495851180799265e-05,
            -17.004423697909107,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.2,
        -0.5,
        10.7517,
        [
            10.74864424602287,
            0.092735887975304243,
            -1.9175827084175201e-05,
            -10.093302058942252,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.2,
        0.0,
        8.702,
        [
            8.6976570097982737,
            0.075734076517069815,
            -1.9356050973886457e-05,
            -8.2731494531048249,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.2,
        0.5,
        6.0257,
        [
            6.0198638372604467,
            0.053537590125708912,
            5.1149879621154026e-06,
            -5.9101993040283887,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.25,
        0.2,
        -0.5,
        12.1941,
        [
            12.188569562639859,
            0.10453558723324202,
            -1.8090254575078152e-05,
            -11.372545313758094,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.25,
        0.2,
        0.0,
        9.934,
        [
            9.9267468741304707,
            0.085794843560994927,
            -1.2500156516680183e-05,
            -9.3755848319536454,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.25,
        0.2,
        0.5,
        7.0067,
        [
            6.9964828137413644,
            0.061506064143237726,
            1.0182853119510005e-05,
            -6.7994123321969653,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.25,
        -0.5,
        12.1483,
        [
            12.142312487949232,
            0.10452184906447104,
            -2.0457681904222091e-05,
            -11.33050900647615,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.25,
        0.0,
        9.878,
        [
            9.8700445089502029,
            0.085737974787336191,
            -2.0628140985880922e-05,
            -9.3235136467247894,
        ],
    ),
    (
        Spread,
        Call,
        3.0,
        122.0,
        120.0,
        0.0,
        0.0,
        0.1,
        0.5,
        0.2,
        0.25,
        0.5,
        6.9284,
        [
            6.917157847117096,
            0.061386863208103937,
            4.4739840462520997e-06,
            -6.7283077485084704,
        ],
    ),
];
const PDE_VS_APPROXIMATIONS: [[Real; 2]; 90] = [
    [26.835379007559769, 26.828077609318935],
    [18.706487209720699, 18.726459878394085],
    [14.563433572300589, 14.558745109397485],
    [12.822820432118386, 12.844514470486772],
    [2.0698093992540478, 2.0639635375462122],
    [26.174670994093209, 26.167482244960077],
    [18.245989775393621, 18.265352945326981],
    [14.204957938184839, 14.200260999197598],
    [12.507199592299374, 12.52824034752477],
    [2.0187746060713323, 2.0131419779486981],
    [24.288507356841645, 24.281700084234533],
    [16.931281328107517, 16.949044543119602],
    [13.1814602307154, 13.176906951633809],
    [11.606031157861212, 11.625381909273818],
    [1.8730046331458958, 1.8680631662584917],
    [24.05386667375781, 24.060557954202363],
    [15.069803050828391, 15.082404477905094],
    [10.729178757490182, 10.73983023204018],
    [8.9916512322337514, 9.0056054626690756],
    [0.60542419450767326, 0.6024191453048392],
    [23.461509105591528, 23.468108011277167],
    [14.69857167641598, 14.711026154546266],
    [10.464818146825165, 10.475380346043785],
    [8.770084680064155, 8.7838578850559283],
    [0.59059520900813178, 0.5875856078227808],
    [21.770435253563836, 21.776858581188399],
    [13.638647696287213, 13.650863375853511],
    [9.7099448835834572, 9.7204630330803248],
    [8.1373678698148471, 8.1508415961014489],
    [0.54817557797085559, 0.54524074457768634],
    [20.240489695342227, 20.231266337140394],
    [8.0804793188103368, 8.0749667645722347],
    [3.3342061161704621, 3.3321017091083109],
    [1.9881499958455264, 1.9692457143858957],
    [-0.0044135083315133853, 2.4121672294625272e-05],
    [19.74273069560283, 19.733106127823643],
    [7.8797083294224146, 7.8761345675841294],
    [3.2501410216514817, 3.2500544236239204],
    [1.9380816184822103, 1.9207564186133577],
    [-0.0042289534656191619, 2.3527717515961671e-05],
    [18.321581978138418, 18.311022827519849],
    [7.3063030037187806, 7.3085341418349312],
    [3.0098608529691542, 3.0158364504890551],
    [1.794803951419049, 1.7823354518801986],
    [-0.0037179253228973056, 2.1832172275542685e-05],
    [6.8352727151629953, 6.828077610118501],
    [13.706354260491633, 13.726459877648402],
    [19.563282851850033, 19.558745109050651],
    [22.822660826057007, 22.844514470470301],
    [82.069525394641985, 82.063963535773823],
    [6.6670315746430111, 6.6599479184420458],
    [13.368976168542609, 13.388469362775181],
    [19.081694873066663, 19.077144580683782],
    [22.260811798047566, 22.282007511157662],
    [80.048640603949067, 80.043279285411586],
    [6.1866203403342146, 6.179993031747582],
    [12.40571331332046, 12.423617779142038],
    [17.70677155040865, 17.702333714622551],
    [20.656782144794541, 20.676235435864225],
    [74.279910961440848, 74.274891377496843],
    [4.0537603813609993, 4.0605579537894956],
    [10.069670101599284, 10.082404475654718],
    [15.729028037039594, 15.739830230132247],
    [18.991491626172326, 19.005605463998087],
    [80.605140189895593, 80.602419142327165],
    [3.9538696861413221, 3.9605736835765573],
    [9.821558069564972, 9.8341425705268239],
    [15.341555081706998, 15.352263926007307],
    [18.523696885812338, 18.537625050001168],
    [78.620461206885906, 78.617722914110061],
    [3.6685482370564069, 3.6751515276040916],
    [9.1130796815001691, 9.1254366105140701],
    [14.235256203276695, 14.245889794656138],
    [17.188118856748176, 17.201695123909634],
    [72.95508190626586, 72.952068954725149],
    [0.24038340294536761, 0.23126633759453633],
    [3.0803463695811879, 3.0749667636505875],
    [8.3340553957198171, 8.3321017074766512],
    [11.987990389784034, 11.969245713574853],
    [79.99530248705635, 80.000024119655819],
    [0.2350912761526143, 0.22557180096869422],
    [3.0026947225713956, 2.9992509848606996],
    [8.1268779565333027, 8.1269380038569139],
    [11.691693824230402, 11.67452358147124],
    [78.025637044412179, 78.030160834942322],
    [0.21969496163098415, 0.20931577472026044],
    [2.7807349889317345, 2.783107377698105],
    [7.5351721726623895, 7.541263212314921],
    [10.845554938352382, 10.833188977751449],
    [72.403188402972077, 72.406850043189706],
];
const HESTON_BLACK_VOLS: [[Real; 2]; 12] = [
    [0.43643724040571541, 0.25447203977615707],
    [0.293273686175263, 0.24769320954315355],
    [0.25584940063388784, 0.30547346054464175],
    [0.21714365033256022, 0.4303077735824769],
    [0.42537541790728961, 0.20280069587934588],
    [0.28404813735403739, 0.23640498490002915],
    [0.24682289604449489, 0.29082912558656338],
    [0.20832974503836821, 0.41382431988658963],
    [0.37869550503317334, 0.17106337907107974],
    [0.25442402332598424, 0.22317287742135453],
    [0.22583525901787427, 0.25646916105681516],
    [0.17834321156730229, 0.351740009778994],
];

/// C++ `testEuroTwoValues`' finite-difference check: within 1% of the
/// published values, and QuantLib's value and Greeks.
#[test]
fn test_euro_two_values_fd() {
    let today = date(8, Month::December, 2026);
    let dc = a360();
    for &(basket, option_type, strike, s1, s2, q1, q2, r, t, v1, v2, rho, expected, quantlib) in
        &EURO_TWO_FD
    {
        let r_ts = flat_rate(today, r, &dc);
        // spread options are on Black processes
        let (q1_ts, q2_ts) = match basket {
            Spread => (Arc::clone(&r_ts), Arc::clone(&r_ts)),
            Min | Max => (flat_rate(today, q1, &dc), flat_rate(today, q2, &dc)),
        };
        let p1 = process(s1, &q1_ts, &r_ts, flat_vol(today, v1, &dc));
        let p2 = process(s2, &q2_ts, &r_ts, flat_vol(today, v2, &dc));
        let payoff = PlainVanillaPayoff::new(option_type, strike);
        let payoff = match basket {
            Min => BasketPayoff::min(payoff),
            Max => BasketPayoff::max(payoff),
            Spread => BasketPayoff::spread(payoff),
        };
        let option = BasketOption::new(
            payoff,
            Exercise::european(today + (t * 360.0).round() as i32),
        );
        let engine = Fd2dBlackScholesVanillaEngine::new(p1, p2, rho)
            .with_grid(50, 50)
            .with_t_grid(15);
        let calculated = results(&engine, &option);
        let case = format!("{basket:?} {option_type:?} K={strike} t={t} rho={rho}");
        let rel_error = (calculated.value - expected).abs() / expected;
        assert!(
            rel_error <= 0.01,
            "{case}: expected {expected}, calculated {}",
            calculated.value
        );
        let greeks = [
            calculated.value,
            calculated.delta.unwrap(),
            calculated.gamma.unwrap(),
            calculated.theta.unwrap(),
        ];
        for ((name, x), q) in ["value", "delta", "gamma", "theta"]
            .iter()
            .zip(greeks)
            .zip(quantlib)
        {
            assert_rel(
                &format!("{case} {name} vs QuantLib"),
                x,
                q,
                QUANTLIB_TOLERANCE,
            );
        }
    }
}

/// C++ `test2DPDEGreeks`: delta and gamma against Kirk's approximation
/// bumped in both spots together. C++ prices today; here a fixed date.
#[test]
fn test_2d_pde_greeks() {
    let today = date(8, Month::December, 2026);
    let dc = a365();
    let r_ts = flat_rate(today, 0.013, &dc);
    let vol = flat_vol(today, 0.2, &dc);
    let (rho, eps) = (0.5, 1.0);
    let option = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 0.0)),
        Exercise::european(today + 1095),
    );
    let processes = |s: Real| {
        (
            process(s, &r_ts, &r_ts, Arc::clone(&vol)),
            process(s, &r_ts, &r_ts, Arc::clone(&vol)),
        )
    };
    let (p1, p2) = processes(100.0);
    let calculated = results(&Fd2dBlackScholesVanillaEngine::new(p1, p2, rho), &option);
    let kirk = |s: Real| {
        let (p1, p2) = processes(s);
        value(&KirkEngine::new(p1, p2, rho), &option)
    };
    let (npv, up, down) = (kirk(100.0), kirk(100.0 + eps), kirk(100.0 - eps));
    let expected_delta = (up - down) / (2.0 * eps);
    let expected_gamma = (up + down - 2.0 * npv) / (eps * eps);
    assert_close("delta", calculated.delta.unwrap(), expected_delta, 0.0005);
    assert_close("gamma", calculated.gamma.unwrap(), expected_gamma, 0.0005);

    let quantlib = [
        13.218949329984074,
        0.13235305272498199,
        -1.1988141433820487e-06,
        -2.0121215414705036,
    ];
    let greeks = [
        calculated.value,
        calculated.delta.unwrap(),
        calculated.gamma.unwrap(),
        calculated.theta.unwrap(),
    ];
    for ((name, x), q) in ["value", "delta", "gamma", "theta"]
        .iter()
        .zip(greeks)
        .zip(quantlib)
    {
        assert_rel(&format!("{name} vs QuantLib"), x, q, QUANTLIB_TOLERANCE);
    }
}

/// The sample standard deviation (C++ `IncrementalStatistics`).
fn standard_deviation(x: &[Real]) -> Real {
    let n = x.len() as Real;
    let mean = x.iter().sum::<Real>() / n;
    (x.iter().map(|v| (v - mean).powi(2)).sum::<Real>() / (n - 1.0)).sqrt()
}

/// C++ `testPDEvsApproximations`: the spread approximations against the
/// 2-D PDE over 90 markets. Rows of QuantLib's values: the PDE's, then the
/// Gaussian copula's.
#[test]
fn test_pde_vs_approximations() {
    let today = date(5, Month::February, 2024);
    let dc = a365();
    let maturity = today + months(6);
    let mut diffs: [Vec<Real>; 6] = Default::default();
    let mut quantlib = PDE_VS_APPROXIMATIONS.iter();
    for option_type in [Call, Put] {
        let option = BasketOption::new(
            BasketPayoff::spread(PlainVanillaPayoff::new(option_type, 5.0)),
            Exercise::european(maturity),
        );
        for rho in [-0.75, 0.0, 0.9] {
            for rate in [0.0, 0.05, 0.2] {
                let r_ts = flat_rate(today, rate, &dc);
                for spot in [75.0, 90.0, 100.0, 105.0, 175.0] {
                    let p1 = process(100.0, &r_ts, &r_ts, flat_vol(today, 0.25, &dc));
                    let p2 = process(spot, &r_ts, &r_ts, flat_vol(today, 0.4, &dc));
                    let pair = || (Arc::clone(&p1), Arc::clone(&p2));
                    let fd = value(
                        &Fd2dBlackScholesVanillaEngine::new(p1.clone(), p2.clone(), rho)
                            .with_grid(50, 50)
                            .with_t_grid(15),
                        &option,
                    );
                    let case = format!("{option_type:?} rho={rho} r={rate} S2={spot}");
                    let [fd_quantlib, copula_quantlib] = quantlib.next().unwrap();
                    assert_rel(
                        &format!("{case} vs QuantLib"),
                        fd,
                        *fd_quantlib,
                        QUANTLIB_TOLERANCE,
                    );
                    let (a, b) = pair();
                    let splitting = |order| {
                        let (a, b) = pair();
                        value(
                            &OperatorSplittingSpreadEngine::new(a, b, rho, order),
                            &option,
                        )
                    };
                    let copula = {
                        let (a, b) = pair();
                        value(
                            &GaussianCopulaSpreadEngine::new(a, b, rho).unwrap(),
                            &option,
                        )
                    };
                    assert_rel(
                        &format!("{case} copula vs QuantLib"),
                        copula,
                        *copula_quantlib,
                        QUANTLIB_TOLERANCE,
                    );
                    let approximations = [
                        value(&KirkEngine::new(a, b, rho), &option),
                        {
                            let (a, b) = pair();
                            value(&BjerksundStenslandSpreadEngine::new(a, b, rho), &option)
                        },
                        splitting(SplittingOrder::First),
                        splitting(SplittingOrder::Second),
                        {
                            let (a, b) = pair();
                            value(&PearsonSpreadEngine::new(a, b, rho), &option)
                        },
                        copula,
                    ];
                    for (d, x) in diffs.iter_mut().zip(approximations) {
                        d.push(x - fd);
                    }
                }
            }
        }
    }
    let names = [
        "Kirk",
        "Bjerksund-Stensland",
        "operator splitting (first)",
        "operator splitting (second)",
        "Pearson",
        "Gaussian copula",
    ];
    let tolerances = [0.03, 0.02, 0.02, 0.02, 0.02, 0.02];
    for ((name, d), tol) in names.iter().zip(&diffs).zip(tolerances) {
        let stdev = standard_deviation(d);
        assert!(stdev <= tol, "{name}: stdev {stdev} above {tol}");
    }
}

fn ndim_vs_2dim_processes() -> (
    Date,
    Arc<GeneralizedBlackScholesProcess>,
    Arc<GeneralizedBlackScholesProcess>,
) {
    let today = date(25, Month::February, 2024);
    let dc = a365();
    let r_ts = flat_rate(today, 0.1, &dc);
    let p1 = process(110.0, &r_ts, &r_ts, flat_vol(today, 0.5, &dc));
    let p2 = process(
        100.0,
        &flat_rate(today, 0.075, &dc),
        &r_ts,
        flat_vol(today, 0.3, &dc),
    );
    (today, p1, p2)
}

/// C++ `testNdimPDEvs2dimPDE`: European and American spread and average
/// options, the two PDE engines within 0.2. Rows of QuantLib's values: the
/// spread option by the 2-D and n-dim engines, then the average option.
#[test]
fn test_ndim_pde_vs_2dim_pde() {
    const QUANTLIB: [[Real; 4]; 4] = [
        [
            11.814196089358813,
            11.792199102164831,
            32.281197510620146,
            32.363924185958183,
        ],
        [
            8.2531951507976657,
            8.2073907277484821,
            17.416707373795457,
            17.46262326971241,
        ],
        [
            12.190667828060008,
            12.058116803516327,
            32.617384906326336,
            32.679779576306188,
        ],
        [
            8.3266479329256224,
            8.2181018460416428,
            17.597975325352422,
            17.648704616410591,
        ],
    ];
    let (today, p1, p2) = ndim_vs_2dim_processes();
    let rho = 0.75;
    let maturity = today + months(6);
    let two_dim = Fd2dBlackScholesVanillaEngine::new(Arc::clone(&p1), Arc::clone(&p2), rho)
        .with_grid(25, 25)
        .with_t_grid(100);
    let n_dim = FdndimBlackScholesVanillaEngine::with_grids(
        vec![p1, p2],
        correlation(&[&[1.0, rho], &[rho, 1.0]]),
        vec![25, 25],
    )
    .unwrap()
    .with_t_grid(100);
    let exercises = [
        Exercise::european(maturity),
        Exercise::american(today, maturity, false).unwrap(),
    ];
    let cases = exercises
        .iter()
        .flat_map(|exercise| [Call, Put].map(|option_type| (exercise.clone(), option_type)));
    for ((exercise, option_type), quantlib) in cases.zip(QUANTLIB) {
        let spread = BasketOption::new(
            BasketPayoff::spread(PlainVanillaPayoff::new(option_type, 5.0)),
            exercise.clone(),
        );
        let average = BasketOption::new(
            BasketPayoff::average(PlainVanillaPayoff::new(option_type, 200.0), vec![1.5, 0.5]),
            exercise.clone(),
        );
        let case = format!("{:?} {option_type:?}", exercise.exercise_type());
        let calculated = [
            value(&two_dim, &spread),
            value(&n_dim, &spread),
            value(&two_dim, &average),
            value(&n_dim, &average),
        ];
        assert_close(&format!("{case} spread"), calculated[1], calculated[0], 0.2);
        assert_close(
            &format!("{case} average"),
            calculated[3],
            calculated[2],
            0.2,
        );
        for (x, q) in calculated.into_iter().zip(quantlib) {
            assert_rel(&format!("{case} vs QuantLib"), x, q, QUANTLIB_TOLERANCE);
        }
    }
}

/// C++ `testNdimPDEinDifferentDims`: average options on one to four assets
/// within 0.05 of the Choi (one asset: single-factor BSM) engine.
#[test]
fn test_ndim_pde_in_different_dims() {
    // QuantLib's Choi / single-factor value, then the n-dim PDE's
    const QUANTLIB: [[Real; 2]; 4] = [
        [7.3839117539224395, 7.3745460910620722],
        [9.8503634196886338, 9.8320037715860362],
        [20.015128841740314, 20.032351170122297],
        [30.929865857347359, 30.947539336330379],
    ];
    let today = date(25, Month::February, 2024);
    let dc = a365();
    let underlyings = [100.0, 50.0, 75.0, 120.0];
    let volatilities = [0.3, 0.2, 0.6, 0.4];
    let r_ts = flat_rate(today, 0.05, &dc);
    let q_ts = flat_rate(today, 0.0, &dc);
    let mut processes = Vec::new();
    let mut strike = 5.0;
    for (d, [expected, quantlib]) in (1..=4).zip(QUANTLIB) {
        processes.push(process(
            underlyings[d - 1],
            &q_ts,
            &r_ts,
            flat_vol(today, volatilities[d - 1], &dc),
        ));
        strike += underlyings[d - 1];
        let mut rho = Matrix::zeros(d, d);
        for i in 0..d {
            for j in 0..d {
                rho[(i, j)] = (-0.5 * (i as Real - j as Real).abs()).exp();
            }
        }
        let option = BasketOption::new(
            BasketPayoff::average(PlainVanillaPayoff::new(Call, strike), vec![1.0; d]),
            Exercise::european(today + months(6)),
        );
        let reference = if d > 1 {
            ChoiBasketEngine::new(processes.clone(), rho.clone())
                .unwrap()
                .with_lambda(15.0)
                .unwrap()
                .calculate(&option)
        } else {
            SingleFactorBsmBasketEngine::new(processes.clone()).calculate(&option)
        }
        .unwrap()
        .value;
        let engine = FdndimBlackScholesVanillaEngine::new(processes.clone(), rho, 30)
            .unwrap()
            .with_t_grid(7);
        let calculated = value(&engine, &option);
        assert_close(&format!("{d} assets"), calculated, reference, 0.05);
        assert_rel(
            &format!("{d} assets reference vs QuantLib"),
            reference,
            expected,
            QUANTLIB_TOLERANCE,
        );
        assert_rel(
            &format!("{d} assets vs QuantLib"),
            calculated,
            quantlib,
            QUANTLIB_TOLERANCE,
        );
    }
}

/// C++ `testFdmAmericanBasketOptions`: an American put on a weighted
/// spread of three assets.
#[test]
fn test_fdm_american_basket_options() {
    let today = date(28, Month::October, 2024);
    let dc = a365();
    let r_ts = flat_rate(today, 0.1, &dc);
    let asset = |spot: Real, q: Real, vol: Real| {
        process(
            spot,
            &flat_rate(today, q, &dc),
            &r_ts,
            flat_vol(today, vol, &dc),
        )
    };
    let processes = vec![
        asset(100.0, 0.02, 0.4),
        asset(25.0, 0.035, 0.5),
        asset(90.0, 0.08, 0.25),
    ];
    let rho = correlation(&[&[1.0, 0.2, 0.6], &[0.2, 1.0, -0.3], &[0.6, -0.3, 1.0]]);
    let option = BasketOption::new(
        BasketPayoff::average(PlainVanillaPayoff::new(Put, -30.0), vec![1.0, -2.0, -1.0]),
        Exercise::american(today, today + months(9), false).unwrap(),
    );
    let engine = FdndimBlackScholesVanillaEngine::with_grids(processes, rho, vec![20; 3])
        .unwrap()
        .with_t_grid(15);
    let calculated = value(&engine, &option);
    assert_close("value", calculated, 15.1858, 0.01);
    assert_rel(
        "value vs QuantLib",
        calculated,
        15.181452825800092,
        QUANTLIB_TOLERANCE,
    );
}

/// C++ `testAccurateAmericanBasketOptions`: a one-asset American basket on
/// term structures against the vanilla PDE engine.
#[test]
fn test_accurate_american_basket_options() {
    let today = date(28, Month::October, 2024);
    let dc = a365();
    let zero = |dates: [Date; 3], rates: [Real; 3]| -> Arc<dyn YieldTermStructure> {
        Arc::new(ZeroCurve::new(dates.to_vec(), rates.to_vec(), dc.clone()).unwrap())
    };
    let q_ts = zero(
        [
            today,
            today + months(1),
            today + Period::new(2, TimeUnit::Years),
        ],
        [0.05, 0.075, 0.02],
    );
    let r_ts = zero(
        [
            today,
            today + months(3),
            today + Period::new(2, TimeUnit::Years),
        ],
        [0.15, 0.1, 0.2],
    );
    let p = process(100.0, &q_ts, &r_ts, flat_vol(today, 0.25, &dc));
    let exercise = Exercise::american(today, today + months(18), false).unwrap();
    let payoff = PlainVanillaPayoff::new(Put, 120.0);
    let vanilla = VanillaOption::new(payoff, exercise.clone());
    // C++ `FdBlackScholesVanillaEngine(p, 200, 800)`: 200 time steps, 800 points
    let expected = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
        .with_t_grid(200)
        .with_x_grid(800)
        .calculate(&vanilla)
        .unwrap()
        .value;
    let basket = BasketOption::new(BasketPayoff::average(payoff, vec![1.0]), exercise);
    let engine = FdndimBlackScholesVanillaEngine::new(vec![p], Matrix::identity(1), 200)
        .unwrap()
        .with_t_grid(800);
    let calculated = value(&engine, &basket);
    assert_close("value", calculated, expected, 0.02);
    assert_rel(
        "vanilla vs QuantLib",
        expected,
        20.793650461571104,
        QUANTLIB_TOLERANCE,
    );
    assert_rel(
        "basket vs QuantLib",
        calculated,
        20.80360389378891,
        QUANTLIB_TOLERANCE,
    );
}

/// C++ `testLocalVolatilitySpreadOption`: a spread option on two assets
/// with Heston-implied volatility surfaces, priced with local volatility.
/// The surfaces' volatilities (at 0.1, 0.25 and 1 year, strikes 60, 100,
/// 110 and 150) are checked against QuantLib's too.
///
/// The volatilities agree with QuantLib's to the last bit or two, except
/// in the far wings where the option prices are tiny and a last-bit
/// difference in the Heston price moves the implied volatility by up to
/// 5e-8. The local volatilities are finite differences of these with
/// log-strike steps as small as 2e-7, which turn last-bit differences into
/// relative ones of about 1e-4, so the price agrees with QuantLib's to
/// about 1e-3, not to the last digits.
#[test]
fn test_local_volatility_spread_option() {
    const SURFACE_TOLERANCE: Real = 1e-7;
    let today = date(21, Month::September, 2017);
    let dc = a360();
    let r_ts = flat_rate(today, 0.07, &dc);
    let q_ts = flat_rate(today, 0.03, &dc);
    let surface = |s: Real, v0: Real, kappa: Real, theta: Real, sigma: Real, rho: Real| {
        let heston = HestonProcess::new(
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
            SimpleQuote::new(s).into_arc(),
            v0,
            kappa,
            theta,
            sigma,
            rho,
        );
        let model = Arc::new(RwLock::new(HestonModel::new(Arc::new(heston)).unwrap()));
        Arc::new(HestonBlackVolSurface::new(model).unwrap())
    };
    let vol1 = surface(100.0, 0.09, 1.0, 0.06, 0.6, -0.75);
    let vol2 = surface(110.0, 0.1, 2.0, 0.07, 0.8, 0.85);
    // the surface's forward and its strike and extrapolation bounds
    {
        use rustingale_core::QL_MAX_REAL;
        use rustingale_math::interpolations::Extrapolator;
        use rustingale_termstructures::VolatilityTermStructure;
        let atm = |t: Real| 100.0 * (0.04 * t).exp();
        let surface = surface(100.0, 0.09, 1.0, 0.06, 0.6, -0.75);
        for t in [0.25, 1.0] {
            assert_rel("ATM level", surface.atm_level(t).unwrap(), atm(t), 1e-14);
        }
        assert!(!surface.allows_extrapolation());
        assert_eq!(surface.min_strike(), 0.0);
        assert_eq!(surface.max_strike(), QL_MAX_REAL);
    }
    let points = [0.1, 0.25, 1.0]
        .into_iter()
        .flat_map(|t| [60.0, 100.0, 110.0, 150.0].map(|k| (t, k)));
    for ((t, k), [q1, q2]) in points.zip(HESTON_BLACK_VOLS) {
        let v1 = vol1.black_vol_time(t, k, false).unwrap();
        let v2 = vol2.black_vol_time(t, k, false).unwrap();
        assert_rel(&format!("vol 1 at t={t} K={k}"), v1, q1, SURFACE_TOLERANCE);
        assert_rel(&format!("vol 2 at t={t} K={k}"), v2, q2, SURFACE_TOLERANCE);
    }

    let p1 = process(100.0, &q_ts, &r_ts, vol1);
    let p2 = process(110.0, &q_ts, &r_ts, vol2);
    let option = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 10.0)),
        Exercise::european(today + months(3)),
    );
    let engine = Fd2dBlackScholesVanillaEngine::new(p1, p2, -0.6)
        .with_grid(11, 11)
        .with_t_grid(6)
        .with_volatility(FdmBlackScholesVolatility::Local {
            illegal_local_vol_overwrite: Some(0.25),
        });
    let calculated = value(&engine, &option);
    assert_close("value", calculated, 2.561, 0.01);
    assert_close("value vs QuantLib", calculated, 2.5602367779528841, 2e-3);
}

/// The engines' argument checks and expired options.
#[test]
fn test_fd_engine_errors_and_expiry() {
    let today = date(25, Month::February, 2024);
    let (_, p1, p2) = ndim_vs_2dim_processes();
    let err = |r: Result<FdndimBlackScholesVanillaEngine, rustingale_core::QlError>| {
        r.unwrap_err().to_string()
    };
    assert!(
        err(FdndimBlackScholesVanillaEngine::new(
            vec![],
            Matrix::identity(1),
            10
        ))
        .contains("no Black-Scholes process is given.")
    );
    assert!(
        err(FdndimBlackScholesVanillaEngine::new(
            vec![Arc::clone(&p1)],
            Matrix::identity(2),
            10
        ))
        .contains("correlation matrix has the wrong size.")
    );
    assert!(
        err(FdndimBlackScholesVanillaEngine::with_grids(
            vec![Arc::clone(&p1), Arc::clone(&p2)],
            Matrix::identity(2),
            vec![10, 10, 10]
        ))
        .contains("wrong number of xGrids is given.")
    );

    let option = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 5.0)),
        Exercise::european(today + months(6)),
    );
    let small = FdndimBlackScholesVanillaEngine::with_grids(
        vec![Arc::clone(&p1), Arc::clone(&p2)],
        Matrix::identity(2),
        vec![3, 10],
    )
    .unwrap();
    let message = small.calculate(&option).unwrap_err().to_string();
    assert!(message.contains("minimum grid size is four"), "{message}");

    // European options are discounted at the end: the rates must agree
    let p3 = process(
        100.0,
        &flat_rate(today, 0.0, &a365()),
        &flat_rate(today, 0.02, &a365()),
        flat_vol(today, 0.3, &a365()),
    );
    let mixed =
        FdndimBlackScholesVanillaEngine::new(vec![Arc::clone(&p1), p3], Matrix::identity(2), 10)
            .unwrap()
            .with_t_grid(5);
    let message = mixed.calculate(&option).unwrap_err().to_string();
    assert!(
        message.contains("interest rates need to be the same"),
        "{message}"
    );

    let expired = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 5.0)),
        Exercise::european(today - 1),
    );
    let two_dim = Fd2dBlackScholesVanillaEngine::new(Arc::clone(&p1), Arc::clone(&p2), 0.5);
    let n_dim =
        FdndimBlackScholesVanillaEngine::new(vec![p1, p2], Matrix::identity(2), 10).unwrap();
    assert_eq!(value(&two_dim, &expired), 0.0);
    assert_eq!(value(&n_dim, &expired), 0.0);
    let on_expiry = BasketOption::new(
        BasketPayoff::spread(PlainVanillaPayoff::new(Call, 5.0)),
        Exercise::european(today),
    );
    // Rust-only: alive on the expiry day, worth its payoff on today's spots
    // (110 and 100)
    assert_close("2-D on expiry", value(&two_dim, &on_expiry), 5.0, 1e-12);
    assert_close("n-dim on expiry", value(&n_dim, &on_expiry), 5.0, 1e-12);
}

/// The two-dimensional operators of the FD basket engines (Rust-only): the
/// sum of their per-direction matrices applies as the operator itself, and
/// the preconditioner is the first direction's splitting step.
#[test]
fn test_basket_fd_operators() {
    use rustingale_math::Array;
    use rustingale_methods::{
        Fdm1dMesher, FdmLinearOp, FdmLinearOpComposite, FdmMesher, FdmMesherComposite,
        Uniform1dMesher,
    };
    use rustingale_models::finitedifferences::{Fdm2dBlackScholesOp, FdmWienerOp};

    let today = date(21, Month::September, 2017);
    let dc = a365();
    let r_ts = flat_rate(today, 0.05, &dc);
    let q_ts = flat_rate(today, 0.02, &dc);
    let meshers: Vec<Arc<dyn Fdm1dMesher>> = vec![
        Arc::new(Uniform1dMesher::new(3.5, 5.5, 7).unwrap()),
        Arc::new(Uniform1dMesher::new(3.7, 5.3, 6).unwrap()),
    ];
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(meshers).unwrap());
    let size = mesher.layout().size();
    let x: Array = (0..size)
        .map(|i| 1.0 + 0.3 * (i as Real) + 0.01 * ((i * i) as Real))
        .collect();
    let assert_same = |what: &str, a: &Array, b: &Array| {
        assert_eq!(a.len(), b.len(), "{what}");
        for i in 0..a.len() {
            assert!(
                (a[i] - b[i]).abs() <= 1e-12 * (1.0 + b[i].abs()),
                "{what} {i}: {} vs {}",
                a[i],
                b[i]
            );
        }
    };

    let p1 = process(100.0, &q_ts, &r_ts, flat_vol(today, 0.2, &dc));
    let p2 = process(110.0, &q_ts, &r_ts, flat_vol(today, 0.3, &dc));
    let mut bs = Fdm2dBlackScholesOp::new(&mesher, p1, p2, 0.6).unwrap();
    bs.set_time(0.5, 0.75).unwrap();
    let applied = bs.apply(&x).unwrap();
    assert_same(
        "BS matrix",
        &bs.to_matrix().unwrap().prod(&x).unwrap(),
        &applied,
    );
    let decomp = bs.to_matrix_decomp().unwrap();
    assert_eq!(decomp.len(), 3);
    let mut summed = Array::new(size);
    for m in &decomp {
        summed += &m.prod(&x).unwrap();
    }
    assert_same("BS decomposition", &summed, &applied);
    assert_same(
        "BS mixed term",
        &decomp[2].prod(&x).unwrap(),
        &bs.apply_mixed(&x).unwrap(),
    );
    assert_same(
        "BS preconditioner",
        &bs.preconditioner(&x, 0.1).unwrap(),
        &bs.solve_splitting(0, &x, 0.1).unwrap(),
    );

    // without discounting, the Wiener operator is the sum of its directions
    let wiener = FdmWienerOp::new(&mesher, None, &Array::from(vec![0.04, 0.09])).unwrap();
    let applied = wiener.apply(&x).unwrap();
    assert_same(
        "Wiener matrix",
        &wiener.to_matrix().unwrap().prod(&x).unwrap(),
        &applied,
    );
    let decomp = wiener.to_matrix_decomp().unwrap();
    assert_eq!(decomp.len(), 2);
    assert_same(
        "Wiener direction",
        &decomp[1].prod(&x).unwrap(),
        &wiener.apply_direction(1, &x).unwrap(),
    );
    assert_same(
        "Wiener mixed term",
        &wiener.apply_mixed(&x).unwrap(),
        &Array::new(size),
    );
    assert_same(
        "Wiener preconditioner",
        &wiener.preconditioner(&x, 0.1).unwrap(),
        &wiener.solve_splitting(0, &x, 0.1).unwrap(),
    );
}
