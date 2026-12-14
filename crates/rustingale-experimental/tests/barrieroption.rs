//! Port of the cases QuantLib `test-suite/barrieroption.cpp` runs on the
//! engines of `ql/experimental/barrieroption`; the others are in
//! `rustingale-engines`.
//!
//! Values labelled "QuantLib 1.44" were printed by a reference program built
//! on it.

use std::sync::Arc;

use rustingale_core::{
    CashOrNothingPayoff, OptionType, PlainVanillaPayoff, Quote, Real, SimpleQuote,
};
use rustingale_engines::AnalyticBarrierEngine;
use rustingale_experimental::{
    PerturbationOrder, PerturbativeBarrierOptionEngine, VannaVolgaBarrierEngine,
    VannaVolgaInterpolation, VannaVolgaMarket,
};
use rustingale_instruments::{BarrierOption, BarrierType, OptionResults, PricingEngine};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::black_formula;
use rustingale_termstructures::volatility::{
    AtmType, BlackConstantVol, BlackVarianceCurve, BlackVolTimeExtrapolation, DeltaType,
};
use rustingale_termstructures::yields::{FlatForward, ForwardCurve, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month};

use BarrierType::{DownIn, DownOut, UpIn, UpOut};
use OptionType::{Call, Put};
use PerturbationOrder::{First, Second, Zeroth};

fn assert_close(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    let error = (calculated - expected).abs();
    assert!(
        error <= tolerance,
        "{what}: expected {expected}, calculated {calculated}, error {error:e}"
    );
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn a360() -> DayCounter {
    Actual360::new().into()
}

fn flat_rate(date: Date, r: Real, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(date, r, dc).unwrap())
}

/// The market of C++'s perturbative cases: spot 100, rate 3%, dividend yield
/// 2%, and a volatility of 10.5% to 90 days and 11% to 180.
fn perturbative_process() -> Arc<GeneralizedBlackScholesProcess> {
    let vols = BlackVarianceCurve::new(
        today(),
        &[today() + 90, today() + 180],
        &[0.105, 0.11],
        a360(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        flat_rate(today(), 0.02, a360()),
        flat_rate(today(), 0.03, a360()),
        Arc::new(vols),
    ))
}

fn up_and_out_put(barrier: Real, strike: Real, days: i32) -> BarrierOption {
    BarrierOption::new(
        UpOut,
        barrier,
        0.0,
        PlainVanillaPayoff::new(Put, strike),
        Exercise::european(today() + days),
    )
}

fn perturbative_value(order: PerturbationOrder, points: usize, inner_points: usize) -> Real {
    PerturbativeBarrierOptionEngine::new(perturbative_process(), order)
        .with_points(points, inner_points)
        .unwrap()
        .calculate(&up_and_out_put(101.0, 101.0, 180))
        .unwrap()
        .value
}

/// `testPerturbativeOrder0`.
#[test]
fn test_perturbative_order_0() {
    assert_close(
        "value",
        perturbative_value(Zeroth, 1000, 100),
        0.897365,
        1e-6,
    );
}

/// `testPerturbativeOrder1`.
#[test]
fn test_perturbative_order_1() {
    assert_close(
        "value",
        perturbative_value(First, 1000, 100),
        0.894374,
        1e-6,
    );
}

/// The exact price of the perturbative cases, by a Crank-Nicolson scheme on
/// three grids with Richardson's extrapolation. C++'s tests of the second
/// order expect 0.8943769 to 1e-6, which comes from its slips in it (see
/// [`PerturbativeBarrierOptionEngine`]) and is off by 1.2e-6.
const EXACT_PRICE: Real = 0.894_375_717;

/// `testPerturbativeOrder2Fast`, against the exact price.
#[test]
fn test_perturbative_order_2_fast() {
    let value = perturbative_value(Second, 100, 10);
    assert_close("value", value, EXACT_PRICE, 1.5e-7);
}

/// `testPerturbativeOrder2FullResolution`, against the exact price.
#[test]
fn test_perturbative_order_2_full_resolution() {
    let value = perturbative_value(Second, 1000, 100);
    assert_close("value", value, EXACT_PRICE, 3e-8);
}

/// Zeroth and first orders on 200 points with a barrier at 105, against
/// QuantLib 1.44 (not in QuantLib's suite). For the first order the reference
/// program replaced the engine's private bivariate distribution, which is
/// wrong at correlations above 0.925, with the library's; 1.44 as released is
/// up to 2e-6 away, which the last column checks.
#[test]
fn perturbative_against_cpp() {
    // zero gamma, strike, zeroth order, first order, first order as released
    #[rustfmt::skip]
    let cases = [
        (false,  95.0, 0.953_977_587_969_230_93, 0.953_447_685_394_080_65, 0.953_447_683_801_997_4),
        (false, 101.0, 2.852_836_931_275_136,    2.849_922_601_564_975_9,  2.849_922_177_999_747_7),
        (false, 108.0, 5.967_088_138_180_163_7,  5.958_468_976_186_553_7,  5.958_467_445_877_127),
        (true,   95.0, 1.062_246_395_166_466_5,  0.948_961_473_549_868_26, 0.948_961_488_794_942_91),
        (true,  101.0, 3.088_049_715_345_082_5,  2.843_878_816_025_227_5,  2.843_880_718_539_150_8),
        (true,  108.0, 6.351_366_539_952_057_8,  5.952_350_449_246_156_7,  5.952_350_377_651_281_8),
    ];
    for (zero_gamma, strike, zeroth, first, released) in cases {
        let value = |order| {
            PerturbativeBarrierOptionEngine::new(perturbative_process(), order)
                .with_zero_gamma(zero_gamma)
                .with_points(200, 10)
                .unwrap()
                .calculate(&up_and_out_put(105.0, strike, 180))
                .unwrap()
                .value
        };
        assert_close(&format!("zeroth {strike}"), value(Zeroth), zeroth, 1e-12);
        assert_close(&format!("first {strike}"), value(First), first, 1e-12);
        assert_close(&format!("released {strike}"), value(First), released, 2e-6);
    }
}

/// With constant rates the price is known, and the expansion around no cost
/// of carry must leave an error of the next order in it (not in QuantLib's
/// suite). C++'s second order leaves one of the second order still.
#[test]
fn perturbative_orders_of_convergence() {
    let vol = Arc::new(BlackConstantVol::new(
        today(),
        Calendar::new(NullCalendar::new()),
        0.2,
        a360(),
    ));
    for strike in [90.0, 95.0, 115.0] {
        let option = up_and_out_put(110.0, strike, 360);
        let errors = [0.04, 0.02].map(|carry| {
            let process = Arc::new(
                GeneralizedBlackScholesProcess::with_constant_vol(
                    SimpleQuote::new(100.0).into_arc(),
                    flat_rate(today(), 0.03 - carry, a360()),
                    flat_rate(today(), 0.03, a360()),
                    Arc::<BlackConstantVol>::clone(&vol),
                )
                .unwrap(),
            );
            let exact = AnalyticBarrierEngine::new(Arc::clone(&process))
                .calculate(&option)
                .unwrap()
                .value;
            let engine = |order| {
                PerturbativeBarrierOptionEngine::new(Arc::clone(&process), order)
                    .with_points(100, 40)
                    .unwrap()
            };
            // gamma takes all of a constant cost of carry
            let direct = engine(Second).calculate(&option).unwrap().value;
            assert_close("constant", direct, exact, 1e-10);
            [Zeroth, First, Second].map(|order| {
                let expansion = engine(order).with_zero_gamma(true);
                (expansion.calculate(&option).unwrap().value - exact).abs()
            })
        });
        for (order, ratio) in [2.0, 4.0, 8.0].into_iter().enumerate() {
            let calculated = errors[0][order] / errors[1][order];
            assert_close(
                &format!("strike {strike}, order {order}"),
                calculated / ratio,
                1.0,
                0.25,
            );
        }
    }
}

/// With rates that move the expansions around the two gammas differ, but less
/// and less (not in QuantLib's suite).
#[test]
fn perturbative_expansions_agree() {
    let dates = vec![today(), today() + 120, today() + 240, today() + 360];
    let vol = Arc::new(BlackConstantVol::new(
        today(),
        Calendar::new(NullCalendar::new()),
        0.2,
        a360(),
    ));
    let process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(100.0).into_arc(),
            flat_rate(today(), 0.01, a360()),
            Arc::new(ForwardCurve::new(dates, vec![0.01, 0.02, 0.05, 0.06], a360()).unwrap()),
            vol,
        )
        .unwrap(),
    );
    for strike in [95.0, 115.0] {
        let option = up_and_out_put(110.0, strike, 360);
        let differences = [Zeroth, First, Second].map(|order| {
            let engine = PerturbativeBarrierOptionEngine::new(Arc::clone(&process), order)
                .with_points(90, 40)
                .unwrap();
            let expansion = engine.clone().with_zero_gamma(true);
            (engine.calculate(&option).unwrap().value - expansion.calculate(&option).unwrap().value)
                .abs()
        });
        assert!(differences[1] < 0.1 * differences[0], "{differences:?}");
        assert!(differences[2] < 0.1 * differences[1], "{differences:?}");
    }
}

/// Maturity, dividend yield, rate and the three volatilities (25-delta put,
/// at the money, 25-delta call) of the vanna-volga cases, whose spot is
/// 1.30265.
struct Smile {
    maturity: Real,
    q: Real,
    r: Real,
    put_25: Real,
    atm: Real,
    call_25: Real,
}

const ONE_YEAR: Smile = Smile {
    maturity: 1.0,
    q: 0.000_354_1,
    r: 0.003_387_1,
    put_25: 0.10087,
    atm: 0.08925,
    call_25: 0.08463,
};

const TWO_YEARS: Smile = Smile {
    maturity: 2.0,
    q: 0.000_941_8,
    r: 0.003_978_8,
    put_25: 0.10891,
    atm: 0.09525,
    call_25: 0.09197,
};

fn fx_today() -> Date {
    Date::new(5, Month::March, 2013).unwrap()
}

fn fx_market(smile: &Smile, delta_type: DeltaType) -> VannaVolgaMarket {
    let quote = |v: Real| -> Arc<dyn Quote> { SimpleQuote::new(v).into_arc() };
    let dc = DayCounter::from(Actual365Fixed::new());
    VannaVolgaMarket {
        spot: quote(1.30265),
        domestic_curve: flat_rate(fx_today(), smile.r, dc.clone()),
        foreign_curve: flat_rate(fx_today(), smile.q, dc),
        maturity: smile.maturity,
        put_25_volatility: quote(smile.put_25),
        atm_volatility: quote(smile.atm),
        call_25_volatility: quote(smile.call_25),
        delta_type,
        atm_type: AtmType::AtmDeltaNeutral,
    }
}

fn fx_option(
    barrier_type: BarrierType,
    barrier: Real,
    rebate: Real,
    option_type: OptionType,
    strike: Real,
    days: i32,
) -> BarrierOption {
    BarrierOption::new(
        barrier_type,
        barrier,
        rebate,
        PlainVanillaPayoff::new(option_type, strike),
        Exercise::european(fx_today() + days),
    )
}

/// `testVannaVolgaSimpleBarrierValues`.
#[test]
#[expect(clippy::too_many_lines, reason = "the cases of the C++ test")]
fn test_vanna_volga_simple_barrier_values() {
    // smile, barrier type, barrier, option type, strike, volatility at the
    // strike, value
    #[rustfmt::skip]
    let values: [(&Smile, BarrierType, Real, OptionType, Real, Real, Real); 120] = [
    (&ONE_YEAR, UpOut, 1.5, Call, 1.13321, 0.11638, 0.148127),
    (&ONE_YEAR, UpOut, 1.5, Call, 1.22687, 0.10088, 0.075943),
    (&ONE_YEAR, UpOut, 1.5, Call, 1.31179, 0.08925, 0.0274771),
    (&ONE_YEAR, UpOut, 1.5, Call, 1.38843, 0.08463, 0.00573),
    (&ONE_YEAR, UpOut, 1.5, Call, 1.46047, 0.08412, 0.00012),
    (&ONE_YEAR, UpOut, 1.5, Put, 1.13321, 0.11638, 0.00697606),
    (&ONE_YEAR, UpOut, 1.5, Put, 1.22687, 0.10088, 0.020078),
    (&ONE_YEAR, UpOut, 1.5, Put, 1.31179, 0.08925, 0.0489395),
    (&ONE_YEAR, UpOut, 1.5, Put, 1.38843, 0.08463, 0.0969877),
    (&ONE_YEAR, UpOut, 1.5, Put, 1.46047, 0.08412, 0.157),
    (&ONE_YEAR, UpIn, 1.5, Call, 1.13321, 0.11638, 0.0322202),
    (&ONE_YEAR, UpIn, 1.5, Call, 1.22687, 0.10088, 0.0241491),
    (&ONE_YEAR, UpIn, 1.5, Call, 1.31179, 0.08925, 0.0164275),
    (&ONE_YEAR, UpIn, 1.5, Call, 1.38843, 0.08463, 0.01),
    (&ONE_YEAR, UpIn, 1.5, Call, 1.46047, 0.08412, 0.00489),
    (&ONE_YEAR, UpIn, 1.5, Put, 1.13321, 0.11638, 0.000560713),
    (&ONE_YEAR, UpIn, 1.5, Put, 1.22687, 0.10088, 0.000546804),
    (&ONE_YEAR, UpIn, 1.5, Put, 1.31179, 0.08925, 0.000130649),
    (&ONE_YEAR, UpIn, 1.5, Put, 1.38843, 0.08463, 0.000300828),
    (&ONE_YEAR, UpIn, 1.5, Put, 1.46047, 0.08412, 0.00135),
    (&ONE_YEAR, DownOut, 1.1, Call, 1.13321, 0.11638, 0.17746),
    (&ONE_YEAR, DownOut, 1.1, Call, 1.22687, 0.10088, 0.0994142),
    (&ONE_YEAR, DownOut, 1.1, Call, 1.31179, 0.08925, 0.0439),
    (&ONE_YEAR, DownOut, 1.1, Call, 1.38843, 0.08463, 0.01574),
    (&ONE_YEAR, DownOut, 1.1, Call, 1.46047, 0.08412, 0.00501),
    (&ONE_YEAR, DownOut, 1.3, Call, 1.13321, 0.11638, 0.00612),
    (&ONE_YEAR, DownOut, 1.3, Call, 1.22687, 0.10088, 0.00426),
    (&ONE_YEAR, DownOut, 1.3, Call, 1.31179, 0.08925, 0.00257),
    (&ONE_YEAR, DownOut, 1.3, Call, 1.38843, 0.08463, 0.00122),
    (&ONE_YEAR, DownOut, 1.3, Call, 1.46047, 0.08412, 0.00045),
    (&ONE_YEAR, DownOut, 1.1, Put, 1.13321, 0.11638, 0.00022),
    (&ONE_YEAR, DownOut, 1.1, Put, 1.22687, 0.10088, 0.00284),
    (&ONE_YEAR, DownOut, 1.1, Put, 1.31179, 0.08925, 0.02032),
    (&ONE_YEAR, DownOut, 1.1, Put, 1.38843, 0.08463, 0.058235),
    (&ONE_YEAR, DownOut, 1.1, Put, 1.46047, 0.08412, 0.109432),
    (&ONE_YEAR, DownOut, 1.3, Put, 1.13321, 0.11638, 0.0),
    (&ONE_YEAR, DownOut, 1.3, Put, 1.22687, 0.10088, 0.0),
    (&ONE_YEAR, DownOut, 1.3, Put, 1.31179, 0.08925, 0.0),
    (&ONE_YEAR, DownOut, 1.3, Put, 1.38843, 0.08463, 0.00017),
    (&ONE_YEAR, DownOut, 1.3, Put, 1.46047, 0.08412, 0.00083),
    (&ONE_YEAR, DownIn, 1.1, Call, 1.13321, 0.11638, 0.00289),
    (&ONE_YEAR, DownIn, 1.1, Call, 1.22687, 0.10088, 0.00067784),
    (&ONE_YEAR, DownIn, 1.1, Call, 1.31179, 0.08925, 0.0),
    (&ONE_YEAR, DownIn, 1.1, Call, 1.38843, 0.08463, 0.0),
    (&ONE_YEAR, DownIn, 1.1, Call, 1.46047, 0.08412, 0.0),
    (&ONE_YEAR, DownIn, 1.3, Call, 1.13321, 0.11638, 0.17423),
    (&ONE_YEAR, DownIn, 1.3, Call, 1.22687, 0.10088, 0.09584),
    (&ONE_YEAR, DownIn, 1.3, Call, 1.31179, 0.08925, 0.04133),
    (&ONE_YEAR, DownIn, 1.3, Call, 1.38843, 0.08463, 0.01452),
    (&ONE_YEAR, DownIn, 1.3, Call, 1.46047, 0.08412, 0.00456),
    (&ONE_YEAR, DownIn, 1.1, Put, 1.13321, 0.11638, 0.00732),
    (&ONE_YEAR, DownIn, 1.1, Put, 1.22687, 0.10088, 0.01778),
    (&ONE_YEAR, DownIn, 1.1, Put, 1.31179, 0.08925, 0.02875),
    (&ONE_YEAR, DownIn, 1.1, Put, 1.38843, 0.08463, 0.0390535),
    (&ONE_YEAR, DownIn, 1.1, Put, 1.46047, 0.08412, 0.0489236),
    (&ONE_YEAR, DownIn, 1.3, Put, 1.13321, 0.11638, 0.00753),
    (&ONE_YEAR, DownIn, 1.3, Put, 1.22687, 0.10088, 0.02062),
    (&ONE_YEAR, DownIn, 1.3, Put, 1.31179, 0.08925, 0.04907),
    (&ONE_YEAR, DownIn, 1.3, Put, 1.38843, 0.08463, 0.09711),
    (&ONE_YEAR, DownIn, 1.3, Put, 1.46047, 0.08412, 0.15752),
    (&TWO_YEARS, UpOut, 1.6, Call, 1.06145, 0.12511, 0.20493),
    (&TWO_YEARS, UpOut, 1.6, Call, 1.19545, 0.1089, 0.105577),
    (&TWO_YEARS, UpOut, 1.6, Call, 1.32238, 0.09444, 0.0358872),
    (&TWO_YEARS, UpOut, 1.6, Call, 1.44298, 0.09197, 0.00634958),
    (&TWO_YEARS, UpOut, 1.6, Call, 1.56345, 0.09261, 0.0),
    (&TWO_YEARS, UpOut, 1.6, Put, 1.06145, 0.12511, 0.0108218),
    (&TWO_YEARS, UpOut, 1.6, Put, 1.19545, 0.1089, 0.0313339),
    (&TWO_YEARS, UpOut, 1.6, Put, 1.32238, 0.09444, 0.0751237),
    (&TWO_YEARS, UpOut, 1.6, Put, 1.44298, 0.09197, 0.153407),
    (&TWO_YEARS, UpOut, 1.6, Put, 1.56345, 0.09261, 0.253767),
    (&TWO_YEARS, UpIn, 1.6, Call, 1.06145, 0.12511, 0.05402),
    (&TWO_YEARS, UpIn, 1.6, Call, 1.19545, 0.1089, 0.0410069),
    (&TWO_YEARS, UpIn, 1.6, Call, 1.32238, 0.09444, 0.0279562),
    (&TWO_YEARS, UpIn, 1.6, Call, 1.44298, 0.09197, 0.0173055),
    (&TWO_YEARS, UpIn, 1.6, Call, 1.56345, 0.09261, 0.00764),
    (&TWO_YEARS, UpIn, 1.6, Put, 1.06145, 0.12511, 0.000962737),
    (&TWO_YEARS, UpIn, 1.6, Put, 1.19545, 0.1089, 0.00102637),
    (&TWO_YEARS, UpIn, 1.6, Put, 1.32238, 0.09444, 0.000419834),
    (&TWO_YEARS, UpIn, 1.6, Put, 1.44298, 0.09197, 0.00159277),
    (&TWO_YEARS, UpIn, 1.6, Put, 1.56345, 0.09261, 0.00473629),
    (&TWO_YEARS, DownOut, 1.0, Call, 1.06145, 0.12511, 0.255098),
    (&TWO_YEARS, DownOut, 1.0, Call, 1.19545, 0.1089, 0.145701),
    (&TWO_YEARS, DownOut, 1.0, Call, 1.32238, 0.09444, 0.06384),
    (&TWO_YEARS, DownOut, 1.0, Call, 1.44298, 0.09197, 0.02366),
    (&TWO_YEARS, DownOut, 1.0, Call, 1.56345, 0.09261, 0.00764),
    (&TWO_YEARS, DownOut, 1.3, Call, 1.06145, 0.12511, 0.00592),
    (&TWO_YEARS, DownOut, 1.3, Call, 1.19545, 0.1089, 0.00421),
    (&TWO_YEARS, DownOut, 1.3, Call, 1.32238, 0.09444, 0.00256),
    (&TWO_YEARS, DownOut, 1.3, Call, 1.44298, 0.09197, 0.0012),
    (&TWO_YEARS, DownOut, 1.3, Call, 1.56345, 0.09261, 0.0004),
    (&TWO_YEARS, DownOut, 1.0, Put, 1.06145, 0.12511, 0.0),
    (&TWO_YEARS, DownOut, 1.0, Put, 1.19545, 0.1089, 0.00280549),
    (&TWO_YEARS, DownOut, 1.0, Put, 1.32238, 0.09444, 0.0279945),
    (&TWO_YEARS, DownOut, 1.0, Put, 1.44298, 0.09197, 0.0896352),
    (&TWO_YEARS, DownOut, 1.0, Put, 1.56345, 0.09261, 0.175182),
    (&TWO_YEARS, DownOut, 1.3, Put, 1.06145, 0.12511, 0.0),
    (&TWO_YEARS, DownOut, 1.3, Put, 1.19545, 0.1089, 0.0),
    (&TWO_YEARS, DownOut, 1.3, Put, 1.32238, 0.09444, 0.0),
    (&TWO_YEARS, DownOut, 1.3, Put, 1.44298, 0.09197, 0.0002),
    (&TWO_YEARS, DownOut, 1.3, Put, 1.56345, 0.09261, 0.00096),
    (&TWO_YEARS, DownIn, 1.0, Call, 1.06145, 0.12511, 0.00384783),
    (&TWO_YEARS, DownIn, 1.0, Call, 1.19545, 0.1089, 0.000883232),
    (&TWO_YEARS, DownIn, 1.0, Call, 1.32238, 0.09444, 0.0),
    (&TWO_YEARS, DownIn, 1.0, Call, 1.44298, 0.09197, 0.0),
    (&TWO_YEARS, DownIn, 1.0, Call, 1.56345, 0.09261, 0.0),
    (&TWO_YEARS, DownIn, 1.3, Call, 1.06145, 0.12511, 0.25302),
    (&TWO_YEARS, DownIn, 1.3, Call, 1.19545, 0.1089, 0.14238),
    (&TWO_YEARS, DownIn, 1.3, Call, 1.32238, 0.09444, 0.06128),
    (&TWO_YEARS, DownIn, 1.3, Call, 1.44298, 0.09197, 0.02245),
    (&TWO_YEARS, DownIn, 1.3, Call, 1.56345, 0.09261, 0.00725),
    (&TWO_YEARS, DownIn, 1.0, Put, 1.06145, 0.12511, 0.01178),
    (&TWO_YEARS, DownIn, 1.0, Put, 1.19545, 0.1089, 0.0295548),
    (&TWO_YEARS, DownIn, 1.0, Put, 1.32238, 0.09444, 0.047549),
    (&TWO_YEARS, DownIn, 1.0, Put, 1.44298, 0.09197, 0.0653642),
    (&TWO_YEARS, DownIn, 1.0, Put, 1.56345, 0.09261, 0.0833221),
    (&TWO_YEARS, DownIn, 1.3, Put, 1.06145, 0.12511, 0.01178),
    (&TWO_YEARS, DownIn, 1.3, Put, 1.19545, 0.1089, 0.03236),
    (&TWO_YEARS, DownIn, 1.3, Put, 1.32238, 0.09444, 0.07554),
    (&TWO_YEARS, DownIn, 1.3, Put, 1.44298, 0.09197, 0.15479),
    (&TWO_YEARS, DownIn, 1.3, Put, 1.56345, 0.09261, 0.25754),
    ];
    for (smile, barrier_type, barrier, option_type, strike, v, expected) in values {
        let market = fx_market(smile, DeltaType::Fwd);
        let t = smile.maturity;
        let domestic = market.domestic_curve.discount_time(t, false).unwrap();
        let foreign = market.foreign_curve.discount_time(t, false).unwrap();
        let forward = 1.30265 * foreign / domestic;
        let vanilla =
            black_formula(option_type, strike, forward, v * t.sqrt(), domestic, 0.0).unwrap();
        let days = (t * 365.0).round() as i32;
        let option = fx_option(barrier_type, barrier, 0.0, option_type, strike, days);
        let calculated = VannaVolgaBarrierEngine::new(market)
            .with_vanilla_price(vanilla)
            .calculate(&option)
            .unwrap()
            .value;
        let case = format!("{barrier_type} {barrier} {option_type:?}, strike {strike}, t {t}");
        assert_close(&case, calculated, expected, 1e-4);
    }
}

/// QuantLib 1.44's results with a foreign rate of 2.03541%, for two delta
/// conventions, with and without a vanilla price of 0.08 (not in QuantLib's
/// suite): value, vanilla price on the smile and volatility at the strike.
#[test]
fn vanna_volga_against_cpp() {
    let smile = Smile {
        q: 0.020_354_1,
        ..ONE_YEAR
    };
    let cases = [
        (
            DeltaType::Fwd,
            [0.050_160_481_549_906_044, 0.007_600_150_839_322_063_2],
            [0.065_037_075_090_385_99, 0.014_659_829_820_428_613],
            0.063_878_793_477_977_536,
            0.093_425_978_641_764_523,
        ),
        (
            DeltaType::PaSpot,
            [0.049_011_374_978_101_929, 0.007_449_419_946_078_422_7],
            [0.064_368_124_933_821_727, 0.014_736_956_880_222_987],
            0.063_358_465_977_471_939,
            0.092_354_532_764_433_006,
        ),
    ];
    for (delta_type, plain, adapted, vanilla, strike_vol) in cases {
        let engine = VannaVolgaBarrierEngine::new(fx_market(&smile, delta_type));
        let options = [
            (
                fx_option(UpOut, 1.5, 0.0, Call, 1.25, 365),
                0.922_796_536_360_829_37,
            ),
            (
                fx_option(DownIn, 1.2, 0.0, Call, 1.25, 365),
                0.562_087_429_904_043_48,
            ),
        ];
        for (i, (option, lambda)) in options.iter().enumerate() {
            let results = engine.calculate(option).unwrap();
            assert_close("value", results.value, plain[i], 1e-7);
            let additional = &results.additional_results;
            assert_close(
                "forward",
                additional["Forward"],
                1.280_734_384_326_995_6,
                1e-14,
            );
            assert_close("smile", additional["StrikeVol"], strike_vol, 1e-9);
            assert_close("vanilla", additional["VanillaPrice"], vanilla, 1e-9);
            assert_close("lambda", additional["lambda"], *lambda, 1e-12);
            assert_close(
                "sum",
                additional["BarrierInPrice"] + additional["BarrierOutPrice"],
                vanilla,
                1e-9,
            );
            let results = engine
                .clone()
                .with_vanilla_price(0.08)
                .calculate(option)
                .unwrap();
            assert_close("adapted", results.value, adapted[i], 1e-7);
            assert_close(
                "vanilla",
                results.additional_results["VanillaPrice"],
                0.08,
                0.0,
            );
        }
    }
}

/// The smile goes through its three volatilities and stays flat without a
/// smile (not in QuantLib's suite).
#[test]
fn vanna_volga_interpolation() {
    let strikes = [1.2, 1.3, 1.45];
    let vols = [0.11, 0.09, 0.085];
    let smile = VannaVolgaInterpolation::new(strikes, vols, 1.3, 0.97, 0.99, 1.5).unwrap();
    for (k, v) in strikes.into_iter().zip(vols) {
        assert_close("node", smile.value(k).unwrap(), v, 1e-6);
    }
    let between = smile.value(1.25).unwrap();
    assert!(between > 0.09 && between < 0.11, "{between}");
    let flat = VannaVolgaInterpolation::new(strikes, [0.1; 3], 1.3, 0.97, 0.99, 1.5).unwrap();
    for k in [1.0, 1.25, 1.6] {
        assert_close("flat", flat.value(k).unwrap(), 0.1, 1e-6);
    }
    assert!(smile.value(0.0).is_err());

    let bad = |strikes, vols, spot, discount, maturity| {
        VannaVolgaInterpolation::new(strikes, vols, spot, discount, 0.99, maturity).is_err()
    };
    assert!(bad([1.3, 1.2, 1.45], vols, 1.3, 0.97, 1.5));
    assert!(bad([0.0, 1.2, 1.45], vols, 1.3, 0.97, 1.5));
    assert!(bad(strikes, [0.1, 0.0, 0.1], 1.3, 0.97, 1.5));
    assert!(bad(strikes, vols, 0.0, 0.97, 1.5));
    assert!(bad(strikes, vols, 1.3, 0.0, 1.5));
    assert!(bad(strikes, vols, 1.3, 0.97, 0.0));
}

/// Touched barriers, expired options and the bad input the engines refuse
/// (not in QuantLib's suite).
#[test]
fn touched_expired_and_errors() {
    let check = |what: &str, result: rustingale_core::Result<OptionResults>, message: &str| {
        let error = result.expect_err(what).to_string();
        assert!(error.contains(message), "{what}: {error}");
    };
    let engine =
        VannaVolgaBarrierEngine::new(fx_market(&ONE_YEAR, DeltaType::Fwd)).with_vanilla_price(0.07);
    for (barrier_type, barrier, value) in [
        (UpOut, 1.30265, 0.0),
        (UpIn, 1.2, 0.07),
        (DownOut, 1.4, 0.0),
        (DownIn, 1.30265, 0.07),
    ] {
        let option = fx_option(barrier_type, barrier, 0.0, Call, 1.3, 365);
        let results = engine.calculate(&option).unwrap();
        assert_close("touched", results.value, value, 0.0);
        assert_close(
            "in",
            results.additional_results["BarrierInPrice"],
            0.07,
            0.0,
        );
        assert!(!results.additional_results.contains_key("lambda"));
    }
    let expired = fx_option(UpIn, 1.2, 0.0, Call, 1.3, -1);
    assert_close(
        "expired",
        engine.calculate(&expired).unwrap().value,
        0.0,
        0.0,
    );
    let rebate = fx_option(UpOut, 1.5, 1.0, Call, 1.3, 365);
    check("rebate", engine.calculate(&rebate), "rebates");
    let digital = BarrierOption::new(
        UpOut,
        1.5,
        0.0,
        CashOrNothingPayoff::new(Call, 1.3, 1.0),
        Exercise::european(fx_today() + 365),
    );
    check("digital", engine.calculate(&digital), "non-plain");

    let engine = PerturbativeBarrierOptionEngine::new(perturbative_process(), First);
    let option = |barrier_type, barrier, rebate, payoff, exercise| {
        BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(payoff, 100.0),
            exercise,
        )
    };
    let expiry = || Exercise::european(today() + 180);
    let american = Exercise::american(today(), today() + 180, false).unwrap();
    for (option, message) in [
        (option(UpIn, 110.0, 0.0, Put, expiry()), "up-and-out"),
        (option(UpOut, 110.0, 1.0, Put, expiry()), "rebates"),
        (option(UpOut, 110.0, 0.0, Call, expiry()), "put options"),
        (option(UpOut, 99.0, 0.0, Put, expiry()), "barrier touched"),
        (option(UpOut, 110.0, 0.0, Put, american), "only european"),
        (up_and_out_put(110.0, 100.0, 0), "positive time"),
    ] {
        check(message, engine.calculate(&option), message);
    }
    let expired = engine.calculate(&up_and_out_put(110.0, 100.0, -1)).unwrap();
    assert_close("expired", expired.value, 0.0, 0.0);
    assert!(engine.clone().with_points(0, 10).is_err());
    assert!(engine.with_points(10, 0).is_err());
}
