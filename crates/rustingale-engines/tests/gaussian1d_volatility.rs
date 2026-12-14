//! The smiles of a Gaussian one-factor model. QuantLib has no tests for
//! them; the expected values come from a C++ program run against QuantLib
//! 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, Rate, Real};
use rustingale_engines::{
    Gaussian1dSmileSection, Gaussian1dSwaptionEngine, Gaussian1dSwaptionVolatility,
};
use rustingale_indexes::{Euribor, EuriborSwapIsdaFixA, SwapIndex};
use rustingale_models::{Gaussian1dSwaptionPricer, Gsr};
use rustingale_termstructures::{
    FlatForward, SmileSection, SwaptionVolatilityStructure, TermStructure, VolatilityTermStructure,
    YieldTermStructure,
};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Month, Period, TimeUnit};

fn today() -> Date {
    Date::new(15, Month::March, 2011).unwrap()
}

fn fixing_date() -> Date {
    Date::new(15, Month::March, 2016).unwrap()
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn flat(rate: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, act365()).unwrap())
}

const fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn swap_index() -> Arc<SwapIndex> {
    let index = EuriborSwapIsdaFixA::with_curves(years(5), Some(flat(0.03)), Some(flat(0.025)));
    Arc::new(index.unwrap().into_swap_index())
}

fn model() -> Arc<RwLock<Gsr>> {
    Arc::new(RwLock::new(
        Gsr::new(flat(0.03), Vec::new(), &[0.01], 0.02, 60.0).unwrap(),
    ))
}

#[track_caller]
fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "got {actual}, expected {expected}"
    );
}

/// Strike, call, put, and volatility.
fn check(section: &dyn SmileSection, expected: [(Rate, Real, Real, Real); 4]) {
    for (strike, call, put, volatility) in expected {
        let price = |kind| section.option_price(strike, kind, 1.0).unwrap();
        assert_close(price(OptionType::Call), call, 1e-13);
        assert_close(price(OptionType::Put), put, 1e-13);
        // C++ stops solving at 1e-6
        assert_close(section.volatility(strike).unwrap(), volatility, 1e-6);
    }
}

#[test]
fn the_smile_of_a_swap_rate_matches_cpp() {
    let section =
        Gaussian1dSmileSection::on_swap_rate(fixing_date(), swap_index(), &model(), act365(), None)
            .unwrap();
    assert_close(section.atm_level().unwrap(), 0.030_432_705_618_692_4, 1e-15);
    assert_close(section.exercise_time(), 5.005_479_452_054_79, 1e-14);
    assert_eq!(section.exercise_date(), Some(fixing_date()));
    check(
        &section,
        [
            (
                0.01,
                0.022_185_588_225_065_1,
                0.001_751_522_751_708_21,
                0.531_863_414_251_798,
            ),
            (
                0.02,
                0.014_529_127_299_651_8,
                0.004_094_921_156_869_46,
                0.385_195_638_217_536,
            ),
            (
                0.03,
                0.008_544_923_859_812_37,
                0.008_110_537_873_619_48,
                0.315_094_653_194_418,
            ),
            (
                0.05,
                0.002_016_305_546_355_94,
                0.021_581_910_230_370_1,
                0.242_294_089_540_666,
            ),
        ],
    );
    // the discount is the caller's
    let doubled = section.option_price(0.03, OptionType::Call, 2.0).unwrap();
    assert_close(doubled, 2.0 * 0.008_544_923_859_812_37, 1e-13);
}

/// C++ cannot build this section; its values are those of caplets over the
/// same period, valued with its engine.
#[test]
fn the_smile_of_an_ibor_rate_matches_cpp_caplets() {
    let months = Period::new(6, TimeUnit::Months);
    for curve in [Some(flat(0.03)), None] {
        let index = Arc::new(Euribor::with_forwarding(months, curve).unwrap().into_ibor());
        let section =
            Gaussian1dSmileSection::on_ibor_rate(fixing_date(), index, &model(), act365(), None)
                .unwrap();
        assert_close(section.atm_level().unwrap(), 0.029_816_371_837_281_6, 1e-15);
        check(
            &section,
            [
                (
                    0.01,
                    0.021_789_098_333_668_9,
                    0.001_972_784_580_577_12,
                    0.553_129_095_453_82,
                ),
                (
                    0.02,
                    0.014_244_480_305_901_6,
                    0.004_428_066_461_927_57,
                    0.397_562_340_948_228,
                ),
                (
                    0.03,
                    0.008_378_505_133_159_18,
                    0.008_561_987_928_093_49,
                    0.324_267_058_801_049,
                ),
                (
                    0.05,
                    0.001_963_755_526_507_19,
                    0.022_146_956_503_411_9,
                    0.247_171_055_922_73,
                ),
            ],
        );
    }
}

#[test]
fn swaption_volatilities_match_cpp() {
    let model = model();
    let volatility = |engine| {
        Gaussian1dSwaptionVolatility::new(
            Calendar::new(Target::new()),
            BusinessDayConvention::Following,
            swap_index(),
            Arc::clone(&model),
            act365(),
            engine,
        )
    };
    let structure = volatility(None);
    assert_eq!(structure.reference_date(), today());
    assert_eq!(structure.max_date(), Date::max_date());
    assert_eq!(structure.max_swap_tenor(), years(100));
    assert_close(structure.min_strike(), 0.0, 0.0);

    let on_date = structure
        .volatility(fixing_date(), years(5), 0.03, false)
        .unwrap();
    assert_close(on_date, 0.315_094_653_194_418, 1e-6);
    let value = structure
        .volatility_tenor(years(3), years(2), 0.03, false)
        .unwrap();
    assert_close(value, 0.328_623_584_805_868, 1e-6);
    for (time, length, expected) in [
        (4.0, 7.0, 0.340_301_400_067_325),
        (4.5, 0.5, 0.358_335_902_448_248),
    ] {
        let value = structure
            .volatility_time_length(time, length, 0.025, false)
            .unwrap();
        assert_close(value, expected, 1e-6);
    }

    // an engine discounting on the model's curve changes the price a little
    let pricer = Gaussian1dSwaptionPricer::new(Arc::clone(&model));
    let structure = volatility(Some(Arc::new(Gaussian1dSwaptionEngine::new(
        pricer,
        today(),
    ))));
    let other = structure
        .volatility(fixing_date(), years(5), 0.03, false)
        .unwrap();
    assert!((other - on_date).abs() > 1e-4);
}

/// C++ gives a volatility of zero where there is none.
#[test]
fn a_price_without_a_volatility_is_an_error() {
    let section =
        Gaussian1dSmileSection::on_swap_rate(fixing_date(), swap_index(), &model(), act365(), None)
            .unwrap();
    // rates may be negative in the model: the receiver is worth more than
    // any log-normal rate allows
    assert!(section.volatility(0.0001).is_err());
}
