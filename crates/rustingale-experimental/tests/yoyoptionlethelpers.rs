//! Year-on-year cap/floor bootstrap helpers and the generic inflation
//! indexes against QuantLib, which has no test of its own for them
//! (`ql/experimental/inflation/{yoyoptionlethelpers,genericindexes}.hpp`).
//! Expected values come from
//! `tools/quantlib-defects/dupire_and_inflation.cpp`.

use std::sync::Arc;

use rustingale_core::{Natural, Real};
use rustingale_currencies::EURCurrency;
use rustingale_engines::YoYOptionletFormula;
use rustingale_experimental::{YoYOptionletHelper, YoYOptionletTerms};
use rustingale_indexes::{
    CpiInterpolationType, GenericCPI, Index, InflationIndex, YYGenericCPI, YoYInflationIndex,
};
use rustingale_instruments::CapFloorType;
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::inflation::InterpolatedYoYInflationCurve;
use rustingale_termstructures::volatility::{
    ConstantYoYOptionletVolatility, PiecewiseYoYOptionletVolatilityCurve, VolatilityType,
    YoYOptionletVolatilitySurface,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn today() -> Date {
    date(15, Month::May, 2023)
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn target() -> Calendar {
    Calendar::new(Target::new())
}

const fn lag() -> Period {
    Period::new(3, TimeUnit::Months)
}

fn index() -> YYGenericCPI {
    let curve = InterpolatedYoYInflationCurve::new(
        today(),
        vec![
            date(1, Month::February, 2023),
            date(1, Month::February, 2028),
            date(1, Month::February, 2040),
        ],
        vec![0.02, 0.025, 0.03],
        Frequency::Monthly,
        act365(),
        None,
    )
    .unwrap();
    YYGenericCPI::new(
        Frequency::Monthly,
        false,
        lag(),
        EURCurrency::new(),
        Some(Arc::new(curve)),
    )
}

fn helper(
    price: Real,
    cap_floor_type: CapFloorType,
    years: Natural,
    formula: YoYOptionletFormula,
) -> YoYOptionletHelper {
    let nominal: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today(), 0.04, act365()).unwrap());
    let terms = YoYOptionletTerms {
        cap_floor_type,
        notional: 10_000.0,
        strike: 0.025,
        observation_lag: lag(),
        interpolation: CpiInterpolationType::Flat,
        day_counter: act365(),
        calendar: target(),
        fixing_days: 0,
    };
    let index = Arc::new(YoYInflationIndex::from(index()));
    YoYOptionletHelper::new(price, &terms, years, index, nominal, formula, today()).unwrap()
}

#[test]
fn generic_indexes_are_named_after_no_region() {
    let cpi = GenericCPI::new(Frequency::Monthly, false, lag(), EURCurrency::new(), None);
    assert_eq!(cpi.name(), "Generic CPI");
    assert_eq!(index().name(), "Generic YY_CPI");
    assert_eq!(index().region().code(), "GENERIC");
}

#[test]
fn implied_quotes_match_quantlib() {
    use YoYOptionletFormula::{Bachelier, Black, UnitDisplacedBlack};
    let cases = [
        (CapFloorType::Cap, Black, 2, 54.778_289_743_880_9),
        (CapFloorType::Cap, Black, 5, 235.601_654_319_637),
        (
            CapFloorType::Cap,
            UnitDisplacedBlack,
            2,
            63.650_367_362_404_1,
        ),
        (
            CapFloorType::Cap,
            UnitDisplacedBlack,
            5,
            258.513_944_490_736,
        ),
        (CapFloorType::Cap, Bachelier, 2, 61.635_554_232_750_9),
        (CapFloorType::Cap, Bachelier, 5, 251.546_005_548_924),
        (CapFloorType::Floor, Black, 2, 120.991_502_981_903),
        (CapFloorType::Floor, Black, 5, 328.055_590_766_364),
        (
            CapFloorType::Floor,
            UnitDisplacedBlack,
            2,
            129.863_580_600_426,
        ),
        (
            CapFloorType::Floor,
            UnitDisplacedBlack,
            5,
            350.967_880_937_459,
        ),
        (CapFloorType::Floor, Bachelier, 2, 127.848_767_470_773),
        (CapFloorType::Floor, Bachelier, 5, 343.999_941_995_651),
    ];
    for (kind, formula, years, expected) in cases {
        let surface = ConstantYoYOptionletVolatility::from_settlement_days(
            if formula == Black { 0.4 } else { 0.01 },
            today(),
            0,
            target(),
            BusinessDayConvention::ModifiedFollowing,
            act365(),
            lag(),
            Frequency::Monthly,
            false,
            -1.0,
            3.0,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap();
        let helper = helper(1.0, kind, years, formula);
        let implied = helper.implied_quote(&surface).unwrap();
        assert!(
            (implied - expected).abs() < 1e-9,
            "{kind:?} {formula:?} {years}Y: {implied}, expected {expected}"
        );
        assert_eq!(helper.earliest_date(), date(15, Month::February, 2024));
        let last = if years == 2 { 2025 } else { 2028 };
        assert_eq!(helper.latest_date(), date(15, Month::February, last));
    }
}

#[test]
fn volatilities_bootstrapped_on_the_helpers_match_quantlib() {
    let helpers: Vec<_> = [(110.0, 2), (330.0, 5), (800.0, 10)]
        .into_iter()
        .map(|(price, years)| {
            Arc::new(helper(
                price,
                CapFloorType::Cap,
                years,
                YoYOptionletFormula::Bachelier,
            ))
        })
        .collect();
    let curve = PiecewiseYoYOptionletVolatilityCurve::new(
        today(),
        0,
        target(),
        BusinessDayConvention::ModifiedFollowing,
        act365(),
        lag(),
        Frequency::Monthly,
        false,
        0.0249,
        0.0251,
        0.008,
        helpers
            .iter()
            .map(|h| Arc::clone(h) as Arc<dyn BootstrapHelper<dyn YoYOptionletVolatilitySurface>>)
            .collect(),
        1e-12,
        Linear,
    )
    .unwrap();
    for helper in &helpers {
        let error = helper.quote_error(&curve).unwrap();
        assert!(error.abs() < 1e-7, "{error}");
    }
    for (d, expected) in [
        (date(1, Month::March, 2023), 0.008_363_209_829_002_83),
        (date(15, Month::May, 2024), 0.013_902_159_721_296),
        (date(15, Month::February, 2025), 0.017_482_370_892_895_4),
        (date(15, Month::February, 2028), 0.008_618_375_491_585_61),
        (date(15, Month::February, 2033), 0.012_617_444_738_897_2),
    ] {
        let zero = Period::new(0, TimeUnit::Days);
        let volatility = curve.volatility(d, 0.025, zero, true).unwrap();
        assert!(
            (volatility - expected).abs() < 1e-9,
            "{d:?}: {volatility}, expected {expected}"
        );
    }
}
