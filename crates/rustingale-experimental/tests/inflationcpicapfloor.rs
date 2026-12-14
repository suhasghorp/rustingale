//! Port of QuantLib `test-suite/inflationcpicapfloor.cpp`.

use std::sync::Arc;

use rustingale_core::{OptionType, Rate, Real, SimpleQuote};
use rustingale_engines::ZeroCouponInflationSwapHelper;
use rustingale_experimental::{
    CPICapFloorPriceQuotes, CPICapFloorTermPriceSurface, InterpolatingCPICapFloorEngine,
};
use rustingale_indexes::{
    Cpi, CpiInterpolationType, Index, InflationIndex, UKRPI, ZeroInflationIndex,
};
use rustingale_instruments::{CPICapFloor, CPICapFloorTerms, Instrument, PricingEngine};
use rustingale_math::Matrix;
use rustingale_math::interpolations::{Bilinear, Interpolator2D, Linear, Polynomial2D};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::InterpolatedZeroCurve;
use rustingale_termstructures::{
    FlatForward, PiecewiseZeroInflationCurve, YieldTermStructure, ZeroInflationTermStructure,
};
use rustingale_time::calendars::united_kingdom::UnitedKingdom;
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    TimeUnit,
};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn june(y: i32) -> Date {
    date(1, Month::June, y)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn uk() -> Calendar {
    Calendar::new(UnitedKingdom::default())
}

fn day_counter() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} vs expected {expected} (tolerance {tolerance})"
    );
}

/// UK RPI fixings from July 2007 to April 2010, monthly.
const FIX_DATA: [Real; 34] = [
    206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8, 216.5,
    217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4, 213.4, 214.4,
    215.3, 216.0, 216.6, 218.0, 217.9, 219.2, 220.7, 222.8,
];

/// Nominal zero rates, in percent.
const NOMINAL_DATA: [(i32, Month, i32, Rate); 32] = [
    (2, Month::June, 2010, 0.499_997),
    (3, Month::June, 2010, 0.524_992),
    (8, Month::June, 2010, 0.524_974),
    (15, Month::June, 2010, 0.549_942),
    (22, Month::June, 2010, 0.549_913),
    (1, Month::July, 2010, 0.574_864),
    (2, Month::August, 2010, 0.624_668),
    (1, Month::September, 2010, 0.724_338),
    (16, Month::September, 2010, 0.769_461),
    (1, Month::December, 2010, 0.997_501),
    (17, Month::March, 2011, 0.916_996),
    (16, Month::June, 2011, 0.984_339),
    (22, Month::September, 2011, 1.060_85),
    (22, Month::December, 2011, 1.141_788),
    (1, Month::June, 2012, 1.504_426),
    (3, Month::June, 2013, 1.920_64),
    (2, Month::June, 2014, 2.290_824),
    (1, Month::June, 2015, 2.614_394),
    (1, Month::June, 2016, 2.887_445),
    (1, Month::June, 2017, 3.122_128),
    (1, Month::June, 2018, 3.322_511),
    (3, Month::June, 2019, 3.483_997),
    (1, Month::June, 2020, 3.616_896),
    (1, Month::June, 2022, 3.8281),
    (2, Month::June, 2025, 4.0341),
    (3, Month::June, 2030, 4.070_854),
    (1, Month::June, 2035, 4.023_202),
    (1, Month::June, 2040, 3.954_748),
    (1, Month::June, 2050, 3.870_953),
    (1, Month::June, 2060, 3.852_98),
    (2, Month::June, 2070, 3.757_542),
    (3, Month::June, 2080, 3.651_379),
];

/// Zero-coupon swap quotes for 1 June of each year, in percent.
const ZCIIS_DATA: [(i32, Rate); 17] = [
    (2011, 3.087),
    (2012, 3.12),
    (2013, 3.059),
    (2014, 3.11),
    (2015, 3.15),
    (2016, 3.207),
    (2017, 3.253),
    (2018, 3.288),
    (2019, 3.314),
    (2020, 3.401),
    (2022, 3.458),
    (2025, 3.52),
    (2030, 3.655),
    (2035, 3.668),
    (2040, 3.695),
    (2050, 3.634),
    (2060, 3.629),
];

const MATURITIES: [i32; 7] = [3, 5, 7, 10, 15, 20, 30];
const CAP_STRIKES: [Rate; 4] = [0.03, 0.04, 0.05, 0.06];
const FLOOR_STRIKES: [Rate; 4] = [-0.01, 0.0, 0.01, 0.02];

/// Cap prices in basis points, one row per maturity.
const CAP_PRICES: [[Real; 4]; 7] = [
    [227.6, 100.27, 38.8, 14.94],
    [345.32, 127.9, 40.59, 14.11],
    [477.95, 170.19, 50.62, 16.88],
    [757.81, 303.95, 107.62, 43.61],
    [1140.73, 481.89, 168.4, 63.65],
    [1537.6, 607.72, 172.27, 54.87],
    [2211.67, 839.24, 184.75, 45.03],
];

/// Floor prices in basis points, one row per maturity.
const FLOOR_PRICES: [[Real; 4]; 7] = [
    [15.62, 28.38, 53.61, 104.6],
    [21.45, 36.73, 66.66, 129.6],
    [24.45, 42.08, 77.04, 152.24],
    [39.25, 63.52, 109.2, 203.44],
    [36.82, 63.62, 116.97, 232.73],
    [39.7, 67.47, 121.79, 238.56],
    [41.48, 73.9, 139.75, 286.75],
];

/// Prices for the given nominal, one row per strike.
fn price_matrix(basis_points: &[[Real; 4]; 7], nominal: Real) -> Matrix {
    let mut prices = Matrix::zeros(4, 7);
    for (j, row) in basis_points.iter().enumerate() {
        for (i, price) in row.iter().enumerate() {
            prices[(i, j)] = price / 10_000.0 * nominal;
        }
    }
    prices
}

struct CommonVars {
    evaluation_date: Date,
    rpi: Arc<ZeroInflationIndex>,
    nominal_curve: Arc<dyn YieldTermStructure>,
}

impl CommonVars {
    fn new() -> Self {
        let evaluation_date = uk().adjust(june(2010), BusinessDayConvention::Following);
        let rpi_schedule = MakeSchedule::new()
            .from(date(1, Month::July, 2007))
            .to(date(1, Month::April, 2010))
            .with_frequency(Frequency::Monthly)
            .unwrap()
            .build()
            .unwrap();
        let rpi = Arc::new(UKRPI::default().into_zero_inflation());
        assert_eq!(rpi_schedule.dates().len(), FIX_DATA.len());
        for (d, &f) in rpi_schedule.dates().iter().zip(&FIX_DATA) {
            rpi.add_fixing(*d, f, true).unwrap();
        }

        let nominal_curve = InterpolatedZeroCurve::new(
            NOMINAL_DATA
                .iter()
                .map(|&(d, m, y, _)| date(d, m, y))
                .collect(),
            NOMINAL_DATA.iter().map(|q| q.3 / 100.0).collect(),
            day_counter(),
        )
        .unwrap();

        let helpers = ZCIIS_DATA
            .iter()
            .map(|&(year, rate)| {
                Arc::new(
                    ZeroCouponInflationSwapHelper::new(
                        Arc::new(SimpleQuote::new(rate / 100.0)),
                        months(2),
                        None,
                        june(year),
                        uk(),
                        ModifiedFollowing,
                        day_counter(),
                        Arc::clone(&rpi),
                        CpiInterpolationType::Flat,
                        PillarChoice::LastRelevantDate,
                        None,
                        evaluation_date,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>
            })
            .collect();
        let inflation_curve: Arc<dyn ZeroInflationTermStructure> = Arc::new(
            PiecewiseZeroInflationCurve::new(
                evaluation_date,
                rpi.last_fixing_date().unwrap(),
                rpi.frequency(),
                day_counter(),
                helpers,
                None,
                Linear,
            )
            .unwrap(),
        );
        Self {
            evaluation_date,
            rpi: Arc::new(rpi.clone_with_ts(Some(inflation_curve))),
            nominal_curve: Arc::new(nominal_curve),
        }
    }

    fn quotes(&self) -> CPICapFloorPriceQuotes {
        CPICapFloorPriceQuotes {
            nominal: 1.0,
            base_rate: ZCIIS_DATA[0].1 / 100.0,
            observation_lag: months(2),
            calendar: uk(),
            convention: ModifiedFollowing,
            day_counter: day_counter(),
            index: Arc::clone(&self.rpi),
            observation_interpolation: CpiInterpolationType::Flat,
            nominal_term_structure: Arc::clone(&self.nominal_curve),
            cap_strikes: CAP_STRIKES.to_vec(),
            floor_strikes: FLOOR_STRIKES.to_vec(),
            maturities: MATURITIES.map(years).to_vec(),
            cap_prices: price_matrix(&CAP_PRICES, 1.0),
            floor_prices: price_matrix(&FLOOR_PRICES, 1.0),
        }
    }

    fn surface(&self) -> CPICapFloorTermPriceSurface {
        self.surface_of(self.quotes())
    }

    fn surface_of(&self, quotes: CPICapFloorPriceQuotes) -> CPICapFloorTermPriceSurface {
        CPICapFloorTermPriceSurface::new(self.evaluation_date, quotes, &Bilinear).unwrap()
    }

    /// A flat nominal curve, used for the comparisons with C++.
    fn flat_quotes(&self) -> CPICapFloorPriceQuotes {
        CPICapFloorPriceQuotes {
            nominal_term_structure: Arc::new(
                FlatForward::continuous(self.evaluation_date, 0.035, day_counter()).unwrap(),
            ),
            ..self.quotes()
        }
    }

    fn option_terms(&self, option_type: OptionType, maturity: Date) -> CPICapFloorTerms {
        CPICapFloorTerms {
            option_type,
            nominal: 1.0,
            start_date: self.evaluation_date,
            base_cpi: 220.0,
            maturity,
            fixing_calendar: uk(),
            fixing_convention: Unadjusted,
            payment_calendar: uk(),
            payment_convention: ModifiedFollowing,
            strike: 0.03,
            index: Arc::clone(&self.rpi),
            observation_lag: months(2),
            observation_interpolation: CpiInterpolationType::Linear,
        }
    }
}

/// `cpicapfloorpricesurface`.
#[test]
fn the_surface_reproduces_its_quotes() {
    let common = CommonVars::new();
    let surface = common.surface();
    for (j, &maturity) in MATURITIES.iter().enumerate() {
        let d = surface.option_date_from_tenor(years(maturity)).unwrap();
        for i in 0..4 {
            let floor = surface.floor_price(d, FLOOR_STRIKES[i]).unwrap();
            assert_close(floor, FLOOR_PRICES[j][i] / 10_000.0, 1e-7);
            let cap = surface.cap_price(d, CAP_STRIKES[i]).unwrap();
            assert_close(cap, CAP_PRICES[j][i] / 10_000.0, 1e-7);
        }
    }
    // below the at-the-money rate, the price is that of the floor
    let d = surface.option_date_from_tenor(years(3)).unwrap();
    assert_close(surface.price(d, 0.01).unwrap(), 0.005_361, 1e-12);
    assert_close(surface.price(d, 0.04).unwrap(), 0.010_027, 1e-12);
}

/// `cpicapfloorpricer`.
#[test]
fn the_engine_reproduces_a_quoted_price() {
    let common = CommonVars::new();
    let maturity = common.evaluation_date + years(3);
    let base_cpi = Cpi::lagged_fixing(
        &common.rpi,
        common.evaluation_date,
        common.evaluation_date,
        months(2),
        CpiInterpolationType::Linear,
    )
    .unwrap();
    let cap = CPICapFloor::new(CPICapFloorTerms {
        base_cpi,
        ..common.option_terms(OptionType::Call, maturity)
    })
    .unwrap();
    let engine = InterpolatingCPICapFloorEngine::new(Arc::new(common.surface()));
    assert_close(engine.calculate(&cap).unwrap(), 0.022_76, 1e-10);
}

/// At-the-money rate, cap price, floor price.
type Point = [Real; 3];

/// Dates and strikes of the points compared with C++.
const POINTS: [(i32, Rate); 5] = [
    (2014, 0.015),
    (2014, 0.045),
    (2019, 0.025),
    (2045, 0.07),
    (2011, -0.02),
];

fn check_against_cpp(
    common: &CommonVars,
    interpolator: &impl Interpolator2D,
    interpolation: CpiInterpolationType,
    points: [Point; 5],
    options: [Real; 8],
) {
    let quotes = CPICapFloorPriceQuotes {
        observation_interpolation: interpolation,
        ..common.flat_quotes()
    };
    let surface =
        CPICapFloorTermPriceSurface::new(common.evaluation_date, quotes, interpolator).unwrap();
    for ((year, strike), [atm, cap, floor]) in POINTS.into_iter().zip(points) {
        assert_close(surface.atm_rate(june(year)).unwrap(), atm, 1e-11);
        assert_close(surface.cap_price(june(year), strike).unwrap(), cap, 1e-11);
        assert_close(
            surface.floor_price(june(year), strike).unwrap(),
            floor,
            1e-11,
        );
    }

    let engine = InterpolatingCPICapFloorEngine::new(Arc::new(surface));
    let mut expected = options.into_iter();
    for option_type in [OptionType::Call, OptionType::Put] {
        for observation_interpolation in [CpiInterpolationType::Flat, CpiInterpolationType::Linear]
        {
            for lag in [2, 3] {
                let option = CPICapFloor::new(CPICapFloorTerms {
                    strike: 0.027,
                    observation_lag: months(lag),
                    observation_interpolation,
                    ..common.option_terms(option_type, date(17, Month::September, 2018))
                })
                .unwrap();
                assert_close(
                    engine.calculate(&option).unwrap(),
                    expected.next().unwrap(),
                    1e-11,
                );
            }
        }
    }
}

/// Not in QuantLib's suite: prices between and beyond the quotes, and of
/// options with several observation rules, from C++ 1.44.
#[test]
fn interpolated_prices_match_cpp() {
    let common = CommonVars::new();
    check_against_cpp(
        &common,
        &Bilinear,
        CpiInterpolationType::Flat,
        [
            [0.0311, 0.068_659_601_434_824_87, 0.008_859_136_675_824_174],
            [0.0311, 0.007_686_979_395_604_398, 0.061_688_850_748_180_69],
            [0.033_14, 0.097_744_926_417_699_91, 0.027_261_695_522_817_04],
            [
                0.036_644_776_424_270_78,
                -0.011_077_108_373_484_16,
                1.766_248_685_639_94,
            ],
            [
                0.030_87,
                0.053_656_014_789_699_86,
                -4.681_868_131_868_128e-5,
            ],
        ],
        [
            0.076_572_395_267_477,
            0.075_589_989_251_377_32,
            0.077_079_443_533_851_02,
            0.076_097_037_517_751_35,
            0.029_081_532_267_573_38,
            0.028_896_368_382_782_87,
            0.029_177_100_724_239_45,
            0.028_991_936_839_448_94,
        ],
    );
    check_against_cpp(
        &common,
        &Polynomial2D,
        CpiInterpolationType::Linear,
        [
            [0.0311, 0.068_043_044_319_728_5, 0.008_290_723_149_013_515],
            [0.0311, 0.006_735_448_557_639_426, 0.060_879_673_867_890_1],
            [0.033_14, 0.096_092_057_494_126_44, 0.024_956_073_774_798_74],
            [
                0.036_644_776_424_270_78,
                0.049_810_411_066_226_29,
                2.005_999_155_030_376,
            ],
            [
                0.030_87,
                0.055_320_200_566_334_69,
                0.000_982_021_507_437_587_4,
            ],
        ],
        [
            0.074_517_939_231_661_83,
            0.073_528_033_570_846_2,
            0.075_031_068_125_380_31,
            0.074_038_952_621_589_76,
            0.026_813_767_754_336_66,
            0.026_643_459_505_957_8,
            0.026_902_302_987_691_61,
            0.026_731_360_537_379_15,
        ],
    );
}

/// Not in QuantLib's suite. C++ 1.44 prices the 3-year cap struck at 1% at
/// 1.38 instead of 0.063 when the maturities are given in months, and at 53.7
/// instead of 632 for a nominal of 10000.
#[test]
fn prices_do_not_depend_on_units_and_scale_with_the_nominal() {
    let common = CommonVars::new();
    let reference = common.surface_of(common.flat_quotes());
    let d = reference.option_date_from_tenor(years(3)).unwrap();
    let expected = reference.cap_price(d, 0.01).unwrap();
    assert_close(expected, 0.063_245_148_199_212_45, 1e-11);

    let in_months = common.surface_of(CPICapFloorPriceQuotes {
        maturities: MATURITIES.map(|n| months(12 * n)).to_vec(),
        ..common.flat_quotes()
    });
    assert_close(in_months.cap_price(d, 0.01).unwrap(), expected, 1e-14);

    let nominal = 10_000.0;
    let scaled = common.surface_of(CPICapFloorPriceQuotes {
        nominal,
        cap_prices: price_matrix(&CAP_PRICES, nominal),
        floor_prices: price_matrix(&FLOOR_PRICES, nominal),
        ..common.flat_quotes()
    });
    assert_close(scaled.cap_price(d, 0.01).unwrap(), nominal * expected, 1e-9);

    // an option on a nominal of 500 costs the same from both surfaces
    let option = CPICapFloor::new(CPICapFloorTerms {
        nominal: 500.0,
        strike: 0.01,
        ..common.option_terms(OptionType::Call, d)
    })
    .unwrap();
    for surface in [reference, scaled] {
        let engine = InterpolatingCPICapFloorEngine::new(Arc::new(surface));
        assert_close(engine.calculate(&option).unwrap(), 500.0 * expected, 1e-9);
    }
}

/// Not in QuantLib's suite.
#[test]
fn options_know_their_dates_and_expire() {
    let common = CommonVars::new();
    // 1 June 2013 is a Saturday
    let cap = CPICapFloor::new(common.option_terms(OptionType::Call, june(2013))).unwrap();
    assert_eq!(cap.fixing_date().unwrap(), date(1, Month::April, 2013));
    assert_eq!(cap.payment_date(), date(3, Month::June, 2013));
    assert!(!cap.is_expired(june(2013)).unwrap());
    assert!(cap.is_expired(june(2013) + 1).unwrap());

    let expired = CPICapFloor::new(common.option_terms(OptionType::Call, june(2010) - 1)).unwrap();
    let engine = InterpolatingCPICapFloorEngine::new(Arc::new(common.surface()));
    assert_close(engine.calculate(&expired).unwrap(), 0.0, 0.0);
}

/// Not in QuantLib's suite.
#[test]
fn observation_lags_are_checked() {
    let common = CommonVars::new();
    let option = |lag, observation_interpolation| {
        CPICapFloor::new(CPICapFloorTerms {
            observation_lag: lag,
            observation_interpolation,
            ..common.option_terms(OptionType::Put, june(2015))
        })
    };
    // the index is available after one month
    assert!(option(months(0), CpiInterpolationType::Flat).is_err());
    assert!(option(months(1), CpiInterpolationType::Linear).is_err());
    let short_lag = option(months(1), CpiInterpolationType::Flat).unwrap();
    let engine = InterpolatingCPICapFloorEngine::new(Arc::new(common.surface()));
    assert!(engine.calculate(&short_lag).is_err());
}

/// Not in QuantLib's suite.
#[test]
fn bad_quotes_are_rejected() {
    let common = CommonVars::new();
    let rejects = |quotes| {
        assert!(
            CPICapFloorTermPriceSurface::new(common.evaluation_date, quotes, &Bilinear).is_err()
        );
    };
    let good = common.quotes();
    rejects(CPICapFloorPriceQuotes {
        index: Arc::new(common.rpi.clone_with_ts(None)),
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        nominal: 0.0,
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        cap_strikes: CAP_STRIKES[..3].to_vec(),
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        floor_strikes: vec![-0.01, 0.01, 0.0, 0.02],
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        maturities: [3, 5, 5, 10, 15, 20, 30].map(years).to_vec(),
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        maturities: [3, 5, 7, 10, 15, 20, 30]
            .map(|n| Period::new(n, TimeUnit::Weeks))
            .to_vec(),
        ..good.clone()
    });
    // floor prices must increase with the strike, and cap prices decrease
    rejects(CPICapFloorPriceQuotes {
        floor_prices: good.cap_prices.clone(),
        ..good.clone()
    });
    rejects(CPICapFloorPriceQuotes {
        cap_prices: good.floor_prices.clone(),
        ..good.clone()
    });
    let mut negative = good.cap_prices.clone();
    negative[(3, 0)] = -1.0;
    rejects(CPICapFloorPriceQuotes {
        cap_prices: negative,
        ..good
    });
}

/// Not in QuantLib's suite: values from C++ 1.44.
#[test]
fn the_polynomial_spline_matches_cpp() {
    let x = vec![0.0, 1.0, 3.0, 4.0];
    let y = vec![0.0, 1.0, 2.0, 4.0];
    let mut z = Matrix::zeros(4, 4);
    for (i, &y) in y.iter().enumerate() {
        for (j, &x) in x.iter().enumerate() {
            z[(i, j)] = Real::exp(0.3 * y) * (1.0 + x * x) + x * y;
        }
    }
    let spline = Polynomial2D.interpolate(x.clone(), y.clone(), z).unwrap();
    for (x, y, expected) in [
        (0.5, 0.5, 1.826_371_019_376_366),
        (2.2, 3.1, 21.432_848_965_700_82),
        (3.5, 1.7, 28.166_973_952_916_38),
    ] {
        assert_close(spline.value(x, y).unwrap(), expected, 1e-12);
    }
    assert!(spline.value(4.5, 4.5).is_err());
    assert_close(
        spline.value_with_extrapolation(4.5, 4.5, true).unwrap(),
        98.889_220_787_220_15,
        1e-12,
    );
    assert!(Polynomial2D.interpolate(x, y, Matrix::zeros(3, 4)).is_err());
}
