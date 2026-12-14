//! Cap/floor engines on short-rate models and the cap builders, which
//! QuantLib's test suite does not cover. The values come from programs linked
//! to QuantLib 1.44.

use std::sync::{Arc, RwLock};

use rustingale_core::{Natural, Rate, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticCapFloorEngine, BlackCapFloorEngine, Gaussian1dCapFloorEngine, MakeCapFloor,
    MakeYoYInflationCapFloor, McAccuracy, McHullWhiteCapFloorEngine, TreeCapFloorEngine,
    YoYInflationCapFloorEngine,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_indexes::inflation::UKRPI;
use rustingale_indexes::{CpiInterpolationType, IborIndex, Index, YoYInflationIndex};
use rustingale_instruments::{
    CapFloor, CapFloorResults,
    CapFloorType::{self, Cap, Collar, Floor},
    PricingEngine,
};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_models::{
    AnalyticCapFloorPricer, BlackKarasinski, G2, Gaussian1dCapFloorPricer, Gsr, HullWhite, Vasicek,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::inflation::InterpolatedYoYInflationCurve;
use rustingale_termstructures::volatility::{ConstantYoYOptionletVolatility, VolatilityType};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::{Target, UnitedKingdom};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeGrid, TimeUnit,
};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn today() -> Date {
    date(15, Month::February, 2002)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

type Engine = Box<dyn PricingEngine<CapFloor, Results = CapFloorResults>>;

struct Market {
    curve: Arc<dyn YieldTermStructure>,
    index: Arc<IborIndex>,
    hull_white: Arc<HullWhite>,
}

impl Market {
    fn new() -> Self {
        let settlement = date(19, Month::February, 2002);
        let curve: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(
                settlement,
                0.048_758_25,
                DayCounter::new(Actual365Fixed::new()),
            )
            .unwrap(),
        );
        let index = Euribor::with_forwarding(months(6), Some(Arc::clone(&curve))).unwrap();
        let hull_white = Arc::new(HullWhite::new(Arc::clone(&curve), 0.05, 0.01).unwrap());
        Self {
            curve,
            index: Arc::new(index.into()),
            hull_white,
        }
    }

    fn cap_floor(&self, kind: CapFloorType) -> CapFloor {
        MakeCapFloor::new(kind, years(5), Arc::clone(&self.index), today())
            .with_strike(0.05)
            .with_nominal(100.0)
            .build()
            .unwrap()
    }

    fn analytic(&self) -> Engine {
        let model = Arc::new(RwLock::new(self.hull_white.as_ref().clone()));
        Box::new(AnalyticCapFloorEngine::new(
            AnalyticCapFloorPricer::new(model),
            today(),
        ))
    }

    fn tree(&self) -> Engine {
        Box::new(TreeCapFloorEngine::new(
            Arc::clone(&self.hull_white),
            100,
            today(),
        ))
    }

    fn gaussian(&self) -> Engine {
        let gsr = Gsr::new(Arc::clone(&self.curve), Vec::new(), &[0.01], 0.05, 60.0).unwrap();
        Box::new(Gaussian1dCapFloorEngine::new(
            Gaussian1dCapFloorPricer::new(Arc::new(RwLock::new(gsr))),
            today(),
        ))
    }

    fn sobol(&self) -> Engine {
        Box::new(
            McHullWhiteCapFloorEngine::<LowDiscrepancy>::new(
                Arc::clone(&self.hull_white),
                McAccuracy::Samples(65_535),
                today(),
            )
            .unwrap(),
        )
    }

    fn pseudo(&self) -> McHullWhiteCapFloorEngine<PseudoRandom> {
        McHullWhiteCapFloorEngine::new(
            Arc::clone(&self.hull_white),
            McAccuracy::Samples(1000),
            today(),
        )
        .unwrap()
        .with_seed(42)
    }
}

#[track_caller]
fn assert_close(actual: Real, expected: Real, tolerance: Real) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "{actual} is not {expected}, off by {}",
        (actual - expected).abs()
    );
}

fn value(engine: &Engine, cap_floor: &CapFloor) -> Real {
    engine.calculate(cap_floor).unwrap().value
}

#[test]
fn engines_match_cpp() {
    let market = Market::new();
    let g2 = G2::with_defaults(Arc::clone(&market.curve)).unwrap();
    let vasicek = Vasicek::new(0.05, 0.1, 0.05, 0.01, 0.0).unwrap();
    let black_karasinski = BlackKarasinski::with_defaults(Arc::clone(&market.curve)).unwrap();
    let engines: [(&str, Engine, [Real; 2], Real); 7] = [
        (
            "Hull-White",
            market.analytic(),
            [1.941_389_858_532_92, 2.462_588_894_310_06],
            1e-12,
        ),
        (
            "G2",
            Box::new(AnalyticCapFloorEngine::new(
                AnalyticCapFloorPricer::new(Arc::new(RwLock::new(g2))),
                today(),
            )),
            [1.192_251_089_928_6, 1.713_450_125_705_73],
            1e-12,
        ),
        (
            "Vasicek",
            Box::new(AnalyticCapFloorEngine::new(
                AnalyticCapFloorPricer::with_term_structure(
                    Arc::new(RwLock::new(vasicek)),
                    Arc::clone(&market.curve),
                ),
                today(),
            )),
            [1.952_249_162_420_12, 2.099_870_470_076_22],
            1e-12,
        ),
        (
            "Hull-White tree",
            market.tree(),
            [1.946_259_775_256_82, 2.467_458_811_033_91],
            1e-11,
        ),
        (
            "Black-Karasinski tree",
            Box::new(TreeCapFloorEngine::new(
                Arc::new(black_karasinski),
                100,
                today(),
            )),
            [0.764_887_247_954_28, 1.286_086_279_298_23],
            1e-8,
        ),
        (
            "GSR",
            market.gaussian(),
            [1.936_500_526_553_34, 2.456_839_513_070_33],
            1e-11,
        ),
        (
            "Monte Carlo",
            market.sobol(),
            [1.935_311_006_481_35, 2.456_612_957_912_37],
            1e-10,
        ),
    ];
    for (kind, i) in [(Cap, 0), (Floor, 1)] {
        let cap_floor = market.cap_floor(kind);
        assert_eq!(cap_floor.floating_leg().len(), 9);
        assert_eq!(cap_floor.start_date(), Some(date(19, Month::August, 2002)));
        for (name, engine, expected, tolerance) in &engines {
            let actual = value(engine, &cap_floor);
            assert!(
                (actual - expected[i]).abs() <= *tolerance,
                "{name}, {kind}: {actual}, expected {}",
                expected[i]
            );
        }
    }
}

#[test]
fn monte_carlo_settings_match_cpp() {
    let market = Market::new();
    for (kind, plain, error, bridged) in [
        (
            Cap,
            1.899_891_892_612_1,
            0.079_873_070_266_049_4,
            1.892_893_713_821_2,
        ),
        (
            Floor,
            2.502_700_133_196_26,
            0.085_601_495_198_368_8,
            2.418_839_904_874_15,
        ),
    ] {
        let cap_floor = market.cap_floor(kind);
        let results = market.pseudo().calculate(&cap_floor).unwrap();
        assert_close(results.value, plain, 1e-11);
        assert_close(results.error_estimate.unwrap(), error, 1e-12);
        let engine = market
            .pseudo()
            .with_brownian_bridge(true)
            .with_antithetic_variate(true);
        assert_close(engine.calculate(&cap_floor).unwrap().value, bridged, 1e-11);
    }
    assert!(
        McHullWhiteCapFloorEngine::<LowDiscrepancy>::new(
            Arc::clone(&market.hull_white),
            McAccuracy::Tolerance {
                tolerance: 0.1,
                max_samples: None
            },
            today(),
        )
        .is_err()
    );
}

/// C++'s Monte Carlo engine prices the collar at 0.9143, its floor.
#[test]
fn a_collar_is_its_cap_less_its_floor() {
    let market = Market::new();
    let leg = market.cap_floor(Cap).floating_leg().clone();
    let cap = CapFloor::cap(leg.clone(), vec![0.055]).unwrap();
    let floor = CapFloor::floor(leg.clone(), vec![0.04]).unwrap();
    let collar = CapFloor::collar(leg, vec![0.055], vec![0.04]).unwrap();
    for (engine, expected, tolerance) in [
        (
            market.analytic(),
            [1.187_387_112_872, 0.918_190_666_548_639],
            1e-12,
        ),
        (
            market.tree(),
            [1.196_073_358_594_73, 0.923_443_952_068_121],
            1e-11,
        ),
        (
            market.gaussian(),
            [1.183_741_673_786_41, 0.914_200_525_905_635],
            1e-11,
        ),
        (
            market.sobol(),
            [1.181_984_535_074_43, 0.914_332_489_274_559],
            1e-10,
        ),
    ] {
        let (cap, floor) = (value(&engine, &cap), value(&engine, &floor));
        assert_close(cap, expected[0], tolerance);
        assert_close(floor, expected[1], tolerance);
        assert_close(value(&engine, &collar), cap - floor, 1e-11);
    }
}

/// C++'s tree fails on a cap whose first period has begun, and its Gaussian
/// engine does not discount that period's payment.
#[test]
fn a_running_cap() {
    let market = Market::new();
    market
        .index
        .add_fixing(date(15, Month::November, 2001), 0.06, false)
        .unwrap();
    let cap = MakeCapFloor::new(Cap, years(3), Arc::clone(&market.index), today())
        .with_strike(0.05)
        .with_nominal(100.0)
        .with_effective_date(date(19, Month::November, 2001), false)
        .build()
        .unwrap();
    assert_eq!(cap.floating_leg().len(), 6);
    let first = cap.optionlet(0).unwrap();

    assert_close(value(&market.analytic(), &cap), 1.294_667_183_862_85, 1e-12);
    assert_close(value(&market.sobol(), &cap), 1.289_567_227_504_3, 1e-10);
    // the GSR value less what C++ leaves undiscounted
    let undiscounted = 0.505_555_555_555_555;
    let known = 0.499_513_863_479_414;
    assert_close(
        value(&market.gaussian(), &cap),
        1.295_566_097_466_06 - undiscounted + known,
        1e-11,
    );
    for engine in [
        market.analytic(),
        market.gaussian(),
        market.tree(),
        market.sobol(),
    ] {
        assert_close(value(&engine, &first), known, 1e-11);
    }
    // the tree is as close to the formula as on a cap still to start
    assert_close(value(&market.tree(), &cap), 1.294_667_183_862_85, 5e-3);
}

#[test]
fn a_tree_on_a_given_grid() {
    let market = Market::new();
    let cap = market.cap_floor(Cap);
    let times: Vec<Real> = cap
        .optionlets(today())
        .unwrap()
        .iter()
        .flat_map(|o| [o.start_date, o.end_date])
        .map(|d| market.curve.time_from_reference(d))
        .collect();
    let grid = TimeGrid::from_mandatory_times_with_steps(times, 100).unwrap();
    let engine = TreeCapFloorEngine::new(Arc::clone(&market.hull_white), 1, today());
    assert_close(
        engine.with_time_grid(grid).calculate(&cap).unwrap().value,
        1.946_259_775_256_82,
        1e-11,
    );
}

#[test]
fn optionlets_add_up() {
    let market = Market::new();
    let cap = market.cap_floor(Cap);
    for engine in [market.analytic(), market.gaussian()] {
        let results = engine.calculate(&cap).unwrap();
        assert_eq!(results.optionlets_price.len(), 9);
        assert_close(results.optionlets_price.iter().sum(), results.value, 1e-13);
        for (i, price) in results.optionlets_price.iter().enumerate() {
            assert_close(value(&engine, &cap.optionlet(i).unwrap()), *price, 1e-13);
        }
        assert!(results.optionlets_atm_forward.iter().all(Option::is_some));
    }
}

#[test]
fn builder_matches_cpp() {
    let market = Market::new();
    let engine = BlackCapFloorEngine::new(
        Arc::clone(&market.curve),
        0.2,
        DayCounter::new(Actual365Fixed::new()),
        0.0,
        today(),
    );
    let npv = |c: &CapFloor| engine.calculate(c).unwrap().value;
    let strike = |rates: &[Rate]| rates[0];
    let make = |kind, n| MakeCapFloor::new(kind, years(n), Arc::clone(&market.index), today());

    let forward = make(Cap, 5)
        .with_atm_strike(Arc::clone(&market.curve))
        .with_forward_start(months(6))
        .build()
        .unwrap();
    assert_eq!(forward.floating_leg().len(), 10);
    assert_eq!(forward.start_date(), Some(date(19, Month::August, 2002)));
    assert_eq!(forward.maturity_date(), Some(date(20, Month::August, 2007)));
    assert_close(strike(forward.cap_rates()), 0.048_682_117_351_013_8, 1e-14);
    assert_eq!(forward.floor_rates(), []);
    assert_close(npv(&forward), 0.026_102_230_845_119_4, 1e-14);

    let last = make(Floor, 5)
        .with_atm_strike(Arc::clone(&market.curve))
        .with_nominal(1000.0)
        .as_optionlet(true)
        .build()
        .unwrap();
    assert_eq!(last.floating_leg().len(), 1);
    assert_eq!(last.start_date(), Some(date(21, Month::August, 2006)));
    assert_close(strike(last.floor_rates()), 0.048_679_689_358_867_7, 1e-14);
    assert_close(npv(&last), 3.240_974_425_063_29, 1e-11);

    let quarterly = make(Cap, 3)
        .with_strike(0.05)
        .with_effective_date(date(1, Month::March, 2002), false)
        .with_tenor(months(3))
        .build()
        .unwrap();
    assert_eq!(quarterly.floating_leg().len(), 12);
    assert_close(npv(&quarterly), 0.009_852_867_794_783_43, 1e-14);

    assert!(make(Cap, 3).build().is_err());
    let collar = make(Collar, 3).with_strike(0.05).build().unwrap();
    assert_eq!(collar.cap_rates(), collar.floor_rates());
}

#[test]
fn yoy_builder_matches_cpp() {
    let nominal = Market::new().curve;
    let act365 = || DayCounter::new(Actual365Fixed::new());
    let first = |year| date(1, Month::December, year);
    let curve = InterpolatedYoYInflationCurve::new(
        today(),
        vec![first(2001), first(2005), first(2031)],
        vec![0.02, 0.025, 0.03],
        Frequency::Monthly,
        act365(),
        None,
    )
    .unwrap();
    let rpi = Arc::new(UKRPI::new(None).into_zero_inflation());
    for (i, month) in [Month::October, Month::November, Month::December]
        .into_iter()
        .enumerate()
    {
        let level = 110.0 + i as Real;
        rpi.add_fixing(date(1, month, 2000), level, false).unwrap();
        rpi.add_fixing(date(1, month, 2001), level + 3.0, false)
            .unwrap();
    }
    let index = Arc::new(YoYInflationIndex::from_underlying(
        rpi,
        Some(Arc::new(curve)),
    ));
    let volatility = ConstantYoYOptionletVolatility::from_settlement_days_with_quote(
        Arc::new(SimpleQuote::new(0.01)),
        today(),
        0,
        Calendar::new(Target::new()),
        BusinessDayConvention::ModifiedFollowing,
        act365(),
        months(2),
        Frequency::Monthly,
        false,
        -1.0,
        100.0,
        VolatilityType::ShiftedLognormal,
        0.0,
    )
    .unwrap();
    let engine = YoYInflationCapFloorEngine::bachelier(
        Arc::clone(&index),
        Arc::new(volatility),
        Arc::clone(&nominal),
    );
    let make = |kind, years: Natural| {
        MakeYoYInflationCapFloor::new(
            kind,
            Arc::clone(&index),
            years,
            Calendar::new(UnitedKingdom::default()),
            months(2),
            CpiInterpolationType::Flat,
            today(),
        )
    };
    let npv = |c| engine.calculate(c).unwrap().value;

    let cap = make(Cap, 5).with_strike(0.025).build().unwrap();
    assert_eq!(cap.yoy_leg().len(), 5);
    assert_close(npv(&cap), 25_434.068_220_556_4, 1e-6);

    let floor = make(Floor, 5)
        .with_atm_strike(Arc::clone(&nominal))
        .with_nominal(1000.0)
        .with_fixing_days(2)
        .with_forward_start(months(6))
        .build()
        .unwrap();
    assert_eq!(floor.start_date(), Some(date(19, Month::August, 2002)));
    assert_eq!(floor.maturity_date(), Some(date(19, Month::August, 2007)));
    assert_close(floor.floor_rates()[0], 0.023_864_288_280_670_6, 1e-14);
    assert_close(npv(&floor), 30.464_373_105_267_4, 1e-9);

    let last = make(Cap, 5)
        .with_strike(0.025)
        .with_effective_date(date(1, Month::March, 2002))
        .as_optionlet(true)
        .with_payment_day_counter(DayCounter::new(Actual360::new()))
        .with_payment_adjustment(BusinessDayConvention::Following)
        .build()
        .unwrap();
    assert_eq!(last.start_date(), Some(date(1, Month::March, 2006)));
    assert_close(npv(&last), 7_222.135_712_438_99, 1e-7);

    // C++ declares this and does not define it
    let later = make(Cap, 5)
        .with_strike(0.025)
        .with_first_caplet_excluded()
        .build()
        .unwrap();
    assert_eq!(later.yoy_leg().len(), 4);
    let only = cap.optionlet(0).unwrap();
    assert_close(npv(&later) + npv(&only), npv(&cap), 1e-8);

    assert!(make(Cap, 5).build().is_err());
    assert!(make(Cap, 0).with_strike(0.025).build().is_err());
}
