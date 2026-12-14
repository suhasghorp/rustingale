//! Port of QuantLib `test-suite/inflationcapfloor.cpp`.
//!
//! C++'s `CommonVars` declares a local `observationLag` of two months for
//! the curve's helpers, shadowing the member used everywhere else, which
//! stays a null period: the legs, the volatility surface and the parity
//! swaps observe with no lag. The port keeps that.

use std::sync::Arc;

use rustingale_cashflows::{Leg, YoYInflationLeg};
use rustingale_core::{Quote, Rate, Real, SimpleQuote, Volatility};
use rustingale_engines::{
    DiscountingSwapEngine, YearOnYearInflationSwapHelper, YoYInflationCapFloorEngine,
};
use rustingale_indexes::{CpiInterpolationType, Index, InflationIndex, UKRPI, YoYInflationIndex};
use rustingale_instruments::{
    CapFloorType, PricingEngine, SwapType, YearOnYearInflationSwap, YearOnYearInflationSwapTerms,
    YoYInflationCapFloor,
};
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::{
    ConstantYoYOptionletVolatility, FlatForward, PiecewiseYoYInflationCurve, VolatilityType,
    YieldTermStructure, YoYInflationTermStructure, YoYOptionletVolatilitySurface,
};
use rustingale_time::calendars::united_kingdom::UnitedKingdom;
use rustingale_time::daycounters::{
    ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// Which engine C++'s `makeEngine` builds.
#[derive(Debug, Clone, Copy)]
enum Pricer {
    Black,
    UnitDisplacedBlack,
    Bachelier,
}

const PRICERS: [Pricer; 3] = [Pricer::Black, Pricer::UnitDisplacedBlack, Pricer::Bachelier];

struct CommonVars {
    calendar: Calendar,
    evaluation_date: Date,
    dc: DayCounter,
    /// C++'s member `observationLag`, never set: a null period.
    observation_lag: Period,
    iir: Arc<YoYInflationIndex>,
    nominal_ts: Arc<dyn YieldTermStructure>,
}

/// UK RPI fixings from January 2005, monthly.
const FIX_DATA: [Real; 31] = [
    189.9, 189.9, 189.6, 190.5, 191.6, 192.0, 192.2, 192.2, 192.6, 193.1, 193.3, 193.6, 194.1,
    193.4, 194.2, 195.0, 196.5, 197.7, 198.5, 198.5, 199.2, 200.1, 200.4, 201.1, 202.7, 201.6,
    203.1, 204.4, 205.4, 206.2, 207.3,
];

/// Year-on-year swap quotes, in percent.
const YY_DATA: [(i32, Month, i32, Real); 15] = [
    (13, Month::August, 2008, 2.95),
    (13, Month::August, 2009, 2.95),
    (13, Month::August, 2010, 2.93),
    (15, Month::August, 2011, 2.955),
    (13, Month::August, 2012, 2.945),
    (13, Month::August, 2013, 2.985),
    (13, Month::August, 2014, 3.01),
    (13, Month::August, 2015, 3.035),
    (13, Month::August, 2016, 3.055),
    (13, Month::August, 2017, 3.075),
    (13, Month::August, 2019, 3.105),
    (15, Month::August, 2022, 3.135),
    (13, Month::August, 2027, 3.155),
    (13, Month::August, 2032, 3.145),
    (13, Month::August, 2037, 3.145),
];

impl CommonVars {
    fn new() -> Self {
        let calendar = Calendar::new(UnitedKingdom::default());
        let evaluation_date = calendar.adjust(date(13, Month::August, 2007), ModifiedFollowing);
        let dc = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));

        let rpi_schedule = MakeSchedule::new()
            .from(date(1, Month::January, 2005))
            .to(date(13, Month::August, 2007))
            .with_tenor(Period::new(1, TimeUnit::Months))
            .with_calendar(calendar.clone())
            .with_convention(ModifiedFollowing)
            .build()
            .unwrap();
        let rpi = Arc::new(UKRPI::default().into_zero_inflation());
        for (d, &f) in rpi_schedule.dates().iter().zip(&FIX_DATA) {
            rpi.add_fixing(*d, f, false).unwrap();
        }
        let iir = Arc::new(YoYInflationIndex::from_underlying(Arc::clone(&rpi), None));
        let nominal_ts: Arc<dyn YieldTermStructure> = Arc::new(
            FlatForward::continuous(
                evaluation_date,
                0.05,
                DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
            )
            .unwrap(),
        );

        // the curve's helpers observe with a two-month lag
        let helpers: Vec<Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>> = YY_DATA
            .iter()
            .map(|&(d, m, y, rate)| {
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(rate / 100.0));
                Arc::new(
                    YearOnYearInflationSwapHelper::new(
                        quote,
                        Period::new(2, TimeUnit::Months),
                        None,
                        date(d, m, y),
                        calendar.clone(),
                        ModifiedFollowing,
                        dc.clone(),
                        Arc::clone(&iir),
                        CpiInterpolationType::Flat,
                        Arc::clone(&nominal_ts),
                        PillarChoice::LastRelevantDate,
                        None,
                        evaluation_date,
                    )
                    .unwrap(),
                ) as Arc<dyn BootstrapHelper<dyn YoYInflationTermStructure>>
            })
            .collect();
        let curve: Arc<dyn YoYInflationTermStructure> = Arc::new(
            PiecewiseYoYInflationCurve::new(
                evaluation_date,
                rpi.last_fixing_date().unwrap(),
                YY_DATA[0].3 / 100.0,
                iir.frequency(),
                dc.clone(),
                helpers,
                None,
                Linear,
            )
            .unwrap(),
        );
        let iir = Arc::new(YoYInflationIndex::from_underlying(rpi, Some(curve)));
        Self {
            calendar,
            evaluation_date,
            dc,
            observation_lag: Period::new(0, TimeUnit::Days),
            iir,
            nominal_ts,
        }
    }

    /// Annual YoY coupons on a nominal of a million over `length` years.
    fn make_yoy_leg(&self, start_date: Date, length: i32) -> Leg {
        let end_date = self
            .calendar
            .advance(start_date, length, TimeUnit::Years, Unadjusted, false)
            .unwrap();
        let schedule = Schedule::new(
            start_date,
            end_date,
            Period::from_frequency(Frequency::Annual).unwrap(),
            self.calendar.clone(),
            Unadjusted,
            Unadjusted,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
        .unwrap();
        YoYInflationLeg::new(
            schedule,
            self.calendar.clone(),
            Arc::clone(&self.iir),
            self.observation_lag,
            CpiInterpolationType::Flat,
        )
        .with_notionals(vec![1_000_000.0])
        .with_payment_day_counter(self.dc.clone())
        .with_payment_adjustment(ModifiedFollowing)
        .build()
        .unwrap()
    }

    fn volatility(&self, volatility: Arc<dyn Quote>) -> Arc<dyn YoYOptionletVolatilitySurface> {
        Arc::new(
            ConstantYoYOptionletVolatility::from_settlement_days_with_quote(
                volatility,
                self.evaluation_date,
                0,
                self.calendar.clone(),
                ModifiedFollowing,
                self.dc.clone(),
                self.observation_lag,
                Frequency::Annual,
                false,
                -1.0,
                100.0,
                VolatilityType::ShiftedLognormal,
                0.0,
            )
            .unwrap(),
        )
    }

    fn make_engine(&self, volatility: Volatility, pricer: Pricer) -> YoYInflationCapFloorEngine {
        let vol = self.volatility(Arc::new(SimpleQuote::new(volatility)));
        let (iir, nominal) = (Arc::clone(&self.iir), Arc::clone(&self.nominal_ts));
        match pricer {
            Pricer::Black => YoYInflationCapFloorEngine::black(iir, vol, nominal),
            Pricer::UnitDisplacedBlack => {
                YoYInflationCapFloorEngine::unit_displaced_black(iir, vol, nominal)
            }
            Pricer::Bachelier => YoYInflationCapFloorEngine::bachelier(iir, vol, nominal),
        }
    }
}

fn npv(engine: &YoYInflationCapFloorEngine, instrument: &YoYInflationCapFloor) -> Real {
    engine.calculate(instrument).unwrap().value
}

/// The sum of `instrument`'s optionlets priced alone.
fn optionlets_npv(engine: &YoYInflationCapFloorEngine, instrument: &YoYInflationCapFloor) -> Real {
    (0..instrument.yoy_leg().len())
        .map(|m| npv(engine, &instrument.optionlet(m).unwrap()))
        .sum()
}

const LENGTHS: [i32; 8] = [1, 2, 3, 5, 7, 10, 15, 20];
const VOLS: [Volatility; 5] = [0.001, 0.005, 0.010, 0.015, 0.020];

/// C++ `testConsistency`: cap minus floor is the collar, and each is the
/// sum of its optionlets (C++ checks those only once the first check has
/// failed; here always).
#[test]
fn test_consistency() {
    let vars = CommonVars::new();
    let rates = [0.01, 0.025, 0.029, 0.03, 0.031, 0.035, 0.07];
    for pricer in PRICERS {
        for length in LENGTHS {
            let leg = vars.make_yoy_leg(vars.evaluation_date, length);
            for cap_rate in rates {
                for floor_rate in rates {
                    for vol in VOLS {
                        let engine = vars.make_engine(vol, pricer);
                        let cap = YoYInflationCapFloor::cap(leg.clone(), vec![cap_rate]).unwrap();
                        let floor =
                            YoYInflationCapFloor::floor(leg.clone(), vec![floor_rate]).unwrap();
                        let collar = YoYInflationCapFloor::collar(
                            leg.clone(),
                            vec![cap_rate],
                            vec![floor_rate],
                        )
                        .unwrap();
                        let what = format!(
                            "{pricer:?}, {length} years, vol {vol}, cap {cap_rate}, floor {floor_rate}"
                        );
                        let (c, f, k) = (
                            npv(&engine, &cap),
                            npv(&engine, &floor),
                            npv(&engine, &collar),
                        );
                        assert!(
                            ((c - f) - k).abs() <= 1e-6,
                            "{what}: cap {c} - floor {f} != collar {k}"
                        );
                        for (name, instrument, value) in [
                            ("cap", &cap, c),
                            ("floor", &floor, f),
                            ("collar", &collar, k),
                        ] {
                            let sum = optionlets_npv(&engine, instrument);
                            assert!(
                                (value - sum).abs() <= 1e-6,
                                "{what}: {name} {value} != optionlets {sum}"
                            );
                        }
                    }
                }
            }
        }
    }
}

/// C++ `testParity`: cap minus floor is the payer YoY swap at the strike.
/// YoY coupons fix in arrears, so unlike nominal caps the first optionlet
/// counts.
#[test]
fn test_parity() {
    let vars = CommonVars::new();
    let strikes = [0., 0.025, 0.029, 0.03, 0.031, 0.035, 0.07];
    let swap_engine =
        DiscountingSwapEngine::new(Arc::clone(&vars.nominal_ts), vars.evaluation_date);
    for pricer in PRICERS {
        for length in LENGTHS {
            let leg = vars.make_yoy_leg(vars.evaluation_date, length);
            let from = vars.nominal_ts.reference_date();
            let to = from
                .checked_add_period(Period::new(length, TimeUnit::Years))
                .unwrap();
            let yoy_schedule = MakeSchedule::new()
                .from(from)
                .to(to)
                .with_tenor(Period::new(1, TimeUnit::Years))
                .with_calendar(Calendar::new(UnitedKingdom::default()))
                .with_convention(Unadjusted)
                .backwards()
                .build()
                .unwrap();
            for strike in strikes {
                let swap = YearOnYearInflationSwap::new(YearOnYearInflationSwapTerms {
                    swap_type: SwapType::Payer,
                    nominal: 1_000_000.0,
                    fixed_schedule: yoy_schedule.clone(),
                    fixed_rate: strike,
                    fixed_day_count: vars.dc.clone(),
                    yoy_schedule: yoy_schedule.clone(),
                    yoy_index: Arc::clone(&vars.iir),
                    observation_lag: vars.observation_lag,
                    interpolation: CpiInterpolationType::Flat,
                    spread: 0.0,
                    yoy_day_count: vars.dc.clone(),
                    payment_calendar: Calendar::new(UnitedKingdom::default()),
                    payment_convention: ModifiedFollowing,
                })
                .unwrap();
                let swap_npv = swap_engine.calculate(&swap).unwrap().value;
                for vol in VOLS {
                    let engine = vars.make_engine(vol, pricer);
                    let cap = npv(
                        &engine,
                        &YoYInflationCapFloor::cap(leg.clone(), vec![strike]).unwrap(),
                    );
                    let floor = npv(
                        &engine,
                        &YoYInflationCapFloor::floor(leg.clone(), vec![strike]).unwrap(),
                    );
                    assert!(
                        ((cap - floor) - swap_npv).abs() <= 1e-6,
                        "{pricer:?}, {length} years, strike {strike}, vol {vol}: cap {cap} - floor {floor} != swap {swap_npv}"
                    );
                }
            }
        }
    }
}

/// C++ `testVolatilityQuoteObservability`, as far as it applies: C++ moves
/// the quote under a priced cap. Rust quotes are immutable, so a surface on
/// a quote of 0.02 prices like a constant 0.02, and differently from 0.01.
#[test]
fn test_volatility_quote_observability() {
    let vars = CommonVars::new();
    let leg = vars.make_yoy_leg(vars.evaluation_date, 2);
    let cap = YoYInflationCapFloor::cap(leg, vec![0.0295]).unwrap();
    let on_quote = |q: Real| {
        let engine = YoYInflationCapFloorEngine::black(
            Arc::clone(&vars.iir),
            vars.volatility(Arc::new(SimpleQuote::new(q))),
            Arc::clone(&vars.nominal_ts),
        );
        npv(&engine, &cap)
    };
    let quoted = on_quote(0.01);
    let moved = on_quote(0.02);
    assert!(
        (moved - quoted).abs() > 1.0,
        "the NPV did not move with the quote: {moved}"
    );

    let other = vars.make_yoy_leg(vars.evaluation_date, 2);
    let fixed = YoYInflationCapFloor::cap(other, vec![0.0295]).unwrap();
    let expected = npv(&vars.make_engine(0.02, Pricer::Black), &fixed);
    assert!(
        ((moved - expected) / expected).abs() < 1e-10,
        "{moved} vs {expected}"
    );
}

/// C++ `testCachedValue`: near-the-money two-year caps and floors at 1%
/// volatility, against C++'s cached values and QuantLib's exact ones.
#[test]
fn test_cached_value() {
    let vars = CommonVars::new();
    let k = 0.0295;
    let leg = vars.make_yoy_leg(vars.evaluation_date, 2);
    let cap = YoYInflationCapFloor::cap(leg.clone(), vec![k]).unwrap();
    let floor = YoYInflationCapFloor::floor(leg, vec![k]).unwrap();
    for (pricer, cached_cap, cached_floor, tolerance) in [
        (Pricer::Black, 219.452, 314.641, 0.02),
        (Pricer::UnitDisplacedBlack, 9114.61, 9209.8, 0.22),
        (Pricer::Bachelier, 8852.4, 8947.59, 0.22),
    ] {
        let engine = vars.make_engine(0.01, pricer);
        let (c, f) = (npv(&engine, &cap), npv(&engine, &floor));
        assert!(
            (c - cached_cap).abs() < tolerance,
            "{pricer:?}: cap {c}, cached {cached_cap}"
        );
        assert!(
            (f - cached_floor).abs() < tolerance,
            "{pricer:?}: floor {f}, cached {cached_floor}"
        );
    }
}

/// Caps and floors over pricers, lengths and strikes at 1% volatility,
/// against QuantLib's values (Rust-only).
#[test]
fn test_against_quantlib() {
    // (pricer, years, strike, cap, floor), from QuantLib v1.44
    const QUANTLIB: [(usize, i32, Rate, Real, Real); 36] = [
        (0, 1, 0.0, 28059.787173010456, 0.0),
        (0, 1, 0.0295, 111.94188839906779, 111.94188839906779),
        (0, 1, 0.035, 1.4165793909987038e-64, 5231.4857441205986),
        (0, 2, 0.0, 54657.290536053995, 0.0),
        (0, 2, 0.0295, 219.44144780507173, 314.6419168223361),
        (0, 2, 0.035, 8.9227439342380654e-34, 10303.292012335642),
        (0, 5, 0.0, 127392.98449265008, 0.0),
        (0, 5, 0.0295, 1046.3080827316978, 916.0515662706747),
        (0, 5, 0.035, 4.1403353196033156e-12, 23596.692767235272),
        (0, 20, 0.0, 389304.4384748945, 0.0),
        (0, 20, 0.0295, 26553.006606256928, 928.61212187830779),
        (0, 20, 0.035, 145.56991037525006, 42325.929390330173),
        (1, 1, 0.0, 28064.884484019673, 5.0973110091264724),
        (1, 1, 0.0295, 3906.5821731131869, 3906.5821731131869),
        (1, 1, 0.035, 1844.4892701282208, 7075.9750142485555),
        (1, 2, 0.0, 54759.07774812467, 101.7872120706252),
        (1, 2, 0.0295, 9114.4027362884226, 9209.6032053058098),
        (1, 2, 0.035, 4961.6653725016376, 15264.957384836991),
        (1, 5, 0.0, 129105.04263595743, 1712.058143307373),
        (1, 5, 0.0295, 29230.40087960862, 29100.144363148029),
        (1, 5, 0.035, 19082.773258496989, 42679.466025731759),
        (1, 20, 0.0, 417968.911364222, 28664.472889327331),
        (1, 20, 0.0295, 155169.69397899142, 129545.29949461413),
        (1, 20, 0.035, 123078.84475432805, 165259.20423428179),
        (2, 1, 0.0, 28064.119560998079, 4.3323879876269826),
        (2, 1, 0.0295, 3794.656095721919, 3794.656095721919),
        (2, 1, 0.035, 1738.8129557908146, 6970.2986999114128),
        (2, 2, 0.0, 54749.434445303435, 92.14390924944469),
        (2, 2, 0.0295, 8852.1955985639088, 8947.3960675811722),
        (2, 2, 0.035, 4703.7177462902091, 15007.009758625853),
        (2, 5, 0.0, 128998.89497234995, 1605.9104796998713),
        (2, 5, 0.0295, 28394.493046375344, 28264.236529914324),
        (2, 5, 0.035, 18220.367075929393, 41817.059843164658),
        (2, 20, 0.0, 416732.60901917331, 27428.170544278753),
        (2, 20, 0.0295, 150954.21803040153, 125329.82354602295),
        (2, 20, 0.035, 118530.54028525263, 160710.89976520755),
    ];
    let vars = CommonVars::new();
    for (p, years, strike, quantlib_cap, quantlib_floor) in QUANTLIB {
        let engine = vars.make_engine(0.01, PRICERS[p]);
        let leg = vars.make_yoy_leg(vars.evaluation_date, years);
        let cap = npv(
            &engine,
            &YoYInflationCapFloor::cap(leg.clone(), vec![strike]).unwrap(),
        );
        let floor = npv(
            &engine,
            &YoYInflationCapFloor::floor(leg, vec![strike]).unwrap(),
        );
        for (what, c, q) in [("cap", cap, quantlib_cap), ("floor", floor, quantlib_floor)] {
            assert!(
                (c - q).abs() <= 1e-8 * q.abs().max(1.0),
                "{:?}, {years} years, strike {strike}: {what} {c}, QuantLib {q}",
                PRICERS[p]
            );
        }
    }
}

/// The instrument's checks and the engine's other results (Rust-only).
#[test]
fn test_errors_and_results() {
    let vars = CommonVars::new();
    let leg = vars.make_yoy_leg(vars.evaluation_date, 3);
    assert!(
        YoYInflationCapFloor::cap(leg.clone(), vec![])
            .unwrap_err()
            .to_string()
            .contains("no strikes given")
    );
    assert!(
        YoYInflationCapFloor::floor(leg.clone(), vec![])
            .unwrap_err()
            .to_string()
            .contains("no strikes given")
    );
    let error = YoYInflationCapFloor::new(CapFloorType::Collar, leg.clone(), vec![0.03], vec![])
        .unwrap_err();
    assert!(error.to_string().contains("no floor rates given"));
    let error = YoYInflationCapFloor::new(CapFloorType::Collar, leg.clone(), vec![], vec![0.03])
        .unwrap_err();
    assert!(error.to_string().contains("no cap rates given"));

    let collar = YoYInflationCapFloor::collar(leg.clone(), vec![0.03], vec![0.02]).unwrap();
    assert_eq!(collar.cap_rates(), &[0.03; 3]);
    assert_eq!(collar.floor_rates(), &[0.02; 3]);
    assert!(
        collar
            .optionlet(3)
            .unwrap_err()
            .to_string()
            .contains("4 optionlet does not exist, only 3")
    );
    assert_eq!(collar.start_date(), Some(vars.evaluation_date));
    assert!(collar.last_yoy_inflation_coupon().is_some());

    let engine = vars.make_engine(0.01, Pricer::Black);
    let results = engine.calculate(&collar).unwrap();
    assert!(results.optionlets_std_dev.is_none());
    let cap_results = engine
        .calculate(&YoYInflationCapFloor::cap(leg.clone(), vec![0.03]).unwrap())
        .unwrap();
    let std_devs = cap_results.optionlets_std_dev.unwrap();
    assert_eq!(std_devs.len(), 3);
    assert!(std_devs.iter().all(|&s| s > 0.0));
    assert_eq!(
        cap_results.optionlets_atm_forward,
        results.optionlets_atm_forward
    );
    assert!((cap_results.optionlets_price.iter().sum::<Real>() - cap_results.value).abs() < 1e-12);

    // without a YoY curve the engine cannot forecast
    let curveless = YoYInflationCapFloorEngine::black(
        Arc::new(vars.iir.clone_with_ts(None)),
        vars.volatility(Arc::new(SimpleQuote::new(0.01))),
        Arc::clone(&vars.nominal_ts),
    );
    assert!(curveless.calculate(&collar).is_err());
}

/// A seasoned cap on a geared YoY leg with a spread and a one-month
/// observation lag (Rust-only): the optionlets' strikes are net of the
/// spread and gearing, the first one fixed before the volatility's base
/// date is worth its discounted intrinsic value, and the instrument's ATM
/// rate, maturity and expiry follow its leg.
#[test]
fn test_seasoned_geared_cap() {
    use rustingale_instruments::Instrument;
    use rustingale_time::daycounters::Actual360;

    let vars = CommonVars::new();
    let eval = vars.evaluation_date;
    let schedule = Schedule::new(
        date(10, Month::September, 2006),
        date(10, Month::September, 2009),
        Period::from_frequency(Frequency::Annual).unwrap(),
        vars.calendar.clone(),
        Unadjusted,
        Unadjusted,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();
    let dc = DayCounter::new(Actual360::new());
    let leg = YoYInflationLeg::new(
        schedule,
        vars.calendar.clone(),
        Arc::clone(&vars.iir),
        Period::new(1, TimeUnit::Months),
        CpiInterpolationType::Flat,
    )
    .with_notionals(vec![1_000_000.0])
    .with_payment_day_counter(dc)
    .with_payment_adjustment(ModifiedFollowing)
    .with_gearing(1.5)
    .with_spread(0.002)
    .build()
    .unwrap();
    let cap = YoYInflationCapFloor::cap(leg.clone(), vec![0.02]).unwrap();
    let optionlets = cap.optionlets().unwrap();
    assert_eq!(optionlets.len(), 3);
    for o in &optionlets {
        assert_eq!(o.cap_rate, Some((0.02 - 0.002) / 1.5));
        assert_eq!(o.floor_rate, None);
    }
    // the first coupon fixes on 10 August 2007, before the evaluation date
    let first = &optionlets[0];
    assert_eq!(first.fixing_date, date(10, Month::August, 2007));
    assert!(first.pay_date > eval);
    assert!((first.accrual_time - 365.0 / 360.0).abs() < 1e-15);

    let results = vars
        .make_engine(0.01, Pricer::Black)
        .calculate(&cap)
        .unwrap();
    let std_devs = results.optionlets_std_dev.unwrap();
    assert_eq!(std_devs[0], 0.0);
    assert!(std_devs[1] > 0.0);
    let forward = results.optionlets_atm_forward[0];
    let intrinsic = 1_000_000.0
        * 1.5
        * vars.nominal_ts.discount(first.pay_date, false).unwrap()
        * first.accrual_time
        * (forward - (0.02 - 0.002) / 1.5).max(0.0);
    assert!(intrinsic > 0.0);
    assert!(
        (results.optionlets_price[0] - intrinsic).abs() <= 1e-9 * intrinsic,
        "{} vs {intrinsic}",
        results.optionlets_price[0]
    );

    // the ATM rate is the leg's rates averaged with its BPS weights
    let (mut weighted, mut weights) = (0.0, 0.0);
    for cf in &leg {
        let coupon = cf.as_coupon().unwrap();
        let w = coupon.nominal()
            * coupon.accrual_period()
            * vars.nominal_ts.discount(cf.date(), false).unwrap();
        weighted += coupon.rate(eval).unwrap() * w;
        weights += w;
    }
    let atm = cap.atm_rate(vars.nominal_ts.as_ref(), eval).unwrap();
    assert!(
        (atm - weighted / weights).abs() < 1e-12,
        "{atm} vs {}",
        weighted / weights
    );

    assert_eq!(cap.maturity_date(), Some(date(10, Month::September, 2009)));
    assert!(!cap.is_expired(eval).unwrap());
    assert!(!cap.is_expired(date(9, Month::September, 2009)).unwrap());
    assert!(cap.is_expired(date(11, Month::September, 2009)).unwrap());
}
