//! Port of QuantLib `test-suite/inflationcpibond.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{CPILeg, CashFlows, Leg};
use rustingale_core::{Quote, Real, SimpleQuote};
use rustingale_engines::{DiscountingBondEngine, ZeroCouponInflationSwapHelper};
use rustingale_indexes::{CpiInterpolationType, Index, InflationIndex, UKRPI, ZeroInflationIndex};
use rustingale_instruments::{CPIBond, CPIBondTerms, Instrument, PricingEngine};
use rustingale_math::interpolations::Linear;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::{
    FlatForward, PiecewiseZeroInflationCurve, YieldTermStructure, ZeroInflationTermStructure,
};
use rustingale_time::calendars::united_kingdom::UnitedKingdom;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn uk() -> Calendar {
    Calendar::new(UnitedKingdom::default())
}

struct CommonVars {
    evaluation_date: Date,
    ii: Arc<ZeroInflationIndex>,
    y_ts: Arc<dyn YieldTermStructure>,
}

/// UK RPI fixings from July 2007, monthly.
const FIX_DATA: [Real; 27] = [
    206.1, 207.3, 208.0, 208.9, 209.7, 210.9, 209.8, 211.4, 212.1, 214.0, 215.1, 216.8, 216.5,
    217.2, 218.4, 217.7, 216.0, 212.9, 210.1, 211.4, 211.3, 211.5, 212.8, 213.4, 213.4, 213.4,
    214.4,
];

/// Zero-coupon swap quotes, in percent.
const ZCIIS_DATA: [(i32, Month, i32, Real); 17] = [
    (25, Month::November, 2010, 3.0495),
    (25, Month::November, 2011, 2.93),
    (26, Month::November, 2012, 2.9795),
    (25, Month::November, 2013, 3.029),
    (25, Month::November, 2014, 3.1425),
    (25, Month::November, 2015, 3.211),
    (25, Month::November, 2016, 3.2675),
    (25, Month::November, 2017, 3.3625),
    (25, Month::November, 2018, 3.405),
    (25, Month::November, 2019, 3.48),
    (25, Month::November, 2021, 3.576),
    (25, Month::November, 2024, 3.649),
    (26, Month::November, 2029, 3.751),
    (27, Month::November, 2034, 3.77225),
    (25, Month::November, 2039, 3.77),
    (25, Month::November, 2049, 3.734),
    (25, Month::November, 2059, 3.714),
];

impl CommonVars {
    fn new() -> Self {
        let evaluation_date = uk().adjust(date(25, Month::November, 2009), ModifiedFollowing);
        let day_counter = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
        let rpi_schedule = MakeSchedule::new()
            .from(date(1, Month::July, 2007))
            .to(date(1, Month::September, 2009))
            .with_frequency(Frequency::Monthly)
            .unwrap()
            .build()
            .unwrap();
        let rpi = Arc::new(UKRPI::default().into_zero_inflation());
        for (d, &f) in rpi_schedule.dates().iter().zip(&FIX_DATA) {
            rpi.add_fixing(*d, f, false).unwrap();
        }
        let y_ts: Arc<dyn YieldTermStructure> =
            Arc::new(FlatForward::continuous(evaluation_date, 0.05, day_counter.clone()).unwrap());
        let helpers: Vec<Arc<dyn BootstrapHelper<dyn ZeroInflationTermStructure>>> = ZCIIS_DATA
            .iter()
            .map(|&(d, m, y, rate)| {
                let quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(rate / 100.0));
                Arc::new(
                    ZeroCouponInflationSwapHelper::new(
                        quote,
                        months(2),
                        None,
                        date(d, m, y),
                        uk(),
                        ModifiedFollowing,
                        day_counter.clone(),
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
        let cpi_ts: Arc<dyn ZeroInflationTermStructure> = Arc::new(
            PiecewiseZeroInflationCurve::new(
                evaluation_date,
                rpi.last_fixing_date().unwrap(),
                rpi.frequency(),
                day_counter,
                helpers,
                None,
                Linear,
            )
            .unwrap(),
        );
        let ii = Arc::new(rpi.clone_with_ts(Some(cpi_ts)));
        Self {
            evaluation_date,
            ii,
            y_ts,
        }
    }
}

/// Semiannual from 2 October 2007 to 2 October 2052.
fn fixed_schedule() -> Schedule {
    MakeSchedule::new()
        .from(date(2, Month::October, 2007))
        .to(date(2, Month::October, 2052))
        .with_tenor(months(6))
        .with_calendar(uk())
        .with_convention(Unadjusted)
        .backwards()
        .build()
        .unwrap()
}

const NOTIONAL: Real = 1_000_000.0;
const BASE_CPI: Real = 206.1;

/// C++ `testCleanPrice`: a CPI bond's dirty and clean prices.
#[test]
fn test_clean_price() {
    let common = CommonVars::new();
    let bond = CPIBond::new(CPIBondTerms::new(
        3,
        NOTIONAL,
        Some(BASE_CPI),
        months(3),
        Arc::clone(&common.ii),
        CpiInterpolationType::Flat,
        fixed_schedule(),
        vec![0.1],
        DayCounter::new(Actual365Fixed::new()),
    ))
    .unwrap();
    let engine = DiscountingBondEngine::new(Arc::clone(&common.y_ts), common.evaluation_date);
    let results = engine.calculate(&bond).unwrap();
    let eval = common.evaluation_date;
    let dirty = bond.bond().dirty_price(&results, eval).unwrap();
    assert!((dirty - 396.47045891).abs() <= 1e-8, "dirty price {dirty}");
    let clean = bond.bond().clean_price(&results, eval).unwrap();
    assert!((clean - 394.79676679).abs() <= 1e-8, "clean price {clean}");

    assert_eq!(bond.frequency(), Frequency::Semiannual);
    assert_eq!(bond.base_cpi(), Some(BASE_CPI));
    assert!(!bond.growth_only());
    assert_eq!(bond.bond().notionals(), &[NOTIONAL, 0.0]);
    assert_eq!(bond.bond().redemptions().len(), 1);

    // alive until its last flow is paid
    let last = bond.bond().cashflows().last().unwrap().date();
    assert!(!bond.is_expired(eval).unwrap());
    assert!(!bond.is_expired(last - 1).unwrap());
    assert!(bond.is_expired(last + 1).unwrap());
}

/// C++ `testCPILegWithoutBaseCPI`: a leg observing its base CPI on a base
/// date prices like one given that CPI.
#[test]
fn test_cpi_leg_without_base_cpi() {
    let common = CommonVars::new();
    let leg = |base: Option<Real>| -> Leg {
        let mut leg = CPILeg::new(fixed_schedule(), Arc::clone(&common.ii), base, months(3))
            .with_subtract_inflation_nominal(false)
            .with_notional(NOTIONAL)
            .with_fixed_rates(vec![0.1])
            .with_payment_day_counter(DayCounter::new(Actual365Fixed::new()))
            .with_observation_interpolation(CpiInterpolationType::Flat)
            .with_payment_adjustment(ModifiedFollowing)
            .with_payment_calendar(uk());
        if base.is_none() {
            leg = leg.with_base_date(date(1, Month::July, 2007));
        }
        leg.build().unwrap()
    };
    let eval = common.evaluation_date;
    let settlement = uk()
        .advance(eval, 3, TimeUnit::Days, ModifiedFollowing, false)
        .unwrap();
    let clean = |leg: &Leg| {
        let npv = CashFlows::npv(
            leg,
            common.y_ts.as_ref(),
            false,
            Some(settlement),
            Some(settlement),
            eval,
        )
        .unwrap();
        let accrued = CashFlows::accrued_amount(leg, false, settlement, eval).unwrap();
        (npv - accrued) * 100.0 / NOTIONAL
    };
    let with_base_date = clean(&leg(None));
    let with_base_cpi = clean(&leg(Some(BASE_CPI)));
    assert!(
        (with_base_date - with_base_cpi).abs() <= 1e-8,
        "base date {with_base_date}, base CPI {with_base_cpi}"
    );
    assert!(
        (with_base_date - 394.79676680).abs() <= 1e-8,
        "{with_base_date}"
    );
}
