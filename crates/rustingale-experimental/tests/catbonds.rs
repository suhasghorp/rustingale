//! Port of QuantLib `test-suite/catbonds.cpp`.

use std::sync::Arc;

use rustingale_cashflows::{BlackIborCouponPricer, FloatingRateCouponPricer, set_coupon_pricer};
use rustingale_core::{Compounding, Rate, Real};
use rustingale_engines::DiscountingBondEngine;
use rustingale_experimental::catbonds::{
    BetaRisk, CatBond, CatBondResults, CatEvent, CatRisk, DigitalNotionalRisk, EventPaymentOffset,
    EventSet, MonteCarloCatBondEngine, NoOffset, NotionalPath, NotionalRisk,
    ProportionalNotionalRisk,
};
use rustingale_indexes::ibor::USDLibor;
use rustingale_instruments::{FloatingRateBond, FloatingRateBondTerms, PricingEngine};
use rustingale_termstructures::yields::{BondPriceType, FlatForward, YieldTermStructure};
use rustingale_time::calendars::{UnitedStates, UnitedStatesMarket};
use rustingale_time::daycounters::{Actual360, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, Month,
    Period, Schedule, TimeUnit,
};

const FACE_AMOUNT: Real = 1_000_000.0;
const TOLERANCE: Real = 1.0e-6;

fn date(d: i32, m: Month, y: i32) -> Date {
    Date::new(d, m, y).unwrap()
}

/// `QL_CHECK_CLOSE`: both relative errors within `percent`.
#[track_caller]
fn check_close(expected: Real, actual: Real, percent: Real) {
    let error = (expected - actual).abs();
    assert!(
        error <= percent / 100.0 * expected.abs() && error <= percent / 100.0 * actual.abs(),
        "{actual}, expected {expected} within {percent}%"
    );
}

fn events_start() -> Date {
    date(1, Month::January, 2011)
}

fn events_end() -> Date {
    date(31, Month::December, 2014)
}

fn sample_events() -> Vec<CatEvent> {
    vec![
        CatEvent::new(date(1, Month::February, 2012), 100.0),
        CatEvent::new(date(1, Month::July, 2013), 150.0),
        CatEvent::new(date(5, Month::January, 2014), 50.0),
    ]
}

fn paths(risk: &impl CatRisk, start: Date, end: Date) -> Vec<Vec<CatEvent>> {
    risk.simulation(start, end)
        .unwrap()
        .collect::<Result<_, _>>()
        .unwrap()
}

#[test]
fn test_event_set_for_whole_years() {
    let risk = EventSet::new(sample_events(), events_start(), events_end()).unwrap();
    let paths = paths(
        &risk,
        date(1, Month::January, 2015),
        date(31, Month::December, 2015),
    );
    assert_eq!(
        paths,
        [
            vec![],
            vec![CatEvent::new(date(1, Month::February, 2015), 100.0)],
            vec![CatEvent::new(date(1, Month::July, 2015), 150.0)],
            vec![CatEvent::new(date(5, Month::January, 2015), 50.0)],
        ]
    );
}

#[test]
fn test_event_set_for_irregular_periods() {
    let risk = EventSet::new(sample_events(), events_start(), events_end()).unwrap();
    let paths = paths(
        &risk,
        date(2, Month::January, 2015),
        date(5, Month::January, 2016),
    );
    assert_eq!(
        paths,
        [
            vec![],
            vec![
                CatEvent::new(date(1, Month::July, 2015), 150.0),
                CatEvent::new(date(5, Month::January, 2016), 50.0)
            ],
        ]
    );
}

#[test]
fn test_event_set_for_no_events() {
    let risk = EventSet::new(Vec::new(), events_start(), events_end()).unwrap();
    let paths = paths(
        &risk,
        date(2, Month::January, 2015),
        date(5, Month::January, 2016),
    );
    assert_eq!(paths, [vec![], vec![]]);
}

/// Mean and variance of the number of events and of the total loss per path.
fn moments(risk: &BetaRisk, n: usize) -> [(Real, Real); 2] {
    let simulation = risk
        .simulation(date(2, Month::January, 2015), date(2, Month::January, 2018))
        .unwrap();
    let mut sums = [(0.0, 0.0); 2];
    for path in simulation.take(n) {
        let path = path.unwrap();
        let loss: Real = path.iter().map(|e| e.loss).sum();
        for (sum, x) in sums.iter_mut().zip([path.len() as Real, loss]) {
            sum.0 += x;
            sum.1 += x * x;
        }
    }
    sums.map(|(sum, squares)| {
        let mean = sum / n as Real;
        (mean, squares / n as Real - mean * mean)
    })
}

/// The tolerances are C++'s; with its 1e6 paths, however, one standard error
/// is already 1% of the mean loss and more of its variance, so that the
/// outcome depends on the seed. Ten times as many paths are taken here.
#[test]
fn test_beta_risk() {
    let risk = BetaRisk::new(100.0, 100.0, 10.0, 15.0).unwrap();
    let [(poisson_mean, poisson_var), (mean, var)] = moments(&risk, 10_000_000);
    check_close(3.0 / 100.0, poisson_mean, 2.0);
    check_close(3.0 / 100.0, poisson_var, 5.0);
    check_close(3.0 * 10.0 / 100.0, mean, 1.0);
    check_close(3.0 * (15.0 * 15.0 + 10.0 * 10.0) / 100.0, var, 1.0);
}

fn flat_rate(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, DayCounter::new(Actual360::new())).unwrap())
}

fn today() -> Date {
    date(22, Month::November, 2004)
}

fn risk_free_rate() -> Arc<dyn YieldTermStructure> {
    flat_rate(0.025)
}

fn discount_curve() -> Arc<dyn YieldTermStructure> {
    flat_rate(0.03)
}

fn isma() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISMA))
}

fn terms(spreads: Vec<Rate>) -> FloatingRateBondTerms {
    let index = USDLibor::with_forwarding(Period::new(6, TimeUnit::Months), Some(risk_free_rate()))
        .unwrap()
        .into_ibor();
    let schedule = Schedule::new(
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
        Period::from_frequency(Frequency::Semiannual).unwrap(),
        Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
    .unwrap();
    let mut terms = FloatingRateBondTerms::new(1, FACE_AMOUNT, schedule, Arc::new(index), isma());
    terms.payment_convention = BusinessDayConvention::ModifiedFollowing;
    terms.fixing_days = Some(1);
    terms.gearings = Vec::new();
    terms.spreads = spreads;
    terms.issue_date = Some(date(30, Month::November, 2004));
    terms
}

fn pricer() -> Arc<dyn FloatingRateCouponPricer> {
    Arc::new(BlackIborCouponPricer::new(None))
}

fn cat_bond(spreads: Vec<Rate>, notional_risk: impl NotionalRisk + 'static) -> CatBond {
    let bond = CatBond::floating(terms(spreads), Arc::new(notional_risk)).unwrap();
    set_coupon_pricer(bond.bond().cashflows(), pricer()).unwrap();
    bond
}

fn digital() -> DigitalNotionalRisk {
    DigitalNotionalRisk::new(Arc::new(NoOffset), 100.0)
}

fn proportional() -> ProportionalNotionalRisk {
    ProportionalNotionalRisk::new(Arc::new(NoOffset), 500.0, 1500.0).unwrap()
}

fn no_cat_risk() -> EventSet {
    EventSet::new(
        Vec::new(),
        date(1, Month::January, 2000),
        date(31, Month::December, 2010),
    )
    .unwrap()
}

/// One event in the forty years from 30 November 2004.
fn doom_once_in_ten_periods() -> EventSet {
    EventSet::new(
        vec![CatEvent::new(date(30, Month::November, 2008), 1000.0)],
        date(30, Month::November, 2004),
        date(30, Month::November, 2044),
    )
    .unwrap()
}

struct Valuation {
    results: CatBondResults,
    price: Real,
    yield_rate: Rate,
}

fn engine(risk: impl CatRisk + 'static) -> MonteCarloCatBondEngine {
    MonteCarloCatBondEngine::new(Arc::new(risk), discount_curve(), today())
}

fn value(bond: &CatBond, engine: &MonteCarloCatBondEngine) -> Valuation {
    let results = engine.calculate(bond).unwrap();
    Valuation {
        results,
        price: bond.bond().clean_price(&results.bond, today()).unwrap(),
        yield_rate: bond
            .bond()
            .yield_rate(
                &results.bond,
                &isma(),
                Compounding::Simple,
                Frequency::Annual,
                BondPriceType::Clean,
                today(),
            )
            .unwrap(),
    }
}

fn risk_free(bond: &CatBond) -> Valuation {
    let valuation = value(bond, &engine(no_cat_risk()));
    assert!(valuation.results.loss_probability.abs() < TOLERANCE);
    assert!(valuation.results.exhaustion_probability.abs() < TOLERANCE);
    assert!(valuation.results.expected_loss.abs() < TOLERANCE);
    valuation
}

#[test]
fn test_risk_free_against_floating_rate_bond() {
    let spreads = || vec![0.001, 0.0012, 0.0014, 0.0016];
    // C++'s values with at-par coupons, its default
    let cases = [
        (risk_free_rate(), Vec::new(), 99.874646),
        (discount_curve(), Vec::new(), 97.955904),
        (discount_curve(), spreads(), 98.495459),
    ];
    for (curve, spreads, cached) in cases {
        let bond = FloatingRateBond::new(terms(spreads.clone())).unwrap();
        set_coupon_pricer(bond.bond().cashflows(), pricer()).unwrap();
        let results = DiscountingBondEngine::new(Arc::clone(&curve), today())
            .calculate(&bond)
            .unwrap();
        let price = bond.bond().clean_price(&results, today()).unwrap();

        let cat_bond = cat_bond(spreads, digital());
        let results = MonteCarloCatBondEngine::new(Arc::new(no_cat_risk()), curve, today())
            .calculate(&cat_bond)
            .unwrap();
        let cat_price = cat_bond.bond().clean_price(&results.bond, today()).unwrap();
        assert!((price - cached).abs() <= TOLERANCE, "{price} vs {cached}");
        assert!(
            (cat_price - price).abs() <= TOLERANCE,
            "{cat_price} vs {price}"
        );
    }
}

#[test]
fn test_cat_bond_in_doom_scenario() {
    let doom = EventSet::new(
        vec![CatEvent::new(date(30, Month::November, 2004), 1000.0)],
        date(30, Month::November, 2004),
        date(30, Month::November, 2008),
    )
    .unwrap();
    let bond = cat_bond(Vec::new(), digital());
    let results = engine(doom).calculate(&bond).unwrap();
    let price = bond.bond().clean_price(&results.bond, today()).unwrap();
    assert!(price.abs() < Real::EPSILON, "{price}");
    check_close(1.0, results.loss_probability, TOLERANCE);
    check_close(1.0, results.exhaustion_probability, TOLERANCE);
    check_close(1.0, results.expected_loss, TOLERANCE);
}

#[test]
fn test_cat_bond_with_doom_once_in_ten_years() {
    let bond = cat_bond(Vec::new(), digital());
    let risky = value(&bond, &engine(doom_once_in_ten_periods()));
    check_close(0.1, risky.results.loss_probability, TOLERANCE);
    check_close(0.1, risky.results.exhaustion_probability, TOLERANCE);
    check_close(0.1, risky.results.expected_loss, TOLERANCE);

    let risk_free = risk_free(&bond);
    check_close(risk_free.price * 0.9, risky.price, TOLERANCE);
    assert!(risk_free.yield_rate < risky.yield_rate);
}

#[test]
fn test_cat_bond_with_doom_once_in_ten_years_proportional() {
    let bond = cat_bond(Vec::new(), proportional());
    let risky = value(&bond, &engine(doom_once_in_ten_periods()));
    check_close(0.1, risky.results.loss_probability, TOLERANCE);
    assert!(risky.results.exhaustion_probability.abs() < TOLERANCE);
    check_close(0.05, risky.results.expected_loss, TOLERANCE);

    let risk_free = risk_free(&bond);
    check_close(risk_free.price * 0.95, risky.price, TOLERANCE);
    assert!(risk_free.yield_rate < risky.yield_rate);
}

#[test]
fn test_cat_bond_with_generated_events_proportional() {
    let bond = cat_bond(Vec::new(), proportional());
    let risk = BetaRisk::new(5000.0, 50.0, 500.0, 500.0).unwrap();
    let risky = value(&bond, &engine(risk));
    let results = risky.results;
    assert!(results.loss_probability > 0.0 && results.loss_probability < 1.0);
    assert!(results.exhaustion_probability > 0.0 && results.exhaustion_probability < 1.0);
    assert!(results.expected_loss > 0.0);

    let risk_free = risk_free(&bond);
    assert!(risk_free.price > risky.price);
    assert!(risk_free.yield_rate < risky.yield_rate);
}

// Not in QuantLib's suite.

/// Losses during the life of the bond. Expected values computed with
/// QuantLib 1.44.
#[test]
fn losses_before_maturity_match_quantlib() {
    let events = vec![
        CatEvent::new(date(1, Month::June, 2007), 400.0),
        CatEvent::new(date(1, Month::March, 2006), 700.0),
        CatEvent::new(date(15, Month::July, 2011), 2000.0),
    ];
    let risk = EventSet::new(
        events,
        date(1, Month::January, 2000),
        date(31, Month::December, 2020),
    )
    .unwrap();
    assert_eq!(risk.events()[0].date, date(1, Month::March, 2006));
    let bond = cat_bond(Vec::new(), proportional());
    let Valuation { results, price, .. } = value(&bond, &engine(risk));
    check_close(683458.664353455, results.bond.value, 1.0e-10);
    check_close(683914.455376484, results.bond.settlement_value, 1.0e-10);
    check_close(68.3914455376484, price, 1.0e-10);
    check_close(0.4, results.loss_probability, 1.0e-10);
    check_close(0.2, results.exhaustion_probability, 1.0e-10);
    check_close(0.32, results.expected_loss, 1.0e-10);
}

/// With three events expected per path, C++ would give about 19: it restarts
/// the clock at each event.
#[test]
fn events_arrive_as_a_poisson_process() {
    let risk = BetaRisk::new(100.0, 1.0, 10.0, 15.0).unwrap();
    let [(count_mean, count_var), (loss_mean, loss_var)] = moments(&risk, 1_000_000);
    check_close(3.0, count_mean, 0.5);
    check_close(3.0, count_var, 1.0);
    check_close(30.0, loss_mean, 0.5);
    check_close(3.0 * 325.0, loss_var, 1.0);
}

#[test]
fn generated_events_are_ordered_and_reproducible() {
    let (start, end) = (date(2, Month::January, 2015), date(2, Month::January, 2018));
    let risk = BetaRisk::new(100.0, 0.5, 60.0, 30.0).unwrap();
    let draw = |risk: &BetaRisk| -> Vec<Vec<CatEvent>> {
        risk.simulation(start, end)
            .unwrap()
            .take(1000)
            .collect::<Result<_, _>>()
            .unwrap()
    };
    let paths = draw(&risk);
    for path in &paths {
        assert!(path.is_sorted_by_key(|e| e.date));
        assert!(path.iter().all(|e| (start..=end).contains(&e.date)));
        assert!(path.iter().all(|e| (0.0..=100.0).contains(&e.loss)));
    }
    assert_eq!(paths, draw(&risk));
    assert_ne!(paths, draw(&risk.with_seed(42)));
}

/// Losses close to all or nothing, whose gamma variates underflow.
#[test]
fn extreme_losses_are_finite() {
    let risk = BetaRisk::new(1.0, 1.0, 0.5, 0.4999).unwrap();
    let [(count, _), (loss, _)] = moments(&risk, 100_000);
    check_close(0.5, loss / count, 2.0);
}

#[test]
fn history_handles_leap_days() {
    let risk = EventSet::new(
        vec![
            CatEvent::new(date(29, Month::February, 2000), 1.0),
            CatEvent::new(date(1, Month::March, 2001), 2.0),
        ],
        date(1, Month::January, 2000),
        date(31, Month::December, 2003),
    )
    .unwrap();
    let paths = paths(
        &risk,
        date(29, Month::February, 2016),
        date(28, Month::February, 2017),
    );
    assert_eq!(
        paths,
        [
            vec![CatEvent::new(date(29, Month::February, 2016), 1.0)],
            vec![CatEvent::new(date(1, Month::March, 2016), 2.0)],
            vec![],
        ]
    );
}

#[test]
fn notional_only_falls() {
    struct NextWeek;
    impl EventPaymentOffset for NextWeek {
        fn payment_date(&self, event_date: Date) -> rustingale_core::Result<Date> {
            event_date.checked_add_days(7)
        }
    }
    let first = date(1, Month::June, 2020);
    let mut path = NotionalPath::new();
    path.add_reduction(first + 10, 0.25);
    path.add_reduction(first, 0.5);
    let left = [-1, 0, 9, 10, 100].map(|days| path.notional_rate(first + days));
    assert_eq!(left, [1.0, 0.5, 0.5, 0.25, 0.25]);
    assert_eq!(path.loss(), 0.75);
    assert_eq!(NotionalPath::new().loss(), 0.0);

    let risk = ProportionalNotionalRisk::new(Arc::new(NextWeek), 10.0, 30.0).unwrap();
    let events = [(0, 10.0), (10, 5.0), (20, 50.0), (30, 1.0)]
        .map(|(days, loss)| CatEvent::new(first + days, loss));
    let path = risk.notional_path(&events).unwrap();
    let left = [16, 17, 26, 27].map(|days| path.notional_rate(first + days));
    assert_eq!(left, [1.0, 0.75, 0.75, 0.0]);

    let risk = DigitalNotionalRisk::new(Arc::new(NextWeek), 50.0);
    let path = risk.notional_path(&events).unwrap();
    assert_eq!(path.notional_rate(first + 26), 1.0);
    assert_eq!(path.notional_rate(first + 27), 0.0);
}

#[test]
fn number_of_paths_is_limited() {
    let bond = cat_bond(Vec::new(), digital());
    // the event is on the first day of the second of the ten periods
    for (max_paths, expected) in [(1, 0.0), (2, 0.5), (100, 0.1)] {
        let results = engine(doom_once_in_ten_periods())
            .with_max_paths(max_paths)
            .calculate(&bond)
            .unwrap();
        check_close(expected, results.loss_probability, TOLERANCE);
    }
    assert!(
        engine(doom_once_in_ten_periods())
            .with_max_paths(0)
            .calculate(&bond)
            .is_err()
    );
}

#[test]
fn expired_bond_is_worthless() {
    let bond = cat_bond(Vec::new(), digital());
    let later = date(1, Month::December, 2008);
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(later, 0.03, DayCounter::new(Actual360::new())).unwrap());
    let results = MonteCarloCatBondEngine::new(Arc::new(no_cat_risk()), curve, later)
        .calculate(&bond)
        .unwrap();
    assert_eq!(results.bond.value, 0.0);
    assert_eq!(results.bond.settlement_value, 0.0);
    assert_eq!(results.loss_probability, 0.0);
}

#[test]
fn bad_inputs_are_rejected() {
    // a history shorter than the bond has no scenario (C++ divides by zero)
    let short = EventSet::new(Vec::new(), events_start(), events_end()).unwrap();
    assert!(
        engine(short)
            .calculate(&cat_bond(Vec::new(), digital()))
            .is_err()
    );
    let (start, end) = (events_start(), events_end());
    assert!(EventSet::new(Vec::new(), end, start).is_err());
    assert!(EventSet::new(vec![CatEvent::new(end + 1, 1.0)], start, end).is_err());
    assert!(EventSet::new(vec![CatEvent::new(end, -1.0)], start, end).is_err());
    assert!(EventSet::new(vec![CatEvent::new(end, Real::NAN)], start, end).is_err());
    assert!(no_cat_risk().simulation(end, start).is_err());
    for (max_loss, years, mean, std_dev) in [
        (100.0, 0.0, 10.0, 15.0),
        (100.0, 100.0, 0.0, 15.0),
        (100.0, 100.0, 100.0, 15.0),
        (100.0, 100.0, 10.0, 0.0),
        (100.0, 100.0, 10.0, 30.1),
        (Real::NAN, 100.0, 10.0, 15.0),
    ] {
        assert!(
            BetaRisk::new(max_loss, years, mean, std_dev).is_err(),
            "{max_loss} {years} {mean} {std_dev}"
        );
    }
    let risk = BetaRisk::new(100.0, 100.0, 10.0, 15.0).unwrap();
    assert!(risk.simulation(end, start).is_err());
    assert!(ProportionalNotionalRisk::new(Arc::new(NoOffset), 500.0, 500.0).is_err());
}
