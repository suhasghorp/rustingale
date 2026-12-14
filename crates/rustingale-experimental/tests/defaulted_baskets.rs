//! Credit events, baskets and CDOs some of whose names have defaulted, and
//! distributions of losses. QuantLib 1.44 has no tests of them.

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_cashflows::Coupon;
use rustingale_core::Real;
use rustingale_currencies::{Currency, EURCurrency, USDCurrency};
use rustingale_experimental::{
    Basket, ConstantLossModel, CoveredEvent, CreditEventType, CreditName, DefaultEvent, DefaultKey,
    DefaultSettlement, GaussianCopulaPolicy, IntegralCdoEngine, Issuer, LatentModel,
    LossDistribution, MidPointCdoEngine, RecursiveLossModel, Restructuring, Seniority,
    SyntheticCdo, SyntheticCdoResults, SyntheticCdoTerms, TrancheLossModel,
    probability_of_at_least_n_events, probability_of_n_events,
};
use rustingale_instruments::{PricingEngine, ProtectionSide};
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Date, DayCounter, MakeSchedule, Month, Period, TimeUnit,
};

const HAZARD_RATES: [Real; 10] = [0.001, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09];
const RECOVERY: Real = 0.4;

fn inception() -> Date {
    Date::new(19, Month::March, 2013).unwrap()
}

fn default_date() -> Date {
    Date::new(19, Month::September, 2013).unwrap()
}

fn today() -> Date {
    Date::new(19, Month::March, 2014).unwrap()
}

fn horizon() -> Date {
    Date::new(19, Month::March, 2019).unwrap()
}

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{calculated} instead of {expected}"
    );
}

fn curve(hazard_rate: Real) -> Arc<dyn DefaultProbabilityTermStructure> {
    Arc::new(FlatHazardRate::new(today(), hazard_rate, actual_365()))
}

fn euro() -> Currency {
    EURCurrency::currency()
}

fn contract(seniority: Option<Seniority>) -> DefaultKey {
    DefaultKey::north_american_corporate(
        euro(),
        seniority,
        Period::new(30, TimeUnit::Days),
        1.0e6,
        Some(Restructuring::Full),
    )
}

fn bankruptcy(recovery: Real) -> DefaultEvent {
    DefaultEvent::new(default_date(), CreditEventType::Bankruptcy, euro(), None)
        .with_settlement(DefaultSettlement::uniform(default_date() + 30, recovery).unwrap())
        .unwrap()
}

/// Ten names, the first `defaulted` of which went bankrupt.
fn basket(defaulted: usize) -> Basket {
    let names = HAZARD_RATES
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let events = if i < defaulted {
                vec![bankruptcy(RECOVERY)]
            } else {
                Vec::new()
            };
            let contract = contract(Some(Seniority::SeniorForeign));
            Issuer::new(vec![(contract.clone(), curve(h))], events)
                .exposure(format!("Acme{i}"), 100.0, contract)
                .unwrap()
        })
        .collect();
    Basket::new(inception(), names).unwrap()
}

/// Independent defaults of the names from `defaulted` on.
fn model(defaulted: usize) -> RecursiveLossModel<GaussianCopulaPolicy> {
    let alive = HAZARD_RATES.len() - defaulted;
    let latent = LatentModel::one_factor(0.0, alive, &()).unwrap();
    let defaults = ConstantLossModel::new(latent, vec![RECOVERY; alive]).unwrap();
    RecursiveLossModel::new(Arc::new(defaults), 1).unwrap()
}

/// The losses up to `date` after three defaults.
fn exact_losses(date: Date) -> LossDistribution {
    let probabilities: Vec<_> = HAZARD_RATES[3..]
        .iter()
        .map(|h| 1.0 - (-h * Real::from(date - today()) / 365.0).exp())
        .collect();
    let losses = LossDistribution::homogeneous(60.0, &probabilities).unwrap();
    let points = losses.points().iter().map(|(x, p)| (x + 180.0, *p));
    LossDistribution::new(points.collect()).unwrap()
}

#[test]
fn tranches_bear_settled_and_expected_losses() {
    let model = model(3);
    let exact = exact_losses(horizon());
    // below, around and above the 180 already lost
    for (attachment, detachment) in [
        (0.0, 0.1),
        (0.1, 0.25),
        (0.15, 0.18),
        (0.18, 0.3),
        (0.3, 0.6),
        (0.0, 1.0),
    ] {
        let basket = basket(3).with_tranche(attachment, detachment).unwrap();
        let expected =
            exact.tranche_expected_value(basket.attachment_amount(), basket.detachment_amount());
        let loss = basket
            .expected_tranche_loss(&model, today(), horizon())
            .unwrap();
        // the accuracy of the inverse of the normal distribution
        assert_close(loss, expected, 1e-7);
    }
}

#[test]
fn remaining_basket_has_the_names_alive() {
    let basket = basket(3).with_tranche(0.1, 0.4).unwrap();
    assert_close(basket.settled_loss(today()).unwrap(), 180.0, 1e-12);
    assert_eq!(
        basket
            .defaults(today())
            .map(|(i, event)| (i, event.date()))
            .collect::<Vec<_>>(),
        [0, 1, 2].map(|i| (i, default_date()))
    );
    let remaining = basket.remaining(today()).unwrap().unwrap();
    let names: Vec<_> = remaining.names().iter().map(CreditName::name).collect();
    assert_eq!(
        names,
        [
            "Acme3", "Acme4", "Acme5", "Acme6", "Acme7", "Acme8", "Acme9"
        ]
    );
    // C++ has the probabilities of the first seven names instead
    let probabilities = remaining.default_probabilities(horizon()).unwrap();
    assert_close(
        probabilities[0],
        1.0 - (-0.03 * 1826.0 / 365.0_f64).exp(),
        1e-14,
    );
    assert_close(remaining.attachment_amount(), 0.0, 0.0);
    assert_close(remaining.detachment_amount(), 220.0, 1e-9);

    // all alive the day before
    let before = basket.remaining(default_date() - 1).unwrap().unwrap();
    assert_eq!(before.size(), 10);
    assert_close(basket.settled_loss(default_date() - 1).unwrap(), 0.0, 0.0);
    // a tranche wiped out
    let equity = basket.with_tranche(0.0, 0.18).unwrap();
    assert!(equity.remaining(today()).unwrap().is_none());
    let loss = equity.expected_tranche_loss(&model(3), today(), horizon());
    assert_close(loss.unwrap(), 180.0, 1e-9);
    // a model of all the names does not fit
    let mezzanine = equity.with_tranche(0.1, 0.4).unwrap();
    assert!(
        mezzanine
            .expected_tranche_loss(&model(0), today(), horizon())
            .is_err()
    );
}

fn swap(defaulted: usize, (attachment, detachment): (Real, Real)) -> SyntheticCdo {
    let schedule = MakeSchedule::new()
        .from(inception())
        .to(horizon())
        .with_tenor(Period::new(3, TimeUnit::Months))
        .build()
        .unwrap();
    let basket = basket(defaulted)
        .with_tranche(attachment, detachment)
        .unwrap();
    SyntheticCdo::new(
        Arc::new(basket),
        schedule,
        SyntheticCdoTerms {
            side: ProtectionSide::Seller,
            upfront_rate: 0.0,
            running_rate: 0.05,
            day_counter: DayCounter::new(Actual360::new()),
            payment_convention: BusinessDayConvention::Unadjusted,
            notional: None,
        },
    )
    .unwrap()
}

fn price(swap: &SyntheticCdo, model: &Arc<dyn TrancheLossModel>) -> [SyntheticCdoResults; 2] {
    let discount = Arc::new(FlatForward::continuous(today(), 0.0, actual_365()).unwrap());
    let midpoint = MidPointCdoEngine::new(Arc::clone(model), discount.clone(), today());
    let integral = IntegralCdoEngine::new(Arc::clone(model), discount, today())
        .with_step(Period::new(3, TimeUnit::Months))
        .unwrap();
    [
        midpoint.calculate(swap).unwrap(),
        integral.calculate(swap).unwrap(),
    ]
}

#[test]
fn cdo_after_defaults_protects_from_later_losses_only() {
    let swap = swap(3, (0.1, 0.4));
    let notional = 300.0;
    assert_close(swap.remaining_notional(today()).unwrap(), 220.0, 1e-9);
    assert_close(swap.leverage_factor(), 1.0, 1e-14);
    let expected_loss = |date| exact_losses(date).tranche_expected_value(100.0, 400.0);
    let model: Arc<dyn TrancheLossModel> = Arc::new(model(3));
    for results in price(&swap, &model) {
        // there is no discounting
        let protection = expected_loss(horizon()) - 80.0;
        assert_close(-results.protection_leg_npv, protection, 1e-7);
        let premium: Real = swap
            .premium_leg()
            .iter()
            .filter(|coupon| coupon.accrual_end_date() > today())
            .map(|coupon| {
                let days = coupon.accrual_end_date() - coupon.accrual_start_date();
                let left = notional - expected_loss(coupon.accrual_end_date());
                0.05 * Real::from(days) / 360.0 * left
            })
            .sum();
        assert_close(results.premium_leg_npv, premium, 1e-7);
    }
}

#[test]
fn cdo_of_a_lost_tranche_is_worth_nothing() {
    let swap = swap(3, (0.0, 0.1));
    let model: Arc<dyn TrancheLossModel> = Arc::new(model(3));
    assert_close(swap.remaining_notional(today()).unwrap(), 0.0, 1e-9);
    for results in price(&swap, &model) {
        assert_close(results.value, 0.0, 1e-9);
    }
}

#[test]
fn contracts_are_triggered_by_the_events_they_cover() {
    let senior = contract(Some(Seniority::SeniorForeign));
    let any = contract(None);
    let event = |kind, seniority| DefaultEvent::new(default_date(), kind, euro(), seniority);
    let day = default_date();
    let hit = Some(Seniority::SeniorForeign);

    assert!(event(CreditEventType::Bankruptcy, hit).triggers(&senior, day));
    // C++ has bankruptcies of all the debt trigger nothing
    assert!(event(CreditEventType::Bankruptcy, None).triggers(&senior, day));
    assert!(event(CreditEventType::Bankruptcy, hit).triggers(&any, day));
    let junior = Some(Seniority::PreferenceTier1);
    assert!(!event(CreditEventType::Bankruptcy, junior).triggers(&senior, day));
    let dollars = DefaultEvent::new(
        day,
        CreditEventType::Bankruptcy,
        USDCurrency::currency(),
        None,
    );
    assert!(!dollars.triggers(&senior, day));

    // the grace period and the amount
    let failure = event(CreditEventType::FailureToPay(1.0e6), hit);
    assert!(!failure.triggers(&senior, day + 29));
    assert!(failure.triggers(&senior, day + 30));
    let small = event(CreditEventType::FailureToPay(0.9e6), hit);
    assert!(!small.triggers(&senior, day + 30));

    let full = event(CreditEventType::Restructuring(Restructuring::Full), hit);
    assert!(full.triggers(&senior, day));
    let modified = event(CreditEventType::Restructuring(Restructuring::Modified), hit);
    assert!(!modified.triggers(&senior, day));
    let covers = |covered| DefaultKey::new(vec![covered], euro(), None).unwrap();
    assert!(modified.triggers(&covers(CoveredEvent::Restructuring(None)), day));
    assert!(!event(CreditEventType::Downgrade, hit).triggers(&senior, day));
    for (covered, kind) in [
        (
            CoveredEvent::RepudiationMoratorium,
            CreditEventType::RepudiationMoratorium,
        ),
        (CoveredEvent::Acceleration, CreditEventType::Acceleration),
        (CoveredEvent::Default, CreditEventType::Default),
        (CoveredEvent::Downgrade, CreditEventType::Downgrade),
        (CoveredEvent::Merger, CreditEventType::Merger),
    ] {
        assert!(event(kind, hit).triggers(&covers(covered), day));
        assert!(event(CreditEventType::Bankruptcy, hit).triggers(&covers(covered), day));
        assert!(!failure.triggers(&covers(covered), day + 60));
    }
    let twice = vec![
        CoveredEvent::Restructuring(None),
        CoveredEvent::Restructuring(Some(Restructuring::Full)),
    ];
    assert!(DefaultKey::new(twice, euro(), None).is_err());
}

#[test]
fn issuers_have_a_curve_for_each_contract() {
    let senior = contract(Some(Seniority::SeniorForeign));
    let junior = contract(Some(Seniority::LowerTier2));
    let later = DefaultEvent::new(
        default_date() + 10,
        CreditEventType::Restructuring(Restructuring::Full),
        euro(),
        Some(Seniority::LowerTier2),
    );
    let curves = vec![(senior.clone(), curve(0.01)), (junior.clone(), curve(0.03))];
    let issuer = Issuer::new(curves, vec![later, bankruptcy(0.3)]);
    let probability = |contract: &DefaultKey| {
        let curve = issuer.default_probability(contract).unwrap();
        curve.default_probability(horizon(), false).unwrap()
    };
    assert!(probability(&senior) < probability(&junior));
    assert!(issuer.default_probability(&contract(None)).is_err());
    let count = |start, end, contract| issuer.defaults_between(start, end, contract).count();
    assert_eq!(count(inception(), today(), &senior), 1);
    assert_eq!(count(inception(), today(), &junior), 2);
    // the start is left out and the end is not
    assert_eq!(count(default_date(), today(), &senior), 0);
    assert_eq!(count(inception(), default_date(), &senior), 1);
    let name = issuer.exposure("Acme", 50.0, junior).unwrap();
    assert_eq!(
        name.default_between(inception(), today()).unwrap().date(),
        default_date()
    );
    let basket = Basket::new(inception(), vec![name]).unwrap();
    assert_close(basket.settled_loss(today()).unwrap(), 35.0, 1e-12);
}

#[test]
fn settlements_must_cover_what_was_hit() {
    let event = |kind, seniority| DefaultEvent::new(default_date(), kind, euro(), seniority);
    let settlement = |date, seniority, recovery| {
        DefaultSettlement::new(date, BTreeMap::from([(seniority, recovery)]))
    };
    let senior = Seniority::SeniorForeign;
    let later = default_date() + 30;
    let failure = event(CreditEventType::FailureToPay(2.0e6), Some(senior));
    let settled = failure
        .clone()
        .with_settlement(settlement(later, senior, 0.3).unwrap())
        .unwrap();
    let recovery = settled.settlement().unwrap().recovery_rate(senior);
    assert_close(recovery.unwrap(), 0.3, 0.0);
    let other = settlement(later, Seniority::UpperTier2, 0.3).unwrap();
    assert!(failure.clone().with_settlement(other).is_err());
    let early = settlement(default_date() - 1, senior, 0.3).unwrap();
    assert!(failure.with_settlement(early).is_err());
    assert!(settlement(later, senior, 1.1).is_err());
    // a bankruptcy hits everything
    let partial = settlement(later, senior, 0.3).unwrap();
    let bankruptcy = event(CreditEventType::Bankruptcy, Some(senior));
    assert!(bankruptcy.with_settlement(partial).is_err());

    let recoveries = Seniority::ALL.map(Seniority::conventional_recovery);
    for (recovery, expected) in recoveries.into_iter().zip([0.65, 0.4, 0.2, 0.2, 0.15]) {
        assert_close(recovery, expected, 0.0);
    }
}

#[test]
fn loss_distributions_match_quantlib() {
    let p = [0.1, 0.2, 0.05, 0.3, 0.15];
    let counts = [0.406_98, 0.414_625, 0.151_7, 0.024_85, 0.001_8, 0.000_045];
    let mut at_least = 1.0;
    let homogeneous = LossDistribution::homogeneous(30.0, &p).unwrap();
    for (n, expected) in counts.into_iter().enumerate() {
        assert_close(probability_of_n_events(n, &p), expected, 1e-14);
        assert_close(probability_of_at_least_n_events(n, &p), at_least, 1e-14);
        at_least -= expected;
        let (loss, probability) = homogeneous.points()[n];
        assert_close(loss, 30.0 * n as Real, 0.0);
        assert_close(probability, expected, 1e-14);
    }
    assert_close(probability_of_n_events(6, &p), 0.0, 0.0);

    let binomial = LossDistribution::binomial(5, 30.0, 0.1).unwrap();
    for ((_, p), expected) in binomial
        .points()
        .iter()
        .zip([0.590_49, 0.328_05, 0.072_9, 0.008_1, 0.000_45, 0.000_01])
    {
        assert_close(*p, expected, 1e-14);
    }

    let volumes = [60.0, 30.0, 120.0, 48.0, 72.0];
    let bucketed = LossDistribution::bucketed(&volumes, &p, 330.0, 33).unwrap();
    for ((loss, p), (expected_loss, expected)) in bucketed.points().iter().zip([
        (0.0, 0.406_98),
        (30.0, 0.101_745),
        (48.0, 0.174_42),
        (60.0, 0.045_22),
        (74.266_666_666_7, 0.115_425),
        (90.0, 0.011_305),
        (105.114_503_817, 0.037_335),
    ]) {
        assert_close(*loss, expected_loss, 1e-9);
        assert_close(*p, expected, 1e-14);
    }
    // C++ has 45.93: it takes the middle of the buckets
    assert_close(bucketed.expected_value(), 43.2, 1e-10);
    let simulated = LossDistribution::simulated(&volumes, &p, 100_000, 42).unwrap();
    assert_close(simulated.points()[0].1, 0.406_99, 1e-9);
    assert_close(simulated.points()[1].1, 0.102_39, 1e-9);
}

#[test]
fn loss_distribution_statistics() {
    let losses = LossDistribution::new(vec![(100.0, 0.2), (0.0, 0.5), (50.0, 0.3)]).unwrap();
    assert_close(losses.expected_value(), 35.0, 1e-14);
    assert_close(losses.tranche_expected_value(20.0, 60.0), 17.0, 1e-13);
    assert_close(losses.probability_over(49.0), 0.5, 1e-15);
    assert_close(losses.probability_over(50.0), 0.2, 1e-15);
    for (p, expected) in [
        (0.0, 0.0),
        (0.5, 0.0),
        (0.65, 25.0),
        (0.8, 50.0),
        (0.9, 75.0),
    ] {
        assert_close(losses.percentile(p).unwrap(), expected, 1e-12);
    }
    assert_close(losses.percentile(1.0).unwrap(), 100.0, 1e-12);
    // 25 on average over 0.3 and 75 over 0.2
    assert_close(losses.expected_shortfall(0.5).unwrap(), 45.0, 1e-12);
    assert_close(losses.expected_shortfall(0.9).unwrap(), 87.5, 1e-12);
    let shortfall = |p| losses.tranche_expected_shortfall(50.0, 75.0, p).unwrap();
    assert_close(shortfall(0.8), 18.75, 1e-12);
    assert_close(shortfall(1.0), 25.0, 1e-12);
    let tranche = losses.tranche(20.0, 60.0).unwrap();
    assert_eq!(tranche.points().len(), 3);
    assert_close(tranche.expected_value(), 17.0, 1e-13);

    let other = LossDistribution::binomial(2, 30.0, 0.5).unwrap();
    let both = losses.convolve(&other);
    assert_close(both.expected_value(), 65.0, 1e-12);
    assert_close(both.points().iter().map(|(_, p)| p).sum(), 1.0, 1e-14);
    // 50 + 30
    assert_close(
        both.probability_over(79.0) - both.probability_over(81.0),
        0.15,
        1e-14,
    );

    assert!(LossDistribution::new(vec![(0.0, 0.5)]).is_err());
    assert!(LossDistribution::new(vec![(-1.0, 1.0)]).is_err());
    assert!(LossDistribution::homogeneous(30.0, &[1.1]).is_err());
    assert!(LossDistribution::homogeneous(-30.0, &[0.1]).is_err());
    assert!(LossDistribution::bucketed(&[1.0], &[0.1, 0.2], 1.0, 10).is_err());
    assert!(LossDistribution::bucketed(&[1.0], &[0.1], 1.0, 0).is_err());
    assert!(LossDistribution::simulated(&[1.0], &[0.1], 0, 42).is_err());
    assert!(losses.percentile(1.1).is_err());
    assert!(losses.tranche(60.0, 20.0).is_err());
}
