//! Port of QuantLib `test-suite/nthtodefault.cpp`.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real};
use rustingale_experimental::{
    Basket, ConstantLossModel, Copula, CreditName, DefaultCountModel, GaussianCopulaPolicy,
    IntegralNtdEngine, LatentModel, NthToDefault, NthToDefaultResults, NthToDefaultTerms,
    SimulatedDefaultModel, StudentCopulaOrders, StudentCopulaPolicy,
};
use rustingale_instruments::{Instrument, PricingEngine, ProtectionSide};
use rustingale_termstructures::credit::FlatHazardRate;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period, Schedule, TimeUnit,
};

use ProtectionSide::{Buyer, Seller};

const RECOVERY: Real = 0.4;

fn as_of() -> Date {
    Date::new(31, Month::August, 2006).unwrap()
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn basket(hazard_rates: &[Rate]) -> Arc<Basket> {
    let names = hazard_rates
        .iter()
        .enumerate()
        .map(|(i, &h)| {
            let curve = Arc::new(FlatHazardRate::new(as_of(), h, a365()));
            CreditName::new(
                format!("Name{i}"),
                100.0 / hazard_rates.len() as Real,
                curve,
            )
            .unwrap()
        })
        .collect();
    Arc::new(Basket::new(as_of(), names).unwrap())
}

fn schedule() -> Schedule {
    MakeSchedule::new()
        .from(Date::new(1, Month::September, 2006).unwrap())
        .to(Date::new(1, Month::September, 2011).unwrap())
        .with_tenor(Period::new(3, TimeUnit::Months))
        .with_calendar(Calendar::new(Target::new()))
        .build()
        .unwrap()
}

fn terms(rank: usize, side: ProtectionSide) -> NthToDefaultTerms {
    NthToDefaultTerms {
        rank,
        side,
        upfront_rate: 0.0,
        premium_rate: 0.02,
        day_counter: DayCounter::new(Actual360::new()),
        nominal: 1000.0,
        settles_premium_accrual: true,
    }
}

fn swap(basket: &Arc<Basket>, terms: NthToDefaultTerms) -> NthToDefault {
    NthToDefault::new(Arc::clone(basket), schedule(), terms).unwrap()
}

fn curve(reference: Date) -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            reference,
            0.05,
            a365(),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn model<C: Copula>(
    correlation: Real,
    names: usize,
    parameters: &C::Parameters,
) -> ConstantLossModel<C> {
    ConstantLossModel::new(
        LatentModel::one_factor(correlation, names, parameters).unwrap(),
        vec![RECOVERY; names],
    )
    .unwrap()
}

fn gaussian(correlation: Real, names: usize) -> ConstantLossModel<GaussianCopulaPolicy> {
    model(correlation, names, &())
}

fn student(correlation: Real, names: usize) -> ConstantLossModel<StudentCopulaPolicy> {
    model(correlation, names, &StudentCopulaOrders::one_factor(5, 5))
}

fn engine(model: impl DefaultCountModel + 'static) -> IntegralNtdEngine {
    IntegralNtdEngine::new(
        Period::new(1, TimeUnit::Weeks),
        Arc::new(model),
        curve(as_of()),
        as_of(),
    )
    .unwrap()
}

/// Checks a fair premium against Hull and White's spread in basis points.
fn check_spread(what: &str, results: &NthToDefaultResults, expected: Real, tolerance: Real) {
    let difference = 1.0e4 * results.fair_premium.unwrap() - expected;
    assert!(
        (difference / expected).abs() < tolerance || difference.abs() < 1.0,
        "{what}: {difference} bp from {expected}"
    );
}

/// Checks the value, premium leg, protection leg and fair premium against
/// QuantLib 1.44's.
fn check_quantlib(what: &str, r: &NthToDefaultResults, quantlib: [Real; 4], tolerance: Real) {
    let calculated = [
        r.value,
        r.premium_leg_npv,
        r.protection_leg_npv,
        r.fair_premium.unwrap() * 1.0e4,
    ];
    let expected = [quantlib[0], quantlib[1], quantlib[2], quantlib[3] * 1.0e4];
    for (c, e) in calculated.iter().zip(&expected) {
        assert!(
            (c - e).abs() <= tolerance * e.abs().max(1.0),
            "{what}: {calculated:?} against {expected:?}"
        );
    }
    let legs = r.premium_leg_npv + r.accrual_npv + r.protection_leg_npv + r.upfront_npv;
    assert!((legs - r.value).abs() < 1.0e-12);
}

/// Hull and White's table 3 for correlations of 0, 0.3 and 0.6, and the fair
/// premiums of QuantLib 1.44.
#[test]
fn test_gauss() {
    let spreads: [[Real; 3]; 10] = [
        [603.0, 440.0, 293.0],
        [98.0, 139.0, 137.0],
        [12.0, 53.0, 79.0],
        [1.0, 21.0, 49.0],
        [0.0, 8.0, 31.0],
        [0.0, 3.0, 19.0],
        [0.0, 1.0, 12.0],
        [0.0, 0.0, 7.0],
        [0.0, 0.0, 3.0],
        [0.0, 0.0, 1.0],
    ];
    #[rustfmt::skip]
    let quantlib = [
        [0.059463650108951535, 0.043442324231003603, 0.028929856327905845],
        [0.0097618894603300546, 0.013756424604375029, 0.013594990261015677],
        [0.0012115383859279771, 0.0052638030659838582, 0.0078632846066109142],
        [0.00010395658384303762, 0.0021151091106052654, 0.0048652780185116486],
        [6.2210315001489674e-06, 0.00084541531800573001, 0.0030696833587293914],
        [2.6073866352531587e-07, 0.00032366561523631865, 0.0019202125676197935],
        [7.5326763733045256e-09, 0.00011405222410435046, 0.0011593863099316497],
        [1.4330339157095729e-10, 3.4956227814977354e-05, 0.00065154966902872095],
        [1.6194191905709871e-12, 8.4050432511637064e-06, 0.00031799348833385288],
        [0.0, 1.2165568655333447e-06, 0.00011029996324582533],
    ];
    let basket = basket(&[0.01; 10]);
    for (j, correlation) in [0.0, 0.3, 0.6].into_iter().enumerate() {
        let engine = engine(gaussian(correlation, 10));
        for (i, row) in spreads.iter().enumerate() {
            let results = engine
                .calculate(&swap(&basket, terms(i + 1, Seller)))
                .unwrap();
            let what = format!("rank {}, correlation {correlation}", i + 1);
            check_spread(&what, &results, row[j], 0.015);
            let difference = results.fair_premium.unwrap() - quantlib[i][j];
            assert!(difference.abs() < 1.0e-12, "{what}: {difference:e}");
        }
    }
}

/// Hull and White's table 3 for t factors of order 5 and a correlation of
/// 0.3, and the values of QuantLib 1.44, whose quantiles of the latent
/// variables are accurate to 1e-6 only.
#[test]
fn test_student() {
    #[rustfmt::skip]
    let cases = [
        (455.0, [-92.184384859024703, 73.716850183865077, -166.65363724482006, 0.044757703859159038]),
        (116.0, [36.406630563955702, 85.586596280798332, -49.406705789120792, 0.011514924809784421]),
        (44.0, [68.993067148308768, 87.883126770903971, -18.977355660523749, 0.0043144854951449345]),
        (22.0, [79.184884150003157, 88.529957100074824, -9.3882856870362303, 0.0021198938017707148]),
        (13.0, [83.367749752506811, 88.792469983628877, -5.4497873423327139, 0.0012271872246386254]),
        (8.0, [85.516198958929337, 88.930204284447782, -3.4297552153220163, 0.00077119982514390381]),
        (5.0, [86.805861788218792, 89.015249458193807, -2.2195672401491175, 0.0004986366849053552]),
        (4.0, [87.668937807461617, 89.073861296560665, -1.4113964427203185, 0.00031688171235559457]),
        (2.0, [88.298012757847019, 89.117856085781426, -0.82362241469778485, 0.0001848310823972659]),
        (1.0, [88.794249558456144, 89.153209122720924, -0.36061460479571456, 8.0896226623236527e-05]),
    ];
    let basket = basket(&[0.01; 10]);
    let engine = engine(student(0.3, 10));
    for (i, (spread, quantlib)) in cases.into_iter().enumerate() {
        let results = engine
            .calculate(&swap(&basket, terms(i + 1, Seller)))
            .unwrap();
        let what = format!("rank {}", i + 1);
        check_spread(&what, &results, spread, 0.017);
        check_quantlib(&what, &results, quantlib, 2.0e-6);
    }
}

#[test]
fn unequal_names_match_quantlib() {
    #[rustfmt::skip]
    let quantlib = [
        [72.645877411161223, -75.674423082325788, 148.99369544465202, 0.039030243242654118],
        [-55.475696722243818, -86.910899792142004, 31.580070451607931, 0.0072551357541981183],
        [-83.712675363326099, -88.858131639848096, 5.1692579550006625, 0.0011631740584415937],
        [-88.651400128227522, -89.151373889832485, 0.50229287737361705, 0.00011268021782161289],
    ];
    let basket = basket(&[0.005, 0.01, 0.02, 0.04]);
    let engine = engine(gaussian(0.3, 4));
    for (i, quantlib) in quantlib.into_iter().enumerate() {
        let results = engine
            .calculate(&swap(&basket, terms(i + 1, Buyer)))
            .unwrap();
        check_quantlib(&format!("rank {}", i + 1), &results, quantlib, 1.0e-11);
    }
}

#[test]
fn default_statistics_match_quantlib() {
    let date = Date::new(1, Month::September, 2009).unwrap();
    let equal = basket(&[0.01; 10]);
    let check = |calculated: Real, expected: Real, tolerance: Real| {
        assert!(
            (calculated - expected).abs() < tolerance,
            "{calculated} against {expected}"
        );
    };
    for (correlation, at_least_three, of_defaults) in [
        (0.0, 0.0026634294875063436, 0.0),
        (0.3, 0.020300444013868067, 0.077396022501297582),
        (0.6, 0.036214509564296581, 0.240114670117411),
    ] {
        let model = gaussian(correlation, 10);
        check(
            model.probability_of_at_least(&equal, 3, date).unwrap(),
            at_least_three,
            1.0e-12,
        );
        // the integral behind it is accurate to about 1e-9
        check(
            model.default_correlation(&equal, date, 0, 1).unwrap(),
            of_defaults,
            1.0e-9,
        );
        check(
            model.default_correlation(&equal, date, 2, 2).unwrap(),
            1.0,
            1.0e-15,
        );
        assert!(model.default_correlation(&equal, date, 0, 10).is_err());
        check(
            model.probability_of_at_least(&equal, 0, date).unwrap(),
            1.0,
            1.0e-9,
        );
        assert!(
            model.probability_of_at_least(&equal, 11, date).unwrap() == 0.0,
            "more defaults than names"
        );
    }
    let model = student(0.3, 10);
    check(
        model.probability_of_at_least(&equal, 3, date).unwrap(),
        0.016591604068489113,
        1.0e-7,
    );
    check(
        model.default_correlation(&equal, date, 0, 1).unwrap(),
        0.10442714201873535,
        1.0e-6,
    );
}

/// C++ keeps this check in a comment: it needs a million simulated default
/// times for its tolerance.
#[test]
fn simulated_defaults_agree_with_the_quadrature() {
    let basket = basket(&[0.01; 10]);
    let model = gaussian(0.3, 10);
    let simulated = SimulatedDefaultModel::new(&model, 65_535).unwrap();
    assert_eq!(simulated.scenarios(), 65_535);
    let date = Date::new(1, Month::September, 2011).unwrap();
    for n in 1..=4 {
        let expected = model.probability_of_at_least(&basket, n, date).unwrap();
        let calculated = simulated.probability_of_at_least(&basket, n, date).unwrap();
        assert!(
            (calculated - expected).abs() < 1.0e-3,
            "at least {n}: {calculated} against {expected}"
        );
    }
    let engine = engine(simulated);
    for (rank, spread) in [(1, 440.0), (2, 139.0), (3, 53.0)] {
        let results = engine
            .calculate(&swap(&basket, terms(rank, Seller)))
            .unwrap();
        check_spread(&format!("rank {rank}"), &results, spread, 0.03);
    }
}

/// Adding the upfront that the fair premium leaves out, the two sides
/// mirroring each other, and a nominal scaling everything.
#[test]
fn fair_premium_upfront_and_side() {
    let basket = basket(&[0.01; 10]);
    let engine = engine(gaussian(0.3, 10));
    let price = |terms| engine.calculate(&swap(&basket, terms)).unwrap();
    let seller = price(terms(2, Seller));
    let fair = price(NthToDefaultTerms {
        premium_rate: seller.fair_premium.unwrap(),
        ..terms(2, Seller)
    });
    assert!(fair.value.abs() < 1.0e-10, "{}", fair.value);

    let with_upfront = price(NthToDefaultTerms {
        upfront_rate: 0.05,
        ..terms(2, Seller)
    });
    let start = Date::new(1, Month::September, 2006).unwrap();
    let upfront = 0.05 * 1000.0 * curve(as_of()).discount(start, false).unwrap();
    assert!((with_upfront.upfront_npv - upfront).abs() < 1.0e-12);
    assert!((with_upfront.value - seller.value - upfront).abs() < 1.0e-10);
    assert_eq!(with_upfront.fair_premium, seller.fair_premium);

    let buyer = price(terms(2, Buyer));
    assert!((buyer.value + seller.value).abs() < 1.0e-12);
    let twice = price(NthToDefaultTerms {
        nominal: 2000.0,
        ..terms(2, Seller)
    });
    assert!((twice.value - 2.0 * seller.value).abs() < 1.0e-10);
    let no_accrual = price(NthToDefaultTerms {
        settles_premium_accrual: false,
        ..terms(2, Seller)
    });
    assert_eq!(no_accrual.accrual_npv, 0.0);
    assert!(seller.accrual_npv > 0.0);
}

#[test]
fn seasoned_and_expired_swaps() {
    let basket = basket(&[0.01; 10]);
    let swap = swap(
        &basket,
        NthToDefaultTerms {
            upfront_rate: 0.05,
            ..terms(1, Seller)
        },
    );
    let price = |today| {
        IntegralNtdEngine::new(
            Period::new(1, TimeUnit::Weeks),
            Arc::new(gaussian(0.3, 10)),
            curve(today),
            today,
        )
        .unwrap()
        .calculate(&swap)
        .unwrap()
    };
    // within the first period, the upfront paid
    let seasoned = price(Date::new(15, Month::October, 2006).unwrap());
    assert_eq!(seasoned.upfront_npv, 0.0);
    let spread = 1.0e4 * seasoned.fair_premium.unwrap();
    assert!((400.0..460.0).contains(&spread), "{spread}");

    let end = Date::new(1, Month::September, 2011).unwrap();
    assert!(!swap.is_expired(end - 1).unwrap());
    assert!(swap.is_expired(end).unwrap());
    assert_eq!(price(end).value, 0.0);
}

#[test]
fn bad_inputs_are_refused() {
    let ten = basket(&[0.01; 10]);
    let new = |terms| NthToDefault::new(Arc::clone(&ten), schedule(), terms);
    assert!(new(terms(0, Seller)).is_err());
    assert!(new(terms(11, Seller)).is_err());
    assert!(new(terms(10, Seller)).is_ok());

    let new = |step, recoveries| {
        let latent = LatentModel::<GaussianCopulaPolicy>::one_factor(0.3, 2, &()).unwrap();
        IntegralNtdEngine::new(
            Period::new(step, TimeUnit::Weeks),
            Arc::new(ConstantLossModel::new(latent, recoveries).unwrap()),
            curve(as_of()),
            as_of(),
        )
    };
    assert!(new(0, vec![0.4, 0.4]).is_err());
    assert!(new(1, vec![0.4, 0.3]).is_err());
    // a model of two names on a basket of ten
    let engine = new(1, vec![0.4, 0.4]).unwrap();
    assert!(engine.calculate(&swap(&ten, terms(1, Seller))).is_err());

    // a basket that starts after the swap, is empty or repeats a name
    let late = Date::new(1, Month::October, 2006).unwrap();
    let names = ten.names().to_vec();
    let basket = Basket::new(late, names.clone()).unwrap();
    assert!(NthToDefault::new(Arc::new(basket), schedule(), terms(1, Seller)).is_err());
    assert!(Basket::new(as_of(), vec![]).is_err());
    assert!(Basket::new(as_of(), vec![names[0].clone(), names[0].clone()]).is_err());
}
