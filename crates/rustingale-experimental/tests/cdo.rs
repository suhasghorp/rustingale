//! Port of QuantLib `test-suite/cdo.cpp`.

use std::sync::Arc;

use rustingale_core::{Compounding, Rate, Real};
use rustingale_experimental::{
    Basket, ConstantLossModel, Copula, CreditName, GaussianCopulaPolicy, GaussianLhpLossModel,
    IntegralCdoEngine, LatentModel, MidPointCdoEngine, PoolLossModel, SimulatedDefaultModel,
    StudentCopulaOrders, StudentCopulaPolicy, SyntheticCdo, SyntheticCdoResults, SyntheticCdoTerms,
    TrancheLossModel, cdo_implied_correlation,
};
use rustingale_instruments::{Instrument, PricingEngine, ProtectionSide};
use rustingale_termstructures::credit::FlatHazardRate;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::target::Target;
use rustingale_time::daycounters::{Actual360, ActualActual, ActualActualConvention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Month, Period,
    Schedule, TimeUnit,
};

use ProtectionSide::{Buyer, Seller};

const POOL_SIZE: usize = 100;
const RECOVERY: Real = 0.4;
const BUCKETS: usize = 200;
const TRANCHES: [(Real, Real); 4] = [(0.0, 0.03), (0.03, 0.06), (0.06, 0.10), (0.10, 1.0)];

/// For each tranche, QuantLib 1.44's value, premium leg, protection leg and
/// fair premium (in basis points) with the mid-point engine, and the value
/// and fair premium with the integral engine.
type Quantlib = [[Real; 6]; 4];

fn as_of() -> Date {
    Date::new(31, Month::August, 2006).unwrap()
}

fn basket_of(names: impl Iterator<Item = (Real, Rate)>) -> Basket {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let names = names
        .enumerate()
        .map(|(i, (notional, hazard_rate))| {
            let curve = Arc::new(FlatHazardRate::new(as_of(), hazard_rate, dc.clone()));
            CreditName::new(format!("issuer-{i}"), notional, curve).unwrap()
        })
        .collect();
    Basket::new(as_of(), names).unwrap()
}

/// The 100 equal names of the C++ case.
fn pool() -> Basket {
    basket_of((0..POOL_SIZE).map(|_| (100.0, 0.01)))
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

fn terms(side: ProtectionSide) -> SyntheticCdoTerms {
    SyntheticCdoTerms {
        side,
        upfront_rate: 0.0,
        running_rate: 0.02,
        day_counter: DayCounter::new(Actual360::new()),
        payment_convention: BusinessDayConvention::Following,
        notional: None,
    }
}

fn cdo(basket: &Basket, (attachment, detachment): (Real, Real)) -> SyntheticCdo {
    cdo_with(basket, (attachment, detachment), terms(Seller))
}

fn cdo_with(
    basket: &Basket,
    (attachment, detachment): (Real, Real),
    terms: SyntheticCdoTerms,
) -> SyntheticCdo {
    let tranche = basket.clone().with_tranche(attachment, detachment).unwrap();
    SyntheticCdo::new(Arc::new(tranche), schedule(), terms).unwrap()
}

fn curve(reference: Date) -> Arc<dyn YieldTermStructure> {
    Arc::new(
        FlatForward::new(
            reference,
            0.05,
            DayCounter::new(Actual360::new()),
            Compounding::Continuous,
            Frequency::Annual,
        )
        .unwrap(),
    )
}

fn midpoint(model: &Arc<dyn TrancheLossModel>, cdo: &SyntheticCdo) -> SyntheticCdoResults {
    MidPointCdoEngine::new(Arc::clone(model), curve(as_of()), as_of())
        .calculate(cdo)
        .unwrap()
}

fn integral(model: &Arc<dyn TrancheLossModel>, cdo: &SyntheticCdo) -> SyntheticCdoResults {
    IntegralCdoEngine::new(Arc::clone(model), curve(as_of()), as_of())
        .calculate(cdo)
        .unwrap()
}

fn basis_points(results: &SyntheticCdoResults) -> Real {
    1.0e4 * results.fair_premium.unwrap()
}

/// Checks the fair premiums of both engines against Hull and White's.
fn check_hull_white(
    what: &str,
    model: &Arc<dyn TrancheLossModel>,
    spreads: [Real; 4],
    absolute: Real,
    relative: Real,
) {
    let pool = pool();
    for (tranche, expected) in TRANCHES.into_iter().zip(spreads) {
        let cdo = cdo(&pool, tranche);
        for (engine, results) in [
            ("midpoint", midpoint(model, &cdo)),
            ("integral", integral(model, &cdo)),
        ] {
            let found = basis_points(&results);
            let difference = (found - expected).abs();
            assert!(
                difference / expected < relative || difference < absolute,
                "{what}, {engine} engine, tranche {tranche:?}: {found} against {expected}"
            );
        }
    }
}

/// Checks all the values of both engines against QuantLib 1.44's.
fn check_quantlib(
    what: &str,
    model: &Arc<dyn TrancheLossModel>,
    basket: &Basket,
    quantlib: &Quantlib,
    tolerance: Real,
) {
    for (tranche, quantlib) in TRANCHES.into_iter().zip(quantlib) {
        let cdo = cdo(basket, tranche);
        let m = midpoint(model, &cdo);
        let i = integral(model, &cdo);
        let calculated = [
            m.value,
            m.premium_leg_npv,
            -m.protection_leg_npv,
            basis_points(&m),
            i.value,
            basis_points(&i),
        ];
        for (c, q) in calculated.iter().zip(quantlib) {
            assert!(
                (c - q).abs() <= tolerance * q.abs().max(1.0),
                "{what}, tranche {tranche:?}: {calculated:?} against {quantlib:?}"
            );
        }
    }
}

fn model<C: Copula>(correlation: Real, parameters: &C::Parameters) -> Arc<ConstantLossModel<C>> {
    let latent = LatentModel::one_factor(correlation, POOL_SIZE, parameters).unwrap();
    Arc::new(ConstantLossModel::new(latent, vec![RECOVERY; POOL_SIZE]).unwrap())
}

/// The pool models of the C++ case, on a 15-step integration.
fn pool_models<C: Copula + 'static>(
    model: &Arc<ConstantLossModel<C>>,
) -> [(&'static str, Arc<dyn TrancheLossModel>); 2] {
    let with_steps = |pool: PoolLossModel<C>| -> Arc<dyn TrancheLossModel> {
        Arc::new(pool.with_integration(-5.0, 5.0, 15).unwrap())
    };
    [
        (
            "inhomogeneous",
            with_steps(PoolLossModel::inhomogeneous(Arc::clone(model), BUCKETS).unwrap()),
        ),
        (
            "homogeneous",
            with_steps(PoolLossModel::homogeneous(Arc::clone(model), BUCKETS).unwrap()),
        ),
    ]
}

/// One data set of `testHW`: Hull and White's table 7, with the finite-pool
/// and Monte Carlo models; `tolerance` is against QuantLib 1.44's pool
/// models.
fn check_data_set<C: Copula + 'static>(
    model: &Arc<ConstantLossModel<C>>,
    spreads: [Real; 4],
    quantlib: &Quantlib,
    tolerance: Real,
) {
    for (what, pool_model) in pool_models(model) {
        check_hull_white(what, &pool_model, spreads, 1.0, 0.04);
        check_quantlib(what, &pool_model, &pool(), quantlib, tolerance);
    }
    let simulated: Arc<dyn TrancheLossModel> =
        Arc::new(SimulatedDefaultModel::new(model, 5000).unwrap());
    check_hull_white("random default", &simulated, spreads, 1.0, 0.07);
}

/// `testHW`, data set 0.
#[test]
fn test_hw_gaussian_with_correlation_01() {
    let model = model::<GaussianCopulaPolicy>(0.1, &());
    let spreads = [2279.0, 450.0, 89.0, 1.0];
    #[rustfmt::skip]
    let quantlib = [
            [-167.339200517542, 15.8925991679323, 183.231799685474, 2305.87580734049, -166.17655578705, 2290.93570523322],
            [-31.6095466480088, 24.6627840331943, 56.2723306812031, 456.333969477774, -31.2520070569104, 453.425403035001],
            [18.9720262659819, 35.1543218295686, 16.1822955635866, 92.06433076445, 19.0754196135328, 91.4786719045172],
            [797.980817556037, 801.137034544527, 3.15621698848989, 0.787934361387824, 798.018476078151, 0.782922875703033],
        ];
    check_data_set(&model, spreads, &quantlib, 1.0e-9);

    // large homogeneous pool
    #[rustfmt::skip]
    let quantlib = [
            [-181.387436537628, 15.3594748924362, 196.746911430064, 2561.89632533534, -180.139000387925, 2545.26138550619],
            [-24.2192381083856, 25.1140564816353, 49.3332945900209, 392.873963838506, -23.9057818593372, 390.371738914847],
            [24.1796137173186, 35.3304450996991, 11.1508313823805, 63.1230733205536, 24.2510949789474, 62.7215678078175],
            [799.713451730568, 801.179422174309, 1.46597044374111, 0.365953094442351, 799.740394036046, 0.363625352419123],
        ];
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.1, vec![RECOVERY; POOL_SIZE]).unwrap());
    check_hull_white("LHP", &lhp, spreads, 10.0, 0.5);
    check_quantlib("LHP", &lhp, &pool(), &quantlib, 1.0e-9);
}

/// `testHW`, data set 1.
#[test]
fn test_hw_gaussian_with_correlation_03() {
    let model = model::<GaussianCopulaPolicy>(0.3, &());
    let spreads = [1487.0, 472.0, 203.0, 7.0];
    #[rustfmt::skip]
    let quantlib = [
            [-119.056406200882, 18.4247570314548, 137.481163232337, 1492.3525232667, -118.184041343471, 1482.7541633939],
            [-32.4191306844412, 24.0830274509734, 56.5021581354145, 469.228034145108, -32.0601065859769, 466.234780284799],
            [-0.736053371140699, 34.1914691344478, 34.9275225055885, 204.305479640236, -0.513705504510398, 203.004786584895],
            [769.438066051742, 800.115503037378, 30.6774369856363, 7.66825211339599, 769.650296498811, 7.61948419368239],
        ];
    check_data_set(&model, spreads, &quantlib, 1.0e-9);

    // large homogeneous pool
    #[rustfmt::skip]
    let quantlib = [
            [-126.49256130628, 18.1448255874889, 144.637386893769, 1594.25491522495, -125.574804909308, 1583.99168117676],
            [-30.6836418460402, 24.2379809810826, 54.9216228271228, 453.18645038948, -30.3346359720257, 450.296093162043],
            [1.6397471386619, 34.3055187028151, 32.6657715641532, 190.440330298651, 1.84775003333405, 189.227993223749],
            [773.822846815531, 800.295073376693, 26.4722265611616, 6.61561652490677, 774.008397615731, 6.5735425601202],
        ];
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.3, vec![RECOVERY; POOL_SIZE]).unwrap());
    check_hull_white("LHP", &lhp, spreads, 10.0, 0.5);
    check_quantlib("LHP", &lhp, &pool(), &quantlib, 1.0e-9);
}

/// `testHW`, data set 2: a t of order 45 stands for the Gaussian systemic factor.
#[test]
fn test_hw_gaussian_student() {
    let orders = StudentCopulaOrders::one_factor(45, 5);
    let model = model::<StudentCopulaPolicy>(0.3, &orders);
    let spreads = [1766.0, 420.0, 161.0, 6.0];
    #[rustfmt::skip]
    let quantlib = [
            [-135.947347166282, 17.3244777890039, 153.271824955286, 1769.42505075184, -134.974862451197, 1758.01231187086],
            [-26.4949367004688, 24.575055761599, 51.0699924620677, 415.624631394488, -26.1703116726506, 412.974432956583],
            [7.13355861419963, 34.6021723779284, 27.4686137637288, 158.768145905487, 7.30859892439551, 157.757560903239],
            [772.739120865795, 800.320008414786, 27.5808875489908, 6.89246482881791, 772.931687422331, 6.84862884977256],
        ];
    check_data_set(&model, spreads, &quantlib, 2.0e-6);
}

/// `testHW`, data set 3: a t of order 45 stands for the Gaussian idiosyncratic factors.
#[test]
fn test_hw_student_gaussian() {
    let orders = StudentCopulaOrders::one_factor(5, 45);
    let model = model::<StudentCopulaPolicy>(0.3, &orders);
    let spreads = [1444.0, 408.0, 171.0, 10.0];
    #[rustfmt::skip]
    let quantlib = [
            [-121.116558286601, 18.6572187766153, 139.773777063217, 1498.33454532256, -120.229556297898, 1488.6958188467],
            [-24.8073828052991, 24.4880358654749, 49.295418670774, 402.608187455936, -24.494115842179, 400.041984231518],
            [5.62040543989259, 34.3361340956537, 28.7157286557611, 167.262444722314, 5.8033082569994, 166.198040255997],
            [760.354270551765, 798.507497597311, 38.153227045546, 9.55613495436126, 760.613870254116, 9.4953825132585],
        ];
    check_data_set(&model, spreads, &quantlib, 2.0e-6);
}

/// `testHW`, data set 4: t factors of order 5.
#[test]
fn test_hw_student_student() {
    let orders = StudentCopulaOrders::one_factor(5, 5);
    let model = model::<StudentCopulaPolicy>(0.3, &orders);
    let spreads = [1713.0, 359.0, 136.0, 9.0];
    #[rustfmt::skip]
    let quantlib = [
            [-134.546826290627, 17.7031796912079, 152.250005981835, 1720.03005830019, -133.580716470631, 1708.94368661205],
            [-19.7318191098927, 24.8681704060514, 44.5999895159441, 358.691361589601, -19.4483252066284, 356.40586859802],
            [11.3877408215498, 34.6513993588848, 23.2636585373349, 134.272548686378, 11.5360734653772, 133.418187100247],
            [763.22550610956, 798.76944171152, 35.5439356019596, 8.89967335901076, 763.468617250625, 8.84307771835858],
        ];
    check_data_set(&model, spreads, &quantlib, 2.0e-6);
}

/// Names with different notionals, hazard rates and recoveries.
#[test]
fn unequal_names_match_quantlib() {
    let basket = basket_of((0..20).map(|i| {
        (
            300.0 + 100.0 * Real::from(i % 5),
            0.005 + 0.002 * Real::from(i),
        )
    }));
    let recoveries: Vec<_> = (0..20).map(|i| 0.3 + 0.02 * Real::from(i % 10)).collect();
    let latent = LatentModel::<GaussianCopulaPolicy>::one_factor(0.2, 20, &()).unwrap();
    let model = Arc::new(ConstantLossModel::new(latent, recoveries.clone()).unwrap());

    #[rustfmt::skip]
    let quantlib = [
            [-188.9790843218, 13.6452924323461, 202.624376754147, 2969.87957947793, -187.693835409331, 2950.53544456675],
            [-124.587793118985, 18.9258838550356, 143.51367697402, 1516.5862590437, -123.67693495162, 1506.82701808606],
            [-88.5417217679519, 30.1331414275789, 118.674863195531, 787.670037528283, -87.7880672919163, 782.634044664247],
            [657.836285269072, 796.11310935721, 138.276824088138, 34.7379844554461, 658.731028622772, 34.5170336620872],
        ];
    let pool: Arc<dyn TrancheLossModel> =
        Arc::new(PoolLossModel::inhomogeneous(Arc::clone(&model), BUCKETS).unwrap());
    check_quantlib("inhomogeneous", &pool, &basket, &quantlib, 1.0e-9);

    #[rustfmt::skip]
    let quantlib = [
            [-234.337128944146, 10.2749310125404, 244.612059956686, 4761.33727142578, -232.78586942684, 4729.78285230446],
            [-132.039764727261, 19.3711000638116, 151.410864791072, 1563.26552743313, -131.078418555917, 1553.20157205074],
            [-78.7794316037398, 31.2017396835821, 109.981171287322, 704.968199867346, -78.0808977865136, 700.466496786223],
            [702.747105154636, 798.153206367236, 95.4061012125996, 23.9067137615939, 703.369820464655, 23.7546575476745],
        ];
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.2, recoveries).unwrap());
    check_quantlib("LHP", &lhp, &basket, &quantlib, 1.0e-9);

    // the simulation has no buckets; in 1990 of them two of the attachment
    // points are not on the edge of one
    let fine: Arc<dyn TrancheLossModel> =
        Arc::new(PoolLossModel::inhomogeneous(Arc::clone(&model), 1990).unwrap());
    let simulated: Arc<dyn TrancheLossModel> =
        Arc::new(SimulatedDefaultModel::new(&model, 20_000).unwrap());
    for tranche in TRANCHES {
        let cdo = cdo(&basket, tranche);
        let (s, p) = (midpoint(&simulated, &cdo), midpoint(&fine, &cdo));
        assert!(
            (basis_points(&s) / basis_points(&p) - 1.0).abs() < 0.04,
            "tranche {tranche:?}: {} against {}",
            basis_points(&s),
            basis_points(&p)
        );
    }

    // the homogeneous pool does not apply
    let homogeneous = PoolLossModel::homogeneous(model, BUCKETS).unwrap();
    let date = Date::new(1, Month::September, 2009).unwrap();
    assert!(homogeneous.expected_tranche_loss(&basket, date).is_err());
}

/// The loss above an attachment point inside a bucket starts from it, where
/// QuantLib starts from the edge of the bucket before it.
#[test]
fn attachment_point_inside_a_bucket() {
    let date = Date::new(1, Month::September, 2011).unwrap();
    let model = model::<GaussianCopulaPolicy>(0.3, &());
    let loss = |buckets, attachment| {
        let tranche = pool().with_tranche(attachment, 1.0).unwrap();
        PoolLossModel::homogeneous(Arc::clone(&model), buckets)
            .unwrap()
            .expected_tranche_loss(&tranche, date)
            .unwrap()
    };
    // the buckets are 0.5% of the pool wide: the loss is linear within one
    let (left, middle, right) = (loss(200, 0.1), loss(200, 0.102), loss(200, 0.105));
    assert!((middle - (0.6 * left + 0.4 * right)).abs() < 1.0e-10);
    assert!(left > middle && middle > right);
}

/// The tranches bear all the losses of the portfolio.
#[test]
fn tranche_losses_add_up_to_the_expected_loss() {
    let pool = pool();
    let date = Date::new(1, Month::September, 2011).unwrap();
    let expected = 0.6 * 10_000.0 * pool.names()[0].default_probability(date).unwrap();
    let gaussian = model::<GaussianCopulaPolicy>(0.3, &());
    let models: [(Box<dyn TrancheLossModel>, Real); 3] = [
        (
            Box::new(GaussianLhpLossModel::new(0.3, vec![RECOVERY; POOL_SIZE]).unwrap()),
            1.0e-6,
        ),
        (
            Box::new(SimulatedDefaultModel::new(&gaussian, 20_000).unwrap()),
            0.01,
        ),
        (
            Box::new(PoolLossModel::homogeneous(gaussian, 2000).unwrap()),
            0.01,
        ),
    ];
    for (model, tolerance) in models {
        let total: Real = TRANCHES
            .iter()
            .map(|&(a, d)| {
                let tranche = pool.clone().with_tranche(a, d).unwrap();
                model.expected_tranche_loss(&tranche, date).unwrap()
            })
            .sum();
        assert!(
            (total / expected - 1.0).abs() < tolerance,
            "{model:?}: {total} against {expected}"
        );
    }
}

#[test]
fn fair_rates_notional_and_side() {
    let pool = pool();
    let tranche = TRANCHES[1];
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.3, vec![RECOVERY; POOL_SIZE]).unwrap());
    for price in [midpoint, integral] {
        let price = |terms| price(&lhp, &cdo_with(&pool, tranche, terms));
        let base = SyntheticCdoTerms {
            upfront_rate: 0.01,
            ..terms(Seller)
        };
        let seller = price(base.clone());
        let legs = seller.premium_leg_npv + seller.protection_leg_npv + seller.upfront_npv;
        assert!((seller.value - legs).abs() < 1.0e-12);
        assert!(seller.premium_leg_npv > 0.0 && seller.protection_leg_npv < 0.0);
        assert_eq!(seller.expected_tranche_losses.len(), 21);

        let fair = price(SyntheticCdoTerms {
            running_rate: seller.fair_premium.unwrap(),
            ..base.clone()
        });
        assert!(fair.value.abs() < 1.0e-10, "{}", fair.value);
        let fair = price(SyntheticCdoTerms {
            upfront_rate: seller.fair_upfront.unwrap(),
            ..base.clone()
        });
        assert!(fair.value.abs() < 1.0e-10, "{}", fair.value);

        let buyer = price(SyntheticCdoTerms {
            side: Buyer,
            ..base.clone()
        });
        assert!((buyer.value + seller.value).abs() < 1.0e-12);
        assert_eq!(buyer.fair_premium, seller.fair_premium);
        assert_eq!(buyer.fair_upfront, seller.fair_upfront);

        // the tranche's own notional is 300
        let leveraged = price(SyntheticCdoTerms {
            notional: Some(750.0),
            ..base.clone()
        });
        assert!((leveraged.value - 2.5 * seller.value).abs() < 1.0e-10);
        assert!((leveraged.fair_premium.unwrap() - seller.fair_premium.unwrap()).abs() < 1.0e-14);
    }
}

/// Both engines converge to the same value.
#[test]
fn integral_engine_in_small_steps() {
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.3, vec![RECOVERY; POOL_SIZE]).unwrap());
    let cdo = cdo(&pool(), TRANCHES[0]);
    let engine = || IntegralCdoEngine::new(Arc::clone(&lhp), curve(as_of()), as_of());
    let value = |n| {
        engine()
            .with_step(Period::new(n, TimeUnit::Weeks))
            .unwrap()
            .calculate(&cdo)
            .unwrap()
            .protection_leg_npv
    };
    let midpoint = midpoint(&lhp, &cdo).protection_leg_npv;
    let coarse = engine().calculate(&cdo).unwrap().protection_leg_npv;
    assert!((value(1) - midpoint).abs() < 0.15 * (coarse - midpoint).abs());
    assert!(engine().with_step(Period::new(0, TimeUnit::Weeks)).is_err());
}

#[test]
fn seasoned_and_expired_swaps() {
    let lhp: Arc<dyn TrancheLossModel> =
        Arc::new(GaussianLhpLossModel::new(0.3, vec![RECOVERY; POOL_SIZE]).unwrap());
    let cdo = cdo_with(
        &pool(),
        TRANCHES[0],
        SyntheticCdoTerms {
            upfront_rate: 0.1,
            ..terms(Seller)
        },
    );
    let price = |today: Date| {
        [
            MidPointCdoEngine::new(Arc::clone(&lhp), curve(today), today).calculate(&cdo),
            IntegralCdoEngine::new(Arc::clone(&lhp), curve(today), today).calculate(&cdo),
        ]
        .map(Result::unwrap)
    };
    for results in price(Date::new(15, Month::October, 2006).unwrap()) {
        assert_eq!(results.upfront_npv, 0.0);
        assert_eq!(results.fair_upfront, None);
        assert!((1400.0..1700.0).contains(&basis_points(&results)));
    }
    // after the first two premiums
    for results in price(Date::new(15, Month::March, 2007).unwrap()) {
        assert_eq!(results.expected_tranche_losses[..3], [0.0; 3]);
        assert!(results.expected_tranche_losses[3] > 0.0);
    }
    let end = Date::new(1, Month::September, 2011).unwrap();
    assert!(!cdo.is_expired(end - 1).unwrap());
    assert!(cdo.is_expired(end).unwrap());
    for results in price(end) {
        assert_eq!(results.value, 0.0);
    }
}

#[test]
fn implied_correlation_recovers_the_correlation() {
    let recoveries = vec![RECOVERY; POOL_SIZE];
    // the equity tranche, whose value is monotonic in the correlation
    let cdo = cdo(&pool(), TRANCHES[0]);
    for correlation in [0.1, 0.3, 0.7] {
        let lhp: Arc<dyn TrancheLossModel> =
            Arc::new(GaussianLhpLossModel::new(correlation, recoveries.clone()).unwrap());
        let target = midpoint(&lhp, &cdo).value;
        let implied =
            cdo_implied_correlation(&cdo, target, &recoveries, &curve(as_of()), 1.0e-9, as_of())
                .unwrap();
        assert!(
            (implied - correlation).abs() < 1.0e-6,
            "{implied} against {correlation}"
        );
    }
    let model_error =
        cdo_implied_correlation(&cdo, 0.0, &[RECOVERY], &curve(as_of()), 1.0e-9, as_of());
    assert!(model_error.unwrap_err().to_string().contains("1 names"));
}

#[test]
fn bad_inputs_are_refused() {
    let pool = pool();
    for (attachment, detachment) in [(-0.1, 0.5), (0.5, 0.5), (0.6, 0.5), (0.5, 1.1)] {
        assert!(pool.clone().with_tranche(attachment, detachment).is_err());
    }
    assert!(GaussianLhpLossModel::new(0.0, vec![RECOVERY]).is_err());
    assert!(GaussianLhpLossModel::new(1.0, vec![RECOVERY]).is_err());
    assert!(GaussianLhpLossModel::new(0.3, vec![1.1]).is_err());

    let gaussian = model::<GaussianCopulaPolicy>(0.3, &());
    assert!(SimulatedDefaultModel::new(&gaussian, 0).is_err());
    assert!(PoolLossModel::homogeneous(Arc::clone(&gaussian), 0).is_err());
    let pool_model = PoolLossModel::homogeneous(gaussian, 10).unwrap();
    assert!(pool_model.clone().with_integration(1.0, 1.0, 10).is_err());
    assert!(pool_model.with_integration(-1.0, 1.0, 0).is_err());
    // two systemic factors
    let latent = LatentModel::<GaussianCopulaPolicy>::new(vec![vec![0.3, 0.4]; 2], &()).unwrap();
    let two_factors = ConstantLossModel::new(latent, vec![RECOVERY; 2]).unwrap();
    assert!(PoolLossModel::inhomogeneous(Arc::new(two_factors), 10).is_err());

    let negative = SyntheticCdoTerms {
        notional: Some(-1.0),
        ..terms(Seller)
    };
    assert!(SyntheticCdo::new(Arc::new(pool), schedule(), negative).is_err());
}
