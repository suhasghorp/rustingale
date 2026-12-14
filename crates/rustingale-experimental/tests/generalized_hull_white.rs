//! Generalized Ornstein-Uhlenbeck process and Hull-White model against
//! QuantLib, which has no test of its own for them
//! (`ql/experimental/shortrate/`). Expected values come from
//! `tools/quantlib-defects/processes.cpp`.

use std::sync::{Arc, RwLock};

use rustingale_core::{OptionType, Rate, Real};
use rustingale_engines::{JamshidianSwaptionEngine, MakeVanillaSwap, TreeSwaptionEngine};
use rustingale_experimental::{
    GeneralizedHullWhite, GeneralizedOrnsteinUhlenbeckProcess, RateTransform,
};
use rustingale_indexes::ibor::Euribor;
use rustingale_instruments::{PricingEngine, Swaption};
use rustingale_methods::{DiscretizedDiscountBond, StochasticProcess1D};
use rustingale_models::{
    AffineModel, BlackKarasinski, HullWhite, JamshidianSwaptionPricer, OneFactorAffineModel,
    OneFactorModel, ShortRateModel, TermStructureConsistentModel,
};
use rustingale_termstructures::yields::{InterpolatedZeroCurve, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

fn today() -> Date {
    Date::new(15, Month::May, 2023).unwrap()
}

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}"
    );
}

fn curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(
        InterpolatedZeroCurve::new(
            vec![today(), today() + 5 * 365, today() + 40 * 365],
            vec![0.02, 0.03, 0.04],
            DayCounter::new(Actual365Fixed::new()),
        )
        .unwrap(),
    )
}

/// Speeds and volatilities varying over ten years.
fn varying() -> GeneralizedHullWhite {
    let dates = [0, 365, 3 * 365, 10 * 365].map(|days| today() + days);
    let nodes = |values: [Real; 4]| dates.into_iter().zip(values).collect::<Vec<_>>();
    GeneralizedHullWhite::new(
        curve(),
        &nodes([0.03, 0.05, 0.08, 0.10]),
        &nodes([0.006, 0.009, 0.011, 0.008]),
    )
    .unwrap()
}

/// Physical swaption on a five-year Euribor 6M payer swap at 3% starting in
/// a year, exercisable on `exercises` anniversaries.
fn swaption(exercises: i32) -> Swaption {
    swaption_from(17, exercises)
}

/// The same with the swap starting on `day` May 2024.
fn swaption_from(day: i32, exercises: i32) -> Swaption {
    let index = Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(curve()))
        .unwrap()
        .into_ibor();
    let swap = MakeVanillaSwap::new(Period::new(5, TimeUnit::Years), Arc::new(index), today())
        .with_fixed_rate(0.03)
        .with_effective_date(Date::new(day, Month::May, 2024).unwrap())
        .build()
        .unwrap();
    let dates: Vec<_> = (0..exercises)
        .map(|i| Date::new(15, Month::May, 2024 + i).unwrap())
        .collect();
    let exercise = match dates.as_slice() {
        [date] => Exercise::european(*date),
        _ => Exercise::bermudan(dates, false).unwrap(),
    };
    Swaption::physical(swap, exercise)
}

fn tree_price<M>(model: &Arc<M>, exercises: i32) -> Real
where
    M: ShortRateModel + TermStructureConsistentModel + 'static,
{
    TreeSwaptionEngine::new(Arc::clone(model), 100, today())
        .calculate(&swaption(exercises))
        .unwrap()
        .value
}

fn jamshidian_price<M: OneFactorAffineModel + TermStructureConsistentModel + 'static>(
    model: M,
    start_day: i32,
) -> rustingale_core::Result<Real> {
    let pricer = JamshidianSwaptionPricer::new(Arc::new(RwLock::new(model)));
    Ok(JamshidianSwaptionEngine::new(pricer, today())
        .calculate(&swaption_from(start_day, 1))?
        .value)
}

#[test]
fn ornstein_uhlenbeck_with_functions_matches_quantlib() {
    let p = GeneralizedOrnsteinUhlenbeckProcess::new(
        Arc::new(|t| 0.1 + 0.02 * t),
        Arc::new(|t| 0.01 + 0.001 * t),
        0.03,
        0.05,
    );
    let (t, x, dt) = (2.0, 0.04, 0.5);
    assert_close(p.drift(t, x), 0.0014, 1e-16);
    assert_close(p.diffusion(t, x), 0.012, 1e-16);
    assert_close(p.expectation(t, x, dt), 0.040_676_061_800_940_5, 1e-15);
    assert_close(p.variance(t, x, dt), 6.718_719_322_347_13e-5, 1e-17);
    assert_close(p.std_deviation(t, x, dt), 0.008_196_779_442_163_32, 1e-15);
}

#[test]
fn negative_speeds_increase_the_variance() {
    // the rate diverges from its level; C++ takes the speed as zero: 5.0e-4
    let p = GeneralizedOrnsteinUhlenbeckProcess::new(
        Arc::new(|_| -0.1),
        Arc::new(|_| 0.01),
        -0.01,
        0.0,
    );
    let expected = 1e-4 * (1.0_f64.exp() - 1.0) / 0.2;
    assert_close(p.variance(0.0, 0.0, 5.0), expected, 1e-16);
    // and it refuses negative starting values
    assert_close(p.x0(), -0.01, 0.0);
}

#[test]
fn constant_parameters_give_the_hull_white_model() {
    let general = Arc::new(GeneralizedHullWhite::constant(curve(), 0.05, 0.01).unwrap());
    let plain = Arc::new(HullWhite::new(curve(), 0.05, 0.01).unwrap());
    // C++ sums rectangles and differs in the sixth decimal
    for (now, maturity, rate) in [(0.0, 5.0, 0.02), (2.0, 7.0, 0.03), (1.0, 29.0, 0.03)] {
        assert_close(
            general.discount_bond_rate(now, maturity, rate).unwrap(),
            plain.discount_bond_rate(now, maturity, rate).unwrap(),
            1e-9,
        );
    }
    for (kind, strike, maturity, bond, expected) in [
        (OptionType::Call, 0.85, 2.0, 7.0, 0.017_840_071_004_046_2),
        (OptionType::Put, 0.9, 5.0, 10.0, 0.054_216_123_504_783_2),
        (OptionType::Put, 0.9, 1.0, 25.0, 0.470_932_086_529_073),
    ] {
        let value = general.discount_bond_option(kind, strike, maturity, bond);
        assert_close(value.unwrap(), expected, 1e-9);
        let (a, b) = (
            general.discount_bond_option_with_start(kind, strike, maturity, maturity + 0.5, bond),
            plain.discount_bond_option_with_start(kind, strike, maturity, maturity + 0.5, bond),
        );
        // C++ ignores the bond's start
        assert_close(a.unwrap(), b.unwrap(), 1e-9);
    }
    // C++ gives 0.0217825 from the 17th, as if the swap started with the
    // exercise on the 15th; its Hull-White model gives this
    let general = GeneralizedHullWhite::constant(curve(), 0.05, 0.01).unwrap();
    let price = jamshidian_price(general, 17).unwrap();
    assert_close(price, 0.021_684_577_664_298_2, 1e-9);
}

#[test]
fn constant_parameters_give_quantlib_trees() {
    let general = Arc::new(GeneralizedHullWhite::constant(curve(), 0.05, 0.01).unwrap());
    assert_close(tree_price(&general, 1), 0.021_790_675_723_706_8, 1e-10);
    assert_close(tree_price(&general, 4), 0.031_143_304_172_621_9, 1e-9);
}

#[test]
fn varying_parameters_match_quantlib() {
    let model = Arc::new(varying());
    // within C++'s rectangles
    for (now, maturity, rate, expected) in [
        (0.0, 5.0, 0.02, 0.860_708_725_046_944),
        (2.0, 7.0, 0.03, 0.839_124_062_562_908),
        (1.0, 29.0, 0.03, 0.328_677_126_855_901),
    ] {
        let value = model.discount_bond_rate(now, maturity, rate).unwrap();
        assert_close(value, expected, 3e-5);
    }
    for (kind, strike, maturity, bond, expected) in [
        (OptionType::Call, 0.85, 2.0, 7.0, 0.014_057_560_240_957_1),
        (OptionType::Put, 0.9, 5.0, 10.0, 0.051_246_406_877_669_8),
        (OptionType::Put, 0.9, 1.0, 25.0, 0.470_932_086_393_725),
    ] {
        let value = model.discount_bond_option(kind, strike, maturity, bond);
        assert_close(value.unwrap(), expected, 5e-6);
    }
    let tree = model.tree(&TimeGrid::new(5.0, 60).unwrap()).unwrap();
    let mut bond = DiscretizedDiscountBond::default();
    tree.initialize(&mut bond, 5.0).unwrap();
    tree.rollback(&mut bond, 0.0).unwrap();
    assert_close(
        tree.present_value(&bond).unwrap(),
        curve().discount_time(5.0, false).unwrap(),
        1e-10,
    );
    assert_close(tree_price(&model, 1), 0.017_470_050_276_784_6, 1e-9);
    assert_close(tree_price(&model, 4), 0.027_745_595_693_040_5, 1e-9);
    let jamshidian = jamshidian_price(varying(), 15).unwrap();
    assert_close(jamshidian, 0.017_514_446_170_845_5, 2e-6);
}

#[test]
fn dynamics_reprice_the_curve() {
    // the mean of the rate is the instantaneous forward plus the convexity
    // B-integral; C++ uses the parameters of time zero
    let model = varying();
    let dynamics = model.dynamics().unwrap();
    let t = 4.0;
    let n = 4000_u32;
    let h = t / Real::from(n);
    let convexity: Real = (0..n)
        .map(|i| {
            let s = (Real::from(i) + 0.5) * h;
            let sigma = model.volatility(s).unwrap();
            let b = model.b_factor(s, t).unwrap();
            let e = 1e-5;
            let slope =
                (model.b_factor(s, t + e).unwrap() - model.b_factor(s, t - e).unwrap()) / (2.0 * e);
            sigma * sigma * b * slope * h
        })
        .sum();
    let e = 1e-5;
    let discount = |t| curve().discount_time(t, false).unwrap();
    let forward = -(discount(t + e).ln() - discount(t - e).ln()) / (2.0 * e);
    assert_close(dynamics.short_rate(t, 0.0), forward + convexity, 1e-7);
    let r: Rate = 0.031;
    assert_close(dynamics.short_rate(t, dynamics.variable(t, r)), r, 1e-15);
}

#[test]
fn logarithm_gives_the_black_karasinski_model() {
    let lognormal = || {
        GeneralizedHullWhite::constant(curve(), 0.1, 0.2)
            .unwrap()
            .with_transform(RateTransform::logarithm())
    };
    let model = Arc::new(lognormal());
    let bk = Arc::new(BlackKarasinski::new(curve(), 0.1, 0.2).unwrap());
    assert_close(tree_price(&model, 1), 0.014_499_105_419_213_5, 1e-9);
    assert_close(tree_price(&model, 1), tree_price(&bk, 1), 1e-9);
    assert_close(tree_price(&model, 4), 0.021_313_456_612_801_6, 1e-9);
    // the rate is not Gaussian: no closed formulas (C++ returns 0.2755)
    assert!(jamshidian_price(lognormal(), 17).is_err());
    assert!(model.discount_bond_rate(0.0, 5.0, 0.02).is_err());
}

#[test]
fn bad_nodes_are_refused() {
    assert!(GeneralizedHullWhite::new(curve(), &[], &[(today(), 0.01)]).is_err());
}
