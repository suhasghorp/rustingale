//! Spreaded and affine hazard-rate curves and risky asset swaps, with values
//! from QuantLib 1.44, which has no test of them.

use std::sync::Arc;

use rustingale_core::{Quote, Rate, Real, SimpleQuote, Time};
use rustingale_engines::{CdsHelperTerms, SpreadCdsHelper};
use rustingale_experimental::{
    AssetSwapHelper, AssetSwapHelperLeg, AssetSwapHelperTerms, BachelierRiskyAssetSwapOptionEngine,
    FactorSpreadedHazardRateCurve, InterpolatedAffineHazardRateCurve, OneFactorAffineSurvivalCurve,
    RiskyAssetSwap, RiskyAssetSwapEngine, RiskyAssetSwapLeg, RiskyAssetSwapOption,
    RiskyAssetSwapResults, SpreadedHazardRateCurve,
};
use rustingale_instruments::PricingEngine;
use rustingale_math::interpolations::BackwardFlat;
use rustingale_models::shortrate::{CoxIngersollRoss, OneFactorAffineModel, Vasicek};
use rustingale_termstructures::credit::{
    CreditBootstrapTrait, DefaultProbabilityHelper, DefaultProbabilityTermStructure,
    FlatHazardRate, PiecewiseDefaultCurve,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, Schedule, TimeUnit,
};

fn today() -> Date {
    Date::new(15, Month::May, 2007).unwrap()
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn actual_360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn quote(value: Real) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn default_curve() -> Arc<dyn DefaultProbabilityTermStructure> {
    Arc::new(FlatHazardRate::new(today(), 0.02, actual_365()))
}

fn discount_curve() -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), 0.04, actual_365()).unwrap())
}

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{calculated} instead of {expected}"
    );
}

fn survival(curve: &dyn DefaultProbabilityTermStructure, t: Time) -> Real {
    curve.survival_probability_time(t, true).unwrap()
}

#[test]
fn spreaded_curves_match_quantlib() {
    let shifted = SpreadedHazardRateCurve::new(default_curve(), quote(0.005));
    let scaled = FactorSpreadedHazardRateCurve::new(default_curve(), quote(0.5));
    for (t, s, f) in [
        (0.5, 0.987_575_596_851, 0.985_109_301_835),
        (3.0, 0.927_731_065_615, 0.913_916_502_338),
        (10.0, 0.778_766_028_096, 0.740_778_548_912),
    ] {
        assert_close(survival(&shifted, t), (-0.025 * t).exp(), 1e-14);
        assert_close(survival(&scaled, t), (-0.03 * t).exp(), 1e-14);
        // C++ integrates the hazard rate with a quadrature off by 2e-4 of it
        assert_close(survival(&shifted, t), s, 5e-5);
        assert_close(survival(&scaled, t), f, 5e-5);
        assert_close(shifted.hazard_rate_time(t, true).unwrap(), 0.025, 1e-9);
        assert_close(scaled.hazard_rate_time(t, true).unwrap(), 0.03, 1e-9);
    }
}

fn affine_curve(
    model: impl OneFactorAffineModel + 'static,
) -> InterpolatedAffineHazardRateCurve<BackwardFlat> {
    InterpolatedAffineHazardRateCurve::new(
        vec![today(), today() + years(2), today() + years(5)],
        vec![0.01, 0.01, 0.015],
        actual_365(),
        Arc::new(model),
        BackwardFlat,
    )
    .unwrap()
}

/// The deterministic part of [`affine_curve`] up to `t`.
fn deterministic(t: Time) -> Real {
    let change = 731.0 / 365.0;
    0.01 * t.min(change) + 0.015 * (t - change).max(0.0)
}

#[test]
fn affine_curves_add_a_deterministic_hazard_rate_to_a_model() {
    let cir = |r0| CoxIngersollRoss::new(r0, 0.1, 0.1, 0.02, false).unwrap();
    let vasicek = |r0| Vasicek::new(r0, 0.1, 0.03, 0.01, 0.0).unwrap();
    let cir_curve = affine_curve(cir(0.02));
    let vasicek_curve = affine_curve(vasicek(0.02));
    // the discount factors of the models on their own
    for (t, cir_bond, vasicek_bond) in [
        (1.0, 0.976_414_027_953, 0.979_739_784_274),
        (3.0, 0.911_542_422_485, 0.938_267_404_76),
        (7.0, 0.743_190_492_781, 0.855_418_099_678),
    ] {
        let factor = (-deterministic(t)).exp();
        assert_close(survival(&cir_curve, t), factor * cir_bond, 1e-11);
        assert_close(survival(&vasicek_curve, t), factor * vasicek_bond, 1e-11);
    }
    // C++ starts from the square of the initial value of the process
    let cir_curve = affine_curve(cir(0.02 * 0.02));
    let vasicek_curve = affine_curve(vasicek(0.01 * 0.01));
    for (t, expected) in [
        (1.0, 0.984_897_316_642),
        (3.0, 0.926_047_217_88),
        (7.0, 0.745_763_082_469),
    ] {
        assert_close(survival(&cir_curve, t), expected, 1e-11);
    }
    assert_close(survival(&vasicek_curve, 3.0), 0.953_963_929_318, 1e-11);
    for (t, expected) in [(3.0, 0.914_826_220_243), (7.0, 0.707_329_519_761)] {
        let p = cir_curve.conditional_survival_probability(1.0, t, 0.025);
        assert_close(p.unwrap(), expected, 1e-11);
    }
}

#[test]
fn affine_hazard_rate_is_that_of_the_survival_probability() {
    let model = Arc::new(CoxIngersollRoss::new(0.02, 0.1, 0.1, 0.02, false).unwrap());
    let curve = OneFactorAffineSurvivalCurve::new(model, today(), actual_365());
    assert_close(survival(&curve, 3.0), 0.911_542_422_485, 1e-11);
    for t in [0.5, 3.0] {
        let h = 1e-4;
        let slope = (survival(&curve, t - h) - survival(&curve, t + h)) / (2.0 * h);
        let density = curve.default_density_time(t, true).unwrap();
        assert_close(density, slope, 1e-6);
        let hazard = curve.hazard_rate_time(t, true).unwrap();
        assert_close(hazard, slope / survival(&curve, t), 1e-6);
    }
    // close to the initial rate at the start
    assert_close(curve.hazard_rate_time(0.01, true).unwrap(), 0.02, 2e-4);
}

#[test]
fn affine_curve_is_bootstrapped_over_cds() {
    let helpers = [(3, 0.01), (5, 0.013), (10, 0.015)].map(|(n, spread)| {
        let terms = CdsHelperTerms::new(
            years(n),
            0,
            Calendar::new(Target::new()),
            Frequency::Quarterly,
            BusinessDayConvention::Following,
            DateGenerationRule::TwentiethIMM,
            actual_360(),
            0.4,
            discount_curve(),
        );
        Arc::new(SpreadCdsHelper::new(quote(spread), terms, today()).unwrap())
            as DefaultProbabilityHelper
    });
    // C++ starts from the square of the initial value of the process
    let model = CoxIngersollRoss::new(0.002 * 0.002, 0.1, 0.02, 0.002, false).unwrap();
    let curve = InterpolatedAffineHazardRateCurve::bootstrapped(
        today(),
        helpers.to_vec(),
        actual_365(),
        Arc::new(model),
        BackwardFlat,
    )
    .unwrap();
    for (t, expected) in [
        (1.0, 0.985_251_932_444),
        (4.0, 0.923_653_863_375),
        (8.0, 0.821_061_401_199),
    ] {
        assert_close(survival(&curve, t), expected, 1e-9);
    }
    for helper in helpers {
        let implied = helper.implied_quote(&curve).unwrap();
        assert_close(implied, helper.quote().unwrap(), 1e-10);
    }
}

fn schedule(from: Date, frequency: Frequency) -> Schedule {
    MakeSchedule::new()
        .from(from)
        .to(from + years(5))
        .with_frequency(frequency)
        .unwrap()
        .with_calendar(Calendar::new(Target::new()))
        .with_convention(BusinessDayConvention::ModifiedFollowing)
        .forwards()
        .build()
        .unwrap()
}

/// Both legs yearly on an actual/360 basis.
fn equal_legs(fixed_payer: bool, spread: Rate, recovery: Real) -> RiskyAssetSwap {
    let leg = RiskyAssetSwapLeg {
        schedule: schedule(today(), Frequency::Annual),
        day_counter: actual_360(),
    };
    RiskyAssetSwap::new(fixed_payer, 100.0, leg.clone(), leg, spread, recovery).unwrap()
}

/// A yearly 30/360 bond against six-monthly actual/360 coupons from a month
/// ahead.
fn different_legs(spread: Rate, recovery: Real) -> RiskyAssetSwap {
    let start = today() + 30;
    let fixed = RiskyAssetSwapLeg {
        schedule: schedule(start, Frequency::Annual),
        day_counter: DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
    };
    let floating = RiskyAssetSwapLeg {
        schedule: schedule(start, Frequency::Semiannual),
        day_counter: actual_360(),
    };
    RiskyAssetSwap::new(true, 100.0, fixed, floating, spread, recovery)
        .unwrap()
        .with_coupon(0.05)
}

fn price(swap: &RiskyAssetSwap) -> RiskyAssetSwapResults {
    RiskyAssetSwapEngine::new(discount_curve(), default_curve())
        .calculate(swap)
        .unwrap()
}

#[test]
fn risky_asset_swap_matches_quantlib_for_equal_legs() {
    let results = price(&equal_legs(true, 0.01, 0.0));
    assert_close(results.value, 95.686_497_495_2, 1e-8);
    assert_close(results.fair_spread, 0.019_569_096_702_3, 1e-11);
    assert_close(results.floating_annuity, 4.507_742_620_82, 1e-10);
    assert_close(results.coupon, results.par_coupon, 0.0);

    let results = price(&equal_legs(false, 0.01, 0.0).with_coupon(0.06));
    assert_close(results.value, -95.184_343_665_1, 1e-8);
    assert_close(results.fair_spread, 0.020_683_077_407, 1e-11);
}

#[test]
fn recovery_is_paid_on_every_day_of_the_bond() {
    // the exact value, for flat rates
    let exact = 0.4 * 0.02 / 0.06 * (1.0 - (-0.06 * 1827.0_f64 / 365.0).exp());
    let recovery = price(&equal_legs(true, 0.01, 0.4)).recovery_value;
    assert_close(recovery, exact, 1e-5);
    // C++ leaves out the last day of each period, worth some 1e-4
    let quantlib = (99.136_033_176_4 - 95.686_497_495_2) / 100.0;
    assert_close(recovery - quantlib, 5.0 * 0.4 * 0.02 / 365.0, 2e-5);
}

#[test]
fn package_at_the_fair_spread_is_worth_par() {
    for recovery in [0.0, 0.4] {
        let fair_spread = price(&different_legs(0.01, recovery)).fair_spread;
        let results = price(&different_legs(fair_spread, recovery));
        assert_close(results.value, 100.0, 1e-10);
        assert_close(results.fair_spread, fair_spread, 1e-14);
    }
    let results = price(&different_legs(0.01, 0.0));
    // the bond, the fixed leg and the floating one added up here
    let t = |date: Date| Real::from(date - today()) / 365.0;
    let dates = schedule(today() + 30, Frequency::Annual).dates().to_vec();
    let thirty = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let (mut bond, mut fixed) = (0.0, 0.0);
    for pair in dates.windows(2) {
        let coupon = 0.05 * thirty.year_fraction(pair[0], pair[1]) * (-0.04 * t(pair[1])).exp();
        fixed += coupon;
        bond += coupon * (-0.02 * t(pair[1])).exp();
    }
    let end = t(dates[5]);
    bond += (-0.06 * end).exp();
    let floating = (-0.04 * t(dates[0])).exp() - (-0.04 * end).exp();
    assert_close(results.risky_bond_price, bond, 1e-12);
    assert_close(results.coupon * results.fixed_annuity, fixed, 1e-12);
    let value = 100.0 * (bond - fixed + floating + 0.01 * results.floating_annuity);
    assert_close(results.value, value, 1e-10);
}

#[test]
fn risky_asset_swap_option_is_a_put_for_the_fixed_payer() {
    let price = |market_spread, volatility, fixed_payer| {
        let option =
            RiskyAssetSwapOption::new(equal_legs(fixed_payer, 0.01, 0.4), today() + years(1));
        BachelierRiskyAssetSwapOptionEngine::new(
            discount_curve(),
            market_spread,
            volatility,
            today(),
        )
        .unwrap()
        .calculate(&option)
        .unwrap()
    };
    // C++ has the same numbers for the opposite sides
    for (market_spread, put, call) in [
        (0.005, 2.345_535_659_1, 0.091_664_348_687_7),
        (0.01, 0.720_316_360_066, 0.720_316_360_066),
        (0.02, 0.003_657_104_408_38, 4.511_399_725_23),
    ] {
        assert_close(price(market_spread, 0.004, true), put, 1e-10);
        assert_close(price(market_spread, 0.004, false), call, 1e-10);
    }
    // the intrinsic value, where C++ divides zero by zero
    assert_close(price(0.01, 0.0, true), 0.0, 0.0);
    assert_close(price(0.008, 0.0, true), 0.2 * 4.507_742_620_82, 1e-9);
    assert_close(price(0.008, 0.0, false), 0.0, 0.0);
}

#[test]
fn default_curve_is_bootstrapped_over_asset_swaps() {
    let leg = AssetSwapHelperLeg {
        period: years(1),
        convention: BusinessDayConvention::ModifiedFollowing,
        day_counter: actual_360(),
    };
    let curve = |recovery_rate, floating_leg: &AssetSwapHelperLeg| {
        let helpers = [(3, 0.01), (5, 0.012), (10, 0.014)].map(|(n, spread)| {
            let terms = AssetSwapHelperTerms {
                tenor: years(n),
                settlement_days: 2,
                calendar: Calendar::new(Target::new()),
                fixed_leg: leg.clone(),
                floating_leg: floating_leg.clone(),
                recovery_rate,
                discount_curve: discount_curve(),
            };
            Arc::new(AssetSwapHelper::new(quote(spread), terms, today()).unwrap())
                as DefaultProbabilityHelper
        });
        let curve = PiecewiseDefaultCurve::new(
            today(),
            helpers.to_vec(),
            actual_365(),
            BackwardFlat,
            CreditBootstrapTrait::HazardRate,
        )
        .unwrap();
        for helper in helpers {
            let implied = helper.implied_quote(&curve).unwrap();
            assert_close(implied, helper.quote().unwrap(), 1e-9);
        }
        curve
    };
    let quantlib = curve(0.0, &leg);
    for (t, expected) in [
        (1.0, 0.990_260_975_548),
        (4.0, 0.956_078_144_967),
        (8.0, 0.892_449_934_934),
    ] {
        assert_close(survival(&quantlib, t), expected, 1e-9);
    }
    // defaults are likelier for the same spread if something is recovered
    let quarterly = AssetSwapHelperLeg {
        period: Period::new(3, TimeUnit::Months),
        ..leg.clone()
    };
    let with_recovery = curve(0.4, &quarterly);
    assert!(survival(&with_recovery, 8.0) < survival(&quantlib, 8.0));
}

#[test]
fn bad_inputs_are_refused() {
    let leg = RiskyAssetSwapLeg {
        schedule: schedule(today(), Frequency::Annual),
        day_counter: actual_360(),
    };
    assert!(RiskyAssetSwap::new(true, 100.0, leg.clone(), leg, 0.01, 1.1).is_err());
    let engine = BachelierRiskyAssetSwapOptionEngine::new(discount_curve(), 0.01, -0.1, today());
    assert!(engine.is_err());
    let model = Arc::new(Vasicek::new(0.02, 0.1, 0.03, 0.01, 0.0).unwrap());
    let curve = |dates: Vec<Date>, rates: Vec<Rate>| {
        InterpolatedAffineHazardRateCurve::new(
            dates,
            rates,
            actual_365(),
            Arc::clone(&model) as Arc<dyn OneFactorAffineModel>,
            BackwardFlat,
        )
    };
    let dates = vec![today(), today() + years(1)];
    assert!(curve(dates.clone(), vec![0.01, -0.01]).is_ok());
    assert!(curve(dates.clone(), vec![0.01]).is_err());
    assert!(curve(vec![today(); 2], vec![0.01; 2]).is_err());
    let curve = curve(dates, vec![0.01; 2]).unwrap();
    assert!(
        curve
            .conditional_survival_probability(2.0, 1.0, 0.02)
            .is_err()
    );
}
