//! Integration tests mirroring `test-suite/shortratemodels.cpp` plus coverage for
//! `CoxIngersollRoss`, `BlackKarasinski`, `G2`, `CapHelper`, and `Send + Sync`.

use rustingale_cashflows::{CashFlows, FixedRateLeg, IborLeg};
use rustingale_core::{Compounding, OptionType, Result, SimpleQuote, Volatility};
use rustingale_indexes::{Euribor6M, IborIndex, Index, InterestRateIndex};
use rustingale_math::Array;
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_methods::lattices::DiscretizedDiscountBond;
use rustingale_models::calibration::{
    AffineModel, CalibratedModel, CalibrationErrorType, CalibrationHelper, ShortRateModel,
    calibrate_model, evaluate_calibration_value,
};
use rustingale_models::shortrate::{
    AnalyticCapFloorPricer, BlackKarasinski, CapHelper, CoxIngersollRoss, ExtendedCoxIngersollRoss,
    G2, HullWhite, JamshidianSwaptionPricer, OneFactorAffineModel, SwapType, SwaptionArguments,
    SwaptionHelper, SwaptionPricer, Vasicek, calibration_helpers::price_swap_on_tree,
};
use rustingale_termstructures::{DiscountCurve, FlatForward, VolatilityType, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Month, Period, TimeGrid, TimeUnit,
};
use std::sync::{Arc, RwLock};

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn shortrate_types_are_send_sync() {
    assert_send_sync::<Vasicek>();
    assert_send_sync::<HullWhite>();
    assert_send_sync::<CoxIngersollRoss>();
    assert_send_sync::<ExtendedCoxIngersollRoss>();
    assert_send_sync::<BlackKarasinski>();
    assert_send_sync::<G2>();
    assert_send_sync::<SwaptionHelper>();
    assert_send_sync::<CapHelper>();
    assert_send_sync::<JamshidianSwaptionPricer<HullWhite>>();
    assert_send_sync::<AnalyticCapFloorPricer<HullWhite>>();
}

#[test]
fn test_hull_white_updates_r0_when_term_structure_changes() -> Result<()> {
    let today = Date::from_ymd(2026, Month::May, 19)?;
    let dc = DayCounter::from(Actual365Fixed::default());
    let ts1: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.02, dc.clone())?);
    let mut model = HullWhite::with_defaults(ts1)?;

    let ts2: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(today, 0.05, dc)?);
    model.set_term_structure(ts2.clone())?;

    let expected = ts2
        .forward_rate_time(
            0.0,
            0.0,
            Compounding::Continuous,
            Frequency::NoFrequency,
            false,
        )?
        .rate();
    assert!(
        (model.r0() - expected).abs() <= 1.0e-12,
        "expected r0={expected}, got {}",
        model.r0()
    );
    Ok(())
}

#[test]
fn test_extended_cir_updates_when_term_structure_changes() -> Result<()> {
    let today = Date::from_ymd(2026, Month::May, 19)?;
    let dc = DayCounter::from(Actual365Fixed::default());
    let ts1: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.02, dc.clone())?);
    let mut model = ExtendedCoxIngersollRoss::new(ts1, 0.02, 1.0, 1e-4, 0.02, true)?;
    let phi_before = model.phi(1.0);

    let ts2: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(today, 0.05, dc)?);
    model.set_term_structure(ts2)?;
    let phi_after = model.phi(1.0);

    assert!(
        (phi_after - phi_before - 0.03).abs() < 1e-10,
        "phi did not update with term structure: before={phi_before}, after={phi_after}"
    );
    Ok(())
}

const CALIBRATION_DATA: [(i32, i32, Volatility); 5] = [
    (1, 5, 0.1148),
    (2, 4, 0.1108),
    (3, 3, 0.1070),
    (4, 2, 0.1021),
    (5, 1, 0.1000),
];

#[test]
fn test_cached_hull_white() -> Result<()> {
    let today = Date::from_ymd(2002, Month::February, 15)?;
    let settlement = Date::from_ymd(2002, Month::February, 19)?;
    let ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement,
        0.04875825,
        DayCounter::from(Actual365Fixed::default()),
    )?);

    let mut model = Arc::new(RwLock::new(HullWhite::with_defaults(ts.clone())?));
    let index = Arc::new(Euribor6M::with_forwarding(Some(ts.clone())).into_ibor());
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(JamshidianSwaptionPricer::new(model.clone()));

    let fixed_dc = DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis));
    let float_dc = DayCounter::from(Actual360::default());

    let mut swaptions = Vec::new();
    for &(start, length, vol) in &CALIBRATION_DATA {
        let quote = Arc::new(SimpleQuote::new(vol));
        let helper = SwaptionHelper::new(
            Period::new(start, TimeUnit::Years),
            Period::new(length, TimeUnit::Years),
            quote,
            index.clone(),
            Period::new(1, TimeUnit::Years),
            fixed_dc.clone(),
            float_dc.clone(),
            ts.clone(),
            CalibrationErrorType::RelativePriceError,
            None,
            1.0,
            VolatilityType::ShiftedLognormal,
            0.0,
            today,
        )?
        .with_pricer(pricer.clone());
        swaptions.push(helper);
    }

    let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::with_all(10_000, 100, 1e-6, 1e-8, 1e-8)?;

    calibrate_model(&mut model, &mut swaptions, &mut om, &ec, None, &[], &[])?;
    let x_min = model.params();
    let y_min_calc = evaluate_calibration_value(&mut model, &x_min, &mut swaptions)?;

    let cached_a = 0.0464041;
    let cached_sigma = 0.00579912;
    let tolerance = 1.3e-5;
    assert!(
        (x_min[0] - cached_a).abs() <= tolerance && (x_min[1] - cached_sigma).abs() <= tolerance,
        "cached Hull-White mismatch: calculated=({}, {}), expected=({cached_a}, {cached_sigma}), y={y_min_calc}",
        x_min[0],
        x_min[1]
    );
    Ok(())
}

#[test]
fn test_cached_hull_white_fixed_reversion() -> Result<()> {
    let today = Date::from_ymd(2002, Month::February, 15)?;
    let settlement = Date::from_ymd(2002, Month::February, 19)?;
    let ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement,
        0.04875825,
        DayCounter::from(Actual365Fixed::default()),
    )?);

    let mut model = Arc::new(RwLock::new(HullWhite::new(ts.clone(), 0.05, 0.01)?));
    let index = Arc::new(Euribor6M::with_forwarding(Some(ts.clone())).into_ibor());
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(JamshidianSwaptionPricer::new(model.clone()));

    let fixed_dc = DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis));
    let float_dc = DayCounter::from(Actual360::default());

    let mut swaptions = Vec::new();
    for &(start, length, vol) in &CALIBRATION_DATA {
        let quote = Arc::new(SimpleQuote::new(vol));
        let helper = SwaptionHelper::new(
            Period::new(start, TimeUnit::Years),
            Period::new(length, TimeUnit::Years),
            quote,
            index.clone(),
            Period::new(1, TimeUnit::Years),
            fixed_dc.clone(),
            float_dc.clone(),
            ts.clone(),
            CalibrationErrorType::RelativePriceError,
            None,
            1.0,
            VolatilityType::ShiftedLognormal,
            0.0,
            today,
        )?
        .with_pricer(pricer.clone());
        swaptions.push(helper);
    }

    let mut om = LevenbergMarquardt::default();
    let ec = EndCriteria::with_all(1000, 500, 1e-8, 1e-8, 1e-8)?;

    calibrate_model(
        &mut model,
        &mut swaptions,
        &mut om,
        &ec,
        None,
        &[],
        &HullWhite::fixed_reversion(),
    )?;
    let x_min = model.params();

    let cached_a = 0.05;
    let cached_sigma = 0.00585858;
    let tolerance = 1.0e-5;
    assert!(
        (x_min[0] - cached_a).abs() <= tolerance && (x_min[1] - cached_sigma).abs() <= tolerance,
        "cached Hull-White fixed-reversion mismatch: calculated=({}, {}), expected=({cached_a}, {cached_sigma})",
        x_min[0],
        x_min[1]
    );
    Ok(())
}

#[test]
fn test_cached_hull_white_2() -> Result<()> {
    let today = Date::from_ymd(2002, Month::February, 15)?;
    let settlement = Date::from_ymd(2002, Month::February, 19)?;
    let ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement,
        0.04875825,
        DayCounter::from(Actual365Fixed::default()),
    )?);

    let mut model = Arc::new(RwLock::new(HullWhite::with_defaults(ts.clone())?));
    let base_idx = Euribor6M::with_forwarding(Some(ts.clone())).into_ibor();
    let index0 = Arc::new(IborIndex::with_forwarding(
        base_idx.family_name(),
        base_idx.tenor(),
        0,
        base_idx.currency().clone(),
        base_idx.fixing_calendar(),
        base_idx.business_day_convention(),
        base_idx.end_of_month(),
        base_idx.day_counter().clone(),
        Some(ts.clone()),
    ));
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(JamshidianSwaptionPricer::new(model.clone()));

    let fixed_dc = DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis));
    let float_dc = DayCounter::from(Actual360::default());

    let mut swaptions = Vec::new();
    for &(start, length, vol) in &CALIBRATION_DATA {
        let quote = Arc::new(SimpleQuote::new(vol));
        let helper = SwaptionHelper::new(
            Period::new(start, TimeUnit::Years),
            Period::new(length, TimeUnit::Years),
            quote,
            index0.clone(),
            Period::new(1, TimeUnit::Years),
            fixed_dc.clone(),
            float_dc.clone(),
            ts.clone(),
            CalibrationErrorType::RelativePriceError,
            None,
            1.0,
            VolatilityType::ShiftedLognormal,
            0.0,
            today,
        )?
        .with_pricer(pricer.clone());
        swaptions.push(helper);
    }

    let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::with_all(10_000, 100, 1e-6, 1e-8, 1e-8)?;

    calibrate_model(&mut model, &mut swaptions, &mut om, &ec, None, &[], &[])?;
    let x_min = model.params();

    let cached_a = 0.0482063;
    let cached_sigma = 0.00582687;
    let tolerance = 1.0e-5;
    assert!(
        (x_min[0] - cached_a).abs() <= tolerance && (x_min[1] - cached_sigma).abs() <= tolerance,
        "cached Hull-White2 mismatch: calculated=({}, {}), expected=({cached_a}, {cached_sigma})",
        x_min[0],
        x_min[1]
    );
    Ok(())
}

#[test]
#[expect(clippy::too_many_lines, reason = "mirrors QuantLib testSwaps matrix")]
fn test_swaps() -> Result<()> {
    let calendar = Calendar::new(Target);
    let today = calendar.adjust(
        Date::from_ymd(2025, Month::January, 15)?,
        BusinessDayConvention::Following,
    );
    let settlement = calendar.advance(
        today,
        2,
        TimeUnit::Days,
        BusinessDayConvention::Following,
        false,
    )?;

    let dates = vec![
        settlement,
        calendar.advance(
            settlement,
            1,
            TimeUnit::Weeks,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            1,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            3,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            6,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            9,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            1,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            2,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            3,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            5,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            10,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
        calendar.advance(
            settlement,
            15,
            TimeUnit::Years,
            BusinessDayConvention::Following,
            false,
        )?,
    ];
    let discounts = vec![
        1.0, 0.999258, 0.996704, 0.990809, 0.981798, 0.972570, 0.963430, 0.929532, 0.889267,
        0.803693, 0.596903, 0.433022,
    ];

    let dc = DayCounter::from(Actual365Fixed::default());
    let ts: Arc<dyn YieldTermStructure> =
        Arc::new(DiscountCurve::new(dates, discounts, dc.clone())?);
    let model = HullWhite::with_defaults(ts.clone())?;
    let euribor = Arc::new(Euribor6M::with_forwarding(Some(ts.clone())).into_ibor());

    let starts = [-3, 0, 3];
    let lengths = [2, 5, 10];
    let rates = [0.02, 0.04, 0.06];
    let tolerance = 1.0e-8;
    let fixed_dc = DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis));
    let float_dc = DayCounter::from(Actual360::default());

    for (i, &start_m) in starts.iter().enumerate() {
        let start_date = calendar.advance(
            settlement,
            start_m,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?;
        if start_date < today {
            let fixing_date = calendar.advance(
                start_date,
                -2,
                TimeUnit::Days,
                BusinessDayConvention::Preceding,
                false,
            )?;
            euribor.add_fixing(fixing_date, 0.03, false)?;
        }

        for _j in 0..lengths.len() {
            // Note: mirrors QuantLib test-suite/shortratemodels.cpp line 397 (`length[i]`).
            let maturity = calendar.advance(
                start_date,
                lengths[i],
                TimeUnit::Years,
                BusinessDayConvention::Following,
                false,
            )?;
            let fixed_schedule = MakeSchedule::new()
                .from(start_date)
                .to(maturity)
                .with_tenor(Period::from_frequency(Frequency::Annual)?)
                .with_calendar(calendar.clone())
                .with_convention(BusinessDayConvention::Unadjusted)
                .with_termination_date_convention(BusinessDayConvention::Unadjusted)
                .with_rule(DateGenerationRule::Forward)
                .end_of_month(false)
                .build()?;
            let float_schedule = MakeSchedule::new()
                .from(start_date)
                .to(maturity)
                .with_tenor(Period::from_frequency(Frequency::Semiannual)?)
                .with_calendar(calendar.clone())
                .with_convention(BusinessDayConvention::Following)
                .with_termination_date_convention(BusinessDayConvention::Following)
                .with_rule(DateGenerationRule::Forward)
                .end_of_month(false)
                .build()?;

            for &rate in &rates {
                let nominal = 1_000_000.0;
                let fixed_leg = FixedRateLeg::new(fixed_schedule.clone())
                    .with_notional(nominal)
                    .with_coupon_rate(
                        rate,
                        fixed_dc.clone(),
                        Compounding::Simple,
                        Frequency::Annual,
                    )?
                    .build()?;
                let float_leg = IborLeg::new(float_schedule.clone(), euribor.clone())
                    .with_notional(nominal)
                    .with_payment_day_counter(float_dc.clone())
                    .build()?;

                let fixed_npv = CashFlows::npv(&fixed_leg, ts.as_ref(), false, None, None, today)?;
                let float_npv = CashFlows::npv(&float_leg, ts.as_ref(), false, None, None, today)?;
                let expected = float_npv - fixed_npv;

                let args = SwaptionArguments::from_legs(
                    SwapType::Payer,
                    nominal,
                    0.0,
                    &fixed_leg,
                    &float_leg,
                    start_date,
                    today,
                )?;
                let calculated = price_swap_on_tree(&model, &args, settlement, &dc, 120, false)?;
                let rel_error = ((expected - calculated) / expected).abs();
                assert!(
                    rel_error <= tolerance,
                    "swap NPV mismatch: calculated={calculated}, expected={expected}, rel_error={rel_error}"
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_futures_convexity_bias() -> Result<()> {
    let future_quote = 94.0;
    let sigma = 0.015;
    let t = 5.0;
    let tolerance = 1.0e-7;

    let cases = [
        (5.25, 0.03, 0.0573037),
        (5.25, 1e-4, 0.0568627),
        (5.25, 0.0, 0.0568611),
        (5.001, 0.03, 0.0575736),
        (5.0, 0.03, 0.0575747),
    ];

    for (big_t, a, expected_forward) in cases {
        let future_implied_rate = (100.0 - future_quote) / 100.0;
        let calculated_forward =
            future_implied_rate - HullWhite::convexity_bias(future_quote, t, big_t, sigma, a)?;
        let error = (calculated_forward - expected_forward).abs();
        assert!(
            error < tolerance,
            "convexity bias mismatch for T={big_t}, a={a}: calc={calculated_forward}, exp={expected_forward}, err={error}"
        );
    }
    Ok(())
}

#[test]
fn test_extended_cir_discount_factor() -> Result<()> {
    let today = Date::from_ymd(2025, Month::January, 15)?;
    let rate = 0.1;
    let r_ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        today,
        rate,
        DayCounter::from(Actual365Fixed::default()),
    )?);

    let now = 1.5;
    let maturity = 2.5;
    let cir_model = ExtendedCoxIngersollRoss::new(r_ts.clone(), rate, 1.0, 1e-4, rate, true)?;

    let expected = r_ts.discount_time(maturity, false)? / r_ts.discount_time(now, false)?;
    let calculated = cir_model.discount_bond_rate(now, maturity, rate)?;
    let tol = 1e-6;
    assert!(
        (expected - calculated).abs() <= tol,
        "ExtendedCIR zero-bond mismatch: calculated={calculated}, expected={expected}"
    );
    Ok(())
}

#[test]
fn test_vasicek_discount_factor_for_small_mean_reversion() -> Result<()> {
    let r0 = 0.05;
    let a = 1e-12;
    let b = 0.05;
    let sigma = 0.01;
    let lambda = 0.0;
    let now = 0.0;
    let maturity = 1.0;

    let model = Vasicek::new(r0, a, b, sigma, lambda)?;
    let expected = (-r0 * maturity + sigma * sigma * maturity * maturity * maturity / 6.0).exp();
    let calculated = model.discount_bond_rate(now, maturity, r0)?;
    assert!(
        (expected - calculated).abs() <= 1e-12,
        "Vasicek small mean-reversion mismatch: calculated={calculated}, expected={expected}"
    );
    Ok(())
}

#[test]
fn test_cir_bk_g2_and_cap_helper_smoke() -> Result<()> {
    let today = Date::from_ymd(2025, Month::January, 15)?;
    let dc = DayCounter::from(Actual365Fixed::default());
    let rate = 0.04;
    let ts: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(today, rate, dc)?);

    // Vasicek bond option put-call parity
    let vas = Vasicek::with_defaults()?;
    let k = 0.90;
    let call = vas.discount_bond_option(OptionType::Call, k, 1.0, 3.0)?;
    let put = vas.discount_bond_option(OptionType::Put, k, 1.0, 3.0)?;
    let p_s = vas.discount(3.0)?;
    let p_t = vas.discount(1.0)?;
    assert!((call - put - (p_s - k * p_t)).abs() < 1e-12);

    // CIR analytical bond & option + tree
    let cir = CoxIngersollRoss::with_defaults()?;
    let cir_call = cir.discount_bond_option(OptionType::Call, 0.85, 1.0, 3.0)?;
    let cir_put = cir.discount_bond_option(OptionType::Put, 0.85, 1.0, 3.0)?;
    let cir_ps = cir.discount(3.0)?;
    let cir_pt = cir.discount(1.0)?;
    assert!((cir_call - cir_put - (cir_ps - 0.85 * cir_pt)).abs() < 1e-10);
    let cir_tree = cir.tree(&TimeGrid::new(2.0, 10)?)?;
    let mut bond = DiscretizedDiscountBond::default();
    cir_tree.initialize(&mut bond, 2.0)?;
    cir_tree.rollback(&mut bond, 0.0)?;
    let pv = cir_tree.present_value(&bond)?;
    assert!((pv - cir.discount(2.0)?).abs() < 1e-3);

    // Black-Karasinski tree reproduces zero-coupon bond prices accurately
    let bk = BlackKarasinski::with_defaults(ts.clone())?;
    let bk_tree = bk.tree(&TimeGrid::new(2.0, 20)?)?;
    let mut bk_bond = DiscretizedDiscountBond::default();
    bk_tree.initialize(&mut bk_bond, 2.0)?;
    bk_tree.rollback(&mut bk_bond, 0.0)?;
    let bk_pv = bk_tree.present_value(&bk_bond)?;
    assert!((bk_pv - ts.discount_time(2.0, false)?).abs() < 1e-6);

    // G2++ bond option, 2-D tree, and semi-analytical swaption
    let g2 = G2::with_defaults(ts.clone())?;
    let g2_call = g2.discount_bond_option(OptionType::Call, 0.90, 1.0, 3.0)?;
    let g2_put = g2.discount_bond_option(OptionType::Put, 0.90, 1.0, 3.0)?;
    assert!(
        (g2_call
            - g2_put
            - (ts.discount_time(3.0, false)? - 0.90 * ts.discount_time(1.0, false)?))
        .abs()
            < 1e-12
    );
    let g2_tree = g2.tree(&TimeGrid::new(1.0, 10)?)?;
    let mut g2_bond = DiscretizedDiscountBond::default();
    g2_tree.initialize(&mut g2_bond, 1.0)?;
    g2_tree.rollback(&mut g2_bond, 0.0)?;
    assert!((g2_tree.present_value(&g2_bond)? - ts.discount_time(1.0, false)?).abs() < 1e-3);

    let index = Arc::new(Euribor6M::with_forwarding(Some(ts.clone())).into_ibor());
    let helper = SwaptionHelper::new(
        Period::new(1, TimeUnit::Years),
        Period::new(3, TimeUnit::Years),
        Arc::new(SimpleQuote::new(0.20)),
        index.clone(),
        Period::new(1, TimeUnit::Years),
        DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis)),
        DayCounter::from(Actual360::default()),
        ts.clone(),
        CalibrationErrorType::RelativePriceError,
        None,
        1.0,
        VolatilityType::ShiftedLognormal,
        0.0,
        today,
    )?;
    let g2_swpt = g2.swaption(helper.arguments(), helper.exercise_rate(), 6.0, 100)?;
    assert!(g2_swpt > 0.0 && g2_swpt.is_finite());

    // CapHelper with AnalyticCapFloorPricer on HullWhite
    let hw = Arc::new(RwLock::new(HullWhite::with_defaults(ts.clone())?));
    let mut cap_helper = CapHelper::new(
        Period::new(3, TimeUnit::Years),
        Arc::new(SimpleQuote::new(0.15)),
        index,
        Frequency::Annual,
        DayCounter::from(Thirty360::new(Thirty360Convention::BondBasis)),
        false,
        ts,
        CalibrationErrorType::RelativePriceError,
        VolatilityType::ShiftedLognormal,
        0.0,
        today,
    )?
    .with_pricer(Arc::new(AnalyticCapFloorPricer::new(hw)));
    assert!(cap_helper.model_value()? > 0.0);
    assert!(cap_helper.calibration_error()?.is_finite());

    // Check G2 params length
    assert_eq!(g2.params().len(), 5);
    let _ = Array::from_slice(&[0.1]);
    Ok(())
}
