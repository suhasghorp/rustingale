//! The parts of QuantLib `test-suite/gsr.cpp` that price nonstandard
//! swaptions; the rest is in `rustingale-models/tests/gsr.rs`.

use std::sync::{Arc, RwLock};

use rustingale_core::{Rate, Real, Result};
use rustingale_engines::{
    DiscountingSwapEngine, Gaussian1dExoticSettings, Gaussian1dNonstandardSwaptionEngine,
    Gaussian1dSwaptionEngine, JamshidianSwaptionEngine, underlying_swap,
};
use rustingale_indexes::{EuriborSwapIsdaFixA, Index, Sofr};
use rustingale_instruments::{
    FloatingLegIndex, NonstandardSwap, NonstandardSwapTerms, NonstandardSwaption,
    OvernightConventions, OvernightIndexedSwap, OvernightIndexedSwapTerms, PricingEngine, SwapType,
    Swaption, VanillaSwap, VanillaSwapTerms,
};
use rustingale_models::{
    Gaussian1dIntegration, Gaussian1dSwaptionPricer, Gsr, HullWhite, JamshidianSwaptionPricer,
};
use rustingale_termstructures::yields::ZeroCurve;
use rustingale_termstructures::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Exercise, Month, Period,
    Schedule, TimeUnit,
};

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

/// The end of `testGsrModel`: the engine against Jamshidian's method in the
/// Hull-White model.
#[test]
fn test_gsr_model_nonstandard_engine() -> Result<()> {
    let today = Date::new(15, Month::May, 2025)?;
    let curve: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.03, act365())?);
    let (volatility, reversion) = (0.01, 0.01);
    let gsr = Gsr::new(Arc::clone(&curve), vec![], &[volatility], reversion, 50.0)?;
    let hull_white = HullWhite::new(Arc::clone(&curve), reversion, volatility)?;

    let following = BusinessDayConvention::Following;
    let expiry =
        Calendar::new(Target::new()).advance(today, 5, TimeUnit::Years, following, false)?;
    let index = EuriborSwapIsdaFixA::with_forwarding(
        Period::new(10, TimeUnit::Years),
        Some(Arc::clone(&curve)),
    )?
    .into_swap_index();
    let swap = underlying_swap(&index, expiry, today)?;
    let legs = swap.fixed_vs_floating();
    let at_the_money = VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Payer,
        nominal: 1.0,
        fixed_schedule: legs.fixed_schedule().clone(),
        fixed_rate: index.fixing(expiry, today, false)?,
        fixed_day_count: legs.fixed_day_count().clone(),
        floating_schedule: legs.floating_schedule().clone(),
        ibor_index: Arc::new(index.ibor_index().clone()),
        spread: 0.0,
        floating_day_count: legs.floating_day_count().clone(),
        payment_convention: None,
        use_indexed_coupons: None,
    })?;
    let standard = Swaption::physical(at_the_money, Exercise::european(expiry));
    let nonstandard = NonstandardSwaption::try_from(&standard)?;

    let pricer = JamshidianSwaptionPricer::new(Arc::new(RwLock::new(hull_white)));
    let expected = JamshidianSwaptionEngine::new(pricer, today)
        .calculate(&standard)?
        .value;
    let engine = Gaussian1dNonstandardSwaptionEngine::new(
        Arc::new(RwLock::new(gsr)),
        Gaussian1dExoticSettings::default(),
        today,
    );
    let value = engine.calculate(&nonstandard)?.value;
    assert!(
        (value - expected).abs() <= 5.0e-5,
        "{value} against {expected}"
    );
    Ok(())
}

fn relative_difference(a: Real, b: Real) -> Real {
    (a - b).abs() / b.abs()
}

/// The nonstandard part of `testSofrSwaptionPaymentLag`.
#[test]
#[expect(clippy::too_many_lines, reason = "one C++ test")]
fn test_sofr_swaption_payment_lag_nonstandard_engine() -> Result<()> {
    let today = Date::new(30, Month::June, 2025)?;
    let (mut dates, mut rates) = (vec![today], vec![0.025]);
    for i in 1..=12_i32 {
        dates.push(today.checked_add_period(Period::new(i, TimeUnit::Years))?);
        rates.push(0.025 + 0.01 * (1.0 - (-Real::from(i) / 3.0).exp()));
    }
    let curve: Arc<dyn YieldTermStructure> = Arc::new(ZeroCurve::new(dates, rates, act365())?);
    let sofr = Arc::new(Sofr::with_forwarding(Some(Arc::clone(&curve))).into_overnight());
    let calendar = sofr.fixing_calendar();
    let following = BusinessDayConvention::Following;
    let advance = |date, n, unit| calendar.advance(date, n, unit, following, false);
    let expiry = calendar.adjust(
        today.checked_add_period(Period::new(3, TimeUnit::Years))?,
        following,
    );
    let start = advance(expiry, 2, TimeUnit::Days)?;
    let schedule = Schedule::new(
        start,
        advance(start, 5, TimeUnit::Years)?,
        Period::new(1, TimeUnit::Years),
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )?;

    let discounting = DiscountingSwapEngine::new(Arc::clone(&curve), today);
    let overnight_swap = |rate: Rate| {
        let mut terms = OvernightIndexedSwapTerms::new(
            SwapType::Payer,
            1.0,
            schedule.clone(),
            rate,
            act365(),
            Arc::clone(&sofr),
        );
        terms.payment_lag = 2;
        terms.payment_calendar = Some(calendar.clone());
        OvernightIndexedSwap::new(terms)
    };
    let probe = overnight_swap(0.0)?;
    let fair_rate = probe
        .fixed_vs_floating()
        .fair_rate(&discounting.calculate(&probe)?)?;
    let swap = overnight_swap(fair_rate)?;

    let gsr = Arc::new(RwLock::new(Gsr::new(
        Arc::clone(&curve),
        vec![],
        &[0.008],
        0.03,
        12.0,
    )?));
    let exercise = Exercise::european(expiry);
    let pricer =
        Gaussian1dSwaptionPricer::with_params(Arc::clone(&gsr), 128, 8.0, true, false, None);
    let gaussian = Gaussian1dSwaptionEngine::new(pricer, today)
        .calculate(&Swaption::physical(swap.clone(), exercise.clone()))?
        .value;

    // converting keeps the payment lag, and the value
    let converted = NonstandardSwap::from_overnight_indexed(&swap)?;
    assert_eq!(converted.payment_lag(), 2);
    assert!(discounting.calculate(&converted)?.value.abs() <= 1.0e-12);
    let engine = Gaussian1dNonstandardSwaptionEngine::new(
        gsr,
        Gaussian1dExoticSettings {
            integration: Gaussian1dIntegration {
                points: 128,
                std_devs: 8.0,
                ..Gaussian1dIntegration::default()
            },
            discount_curve: Some(curve),
            ..Gaussian1dExoticSettings::default()
        },
        today,
    );
    let value = |swap| {
        let swaption = NonstandardSwaption::physical(swap, exercise.clone());
        engine.calculate(&swaption).map(|results| results.value)
    };
    assert!(relative_difference(value(converted)?, gaussian) <= 2.0e-3);

    // the same with varying notionals and margins
    let periods = [0.0, 1.0, 2.0, 3.0, 4.0];
    let variable_swap = |scale: Real| {
        NonstandardSwap::new(
            NonstandardSwapTerms::new(
                SwapType::Payer,
                periods.map(|i| scale * (1.0 - 0.05 * i)).to_vec(),
                periods.map(|i| scale * (1.0 - 0.04 * i)).to_vec(),
                schedule.clone(),
                vec![fair_rate; 5],
                act365(),
                schedule.clone(),
                FloatingLegIndex::Overnight(Arc::clone(&sofr), OvernightConventions::default()),
                act365(),
            )
            .with_gearings_and_spreads(vec![1.0; 5], periods.map(|i| 0.0001 * i).to_vec())
            .with_payment_convention(following)
            .with_payment_lag(2)
            .with_payment_calendar(calendar.clone()),
        )
    };
    let swap = variable_swap(1.0)?;
    assert!(discounting.calculate(&swap)?.value.is_finite());
    for cash_flow in swap.floating_leg() {
        let coupon = cash_flow.as_coupon().expect("a coupon");
        assert_eq!(
            coupon.date(),
            advance(coupon.accrual_end_date(), 2, TimeUnit::Days)?
        );
    }
    let payer_value = value(swap)?;
    assert!(payer_value.is_finite() && payer_value >= 0.0);
    let scaled = value(variable_swap(2.0)?)?;
    assert!(relative_difference(scaled, 2.0 * payer_value) <= 1.0e-8);
    Ok(())
}
