//! Port of QuantLib `test-suite/constnotionalcrosscurrencybasisswap.cpp`.
//!
//! C++ sets the global evaluation date to 11 September 2018; here it is
//! passed to the engine and to the overnight legs.

mod xccy_curves;

use std::sync::Arc;

use rustingale_core::{Quote, Real, Result, SimpleQuote, Spread};
use rustingale_currencies::{GBPCurrency, USDCurrency};
use rustingale_engines::DiscountingConstNotionalCrossCurrencySwapEngine;
use rustingale_indexes::RateAveragingType;
use rustingale_indexes::ibor::{GBPLibor, Sofr, Sonia, USDLibor};
use rustingale_instruments::{
    ConstNotionalCrossCurrencyBasisSwap, CrossCurrencyFloatingLegTerms, CrossCurrencySwapResults,
    FloatingLegIndex, OvernightConventions, PricingEngine,
};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, UnitedKingdom, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, Month, Period, Schedule, TimeUnit,
};

const GBP_NOMINAL: Real = 10_000_000.0;

fn today() -> Date {
    Date::new(11, Month::September, 2018).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

/// Quarterly, from two business days after today for five years.
fn schedule() -> Result<Schedule> {
    let calendar = Calendar::new(JointCalendar::new(
        vec![
            Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
            Calendar::new(UnitedKingdom::default()),
        ],
        JointCalendarRule::JoinHolidays,
    ));
    let following = BusinessDayConvention::Following;
    let reference = calendar.adjust(today(), following);
    let start = calendar.advance(reference, 2, TimeUnit::Days, following, false)?;
    let end = start + Period::new(5, TimeUnit::Years);
    let convention = BusinessDayConvention::ModifiedFollowing;
    Schedule::new(
        start,
        end,
        months(3),
        calendar,
        convention,
        convention,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
}

/// Pays GBP on `gbp_index` plus `gbp_spread` against USD on `usd_index`.
fn basis_swap(
    gbp_index: FloatingLegIndex,
    usd_index: FloatingLegIndex,
    spot_fx: Real,
    gbp_spread: Spread,
) -> Result<ConstNotionalCrossCurrencyBasisSwap> {
    let schedule = schedule()?;
    ConstNotionalCrossCurrencyBasisSwap::new(
        CrossCurrencyFloatingLegTerms::new(
            GBP_NOMINAL,
            GBPCurrency::new(),
            schedule.clone(),
            gbp_index,
            gbp_spread,
        ),
        CrossCurrencyFloatingLegTerms::new(
            GBP_NOMINAL * spot_fx,
            USDCurrency::new(),
            schedule,
            usd_index,
            0.0,
        ),
        None,
        false,
    )
}

fn libor_basis_swap(
    spot_fx: Real,
    gbp_spread: Spread,
) -> Result<ConstNotionalCrossCurrencyBasisSwap> {
    let usd = USDLibor::with_forwarding(months(3), Some(xccy_curves::usd_projection()))?;
    let gbp = GBPLibor::with_forwarding(months(3), Some(xccy_curves::gbp_projection()))?;
    basis_swap(
        FloatingLegIndex::Ibor(Arc::new(gbp.into_ibor())),
        FloatingLegIndex::Ibor(Arc::new(usd.into_ibor())),
        spot_fx,
        gbp_spread,
    )
}

fn overnight_conventions(lockout_days: u32) -> OvernightConventions {
    OvernightConventions {
        lookback_days: Some(0),
        lockout_days,
        averaging_method: RateAveragingType::Compound,
        evaluation_date: Some(today()),
        ..OvernightConventions::default()
    }
}

fn overnight_basis_swap(
    spot_fx: Real,
    gbp_spread: Spread,
) -> Result<ConstNotionalCrossCurrencyBasisSwap> {
    let sofr = Sofr::with_forwarding(Some(xccy_curves::usd_projection())).into_overnight();
    let sonia = Sonia::with_forwarding(Some(xccy_curves::gbp_projection())).into_overnight();
    basis_swap(
        FloatingLegIndex::Overnight(Arc::new(sonia), overnight_conventions(3)),
        FloatingLegIndex::Overnight(Arc::new(sofr), overnight_conventions(2)),
        spot_fx,
        gbp_spread,
    )
}

fn price(
    swap: &ConstNotionalCrossCurrencyBasisSwap,
    spot_fx: Real,
) -> Result<CrossCurrencySwapResults> {
    DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        xccy_curves::usd_discount(),
        GBPCurrency::new(),
        xccy_curves::gbp_discount(),
        Arc::new(SimpleQuote::new(spot_fx)) as Arc<dyn Quote>,
        today(),
    )
    .calculate(swap)
}

#[track_caller]
fn check(what: &str, calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "failed to reproduce {what}: expected {expected}, calculated {calculated}, error {}",
        (calculated - expected).abs()
    );
}

#[test]
fn basis_xccy_swap_pricing() -> Result<()> {
    let swap = libor_basis_swap(1.0, 0.0)?;
    let results = price(&swap, 1.0)?;
    check("NPV", results.value(), 0.0, 0.01);
    check(
        "leg 0 BPS",
        results.leg_bps(0)?,
        -4_670.170_509_677_384,
        0.01,
    );
    Ok(())
}

#[test]
fn basis_on_xccy_swap_pricing() -> Result<()> {
    let swap = overnight_basis_swap(1.0, 0.0)?;
    let results = price(&swap, 1.0)?;
    check("NPV", results.value(), 0.263_677_349_314_09, 0.01);
    check(
        "leg 0 BPS",
        results.leg_bps(0)?,
        -4_670.170_509_677_384,
        0.01,
    );
    Ok(())
}

/// Rust-only: repricing at the fair pay or receive spread zeroes the swap,
/// and at a spot rate away from 1 the foreign (pay) leg is converted.
#[test]
fn basis_fair_spreads() -> Result<()> {
    let spot_fx = 1.3;
    let swap = libor_basis_swap(spot_fx, 0.001)?;
    let results = price(&swap, spot_fx)?;
    assert!(results.value().abs() > 1_000.0);
    check(
        "converted pay leg",
        results.leg_npv(0)?,
        results.in_ccy_leg_npv(0)? * spot_fx,
        1e-6,
    );
    check(
        "USD leg",
        results.leg_npv(1)?,
        results.in_ccy_leg_npv(1)?,
        0.0,
    );

    let fair_pay = swap.fair_pay_spread(&results)?;
    let at_fair = libor_basis_swap(spot_fx, fair_pay)?;
    check(
        "NPV at fair pay spread",
        price(&at_fair, spot_fx)?.value(),
        0.0,
        1e-6,
    );

    let fair_rec = swap.fair_rec_spread(&results)?;
    let schedule = schedule()?;
    let receive = CrossCurrencyFloatingLegTerms {
        spread: fair_rec,
        ..swap.receive().clone()
    };
    let at_fair =
        ConstNotionalCrossCurrencyBasisSwap::new(swap.pay().clone(), receive, None, false)?;
    check(
        "NPV at fair receive spread",
        price(&at_fair, spot_fx)?.value(),
        0.0,
        1e-6,
    );
    assert_eq!(swap.pay().schedule.dates(), schedule.dates());
    Ok(())
}

/// Rust-only: the notional exchanges open and close each leg, on the
/// schedule's calendar and convention, lagged by the coupon payment lag
/// only when asked; gearings scale the coupons.
#[test]
fn basis_notional_exchanges() -> Result<()> {
    let usd = Arc::new(
        USDLibor::with_forwarding(months(3), Some(xccy_curves::usd_projection()))?.into_ibor(),
    );
    let gbp = Arc::new(
        GBPLibor::with_forwarding(months(3), Some(xccy_curves::gbp_projection()))?.into_ibor(),
    );
    let schedule = schedule()?;
    let calendar = schedule.calendar().clone();
    let convention = schedule.business_day_convention();
    let legs = |lag_exchanges: bool, gearing: Real| {
        let mut pay = CrossCurrencyFloatingLegTerms::new(
            GBP_NOMINAL,
            GBPCurrency::new(),
            schedule.clone(),
            FloatingLegIndex::Ibor(Arc::clone(&gbp)),
            0.0,
        );
        pay.payment_lag = 2;
        pay.gearing = gearing;
        let mut receive = CrossCurrencyFloatingLegTerms::new(
            2.0 * GBP_NOMINAL,
            USDCurrency::new(),
            schedule.clone(),
            FloatingLegIndex::Ibor(Arc::clone(&usd)),
            0.0,
        );
        receive.payment_lag = 1;
        ConstNotionalCrossCurrencyBasisSwap::new(pay, receive, None, lag_exchanges)
    };
    let start = schedule.dates()[0];
    let end = *schedule.dates().last().unwrap();
    let lagged = |date, days| calendar.advance(date, days, TimeUnit::Days, convention, false);
    for (lag_exchanges, pay_lag, rec_lag) in [(false, 0, 0), (true, 2, 1)] {
        let swap = legs(lag_exchanges, 1.0)?;
        let legs = swap.cross_currency_swap().swap().legs();
        for (leg, nominal, lag) in [
            (&legs[0], GBP_NOMINAL, pay_lag),
            (&legs[1], 2.0 * GBP_NOMINAL, rec_lag),
        ] {
            let first = &leg[0];
            assert_eq!(first.amount(today())?, -nominal);
            assert_eq!(first.date(), lagged(start, lag)?);
            // the last coupon, paid with its lag, may follow the final exchange
            let finals: Vec<_> = leg
                .iter()
                .filter(|cf| cf.amount(today()).is_ok_and(|a| (a - nominal).abs() < 1e-9))
                .collect();
            assert_eq!(finals.len(), 1);
            assert_eq!(finals[0].date(), lagged(end, lag)?);
            assert!(leg.windows(2).all(|w| w[0].date() <= w[1].date()));
        }
    }
    // with a doubled pay gearing the pay coupons double
    let single = legs(false, 1.0)?;
    let double = legs(false, 2.0)?;
    let coupon = |swap: &ConstNotionalCrossCurrencyBasisSwap| {
        swap.cross_currency_swap().swap().legs()[0][1].amount(today())
    };
    assert!((coupon(&double)? - 2.0 * coupon(&single)?).abs() < 1e-6);
    Ok(())
}

/// Rust-only: an unadjusted termination date is adjusted on the schedule's
/// convention for the exchanges; the overnight conventions reach the legs;
/// fair spreads need the leg's BPS.
#[test]
fn basis_conventions() -> Result<()> {
    let base = schedule()?;
    let calendar = base.calendar().clone();
    let saturday = Date::new(16, Month::September, 2023)?;
    let schedule = Schedule::new(
        base.dates()[0],
        saturday,
        months(3),
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;
    let sofr =
        || Arc::new(Sofr::with_forwarding(Some(xccy_curves::usd_projection())).into_overnight());
    let sonia =
        || Arc::new(Sonia::with_forwarding(Some(xccy_curves::gbp_projection())).into_overnight());
    let swap = |conventions: OvernightConventions, spread: Spread| {
        ConstNotionalCrossCurrencyBasisSwap::new(
            CrossCurrencyFloatingLegTerms::new(
                GBP_NOMINAL,
                GBPCurrency::new(),
                schedule.clone(),
                FloatingLegIndex::Overnight(sonia(), conventions),
                spread,
            ),
            CrossCurrencyFloatingLegTerms::new(
                GBP_NOMINAL,
                USDCurrency::new(),
                schedule.clone(),
                FloatingLegIndex::Overnight(sofr(), conventions),
                0.0,
            ),
            None,
            false,
        )
    };
    let conventions = OvernightConventions {
        evaluation_date: Some(today()),
        ..OvernightConventions::default()
    };
    let plain = swap(conventions, 0.01)?;
    let leg = &plain.cross_currency_swap().swap().legs()[0];
    let exchange = calendar.adjust(saturday, BusinessDayConvention::ModifiedFollowing);
    assert_ne!(exchange, saturday);
    assert_eq!(leg.last().unwrap().date(), exchange);
    assert_eq!(leg.last().unwrap().amount(today())?, GBP_NOMINAL);

    // a later coupon (forecast, not fixed) changes with each convention
    let coupon = |swap: &ConstNotionalCrossCurrencyBasisSwap| {
        swap.cross_currency_swap().swap().legs()[0][4].amount(today())
    };
    let daily = swap(
        OvernightConventions {
            compound_spread_daily: true,
            ..conventions
        },
        0.01,
    )?;
    assert!((coupon(&daily)? - coupon(&plain)?).abs() > 1.0);
    let lookback = swap(
        OvernightConventions {
            lookback_days: Some(5),
            ..conventions
        },
        0.01,
    )?;
    assert!((coupon(&lookback)? - coupon(&plain)?).abs() > 1e-3);

    let expired = CrossCurrencySwapResults::expired(2);
    assert!(
        plain
            .fair_pay_spread(&expired)
            .unwrap_err()
            .to_string()
            .contains("Fair pay spread is not available")
    );
    assert!(plain.fair_rec_spread(&expired).is_err());
    Ok(())
}
