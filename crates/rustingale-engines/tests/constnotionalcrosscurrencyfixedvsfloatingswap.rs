//! Port of QuantLib `test-suite/constnotionalcrosscurrencyfixedvsfloatingswap.cpp`.
//!
//! C++ sets the global evaluation date to 11 September 2018; here it is
//! passed to the engine. The cached values are C++'s at-par Ibor coupon
//! values, the default of both libraries.

mod xccy_curves;

use std::sync::Arc;

use rustingale_core::{Quote, Rate, Real, Result, SimpleQuote, Spread};
use rustingale_currencies::{TRYCurrency, USDCurrency};
use rustingale_engines::DiscountingConstNotionalCrossCurrencySwapEngine;
use rustingale_indexes::ibor::USDLibor;
use rustingale_instruments::{
    ConstNotionalCrossCurrencyFixedVsFloatingSwap, CrossCurrencyFixedLegTerms,
    CrossCurrencyFixedVsFloatingLegTerms, CrossCurrencySwapResults, FloatingLegIndex,
    PricingEngine, SwapType,
};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, Turkey, UnitedKingdom, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::Actual360;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Month, Period, Schedule,
    TimeUnit,
};

const USD_NOMINAL: Real = 10_000_000.0;
const SPOT_FX: Real = 6.4304;

fn today() -> Date {
    Date::new(11, Month::September, 2018).unwrap()
}

fn calendar() -> Calendar {
    Calendar::new(JointCalendar::new(
        vec![
            Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
            Calendar::new(UnitedKingdom::default()),
            Calendar::new(Turkey::new()),
        ],
        JointCalendarRule::JoinHolidays,
    ))
}

fn schedule(tenor: Period) -> Result<Schedule> {
    let calendar = calendar();
    let following = BusinessDayConvention::Following;
    let reference = calendar.adjust(today(), following);
    let start = calendar.advance(reference, 2, TimeUnit::Days, following, false)?;
    let end = start + Period::new(5, TimeUnit::Years);
    let convention = BusinessDayConvention::ModifiedFollowing;
    Schedule::new(
        start,
        end,
        tenor,
        calendar,
        convention,
        convention,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )
}

/// Pays (for a payer) TRY at `rate` against USD Libor 3M plus `spread`.
fn swap(
    swap_type: SwapType,
    rate: Rate,
    spread: Spread,
) -> Result<ConstNotionalCrossCurrencyFixedVsFloatingSwap> {
    let payment_convention = BusinessDayConvention::Following;
    let index = USDLibor::with_forwarding(
        Period::new(3, TimeUnit::Months),
        Some(xccy_curves::usd_projection()),
    )?;
    ConstNotionalCrossCurrencyFixedVsFloatingSwap::new(
        swap_type,
        CrossCurrencyFixedLegTerms {
            nominal: USD_NOMINAL * SPOT_FX,
            currency: TRYCurrency::new(),
            schedule: schedule(Period::new(1, TimeUnit::Years))?,
            rate,
            day_count: DayCounter::new(Actual360::new()),
            payment_convention,
            payment_lag: 0,
            payment_calendar: calendar(),
        },
        CrossCurrencyFixedVsFloatingLegTerms {
            nominal: USD_NOMINAL,
            currency: USDCurrency::new(),
            schedule: schedule(Period::new(3, TimeUnit::Months))?,
            index: FloatingLegIndex::Ibor(Arc::new(index.into_ibor())),
            spread,
            payment_convention,
            payment_lag: 0,
            payment_calendar: calendar(),
            use_indexed_coupons: None,
            stub_index_selection: None,
        },
    )
}

fn price(swap: &ConstNotionalCrossCurrencyFixedVsFloatingSwap) -> Result<CrossCurrencySwapResults> {
    DiscountingConstNotionalCrossCurrencySwapEngine::new(
        USDCurrency::new(),
        xccy_curves::usd_discount(),
        TRYCurrency::new(),
        xccy_curves::try_discount(),
        Arc::new(SimpleQuote::new(1.0 / SPOT_FX)) as Arc<dyn Quote>,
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
fn fix_float_xccy_swap_pricing() -> Result<()> {
    let xccy = swap(SwapType::Payer, 0.249, 0.0)?;
    let results = price(&xccy)?;
    let tolerance = 0.01;
    check("NPV", results.value(), 129_777.91, tolerance);

    let (pay_npv, pay_bps) = (-12_286.45, -2_628.39);
    check("leg 0 NPV", results.leg_npv(0)?, pay_npv, tolerance);
    check("leg 0 BPS", results.leg_bps(0)?, pay_bps, tolerance);
    check(
        "leg 0 inCcyNPV",
        results.in_ccy_leg_npv(0)?,
        pay_npv * SPOT_FX,
        tolerance * SPOT_FX,
    );
    check(
        "leg 0 inCcyBPS",
        results.in_ccy_leg_bps(0)?,
        pay_bps * SPOT_FX,
        tolerance * SPOT_FX,
    );

    let (rec_npv, rec_bps) = (142_064.36, 4_735.03);
    check("leg 1 NPV", results.leg_npv(1)?, rec_npv, tolerance);
    check("leg 1 BPS", results.leg_bps(1)?, rec_bps, tolerance);
    check(
        "leg 1 inCcyNPV",
        results.in_ccy_leg_npv(1)?,
        rec_npv,
        tolerance,
    );
    check(
        "leg 1 inCcyBPS",
        results.in_ccy_leg_bps(1)?,
        rec_bps,
        tolerance,
    );

    check(
        "fair fixed rate",
        xccy.fair_rate(&results)?,
        0.253_937_551_076,
        1e-10,
    );
    check(
        "fair spread",
        xccy.fair_spread(&results)?,
        -0.002_740_802_104,
        1e-10,
    );
    Ok(())
}

/// Rust-only: a receiver holds the legs the other way round, is worth the
/// opposite, and has the same fair rate and spread; repricing at them
/// zeroes the swap.
#[test]
fn fix_float_receiver_and_fair_values() -> Result<()> {
    let payer = swap(SwapType::Payer, 0.249, 0.0)?;
    let receiver = swap(SwapType::Receiver, 0.249, 0.0)?;
    let paid = price(&payer)?;
    let received = price(&receiver)?;
    check("receiver NPV", received.value(), -paid.value(), 1e-6);
    check(
        "receiver float leg",
        received.leg_npv(0)?,
        -paid.leg_npv(1)?,
        1e-6,
    );
    check(
        "receiver fixed leg",
        received.leg_npv(1)?,
        -paid.leg_npv(0)?,
        1e-6,
    );
    assert_eq!(receiver.swap_type(), SwapType::Receiver);
    assert_eq!(
        receiver.cross_currency_swap().leg_currency(0)?,
        &USDCurrency::new()
    );
    assert_eq!(
        payer.cross_currency_swap().leg_currency(0)?,
        &TRYCurrency::new()
    );

    let fair_rate = receiver.fair_rate(&received)?;
    check(
        "receiver fair rate",
        fair_rate,
        payer.fair_rate(&paid)?,
        1e-12,
    );
    let fair_spread = receiver.fair_spread(&received)?;
    check(
        "receiver fair spread",
        fair_spread,
        payer.fair_spread(&paid)?,
        1e-12,
    );
    check(
        "NPV at fair rate",
        price(&swap(SwapType::Receiver, fair_rate, 0.0)?)?.value(),
        0.0,
        1e-6,
    );
    check(
        "NPV at fair spread",
        price(&swap(SwapType::Payer, 0.249, fair_spread)?)?.value(),
        0.0,
        1e-6,
    );
    Ok(())
}

/// Rust-only: legs with different spans exchange their notionals over the
/// widest one, on each leg's payment calendar and convention; coupon
/// payment conventions, lags and calendars reach both legs.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "one scenario: the legs, their exchanges and coupon dates"
)]
fn fix_float_leg_conventions() -> Result<()> {
    use rustingale_cashflows::Leg;
    use rustingale_indexes::ibor::Sofr;
    use rustingale_instruments::OvernightConventions;
    use rustingale_time::calendars::NullCalendar;

    let calendar = calendar();
    let unadjusted = BusinessDayConvention::Unadjusted;
    let schedule = |start, end, tenor| {
        Schedule::new(
            start,
            end,
            tenor,
            calendar.clone(),
            BusinessDayConvention::ModifiedFollowing,
            unadjusted,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )
    };
    let fixed_start = Date::new(13, Month::September, 2018)?;
    let float_start = Date::new(13, Month::December, 2018)?;
    // both Saturdays, left unadjusted
    let fixed_end = Date::new(16, Month::September, 2023)?;
    let float_end = Date::new(17, Month::June, 2023)?;
    let libor = || -> Result<FloatingLegIndex> {
        let index = USDLibor::with_forwarding(
            Period::new(3, TimeUnit::Months),
            Some(xccy_curves::usd_projection()),
        )?;
        Ok(FloatingLegIndex::Ibor(Arc::new(index.into_ibor())))
    };
    let build = |index: FloatingLegIndex, lag: u32, payment_calendar: Calendar| {
        ConstNotionalCrossCurrencyFixedVsFloatingSwap::new(
            SwapType::Payer,
            CrossCurrencyFixedLegTerms {
                nominal: USD_NOMINAL * SPOT_FX,
                currency: TRYCurrency::new(),
                schedule: schedule(fixed_start, fixed_end, Period::new(1, TimeUnit::Years))?,
                rate: 0.25,
                day_count: DayCounter::new(Actual360::new()),
                payment_convention: unadjusted,
                payment_lag: 0,
                payment_calendar: calendar.clone(),
            },
            CrossCurrencyFixedVsFloatingLegTerms {
                nominal: USD_NOMINAL,
                currency: USDCurrency::new(),
                schedule: schedule(float_start, float_end, Period::new(3, TimeUnit::Months))?,
                index,
                spread: 0.0,
                payment_convention: unadjusted,
                payment_lag: lag,
                payment_calendar,
                use_indexed_coupons: None,
                stub_index_selection: None,
            },
        )
    };
    let dates = |leg: &Leg| leg.iter().map(|cf| cf.date()).collect::<Vec<_>>();
    let exchanges = |leg: &Leg, nominal: Real| -> Result<()> {
        assert_eq!(leg[0].amount(today())?, -nominal);
        assert_eq!(leg[0].date(), fixed_start);
        let finals: Vec<_> = leg
            .iter()
            .filter(|cf| cf.amount(today()).is_ok_and(|a| (a - nominal).abs() < 1e-6))
            .map(|cf| cf.date())
            .collect();
        assert_eq!(finals, vec![fixed_end]);
        Ok(())
    };

    let lagged = build(libor()?, 2, calendar.clone())?;
    let legs = lagged.cross_currency_swap().swap().legs();
    exchanges(&legs[0], USD_NOMINAL * SPOT_FX)?;
    exchanges(&legs[1], USD_NOMINAL)?;
    // the fixed coupons are paid unadjusted, the floating ones two days late
    // (the last coupon and the final exchange)
    assert_eq!(
        dates(&legs[0]).iter().filter(|&&d| d == fixed_end).count(),
        2
    );
    let paid = calendar.advance(float_end, 2, TimeUnit::Days, unadjusted, false)?;
    assert!(dates(&legs[1]).contains(&paid));
    assert!(!dates(&legs[1]).contains(&float_end));

    let unlagged = build(libor()?, 0, calendar.clone())?;
    assert!(dates(&unlagged.cross_currency_swap().swap().legs()[1]).contains(&float_end));

    // an overnight leg paid one day late on a calendar without holidays
    let sofr = Sofr::with_forwarding(Some(xccy_curves::usd_projection())).into_overnight();
    let conventions = OvernightConventions {
        evaluation_date: Some(today()),
        ..OvernightConventions::default()
    };
    let overnight = build(
        FloatingLegIndex::Overnight(Arc::new(sofr), conventions),
        1,
        Calendar::new(NullCalendar::new()),
    )?;
    let next_day = float_end + Period::new(1, TimeUnit::Days);
    assert!(dates(&overnight.cross_currency_swap().swap().legs()[1]).contains(&next_day));

    // fair values need the leg's BPS
    let expired = CrossCurrencySwapResults::expired(2);
    assert!(
        lagged
            .fair_rate(&expired)
            .unwrap_err()
            .to_string()
            .contains("Fair fixed rate is not available")
    );
    assert!(
        lagged
            .fair_spread(&expired)
            .unwrap_err()
            .to_string()
            .contains("Fair spread is not available")
    );
    Ok(())
}
