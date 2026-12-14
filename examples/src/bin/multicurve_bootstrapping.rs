//! Forecasts 6-month Euribor on one curve and discounts on another, the
//! Eonia curve, to price two swaps before and after a market move
//! (QuantLib's `MulticurveBootstrapping` example).

use std::sync::Arc;

use rustingale::engines::{
    DepositRateHelper, DiscountingSwapEngine, FraHelperOptions, FraRateHelper, FraStart,
    OisRateHelper, OisRateHelperTerms, SwapRateHelper, SwapRateHelperTerms,
};
use rustingale::instruments::{
    InstrumentResults, PricingEngine, SwapType, VanillaSwap, VanillaSwapTerms,
};
use rustingale::math::interpolations::MonotonicLogCubic;
use rustingale::termstructures::yields::{YieldBootstrapSolver, YieldBootstrapTrait};
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{Actual360, Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale::{
    BootstrapHelper, BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Eonia,
    Euribor6M, Extrapolator, Frequency, IterativeBootstrap, Month, Period, PiecewiseYieldCurve,
    QlError, Quote, Rate, Result, Schedule, SimpleQuote, TimeUnit, YieldTermStructure,
};
use rustingale_examples::Percent;

use BusinessDayConvention::{Following, ModifiedFollowing, Unadjusted};
use TimeUnit::{Months, Weeks, Years};

type RateHelpers = Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>>;

fn quote(value: Rate) -> Arc<dyn Quote> {
    Arc::new(SimpleQuote::new(value))
}

fn calendar() -> Calendar {
    Calendar::new(Target::new())
}

fn actual_365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn actual_360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn thirty_360() -> DayCounter {
    DayCounter::new(Thirty360::new(Thirty360Convention::European))
}

/// The curve for discounting cash flows, on deposits and Eonia swaps.
fn eonia_curve(today: Date) -> Result<Arc<dyn YieldTermStructure>> {
    let mut helpers = RateHelpers::new();

    // deposits
    for (settlement_days, rate) in [(0, 0.0004), (1, 0.0004), (2, 0.0004)] {
        helpers.push(Arc::new(DepositRateHelper::new(
            quote(rate),
            Period::new(1, TimeUnit::Days),
            settlement_days,
            calendar(),
            Following,
            false,
            actual_360(),
            today,
        )?));
    }

    let eonia = Arc::new(Eonia::new().into_overnight());
    let mut add_swap = |terms, rate| -> Result<()> {
        helpers.push(Arc::new(OisRateHelper::new(
            quote(rate),
            Arc::clone(&eonia),
            terms,
            today,
        )?));
        Ok(())
    };

    // short-term OIS
    for (length, unit, rate) in [
        (1, Weeks, 0.00070),
        (2, Weeks, 0.00069),
        (3, Weeks, 0.00078),
        (1, Months, 0.00074),
    ] {
        let tenor = Period::new(length, unit);
        add_swap(OisRateHelperTerms::tenor(Some(2), tenor), rate)?;
    }

    // dated OIS
    for (start, end, rate) in [
        ((16, Month::January), (13, Month::February), 0.000_460),
        ((13, Month::February), (13, Month::March), 0.000_160),
        ((13, Month::March), (10, Month::April), -0.000_070),
        ((10, Month::April), (8, Month::May), -0.000_130),
        ((8, Month::May), (12, Month::June), -0.000_140),
    ] {
        let start = Date::new(start.0, start.1, 2013)?;
        let end = Date::new(end.0, end.1, 2013)?;
        add_swap(OisRateHelperTerms::dates(start, end), rate)?;
    }

    // long-term OIS
    for (length, unit, rate) in [
        (15, Months, 0.00002),
        (18, Months, 0.00008),
        (21, Months, 0.00021),
        (2, Years, 0.00036),
        (3, Years, 0.00127),
        (4, Years, 0.00274),
        (5, Years, 0.00456),
        (6, Years, 0.00647),
        (7, Years, 0.00827),
        (8, Years, 0.00996),
        (9, Years, 0.01147),
        (10, Years, 0.0128),
        (11, Years, 0.01404),
        (12, Years, 0.01516),
        (15, Years, 0.01764),
        (20, Years, 0.01939),
        (25, Years, 0.02003),
        (30, Years, 0.02038),
    ] {
        let tenor = Period::new(length, unit);
        add_swap(OisRateHelperTerms::tenor(Some(2), tenor), rate)?;
    }

    let mut curve = PiecewiseYieldCurve::new(
        today,
        helpers,
        actual_365(),
        MonotonicLogCubic::new(),
        YieldBootstrapTrait::Discount,
    )?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

/// The curve for forecasting 6-month Euribor, on a deposit, FRAs and swaps
/// discounted on `discount_curve`. The 5-year swap is quoted at
/// `five_year_rate`.
fn euribor_curve(
    today: Date,
    settlement: Date,
    discount_curve: &Arc<dyn YieldTermStructure>,
    five_year_rate: Rate,
) -> Result<Arc<dyn YieldTermStructure>> {
    let euribor = Arc::new(Euribor6M::new().into_ibor());
    let mut helpers: RateHelpers = vec![Arc::new(DepositRateHelper::new(
        quote(0.00312),
        Period::new(6, Months),
        3,
        calendar(),
        Following,
        false,
        actual_360(),
        today,
    )?)];

    let fra_rates = [
        0.002930, 0.002720, 0.002600, 0.002560, 0.002520, 0.002480, 0.002540, 0.002610, 0.002670,
        0.002790, 0.002910, 0.003030, 0.003180, 0.003350, 0.003520, 0.003710, 0.003890, 0.004090,
    ];
    for (months_to_start, rate) in (1..).zip(fra_rates) {
        helpers.push(Arc::new(FraRateHelper::new(
            quote(rate),
            FraStart::Period(Period::new(months_to_start, Months)),
            &euribor,
            FraHelperOptions::default(),
            today,
        )?));
    }

    for (years, rate) in [
        (3, 0.004240),
        (4, 0.005760),
        (5, five_year_rate),
        (6, 0.009540),
        (7, 0.011350),
        (8, 0.013030),
        (9, 0.014520),
        (10, 0.015840),
        (12, 0.018090),
        (15, 0.020370),
        (20, 0.021870),
        (25, 0.022340),
        (30, 0.022560),
        (35, 0.022950),
        (40, 0.023480),
        (50, 0.024210),
        (60, 0.024630),
    ] {
        let terms = SwapRateHelperTerms {
            discount_curve: Some(Arc::clone(discount_curve)),
            ..SwapRateHelperTerms::tenor(
                Period::new(years, Years),
                calendar(),
                Frequency::Annual,
                Unadjusted,
                thirty_360(),
            )
        };
        helpers.push(Arc::new(SwapRateHelper::new(
            quote(rate),
            Arc::clone(&euribor),
            terms,
            today,
        )?));
    }

    // If needed, it's possible to change the tolerance; the default is
    // 1.0e-12. Depending on the bootstrap algorithm, it's possible to pass
    // other parameters.
    Ok(Arc::new(PiecewiseYieldCurve::from_reference_date(
        settlement,
        helpers,
        actual_365(),
        Vec::new(),
        Vec::new(),
        MonotonicLogCubic::new(),
        YieldBootstrapTrait::Discount,
        YieldBootstrapSolver::Iterative(IterativeBootstrap::default().with_accuracy(1.0e-15)),
    )?))
}

/// A 5-year swap paying `fixed_rate` from `start`.
fn five_year_swap(
    start: Date,
    fixed_rate: Rate,
    forecast_curve: Arc<dyn YieldTermStructure>,
) -> Result<VanillaSwap> {
    let schedule = |frequency, convention| {
        Schedule::new(
            start,
            start + Period::new(5, Years),
            Period::from_frequency(frequency)?,
            calendar(),
            convention,
            convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
    };
    VanillaSwap::new(VanillaSwapTerms {
        swap_type: SwapType::Payer,
        nominal: 1_000_000.0,
        fixed_schedule: schedule(Frequency::Annual, Unadjusted)?,
        fixed_rate,
        fixed_day_count: thirty_360(),
        floating_schedule: schedule(Frequency::Semiannual, ModifiedFollowing)?,
        ibor_index: Arc::new(Euribor6M::with_forwarding(Some(forecast_curve)).into_ibor()),
        spread: 0.0,
        floating_day_count: actual_360(),
        payment_convention: None,
        use_indexed_coupons: None,
    })
}

fn main() -> Result<()> {
    let today = Date::new(11, Month::December, 2012)?;
    let settlement = calendar().advance(today, 2, TimeUnit::Days, Following, false)?;
    println!("\nToday: {}, {today}", today.weekday());
    println!("Settlement date: {}, {settlement}", settlement.weekday());

    let discount_curve = eonia_curve(today)?;
    let engine = DiscountingSwapEngine::new(Arc::clone(&discount_curve), today);

    let fixed_rate = 0.007;
    let spot_label = format!("5-years swap paying {:.2}", Percent(fixed_rate));
    let forward_label = format!(
        "5-years, 1-year forward swap paying {:.2}",
        Percent(fixed_rate)
    );
    let label_width = spot_label.len().max(forward_label.len()) + 1;
    let header = format!(
        "{:label_width$} | net present value | fair spread | fair fixed rate",
        ""
    );
    let rule = "-".repeat(header.len());
    let double_rule = "=".repeat(header.len());

    let print_swap = |label: &str, swap: &VanillaSwap| -> Result<Rate> {
        let results = engine.calculate(swap)?;
        let fair_rate = swap.fair_rate(&results)?;
        println!(
            "{label:>label_width$} | {:>17.2} | {:>9.2} | {:>13.2}",
            results.npv(),
            Percent(swap.fair_spread(&results)?),
            Percent(fair_rate)
        );
        Ok(fair_rate)
    };

    // After the first pass, let's say that the 5-years swap rate goes up to
    // 0.90%. C++ sets the quote and the curve bootstraps itself again; here
    // we build the new curve.
    for five_year_rate in [0.007_620, 0.0090] {
        println!("{double_rule}");
        println!(
            " With 5-year market swap-rate = {:.2}",
            Percent(five_year_rate)
        );
        println!("{rule}\n{header}\n{rule}");

        let forecast_curve = euribor_curve(today, settlement, &discount_curve, five_year_rate)?;

        let spot_swap = five_year_swap(settlement, fixed_rate, Arc::clone(&forecast_curve))?;
        let fair_rate = print_swap(&spot_label, &spot_swap)?;
        // let's check that the 5 years swap has been correctly re-priced
        if (fair_rate - five_year_rate).abs() >= 1.0e-8 {
            return Err(QlError::InvalidOperation("5-years swap mispriced!".into()));
        }
        println!("{rule}");

        // The 1Y forward 5Y swap doesn't change with the 5-years rate; it
        // depends on the 1-year and 6-years rates, which don't move.
        let forward_start = calendar().advance(settlement, 1, Years, Following, false)?;
        let forward_swap = five_year_swap(forward_start, fixed_rate, forecast_curve)?;
        print_swap(&forward_label, &forward_swap)?;
    }
    println!("{double_rule}");
    Ok(())
}
