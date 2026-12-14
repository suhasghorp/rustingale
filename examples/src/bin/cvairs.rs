//! The change in a swap's fair rate for the risk that the counterparty
//! defaults (QuantLib's `CVAIRS` example).
//!
//! It reproduces table 2 on page 11 of D. Brigo and M. Masetti, *A Formula
//! for Interest Rate Swaps Valuation under Counterparty Risk in presence of
//! Netting Agreements* (2005).

use std::sync::Arc;

use rustingale::engines::{
    CounterpartyAdjSwapEngine, DiscountingSwapEngine, MakeVanillaSwap, SwapRateHelper,
    SwapRateHelperTerms,
};
use rustingale::instruments::{PricingEngine, SwapType};
use rustingale::math::interpolations::BackwardFlat;
use rustingale::termstructures::credit::{
    DefaultProbabilityTermStructure, InterpolatedHazardRateCurve,
};
use rustingale::termstructures::yields::YieldBootstrapTrait;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{Actual360, ActualActual, ActualActualConvention};
use rustingale::{
    BootstrapHelper, BusinessDayConvention, Calendar, Date, DayCounter, Euribor3M, Extrapolator,
    Frequency, LogLinear, Month, Period, PiecewiseYieldCurve, Rate, Real, Result, SimpleQuote,
    TimeUnit, YieldTermStructure,
};
use rustingale_examples::Percent;

use BusinessDayConvention::{Following, ModifiedFollowing};
use TimeUnit::{Days, Months, Years};

/// Swap tenors in years and market rates, ignoring counterparty risk.
const SWAP_RATES: [(i32, Rate); 6] = [
    (5, 0.03249),
    (10, 0.04074),
    (15, 0.04463),
    (20, 0.04675),
    (25, 0.04775),
    (30, 0.04811),
];

/// The months the default intensities below are for.
const DEFAULT_TENORS: [i32; 10] = [0, 12, 36, 60, 84, 120, 180, 240, 300, 360];

/// Three risk levels: default intensities and recovery rate.
const RISKS: [([Real; 10], Real); 3] = [
    (
        [
            0.0036, 0.0036, 0.0065, 0.0099, 0.0111, 0.0177, 0.0177, 0.0177, 0.0177, 0.0177,
        ],
        0.4,
    ),
    (
        [
            0.0202, 0.0202, 0.0231, 0.0266, 0.0278, 0.0349, 0.0349, 0.0349, 0.0349, 0.0349,
        ],
        0.35,
    ),
    (
        [
            0.0534, 0.0534, 0.0564, 0.06, 0.0614, 0.0696, 0.0696, 0.0696, 0.0696, 0.0696,
        ],
        0.3,
    ),
];

fn main() -> Result<()> {
    let calendar = Calendar::new(Target::new());
    // must be a business day
    let today = calendar.adjust(Date::new(10, Month::March, 2004)?, Following);
    let actual_actual = || DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));

    let euribor = Arc::new(Euribor3M::new().into_ibor());
    let mut helpers: Vec<Arc<dyn BootstrapHelper<dyn YieldTermStructure>>> = Vec::new();
    for (years, rate) in SWAP_RATES {
        helpers.push(Arc::new(SwapRateHelper::new(
            Arc::new(SimpleQuote::new(rate)),
            Arc::clone(&euribor),
            SwapRateHelperTerms::tenor(
                Period::new(years, Years),
                calendar.clone(),
                Frequency::Quarterly,
                ModifiedFollowing,
                actual_actual(),
            ),
            today,
        )?));
    }
    let mut curve = PiecewiseYieldCurve::new(
        calendar.advance(today, 2, Days, Following, false)?,
        helpers,
        actual_actual(),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )?;
    curve.enable_extrapolation();
    let curve: Arc<dyn YieldTermStructure> = Arc::new(curve);

    let default_dates = DEFAULT_TENORS
        .iter()
        .map(|&months| calendar.advance(today, months, Months, Following, false))
        .collect::<Result<Vec<_>>>()?;
    let black_volatility = 0.15;
    let risky_engines = RISKS
        .iter()
        .map(|(intensities, recovery_rate)| {
            let mut defaults = InterpolatedHazardRateCurve::with_interpolator(
                default_dates.clone(),
                intensities.to_vec(),
                DayCounter::new(Actual360::new()),
                calendar.clone(),
                &BackwardFlat,
            )?;
            defaults.enable_extrapolation();
            let defaults: Arc<dyn DefaultProbabilityTermStructure> = Arc::new(defaults);
            Ok(CounterpartyAdjSwapEngine::with_black_volatility(
                Arc::clone(&curve),
                black_volatility,
                defaults,
                *recovery_rate,
                today,
            ))
        })
        .collect::<Result<Vec<_>>>()?;
    let riskless_engine = DiscountingSwapEngine::new(Arc::clone(&curve), today);

    println!("\n-- Correction in the contract fix rate in bp --");
    // The paper plots the correction to be subtracted; here it is printed
    // with its sign
    let index = Arc::new(Euribor3M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
    for (years, rate) in SWAP_RATES {
        let swap = MakeVanillaSwap::new(Period::new(years, Years), Arc::clone(&index), today)
            .with_fixed_rate(rate)
            .with_settlement_days(2)
            .with_fixed_leg_day_count(actual_actual())
            .with_fixed_leg_tenor(Period::new(3, Months))
            .with_fixed_leg_convention(ModifiedFollowing)
            .with_fixed_leg_termination_date_convention(ModifiedFollowing)
            .with_fixed_leg_calendar(calendar.clone())
            .with_floating_leg_calendar(calendar.clone())
            .with_nominal(100.0)
            .with_type(SwapType::Payer)
            .build()?;
        // should recover the input here:
        let riskless = swap.fair_rate(&riskless_engine.calculate(&swap)?)?;
        print!("{years:4} | {:5.3}", Percent(riskless));
        for engine in &risky_engines {
            let risky = engine.calculate(&swap)?.fair_rate;
            print!(" | {:6.2}", 10000.0 * (risky - riskless));
        }
        println!();
    }
    println!();
    Ok(())
}
