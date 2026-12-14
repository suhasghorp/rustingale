//! Calibrates short-rate models to swaption volatilities, and prices
//! Bermudan swaptions on them (QuantLib's `BermudanSwaption` example).

use std::sync::{Arc, RwLock};

use rustingale::engines::{
    DiscountingSwapEngine, FdG2SwaptionEngine, FdHullWhiteSwaptionEngine, TreeSwaptionEngine,
};
use rustingale::instruments::{
    PricingEngine, SwapType, Swaption, SwaptionResults, VanillaSwap, VanillaSwapTerms,
};
use rustingale::math::optimization::EndCriteria;
use rustingale::models::{
    BlackKarasinski, CalibratedModel, CalibrationErrorType, CalibrationHelper, G2,
    G2SwaptionPricer, HullWhite, JamshidianSwaptionPricer, SwaptionHelper, SwaptionPricer,
    calibrate_model,
};
use rustingale::termstructures::VolatilityType;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale::{
    BusinessDayConvention, Calendar, Coupon, Date, DateGenerationRule, DayCounter, Euribor6M,
    Exercise, FlatForward, InterestRateIndex, LevenbergMarquardt, Month, Period, Rate, Result,
    Schedule, SimpleQuote, TimeGrid, TimeUnit, Volatility, YieldTermStructure,
};
use rustingale_examples::{General, Percent};

use BusinessDayConvention::{ModifiedFollowing, Unadjusted};
use TimeUnit::Years;

/// The swaptions calibrated to: expiry and swap length in years, and the
/// market's volatility.
const QUOTES: [(i32, i32, Volatility); 5] = [
    (1, 5, 0.1148),
    (2, 4, 0.1108),
    (3, 3, 0.1070),
    (4, 2, 0.1021),
    (5, 1, 0.1000),
];

type Engine = Box<dyn PricingEngine<Swaption, Results = SwaptionResults>>;

/// Calibrates `model` to the helpers, priced with `pricer`, and prints how
/// close it gets to the volatilities quoted.
fn calibrate<M: CalibratedModel>(
    title: &str,
    model: &Arc<RwLock<M>>,
    pricer: &Arc<dyn SwaptionPricer>,
    helpers: &mut [SwaptionHelper],
) -> Result<Vec<f64>> {
    println!("{title} calibration");
    for helper in &mut *helpers {
        helper.set_pricer(Arc::clone(pricer));
    }
    calibrate_model(
        &mut Arc::clone(model),
        helpers,
        &mut LevenbergMarquardt::default(),
        &EndCriteria::new(400, Some(100), 1.0e-8, 1.0e-8, Some(1.0e-8))?,
        None,
        &[],
        &[],
    )?;
    for (helper, (expiry, length, market)) in helpers.iter().zip(QUOTES) {
        let implied = helper.implied_volatility(helper.model_value()?, 1e-4, 1000, 0.05, 0.50)?;
        println!(
            "{expiry}x{length}: model {:7.5}, market {:7.5} ({:+7.5} %)",
            Percent(implied),
            Percent(market),
            (implied - market) * 100.0
        );
    }
    println!("calibrated to:");
    Ok(model.params().iter().copied().collect())
}

fn print_mean_reversion(parameters: &[f64]) {
    println!(
        "a = {:.5}, sigma = {:.5}\n",
        General(parameters[0]),
        General(parameters[1])
    );
}

/// The model as calibrated, for the engines that only read it.
fn calibrated<M: Clone>(model: &RwLock<M>) -> Arc<M> {
    Arc::new(
        model
            .read()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone(),
    )
}

fn main() -> Result<()> {
    let today = Date::new(15, Month::February, 2002)?;
    let calendar = Calendar::new(Target::new());
    let settlement = Date::new(19, Month::February, 2002)?;

    // flat yield term structure implying a 1x5 swap at 5%
    let curve: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement,
        0.04875825,
        DayCounter::new(Actual365Fixed::new()),
    )?);

    // Define the ATM/OTM/ITM swaps
    let index = Arc::new(Euribor6M::with_forwarding(Some(Arc::clone(&curve))).into_ibor());
    let start = calendar.advance(settlement, 1, Years, ModifiedFollowing, false)?;
    let maturity = calendar.advance(start, 5, Years, ModifiedFollowing, false)?;
    let schedule = |tenor, convention| {
        Schedule::new(
            start,
            maturity,
            tenor,
            calendar.clone(),
            convention,
            convention,
            DateGenerationRule::Forward,
            false,
            None,
            None,
        )
    };
    let fixed_schedule = schedule(Period::new(1, Years), Unadjusted)?;
    let floating_schedule = schedule(Period::new(6, TimeUnit::Months), ModifiedFollowing)?;
    let swap_at = |fixed_rate: Rate| {
        VanillaSwap::new(VanillaSwapTerms {
            swap_type: SwapType::Payer,
            nominal: 1000.0,
            fixed_schedule: fixed_schedule.clone(),
            fixed_rate,
            fixed_day_count: DayCounter::new(Thirty360::new(Thirty360Convention::European)),
            floating_schedule: floating_schedule.clone(),
            ibor_index: Arc::clone(&index),
            spread: 0.0,
            floating_day_count: index.day_counter().clone(),
            payment_convention: None,
            use_indexed_coupons: None,
        })
    };
    let swap = swap_at(0.03)?;
    let results = DiscountingSwapEngine::new(Arc::clone(&curve), today).calculate(&swap)?;
    let atm_rate = swap.fair_rate(&results)?;

    // the swaptions to be used in model calibration
    let mut helpers = Vec::new();
    for (expiry, length, volatility) in QUOTES {
        helpers.push(SwaptionHelper::new(
            Period::new(expiry, Years),
            Period::new(length, Years),
            Arc::new(SimpleQuote::new(volatility)),
            Arc::clone(&index),
            index.tenor(),
            index.day_counter().clone(),
            index.day_counter().clone(),
            Arc::clone(&curve),
            CalibrationErrorType::RelativePriceError,
            None,
            1.0,
            VolatilityType::ShiftedLognormal,
            0.0,
            today,
        )?);
    }

    // times that have to be included in the time grid
    let mut times = Vec::new();
    for helper in &helpers {
        helper.add_times_to(&mut times);
    }
    let grid = TimeGrid::from_mandatory_times_with_steps(times, 30)?;

    // the models
    let g2 = Arc::new(RwLock::new(G2::with_defaults(Arc::clone(&curve))?));
    let hull_white = Arc::new(RwLock::new(HullWhite::with_defaults(Arc::clone(&curve))?));
    let hull_white_2 = Arc::new(RwLock::new(HullWhite::with_defaults(Arc::clone(&curve))?));
    let black_karasinski = Arc::new(RwLock::new(BlackKarasinski::with_defaults(Arc::clone(
        &curve,
    ))?));

    // model calibrations
    println!();
    let pricer: Arc<dyn SwaptionPricer> = Arc::new(G2SwaptionPricer::new(Arc::clone(&g2), 6.0, 16));
    let p = calibrate("G2 (analytic formulae)", &g2, &pricer, &mut helpers)?;
    println!("a     = {:.5}, sigma = {:.5}", General(p[0]), General(p[1]));
    println!("b     = {:.5}, eta   = {:.5}", General(p[2]), General(p[3]));
    println!("rho   = {:.5}\n", General(p[4]));

    let pricer: Arc<dyn SwaptionPricer> =
        Arc::new(JamshidianSwaptionPricer::new(Arc::clone(&hull_white)));
    let title = "Hull-White (analytic formulae)";
    print_mean_reversion(&calibrate(title, &hull_white, &pricer, &mut helpers)?);

    let on_grid = |model| {
        let engine = TreeSwaptionEngine::with_term_structure(model, 30, Arc::clone(&curve), today);
        Arc::new(engine.with_time_grid(grid.clone())) as Arc<dyn SwaptionPricer>
    };
    let pricer = on_grid(Arc::new(Arc::clone(&hull_white_2)));
    let title = "Hull-White (numerical)";
    print_mean_reversion(&calibrate(title, &hull_white_2, &pricer, &mut helpers)?);

    let pricer = on_grid(Arc::new(Arc::clone(&black_karasinski)));
    let title = "Black-Karasinski (numerical)";
    print_mean_reversion(&calibrate(title, &black_karasinski, &pricer, &mut helpers)?);

    // Bermudan swaption pricing
    let exercise_dates = swap
        .fixed_leg()
        .iter()
        .filter_map(|cash_flow| cash_flow.as_coupon())
        .map(Coupon::accrual_start_date)
        .collect();
    let exercise = Exercise::bermudan(exercise_dates, false)?;

    let g2 = calibrated(&g2);
    let hull_white = calibrated(&hull_white);
    let hull_white_2 = calibrated(&hull_white_2);
    let black_karasinski = calibrated(&black_karasinski);
    for (moneyness, fixed_rate, g2_steps) in [
        ("ATM", atm_rate, 50),
        ("OTM", atm_rate * 1.2, 300),
        ("ITM", atm_rate * 0.8, 50),
    ] {
        println!(
            "Payer bermudan swaption struck at {:.5} ({moneyness})",
            Percent(fixed_rate)
        );
        let swaption = Swaption::physical(swap_at(fixed_rate)?, exercise.clone());
        let engines: [(&str, Engine); 7] = [
            (
                "G2 (tree):",
                Box::new(TreeSwaptionEngine::new(Arc::clone(&g2), g2_steps, today)),
            ),
            (
                "G2 (fdm) :",
                Box::new(FdG2SwaptionEngine::new(Arc::clone(&g2), today)),
            ),
            (
                "HW (tree):",
                Box::new(TreeSwaptionEngine::new(Arc::clone(&hull_white), 50, today)),
            ),
            (
                "HW (fdm) :",
                Box::new(FdHullWhiteSwaptionEngine::new(
                    Arc::clone(&hull_white),
                    today,
                )),
            ),
            (
                "HW (num, tree):",
                Box::new(TreeSwaptionEngine::new(
                    Arc::clone(&hull_white_2),
                    50,
                    today,
                )),
            ),
            (
                "HW (num, fdm) :",
                Box::new(FdHullWhiteSwaptionEngine::new(
                    Arc::clone(&hull_white_2),
                    today,
                )),
            ),
            (
                "BK:",
                Box::new(TreeSwaptionEngine::new(
                    Arc::clone(&black_karasinski),
                    50,
                    today,
                )),
            ),
        ];
        for (name, engine) in engines {
            let value = engine.calculate(&swaption)?.value;
            println!("{name:<16} {:.5}", General(value));
        }
    }
    Ok(())
}
