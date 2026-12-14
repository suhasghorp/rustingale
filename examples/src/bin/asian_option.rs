//! Prices Asian options with discrete and continuous averaging
//! (QuantLib's `AsianOption` example).

use std::sync::Arc;

use rustingale::engines::{
    AnalyticContinuousGeometricAveragePriceAsianEngine,
    AnalyticDiscreteGeometricAveragePriceAsianEngine, ContinuousArithmeticAsianLevyEngine,
    FdBlackScholesAsianEngine, McAccuracy, McDiscreteArithmeticAPEngine,
    McDiscreteGeometricAPEngine, TurnbullWakemanAsianEngine,
};
use rustingale::instruments::{
    AverageType, ContinuousAveragingAsianOption, DiscreteAveragingAsianOption, PricingEngine,
};
use rustingale::math::randomnumbers::PseudoRandom;
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BlackConstantVol, BusinessDayConvention, Calendar, Date, DayCounter, Exercise, FlatForward,
    Month, OptionType, Result, SimpleQuote, TimeUnit,
};
use rustingale_examples::Percent;

const SAMPLES: McAccuracy = McAccuracy::Samples(10_000);
const SEED: u64 = 42;

fn section(title: &str) {
    println!("\n{title}\n{}", "=".repeat(title.len()));
}

fn line(method: &str, npv: f64) {
    println!("{method:<40}{npv:<16.6}");
}

fn main() -> Result<()> {
    let calendar = Calendar::new(Target::new());
    let settlement_date = Date::new(17, Month::November, 2025)?;

    // our options
    let option_type = OptionType::Put;
    let underlying = 100.0;
    let strike = 100.0;
    let dividend_yield = 0.03;
    let risk_free_rate = 0.06;
    let volatility = 0.20;
    let maturity = Date::new(17, Month::November, 2026)?;
    let day_counter = DayCounter::new(Actual365Fixed::new());

    println!("\nAsian Option Pricing Example\n=============================\n");
    println!("Option type = {option_type}");
    println!("Maturity = {maturity}");
    println!("Underlying price = {underlying}");
    println!("Strike = {strike}");
    println!("Risk-free interest rate = {}", Percent(risk_free_rate));
    println!("Dividend yield = {}", Percent(dividend_yield));
    println!("Volatility = {}\n", Percent(volatility));

    // monthly fixings for discrete averaging
    let mut fixing_dates = Vec::new();
    let mut date = settlement_date;
    while date <= maturity {
        fixing_dates.push(date);
        date = calendar.advance(
            date,
            1,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?;
    }
    println!("Number of fixings: {}\n", fixing_dates.len());

    let process = Arc::new(
        BlackScholesMertonProcess::new(
            Arc::new(SimpleQuote::new(underlying)),
            Arc::new(FlatForward::continuous(
                settlement_date,
                dividend_yield,
                day_counter.clone(),
            )?),
            Arc::new(FlatForward::continuous(
                settlement_date,
                risk_free_rate,
                day_counter.clone(),
            )?),
            Arc::new(BlackConstantVol::new(
                settlement_date,
                calendar,
                volatility,
                day_counter,
            )),
        )
        .into_inner(),
    );

    let payoff = rustingale::core::PlainVanillaPayoff::new(option_type, strike);
    let exercise = Exercise::european(maturity);
    let discrete_arithmetic = DiscreteAveragingAsianOption::new(
        AverageType::Arithmetic,
        fixing_dates.clone(),
        payoff,
        exercise.clone(),
    );
    let discrete_geometric = DiscreteAveragingAsianOption::new(
        AverageType::Geometric,
        fixing_dates,
        payoff,
        exercise.clone(),
    );
    let continuous_arithmetic = ContinuousAveragingAsianOption::seasoned(
        AverageType::Arithmetic,
        settlement_date,
        payoff,
        exercise.clone(),
    );
    let continuous_geometric =
        ContinuousAveragingAsianOption::new(AverageType::Geometric, payoff, exercise);

    section("DISCRETE AVERAGING - GEOMETRIC AVERAGE");
    let discrete_geometric_npv =
        AnalyticDiscreteGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
            .calculate(&discrete_geometric)?
            .npv();
    line("Analytic (Discrete Geometric)", discrete_geometric_npv);
    line(
        "Monte Carlo (Discrete Geometric)",
        McDiscreteGeometricAPEngine::<PseudoRandom>::new(Arc::clone(&process), SAMPLES)?
            .with_seed(SEED)
            .calculate(&discrete_geometric)?
            .npv(),
    );

    section("DISCRETE AVERAGING - ARITHMETIC AVERAGE");
    let monte_carlo =
        McDiscreteArithmeticAPEngine::<PseudoRandom>::new(Arc::clone(&process), SAMPLES)?
            .with_seed(SEED);
    line(
        "Monte Carlo (Discrete Arithmetic)",
        monte_carlo.calculate(&discrete_arithmetic)?.npv(),
    );
    let control_variate_npv = monte_carlo
        .with_control_variate(true)
        .calculate(&discrete_arithmetic)?
        .npv();
    line("MC with Control Variate", control_variate_npv);
    let turnbull_wakeman_npv = TurnbullWakemanAsianEngine::new(Arc::clone(&process))
        .calculate(&discrete_arithmetic)?
        .npv();
    line("Turnbull-Wakeman Approximation", turnbull_wakeman_npv);
    line(
        "Finite Differences (PDE)",
        FdBlackScholesAsianEngine::new(Arc::clone(&process))
            .with_t_grid(100)
            .with_x_grid(100)
            .with_a_grid(50)
            .calculate(&discrete_arithmetic)?
            .npv(),
    );

    section("CONTINUOUS AVERAGING - GEOMETRIC AVERAGE");
    let continuous_geometric_npv =
        AnalyticContinuousGeometricAveragePriceAsianEngine::new(Arc::clone(&process))
            .calculate(&continuous_geometric)?
            .npv();
    line("Analytic (Continuous Geometric)", continuous_geometric_npv);

    section("CONTINUOUS AVERAGING - ARITHMETIC AVERAGE");
    // the option is fresh: there is no average yet
    let levy_npv = ContinuousArithmeticAsianLevyEngine::new(process)
        .with_current_average(Arc::new(SimpleQuote::new(0.0)))
        .calculate(&continuous_arithmetic)?
        .npv();
    line("Continuous Arithmetic Levy Engine", levy_npv);

    section("SUMMARY COMPARISON");
    println!("\n{:<24}{:<36}NPV", "Averaging Type", "Method");
    println!("{}", "-".repeat(80));
    for (averaging, method, npv) in [
        ("Discrete Geometric", "Analytic", discrete_geometric_npv),
        (
            "Discrete Arithmetic",
            "Monte Carlo (Control Variate)",
            control_variate_npv,
        ),
        (
            "Discrete Arithmetic",
            "Turnbull-Wakeman",
            turnbull_wakeman_npv,
        ),
        ("Continuous Geometric", "Analytic", continuous_geometric_npv),
        ("Continuous Arithmetic", "Levy Engine", levy_npv),
    ] {
        println!("{averaging:<24}{method:<36}{npv:.6}");
    }
    println!();
    Ok(())
}
