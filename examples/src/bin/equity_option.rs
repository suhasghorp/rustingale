//! Prices European, Bermudan and American options with a range of methods
//! (QuantLib's `EquityOption` example).

use std::sync::{Arc, RwLock};

use rustingale::engines::{
    AnalyticBlackVasicekEngine, AnalyticEuropeanEngine, AnalyticHestonEngine,
    BaroneAdesiWhaleyApproximationEngine, BatesEngine, BinomialTreeType, BinomialVanillaEngine,
    BjerksundStenslandApproximationEngine, FdBlackScholesVanillaEngine, IntegralEngine, McAccuracy,
    McAmericanEngine, McEuropeanEngine, McTimeSteps, QdFpAmericanEngine, QdFpIterationScheme,
};
use rustingale::instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale::math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale::models::equity::{AnalyticBatesPricer, BatesModel, HestonModel};
use rustingale::models::processes::{BatesProcess, BlackScholesMertonProcess, HestonProcess};
use rustingale::models::shortrate::Vasicek;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BlackConstantVol, Calendar, Date, DayCounter, Exercise, FlatForward, Month, OptionType, Period,
    Quote, Real, Result, SimpleQuote, TimeUnit, YieldTermStructure,
};
use rustingale_examples::Percent;

const TIME_STEPS: usize = 801;
const SEED: u64 = 42;
const TOLERANCE: McAccuracy = McAccuracy::Tolerance {
    tolerance: 0.02,
    max_samples: None,
};

type Engine = dyn PricingEngine<VanillaOption, Results = OptionResults>;

/// The contract, by its ways of exercise.
struct Options {
    european: VanillaOption,
    bermudan: VanillaOption,
    american: VanillaOption,
}

impl Options {
    fn print_european(&self, method: &str, engine: &Engine) -> Result<()> {
        let npv = engine.calculate(&self.european)?.value;
        println!("{method:<35}{npv:<14.6}{:<14}N/A", "N/A");
        Ok(())
    }

    fn print_american(&self, method: &str, engine: &Engine) -> Result<()> {
        let npv = engine.calculate(&self.american)?.value;
        println!("{method:<35}{:<14}{:<14}{npv:.6}", "N/A", "N/A");
        Ok(())
    }

    fn print_all(&self, method: &str, engine: &Engine) -> Result<()> {
        print!("{method:<35}");
        for option in [&self.european, &self.bermudan, &self.american] {
            print!("{:<14.6}", engine.calculate(option)?.value);
        }
        println!();
        Ok(())
    }
}

fn main() -> Result<()> {
    let settlement_date = Date::new(17, Month::May, 1998)?;

    // our options
    let option_type = OptionType::Put;
    let underlying = 36.0;
    let strike = 40.0;
    let dividend_yield = 0.0;
    let risk_free_rate = 0.06;
    let volatility: Real = 0.20;
    let maturity = Date::new(17, Month::May, 1999)?;
    let day_counter = DayCounter::new(Actual365Fixed::new());

    println!("\nOption type = {option_type}");
    println!("Maturity = {maturity}");
    println!("Underlying price = {underlying}");
    println!("Strike = {strike}");
    println!("Risk-free interest rate = {}", Percent(risk_free_rate));
    println!("Dividend yield = {}", Percent(dividend_yield));
    println!("Volatility = {}\n\n", Percent(volatility));
    println!(
        "{:<35}{:<14}{:<14}American",
        "Method", "European", "Bermudan"
    );

    let payoff = rustingale::core::PlainVanillaPayoff::new(option_type, strike);
    let exercise_dates = (1..=4)
        .map(|i| settlement_date + Period::new(3 * i, TimeUnit::Months))
        .collect();
    let options = Options {
        european: VanillaOption::new(payoff, Exercise::european(maturity)),
        bermudan: VanillaOption::new(payoff, Exercise::bermudan(exercise_dates, false)?),
        american: VanillaOption::new(
            payoff,
            Exercise::american(settlement_date, maturity, false)?,
        ),
    };

    // the yield, dividend and volatility curves
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(underlying));
    let risk_free: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement_date,
        risk_free_rate,
        day_counter.clone(),
    )?);
    let dividends: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(
        settlement_date,
        dividend_yield,
        day_counter.clone(),
    )?);
    let process = Arc::new(
        BlackScholesMertonProcess::new(
            Arc::clone(&spot),
            Arc::clone(&dividends),
            Arc::clone(&risk_free),
            Arc::new(BlackConstantVol::new(
                settlement_date,
                Calendar::new(Target::new()),
                volatility,
                day_counter,
            )),
        )
        .into_inner(),
    );

    // closed formulas
    options.print_european(
        "Black-Scholes",
        &AnalyticEuropeanEngine::new(Arc::clone(&process)),
    )?;
    let vasicek = Arc::new(Vasicek::new(risk_free_rate, 0.3, 0.3, 0.15, 0.0)?);
    options.print_european(
        "Black Vasicek Model",
        &AnalyticBlackVasicekEngine::new(Arc::clone(&process), vasicek, 0.5),
    )?;
    let variance = volatility * volatility;
    let heston = HestonModel::new(Arc::new(HestonProcess::new(
        Arc::clone(&risk_free),
        Arc::clone(&dividends),
        Arc::clone(&spot),
        variance,
        1.0,
        variance,
        0.001,
        0.0,
    )))?;
    options.print_european(
        "Heston semi-analytic",
        &AnalyticHestonEngine::new(Arc::new(RwLock::new(heston))),
    )?;
    let bates = BatesModel::new(Arc::new(BatesProcess::new(
        risk_free, dividends, spot, variance, 1.0, variance, 0.001, 0.0, 1e-14, 1e-14, 1e-14,
    )))?;
    options.print_european(
        "Bates semi-analytic",
        &BatesEngine::new(AnalyticBatesPricer::new(Arc::new(RwLock::new(bates)), 144)),
    )?;

    // approximations for American options
    options.print_american(
        "Barone-Adesi/Whaley",
        &BaroneAdesiWhaleyApproximationEngine::new(Arc::clone(&process)),
    )?;
    options.print_american(
        "Bjerksund/Stensland",
        &BjerksundStenslandApproximationEngine::new(Arc::clone(&process)),
    )?;
    for (method, scheme) in [
        ("QD+ fixed-point (fast)", QdFpIterationScheme::fast()?),
        (
            "QD+ fixed-point (accurate)",
            QdFpIterationScheme::accurate()?,
        ),
        (
            "QD+ fixed-point (high precision)",
            QdFpIterationScheme::high_precision()?,
        ),
    ] {
        let engine = QdFpAmericanEngine::new(Arc::clone(&process))?.with_scheme(scheme);
        options.print_american(method, &engine)?;
    }

    options.print_european("Integral", &IntegralEngine::new(Arc::clone(&process)))?;

    options.print_all(
        "Finite differences",
        &FdBlackScholesVanillaEngine::new(Arc::clone(&process))
            .with_t_grid(TIME_STEPS)
            .with_x_grid(TIME_STEPS - 1),
    )?;

    for (method, tree) in [
        ("Binomial Jarrow-Rudd", BinomialTreeType::JarrowRudd),
        (
            "Binomial Cox-Ross-Rubinstein",
            BinomialTreeType::CoxRossRubinstein,
        ),
        ("Additive equiprobabilities", BinomialTreeType::AdditiveEqp),
        ("Binomial Trigeorgis", BinomialTreeType::Trigeorgis),
        ("Binomial Tian", BinomialTreeType::Tian),
        ("Binomial Leisen-Reimer", BinomialTreeType::LeisenReimer),
        ("Binomial Joshi", BinomialTreeType::Joshi4),
    ] {
        let engine = BinomialVanillaEngine::new(Arc::clone(&process), tree, TIME_STEPS)?;
        options.print_all(method, &engine)?;
    }

    // Monte Carlo
    let crude = McEuropeanEngine::<PseudoRandom>::new(
        Arc::clone(&process),
        McTimeSteps::Total(1),
        TOLERANCE,
    )?
    .with_seed(SEED);
    options.print_european("MC (crude)", &crude)?;
    let sobol = McEuropeanEngine::<LowDiscrepancy>::new(
        Arc::clone(&process),
        McTimeSteps::Total(1),
        McAccuracy::Samples(32_768),
    )?;
    options.print_european("QMC (Sobol)", &sobol)?;
    let longstaff_schwartz =
        McAmericanEngine::<PseudoRandom>::new(process, McTimeSteps::Total(100), TOLERANCE)?
            .with_antithetic_variate(true)
            .with_calibration_samples(4096)
            .with_seed(SEED);
    options.print_american("MC (Longstaff Schwartz)", &longstaff_schwartz)
}
