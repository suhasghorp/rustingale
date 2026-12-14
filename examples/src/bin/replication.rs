//! Replicates a down-and-out put with a static portfolio of European
//! options (QuantLib's `Replication` example, after Joshi's "The Concepts
//! and Practice of Mathematical Finance").

use std::sync::Arc;

use rustingale::core::{CashOrNothingPayoff, PlainVanillaPayoff};
use rustingale::engines::{AnalyticBarrierEngine, AnalyticEuropeanEngine};
use rustingale::instruments::{
    BarrierOption, BarrierType, CompositeInstrument, EnginePriced, Priced, PricingEngine,
    VanillaOption,
};
use rustingale::models::processes::{BlackScholesProcess, GeneralizedBlackScholesProcess};
use rustingale::time::calendars::NullCalendar;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BlackConstantVol, Calendar, Date, DayCounter, Exercise, FlatForward, Month, OptionType, Period,
    Real, Result, SimpleQuote, TimeUnit,
};

const BARRIER: Real = 70.0;
const STRIKE: Real = 100.0;

/// The Black-Scholes market at `date` with the stock at `underlying`.
fn market(date: Date, underlying: Real) -> Result<Arc<GeneralizedBlackScholesProcess>> {
    let day_counter = DayCounter::new(Actual365Fixed::new());
    let process = BlackScholesProcess::new(
        Arc::new(SimpleQuote::new(underlying)),
        Arc::new(FlatForward::continuous(date, 0.04, day_counter.clone())?),
        Arc::new(BlackConstantVol::new(
            date,
            Calendar::new(NullCalendar::new()),
            0.20,
            day_counter,
        )),
    )?;
    Ok(Arc::new(process.into_inner()))
}

/// European options and how many of each are held (negative if sold).
#[derive(Debug, Clone)]
struct Portfolio {
    holdings: Vec<(VanillaOption, Real)>,
}

impl Portfolio {
    /// The portfolio paying what the barrier option pays at `maturity`: as
    /// shown in Joshi, a put struck at K, minus a digital put struck at B of
    /// notional K-B, minus a put struck at B.
    fn with_final_payoff(maturity: Date) -> Self {
        let put = |strike| PlainVanillaPayoff::new(OptionType::Put, strike);
        let digital = CashOrNothingPayoff::new(OptionType::Put, BARRIER, 1.0);
        Self {
            holdings: vec![
                (VanillaOption::european(put(STRIKE), maturity), 1.0),
                (
                    VanillaOption::european(digital, maturity),
                    -(STRIKE - BARRIER),
                ),
                (VanillaOption::european(put(BARRIER), maturity), -1.0),
            ],
        }
    }

    /// Adds puts struck at the barrier so that the portfolio is worth
    /// nothing at the barrier `step`, 2 `step`s... before the last of
    /// `count` steps from `today`.
    fn killed_at_barrier(mut self, today: Date, count: i32, step: Period) -> Result<Self> {
        let date = |i: i32| today.checked_add_period(Period::new(i * step.length(), step.units()));
        for i in (1..=count).rev() {
            let put = VanillaOption::european(
                PlainVanillaPayoff::new(OptionType::Put, BARRIER),
                date(i)?,
            );
            // evaluate the current portfolio and the latest put at the
            // barrier one step earlier...
            let process = market(date(i - 1)?, BARRIER)?;
            let put_value = AnalyticEuropeanEngine::new(Arc::clone(&process))
                .calculate(&put)?
                .npv();
            // ...and sell as many puts as cancel the portfolio's value
            let notional = self.npv(&process)? / put_value;
            self.holdings.push((put, -notional));
        }
        Ok(self)
    }

    fn npv(&self, process: &Arc<GeneralizedBlackScholesProcess>) -> Result<Real> {
        self.holdings
            .iter()
            .fold(CompositeInstrument::new(), |composite, (option, amount)| {
                let engine = AnalyticEuropeanEngine::new(Arc::clone(process));
                composite.add(Arc::new(EnginePriced::new(option.clone(), engine)), *amount)
            })
            .npv()
    }
}

fn main() -> Result<()> {
    let today = Date::new(29, Month::May, 2006)?;
    let maturity = today.checked_add_period(Period::new(1, TimeUnit::Years))?;

    // the option to replicate
    let reference = BarrierOption::new(
        BarrierType::DownOut,
        BARRIER,
        0.0,
        PlainVanillaPayoff::new(OptionType::Put, STRIKE),
        Exercise::european(maturity),
    );

    // the portfolios match it on more and more dates
    let final_payoff = Portfolio::with_final_payoff(maturity);
    let portfolios = [
        (12, Period::new(1, TimeUnit::Months)),
        (26, Period::new(2, TimeUnit::Weeks)),
        (52, Period::new(1, TimeUnit::Weeks)),
    ]
    .into_iter()
    .map(|(count, step)| {
        let portfolio = final_payoff.clone().killed_at_barrier(today, count, step)?;
        Ok((count, portfolio))
    })
    .collect::<Result<Vec<_>>>()?;

    // Does the replication hold when the market moves?
    let double_rule = "=".repeat(75);
    println!("\n");
    for (title, underlying) in [
        ("Initial market conditions", 100.0),
        ("Modified market conditions: out of the money", 110.0),
        ("Modified market conditions: in the money", 90.0),
    ] {
        println!("{double_rule}\n{title}\n{double_rule}");
        println!("{:<45}{:<15}{:<15}", "Option", "NPV", "Error");
        println!("{}", "-".repeat(75));

        let process = market(today, underlying)?;
        let reference_value = AnalyticBarrierEngine::new(Arc::clone(&process))
            .calculate(&reference)?
            .npv();
        println!(
            "{:<45}{reference_value:<15.6}{:<15}",
            "Original barrier option", "N/A"
        );
        for (count, portfolio) in &portfolios {
            let value = portfolio.npv(&process)?;
            println!(
                "{:<45}{value:<15.6}{:<15.6}",
                format!("Replicating portfolio ({count} dates)"),
                value - reference_value
            );
        }
    }

    // Finally, a word of warning for those (shame on them) who run the
    // example but do not read the code.
    println!("{double_rule}\n");
    println!("The replication seems to be less robust when volatility and ");
    println!("risk-free rate are changed. Feel free to experiment with ");
    println!("the example and contribute a patch if you spot any errors.");
    Ok(())
}
