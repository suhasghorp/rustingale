//! Measures by Monte Carlo what is lost by hedging an option at discrete
//! times instead of continuously (QuantLib's `DiscreteHedging` example,
//! after Derman and Kamal, "When You Cannot Hedge Continuously").
//!
//! Each simulated path is one outcome: the option is sold, the Black-Scholes
//! hedge is adjusted a fixed number of times over its life, and what is left
//! at expiry is the replication error. As in QuantLib the paths differ from
//! one run to the next; pass a seed (`42`) to repeat a run.

use std::f64::consts::PI;
use std::sync::Arc;

use rustingale::core::{Payoff, PlainVanillaPayoff};
use rustingale::engines::BlackCalculator;
use rustingale::math::randomnumbers::PseudoRandom;
use rustingale::methods::montecarlo::{MonteCarloModel, Path, PathGenerator, PathPricer};
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BlackConstantVol, Calendar, Date, DayCounter, FlatForward, OptionType, QlError, Rate, Real,
    Result, SimpleQuote, Size, Time, Volatility,
};
use rustingale_examples::General;

/// The option sold and the market it is hedged in (no dividends).
#[derive(Debug, Clone, Copy)]
struct Hedge {
    option_type: OptionType,
    strike: Real,
    maturity: Time,
    volatility: Volatility,
    rate: Rate,
}

impl Hedge {
    /// Black-Scholes at `stock` with `time_left` to expiry.
    fn black(&self, stock: Real, time_left: Time) -> Result<BlackCalculator> {
        let discount = (-self.rate * time_left).exp();
        BlackCalculator::new(
            self.option_type,
            self.strike,
            stock / discount,
            self.volatility * time_left.sqrt(),
            discount,
        )
    }

    /// Derman and Kamal's approximation of the standard deviation of the
    /// replication error after `trades` trades.
    fn derman_kamal(&self, vega: Real, trades: u32) -> Real {
        (PI / 4.0 / f64::from(trades)).sqrt() * vega * self.volatility
    }
}

/// The profit and loss of one path: the hedge is adjusted at each of its
/// steps but the last, where the option expires.
impl PathPricer<Path> for Hedge {
    fn price(&self, path: &Path) -> Result<Real> {
        let [first, hedged @ .., last] = path.values().as_slice() else {
            return Err(QlError::InvalidArgument("the path cannot be empty".into()));
        };
        let dt = path.time(1);
        let growth = (self.rate * dt).exp();

        // sell the option, cash in its premium and buy delta shares
        let black = self.black(*first, self.maturity)?;
        let mut shares = black.delta(*first)?;
        let mut money = black.value() - shares * first;

        let mut t = 0.0;
        for &stock in hedged {
            t += dt;
            money *= growth;
            let delta = self.black(stock, self.maturity - t)?.delta(stock)?;
            money -= (delta - shares) * stock;
            shares = delta;
        }

        // pay the option off and unwind the hedge
        let payoff = PlainVanillaPayoff::new(self.option_type, self.strike).value(*last);
        Ok(money * growth - payoff + shares * last)
    }
}

/// Simulates `samples` hedges with `trades` trades each and prints the
/// distribution of their profit and loss.
fn replication_error(
    hedge: Hedge,
    underlying: Real,
    vega: Real,
    trades: u32,
    samples: Size,
    seed: u64,
) -> Result<()> {
    let today = Date::todays_date();
    let day_counter = DayCounter::new(Actual365Fixed::new());

    // the stock evolves lognormally with a constant volatility
    let process = BlackScholesMertonProcess::new(
        Arc::new(SimpleQuote::new(underlying)),
        Arc::new(FlatForward::continuous(today, 0.0, day_counter.clone())?),
        Arc::new(FlatForward::continuous(
            today,
            hedge.rate,
            day_counter.clone(),
        )?),
        Arc::new(BlackConstantVol::new(
            today,
            Calendar::new(Target::new()),
            hedge.volatility,
            day_counter,
        )),
    );
    let steps = trades as Size;
    let paths = PathGenerator::with_uniform_grid(
        Arc::new(process),
        hedge.maturity,
        steps,
        PseudoRandom::make_sequence_generator(steps, seed)?,
        false,
    )?;
    let mut simulation = MonteCarloModel::new(paths, hedge, false);
    simulation.add_samples(samples)?;

    let profit_and_loss = simulation.sample_accumulator();
    println!(
        "{samples:>8} | {trades:>8} | {:>8.3} | {:>8.2} | {:>12.2} | {:>8.2} | {:>8.2}",
        profit_and_loss.mean()?,
        profit_and_loss.standard_deviation()?,
        hedge.derman_kamal(vega, trades),
        profit_and_loss.skewness()?,
        profit_and_loss.kurtosis()?,
    );
    Ok(())
}

fn main() -> Result<()> {
    let seed = match std::env::args().nth(1) {
        Some(seed) => seed
            .parse()
            .map_err(|_| QlError::InvalidArgument(format!("{seed} is not a seed")))?,
        None => 0, // a different seed each time
    };
    let underlying = 100.0;
    let hedge = Hedge {
        option_type: OptionType::Call,
        strike: 100.0,
        maturity: 1.0 / 12.0, // 1 month
        volatility: 0.20,
        rate: 0.05,
    };

    let black = hedge.black(underlying, hedge.maturity)?;
    println!("\nOption value: {}\n", General(black.value()));
    let vega = black.vega(hedge.maturity)?;

    println!(
        "{:>8} | {:>8} | {:>8} | {:>8} | {:>12} | {:>8} | {:>8}",
        "", "", "P&L", "P&L", "Derman&Kamal", "P&L", "P&L"
    );
    println!(
        "{:>8} | {:>8} | {:>8} | {:>8} | {:>12} | {:>8} | {:>8}",
        "samples", "trades", "mean", "std.dev.", "formula", "skewness", "kurtosis"
    );
    println!("{}", "-".repeat(78));

    for trades in [21, 84] {
        replication_error(hedge, underlying, vega, trades, 50_000, seed)?;
    }
    Ok(())
}
