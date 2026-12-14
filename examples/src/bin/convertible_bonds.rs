//! Prices a convertible bond with calls, a put and dividends on binomial
//! trees (QuantLib's `ConvertibleBonds` example).
//!
//! As in QuantLib the bond starts today; pass a date (`2026-12-14`) to price
//! it as of another day.

use std::sync::Arc;

use rustingale::cashflows::{Dividend, FixedDividend};
use rustingale::engines::{BinomialConvertibleEngine, BinomialTreeType};
use rustingale::instruments::{
    BondPrice, Callability, CallabilityType, ConvertibleBond, ConvertibleBondTerms, PricingEngine,
};
use rustingale::models::processes::BlackScholesMertonProcess;
use rustingale::time::calendars::Target;
use rustingale::time::daycounters::{Actual365Fixed, Thirty360, Thirty360Convention};
use rustingale::{
    BlackConstantVol, BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter,
    Exercise, FlatForward, Frequency, OptionType, Period, Result, Schedule, SimpleQuote, TimeUnit,
};
use rustingale_examples::{General, Percent};

fn main() -> Result<()> {
    let option_type = OptionType::Put;
    let underlying = 36.0;
    let spread_rate = 0.005;
    let dividend_yield = 0.02;
    let risk_free_rate = 0.06;
    let volatility = 0.20;

    let settlement_days = 3;
    let length = 5;
    let redemption = 100.0;
    let conversion_ratio = redemption / underlying; // at the money

    // set up dates/schedules
    let calendar = Calendar::new(Target::new());
    let today = match std::env::args().nth(1) {
        Some(date) => Date::parse_iso(&date)?,
        None => Date::todays_date(),
    };
    let following = BusinessDayConvention::Following;
    let today = calendar.adjust(today, following);
    let settlement_date =
        calendar.advance(today, settlement_days, TimeUnit::Days, following, false)?;
    let exercise_date =
        calendar.advance(settlement_date, length, TimeUnit::Years, following, false)?;
    let issue_date = calendar.advance(exercise_date, -length, TimeUnit::Years, following, false)?;
    let schedule = Schedule::new(
        issue_date,
        exercise_date,
        Period::from_frequency(Frequency::Annual)?,
        calendar.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;

    // calls after years 2 and 4, a put after year 3
    let callability = vec![
        Callability::soft(BondPrice::clean(101.5), schedule.date(2)?, 1.20),
        Callability::soft(BondPrice::clean(100.85), schedule.date(4)?, 1.20),
        Callability::new(
            BondPrice::clean(105.0),
            CallabilityType::Put,
            schedule.date(3)?,
        ),
    ];

    // assume dividends are paid every 6 months
    let six_months = Period::new(6, TimeUnit::Months);
    let mut dividends: Vec<Arc<dyn Dividend>> = Vec::new();
    let mut date = today.checked_add_period(six_months)?;
    while date < exercise_date {
        dividends.push(Arc::new(FixedDividend::new(1.0, date)));
        date = date.checked_add_period(six_months)?;
    }

    let day_counter = DayCounter::new(Actual365Fixed::new());
    let maturity = day_counter.year_fraction(settlement_date, exercise_date);

    println!("\noption type = {option_type}");
    println!("Time to maturity = {}", General(maturity));
    println!("Underlying price = {underlying}");
    println!("Risk-free interest rate = {}", Percent(risk_free_rate));
    println!("Dividend yield = {}", Percent(dividend_yield));
    println!("Volatility = {}\n\n", Percent(volatility));

    let double_rule = "=".repeat(63);
    println!("{double_rule}\nTsiveriotis-Fernandes method\n{double_rule}");
    println!("{:<35}{:<14}{:<14}", "Tree type", "European", "American");
    println!("{}", "-".repeat(63));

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

    let bond = |exercise| {
        ConvertibleBond::fixed_coupon(
            ConvertibleBondTerms {
                redemption,
                ..ConvertibleBondTerms::new(
                    exercise,
                    conversion_ratio,
                    callability.clone(),
                    issue_date,
                    settlement_days.unsigned_abs(),
                    schedule.clone(),
                )
            },
            &[0.05],
            DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis)),
            None,
        )
    };
    let european = bond(Exercise::european(exercise_date))?;
    let american = bond(Exercise::american(settlement_date, exercise_date, false)?)?;

    let credit_spread = Arc::new(SimpleQuote::new(spread_rate));
    for (name, tree) in [
        ("Jarrow-Rudd", BinomialTreeType::JarrowRudd),
        ("Cox-Ross-Rubinstein", BinomialTreeType::CoxRossRubinstein),
        ("Additive equiprobabilities", BinomialTreeType::AdditiveEqp),
        ("Trigeorgis", BinomialTreeType::Trigeorgis),
        ("Tian", BinomialTreeType::Tian),
        ("Leisen-Reimer", BinomialTreeType::LeisenReimer),
        ("Joshi", BinomialTreeType::Joshi4),
    ] {
        let engine = BinomialConvertibleEngine::new(
            Arc::clone(&process),
            tree,
            801,
            credit_spread.clone(),
            today,
        )?
        .with_dividends(dividends.clone());
        println!(
            "{name:<35}{:<14.6}{:<14.6}",
            engine.calculate(&european)?.value,
            engine.calculate(&american)?.value
        );
    }
    println!("{double_rule}");
    Ok(())
}
