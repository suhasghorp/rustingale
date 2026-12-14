//! Prices a repurchase agreement as a forward on a fixed-rate bond
//! (QuantLib's `Repo` example).

use std::sync::Arc;

use rustingale::engines::DiscountingBondEngine;
use rustingale::instruments::{
    BondForward, BondPrice, FixedRateBond, FixedRateBondTerms, PricingEngine, YieldSolverOptions,
};
use rustingale::time::calendars::NullCalendar;
use rustingale::time::daycounters::{Actual360, Thirty360, Thirty360Convention};
use rustingale::{
    BusinessDayConvention, Calendar, Compounding, Date, DateGenerationRule, DayCounter,
    FlatForward, Frequency, Month, Period, Position, Result, Schedule, YieldTermStructure,
};
use rustingale_examples::General;

fn main() -> Result<()> {
    let settlement = Date::new(14, Month::February, 2000)?;
    let delivery = Date::new(15, Month::August, 2000)?;
    let repo_day_counter = DayCounter::new(Actual360::new());
    let repo_compounding = Compounding::Simple;
    let repo_frequency = Frequency::Annual;

    // Assume a ten year bond: this is irrelevant. It is unknown what
    // calendar and settlement days fincad is using; this may affect the
    // accrued calculation.
    let issue = Date::new(15, Month::September, 1995)?;
    let calendar = Calendar::new(NullCalendar::new());
    let convention = BusinessDayConvention::Unadjusted;
    let bond_frequency = Frequency::Semiannual;
    let bond_day_counter = DayCounter::new(Thirty360::new(Thirty360Convention::BondBasis));
    let schedule = Schedule::new(
        issue,
        Date::new(15, Month::September, 2005)?,
        Period::from_frequency(bond_frequency)?,
        calendar.clone(),
        convention,
        convention,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;
    let fixed_rate_bond = FixedRateBond::new(FixedRateBondTerms {
        payment_convention: convention,
        issue_date: Some(issue),
        ..FixedRateBondTerms::new(0, 100.0, schedule, vec![0.08], bond_day_counter.clone())
    })?;
    let bond = fixed_rate_bond.bond();

    // the bond's curve is flat at the yield of its market price
    let bond_yield = bond.yield_from_price(
        BondPrice::clean(89.97693786),
        &bond_day_counter,
        Compounding::Compounded,
        bond_frequency,
        bond.settlement_date(settlement)?,
        settlement,
        YieldSolverOptions {
            accuracy: 1.0e-8,
            ..YieldSolverOptions::default()
        },
    )?;
    let bond_curve = Arc::new(FlatForward::new(
        settlement,
        bond_yield,
        bond_day_counter,
        Compounding::Compounded,
        bond_frequency,
    )?);
    let bond_results = DiscountingBondEngine::new(bond_curve, settlement).calculate(bond)?;

    let repo_curve: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::new(
        settlement,
        0.05,
        repo_day_counter.clone(),
        repo_compounding,
        repo_frequency,
    )?);
    let strike = 91.5745;
    let forward = BondForward::new(
        settlement,
        delivery,
        Position::Long,
        strike,
        0,
        repo_day_counter.clone(),
        calendar,
        convention,
        bond.clone(),
        Arc::clone(&repo_curve),
        Arc::clone(&repo_curve),
    )?;
    let results = forward.calculate(&bond_results, settlement)?;

    let dirty_price = bond.dirty_price(&bond_results, settlement)?;
    let implied_yield = forward.implied_yield(
        dirty_price,
        strike,
        settlement,
        repo_compounding,
        &repo_day_counter,
        settlement,
    )?;
    let market_rate = repo_curve.zero_rate(
        delivery,
        &repo_day_counter,
        repo_compounding,
        repo_frequency,
        false,
    )?;

    println!();
    for (label, value) in [
        (
            "Underlying bond clean price: ",
            bond.clean_price(&bond_results, settlement)?,
        ),
        ("Underlying bond dirty price: ", dirty_price),
        (
            "Underlying bond accrued at settlement: ",
            bond.accrued_amount(Some(settlement), settlement)?,
        ),
        (
            "Underlying bond accrued at delivery:   ",
            bond.accrued_amount(Some(delivery), settlement)?,
        ),
        ("Underlying bond spot income: ", results.spot_income),
        (
            "Underlying bond fwd income:  ",
            results.spot_income / repo_curve.discount(delivery, false)?,
        ),
        ("Repo strike: ", strike),
        ("Repo NPV:    ", results.value),
        (
            "Repo clean forward price: ",
            forward.clean_forward_price(&results, settlement)?,
        ),
        ("Repo dirty forward price: ", results.forward_value),
    ] {
        println!("{label}{}", General(value));
    }
    println!("Repo implied yield: {implied_yield}");
    println!("Market repo rate:   {market_rate}\n");

    println!("Compare with example given at ");
    println!("http://www.fincad.com/support/developerFunc/mathref/BFWD.htm");
    println!("Clean forward price = 88.2408\n");
    println!("In that example, it is unknown what bond calendar they are");
    println!("using, as well as settlement Days. For that reason, I have");
    println!("made the simplest possible assumptions here: NullCalendar");
    println!("and 0 settlement days.");
    Ok(())
}
