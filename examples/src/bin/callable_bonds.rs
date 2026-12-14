//! Prices a callable fixed-rate bond under the Hull-White model
//! (QuantLib's `CallableBonds` example).

use std::sync::Arc;

use rustingale::experimental::{CallableBond, TreeCallableBondEngine};
use rustingale::instruments::{
    BondPrice, BondPriceType, Callability, CallabilityType, FixedRateBond, FixedRateBondTerms,
    PricingEngine,
};
use rustingale::models::HullWhite;
use rustingale::time::calendars::{NullCalendar, UnitedStates, UnitedStatesMarket};
use rustingale::time::daycounters::{ActualActual, ActualActualConvention};
use rustingale::{
    BusinessDayConvention, Calendar, Compounding, Date, DateGenerationRule, DayCounter,
    FlatForward, Frequency, Month, Period, QL_EPSILON, Result, Schedule, TimeUnit,
    YieldTermStructure,
};

fn main() -> Result<()> {
    let today = Date::new(16, Month::October, 2007)?;

    println!();
    println!("Pricing a callable fixed rate bond using");
    println!("Hull White model w/ reversion parameter = 0.03");
    println!("BAC4.65 09/15/12  ISIN: US06060WBJ36");
    println!("roughly five year tenor, quarterly coupon and call dates");
    println!("reference date is : {today}\n");

    // Bloomberg OAS1: "N" model (Hull White), varying the volatility.
    //
    // The curve entered into Bloomberg OAS1 is a flat curve at constant
    // yield = 5.5%, semiannual compounding. Assume here OAS1 curve uses an
    // ACT/ACT day counter, as documented in PFC1 as a "default".
    let day_counter = DayCounter::new(ActualActual::new(ActualActualConvention::Bond));
    let term_structure: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::new(
        today,
        0.055,
        day_counter.clone(),
        Compounding::Compounded,
        Frequency::Semiannual,
    )?);

    // the call schedule
    let null_calendar = Calendar::new(NullCalendar::new());
    let mut call_schedule = Vec::new();
    let mut call_date = Date::new(15, Month::September, 2006)?;
    for _ in 0..24 {
        call_schedule.push(Callability::new(
            BondPrice::clean(100.0),
            CallabilityType::Call,
            call_date,
        ));
        call_date = null_calendar.advance(
            call_date,
            3,
            TimeUnit::Months,
            BusinessDayConvention::Following,
            false,
        )?;
    }

    // The callable bond. The 30/360 day counter Bloomberg uses for it cannot
    // reproduce the US Bond/ISMA (constant) cashflows used in PFC1, therefore
    // ActAct(Bond). PFC1 shows no indication dates are being adjusted for
    // weekends/holidays for vanilla bonds.
    let dated = Date::new(16, Month::September, 2004)?;
    let frequency = Frequency::Quarterly;
    let schedule = Schedule::new(
        dated,
        Date::new(15, Month::September, 2012)?,
        Period::from_frequency(frequency)?,
        Calendar::new(UnitedStates::new(UnitedStatesMarket::GovernmentBond)),
        BusinessDayConvention::Unadjusted,
        BusinessDayConvention::Unadjusted,
        DateGenerationRule::Backward,
        false,
        None,
        None,
    )?;
    let settlement_days = 3; // Bloomberg OAS1 settle is Oct 19, 2007
    let bond = FixedRateBond::new(FixedRateBondTerms {
        payment_convention: BusinessDayConvention::Unadjusted,
        issue_date: Some(dated),
        ..FixedRateBondTerms::new(
            settlement_days,
            100.0,
            schedule,
            vec![0.0465],
            day_counter.clone(),
        )
    })?;
    let callable = CallableBond::fixed_rate(&bond, call_schedule)?;

    // price and yield for varying volatility
    let grid_intervals = 40;
    let reversion = 0.03;
    for (sigma, bloomberg) in [
        (QL_EPSILON, "96.50 / 5.47"),
        (0.01, "95.68 / 5.66"),
        (0.03, "92.34 / 6.49"),
        (0.06, "87.16 / 7.83"),
        (0.12, "77.31 / 10.65"),
    ] {
        let model = Arc::new(HullWhite::new(
            Arc::clone(&term_structure),
            reversion,
            sigma,
        )?);
        let results =
            TreeCallableBondEngine::new(model, grid_intervals, today).calculate(&callable)?;
        let price = callable.bond().clean_price(&results, today)?;
        let bond_yield = callable.bond().yield_rate(
            &results,
            &day_counter,
            Compounding::Compounded,
            frequency,
            BondPriceType::Clean,
            today,
        )?;
        println!("sigma/vol (%) = {:.2}", 100.0 * sigma);
        println!(
            "QuantLib price/yld (%)  {price:.2} / {:.2}",
            100.0 * bond_yield
        );
        println!("Bloomberg price/yld (%) {bloomberg}\n");
    }
    Ok(())
}
