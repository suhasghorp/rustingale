//! Bootstraps a curve on forward rate agreements and values the same
//! agreements on it, before and after a shift of the quotes (QuantLib's
//! `FRA` example).

use std::sync::Arc;

use rustingale::engines::{FraHelperOptions, FraRateHelper};
use rustingale::instruments::ForwardRateAgreement;
use rustingale::termstructures::yields::YieldBootstrapTrait;
use rustingale::time::daycounters::{ActualActual, ActualActualConvention};
use rustingale::{
    BootstrapHelper, Date, DayCounter, Euribor3M, IborIndex, Index, InterestRateIndex, LogLinear,
    Month, PiecewiseYieldCurve, Position, Rate, Result, SimpleQuote, TimeUnit, YieldTermStructure,
};
use rustingale_examples::{General, Percent};

/// Months to the start of each FRA and its quoted rate.
const QUOTES: [(i32, Rate); 5] = [(1, 0.030), (2, 0.031), (3, 0.032), (6, 0.033), (9, 0.034)];

/// A 3-month Euribor forecast on the curve that reprices `quotes`, shifted
/// by `shift`.
fn euribor_on_fra_curve(today: Date, settlement: Date, shift: Rate) -> Result<Arc<IborIndex>> {
    let euribor = Euribor3M::new().into_ibor();
    let helpers = QUOTES
        .iter()
        .map(|&(months_to_start, rate)| {
            let helper = FraRateHelper::from_months(
                Arc::new(SimpleQuote::new(rate + shift)),
                months_to_start.unsigned_abs(),
                (months_to_start + 3).unsigned_abs(),
                euribor.fixing_days(),
                euribor.fixing_calendar().clone(),
                euribor.business_day_convention(),
                euribor.end_of_month(),
                euribor.day_counter().clone(),
                FraHelperOptions::default(),
                today,
            )?;
            Ok(Arc::new(helper) as Arc<dyn BootstrapHelper<dyn YieldTermStructure>>)
        })
        .collect::<Result<Vec<_>>>()?;

    // Any day counter would be fine: ActualActual(ISDA) ensures that 30
    // years is 30.0.
    let curve = PiecewiseYieldCurve::new(
        settlement,
        helpers,
        DayCounter::new(ActualActual::new(ActualActualConvention::ISDA)),
        LogLinear,
        YieldBootstrapTrait::Discount,
    )?;
    Ok(Arc::new(
        Euribor3M::with_forwarding(Some(Arc::new(curve))).into_ibor(),
    ))
}

fn main() -> Result<()> {
    let today = Date::new(23, Month::May, 2006)?;
    let euribor = Euribor3M::new().into_ibor();
    let calendar = euribor.fixing_calendar();
    let convention = euribor.business_day_convention();
    let settlement = euribor.value_date(today)?;
    println!("\nToday: {}, {today}", today.weekday());
    println!("Settlement date: {}, {settlement}", settlement.weekday());

    println!("\nTest FRA construction, NPV calculation, and FRA purchase\n");
    for (shift, term, expected) in [
        (0.0, "3m Term FRA, Months to Start: ", "zero"),
        (
            0.01,
            "3m Term FRA, 100 notional, Months to Start = ",
            "positive",
        ),
    ] {
        if shift > 0.0 {
            println!("\n\nNow take a 100 basis-point upward shift in FRA quotes and examine NPV\n");
        }
        let index = euribor_on_fra_curve(today, settlement, shift)?;
        for (months_to_start, strike) in QUOTES {
            let value_date = calendar.advance(
                settlement,
                months_to_start,
                TimeUnit::Months,
                convention,
                false,
            )?;
            let fra = ForwardRateAgreement::new(
                Arc::clone(&index),
                value_date,
                Position::Long,
                strike,
                100.0,
            )?;
            println!("{term}{months_to_start}");
            println!("strike FRA rate: {}", Percent(strike));
            println!("FRA 3m forward rate: {}", fra.forward_rate(today)?);
            println!("FRA market quote: {}", Percent(strike + shift));
            println!(
                "FRA amount [should be {expected}]: {}",
                General(fra.amount(today)?)
            );
            println!(
                "FRA NPV [should be {expected}]: {}\n",
                General(fra.npv(today)?)
            );
        }
    }
    Ok(())
}
