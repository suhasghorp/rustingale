#![allow(clippy::print_stdout, reason = "CLI example outputs Historical Simulation VaR benchmark")]

//! Reproduces the ORE Historical Simulation VaR blog benchmark
//! (<https://obrienjoey.github.io/post/ore_var/>) in pure Rustingale
//! with zero global evaluation date.
//!
//! Run with:
//! `cargo run --release -p rustingale-ore --example ore_historical_var`

use rustingale_cashflows::{IborLeg, Leg};
use rustingale_core::{QlError, Real, Result};
use rustingale_indexes::{Euribor, FixingHistory, Index, USDLibor};
use rustingale_math::interpolations::{Extrapolator, LogLinear};
use rustingale_ore::market_risk::{
    HistoricalScenarioGenerator, HistoricalScenarioLoader, HistoricalSimulationVarCalculator,
    MarketScenario, ReturnConfiguration, RiskClass, RiskFactorKey, RiskFactorKeyType,
    parse_ore_date,
};
use rustingale_ore::simulation::{DynamicYieldTermStructure, parse_period};
use rustingale_termstructures::{InterpolatedDiscountCurve, YieldTermStructure};
use rustingale_time::calendars::{
    JointCalendar, JointCalendarRule, NullCalendar, Target, UnitedKingdom, UnitedKingdomMarket,
    UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Month, Period, Schedule,
    TimeUnit,
};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

const PILLAR_TENORS: [&str; 12] = [
    "2W", "1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "10Y", "15Y", "20Y", "30Y",
];

fn build_discount_curve(
    val_date: Date,
    scen: &MarketScenario,
    key_type: RiskFactorKeyType,
    name: &str,
    tenors: &[Period],
) -> Result<Arc<dyn YieldTermStructure>> {
    let null_cal = Calendar::new(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut dates = Vec::with_capacity(tenors.len() + 1);
    let mut dfs = Vec::with_capacity(tenors.len() + 1);
    dates.push(val_date);
    dfs.push(1.0);
    for (idx, period) in tenors.iter().enumerate() {
        let d = null_cal.advance(
            val_date,
            period.length(),
            period.units(),
            BusinessDayConvention::Unadjusted,
            false,
        )?;
        dates.push(d);
        dfs.push(scen.get(&RiskFactorKey::new(key_type, name, idx))?);
    }
    let mut curve =
        InterpolatedDiscountCurve::with_interpolator(dates, dfs, dc, null_cal, &LogLinear)?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

fn eval_leg(
    leg: &Leg,
    exch_date: Date,
    exch_amount: Real,
    val_date: Date,
    disc_curve: &dyn YieldTermStructure,
    include_cf: bool,
    t0: Date,
) -> Result<Real> {
    let mut npv = 0.0;
    for cf in leg {
        let d = cf.date();
        if d > val_date {
            npv += cf.amount(val_date)? * disc_curve.discount(d, true)?;
        } else if include_cf && d > t0 && d <= val_date {
            npv += cf.amount(val_date)?;
        }
    }
    if exch_date > val_date {
        npv += exch_amount * disc_curve.discount(exch_date, true)?;
    } else if include_cf && exch_date > t0 && exch_date <= val_date {
        npv += exch_amount;
    }
    Ok(npv)
}

#[expect(clippy::too_many_lines, reason = "end-to-end ORE HistSimVar blog benchmark example")]
fn main() -> Result<()> {
    let t_start = Instant::now();
    let csv_path = Path::new(
        "/home/suhasghorp/cpp_projects/ore/Examples/MarketRisk/Input/HistSimVar/scenarios.csv",
    );
    if !csv_path.exists() {
        return Err(QlError::InvalidArgument(format!(
            "ORE scenarios CSV not found at {}",
            csv_path.display()
        )));
    }

    let loader = HistoricalScenarioLoader::from_ore_csv_file(csv_path)?;
    let asof = parse_ore_date("2019-12-30")?;
    let mut base_scen = loader.get(asof)?.clone();
    base_scen.insert(
        RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0),
        1.0 / 1.1199,
    );

    let us_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let scen_gen = HistoricalScenarioGenerator::new(
        loader,
        base_scen.clone(),
        ReturnConfiguration::default(),
        us_cal,
        10,
        true,
        Some(parse_ore_date("2017-01-17")?),
        Some(asof),
    )?;

    let tenors: Vec<Period> = PILLAR_TENORS
        .iter()
        .map(|s| parse_period(s))
        .collect::<Result<Vec<_>>>()?;

    let t0_e6m = build_discount_curve(asof, &base_scen, RiskFactorKeyType::IndexCurve, "EUR-EURIBOR-6M", &tenors)?;
    let t0_u3m = build_discount_curve(asof, &base_scen, RiskFactorKeyType::IndexCurve, "USD-LIBOR-3M", &tenors)?;
    let dyn_eur6m = Arc::new(DynamicYieldTermStructure::new(t0_e6m, true));
    let dyn_usd3m = Arc::new(DynamicYieldTermStructure::new(t0_u3m, true));

    let target_cal = Calendar::new(Target::new());
    let uk_cal = Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement));
    let us_spot_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let joint_cal = Calendar::new(JointCalendar::new(
        vec![target_cal.clone(), us_spot_cal],
        JointCalendarRule::JoinHolidays,
    ));

    let start_d = Date::new(5, Month::September, 2012)?;
    let end_d = Date::new(5, Month::September, 2025)?;
    let eur_sched = Schedule::new(
        start_d,
        end_d,
        Period::new(6, TimeUnit::Months),
        target_cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )?;
    let usd_sched = Schedule::new(
        start_d,
        end_d,
        Period::new(3, TimeUnit::Months),
        uk_cal,
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )?;

    let eur_fh = FixingHistory::new();
    let usd_fh = FixingHistory::new();
    let eur6m = Euribor::with_forwarding(
        Period::new(6, TimeUnit::Months),
        Some(Arc::clone(&dyn_eur6m) as Arc<dyn YieldTermStructure>),
    )?
    .into_ibor()
    .with_fixing_history(eur_fh.clone());
    let usd3m = USDLibor::with_forwarding(
        Period::new(3, TimeUnit::Months),
        Some(Arc::clone(&dyn_usd3m) as Arc<dyn YieldTermStructure>),
    )?
    .into_ibor()
    .with_fixing_history(usd_fh.clone());

    eur_fh.add_fixing(
        &eur6m.name(),
        Date::new(5, Month::September, 2019)?,
        -0.00431,
        |_| true,
        true,
    )?;
    usd_fh.add_fixing(
        &usd3m.name(),
        Date::new(5, Month::December, 2019)?,
        0.01885,
        |_| true,
        true,
    )?;

    let dc_a360 = DayCounter::new(Actual360::new());
    let eur_leg = IborLeg::new(eur_sched, Arc::new(eur6m))
        .with_notionals(vec![30_000_000.0])
        .with_payment_day_counter(dc_a360.clone())
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(0)
        .build()?;
    let usd_leg = IborLeg::new(usd_sched, Arc::new(usd3m))
        .with_notionals(vec![33_900_000.0])
        .with_payment_day_counter(dc_a360)
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(0)
        .build()?;

    let exch_date = target_cal.adjust(end_d, BusinessDayConvention::ModifiedFollowing);
    let fxfwd_date = Date::new(1, Month::March, 2029)?;

    let price = |scen: &MarketScenario, include_cf: bool| -> Result<(Real, Real, Real)> {
        let vd = scen.date;
        let c_eur = build_discount_curve(vd, scen, RiskFactorKeyType::DiscountCurve, "EUR", &tenors)?;
        let c_usd = build_discount_curve(vd, scen, RiskFactorKeyType::DiscountCurve, "USD", &tenors)?;
        let c_e6m = build_discount_curve(vd, scen, RiskFactorKeyType::IndexCurve, "EUR-EURIBOR-6M", &tenors)?;
        let c_u3m = build_discount_curve(vd, scen, RiskFactorKeyType::IndexCurve, "USD-LIBOR-3M", &tenors)?;
        dyn_eur6m.update(c_e6m)?;
        dyn_usd3m.update(c_u3m)?;

        let spot_d = joint_cal.advance(vd, 2, TimeUnit::Days, BusinessDayConvention::Following, false)?;
        let fx_spot = scen.get(&RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0))?;
        let fx = fx_spot * c_eur.discount(spot_d, true)? / c_usd.discount(spot_d, true)?;

        let eur_pv = -eval_leg(&eur_leg, exch_date, 30_000_000.0, vd, c_eur.as_ref(), include_cf, asof)?;
        let usd_pv = eval_leg(&usd_leg, exch_date, 33_900_000.0, vd, c_usd.as_ref(), include_cf, asof)?;
        let swap = eur_pv + usd_pv * fx;
        let fxfwd = 1_000_000.0 * c_eur.discount(fxfwd_date, true)?
            - 1_100_000.0 * c_usd.discount(fxfwd_date, true)? * fx;
        Ok((swap, fxfwd, swap + fxfwd))
    };

    let (_, _, base_port) = price(&base_scen, false)?;
    let clean_windows = scen_gen.generate_all(false)?;
    let clean_pnls: Vec<Real> = clean_windows
        .iter()
        .map(|w| Ok(price(&w.scenario, false)?.2 - base_port))
        .collect::<Result<Vec<_>>>()?;
    let clean_calc = HistoricalSimulationVarCalculator::new(clean_pnls)?;

    let ir_pnls: Vec<Real> = scen_gen
        .generate_filtered(false, |k| k.risk_class() == RiskClass::InterestRate)?
        .iter()
        .map(|w| Ok(price(&w.scenario, false)?.2 - base_port))
        .collect::<Result<Vec<_>>>()?;
    let ir_calc = HistoricalSimulationVarCalculator::new(ir_pnls)?;

    let fx_pnls: Vec<Real> = scen_gen
        .generate_filtered(false, |k| k.risk_class() == RiskClass::Fx)?
        .iter()
        .map(|w| Ok(price(&w.scenario, false)?.2 - base_port))
        .collect::<Result<Vec<_>>>()?;
    let fx_calc = HistoricalSimulationVarCalculator::new(fx_pnls)?;

    let dirty_pnls: Vec<Real> = scen_gen
        .generate_all(true)?
        .iter()
        .map(|w| Ok(price(&w.scenario, true)?.2 - base_port))
        .collect::<Result<Vec<_>>>()?;
    let dirty_calc = HistoricalSimulationVarCalculator::new(dirty_pnls)?;

    let elapsed = t_start.elapsed().as_secs_f64();
    println!(
        "ORE HistSimVar Benchmark ({} windows, {elapsed:.3}s)",
        scen_gen.num_windows()
    );
    println!(
        "  Clean Portfolio  | 95% VaR: EUR {:>9.2} | 99% VaR: EUR {:>9.2} | 99% ES: EUR {:>9.2}",
        clean_calc.var_loss(0.95)?,
        clean_calc.var_loss(0.99)?,
        clean_calc.expected_shortfall_loss(0.99)?
    );
    println!(
        "  Standalone IR    | 95% VaR: EUR {:>9.2} | 99% VaR: EUR {:>9.2} | 99% ES: EUR {:>9.2}",
        ir_calc.var_loss(0.95)?,
        ir_calc.var_loss(0.99)?,
        ir_calc.expected_shortfall_loss(0.99)?
    );
    println!(
        "  Standalone FX    | 95% VaR: EUR {:>9.2} | 99% VaR: EUR {:>9.2} | 99% ES: EUR {:>9.2}",
        fx_calc.var_loss(0.95)?,
        fx_calc.var_loss(0.99)?,
        fx_calc.expected_shortfall_loss(0.99)?
    );
    println!(
        "  Dirty Portfolio  | 95% VaR: EUR {:>9.2} | 99% VaR: EUR {:>9.2} | 99% ES: EUR {:>9.2}",
        dirty_calc.var_loss(0.95)?,
        dirty_calc.var_loss(0.99)?,
        dirty_calc.expected_shortfall_loss(0.99)?
    );
    Ok(())
}
