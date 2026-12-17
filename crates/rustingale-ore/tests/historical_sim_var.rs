#![allow(clippy::unwrap_used, reason = "integration tests unwrap fallible setup")]

//! Historical Simulation VaR (`HistSimVar`) tests ported from ORE:
//! - Unit/integration tests for `ReturnConfiguration`, `HistoricalScenarioGenerator`,
//!   and `HistoricalSimulationVarCalculator`.
//! - Exact reconciliation against ORE's `Examples/MarketRisk/Input/HistSimVar` (715 windows,
//!   `XCCY_Swap_EUR_USD` + `FXFWD_EURUSD_10Y`, Clean & Dirty P&L, standalone IR & FX breakdown).

use rustingale_cashflows::{IborLeg, Leg};
use rustingale_core::{Real, Result};
use rustingale_indexes::{Euribor, FixingHistory, Index, USDLibor};
use rustingale_math::interpolations::{Extrapolator, LogLinear};
use rustingale_ore::market_risk::{
    HistoricalPnlMode, HistoricalScenarioGenerator, HistoricalScenarioLoader,
    HistoricalSimulationVarCalculator, MarketScenario, ReturnConfiguration, ReturnSpec, ReturnType,
    RiskClass, RiskFactorKey, RiskFactorKeyType, parse_ore_date,
};
use rustingale_ore::simulation::parse_period;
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

const PILLAR_TENORS: [&str; 12] = [
    "2W", "1M", "3M", "6M", "1Y", "2Y", "3Y", "5Y", "10Y", "15Y", "20Y", "30Y",
];

#[test]
fn test_return_configuration_and_windowing() {
    let d1 = Date::new(2, Month::January, 2024).unwrap();
    let d2 = Date::new(3, Month::January, 2024).unwrap();
    let d3 = Date::new(4, Month::January, 2024).unwrap();
    let d4 = Date::new(5, Month::January, 2024).unwrap();

    let cfg = ReturnConfiguration::default();
    let k_df = RiskFactorKey::new(RiskFactorKeyType::DiscountCurve, "USD", 0);
    let k_fx = RiskFactorKey::new(RiskFactorKeyType::FxSpot, "EURUSD", 0);
    let k_sp = RiskFactorKey::new(RiskFactorKeyType::SecuritySpread, "BOND", 0);

    let r_df = cfg.return_value(&k_df, 0.98, 0.97).unwrap();
    assert!((cfg.apply_return(&k_df, 0.99, r_df).unwrap() - 0.99 * (0.97 / 0.98)).abs() < 1e-12);

    let r_fx = cfg.return_value(&k_fx, 1.10, 1.15).unwrap();
    assert!((cfg.apply_return(&k_fx, 1.08, r_fx).unwrap() - 1.08 * (1.15 / 1.10)).abs() < 1e-12);

    let r_sp = cfg.return_value(&k_sp, 0.012, 0.015).unwrap();
    assert!((cfg.apply_return(&k_sp, 0.020, r_sp).unwrap() - 0.023).abs() < 1e-12);

    let mut cfg_disp = ReturnConfiguration::empty();
    cfg_disp.set_rule(
        RiskFactorKeyType::FxSpot,
        "JPY",
        ReturnSpec::with_displacement(ReturnType::Log, 1.0),
    );
    let k_jpy = RiskFactorKey::new(RiskFactorKeyType::FxSpot, "JPY", 0);
    let r_j = cfg_disp.return_value(&k_jpy, 100.0, 105.0).unwrap();
    assert!((r_j - (106.0_f64 / 101.0).ln()).abs() < 1e-12);

    // Non-overlapping vs overlapping 1-business-day windows across 4 business days
    let mk_sc = |d: Date, df: Real, fx: Real| {
        let mut s = MarketScenario::new(d, d.to_string());
        s.insert(k_df.clone(), df);
        s.insert(k_fx.clone(), fx);
        s
    };
    let loader = HistoricalScenarioLoader::from_scenarios(vec![
        mk_sc(d1, 0.99, 1.10),
        mk_sc(d2, 0.989, 1.11),
        mk_sc(d3, 0.988, 1.09),
        mk_sc(d4, 0.987, 1.12),
    ])
    .unwrap();
    let base = mk_sc(d4, 0.987, 1.12);
    let cal = Calendar::new(NullCalendar::new());

    let gen_ov = HistoricalScenarioGenerator::new(
        loader.clone(),
        base.clone(),
        ReturnConfiguration::default(),
        cal.clone(),
        1,
        true,
        None,
        None,
    )
    .unwrap();
    assert_eq!(gen_ov.num_windows(), 3);

    let gen_step2 = HistoricalScenarioGenerator::new(
        loader,
        base,
        ReturnConfiguration::default(),
        cal,
        2,
        false,
        None,
        None,
    )
    .unwrap();
    assert_eq!(gen_step2.num_windows(), 1);
    assert_eq!(gen_step2.windows()[0], (d1, d3));
}

#[test]
fn test_var_calculator_quantiles_and_expected_shortfall() {
    let mut pnls = Vec::with_capacity(100);
    for i in 1..=100 {
        pnls.push(-Real::from(101 - i) * 1000.0);
    }
    // pnls sorted = [-100_000, -99_000, ..., -1_000]
    let calc = HistoricalSimulationVarCalculator::new(pnls).unwrap();
    assert!((calc.var_loss(0.99).unwrap() - 100_000.0).abs() < 1e-9);
    assert!((calc.var_loss(0.95).unwrap() - 96_000.0).abs() < 1e-9);
    // Tail <= -100_000 has {-100_000} -> ES = 100_000
    assert!((calc.expected_shortfall_loss(0.99).unwrap() - 100_000.0).abs() < 1e-9);

    let summary = calc.summary(&[0.01, 0.05, 0.95, 0.99]).unwrap();
    assert_eq!(summary.worst_window_idx, 0);
    assert!((summary.worst_pnl - (-100_000.0)).abs() < 1e-9);
    assert!((summary.best_pnl - (-1_000.0)).abs() < 1e-9);
}

#[derive(Clone)]
struct HistSimBook {
    eur_leg: Leg,
    eur_exch_date: Date,
    eur_exch_amount: Real,
    usd_leg: Leg,
    usd_exch_date: Date,
    usd_exch_amount: Real,
    fxfwd_value_date: Date,
    fxfwd_buy_eur: Real,
    fxfwd_sell_usd: Real,
    joint_spot_cal: Calendar,
}

fn build_discount_curve_from_scenario(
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
        let df = scen.get(&RiskFactorKey::new(key_type, name, idx))?;
        dates.push(d);
        dfs.push(df);
    }
    let mut curve = InterpolatedDiscountCurve::with_interpolator(dates, dfs, dc, null_cal, &LogLinear)?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

fn leg_npv_in_ccy(
    leg: &Leg,
    exch_date: Date,
    exch_amount: Real,
    val_date: Date,
    disc_curve: &dyn YieldTermStructure,
    include_period_cf: bool,
    t0_date: Date,
) -> Result<Real> {
    let mut npv = 0.0;
    for cf in leg {
        let d = cf.date();
        if d > val_date {
            let amt = cf.amount(val_date)?;
            let df = disc_curve.discount(d, true)?;
            npv += amt * df;
        } else if include_period_cf && d > t0_date && d <= val_date {
            let amt = cf.amount(val_date)?;
            npv += amt;
        }
    }
    if exch_date > val_date {
        npv += exch_amount * disc_curve.discount(exch_date, true)?;
    } else if include_period_cf && exch_date > t0_date && exch_date <= val_date {
        npv += exch_amount;
    }
    Ok(npv)
}

fn build_ore_histsim_book(
    eur_fixings: &FixingHistory,
    usd_fixings: &FixingHistory,
    eur_fwd_curve: Arc<dyn YieldTermStructure>,
    usd_fwd_curve: Arc<dyn YieldTermStructure>,
) -> HistSimBook {
    let target_cal = Calendar::new(Target::new());
    let uk_cal = Calendar::new(UnitedKingdom::new(UnitedKingdomMarket::Settlement));
    let us_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));
    let joint_spot_cal = Calendar::new(JointCalendar::new(vec![target_cal.clone(), us_cal], JointCalendarRule::JoinHolidays));

    let eur_start = Date::new(5, Month::September, 2012).unwrap();
    let end_date = Date::new(5, Month::September, 2025).unwrap();
    let eur_sched = Schedule::new(
        eur_start,
        end_date,
        Period::new(6, TimeUnit::Months),
        target_cal.clone(),
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();
    let usd_sched = Schedule::new(
        eur_start,
        end_date,
        Period::new(3, TimeUnit::Months),
        uk_cal,
        BusinessDayConvention::ModifiedFollowing,
        BusinessDayConvention::ModifiedFollowing,
        DateGenerationRule::Forward,
        false,
        None,
        None,
    )
    .unwrap();

    let mut eur6m = Euribor::with_forwarding(Period::new(6, TimeUnit::Months), Some(eur_fwd_curve))
        .unwrap()
        .into_ibor()
        .with_fixing_history(eur_fixings.clone());
    let mut usd3m = USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), Some(usd_fwd_curve))
        .unwrap()
        .into_ibor()
        .with_fixing_history(usd_fixings.clone());

    let _ = eur_fixings.add_fixing(
        &eur6m.name(),
        Date::new(5, Month::September, 2019).unwrap(),
        -0.00431,
        |_| true,
        true,
    );
    let _ = usd_fixings.add_fixing(
        &usd3m.name(),
        Date::new(5, Month::December, 2019).unwrap(),
        0.01885,
        |_| true,
        true,
    );
    let _ = (&mut eur6m, &mut usd3m);

    let dc_a360 = DayCounter::new(Actual360::new());
    let eur_leg_raw = IborLeg::new(eur_sched, Arc::new(eur6m))
        .with_notionals(vec![30_000_000.0])
        .with_payment_day_counter(dc_a360.clone())
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(0)
        .build()
        .unwrap();
    let usd_leg_raw = IborLeg::new(usd_sched, Arc::new(usd3m))
        .with_notionals(vec![33_900_000.0])
        .with_payment_day_counter(dc_a360)
        .with_payment_adjustment(BusinessDayConvention::ModifiedFollowing)
        .with_fixing_days(0)
        .build()
        .unwrap();

    HistSimBook {
        eur_leg: eur_leg_raw,
        eur_exch_date: target_cal.adjust(end_date, BusinessDayConvention::ModifiedFollowing),
        eur_exch_amount: 30_000_000.0,
        usd_leg: usd_leg_raw,
        usd_exch_date: target_cal.adjust(end_date, BusinessDayConvention::ModifiedFollowing),
        usd_exch_amount: 33_900_000.0,
        fxfwd_value_date: Date::new(1, Month::March, 2029).unwrap(),
        fxfwd_buy_eur: 1_000_000.0,
        fxfwd_sell_usd: 1_100_000.0,
        joint_spot_cal,
    }
}

#[test]
#[expect(clippy::too_many_lines, reason = "end-to-end 715-window ORE HistSimVar benchmark verification")]
fn test_ore_histsimvar_xccy_and_fxfwd() {
    let csv_path = Path::new("/home/suhasghorp/cpp_projects/ore/Examples/MarketRisk/Input/HistSimVar/scenarios.csv");
    if !csv_path.exists() {
        return;
    }

    let loader = HistoricalScenarioLoader::from_ore_csv_file(csv_path).unwrap();
    let asof = parse_ore_date("2019-12-30").unwrap();
    let mut base_scen = loader.get(asof).unwrap().clone();
    // market.txt quotes FX/RATE/EUR/USD = 1.1199 (1/1.1199 = 0.89293687 vs 4-dec scenarios.csv 0.8928)
    base_scen.insert(
        RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0),
        1.0 / 1.1199,
    );
    let period_start = parse_ore_date("2017-01-17").unwrap();
    let period_end = asof;
    let us_cal = Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement));

    let scen_gen = HistoricalScenarioGenerator::new(
        loader,
        base_scen.clone(),
        ReturnConfiguration::default(),
        us_cal,
        10,
        true,
        Some(period_start),
        Some(period_end),
    )
    .unwrap();
    assert_eq!(scen_gen.num_windows(), 715, "expected 715 rolling 10D windows");

    let tenors: Vec<Period> = PILLAR_TENORS
        .iter()
        .map(|s| parse_period(s).unwrap())
        .collect();

    let t0_eur = build_discount_curve_from_scenario(asof, &base_scen, RiskFactorKeyType::DiscountCurve, "EUR", &tenors).unwrap();
    let t0_usd = build_discount_curve_from_scenario(asof, &base_scen, RiskFactorKeyType::DiscountCurve, "USD", &tenors).unwrap();
    let t0_eur6m = build_discount_curve_from_scenario(asof, &base_scen, RiskFactorKeyType::IndexCurve, "EUR-EURIBOR-6M", &tenors).unwrap();
    let t0_usd3m = build_discount_curve_from_scenario(asof, &base_scen, RiskFactorKeyType::IndexCurve, "USD-LIBOR-3M", &tenors).unwrap();

    let dyn_eur6m = Arc::new(rustingale_ore::simulation::DynamicYieldTermStructure::new(t0_eur6m, true));
    let dyn_usd3m = Arc::new(rustingale_ore::simulation::DynamicYieldTermStructure::new(t0_usd3m, true));
    let eur_fixings = FixingHistory::new();
    let usd_fixings = FixingHistory::new();
    let book = build_ore_histsim_book(
        &eur_fixings,
        &usd_fixings,
        Arc::clone(&dyn_eur6m) as Arc<dyn YieldTermStructure>,
        Arc::clone(&dyn_usd3m) as Arc<dyn YieldTermStructure>,
    );

    let price_scenario = |scen: &MarketScenario, include_cf: bool| -> Result<(Real, Real, Real)> {
        let val_date = scen.date;
        let c_eur = build_discount_curve_from_scenario(val_date, scen, RiskFactorKeyType::DiscountCurve, "EUR", &tenors)?;
        let c_usd = build_discount_curve_from_scenario(val_date, scen, RiskFactorKeyType::DiscountCurve, "USD", &tenors)?;
        let c_e6m = build_discount_curve_from_scenario(val_date, scen, RiskFactorKeyType::IndexCurve, "EUR-EURIBOR-6M", &tenors)?;
        let c_u3m = build_discount_curve_from_scenario(val_date, scen, RiskFactorKeyType::IndexCurve, "USD-LIBOR-3M", &tenors)?;
        dyn_eur6m.update(c_e6m)?;
        dyn_usd3m.update(c_u3m)?;

        let spot_date = book.joint_spot_cal.advance(val_date, 2, TimeUnit::Days, BusinessDayConvention::Following, false)?;
        let fx_spot = scen.get(&RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0))?;
        let fx_conv = fx_spot * c_eur.discount(spot_date, true)? / c_usd.discount(spot_date, true)?;

        // Payer EUR leg => negate leg PV; Receiver USD leg => +1 * fx_conv
        let eur_pv = -leg_npv_in_ccy(&book.eur_leg, book.eur_exch_date, book.eur_exch_amount, val_date, c_eur.as_ref(), include_cf, asof)?;
        let usd_pv = leg_npv_in_ccy(&book.usd_leg, book.usd_exch_date, book.usd_exch_amount, val_date, c_usd.as_ref(), include_cf, asof)?;
        let swap_npv = eur_pv + usd_pv * fx_conv;

        let fxfwd_npv = book.fxfwd_buy_eur * c_eur.discount(book.fxfwd_value_date, true)?
            - book.fxfwd_sell_usd * c_usd.discount(book.fxfwd_value_date, true)? * fx_conv;

        Ok((swap_npv, fxfwd_npv, swap_npv + fxfwd_npv))
    };

    let (base_swap, base_fxfwd, base_port) = price_scenario(&base_scen, false).unwrap();
    let _ = (&t0_eur, &t0_usd, base_swap, base_fxfwd);

    // 1. Clean P&L full revaluation across all 715 windows
    let windows = scen_gen.generate_all(false).unwrap();
    let mut swap_pnls = Vec::with_capacity(windows.len());
    let mut fxfwd_pnls = Vec::with_capacity(windows.len());
    let mut port_pnls = Vec::with_capacity(windows.len());
    let mut worst_idx = 0;
    let mut worst_val = Real::INFINITY;
    for (idx, w) in windows.iter().enumerate() {
        let (s, f, p) = price_scenario(&w.scenario, false).unwrap();
        let ds = s - base_swap;
        let df = f - base_fxfwd;
        let dp = p - base_port;
        if dp < worst_val {
            worst_val = dp;
            worst_idx = idx;
        }
        swap_pnls.push(ds);
        fxfwd_pnls.push(df);
        port_pnls.push(dp);
    }

    let calc = HistoricalSimulationVarCalculator::new(port_pnls.clone()).unwrap();
    let q01 = calc.quantile(0.01).unwrap();
    let q05 = calc.quantile(0.05).unwrap();
    let es01 = calc.expected_shortfall(0.01).unwrap();
    assert!(
        (q01 - (-874_503.35)).abs() < 5.0,
        "Clean 99% VaR mismatch: got {q01}, expected -874503.35"
    );
    assert!(
        (q05 - (-629_899.12)).abs() < 5.0,
        "Clean 95% VaR mismatch: got {q05}, expected -629899.12"
    );
    assert!(
        (es01 - (-949_845.99)).abs() < 5.0,
        "Clean 99% ES mismatch: got {es01}, expected -949845.99"
    );
    assert_eq!(
        (windows[worst_idx].start_date, windows[worst_idx].end_date),
        (parse_ore_date("2018-01-09").unwrap(), parse_ore_date("2018-01-24").unwrap())
    );
    assert!((swap_pnls[worst_idx] - (-1_099_887.0)).abs() < 2.0);
    assert!((fxfwd_pnls[worst_idx] - 30_742.0).abs() < 2.0);

    // 2. Standalone IR & FX risk-class VaR
    let ir_windows = scen_gen
        .generate_filtered(false, |k| k.risk_class() == RiskClass::InterestRate)
        .unwrap();
    let ir_pnls: Vec<Real> = ir_windows
        .iter()
        .map(|w| price_scenario(&w.scenario, false).unwrap().2 - base_port)
        .collect();
    let ir_calc = HistoricalSimulationVarCalculator::new(ir_pnls).unwrap();
    assert!((ir_calc.quantile(0.01).unwrap() - (-63_274.85)).abs() < 5.0);

    let fx_windows = scen_gen
        .generate_filtered(false, |k| k.risk_class() == RiskClass::Fx)
        .unwrap();
    let fx_pnls: Vec<Real> = fx_windows
        .iter()
        .map(|w| price_scenario(&w.scenario, false).unwrap().2 - base_port)
        .collect();
    let fx_calc = HistoricalSimulationVarCalculator::new(fx_pnls).unwrap();
    assert!((fx_calc.quantile(0.01).unwrap() - (-884_244.10)).abs() < 5.0);

    // 3. Dirty P&L (include_theta = true, include_period_cashflows = true)
    let dirty_windows = scen_gen.generate_all(true).unwrap();
    let dirty_pnls: Vec<Real> = dirty_windows
        .iter()
        .map(|w| price_scenario(&w.scenario, true).unwrap().2 - base_port)
        .collect();
    let dirty_calc = HistoricalSimulationVarCalculator::new(dirty_pnls).unwrap();
    let dq01 = dirty_calc.quantile(0.01).unwrap();
    let dq05 = dirty_calc.quantile(0.05).unwrap();
    let des01 = dirty_calc.expected_shortfall(0.01).unwrap();
    assert!((dq01 - (-846_345.84)).abs() < 25.0, "Dirty 99% VaR: {dq01}");
    assert!((dq05 - (-601_136.40)).abs() < 25.0, "Dirty 95% VaR: {dq05}");
    assert!((des01 - (-921_659.13)).abs() < 25.0, "Dirty 99% ES: {des01}");
    let _ = HistoricalPnlMode::Clean;
}

#[test]
fn test_synthetic_histsim_csv_and_single_factor_attribution() {
    // Self-contained test that always runs in CI even without ORE sample CSVs on disk
    let csv = "\
Date,Scenario,Numeraire,DiscountCurve/EUR/0,DiscountCurve/EUR/1,FXSpot/USDEUR/0
2024-01-02,1,1,0.9990,0.9800,0.9000
2024-01-03,2,1,0.9988,0.9790,0.9050
2024-01-04,3,1,0.9985,0.9775,0.8920
2024-01-05,4,1,0.9989,0.9810,0.9100
2024-01-08,5,1,0.9984,0.9760,0.8800
";
    let loader = HistoricalScenarioLoader::from_ore_csv(csv).unwrap();
    let asof = parse_ore_date("2024-01-08").unwrap();
    let base = loader.get(asof).unwrap().clone();
    let scen_gen = HistoricalScenarioGenerator::new(
        loader,
        base.clone(),
        ReturnConfiguration::default(),
        Calendar::new(UnitedStates::new(UnitedStatesMarket::Settlement)),
        1,
        true,
        None,
        None,
    )
    .unwrap();
    assert_eq!(scen_gen.num_windows(), 4);

    let price_book = |sc: &MarketScenario| -> Real {
        let df_1y = sc.get(&RiskFactorKey::new(RiskFactorKeyType::DiscountCurve, "EUR", 1)).unwrap();
        let fx = sc.get(&RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0)).unwrap();
        1_000_000.0 * df_1y * fx - 850_000.0 * df_1y
    };
    let base_v = price_book(&base);
    let pnls: Vec<Real> = scen_gen
        .generate_all(false)
        .unwrap()
        .iter()
        .map(|w| price_book(&w.scenario) - base_v)
        .collect();
    let calc = HistoricalSimulationVarCalculator::new(pnls).unwrap();
    let sum = calc.summary(&[0.05, 0.95]).unwrap();
    assert!(sum.worst_pnl < 0.0);

    let fx_shock = scen_gen
        .generate_single_factor_shock(
            sum.worst_window_idx,
            &RiskFactorKey::new(RiskFactorKeyType::FxSpot, "USDEUR", 0),
            false,
        )
        .unwrap();
    assert!((price_book(&fx_shock) - base_v).abs() > 100.0);
}
