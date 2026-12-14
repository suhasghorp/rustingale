//! Integration tests for `HestonModel`, `PiecewiseTimeDependentHestonModel`,
//! `AnalyticHestonPricer`, `AnalyticPtdHestonPricer`, `CosHestonPricer`,
//! and `HestonModelHelper`.
//!
//! Ported from `reference/QuantLib/test-suite/hestonmodel.cpp`.
//! The expansions, exponential fitting and the choice of contour are in
//! `hestonmodel_fourier.rs`; the cases that need an engine are in
//! `rustingale-engines/tests/hestonmodel.rs`.

use num_complex::Complex64;
use rustingale_core::{
    OptionType, QL_EPSILON, Quote, Rate, Real, Result, SimpleQuote, Size, Time, Volatility,
};
use rustingale_math::numerical_differentiation::{NumericalDifferentiation, Scheme};
use rustingale_math::optimization::{
    BoundaryConstraint, EndCriteria, LevenbergMarquardt, PositiveConstraint,
};
use rustingale_math::randomnumbers::{LowDiscrepancy, PseudoRandom};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::calibration::{
    CalibratedModel, CalibrationErrorType, CalibrationHelper, ConstantParameter,
    PiecewiseConstantParameter, calibrate_model,
};
use rustingale_models::equity::{
    AnalyticHestonPricer, AnalyticPtdHestonPricer, ComplexLogFormula, CosHestonPricer,
    FourierIntegration, HestonModel, HestonModelHelper, HestonOptionPricer,
    PiecewiseTimeDependentHestonModel, ptd_heston_chf,
};
use rustingale_models::processes::{HestonDiscretization, HestonProcess};
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Month, Period, TimeGrid, TimeUnit,
};
use std::sync::{Arc, RwLock};

fn today_date() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat_rate(today: Date, r: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc).unwrap())
}

struct DaxMarketData {
    s0: Arc<dyn Quote>,
    risk_free_ts: Arc<dyn YieldTermStructure>,
    dividend_yield: Arc<dyn YieldTermStructure>,
    options: Vec<HestonModelHelper>,
}

fn get_dax_calibration_market_data() -> Result<DaxMarketData> {
    let settlement_date = Date::new(5, Month::July, 2002)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let calendar = Calendar::from(Target::new());

    let t = [13_i32, 41, 75, 165, 256, 345, 524, 703];
    let r = [
        0.0357, 0.0349, 0.0341, 0.0355, 0.0359, 0.0368, 0.0386, 0.0401,
    ];
    let mut dates = Vec::with_capacity(9);
    let mut rates = Vec::with_capacity(9);
    dates.push(settlement_date);
    rates.push(0.0357);
    for i in 0..8 {
        dates.push(settlement_date.checked_add_days(t[i])?);
        rates.push(r[i]);
    }
    let risk_free_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates, rates, dc.clone())?);
    let dividend_yield = flat_rate(settlement_date, 0.0, dc);

    let v: [Volatility; 13 * 8] = [
        0.6625, 0.4875, 0.4204, 0.3667, 0.3431, 0.3267, 0.3121, 0.3121, 0.6007, 0.4543, 0.3967,
        0.3511, 0.3279, 0.3154, 0.2984, 0.2921, 0.5084, 0.4221, 0.3718, 0.3327, 0.3155, 0.3027,
        0.2919, 0.2889, 0.4541, 0.3869, 0.3492, 0.3149, 0.2963, 0.2926, 0.2819, 0.2800, 0.4060,
        0.3607, 0.3330, 0.2999, 0.2887, 0.2811, 0.2751, 0.2775, 0.3726, 0.3396, 0.3108, 0.2781,
        0.2788, 0.2722, 0.2661, 0.2686, 0.3550, 0.3277, 0.3012, 0.2781, 0.2781, 0.2661, 0.2661,
        0.2681, 0.3428, 0.3209, 0.2958, 0.2740, 0.2688, 0.2627, 0.2580, 0.2620, 0.3302, 0.3062,
        0.2799, 0.2631, 0.2573, 0.2533, 0.2504, 0.2544, 0.3343, 0.2959, 0.2705, 0.2540, 0.2504,
        0.2464, 0.2448, 0.2462, 0.3460, 0.2845, 0.2624, 0.2463, 0.2425, 0.2385, 0.2373, 0.2422,
        0.3857, 0.2860, 0.2578, 0.2399, 0.2357, 0.2327, 0.2312, 0.2351, 0.3976, 0.2860, 0.2607,
        0.2356, 0.2297, 0.2268, 0.2241, 0.2320,
    ];
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(4468.17));
    let strike = [
        3400.0, 3600.0, 3800.0, 4000.0, 4200.0, 4400.0, 4500.0, 4600.0, 4800.0, 5000.0, 5200.0,
        5400.0, 5600.0,
    ];
    let mut options = Vec::with_capacity(13 * 8);
    for (s, &k) in strike.iter().enumerate() {
        for (m, &tm) in t.iter().enumerate() {
            let vol: Arc<dyn Quote> = Arc::new(SimpleQuote::new(v[s * 8 + m]));
            let maturity = Period::new((tm + 3) / 7, TimeUnit::Weeks);
            let helper = HestonModelHelper::with_spot_quote(
                maturity,
                &calendar,
                Arc::clone(&s0),
                k,
                vol,
                Arc::clone(&risk_free_ts),
                Arc::clone(&dividend_yield),
                CalibrationErrorType::ImpliedVolError,
            )?;
            options.push(helper);
        }
    }
    Ok(DaxMarketData {
        s0,
        risk_free_ts,
        dividend_yield,
        options,
    })
}

#[test]
fn test_black_calibration() -> Result<()> {
    let dc = DayCounter::new(Actual360::new());
    let cal = Calendar::from(NullCalendar::new());
    let today = today_date();

    let risk_free_ts = flat_rate(today, 0.04, dc.clone());
    let dividend_ts = flat_rate(today, 0.50, dc.clone());

    let maturities = [
        Period::new(1, TimeUnit::Months),
        Period::new(2, TimeUnit::Months),
        Period::new(3, TimeUnit::Months),
        Period::new(6, TimeUnit::Months),
        Period::new(9, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
        Period::new(2, TimeUnit::Years),
    ];

    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let volatility = 0.1;
    let vol: Arc<dyn Quote> = Arc::new(SimpleQuote::new(volatility));
    let mut options = Vec::new();
    for &p in &maturities {
        let ex_date = cal.advance_period(today, p, BusinessDayConvention::Following, false)?;
        let tau = dc.year_fraction(today, ex_date);
        let fwd_price = 1.0 * dividend_ts.discount_time(tau, false)?
            / risk_free_ts.discount_time(tau, false)?;
        for m_idx in [-1.0_f64, 0.0, 1.0] {
            let strike = fwd_price * (-m_idx * volatility * tau.sqrt()).exp();
            options.push(HestonModelHelper::with_spot_quote(
                p,
                &cal,
                Arc::clone(&s0),
                strike,
                Arc::clone(&vol),
                Arc::clone(&risk_free_ts),
                Arc::clone(&dividend_ts),
                CalibrationErrorType::RelativePriceError,
            )?);
        }
    }

    for &sigma in &[0.1_f64, 0.3, 0.5] {
        let process = Arc::new(HestonProcess::new(
            Arc::clone(&risk_free_ts),
            Arc::clone(&dividend_ts),
            Arc::clone(&s0),
            0.01,
            0.2,
            0.02,
            sigma,
            -0.75,
        ));
        let mut model = Arc::new(RwLock::new(HestonModel::new(process)?));
        let pricer: Arc<dyn HestonOptionPricer> =
            Arc::new(AnalyticHestonPricer::with_laguerre(Arc::clone(&model), 96));
        for opt in &mut options {
            opt.set_pricer(Arc::clone(&pricer));
        }

        let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
        let ec = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
        calibrate_model(&mut model, &mut options, &mut om, &ec, None, &[], &[])?;

        let tol = 3.0e-3;
        let g = model.read().unwrap();
        assert!(g.sigma() <= tol, "sigma={} > {tol}", g.sigma());
        assert!(
            (g.kappa() * (g.theta() - volatility * volatility)).abs() <= tol,
            "kappa*(theta - v^2) mismatch"
        );
        assert!(
            (g.v0() - volatility * volatility).abs() <= tol,
            "v0={} != {}",
            g.v0(),
            volatility * volatility
        );
    }
    Ok(())
}

#[test]
fn test_dax_calibration() -> Result<()> {
    let mut market = get_dax_calibration_market_data()?;
    let process = Arc::new(HestonProcess::new(
        market.risk_free_ts,
        market.dividend_yield,
        market.s0,
        0.1,
        1.0,
        0.1,
        0.5,
        -0.5,
    ));
    let mut model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let init_params = model.read().unwrap().params();

    let pricers: Vec<Arc<dyn HestonOptionPricer>> = vec![
        Arc::new(AnalyticHestonPricer::with_laguerre(Arc::clone(&model), 64)),
        Arc::new(CosHestonPricer::new(Arc::clone(&model), 12.0, 75)),
    ];

    for pricer in pricers {
        model.write().unwrap().set_params(&init_params)?;
        for opt in &mut market.options {
            opt.set_pricer(Arc::clone(&pricer));
        }
        let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
        let ec = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
        calibrate_model(
            &mut model,
            &mut market.options,
            &mut om,
            &ec,
            None,
            &[],
            &[],
        )?;

        let mut sse = 0.0;
        for opt in &mut market.options {
            let diff = opt.calibration_error()? * 100.0;
            sse += diff * diff;
        }
        let expected = 177.2;
        assert!(
            (sse - expected).abs() <= 1.0,
            "Heston DAX calibration SSE={sse}, expected={expected}"
        );
    }
    Ok(())
}

#[test]
fn test_analytic_vs_black() -> Result<()> {
    let settlement_date = today_date();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::from(NullCalendar::new());
    let exercise_date = cal.advance_period(
        settlement_date,
        Period::new(6, TimeUnit::Months),
        BusinessDayConvention::Following,
        false,
    )?;

    let risk_free_ts = flat_rate(settlement_date, 0.1, dc.clone());
    let dividend_ts = flat_rate(settlement_date, 0.04, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(32.0));

    let process = Arc::new(HestonProcess::new(
        risk_free_ts,
        dividend_ts,
        s0,
        0.05,
        5.0,
        0.05,
        1.0e-4,
        0.0,
    ));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let pricer = AnalyticHestonPricer::with_laguerre(model, 144);
    let tau = dc.year_fraction(settlement_date, exercise_date);
    let calculated = pricer.npv(OptionType::Put, 30.0, exercise_date, tau)?;

    let fwd = 32.0 * ((0.1 - 0.04) * tau).exp();
    let expected = black_formula(
        OptionType::Put,
        30.0,
        fwd,
        (0.05 * tau).sqrt(),
        (-0.1 * tau).exp(),
        0.0,
    )?;
    assert!((calculated - expected).abs() <= 2.0e-7);
    Ok(())
}

#[test]
fn test_analytic_vs_cached() -> Result<()> {
    let settlement_date = Date::new(27, Month::December, 2004)?;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise_date = Date::new(28, Month::March, 2005)?;

    let risk_free_ts = flat_rate(settlement_date, 0.0225, dc.clone());
    let dividend_ts = flat_rate(settlement_date, 0.02, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let process = Arc::new(HestonProcess::new(
        risk_free_ts,
        dividend_ts,
        s0,
        0.1,
        3.16,
        0.09,
        0.4,
        -0.2,
    ));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let pricer = AnalyticHestonPricer::with_laguerre(model, 64);
    let tau = dc.year_fraction(settlement_date, exercise_date);
    let calc1 = pricer.npv(OptionType::Call, 1.05, exercise_date, tau)?;
    let tol = 1.0e-8;
    assert!((calc1 - 0.040_477_451_5).abs() <= tol);

    let strikes = [0.9, 1.0, 1.1];
    let expected2 = [0.133_037_1, 0.064_101_6, 0.027_064_5];
    let mut calc2 = [0.0_f64; 6];

    let rf2 = flat_rate(settlement_date, 0.05, dc.clone());
    let div2 = flat_rate(settlement_date, 0.02, dc.clone());
    let s_val = rf2.discount_time(0.7, false)? / div2.discount_time(0.7, false)?;
    let s0_2: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s_val));
    let proc2 = Arc::new(HestonProcess::new(
        rf2, div2, s0_2, 0.09, 1.2, 0.08, 1.8, -0.45,
    ));
    let mod2 = Arc::new(RwLock::new(HestonModel::new(proc2)?));
    let pricer2 = AnalyticHestonPricer::new(mod2);

    for i in 0..6 {
        let ex_date = Date::new((8 + i / 3) as i32, Month::September, 2005)?;
        let ex_tau = dc.year_fraction(settlement_date, ex_date);
        calc2[i] = pricer2.npv(OptionType::Call, strikes[i % 3], ex_date, ex_tau)?;
    }
    let t1 = dc.year_fraction(settlement_date, Date::new(8, Month::September, 2005)?);
    let t2 = dc.year_fraction(settlement_date, Date::new(9, Month::September, 2005)?);
    for i in 0..3 {
        let interp = calc2[i] + (calc2[i + 3] - calc2[i]) / (t2 - t1) * (0.7 - t1);
        assert!((interp - expected2[i]).abs() <= 100.0 * tol);
    }
    Ok(())
}

#[test]
fn test_mc_vs_cached() -> Result<()> {
    let settlement_date = Date::new(27, Month::December, 2004)?;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise_date = Date::new(28, Month::March, 2005)?;
    let tau = dc.year_fraction(settlement_date, exercise_date);

    let rf = flat_rate(settlement_date, 0.7, dc.clone());
    let q = flat_rate(settlement_date, 0.4, dc);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.05));
    let process = Arc::new(HestonProcess::with_discretization(
        rf,
        q,
        s0,
        0.3,
        1.16,
        0.2,
        0.8,
        0.8,
        HestonDiscretization::QuadraticExponentialMartingale,
    ));

    let steps = ((11.0 * tau).round() as Size).max(1);
    let grid = TimeGrid::new(tau, steps)?;
    let rsg = PseudoRandom::make_sequence_generator(process.factors() * steps, 1234)?;
    let mut generator =
        MultiPathGenerator::new(process as Arc<dyn StochasticProcess>, &grid, rsg, false)?;

    let df = (-0.7 * tau).exp();
    let mut stats = GeneralStatistics::new();
    for _ in 0..50_000_usize {
        let p1 = generator.next_path()?;
        let pay1 = (1.05 - p1.value[0][steps]).max(0.0) * df;
        let p2 = generator.antithetic()?;
        let pay2 = (1.05 - p2.value[0][steps]).max(0.0) * df;
        stats.add(f64::midpoint(pay1, pay2));
    }
    let calculated = stats.mean()?;
    let err = stats.error_estimate()?;
    let expected = 0.063_285_130_897_715_1;
    assert!((calculated - expected).abs() <= 2.34 * err);
    assert!(err <= 7.5e-4);
    Ok(())
}

#[test]
fn test_kahl_jaeckel_case() -> Result<()> {
    let settlement_date = Date::new(30, Month::March, 2007)?;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise_date = Date::new(30, Month::March, 2017)?;
    let tau = dc.year_fraction(settlement_date, exercise_date);
    let rf = flat_rate(settlement_date, 0.0, dc.clone());
    let q = flat_rate(settlement_date, 0.0, dc);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let (v0, kappa, theta, sigma, rho) = (0.16, 1.0, 0.16, 2.0, -0.8);
    let expected = 4.952_12;
    let tolerance = 0.2;

    for (disc, n_steps) in [
        (HestonDiscretization::NonCentralChiSquareVariance, 10_usize),
        (
            HestonDiscretization::QuadraticExponentialMartingale,
            100_usize,
        ),
    ] {
        let process = Arc::new(HestonProcess::with_discretization(
            Arc::clone(&rf),
            Arc::clone(&q),
            Arc::clone(&s0),
            v0,
            kappa,
            theta,
            sigma,
            rho,
            disc,
        ));
        let grid = TimeGrid::new(tau, n_steps)?;
        let rsg = PseudoRandom::make_sequence_generator(process.factors() * n_steps, 1234)?;
        let mut generator =
            MultiPathGenerator::new(process as Arc<dyn StochasticProcess>, &grid, rsg, false)?;
        let mut stats = GeneralStatistics::new();
        for s in 0..40_000_usize {
            let p1 = generator.next_path()?;
            let pay1 = (p1.value[0][n_steps] - 200.0).max(0.0);
            let p2 = generator.antithetic()?;
            let pay2 = (p2.value[0][n_steps] - 200.0).max(0.0);
            stats.add(f64::midpoint(pay1, pay2));
            if s >= 512 && s % 256 == 0 && stats.error_estimate()? < tolerance * 0.5 {
                break;
            }
        }
        let calculated = stats.mean()?;
        let err = stats.error_estimate()?;
        assert!((calculated - expected).abs() <= 2.34 * err);
        assert!(err <= tolerance);
    }

    for disc in [
        HestonDiscretization::BroadieKayaExactSchemeLaguerre,
        HestonDiscretization::BroadieKayaExactSchemeTrapezoidal,
        HestonDiscretization::BroadieKayaExactSchemeLobatto,
    ] {
        let process = Arc::new(HestonProcess::with_discretization(
            Arc::clone(&rf),
            Arc::clone(&q),
            Arc::clone(&s0),
            v0,
            kappa,
            theta,
            sigma,
            rho,
            disc,
        ));
        let grid = TimeGrid::new(tau, 1)?;
        let rsg = LowDiscrepancy::make_sequence_generator(process.factors(), 0)?;
        let mut generator =
            MultiPathGenerator::new(process as Arc<dyn StochasticProcess>, &grid, rsg, false)?;
        let mut stats = GeneralStatistics::new();
        for _ in 0..1023_usize {
            let path = generator.next_path()?;
            stats.add((path.value[0][1] - 200.0).max(0.0));
        }
        assert!((stats.mean()? - expected).abs() <= 0.5 * tolerance);
    }
    Ok(())
}

#[test]
fn test_different_integrals() -> Result<()> {
    let settlement_date = Date::new(27, Month::December, 2004)?;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::from(NullCalendar::new());
    let rf = flat_rate(settlement_date, 0.05, dc.clone());
    let q = flat_rate(settlement_date, 0.03, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));

    let strikes = [0.5, 0.7, 1.0, 1.25, 1.5, 2.0];
    let maturities = [1_i32, 2, 3, 12, 60, 120, 360];
    let types = [OptionType::Put, OptionType::Call];

    let params = [
        (0.07, 2.0, 0.04, 0.55, -0.8, 1.0e-3),
        (0.07, 1.0, 0.04, 0.55, 0.995, 1.0e-3),
        (0.07, 1.0, 0.04, 0.025, -0.75, 0.2),
        (0.07, 1.0, 0.04, 5.0, -0.75, 0.01),
        (0.07, 0.4, 0.04, 0.5, 0.8, 1.0e-3),
    ];

    for (v0, kappa, theta, sigma, rho, tol) in params {
        let process = Arc::new(HestonProcess::new(
            Arc::clone(&rf),
            Arc::clone(&q),
            Arc::clone(&s0),
            v0,
            kappa,
            theta,
            sigma,
            rho,
        ));
        let model = Arc::new(RwLock::new(HestonModel::new(process)?));
        let lobatto =
            AnalyticHestonPricer::with_gauss_lobatto(Arc::clone(&model), 1.0e-10, 1_000_000);
        let laguerre = AnalyticHestonPricer::with_laguerre(Arc::clone(&model), 128);
        let legendre = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::Gatheral,
            FourierIntegration::GaussLegendre(512),
            1.0e-12,
            -0.5,
        )?;
        let chebyshev = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::Gatheral,
            FourierIntegration::GaussChebyshev(512),
            1.0e-12,
            -0.5,
        )?;
        let chebyshev2nd = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::Gatheral,
            FourierIntegration::GaussChebyshev2nd(512),
            1.0e-12,
            -0.5,
        )?;

        let mut max_lag = 0.0_f64;
        let mut max_leg = 0.0_f64;
        let mut max_cheb = 0.0_f64;
        let mut max_cheb2 = 0.0_f64;

        for m in maturities {
            let ex_date = cal.advance_period(
                settlement_date,
                Period::new(m, TimeUnit::Months),
                BusinessDayConvention::Following,
                false,
            )?;
            let tau = dc.year_fraction(settlement_date, ex_date);
            for &strike in &strikes {
                for &ty in &types {
                    let v_lob = lobatto.npv(ty, strike, ex_date, tau)?;
                    max_lag = max_lag.max((v_lob - laguerre.npv(ty, strike, ex_date, tau)?).abs());
                    max_leg = max_leg.max((v_lob - legendre.npv(ty, strike, ex_date, tau)?).abs());
                    max_cheb =
                        max_cheb.max((v_lob - chebyshev.npv(ty, strike, ex_date, tau)?).abs());
                    max_cheb2 =
                        max_cheb2.max((v_lob - chebyshev2nd.npv(ty, strike, ex_date, tau)?).abs());
                }
            }
        }
        assert!(max_lag <= tol, "Laguerre diff={max_lag} > {tol}");
        assert!(max_leg <= tol, "Legendre diff={max_leg} > {tol}");
        assert!(max_cheb <= tol, "Chebyshev diff={max_cheb} > {tol}");
        assert!(max_cheb2 <= tol, "Chebyshev2nd diff={max_cheb2} > {tol}");
    }
    Ok(())
}

#[test]
fn test_analytic_piecewise_time_dependent() -> Result<()> {
    let settlement_date = Date::new(27, Month::December, 2004)?;
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise_date = Date::new(28, Month::March, 2005)?;
    let tau = dc.year_fraction(settlement_date, exercise_date);

    let dates = vec![settlement_date, Date::new(1, Month::January, 2007)?];
    let risk_free_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates.clone(), vec![0.0, 0.2], dc.clone())?);
    let dividend_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates, vec![0.0, 0.3], dc)?);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(1.0));
    let v0 = 0.1;

    let theta = ConstantParameter::with_value(0.09, Arc::new(PositiveConstraint))?.into_parameter();
    let kappa = ConstantParameter::with_value(3.16, Arc::new(PositiveConstraint))?.into_parameter();
    let sigma = ConstantParameter::with_value(4.40, Arc::new(PositiveConstraint))?.into_parameter();
    let rho = ConstantParameter::with_value(-0.8, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
        .into_parameter();

    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&risk_free_ts),
        Arc::clone(&dividend_ts),
        Arc::clone(&s0),
        v0,
        kappa.value(0.0),
        theta.value(0.0),
        sigma.value(0.0),
        rho.value(0.0),
    ));
    let heston_model = Arc::new(RwLock::new(HestonModel::new(heston_process)?));
    let expected =
        AnalyticHestonPricer::new(heston_model).npv(OptionType::Call, 1.0, exercise_date, tau)?;

    let ptd_model = Arc::new(RwLock::new(PiecewiseTimeDependentHestonModel::new(
        risk_free_ts,
        dividend_ts,
        s0,
        v0,
        theta,
        kappa,
        sigma,
        rho,
        TimeGrid::new(20.0, 2)?,
    )?));

    let calc_gatheral = AnalyticPtdHestonPricer::new(Arc::clone(&ptd_model), 192).npv(
        OptionType::Call,
        1.0,
        exercise_date,
        tau,
    )?;
    assert!((calc_gatheral - expected).abs() <= 1.0e-7);

    let calc_ap = AnalyticPtdHestonPricer::with_andersen_piterbarg(
        ptd_model,
        FourierIntegration::GaussLobatto {
            rel_tolerance: Some(1.0e-12),
            abs_tolerance: None,
            max_evaluations: 100_000,
        },
        1.0e-25,
    )
    .npv(OptionType::Call, 1.0, exercise_date, tau)?;
    assert!((calc_ap - expected).abs() <= 1.0e-9);
    Ok(())
}

#[test]
fn test_dax_calibration_of_time_dependent_model() -> Result<()> {
    let mut market = get_dax_calibration_market_data()?;
    let model_grid = TimeGrid::from_mandatory_times([0.25, 10.0])?;
    let v0 = 0.1;
    let sigma = ConstantParameter::with_value(0.5, Arc::new(PositiveConstraint))?.into_parameter();
    let theta = ConstantParameter::with_value(0.1, Arc::new(PositiveConstraint))?.into_parameter();
    let rho = ConstantParameter::with_value(-0.5, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
        .into_parameter();
    let mut kappa = PiecewiseConstantParameter::new(&[0.25], Arc::new(PositiveConstraint));
    kappa.set_param(0, 10.0)?;
    kappa.set_param(1, 10.0)?;

    let mut model = Arc::new(RwLock::new(PiecewiseTimeDependentHestonModel::new(
        market.risk_free_ts,
        market.dividend_yield,
        market.s0,
        v0,
        theta,
        kappa.into_parameter(),
        sigma,
        rho,
        model_grid,
    )?));

    let pricers: Vec<Arc<dyn HestonOptionPricer>> = vec![
        Arc::new(AnalyticPtdHestonPricer::new(Arc::clone(&model), 144)),
        Arc::new(AnalyticPtdHestonPricer::with_andersen_piterbarg(
            Arc::clone(&model),
            FourierIntegration::GaussLaguerre(64),
            1.0e-8,
        )),
        Arc::new(AnalyticPtdHestonPricer::with_andersen_piterbarg(
            Arc::clone(&model),
            FourierIntegration::DiscreteTrapezoid(72),
            1.0e-8,
        )),
    ];

    for pricer in pricers {
        for opt in &mut market.options {
            opt.set_pricer(Arc::clone(&pricer));
        }
        let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
        let ec = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
        calibrate_model(
            &mut model,
            &mut market.options,
            &mut om,
            &ec,
            None,
            &[],
            &[],
        )?;

        let mut sse = 0.0;
        for opt in &mut market.options {
            let diff = opt.calibration_error()? * 100.0;
            sse += diff * diff;
        }
        let expected = 74.4;
        assert!(
            (sse - expected).abs() <= 1.0,
            "PTD Heston calibration SSE={sse}, expected={expected}"
        );
    }
    Ok(())
}

#[test]
fn test_alan_lewis_reference_prices() -> Result<()> {
    let settlement_date = Date::new(5, Month::July, 2002)?;
    let maturity_date = Date::new(5, Month::July, 2003)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let tau = dc.year_fraction(settlement_date, maturity_date);
    let rf = flat_rate(settlement_date, 0.01, dc.clone());
    let q = flat_rate(settlement_date, 0.02, dc);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.04, 4.0, 0.25, 1.0, -0.5));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));

    let pricers: Vec<(&str, Arc<dyn HestonOptionPricer>)> = vec![
        (
            "Laguerre",
            Arc::new(AnalyticHestonPricer::with_laguerre(Arc::clone(&model), 128)),
        ),
        (
            "GaussLobatto",
            Arc::new(AnalyticHestonPricer::with_gauss_lobatto(
                Arc::clone(&model),
                QL_EPSILON,
                100_000,
            )),
        ),
        (
            "CosHeston",
            Arc::new(CosHestonPricer::new(Arc::clone(&model), 20.0, 400)),
        ),
        (
            "AndersenPiterbarg",
            Arc::new(AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::GaussLobatto {
                    rel_tolerance: None,
                    abs_tolerance: Some(1.0e-14),
                    max_evaluations: 1_000_000,
                },
                QL_EPSILON,
                -0.5,
            )?),
        ),
        (
            "AngledContour",
            Arc::new(AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AngledContour,
                FourierIntegration::GaussLobatto {
                    rel_tolerance: None,
                    abs_tolerance: Some(1.0e-14),
                    max_evaluations: 1_000_000,
                },
                QL_EPSILON,
                -0.5,
            )?),
        ),
        (
            "OptimalCV",
            Arc::new(AnalyticHestonPricer::with_formula(
                model,
                ComplexLogFormula::OptimalCV,
                FourierIntegration::GaussLobatto {
                    rel_tolerance: None,
                    abs_tolerance: Some(1.0e-14),
                    max_evaluations: 1_000_000,
                },
                QL_EPSILON,
                -0.5,
            )?),
        ),
    ];

    let strikes = [80.0, 90.0, 100.0, 110.0, 120.0];
    let types = [OptionType::Put, OptionType::Call];
    let expected = [
        [7.958_878_113_256_768, 26.774_758_743_998_854],
        [12.017_966_707_346_305, 20.933_349_000_596_71],
        [17.055_270_961_270_11, 16.070_154_917_028_834],
        [23.017_825_898_442_8, 12.132_211_516_709_845],
        [29.811_026_202_682_47, 9.024_913_483_457_836],
    ];
    let tol = 1.0e-12;

    for (i, &k) in strikes.iter().enumerate() {
        for (j, &ty) in types.iter().enumerate() {
            for (name, pricer) in &pricers {
                let calc = pricer.npv(ty, k, maturity_date, tau)?;
                let diff = (calc - expected[i][j]).abs();
                assert!(
                    diff <= tol,
                    "Alan Lewis ({name}) k={k} ty={ty:?}: calc={calc}, exp={}, diff={diff}",
                    expected[i][j]
                );
            }
        }
    }
    Ok(())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "QuantLib testAllIntegrationMethods quadrature comparison matrix"
)]
fn test_all_integration_methods() -> Result<()> {
    let settlement_date = Date::new(7, Month::February, 2017)?;
    let cal = Calendar::from(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.05, dc.clone());
    let q = flat_rate(settlement_date, 0.075, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let maturity_date = cal.advance_period(
        settlement_date,
        Period::new(1, TimeUnit::Years),
        BusinessDayConvention::Following,
        false,
    )?;
    let tau = dc.year_fraction(settlement_date, maturity_date);

    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.1, 4.0, 0.05, 0.4, -0.75));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let expected = 10.147_041_515_497;
    let tol = 1.0e-8;

    let cases = [
        (
            "GL Gatheral",
            FourierIntegration::GaussLaguerre(128),
            ComplexLogFormula::Gatheral,
            tol,
        ),
        (
            "GL Branch",
            FourierIntegration::GaussLaguerre(128),
            ComplexLogFormula::BranchCorrection,
            tol,
        ),
        (
            "GL AP",
            FourierIntegration::GaussLaguerre(128),
            ComplexLogFormula::AndersenPiterbarg,
            tol,
        ),
        (
            "GLe Gatheral",
            FourierIntegration::GaussLegendre(128),
            ComplexLogFormula::Gatheral,
            tol,
        ),
        (
            "GLe Branch",
            FourierIntegration::GaussLegendre(128),
            ComplexLogFormula::BranchCorrection,
            tol,
        ),
        (
            "GLe AP",
            FourierIntegration::GaussLegendre(256),
            ComplexLogFormula::AndersenPiterbarg,
            1.0e-4,
        ),
        (
            "GC Gatheral",
            FourierIntegration::GaussChebyshev(512),
            ComplexLogFormula::Gatheral,
            1.0e-4,
        ),
        (
            "GC Branch",
            FourierIntegration::GaussChebyshev(512),
            ComplexLogFormula::BranchCorrection,
            1.0e-4,
        ),
        (
            "GC AP",
            FourierIntegration::GaussChebyshev(512),
            ComplexLogFormula::AndersenPiterbarg,
            1.0e-4,
        ),
        (
            "GC2 Gatheral",
            FourierIntegration::GaussChebyshev2nd(512),
            ComplexLogFormula::Gatheral,
            2.0e-4,
        ),
        (
            "GC2 Branch",
            FourierIntegration::GaussChebyshev2nd(512),
            ComplexLogFormula::BranchCorrection,
            2.0e-4,
        ),
        (
            "GC2 AP",
            FourierIntegration::GaussChebyshev2nd(512),
            ComplexLogFormula::AndersenPiterbarg,
            2.0e-4,
        ),
        (
            "DiscSimp Gatheral",
            FourierIntegration::DiscreteSimpson(512),
            ComplexLogFormula::Gatheral,
            tol,
        ),
        (
            "DiscSimp AP",
            FourierIntegration::DiscreteSimpson(64),
            ComplexLogFormula::AndersenPiterbarg,
            tol,
        ),
        (
            "DiscTrap Gatheral",
            FourierIntegration::DiscreteTrapezoid(512),
            ComplexLogFormula::Gatheral,
            2.0e-4,
        ),
        (
            "DiscTrap AP",
            FourierIntegration::DiscreteTrapezoid(64),
            ComplexLogFormula::AndersenPiterbarg,
            tol,
        ),
        (
            "Lobatto Gatheral",
            FourierIntegration::GaussLobatto {
                rel_tolerance: Some(tol),
                abs_tolerance: None,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::Gatheral,
            tol,
        ),
        (
            "Lobatto AP",
            FourierIntegration::GaussLobatto {
                rel_tolerance: Some(tol),
                abs_tolerance: None,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::AndersenPiterbarg,
            tol,
        ),
        (
            "Kronrod Gatheral",
            FourierIntegration::GaussKronrod {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::Gatheral,
            tol,
        ),
        (
            "Kronrod AP",
            FourierIntegration::GaussKronrod {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::AndersenPiterbarg,
            tol,
        ),
        (
            "Simpson Gatheral",
            FourierIntegration::Simpson {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::Gatheral,
            1.0e-6,
        ),
        (
            "Simpson AP",
            FourierIntegration::Simpson {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::AndersenPiterbarg,
            1.0e-6,
        ),
        (
            "Trapezoid Gatheral",
            FourierIntegration::Trapezoid {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::Gatheral,
            1.0e-6,
        ),
        (
            "Trapezoid AP",
            FourierIntegration::Trapezoid {
                abs_tolerance: tol,
                max_evaluations: 100_000,
            },
            ComplexLogFormula::AndersenPiterbarg,
            1.0e-6,
        ),
        (
            "GL AngledContour",
            FourierIntegration::GaussLaguerre(128),
            ComplexLogFormula::AngledContour,
            tol,
        ),
        (
            "GL AngledNoCV",
            FourierIntegration::GaussLaguerre(192),
            ComplexLogFormula::AngledContourNoCV,
            tol,
        ),
        (
            "ExpSinh AC",
            FourierIntegration::ExpSinh {
                rel_tolerance: 1.0e-8,
            },
            ComplexLogFormula::AngledContour,
            1.0e-8,
        ),
        (
            "TanhSinh AC",
            FourierIntegration::TanhSinh {
                rel_tolerance: 1.0e-8,
            },
            ComplexLogFormula::AngledContour,
            1.0e-8,
        ),
    ];

    for (label, integ, formula, case_tol) in cases {
        let pricer =
            AnalyticHestonPricer::with_formula(Arc::clone(&model), formula, integ, 1.0e-12, -0.5)?;
        let calc = pricer.npv(OptionType::Put, 100.0, maturity_date, tau)?;
        assert!(
            (calc - expected).abs() <= case_tol,
            "Integration {label}: calc={calc}, exp={expected}, tol={case_tol}"
        );
    }
    Ok(())
}

#[test]
fn test_cos_heston_cumulants() -> Result<()> {
    let settlement_date = Date::new(7, Month::February, 2017)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.15, dc.clone());
    let q = flat_rate(settlement_date, 0.075, dc);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.1, 4.0, 0.25, 0.4, -0.75));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let cos = CosHestonPricer::new(model, 16.0, 64);

    let tol = 1.0e-7;
    let mut t = 0.01;
    while t < 41.0 {
        let log_chf = |x: Real| cos.chf(x, t).ln().im;
        let log_chf_even = |x: Real| cos.chf(x, t).ln().re;

        let nc1 = NumericalDifferentiation::new(log_chf, 1, 1.0e-5, 5, Scheme::Central)?.value(0.0);
        assert!((nc1 - cos.c1(t)).abs() <= tol);

        let nc2 =
            -NumericalDifferentiation::new(log_chf_even, 2, 1.0e-2, 5, Scheme::Central)?.value(0.0);
        assert!((nc2 - cos.c2(t)).abs() <= tol);

        let nc3 =
            -NumericalDifferentiation::new(log_chf, 3, 5.0e-3, 7, Scheme::Central)?.value(0.0);
        assert!((nc3 - cos.c3(t)).abs() <= tol);

        let nc4 =
            NumericalDifferentiation::new(log_chf_even, 4, 5.0e-2, 9, Scheme::Central)?.value(0.0);
        assert!((nc4 - cos.c4(t)).abs() <= 10.0 * tol);

        t += t;
    }
    Ok(())
}

#[test]
fn test_cos_heston_engine() -> Result<()> {
    let settlement_date = Date::new(7, Month::February, 2017)?;
    let cal = Calendar::from(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.15, dc.clone());
    let q = flat_rate(settlement_date, 0.07, dc.clone());
    let s0_val = 100.0;
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0_val));
    let maturity_date = cal.advance_period(
        settlement_date,
        Period::new(1, TimeUnit::Years),
        BusinessDayConvention::Following,
        false,
    )?;
    let tau = dc.year_fraction(settlement_date, maturity_date);

    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.1, 4.0, 0.22, 1.8, -0.75));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));
    let cos = CosHestonPricer::new(model, 25.0, 600);

    let cases = [
        (OptionType::Call, s0_val + 20.0, 9.364_410_588_426_075),
        (OptionType::Call, s0_val + 150.0, 0.010_367_976_581_324_71),
        (OptionType::Put, s0_val - 20.0, 5.319_092_971_836_708),
        (OptionType::Put, s0_val - 90.0, 0.010_326_819_062_783_83),
    ];
    for (ty, strike, expected) in cases {
        let calc = cos.npv(ty, strike, maturity_date, tau)?;
        assert!((calc - expected).abs() <= 1.0e-10);
    }
    Ok(())
}

#[test]
fn test_characteristic_fct() -> Result<()> {
    let settlement_date = Date::new(30, Month::March, 2017)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.35, dc.clone());
    let q = flat_rate(settlement_date, 0.17, dc);
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.1, 2.0, 0.15, 0.8, -0.85));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));

    let cos = CosHestonPricer::new(Arc::clone(&model), 16.0, 64);
    let analytic = AnalyticHestonPricer::new(model);
    let tol = 100.0 * QL_EPSILON;

    for &u in &[1.0, 0.45, 3.0, 4.0] {
        for &t in &[0.01, 23.2, 3.2] {
            let c = cos.chf(u, t);
            let a = analytic.chf(Complex64::from(u), t)?;
            assert!((a - c).norm() <= tol);
        }
    }
    Ok(())
}

#[test]
fn test_andersen_piterbarg_pricing() -> Result<()> {
    let settlement_date = Date::new(30, Month::March, 2017)?;
    let cal = Calendar::from(NullCalendar::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.10, dc.clone());
    let q = flat_rate(settlement_date, 0.06, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let process = Arc::new(HestonProcess::new(rf, q, s0, 0.1, 1.0, 0.1, 0.75, 0.80));
    let model = Arc::new(RwLock::new(HestonModel::new(process)?));

    let pricers: Vec<(&str, AnalyticHestonPricer)> = vec![
        (
            "Gauss-Laguerre",
            AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::GaussLaguerre(128),
                1.0e-12,
                -0.5,
            )?,
        ),
        (
            "Gauss-Lobatto",
            AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::GaussLobatto {
                    rel_tolerance: None,
                    abs_tolerance: Some(1.0e-9),
                    max_evaluations: 10_000,
                },
                1.0e-8,
                -0.5,
            )?,
        ),
        (
            "Discrete Simpson",
            AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::DiscreteSimpson(256),
                1.0e-8,
                -0.5,
            )?,
        ),
        (
            "Discrete Trapezoid",
            AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::DiscreteTrapezoid(164),
                1.0e-8,
                -0.5,
            )?,
        ),
        (
            "Trapezoid",
            AnalyticHestonPricer::with_formula(
                Arc::clone(&model),
                ComplexLogFormula::AndersenPiterbarg,
                FourierIntegration::Trapezoid {
                    abs_tolerance: 1.0e-8,
                    max_evaluations: 256,
                },
                1.0e-8,
                -0.5,
            )?,
        ),
    ];

    let reference = AnalyticHestonPricer::with_laguerre(model, 192);
    let periods = [
        Period::new(1, TimeUnit::Days),
        Period::new(1, TimeUnit::Weeks),
        Period::new(1, TimeUnit::Years),
        Period::new(10, TimeUnit::Years),
    ];
    let strikes = [50.0, 75.0, 90.0, 100.0, 110.0, 130.0, 150.0, 200.0];
    let tol = 1.0e-8;

    for p in periods {
        let maturity =
            cal.advance_period(settlement_date, p, BusinessDayConvention::Following, false)?;
        let tau = dc.year_fraction(settlement_date, maturity);
        for ty in [OptionType::Call, OptionType::Put] {
            for &strike in &strikes {
                let expected = reference.npv(ty, strike, maturity, tau)?;
                for (name, pricer) in &pricers {
                    let calc = pricer.npv(ty, strike, maturity, tau)?;
                    assert!(
                        (calc - expected).abs() <= tol,
                        "AP ({name}) p={p:?} k={strike} ty={ty:?}: calc={calc}, exp={expected}"
                    );
                }
            }
        }
    }
    Ok(())
}

#[test]
fn test_piecewise_time_dependent_chf_vs_heston_chf() -> Result<()> {
    let settlement_date = Date::new(5, Month::July, 2017)?;
    let maturity_date = Date::new(5, Month::July, 2018)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let rf = flat_rate(settlement_date, 0.01, dc.clone());
    let q = flat_rate(settlement_date, 0.02, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let (v0, rho, sigma, kappa, theta) = (0.04, -0.5, 1.0, 4.0, 0.25);
    let theta_p =
        ConstantParameter::with_value(theta, Arc::new(PositiveConstraint))?.into_parameter();
    let kappa_p =
        ConstantParameter::with_value(kappa, Arc::new(PositiveConstraint))?.into_parameter();
    let sigma_p =
        ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter();
    let rho_p = ConstantParameter::with_value(rho, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
        .into_parameter();

    let heston = AnalyticHestonPricer::new(Arc::new(RwLock::new(HestonModel::new(Arc::new(
        HestonProcess::new(
            Arc::clone(&rf),
            Arc::clone(&q),
            Arc::clone(&s0),
            v0,
            kappa,
            theta,
            sigma,
            rho,
        ),
    ))?)));
    let ptd = PiecewiseTimeDependentHestonModel::new(
        rf,
        q,
        s0,
        v0,
        theta_p,
        kappa_p,
        sigma_p,
        rho_p,
        TimeGrid::new(dc.year_fraction(settlement_date, maturity_date), 10)?,
    )?;

    let tol = 100.0 * QL_EPSILON;
    let mut r = 0.1;
    while r < 4.0 {
        let mut phi = 0.0_f64;
        while phi < 360.0 {
            let mut t: Time = 0.1;
            while t <= 1.0 {
                let z = Complex64::new(0.0, phi).exp() * r;
                let a = heston.chf(z, t)?;
                let b = ptd_heston_chf(&ptd, z, t)?;
                assert!((a - b).norm() <= tol);
                t += 0.3;
            }
            phi += 60.0;
        }
        r += 0.25;
    }
    Ok(())
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_heston_send_sync() {
    assert_send_sync::<HestonModel>();
    assert_send_sync::<PiecewiseTimeDependentHestonModel>();
    assert_send_sync::<HestonModelHelper>();
    assert_send_sync::<AnalyticHestonPricer>();
    assert_send_sync::<AnalyticPtdHestonPricer>();
    assert_send_sync::<CosHestonPricer>();
}
