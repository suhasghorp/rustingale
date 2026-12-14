//! Integration tests for Bates stochastic-volatility jump-diffusion models
//! (`BatesModel`, `BatesDetJumpModel`, `BatesDoubleExpModel`, `BatesDoubleExpDetJumpModel`,
//! `AnalyticBatesPricer`, `AnalyticBatesDetJumpPricer`, `AnalyticBatesDoubleExpPricer`,
//! `AnalyticBatesDoubleExpDetJumpPricer`).
//!
//! Ported from `reference/QuantLib/test-suite/batesmodel.cpp`; the
//! finite-difference engine is in `rustingale-engines/tests/batesmodel.rs`.

use rustingale_core::{OptionType, Quote, Rate, Real, Result, SimpleQuote, Size, Volatility};
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::calibration::{CalibrationErrorType, CalibrationHelper, calibrate_model};
use rustingale_models::equity::{
    AnalyticBatesDetJumpPricer, AnalyticBatesDoubleExpDetJumpPricer, AnalyticBatesDoubleExpPricer,
    AnalyticBatesPricer, BatesDetJumpModel, BatesDoubleExpDetJumpModel, BatesDoubleExpModel,
    BatesModel, HestonModelHelper, HestonOptionPricer,
};
use rustingale_models::processes::{BatesProcess, HestonProcess};
use rustingale_termstructures::black_formula::black_formula;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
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

fn get_calibration_error(options: &mut [HestonModelHelper]) -> Real {
    let mut sse = 0.0;
    for opt in options {
        let diff = opt.calibration_error().unwrap() * 100.0;
        sse += diff * diff;
    }
    sse
}

struct HestonModelData {
    name: &'static str,
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
    r: Real,
    q: Real,
}

const HESTON_MODELS: [HestonModelData; 4] = [
    HestonModelData {
        name: "'t Hout case 1",
        v0: 0.04,
        kappa: 1.5,
        theta: 0.04,
        sigma: 0.3,
        rho: -0.9,
        r: 0.025,
        q: 0.0,
    },
    HestonModelData {
        name: "Ikonen-Toivanen",
        v0: 0.0625,
        kappa: 5.0,
        theta: 0.16,
        sigma: 0.9,
        rho: 0.1,
        r: 0.1,
        q: 0.0,
    },
    HestonModelData {
        name: "Kahl-Jaeckel",
        v0: 0.16,
        kappa: 1.0,
        theta: 0.16,
        sigma: 2.0,
        rho: -0.8,
        r: 0.0,
        q: 0.0,
    },
    HestonModelData {
        name: "Equity case",
        v0: 0.07,
        kappa: 2.0,
        theta: 0.04,
        sigma: 0.55,
        rho: -0.8,
        r: 0.03,
        q: 0.035,
    },
];

#[test]
fn test_analytic_vs_black() {
    let settlement_date = today_date();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::from(Target::new());
    let exercise_date = cal
        .advance_period(
            settlement_date,
            Period::new(6, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();

    let risk_free_ts = flat_rate(settlement_date, 0.1, dc.clone());
    let dividend_ts = flat_rate(settlement_date, 0.04, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(32.0));

    let year_fraction = dc.year_fraction(settlement_date, exercise_date);
    let forward_price = 32.0 * ((0.1 - 0.04) * year_fraction).exp();
    let expected = black_formula(
        OptionType::Put,
        30.0,
        forward_price,
        (0.05 * year_fraction).sqrt(),
        (-0.1 * year_fraction).exp(),
        0.0,
    )
    .unwrap();

    let process = Arc::new(BatesProcess::new(
        risk_free_ts,
        dividend_ts,
        s0,
        0.05,
        5.0,
        0.05,
        1.0e-4,
        0.0,
        0.0001,
        0.0,
        0.0001,
    ));

    let tolerance = 2.0e-7;

    let bates_model = Arc::new(RwLock::new(BatesModel::new(Arc::clone(&process)).unwrap()));
    let p1 = AnalyticBatesPricer::new(bates_model, 64);
    let calc1 = p1
        .npv(OptionType::Put, 30.0, exercise_date, year_fraction)
        .unwrap();
    assert!((calc1 - expected).abs() <= tolerance);

    let det_jump_model = Arc::new(RwLock::new(
        BatesDetJumpModel::new(Arc::clone(&process), 1.0, 0.0001).unwrap(),
    ));
    let p2 = AnalyticBatesDetJumpPricer::new(det_jump_model, 64);
    let calc2 = p2
        .npv(OptionType::Put, 30.0, exercise_date, year_fraction)
        .unwrap();
    assert!((calc2 - expected).abs() <= tolerance);

    let double_exp_model = Arc::new(RwLock::new(
        BatesDoubleExpModel::new(
            Arc::new(process.heston_process().clone()),
            0.0001,
            0.0001,
            0.0001,
            0.5,
        )
        .unwrap(),
    ));
    let p3 = AnalyticBatesDoubleExpPricer::new(double_exp_model, 64);
    let calc3 = p3
        .npv(OptionType::Put, 30.0, exercise_date, year_fraction)
        .unwrap();
    assert!((calc3 - expected).abs() <= tolerance);

    let double_exp_det_model = Arc::new(RwLock::new(
        BatesDoubleExpDetJumpModel::new(
            Arc::new(process.heston_process().clone()),
            0.0001,
            0.0001,
            0.0001,
            0.5,
            1.0,
            0.0001,
        )
        .unwrap(),
    ));
    let p4 = AnalyticBatesDoubleExpDetJumpPricer::new(double_exp_det_model, 64);
    let calc4 = p4
        .npv(OptionType::Put, 30.0, exercise_date, year_fraction)
        .unwrap();
    assert!((calc4 - expected).abs() <= tolerance);
}

#[expect(
    clippy::too_many_arguments,
    reason = "Merton76 closed-form helper mirrors model parameters"
)]
fn merton76_jump_diffusion_price(
    option_type: OptionType,
    spot: Real,
    strike: Real,
    r: Rate,
    q: Rate,
    vol: Volatility,
    lambda: Real,
    nu: Real,
    delta: Real,
    t: Real,
) -> Real {
    let k = (nu + 0.5 * delta * delta).exp() - 1.0;
    let lambda_prime = lambda * (1.0 + k);
    let mut sum = 0.0;
    let mut poisson_w = (-lambda_prime * t).exp();
    for n in 0..80_usize {
        let nf = n as Real;
        let var_n = vol * vol + nf * delta * delta / t;
        let r_n = r - lambda * k + nf * (nu + 0.5 * delta * delta) / t;
        let df_n = (-r_n * t).exp();
        let fwd_n = spot * ((r_n - q) * t).exp();
        let bs = black_formula(option_type, strike, fwd_n, (var_n * t).sqrt(), df_n, 0.0).unwrap();
        sum += poisson_w * bs;
        poisson_w *= lambda_prime * t / (nf + 1.0);
        if poisson_w < 1.0e-15 && n > 10 {
            break;
        }
    }
    sum
}

#[test]
fn test_analytic_and_mc_vs_jump_diffusion() {
    let settlement_date = today_date();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let cal = Calendar::from(Target::new());

    let risk_free_ts = flat_rate(settlement_date, 0.1, dc.clone());
    let dividend_ts = flat_rate(settlement_date, 0.04, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let v0 = 0.0433;
    let kappa = 0.5;
    let theta = v0;
    let sigma = 1.0e-4;
    let rho = 0.0;
    let lambda = 2.0;
    let nu = -0.2;
    let delta = 0.2;

    let bates_process = Arc::new(BatesProcess::new(
        Arc::clone(&risk_free_ts),
        Arc::clone(&dividend_ts),
        Arc::clone(&s0),
        v0,
        kappa,
        theta,
        sigma,
        rho,
        lambda,
        nu,
        delta,
    ));
    let model = Arc::new(RwLock::new(
        BatesModel::new(Arc::clone(&bates_process)).unwrap(),
    ));
    let bates_pricer = AnalyticBatesPricer::new(model, 160);

    for i in (1..=5).step_by(2) {
        let exercise_date = cal
            .advance_period(
                settlement_date,
                Period::new(i, TimeUnit::Years),
                BusinessDayConvention::Following,
                false,
            )
            .unwrap();
        let tau = dc.year_fraction(settlement_date, exercise_date);

        let calculated = bates_pricer
            .npv(OptionType::Put, 95.0, exercise_date, tau)
            .unwrap();
        let expected = merton76_jump_diffusion_price(
            OptionType::Put,
            100.0,
            95.0,
            0.1,
            0.04,
            v0.sqrt(),
            lambda,
            nu,
            delta,
            tau,
        );

        let rel_err = (calculated - expected).abs() / expected;
        assert!(
            rel_err <= 2.0e-8,
            "Bates analytic vs Merton76 i={i}: calc={calculated}, exp={expected}, rel={rel_err}"
        );

        let steps = (2 * i as Size).max(1);
        let grid = TimeGrid::new(tau, steps).unwrap();
        let rsg =
            PseudoRandom::make_sequence_generator(bates_process.factors() * steps, 1234).unwrap();
        let mut generator = MultiPathGenerator::new(
            Arc::clone(&bates_process) as Arc<dyn StochasticProcess>,
            &grid,
            rsg,
            false,
        )
        .unwrap();

        let df = (-0.1 * tau).exp();
        let mut stats = GeneralStatistics::new();
        let mc_tol = 0.1;
        let max_samples = 60_000_usize;
        for sample_idx in 0..max_samples {
            let p1 = generator.next_path().unwrap();
            let s_t1 = p1.value[0][steps];
            let payoff1 = (95.0 - s_t1).max(0.0) * df;

            let p2 = generator.antithetic().unwrap();
            let s_t2 = p2.value[0][steps];
            let payoff2 = (95.0 - s_t2).max(0.0) * df;

            stats.add(f64::midpoint(payoff1, payoff2));
            if sample_idx >= 512 && sample_idx % 256 == 0 {
                let err = stats.error_estimate().unwrap_or(Real::INFINITY);
                if err < mc_tol * 0.5 {
                    break;
                }
            }
        }
        let mc_calculated = stats.mean().unwrap();
        assert!(
            (expected - mc_calculated).abs() <= 3.0 * mc_tol,
            "Bates MC vs Merton76 i={i}: mc={mc_calculated}, exp={expected}"
        );
    }
}

#[test]
fn test_analytic_vs_mc_pricing() {
    let settlement_date = Date::new(30, Month::March, 2007).unwrap();
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let exercise_date = Date::new(30, Month::March, 2012).unwrap();
    let tau = dc.year_fraction(settlement_date, exercise_date);
    let strike = 100.0;

    for hm in HESTON_MODELS {
        let risk_free_ts = flat_rate(settlement_date, hm.r, dc.clone());
        let dividend_ts = flat_rate(settlement_date, hm.q, dc.clone());
        let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

        let bates_process = Arc::new(BatesProcess::new(
            risk_free_ts,
            dividend_ts,
            s0,
            hm.v0,
            hm.kappa,
            hm.theta,
            hm.sigma,
            hm.rho,
            2.0,
            -0.2,
            0.1,
        ));
        let model = Arc::new(RwLock::new(
            BatesModel::new(Arc::clone(&bates_process)).unwrap(),
        ));
        let analytic = AnalyticBatesPricer::new(model, 160);
        let expected = analytic
            .npv(OptionType::Put, strike, exercise_date, tau)
            .unwrap();

        let steps = 100_usize; // 20 steps/year * 5 years
        let grid = TimeGrid::new(tau, steps).unwrap();
        let rsg =
            PseudoRandom::make_sequence_generator(bates_process.factors() * steps, 1234).unwrap();
        let mut generator = MultiPathGenerator::new(
            Arc::clone(&bates_process) as Arc<dyn StochasticProcess>,
            &grid,
            rsg,
            false,
        )
        .unwrap();

        let df = (-hm.r * tau).exp();
        let mc_tolerance = 0.5;
        let mut stats = GeneralStatistics::new();
        for sample_idx in 0..30_000_usize {
            let p1 = generator.next_path().unwrap();
            let payoff1 = (strike - p1.value[0][steps]).max(0.0) * df;
            let p2 = generator.antithetic().unwrap();
            let payoff2 = (strike - p2.value[0][steps]).max(0.0) * df;
            stats.add(f64::midpoint(payoff1, payoff2));
            if sample_idx >= 512 && sample_idx % 256 == 0 {
                let err = stats.error_estimate().unwrap_or(Real::INFINITY);
                if err < mc_tolerance * 0.5 {
                    break;
                }
            }
        }
        let calculated = stats.mean().unwrap();
        assert!(
            (calculated - expected).abs() <= 3.0 * mc_tolerance,
            "Bates MC vs analytic ({}): mc={calculated}, expected={expected}",
            hm.name
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "QuantLib DAX calibration table and multi-model calibration loop"
)]
fn test_dax_calibration() -> Result<()> {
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
    let dividend_ts = flat_rate(settlement_date, 0.0, dc);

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

    let v0 = 0.0433;
    let kappa = 1.0;
    let theta = v0;
    let sigma = 1.0;
    let rho = 0.0;
    let process = Arc::new(BatesProcess::new(
        Arc::clone(&risk_free_ts),
        Arc::clone(&dividend_ts),
        Arc::clone(&s0),
        v0,
        kappa,
        theta,
        sigma,
        rho,
        1.1098,
        -0.1285,
        0.1702,
    ));
    let mut bates_model = Arc::new(RwLock::new(BatesModel::new(process)?));
    let bates_pricer: Arc<dyn HestonOptionPricer> =
        Arc::new(AnalyticBatesPricer::new(Arc::clone(&bates_model), 64));

    let mut options = Vec::with_capacity(13 * 8);
    for (s, &k) in strike.iter().enumerate() {
        for (m, &tm) in t.iter().enumerate() {
            let vol: Arc<dyn Quote> = Arc::new(SimpleQuote::new(v[s * 8 + m]));
            let maturity = Period::new((tm + 3) / 7, TimeUnit::Weeks);
            let helper = HestonModelHelper::new(
                maturity,
                &calendar,
                4468.17,
                k,
                vol,
                Arc::clone(&risk_free_ts),
                Arc::clone(&dividend_ts),
                CalibrationErrorType::ImpliedVolError,
            )?
            .with_pricer(Arc::clone(&bates_pricer));
            options.push(helper);
        }
    }

    let mut om = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let ec = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
    calibrate_model(&mut bates_model, &mut options, &mut om, &ec, None, &[], &[])?;

    let calculated = get_calibration_error(&mut options);
    let expected = 36.6;
    assert!(
        (calculated - expected).abs() <= 2.5,
        "Bates DAX calibration SSE: calc={calculated}, expected={expected}"
    );

    let derived_process = Arc::new(BatesProcess::new(
        Arc::clone(&risk_free_ts),
        Arc::clone(&dividend_ts),
        Arc::clone(&s0),
        v0,
        kappa,
        theta,
        sigma,
        rho,
        1.0,
        -0.1,
        0.1,
    ));
    let heston_process = Arc::new(HestonProcess::new(
        risk_free_ts,
        dividend_ts,
        s0,
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));

    let derived_pricers: Vec<Arc<dyn HestonOptionPricer>> = vec![
        Arc::new(AnalyticBatesDetJumpPricer::new(
            Arc::new(RwLock::new(BatesDetJumpModel::new(
                derived_process,
                1.0,
                0.1,
            )?)),
            64,
        )),
        Arc::new(AnalyticBatesDoubleExpPricer::new(
            Arc::new(RwLock::new(BatesDoubleExpModel::new(
                Arc::clone(&heston_process),
                1.0,
                0.1,
                0.1,
                0.5,
            )?)),
            64,
        )),
        Arc::new(AnalyticBatesDoubleExpDetJumpPricer::new(
            Arc::new(RwLock::new(BatesDoubleExpDetJumpModel::new(
                heston_process,
                1.0,
                0.1,
                0.1,
                0.5,
                1.0,
                0.1,
            )?)),
            64,
        )),
    ];

    let expected_values = [5896.37_f64, 5499.29, 6497.89];
    for (pricer, &expected_val) in derived_pricers.iter().zip(&expected_values) {
        for opt in &mut options {
            opt.set_pricer(Arc::clone(pricer));
        }
        let sse = get_calibration_error(&mut options).abs();
        assert!(
            (sse - expected_val).abs() <= 0.1,
            "Derived Bates SSE: calc={sse}, expected={expected_val}"
        );
    }

    Ok(())
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_bates_send_sync() {
    assert_send_sync::<BatesModel>();
    assert_send_sync::<BatesDetJumpModel>();
    assert_send_sync::<BatesDoubleExpModel>();
    assert_send_sync::<BatesDoubleExpDetJumpModel>();
    assert_send_sync::<AnalyticBatesPricer>();
    assert_send_sync::<AnalyticBatesDetJumpPricer>();
    assert_send_sync::<AnalyticBatesDoubleExpPricer>();
    assert_send_sync::<AnalyticBatesDoubleExpDetJumpPricer>();
}
