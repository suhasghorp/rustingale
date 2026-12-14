//! Integration tests for `HybridHestonHullWhiteProcess` and other stochastic processes
//! (`HestonProcess`, `BatesProcess`, `GjrGarchProcess`, `HestonSLVProcess`, `GsrProcess`,
//! `MfStateProcess`, `StochasticProcessArray`, `JointStochasticProcess`).
//!
//! Ported from `reference/QuantLib/test-suite/hybridhestonhullwhiteprocess.cpp`.
//!
//! The analytic BSM-Hull-White, Heston-Hull-White and H1-HW engines are ported as
//! pricers in `rustingale_models::equity`. The C++ cases that need the Monte Carlo
//! or finite-difference Heston-Hull-White engines are in
//! `crates/rustingale-engines/tests/hybridhestonhullwhiteprocess.rs`; the stand-ins
//! here compare against closed-form Hull-White bond formulas and Monte Carlo path
//! expectations.

use rustingale_core::{OptionType, QL_EPSILON, Quote, Rate, Real, Result, SimpleQuote, Time};
use rustingale_math::randomnumbers::{PseudoRandom, SobolBrownianBridgeRsg};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_math::{Array, Matrix};
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::{StochasticProcess, StochasticProcess1D};
use rustingale_models::equity::HestonModel;
use rustingale_models::processes::{
    BatesProcess, BlackScholesMertonProcess, ForwardMeasureProcess1D,
    GeneralizedBlackScholesProcess, GjrGarchProcess, GsrProcess, HestonDiscretization,
    HestonProcess, HestonSLVProcess, HullWhiteForwardProcess, HybridHestonHullWhiteDiscretization,
    HybridHestonHullWhiteProcess, JointStochasticModel, JointStochasticProcess, MfStateProcess,
    StochasticProcessArray,
};
use rustingale_models::shortrate::HullWhite;
use rustingale_models::{
    AnalyticBsmHullWhitePricer, AnalyticH1HwPricer, AnalyticHestonHullWhitePricer,
    HestonOptionPricer,
};
use rustingale_termstructures::black_formula::{black_formula, black_formula_implied_std_dev};
use rustingale_termstructures::volatility::{BlackConstantVol, LocalConstantVol};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeGrid, TimeUnit};
use std::sync::{Arc, RwLock};

fn today_date() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat_rate(today: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, rate, dc).unwrap())
}

fn flat_vol(today: Date, vol: Real, dc: DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(Target::new()),
        vol,
        dc,
    ))
}

/// Closed-form Hull-White zero-bond option price (`HullWhite::discountBondOption`).
fn hw_discount_bond_option(
    rts: &dyn YieldTermStructure,
    a: Real,
    sigma: Real,
    option_type: OptionType,
    strike: Real,
    maturity: Time,
    bond_maturity: Time,
) -> Real {
    let b = if a.abs() < QL_EPSILON.sqrt() {
        bond_maturity - maturity
    } else {
        (1.0 - (-a * (bond_maturity - maturity)).exp()) / a
    };
    let v = if a < QL_EPSILON.sqrt() {
        sigma * b * maturity.sqrt()
    } else {
        sigma * b * (0.5 * (1.0 - (-2.0 * a * maturity).exp()) / a).sqrt()
    };
    let f = rts.discount_time(bond_maturity, true).unwrap();
    let k = rts.discount_time(maturity, true).unwrap() * strike;
    black_formula(option_type, k, f, v, 1.0, 0.0).unwrap()
}

/// Closed-form Hull-White zero-bond price $P(t, T, r_t)$.
fn hw_discount_bond(
    rts: &dyn YieldTermStructure,
    a: Real,
    sigma: Real,
    t: Time,
    t_mat: Time,
    r_t: Real,
) -> Real {
    let b_fn = |t1: Time, t2: Time| -> Real {
        if a.abs() < QL_EPSILON.sqrt() {
            t2 - t1
        } else {
            (1.0 - (-a * (t2 - t1)).exp()) / a
        }
    };
    let d1 = rts.discount_time(t, true).unwrap();
    let d2 = rts.discount_time(t_mat, true).unwrap();
    let fwd = rts
        .forward_rate_time(
            t,
            t,
            rustingale_core::Compounding::Continuous,
            rustingale_time::Frequency::NoFrequency,
            true,
        )
        .unwrap()
        .rate();
    let b_val = b_fn(t, t_mat);
    let temp = sigma * b_val;
    let a_val = (b_val * fwd - 0.25 * temp * temp * b_fn(0.0, 2.0 * t)).exp() * d2 / d1;
    a_val * (-b_val * r_t).exp()
}

/// Implied Black volatility of `price` for an option expiring at `t` on the given
/// forward and discount (C++: `VanillaOption::impliedVolatility` on a flat process).
fn implied_vol(
    option_type: OptionType,
    strike: Real,
    forward: Real,
    discount: Real,
    price: Real,
    t: Time,
) -> Real {
    black_formula_implied_std_dev(
        option_type,
        strike,
        forward,
        price,
        discount,
        0.0,
        None,
        1e-12,
        100,
    )
    .unwrap()
        / t.sqrt()
}

#[test]
fn test_bsm_hull_white_engine() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let maturity = today
        .checked_add_period(Period::new(20, TimeUnit::Years))
        .unwrap();

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let q_ts = flat_rate(today, 0.04, dc.clone());
    let r_ts = flat_rate(today, 0.0525, dc.clone());
    let process = Arc::new(GeneralizedBlackScholesProcess::new(
        Arc::clone(&spot),
        Arc::clone(&q_ts),
        Arc::clone(&r_ts),
        flat_vol(today, 0.25, dc.clone()),
    ));
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), 0.00883, 0.00526).unwrap());

    let df = r_ts.discount(maturity, false).unwrap();
    let fwd = spot.value().unwrap() * q_ts.discount(maturity, false).unwrap() / df;
    let t = dc.year_fraction(today, maturity);

    let tol = 1e-8;
    let corr = [-0.75, -0.25, 0.0, 0.25, 0.75];
    let expected_vol = [
        0.217064577,
        0.243995801,
        0.256402830,
        0.268236596,
        0.290461343,
    ];
    for (&rho, &expected) in corr.iter().zip(&expected_vol) {
        let pricer =
            AnalyticBsmHullWhitePricer::new(rho, Arc::clone(&process), Arc::clone(&hull_white));
        let npv = pricer.npv(OptionType::Call, fwd, maturity).unwrap();
        let implied = implied_vol(OptionType::Call, fwd, fwd, df, npv, t);
        assert!(
            (implied - expected).abs() <= tol,
            "rho={rho}: implied vol {implied}, expected {expected}"
        );
        let comp = black_formula(OptionType::Call, fwd, fwd, expected * t.sqrt(), df, 0.0).unwrap();
        assert!(
            ((comp - npv) / npv).abs() <= tol,
            "rho={rho}: NPV {npv}, Black at expected vol {comp}"
        );
        // C++ also compares delta, gamma, theta and vega with AnalyticEuropeanEngine
        // (Phase 6); with flat curves they are Black Greeks at the same total
        // variance, which the implied-volatility check already pins down.
        let total_vol = (pricer.total_variance(fwd, maturity).unwrap() / t).sqrt();
        assert!(
            (total_vol - expected).abs() <= tol,
            "rho={rho}: total vol {total_vol}"
        );
    }
}

/// Zero curves of the C++ comparison case: `r_i = 0.01 + 0.0002·e^{sin(i/4)}`,
/// `q_i = 0.02 + 0.0001·e^{sin(i/5)}` on yearly dates.
fn wiggly_curves(
    today: Date,
    dc: &DayCounter,
) -> (Arc<dyn YieldTermStructure>, Arc<dyn YieldTermStructure>) {
    let dates: Vec<Date> = (0..=40)
        .map(|i| {
            today
                .checked_add_period(Period::new(i, TimeUnit::Years))
                .unwrap()
        })
        .collect();
    let curve = |f: &dyn Fn(Real) -> Real| -> Arc<dyn YieldTermStructure> {
        let rates = (0..=40).map(|i| f(Real::from(i))).collect();
        Arc::new(ZeroCurve::new(dates.clone(), rates, dc.clone()).unwrap())
    };
    (
        curve(&|i| 0.01 + 0.0002 * (i / 4.0).sin().exp()),
        curve(&|i| 0.02 + 0.0001 * (i / 5.0).sin().exp()),
    )
}

#[test]
fn test_compare_bsm_hw_and_heston_hw() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let (r_ts, q_ts) = wiggly_curves(today, &dc);
    let vol = 0.25;

    let bsm_process = Arc::new(GeneralizedBlackScholesProcess::new(
        Arc::clone(&spot),
        Arc::clone(&q_ts),
        Arc::clone(&r_ts),
        flat_vol(today, vol, dc.clone()),
    ));
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        vol * vol,
        1.0,
        vol * vol,
        1e-4,
        0.0,
    ));
    let heston_model = Arc::new(RwLock::new(HestonModel::new(heston_process).unwrap()));
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), 0.01, 0.01).unwrap());

    let bsm_hw = AnalyticBsmHullWhitePricer::new(0.0, bsm_process, Arc::clone(&hull_white));
    let heston_hw = AnalyticHestonHullWhitePricer::new(heston_model, hull_white, 128);

    let tol = 1e-5;
    let strikes = [0.25, 0.5, 0.75, 0.8, 0.9, 1.0, 1.1, 1.2, 1.5, 2.0, 4.0];
    let maturities = [1, 2, 3, 5, 10, 15, 20, 25, 30];
    for option_type in [OptionType::Put, OptionType::Call] {
        for &moneyness in &strikes {
            for &years in &maturities {
                let maturity = today
                    .checked_add_period(Period::new(years, TimeUnit::Years))
                    .unwrap();
                let strike =
                    moneyness * spot.value().unwrap() * q_ts.discount(maturity, false).unwrap()
                        / r_ts.discount(maturity, false).unwrap();
                let tau = dc.year_fraction(today, maturity);
                let calculated = bsm_hw.npv(option_type, strike, maturity).unwrap();
                let expected = heston_hw.npv(option_type, strike, maturity, tau).unwrap();
                let diff = (calculated - expected).abs();
                assert!(
                    diff <= calculated * tol || diff <= tol,
                    "{option_type:?} strike {moneyness} maturity {years}y: BSM-HW {calculated}, Heston-HW {expected}"
                );
            }
        }
    }
}

#[test]
fn test_h1hw_pricing_engine() {
    // Grzelak, "Equity and Foreign Exchange Hybrid Models for Pricing Long-Maturity
    // Financial Derivatives" (PhD thesis)
    let today = Date::new(15, Month::July, 2012).unwrap();
    let exercise_date = Date::new(13, Month::July, 2022).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let (r, q, v0, theta, kappa_v, rho_sv, rho_sr, kappa_r, sigma_r) =
        (0.02, 0.0, 0.05, 0.05, 0.3, -0.30, 0.6, 0.01, 0.01);
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());
    let hull_white = Arc::new(HullWhite::new(Arc::clone(&r_ts), kappa_r, sigma_r).unwrap());

    let tau = dc.year_fraction(today, exercise_date);
    let df = r_ts.discount(exercise_date, false).unwrap();
    let fwd = s0.value().unwrap() * q_ts.discount(exercise_date, false).unwrap() / df;

    let tol = 0.0001;
    let strikes = [40.0, 80.0, 100.0, 120.0, 180.0];
    let cases = [
        (0.3, [0.267503, 0.235742, 0.228223, 0.223461, 0.217855]),
        (0.6, [0.263626, 0.211625, 0.199907, 0.193502, 0.190025]),
    ];
    for (sigma_v, expected) in cases {
        let heston = Arc::new(RwLock::new(
            HestonModel::new(Arc::new(HestonProcess::new(
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                Arc::clone(&s0),
                v0,
                kappa_v,
                theta,
                sigma_v,
                rho_sv,
            )))
            .unwrap(),
        ));
        let pricer = AnalyticH1HwPricer::new(heston, Arc::clone(&hull_white), rho_sr, 144).unwrap();
        for (&strike, &expected) in strikes.iter().zip(&expected) {
            let npv = pricer
                .npv(OptionType::Call, strike, exercise_date, tau)
                .unwrap();
            let implied = implied_vol(OptionType::Call, strike, fwd, df, npv, tau);
            assert!(
                (implied - expected).abs() <= tol,
                "sigma_v={sigma_v}, strike {strike}: H1-HW implied vol {implied}, expected {expected}"
            );
        }
    }
}

#[test]
fn test_h1hw_rejects_negative_equity_rate_correlation() {
    let today = today_date();
    let dc = DayCounter::new(Actual365Fixed::new());
    let r_ts = flat_rate(today, 0.02, dc.clone());
    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let heston = Arc::new(RwLock::new(
        HestonModel::new(Arc::new(HestonProcess::new(
            Arc::clone(&r_ts),
            flat_rate(today, 0.0, dc),
            s0,
            0.05,
            0.3,
            0.05,
            0.3,
            -0.3,
        )))
        .unwrap(),
    ));
    let hull_white = Arc::new(HullWhite::new(r_ts, 0.01, 0.01).unwrap());
    assert!(
        AnalyticH1HwPricer::new(Arc::clone(&heston), Arc::clone(&hull_white), -0.1, 144).is_err()
    );
    assert!(
        AnalyticH1HwPricer::with_gauss_lobatto(heston, hull_white, -0.1, 1e-8, 10_000).is_err()
    );
}

fn build_zero_bond_curve(
    today: Date,
    dc: &DayCounter,
) -> (Arc<dyn YieldTermStructure>, Vec<Time>, Date) {
    let mut dates = Vec::new();
    let mut times = Vec::new();
    let mut rates = Vec::new();

    dates.push(today);
    rates.push(0.02);
    times.push(0.0);
    for i in 120..240_i32 {
        let d = today
            .checked_add_period(Period::new(i, TimeUnit::Months))
            .unwrap();
        dates.push(d);
        rates.push(0.02 + 0.0002 * (Real::from(i) / 8.0).sin().exp());
        times.push(dc.year_fraction(today, d));
    }

    let maturity = dates
        .last()
        .unwrap()
        .checked_add_period(Period::new(10, TimeUnit::Years))
        .unwrap();
    dates.push(maturity);
    rates.push(0.04);
    times.push(dc.year_fraction(today, maturity));

    let ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates, rates, dc.clone()).unwrap());
    (ts, times, maturity)
}

#[test]
fn test_zero_bond_pricing() {
    let dc = DayCounter::new(Actual360::new());
    let today = today_date();
    let (ts, times, maturity) = build_zero_bond_curve(today, &dc);

    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let ds = flat_rate(today, 0.0, dc.clone());

    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&ts),
        ds,
        s0,
        0.02,
        1.0,
        0.2,
        0.5,
        -0.8,
    ));
    let mut hw_process = HullWhiteForwardProcess::new(Arc::clone(&ts), 0.05, 0.05).unwrap();
    hw_process.set_forward_measure_time(dc.year_fraction(today, maturity));
    let hw_process = Arc::new(hw_process);

    let joint_process = Arc::new(
        HybridHestonHullWhiteProcess::new(heston_process, Arc::clone(&hw_process), -0.4).unwrap(),
    );

    let grid = TimeGrid::from_mandatory_times(times[..times.len() - 1].iter().copied()).unwrap();
    let factors = joint_process.factors();
    let steps = grid.len() - 1;
    let rsg = SobolBrownianBridgeRsg::with_factors_and_steps(factors, steps).unwrap();
    let mut generator = MultiPathGenerator::new(
        Arc::clone(&joint_process) as Arc<dyn StochasticProcess>,
        &grid,
        rsg,
        false,
    )
    .unwrap();

    let m = 90_usize;
    let mut zero_stat = vec![GeneralStatistics::new(); m];
    let mut option_stat = vec![GeneralStatistics::new(); m];

    let nr_trials = 8191_usize;
    let option_tenor = 24_usize;
    let strike = 0.5;

    for _ in 0..nr_trials {
        let path = generator.next_path().unwrap();
        for j in 1..m {
            let t = grid[j];
            let big_t = grid[j + option_tenor];
            let states =
                Array::from_vec(vec![path.value[0][j], path.value[1][j], path.value[2][j]]);
            let zero_bond = 1.0 / joint_process.numeraire(t, &states).unwrap();
            let bond_val = hw_discount_bond(
                &*ts,
                hw_process.a(),
                hw_process.sigma(),
                t,
                big_t,
                states[2],
            );
            let zero_option = zero_bond * (bond_val - strike).max(0.0);

            zero_stat[j].add(zero_bond);
            option_stat[j].add(zero_option);
        }
    }

    for j in 1..m {
        let t = grid[j];
        let calculated = zero_stat[j].mean().unwrap();
        let expected = ts.discount_time(t, true).unwrap();
        assert!(
            (calculated - expected).abs() <= 0.03,
            "zero bond mismatch at t={t}: calculated={calculated}, expected={expected}"
        );

        let big_t = grid[j + option_tenor];
        let calculated_opt = option_stat[j].mean().unwrap();
        let expected_opt = hw_discount_bond_option(
            &*ts,
            hw_process.a(),
            hw_process.sigma(),
            OptionType::Call,
            strike,
            t,
            big_t,
        );
        assert!(
            (calculated_opt - expected_opt).abs() <= 0.0035,
            "zero bond option mismatch at t={t}, T={big_t}: calculated={calculated_opt}, expected={expected_opt}"
        );
    }
}

#[test]
fn test_mc_vanilla_pricing_bsm_hw_limit() {
    let dc = DayCounter::new(Actual360::new());
    let today = today_date();

    let mut dates = Vec::new();
    let mut rates = Vec::new();
    let mut div_rates = Vec::new();

    for i in 0..=40_i32 {
        dates.push(
            today
                .checked_add_period(Period::new(i, TimeUnit::Years))
                .unwrap(),
        );
        rates.push(0.03 + 0.0003 * (Real::from(i) / 4.0).sin().exp());
        div_rates.push(0.02 + 0.0001 * (Real::from(i) / 5.0).sin().exp());
    }

    let maturity = today
        .checked_add_period(Period::new(20, TimeUnit::Years))
        .unwrap();
    let t_mat = dc.year_fraction(today, maturity);

    let s0: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates.clone(), rates, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates, div_rates, dc.clone()).unwrap());

    let eta = 0.25;
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&s0),
        0.0625,
        0.5,
        0.0625,
        1e-5,
        0.3,
    ));
    let mut hw_process = HullWhiteForwardProcess::new(Arc::clone(&r_ts), 0.01, 0.01).unwrap();
    hw_process.set_forward_measure_time(t_mat);
    let hw_process = Arc::new(hw_process);

    let df = r_ts.discount_time(t_mat, true).unwrap();
    let strike = 100.0;

    let grid = TimeGrid::new(t_mat, 1).unwrap();
    let n_paths = 16_000_usize;
    let bsm_process = Arc::new(GeneralizedBlackScholesProcess::new(
        Arc::clone(&s0),
        Arc::clone(&q_ts),
        Arc::clone(&r_ts),
        flat_vol(today, eta, dc),
    ));
    let hull_white =
        Arc::new(HullWhite::new(Arc::clone(&r_ts), hw_process.a(), hw_process.sigma()).unwrap());

    for rho in [-0.9, -0.5, 0.0, 0.5, 0.9] {
        let joint_process = Arc::new(
            HybridHestonHullWhiteProcess::new(
                Arc::clone(&heston_process),
                Arc::clone(&hw_process),
                rho,
            )
            .unwrap(),
        );

        let rsg = PseudoRandom::make_sequence_generator(joint_process.factors(), 42).unwrap();
        let mut generator = MultiPathGenerator::new(
            Arc::clone(&joint_process) as Arc<dyn StochasticProcess>,
            &grid,
            rsg,
            false,
        )
        .unwrap();

        let mut stat = GeneralStatistics::new();
        for _ in 0..n_paths {
            let p1 = generator.next_path().unwrap();
            let s1 = p1.value[0][1];
            let payoff1 = df * (strike - s1).max(0.0);

            let p2 = generator.antithetic().unwrap();
            let s2 = p2.value[0][1];
            let payoff2 = df * (strike - s2).max(0.0);

            stat.add(f64::midpoint(payoff1, payoff2));
        }

        let calculated = stat.mean().unwrap();
        let error = stat.error_estimate().unwrap();
        let expected =
            AnalyticBsmHullWhitePricer::new(rho, Arc::clone(&bsm_process), Arc::clone(&hull_white))
                .npv(OptionType::Put, strike, maturity)
                .unwrap();

        assert!(
            (calculated - expected).abs() <= (3.5 * error).max(0.25),
            "BSM-HW vanilla price mismatch for rho={rho}: calc={calculated}, err={error}, exp={expected}"
        );
    }
}

#[test]
fn test_callable_equity_pricing() {
    let maturity = 7_usize;
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let q_ts = flat_rate(today, 0.04, dc.clone());
    let r_ts = flat_rate(today, 0.04, dc.clone());

    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        q_ts,
        Arc::clone(&spot),
        0.0625,
        1.0,
        0.24 * 0.24,
        1e-4,
        0.0,
    ));
    let mut hw_process = HullWhiteForwardProcess::new(r_ts, 0.00883, 0.00526).unwrap();
    let t_fwd = dc.year_fraction(
        today,
        today
            .checked_add_period(Period::new((maturity + 1) as i32, TimeUnit::Years))
            .unwrap(),
    );
    hw_process.set_forward_measure_time(t_fwd);
    let hw_process = Arc::new(hw_process);

    let joint_process =
        Arc::new(HybridHestonHullWhiteProcess::new(heston_process, hw_process, -0.4).unwrap());

    let times: Vec<Time> = (0..=maturity).map(|i| i as Time).collect();
    let grid = TimeGrid::from_mandatory_times(times).unwrap();

    let redemption: Vec<Real> = (0..maturity).map(|i| 1.07 + 0.03 * (i as Real)).collect();

    let seed = 42;
    let rsg =
        PseudoRandom::make_sequence_generator(joint_process.factors() * (grid.len() - 1), seed)
            .unwrap();
    let mut generator = MultiPathGenerator::new(
        Arc::clone(&joint_process) as Arc<dyn StochasticProcess>,
        &grid,
        rsg,
        false,
    )
    .unwrap();

    let mut stat = GeneralStatistics::new();
    let mut antithetic_payoff = 0.0;
    let nr_trials = 40_000_usize;
    let spot_val = spot.value().unwrap();

    for i in 0..nr_trials {
        let antithetic = (i % 2) != 0;
        let path = if antithetic {
            generator.antithetic().unwrap()
        } else {
            generator.next_path().unwrap()
        };

        let mut payoff = 0.0;
        for j in 1..=maturity {
            if path.value[0][j] > spot_val {
                let states =
                    Array::from_vec(vec![path.value[0][j], path.value[1][j], path.value[2][j]]);
                payoff = redemption[j - 1] / joint_process.numeraire(grid[j], &states).unwrap();
                break;
            } else if j == maturity {
                let states =
                    Array::from_vec(vec![path.value[0][j], path.value[1][j], path.value[2][j]]);
                payoff = 1.0 / joint_process.numeraire(grid[j], &states).unwrap();
            }
        }

        if antithetic {
            stat.add(f64::midpoint(antithetic_payoff, payoff));
        } else {
            antithetic_payoff = payoff;
        }
    }

    let expected = 0.938;
    let calculated = stat.mean().unwrap();
    let error = stat.error_estimate().unwrap();

    assert!(
        (expected - calculated).abs() <= 3.0 * error,
        "auto-callable equity price mismatch: calc={calculated}, err={error}, exp={expected}"
    );
}

struct SimpleJointModel;
impl JointStochasticModel for SimpleJointModel {
    fn numeraire(&self, _t: Time, _x: &Array) -> Result<Real> {
        Ok(1.0)
    }
    fn correlation_is_state_dependent(&self) -> bool {
        false
    }
    fn cross_model_correlation(&self, _t0: Time, _x0: &Array) -> Result<Matrix> {
        Ok(Matrix::zeros(2, 2))
    }
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_heston_bates_gjr_and_slv_smoke() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let r_ts = flat_rate(today, 0.05, dc.clone());
    let q_ts = flat_rate(today, 0.02, dc.clone());

    let heston_qe = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        0.04,
        1.5,
        0.04,
        0.3,
        -0.7,
    ));
    let dw2 = Array::from_vec(vec![0.1, -0.2]);
    let x0 = heston_qe.initial_values();
    let x1 = heston_qe.evolve(0.0, &x0, 0.1, &dw2).unwrap();
    assert!(x1[0] > 0.0 && x1[1] >= 0.0);

    let x0_ln = 100.0_f64.ln();
    let p_val = heston_qe.pdf(x0_ln, 0.04, 0.5, 1e-3).unwrap();
    assert!(p_val.is_finite() && p_val > 0.0, "p_val was {p_val}");

    let heston_bk = HestonProcess::with_discretization(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        0.04,
        1.5,
        0.04,
        0.3,
        -0.7,
        HestonDiscretization::BroadieKayaExactSchemeTrapezoidal,
    );
    assert_eq!(heston_bk.factors(), 3);
    let dw3 = Array::from_vec(vec![0.1, -0.2, 0.3]);
    let x_bk = heston_bk.evolve(0.0, &x0, 0.25, &dw3).unwrap();
    assert!(x_bk[0] > 0.0 && x_bk[1] > 0.0);

    let bates = BatesProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        0.04,
        1.5,
        0.04,
        0.3,
        -0.7,
        0.4,
        -0.05,
        0.2,
    );
    assert_eq!(bates.factors(), 4);
    let dw4 = Array::from_vec(vec![0.1, -0.2, 0.3, -0.1]);
    let x_bates = bates.evolve(0.0, &x0, 0.1, &dw4).unwrap();
    assert!(x_bates[0] > 0.0);

    let gjr = GjrGarchProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        0.04 / 252.0,
        2e-6,
        0.05,
        0.85,
        0.05,
        0.1,
    );
    let x_gjr = gjr.evolve(0.0, &gjr.initial_values(), 0.1, &dw2).unwrap();
    assert!(x_gjr[0] > 0.0);

    let lev: Arc<dyn rustingale_termstructures::volatility::LocalVolTermStructure> =
        Arc::new(LocalConstantVol::new(today, 1.0, dc));
    let slv = HestonSLVProcess::with_mixing_factor(Arc::clone(&heston_qe), lev, 0.8);
    let x_slv = slv.evolve(0.0, &slv.initial_values(), 0.1, &dw2).unwrap();
    assert!(x_slv[0] > 0.0 && x_slv[1] >= 0.0);

    let mut hw = HullWhiteForwardProcess::new(r_ts, 0.05, 0.01).unwrap();
    hw.set_forward_measure_time(5.0);
    let hybrid_euler = HybridHestonHullWhiteProcess::with_discretization(
        heston_qe,
        Arc::new(hw),
        0.2,
        HybridHestonHullWhiteDiscretization::Euler,
    )
    .unwrap();
    let x_hyb = hybrid_euler
        .evolve(0.0, &hybrid_euler.initial_values(), 0.1, &dw3)
        .unwrap();
    assert!(x_hyb[0] > 0.0);
}

#[test]
fn test_gsr_mf_composite_and_send_sync() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let r_ts = flat_rate(today, 0.05, dc.clone());
    let q_ts = flat_rate(today, 0.02, dc.clone());
    let dw2 = Array::from_vec(vec![0.1, -0.2]);

    let gsr = GsrProcess::with_defaults(
        Array::from_vec(vec![1.0, 2.0]),
        Array::from_vec(vec![0.01, 0.015, 0.02]),
        Array::from_vec(vec![0.05]),
    )
    .unwrap();
    assert!(gsr.variance(0.0, 0.0, 1.5) > 0.0);
    assert!(gsr.g(0.5, 2.0, 0.0).unwrap() > 0.0);

    let mf = MfStateProcess::new(
        0.01,
        Array::from_vec(vec![1.0, 2.0]),
        Array::from_vec(vec![1.0, 2.0, 3.0]),
    )
    .unwrap();
    assert!((mf.diffusion(1.0, 0.0) - 2.0).abs() < 1e-12);
    assert!((mf.variance(0.0, 0.0, 1.5) - 3.06070578669).abs() < 1e-9);

    let bsm1: Arc<dyn StochasticProcess1D> = Arc::new(
        BlackScholesMertonProcess::with_constant_vol(
            Arc::clone(&spot),
            Arc::clone(&q_ts),
            Arc::clone(&r_ts),
            flat_vol(today, 0.2, dc.clone()),
        )
        .unwrap(),
    );
    let bsm2: Arc<dyn StochasticProcess1D> = Arc::new(
        BlackScholesMertonProcess::with_constant_vol(
            Arc::clone(&spot),
            Arc::clone(&q_ts),
            Arc::clone(&r_ts),
            flat_vol(today, 0.25, dc),
        )
        .unwrap(),
    );
    let corr = Matrix::from_row_slice(2, 2, &[1.0, 0.5, 0.5, 1.0]);
    let arr = StochasticProcessArray::new(vec![bsm1, bsm2], &corr).unwrap();
    assert_eq!(arr.size(), 2);
    let arr_next = arr.evolve(0.0, &arr.initial_values(), 0.1, &dw2).unwrap();
    assert!(arr_next[0] > 0.0 && arr_next[1] > 0.0);

    let heston_qe = Arc::new(HestonProcess::new(
        r_ts, q_ts, spot, 0.04, 1.5, 0.04, 0.3, -0.7,
    ));
    let joint = JointStochasticProcess::new(
        vec![heston_qe as Arc<dyn StochasticProcess>],
        Arc::new(SimpleJointModel),
        None,
    )
    .unwrap();
    assert_eq!(joint.size(), 2);
    assert_eq!(joint.factors(), 2);
    let x_j = joint
        .evolve(0.0, &joint.initial_values(), 0.1, &dw2)
        .unwrap();
    assert!(x_j[0] > 0.0);

    assert_send_sync::<HestonProcess>();
    assert_send_sync::<BatesProcess>();
    assert_send_sync::<GjrGarchProcess>();
    assert_send_sync::<HestonSLVProcess>();
    assert_send_sync::<HybridHestonHullWhiteProcess>();
    assert_send_sync::<GsrProcess>();
    assert_send_sync::<MfStateProcess>();
    assert_send_sync::<StochasticProcessArray>();
    assert_send_sync::<JointStochasticProcess>();
}
