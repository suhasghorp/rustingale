//! Integration tests for GJR-GARCH equity stochastic-volatility model and Edgeworth pricer
//! (`GjrGarchModel`, `AnalyticGjrGarchPricer`, `GjrGarchProcess`).
//!
//! Ported from `reference/QuantLib/test-suite/gjrgarchmodel.cpp`.

use rustingale_core::constants::M_TWOPI;
use rustingale_core::{OptionType, Quote, Rate, Real, Result, SimpleQuote, Size, Volatility};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::optimization::{EndCriteria, Simplex};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::calibration::{CalibrationErrorType, CalibrationHelper, calibrate_model};
use rustingale_models::equity::{
    AnalyticGjrGarchPricer, GjrGarchModel, HestonModelHelper, HestonOptionPricer,
};
use rustingale_models::processes::{GjrGarchDiscretization, GjrGarchProcess};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::Target;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeGrid, TimeUnit};
use std::sync::{Arc, RwLock};

fn today_date() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat_rate(today: Date, r: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc).unwrap())
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "QuantLib testEngines multi-regime pricing comparison"
)]
fn test_engines() -> Result<()> {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let today = today_date();
    let risk_free_ts = flat_rate(today, 0.05, dc.clone());
    let dividend_ts = flat_rate(today, 0.0, dc.clone());

    let s0_val = 50.0;
    let omega = 2.0e-6;
    let alpha = 0.024;
    let beta = 0.93;
    let gamma = 0.059;
    let days_per_year = 365.0;
    let maturities = [90_i32, 180];
    let strikes = [35.0, 40.0, 45.0, 50.0, 55.0, 60.0];
    let lambdas = [0.0, 0.1, 0.2];

    #[rustfmt::skip]
    let analytic_ref: [[[Real; 6]; 2]; 3] = [
        [
            [15.4315, 10.5552, 5.9625, 2.3282, 0.5408, 0.0835],
            [15.8969, 11.2173, 6.9112, 3.4788, 1.3769, 0.4357],
        ],
        [
            [15.4556, 10.6929, 6.2381, 2.6831, 0.7822, 0.1738],
            [16.0587, 11.5338, 7.3170, 3.9074, 1.7279, 0.6568],
        ],
        [
            [15.8000, 11.2734, 7.0376, 3.6767, 1.5871, 0.5934],
            [16.9286, 12.3170, 8.0405, 4.6348, 2.3429, 1.0590],
        ],
    ];

    #[rustfmt::skip]
    let mc_ref: [[[Real; 6]; 2]; 3] = [
        [
            [15.4332, 10.5453, 5.9351, 2.3521, 0.5597, 0.0776],
            [15.8910, 11.1772, 6.8827, 3.5096, 1.4196, 0.4502],
        ],
        [
            [15.4580, 10.6433, 6.2019, 2.7513, 0.8374, 0.1706],
            [15.9884, 11.4139, 7.3103, 4.0497, 1.8862, 0.7322],
        ],
        [
            [15.6619, 11.1263, 7.0968, 3.9152, 1.8133, 0.7010],
            [16.5195, 12.3181, 8.6085, 5.5700, 3.3103, 1.8053],
        ],
    ];

    let cnd = CumulativeNormalDistribution::standard();
    let tolerance = 7.5e-2;

    for (k, &lambda) in lambdas.iter().enumerate() {
        let m1 = beta
            + (alpha + gamma * cnd.value(lambda)) * (1.0 + lambda * lambda)
            + gamma * lambda * (-0.5 * lambda * lambda).exp() / M_TWOPI.sqrt();
        let v0 = omega / (1.0 - m1);
        let q: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0_val));
        let process = Arc::new(GjrGarchProcess::with_discretization(
            Arc::clone(&risk_free_ts),
            Arc::clone(&dividend_ts),
            q,
            v0,
            omega,
            alpha,
            beta,
            gamma,
            lambda,
            days_per_year,
            GjrGarchDiscretization::FullTruncation,
        ));
        let model = Arc::new(RwLock::new(GjrGarchModel::new(Arc::clone(&process))?));
        let pricer = AnalyticGjrGarchPricer::new(model);

        for (i, &mat_days) in maturities.iter().enumerate() {
            let ex_date = today.checked_add_days(mat_days)?;
            let tau = dc.year_fraction(today, ex_date);
            let df = (-0.05 * tau).exp();
            let expected_analytic: Vec<Real> = strikes
                .iter()
                .map(|&strike| pricer.npv(OptionType::Call, strike, ex_date, tau))
                .collect::<Result<Vec<Real>>>()?;

            for (j, &exp_a) in expected_analytic.iter().enumerate() {
                assert!(
                    (exp_a - analytic_ref[k][i][j]).abs() <= 2.0 * tolerance,
                    "Analytic GJR-GARCH k={k} i={i} j={j}: got={exp_a}, ref={}",
                    analytic_ref[k][i][j]
                );
            }

            let steps = ((20.0 * tau).round() as Size).max(1);
            let grid = TimeGrid::new(tau, steps)?;
            let rsg = PseudoRandom::make_sequence_generator(process.factors() * steps, 1234)?;
            let mut generator = MultiPathGenerator::new(
                Arc::clone(&process) as Arc<dyn StochasticProcess>,
                &grid,
                rsg,
                false,
            )?;

            let mut stats: Vec<GeneralStatistics> = (0..strikes.len())
                .map(|_| GeneralStatistics::new())
                .collect();
            let mc_tol = 0.02;
            for s in 0..80_000_usize {
                let path = generator.next_path()?;
                let s_t = path.value[0][steps];
                for (j, &strike) in strikes.iter().enumerate() {
                    stats[j].add((s_t - strike).max(0.0) * df);
                }
                if s >= 1024
                    && s % 512 == 0
                    && stats
                        .iter()
                        .all(|st| st.error_estimate().unwrap_or(Real::INFINITY) < mc_tol)
                {
                    break;
                }
            }
            for (j, st) in stats.iter().enumerate() {
                let calc_mc = st.mean()?;
                assert!(
                    (calc_mc - mc_ref[k][i][j]).abs() <= 2.0 * tolerance,
                    "MC GJR-GARCH k={k} i={i} j={j}: got={calc_mc}, ref={}",
                    mc_ref[k][i][j]
                );
            }
        }
    }
    Ok(())
}

#[test]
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

    let omega = 2.0e-6;
    let alpha = 0.024;
    let beta = 0.93;
    let gamma = 0.059;
    let lambda = 0.1;
    let days_per_year = 365.0;
    let cnd = CumulativeNormalDistribution::standard();
    let m1 = beta
        + (alpha + gamma * cnd.value(lambda)) * (1.0 + lambda * lambda)
        + gamma * lambda * (-0.5 * lambda * lambda).exp() / M_TWOPI.sqrt();
    let v0 = omega / (1.0 - m1);

    let process = Arc::new(GjrGarchProcess::with_discretization(
        Arc::clone(&risk_free_ts),
        Arc::clone(&dividend_ts),
        s0,
        v0,
        omega,
        alpha,
        beta,
        gamma,
        lambda,
        days_per_year,
        GjrGarchDiscretization::FullTruncation,
    ));
    let mut model = Arc::new(RwLock::new(GjrGarchModel::new(process)?));
    let pricer: Arc<dyn HestonOptionPricer> =
        Arc::new(AnalyticGjrGarchPricer::new(Arc::clone(&model)));

    let mut options = Vec::with_capacity(21);
    for (s, &k) in strike.iter().enumerate().take(10).skip(3) {
        for (m, &tm) in t.iter().enumerate().take(3) {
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
            .with_pricer(Arc::clone(&pricer));
            options.push(helper);
        }
    }

    let mut om = Simplex::new(0.05);
    let ec = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8))?;
    calibrate_model(&mut model, &mut options, &mut om, &ec, None, &[], &[])?;

    let mut sse = 0.0;
    for opt in &mut options {
        let diff = opt.calibration_error()? * 100.0;
        sse += diff * diff;
    }
    assert!(sse < 15.0, "GJR-GARCH DAX calibration SSE={sse} >= 15.0");

    Ok(())
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_gjr_garch_send_sync() {
    assert_send_sync::<GjrGarchModel>();
    assert_send_sync::<AnalyticGjrGarchPricer>();
}
