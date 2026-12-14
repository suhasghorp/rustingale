//! Integration tests for `AndreasenHugeVolatilityInterpl`, `AndreasenHugeVolatilityAdapter`,
//! and `AndreasenHugeLocalVolAdapter`, matching
//! `reference/QuantLib/test-suite/andreasenhugevolatilityinterpl.cpp`.

use rustingale_core::{
    OptionType, PlainVanillaPayoff, Quote, Real, SimpleQuote, Size, Time, Volatility,
};
use rustingale_engines::{
    AnalyticHestonEngine, FdBlackScholesBarrierEngine, FdBlackScholesVanillaEngine,
};
use rustingale_instruments::{BarrierOption, BarrierType, PricingEngine, VanillaOption};
use rustingale_math::optimization::{Bfgs, LevenbergMarquardt, OptimizationMethod, Simplex};
use rustingale_models::equity::{
    AnalyticHestonPricer, ComplexLogFormula, FourierIntegration, HestonBlackVolSurface, HestonModel,
};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::black_formula::black_formula_implied_std_dev_li_rs;
use rustingale_termstructures::volatility::andreasen_huge::{
    AndreasenHugeCalibrationOption, AndreasenHugeCalibrationType, AndreasenHugeConfig,
    AndreasenHugeInterpolationType, AndreasenHugeLocalVolAdapter, AndreasenHugeVolatilityAdapter,
    AndreasenHugeVolatilityInterpl,
};
use rustingale_termstructures::volatility::local_vol::LocalVolTermStructure;
use rustingale_termstructures::volatility::smiles::sabr_volatility;
use rustingale_termstructures::volatility::{BlackVolTermStructure, VolatilityType};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeUnit};
use std::sync::{Arc, Mutex, RwLock};

const LOCAL_VOL: FdmBlackScholesVolatility = FdmBlackScholesVolatility::Local {
    illegal_local_vol_overwrite: None,
};

struct CalibrationData {
    spot: Arc<dyn Quote>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    calibration_set: Vec<AndreasenHugeCalibrationOption>,
}

struct CalibrationResults {
    calibration_type: AndreasenHugeCalibrationType,
    interpolation_type: AndreasenHugeInterpolationType,
    max_error: Real,
    avg_error: Real,
    lv_max_error: Real,
    lv_avg_error: Real,
}

const AH_EXAMPLE_MATURITY_TIMES: [Real; 12] = [
    0.025, 0.101, 0.197, 0.274, 0.523, 0.772, 1.769, 2.267, 2.784, 3.781, 4.778, 5.774,
];

#[rustfmt::skip]
const AH_EXAMPLE_RAW: [[Real; 13]; 29] = [
    [0.5131, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3366, 0.3291, 0.0000, 0.0000],
    [0.5864, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3178, 0.3129, 0.3008, 0.0000],
    [0.6597, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.3019, 0.2976, 0.2975, 0.0000],
    [0.7330, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.2863, 0.2848, 0.2848, 0.0000],
    [0.7697, 0.0000, 0.0000, 0.0000, 0.3262, 0.3079, 0.3001, 0.2843, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.8063, 0.0000, 0.0000, 0.0000, 0.3058, 0.2936, 0.2876, 0.2753, 0.2713, 0.2711, 0.2711, 0.2722, 0.2809],
    [0.8430, 0.0000, 0.0000, 0.0000, 0.2887, 0.2798, 0.2750, 0.2666, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.8613, 0.3365, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.8796, 0.3216, 0.2906, 0.2764, 0.2717, 0.2663, 0.2637, 0.2575, 0.2555, 0.2580, 0.2585, 0.2611, 0.2693],
    [0.8979, 0.3043, 0.2797, 0.2672, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.9163, 0.2880, 0.2690, 0.2578, 0.2557, 0.2531, 0.2519, 0.2497, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.9346, 0.2724, 0.2590, 0.2489, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.9529, 0.2586, 0.2488, 0.2405, 0.2407, 0.2404, 0.2411, 0.2418, 0.2410, 0.2448, 0.2469, 0.2501, 0.2584],
    [0.9712, 0.2466, 0.2390, 0.2329, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [0.9896, 0.2358, 0.2300, 0.2253, 0.2269, 0.2284, 0.2299, 0.2347, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.0079, 0.2247, 0.2213, 0.2184, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.0262, 0.2159, 0.2140, 0.2123, 0.2142, 0.2173, 0.2198, 0.2283, 0.2275, 0.2322, 0.2384, 0.2392, 0.2486],
    [1.0445, 0.2091, 0.2076, 0.2069, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.0629, 0.2056, 0.2024, 0.2025, 0.2039, 0.2074, 0.2104, 0.2213, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.0812, 0.2045, 0.1982, 0.1984, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.0995, 0.2025, 0.1959, 0.1944, 0.1962, 0.1988, 0.2022, 0.2151, 0.2161, 0.2219, 0.2269, 0.2305, 0.2399],
    [1.1178, 0.1933, 0.1929, 0.1920, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.1362, 0.0000, 0.0000, 0.0000, 0.1902, 0.1914, 0.1950, 0.2091, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.1728, 0.0000, 0.0000, 0.0000, 0.1885, 0.1854, 0.1888, 0.2039, 0.2058, 0.2122, 0.2186, 0.2223, 0.2321],
    [1.2095, 0.0000, 0.0000, 0.0000, 0.1867, 0.1811, 0.1839, 0.1990, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000],
    [1.2461, 0.0000, 0.0000, 0.0000, 0.1871, 0.1785, 0.1793, 0.1945, 0.0000, 0.2054, 0.2103, 0.2164, 0.2251],
    [1.3194, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.1988, 0.2054, 0.2105, 0.2190],
    [1.3927, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.1930, 0.2002, 0.2054, 0.2135],
    [1.4660, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.0000, 0.1849, 0.1964, 0.2012, 0.0000],
];

fn andreasen_huge_example_data() -> CalibrationData {
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(2772.7));
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(1, Month::March, 2010).unwrap();
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.0, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.0, dc).unwrap());

    let s0 = spot.value().unwrap();
    let mut calibration_set = Vec::new();
    for row in &AH_EXAMPLE_RAW {
        let strike = s0 * row[0];
        for j in 1..13 {
            if row[j] > f64::EPSILON {
                let maturity = today + (365.0 * AH_EXAMPLE_MATURITY_TIMES[j - 1]) as i32;
                let opt_type = if strike < s0 {
                    OptionType::Put
                } else {
                    OptionType::Call
                };
                calibration_set.push(AndreasenHugeCalibrationOption::new(
                    opt_type, strike, maturity, row[j],
                ));
            }
        }
    }

    CalibrationData {
        spot,
        r_ts,
        q_ts,
        calibration_set,
    }
}

fn run_calibration_test(data: &CalibrationData, expected: &CalibrationResults) {
    let dc = data.r_ts.day_counter().clone();
    let today = data.r_ts.reference_date();

    let cfg = AndreasenHugeConfig {
        interpolation_type: expected.interpolation_type,
        calibration_type: expected.calibration_type,
        ..Default::default()
    };

    let interpl = Arc::new(
        AndreasenHugeVolatilityInterpl::with_config(
            data.calibration_set.clone(),
            Arc::clone(&data.spot),
            Arc::clone(&data.r_ts),
            Arc::clone(&data.q_ts),
            cfg,
        )
        .unwrap(),
    );

    let (_min_err, max_err, avg_err) = interpl.calibration_error().unwrap();
    assert!(
        max_err <= expected.max_error && avg_err <= expected.avg_error,
        "max_err={max_err} (expected <= {}), avg_err={avg_err} (expected <= {})",
        expected.max_error,
        expected.avg_error
    );

    let vol_adapter = AndreasenHugeVolatilityAdapter::new(Arc::clone(&interpl), 1e-12);

    let tol = (1.01 * max_err).max(1e-10);
    for opt in &data.calibration_set {
        let t = dc.year_fraction(today, opt.expiry);
        let expected_vol = opt.volatility.value().unwrap();
        let calc_vol = vol_adapter.black_vol_time(t, opt.strike, true).unwrap();
        let diff = (expected_vol - calc_vol).abs();
        assert!(
            diff <= tol,
            "t={t}, k={}: calc={calc_vol} vs exp={expected_vol} (diff={diff}, tol={tol})",
            opt.strike
        );
    }
    check_local_vol_repricing(data, expected, &interpl, vol_adapter);
}

/// Prices the options with the local volatilities and compares the implied
/// volatilities of these prices with those calibrated to.
fn check_local_vol_repricing(
    data: &CalibrationData,
    expected: &CalibrationResults,
    interpl: &Arc<AndreasenHugeVolatilityInterpl>,
    vol_adapter: AndreasenHugeVolatilityAdapter,
) {
    let dc = data.r_ts.day_counter();
    let today = data.r_ts.reference_date();
    let process = Arc::new(GeneralizedBlackScholesProcess::with_local_vol(
        Arc::clone(&data.spot),
        Arc::clone(&data.q_ts),
        Arc::clone(&data.r_ts),
        Arc::new(vol_adapter),
        Arc::new(AndreasenHugeLocalVolAdapter::new(Arc::clone(interpl))),
    ));
    let errors: Vec<Real> = data
        .calibration_set
        .iter()
        .map(|target| {
            let t = dc.year_fraction(today, target.expiry);
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "a small positive number of steps"
            )]
            let t_grid = ((100.0 * t) as Size).max(30);
            let price = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
                .with_t_grid(t_grid)
                .with_x_grid(200)
                .with_volatility(LOCAL_VOL)
                .calculate(&VanillaOption::european(
                    PlainVanillaPayoff::new(target.option_type, target.strike),
                    target.expiry,
                ))
                .unwrap()
                .value;
            let vol = implied_vol(data, target, t, price);
            (vol - target.volatility.value().unwrap()).abs()
        })
        .collect();
    let largest = errors.iter().copied().fold(0.0, Real::max);
    let average = errors.iter().sum::<Real>() / errors.len() as Real;
    assert!(
        largest <= expected.lv_max_error,
        "largest local-volatility error {largest}"
    );
    // C++ compares the average *calibration* error with this bound
    assert!(
        average <= expected.lv_avg_error,
        "average local-volatility error {average}"
    );
}

/// The volatility at which the Black formula gives `price` at time `t`.
fn implied_vol(
    data: &CalibrationData,
    option: &AndreasenHugeCalibrationOption,
    t: Time,
    price: Real,
) -> Volatility {
    let discount = data.r_ts.discount_time(t, false).unwrap();
    let forward =
        data.spot.value().unwrap() * data.q_ts.discount_time(t, false).unwrap() / discount;
    black_formula_implied_std_dev_li_rs(
        option.option_type,
        option.strike,
        forward,
        price,
        discount,
        0.0,
        None,
        1.0,
        1e-12,
        100,
    )
    .unwrap()
        / t.sqrt()
}

fn borovkova_example_data() -> CalibrationData {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(4, Month::January, 2018).unwrap();
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.025, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.085, dc.clone()).unwrap());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let (b1, b2, b3, b4, b5) = (0.35, 0.03, 0.005, -0.02, -0.005);
    let strikes = [35.0, 50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 300.0];
    let months = [1_i32, 3, 6, 9, 12, 15, 18, 24];

    let mut calibration_set = Vec::new();
    for &strike in &strikes {
        for &m in &months {
            let maturity = today + Period::new(m, TimeUnit::Months);
            let t = dc.year_fraction(today, maturity);
            let fwd = spot.value().unwrap() * q_ts.discount_time(t, true).unwrap()
                / r_ts.discount_time(t, true).unwrap();
            let mn = (fwd / strike).ln() / t.sqrt();
            let vol = b1 + b2 * mn + b3 * mn * mn + b4 * t + b5 * mn * t;
            if mn.abs() < 3.71 * vol {
                calibration_set.push(AndreasenHugeCalibrationOption::new(
                    OptionType::Call,
                    strike,
                    maturity,
                    vol,
                ));
            }
        }
    }

    CalibrationData {
        spot,
        r_ts,
        q_ts,
        calibration_set,
    }
}

fn arbitrage_data() -> CalibrationData {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(4, Month::January, 2018).unwrap();
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.13, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.03, dc).unwrap());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let strikes = [100.0, 100.0, 100.0, 150.0];
    let maturities = [1_i32, 3, 6, 6];
    let vols = [0.25, 0.35, 0.05, 0.35];

    let calibration_set = strikes
        .iter()
        .zip(maturities.iter())
        .zip(vols.iter())
        .map(|((&k, &m), &v)| {
            AndreasenHugeCalibrationOption::new(
                OptionType::Call,
                k,
                today + Period::new(m, TimeUnit::Months),
                v,
            )
        })
        .collect();

    CalibrationData {
        spot,
        r_ts,
        q_ts,
        calibration_set,
    }
}

fn sabr_data() -> (CalibrationData, [Real; 6]) {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(4, Month::January, 2018).unwrap();
    let (alpha, beta, nu, rho, forward, years) = (0.15, 0.8, 0.5, -0.48, 0.03, 20);
    let maturity_date = today + Period::new(years, TimeUnit::Years);
    let maturity = dc.year_fraction(today, maturity_date);

    let strikes = [0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06];
    let mut calibration_set = Vec::new();
    for &k in &strikes {
        let vol = sabr_volatility(
            k,
            forward,
            maturity,
            alpha,
            beta,
            nu,
            rho,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap();
        calibration_set.push(AndreasenHugeCalibrationOption::new(
            OptionType::Call,
            k,
            maturity_date,
            vol,
        ));
    }

    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, forward, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, forward, dc).unwrap());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(forward));

    (
        CalibrationData {
            spot,
            r_ts,
            q_ts,
            calibration_set,
        },
        [alpha, beta, nu, rho, forward, maturity],
    )
}

#[test]
fn test_andreasen_huge_put() {
    let data = andreasen_huge_example_data();
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::Put,
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        max_error: 0.0015,
        avg_error: 0.00035,
        lv_max_error: 0.0020,
        lv_avg_error: 0.00035,
    };
    run_calibration_test(&data, &expected);
}

#[test]
fn test_andreasen_huge_call() {
    let data = andreasen_huge_example_data();
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::Call,
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        max_error: 0.0015,
        avg_error: 0.00035,
        lv_max_error: 0.0015,
        lv_avg_error: 0.00035,
    };
    run_calibration_test(&data, &expected);
}

#[test]
fn test_andreasen_huge_call_put() {
    let data = andreasen_huge_example_data();
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        max_error: 0.0015,
        avg_error: 0.00035,
        lv_max_error: 0.0015,
        lv_avg_error: 0.00035,
    };
    run_calibration_test(&data, &expected);
}

#[test]
fn test_linear_interpolation() {
    let data = andreasen_huge_example_data();
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        interpolation_type: AndreasenHugeInterpolationType::Linear,
        max_error: 0.0020,
        avg_error: 0.00015,
        lv_max_error: 0.0040,
        lv_avg_error: 0.00035,
    };
    run_calibration_test(&data, &expected);
}

#[test]
fn test_piecewise_constant_interpolation() {
    let data = andreasen_huge_example_data();
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        interpolation_type: AndreasenHugeInterpolationType::PiecewiseConstant,
        max_error: 0.0025,
        avg_error: 0.00025,
        lv_max_error: 0.0040,
        // 0.000489 in C++ too, which asks for 0.00035 and doesn't check it
        lv_avg_error: 0.0005,
    };
    run_calibration_test(&data, &expected);
}

fn heston_model(
    spot: &Arc<dyn Quote>,
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    variance: Real,
) -> Arc<RwLock<HestonModel>> {
    let process = HestonProcess::new(
        Arc::clone(r_ts),
        Arc::clone(q_ts),
        Arc::clone(spot),
        variance,
        2.0,
        variance,
        0.4,
        -0.75,
    );
    Arc::new(RwLock::new(HestonModel::new(Arc::new(process)).unwrap()))
}

#[test]
fn test_time_dependent_interest_rates() {
    let orig_data = andreasen_huge_example_data();
    let dc = orig_data.r_ts.day_counter().clone();
    let today = orig_data.r_ts.reference_date();

    let r = vec![0.0167, 0.023, 0.03234, 0.034, 0.038, 0.042, 0.047, 0.053];
    let q = vec![0.01, 0.011, 0.013, 0.014, 0.02, 0.025, 0.067, 0.072];
    let dates = vec![
        today,
        today + 41,
        today + 75,
        today + 165,
        today + 256,
        today + 345,
        today + 524,
        today + 2190,
    ];

    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(ZeroCurve::new(dates.clone(), r, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> = Arc::new(ZeroCurve::new(dates, q, dc).unwrap());

    let heston = AnalyticHestonEngine::with_pricer(
        AnalyticHestonPricer::with_formula(
            heston_model(&orig_data.spot, &r_ts, &q_ts, 0.09),
            ComplexLogFormula::AndersenPiterbarg,
            FourierIntegration::DiscreteTrapezoid(128),
            1e-25,
            -0.5,
        )
        .unwrap(),
    );
    let mut ir_data = CalibrationData {
        spot: orig_data.spot,
        r_ts,
        q_ts,
        calibration_set: Vec::new(),
    };
    for option in orig_data.calibration_set {
        let t = ir_data
            .r_ts
            .day_counter()
            .year_fraction(today, option.expiry);
        let payoff = PlainVanillaPayoff::new(option.option_type, option.strike);
        let price = heston
            .calculate(&VanillaOption::european(payoff, option.expiry))
            .unwrap()
            .value;
        let vol = implied_vol(&ir_data, &option, t, price);
        ir_data
            .calibration_set
            .push(AndreasenHugeCalibrationOption::new(
                option.option_type,
                option.strike,
                option.expiry,
                vol,
            ));
    }
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::CallPut,
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        max_error: 0.0020,
        avg_error: 0.0003,
        lv_max_error: 0.0020,
        lv_avg_error: 0.0004,
    };
    run_calibration_test(&ir_data, &expected);
}

#[test]
fn test_single_option_calibration() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(4, Month::January, 2018).unwrap();
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.025, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.085, dc).unwrap());

    let strike = 10.0;
    let vol = 0.3;
    let maturity = today + Period::new(1, TimeUnit::Years);
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(strike));
    let calibration_set = vec![AndreasenHugeCalibrationOption::new(
        OptionType::Call,
        strike,
        maturity,
        vol,
    )];

    for &interp in &[
        AndreasenHugeInterpolationType::Linear,
        AndreasenHugeInterpolationType::CubicSpline,
        AndreasenHugeInterpolationType::PiecewiseConstant,
    ] {
        for &cal_type in &[
            AndreasenHugeCalibrationType::Put,
            AndreasenHugeCalibrationType::Call,
            AndreasenHugeCalibrationType::CallPut,
        ] {
            let cfg = AndreasenHugeConfig {
                interpolation_type: interp,
                calibration_type: cal_type,
                n_grid_points: 50,
                ..Default::default()
            };
            let ah = Arc::new(
                AndreasenHugeVolatilityInterpl::with_config(
                    calibration_set.clone(),
                    Arc::clone(&spot),
                    Arc::clone(&r_ts),
                    Arc::clone(&q_ts),
                    cfg,
                )
                .unwrap(),
            );
            let adapter = AndreasenHugeVolatilityAdapter::new(ah, 1e-6);
            let calculated = adapter.black_vol(maturity, strike, false).unwrap();
            assert!(
                (calculated - vol).abs() <= 1e-4,
                "single option mismatch: {calculated} vs {vol}"
            );
        }
    }
}

#[test]
fn test_arbitrage_free() {
    for data in [borovkova_example_data(), arbitrage_data()] {
        let dc = data.r_ts.day_counter().clone();
        let today = data.r_ts.reference_date();
        let cfg = AndreasenHugeConfig {
            interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
            calibration_type: AndreasenHugeCalibrationType::CallPut,
            n_grid_points: 5000,
            ..Default::default()
        };
        let ah = Arc::new(
            AndreasenHugeVolatilityInterpl::with_config(
                data.calibration_set,
                Arc::clone(&data.spot),
                Arc::clone(&data.r_ts),
                Arc::clone(&data.q_ts),
                cfg,
            )
            .unwrap(),
        );
        let adapter = AndreasenHugeVolatilityAdapter::new(ah, 1e-6);

        let mut m = -0.7_f64;
        while m < 0.7 {
            for weeks in 6..52 {
                let maturity_date = today + Period::new(weeks, TimeUnit::Weeks);
                let t = dc.year_fraction(today, maturity_date);
                let fwd = data.spot.value().unwrap() * data.q_ts.discount_time(t, true).unwrap()
                    / data.r_ts.discount_time(t, true).unwrap();

                let eps = 0.025_f64;
                let k = fwd * m.exp();
                let km = fwd * (m - eps).exp();
                let kp = fwd * (m + eps).exp();

                let w = adapter.black_variance_time(t, k, true).unwrap();
                let w_p = adapter.black_variance_time(t, kp, true).unwrap();
                let w_m = adapter.black_variance_time(t, km, true).unwrap();

                let w1 = (w_p - w_m) / (2.0 * eps);
                let w2 = (w_p + w_m - 2.0 * w) / (eps * eps);
                let g_k = (1.0 - m * w1 / (2.0 * w)).powi(2) - w1 * w1 / 4.0 * (1.0 / w + 0.25)
                    + 0.5 * w2;
                assert!(g_k >= 0.0, "g_k >= 0 failed: m={m}, t={t}, g_k={g_k}");

                let delta_t = 1.0 / 365.0;
                let fwd_pt = data.spot.value().unwrap()
                    * data.q_ts.discount_time(t + delta_t, true).unwrap()
                    / data.r_ts.discount_time(t + delta_t, true).unwrap();
                let k_pt = fwd_pt * m.exp();
                let w_pt = adapter
                    .black_variance_time(t + delta_t, k_pt, true)
                    .unwrap();
                let w_t = (w_pt - w) / delta_t;
                assert!(w_t >= -1e-8, "w_t >= 0 failed: m={m}, t={t}, w_t={w_t}");
            }
            m += 0.05;
        }
    }
}

#[test]
fn test_peter_and_fabiens_example() {
    let (data, p) = sabr_data();
    let ah = Arc::new(
        AndreasenHugeVolatilityInterpl::new(data.calibration_set, data.spot, data.r_ts, data.q_ts)
            .unwrap(),
    );
    let vol_adapter = AndreasenHugeVolatilityAdapter::new(ah, 1e-6);

    let (alpha, beta, nu, rho, forward, maturity) = (p[0], p[1], p[2], p[3], p[4], p[5]);
    let mut strike = 0.02;
    while strike < 0.06 {
        let sabr_vol = sabr_volatility(
            strike,
            forward,
            maturity,
            alpha,
            beta,
            nu,
            rho,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap();
        let ah_vol = vol_adapter.black_vol_time(maturity, strike, true).unwrap();
        assert!(ah_vol.is_finite());
        assert!(
            (sabr_vol - ah_vol).abs() <= 0.005,
            "k={strike}: sabr={sabr_vol} vs ah={ah_vol}"
        );
        strike += 0.001;
    }
}

#[test]
fn test_different_optimizers() {
    let (data, _) = sabr_data();
    let methods: Vec<Arc<Mutex<dyn OptimizationMethod>>> = vec![
        Arc::new(Mutex::new(LevenbergMarquardt::default())),
        Arc::new(Mutex::new(Bfgs::default())),
        Arc::new(Mutex::new(Simplex::new(0.2))),
    ];

    for method in methods {
        let cfg = AndreasenHugeConfig {
            interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
            calibration_type: AndreasenHugeCalibrationType::Call,
            n_grid_points: 400,
            optimization_method: Some(method),
            ..Default::default()
        };
        let ah = AndreasenHugeVolatilityInterpl::with_config(
            data.calibration_set.clone(),
            Arc::clone(&data.spot),
            Arc::clone(&data.r_ts),
            Arc::clone(&data.q_ts),
            cfg,
        )
        .unwrap();
        let avg_error = ah.calibration_error().unwrap().2;
        assert!(
            avg_error.is_finite() && avg_error <= 0.0001,
            "avg_error={avg_error}"
        );
    }
}

#[test]
fn test_moving_reference_date() {
    let today = Date::new(4, Month::January, 2018).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let maturity = today + Period::new(1, TimeUnit::Months);
    let s0 = 100.0;
    let implied_vol = 0.2;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let calibration_set = vec![AndreasenHugeCalibrationOption::new(
        OptionType::Call,
        s0,
        maturity,
        implied_vol,
    )];
    let tol = 1e-8;

    let ts1: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, 0.04, dc.clone()).unwrap());
    let ah1 = Arc::new(
        AndreasenHugeVolatilityInterpl::new(
            calibration_set.clone(),
            Arc::clone(&spot),
            Arc::clone(&ts1),
            ts1,
        )
        .unwrap(),
    );
    let vol_adapter1 = AndreasenHugeVolatilityAdapter::new(Arc::clone(&ah1), tol);
    let lv_adapter1 = AndreasenHugeLocalVolAdapter::new(ah1);
    assert_eq!(vol_adapter1.reference_date(), today);
    assert_eq!(lv_adapter1.reference_date(), today);

    let mod_today = Date::new(15, Month::January, 2018).unwrap();
    let ts2: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(mod_today, 0.04, dc).unwrap());
    let ah2 = Arc::new(
        AndreasenHugeVolatilityInterpl::new(calibration_set, spot, Arc::clone(&ts2), ts2).unwrap(),
    );
    let vol_adapter2 = AndreasenHugeVolatilityAdapter::new(Arc::clone(&ah2), tol);
    let lv_adapter2 = AndreasenHugeLocalVolAdapter::new(ah2);
    assert_eq!(vol_adapter2.reference_date(), mod_today);
    assert_eq!(lv_adapter2.reference_date(), mod_today);

    let mod_vol = vol_adapter2.black_vol(maturity, s0, true).unwrap();
    assert!((mod_vol - implied_vol).abs() <= 10.0 * tol);
}

#[test]
fn test_flat_vol_calibration() {
    let ref_date = Date::new(1, Month::November, 2019).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());

    let expiries = [
        ref_date + Period::new(1, TimeUnit::Months),
        ref_date + Period::new(3, TimeUnit::Months),
        ref_date + Period::new(6, TimeUnit::Months),
        ref_date + Period::new(9, TimeUnit::Months),
        ref_date + Period::new(1, TimeUnit::Years),
        ref_date + Period::new(2, TimeUnit::Years),
        ref_date + Period::new(3, TimeUnit::Years),
        ref_date + Period::new(4, TimeUnit::Years),
        ref_date + Period::new(5, TimeUnit::Years),
        ref_date + Period::new(7, TimeUnit::Years),
        ref_date + Period::new(10, TimeUnit::Years),
    ];
    let moneyness = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5];

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.0, dc).unwrap());
    let vol: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.18));

    let mut calibration_set = Vec::new();
    for &expiry in &expiries {
        let t = r_ts.time_from_reference(expiry);
        let fwd = spot.value().unwrap() / r_ts.discount_time(t, true).unwrap()
            * q_ts.discount_time(t, true).unwrap();
        for &m in &moneyness {
            let strike = fwd * m;
            let mn = (fwd / strike).ln() / t.sqrt();
            if mn.abs() < 3.72 * vol.value().unwrap() {
                let opt_type = if strike > fwd {
                    OptionType::Call
                } else {
                    OptionType::Put
                };
                calibration_set.push(AndreasenHugeCalibrationOption::with_quote(
                    opt_type,
                    strike,
                    expiry,
                    Arc::clone(&vol),
                ));
            }
        }
    }

    let data = CalibrationData {
        spot,
        r_ts,
        q_ts,
        calibration_set,
    };
    let expected = CalibrationResults {
        calibration_type: AndreasenHugeCalibrationType::Put,
        interpolation_type: AndreasenHugeInterpolationType::CubicSpline,
        max_error: 1e-10,
        avg_error: 1e-10,
        lv_max_error: 0.0006,
        lv_avg_error: 0.0002,
    };
    run_calibration_test(&data, &expected);
}

#[test]
fn test_andreasen_huge_volatility_adapter_atm_level() {
    let today = Date::new(4, Month::March, 2026).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let (s0, r, q) = (100.0, 0.05, 0.02);

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap());
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(today, q, dc).unwrap());
    let vol: Arc<dyn Quote> = Arc::new(SimpleQuote::new(0.20));
    let expiry = today + Period::new(1, TimeUnit::Years);

    let calibration_set = [80.0, 100.0, 120.0]
        .iter()
        .map(|&k| {
            AndreasenHugeCalibrationOption::with_quote(
                OptionType::Call,
                k,
                expiry,
                Arc::clone(&vol),
            )
        })
        .collect();

    let interpl = Arc::new(
        AndreasenHugeVolatilityInterpl::new(
            calibration_set,
            spot,
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
        )
        .unwrap(),
    );
    let surface = AndreasenHugeVolatilityAdapter::new(interpl, 1e-6);

    for &t in &[0.25_f64, 0.5, 1.0] {
        let expected =
            s0 * q_ts.discount_time(t, true).unwrap() / r_ts.discount_time(t, true).unwrap();
        let calculated = surface.atm_level(t).unwrap();
        assert!((calculated - expected).abs() <= 1e-12);
    }
}

#[test]
fn test_local_vol_adapter_properties() {
    let data = borovkova_example_data();
    let ah = Arc::new(
        AndreasenHugeVolatilityInterpl::new(data.calibration_set, data.spot, data.r_ts, data.q_ts)
            .unwrap(),
    );
    let lv_adapter = AndreasenHugeLocalVolAdapter::new(ah);
    for &t in &[0.1_f64, 0.5, 1.0, 1.5] {
        for &k in &[60.0_f64, 100.0, 150.0] {
            let lv = lv_adapter.local_vol_time(t, k, true).unwrap();
            assert!(lv.is_finite() && lv > 0.0, "lv={lv} at t={t}, k={k}");
        }
    }
}

#[test]
fn test_barrier_option_pricing() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(4, Month::January, 2018).unwrap();
    let flat = |rate| -> Arc<dyn YieldTermStructure> {
        Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
    };
    let (r_ts, q_ts) = (flat(0.01), flat(0.03));
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));
    let heston_vol: Arc<dyn BlackVolTermStructure> =
        Arc::new(HestonBlackVolSurface::new(heston_model(&spot, &r_ts, &q_ts, 0.04)).unwrap());

    let mut calibration_set = Vec::new();
    for strike in [
        25.0_f64, 50.0, 75.0, 90.0, 100.0, 110.0, 125.0, 150.0, 200.0, 400.0,
    ] {
        for months in [1, 3, 6, 9, 12] {
            let maturity = today + Period::new(months, TimeUnit::Months);
            let t = dc.year_fraction(today, maturity);
            let vol = heston_vol.black_vol_time(t, strike, false).unwrap();
            if ((100.0 / strike).ln() / t.sqrt()).abs() < 3.07 * vol {
                calibration_set.push(AndreasenHugeCalibrationOption::new(
                    OptionType::Call,
                    strike,
                    maturity,
                    vol,
                ));
            }
        }
    }
    let interpl = AndreasenHugeVolatilityInterpl::new(
        calibration_set,
        Arc::clone(&spot),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
    )
    .unwrap();

    let dupire = GeneralizedBlackScholesProcess::new(
        Arc::clone(&spot),
        Arc::clone(&q_ts),
        Arc::clone(&r_ts),
        Arc::clone(&heston_vol),
    );
    let andreasen_huge = GeneralizedBlackScholesProcess::with_local_vol(
        spot,
        q_ts,
        r_ts,
        heston_vol,
        Arc::new(AndreasenHugeLocalVolAdapter::new(Arc::new(interpl))),
    );
    let option = BarrierOption::new(
        BarrierType::DownOut,
        80.0,
        0.0,
        PlainVanillaPayoff::new(OptionType::Put, 120.0),
        Exercise::european(today + Period::new(1, TimeUnit::Years)),
    );
    let price = |process, t_grid, x_grid, overwrite| {
        FdBlackScholesBarrierEngine::new(Arc::new(process))
            .with_t_grid(t_grid)
            .with_x_grid(x_grid)
            .with_volatility(FdmBlackScholesVolatility::Local {
                illegal_local_vol_overwrite: Some(overwrite),
            })
            .calculate(&option)
            .unwrap()
            .value
    };
    let expected = price(dupire, 50, 100, 0.2);
    let calculated = price(andreasen_huge, 200, 400, 0.25);
    assert!(
        (calculated - expected).abs() <= 0.15,
        "Andreasen-Huge {calculated}, Dupire {expected}"
    );
}
