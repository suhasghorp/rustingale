//! Port of QuantLib `test-suite/roughhestonmodel.cpp`.
//!
//! Its four cases on fractional equations, integrals and kernels are in
//! `rustingale-math/tests/fractionalode.rs`.

use std::sync::{Arc, RwLock};

use num_complex::Complex64;
use rustingale_core::{OptionType, PlainVanillaPayoff, Quote, Rate, Real, SimpleQuote, Time};
use rustingale_engines::{AnalyticHestonEngine, AnalyticRoughHestonEngine};
use rustingale_instruments::{PricingEngine, VanillaOption};
use rustingale_math::GammaFunction;
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt};
use rustingale_models::calibration::{
    CalibratedModel, CalibrationErrorType, CalibrationHelper, calibrate_model,
};
use rustingale_models::equity::{
    AnalyticHestonPricer, AnalyticRoughHestonPricer, FourierIntegration, HestonModel,
    HestonModelHelper, HestonOptionPricer, RiccatiApproximation, RoughHestonModel,
};
use rustingale_models::processes::HestonProcess;
use rustingale_termstructures::black_formula::black_formula_implied_std_dev;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

use OptionType::{Call, Put};
use RiccatiApproximation::{AdamsPredictorCorrector, Lifted, Pade};

const I: Complex64 = Complex64::new(0.0, 1.0);

fn today() -> Date {
    Date::new(2, Month::July, 2026).unwrap()
}

fn curve(rate: Rate) -> Arc<dyn YieldTermStructure> {
    let dc = DayCounter::new(Actual365Fixed::new());
    Arc::new(FlatForward::continuous(today(), rate, dc).unwrap())
}

#[derive(Clone, Copy)]
struct Market {
    r: Rate,
    q: Rate,
}

#[derive(Clone, Copy)]
struct Params {
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
}

/// The parameters of most cases.
const PARAMS: Params = Params {
    v0: 0.04,
    kappa: 0.3,
    theta: 0.04,
    sigma: 0.4,
    rho: -0.7,
};

const FLAT: Market = Market { r: 0.0, q: 0.0 };

fn process(market: Market, p: Params) -> Arc<HestonProcess> {
    Arc::new(HestonProcess::new(
        curve(market.r),
        curve(market.q),
        Arc::new(SimpleQuote::new(100.0)),
        p.v0,
        p.kappa,
        p.theta,
        p.sigma,
        p.rho,
    ))
}

fn rough(market: Market, p: Params, hurst: Real) -> Arc<RwLock<RoughHestonModel>> {
    Arc::new(RwLock::new(
        RoughHestonModel::new(process(market, p), hurst).unwrap(),
    ))
}

fn pricer(
    model: &Arc<RwLock<RoughHestonModel>>,
    order: usize,
    time_steps: usize,
    approximation: RiccatiApproximation,
) -> AnalyticRoughHestonPricer {
    AnalyticRoughHestonPricer::new(Arc::clone(model))
        .with_integration(FourierIntegration::GaussLaguerre(order))
        .with_time_steps(time_steps)
        .unwrap()
        .with_approximation(approximation)
        .unwrap()
}

/// The price at a time; the date is not used.
fn price(
    pricer: &AnalyticRoughHestonPricer,
    option_type: OptionType,
    strike: Real,
    t: Time,
) -> Real {
    pricer.npv(option_type, strike, today(), t).unwrap()
}

fn in_months(months: i32) -> Date {
    today() + Period::new(months, TimeUnit::Months)
}

/// Compares the rough engine at H = 1/2 with the classical one.
fn check_heston_prices(
    pricer: AnalyticRoughHestonPricer,
    market: Market,
    p: Params,
    tolerance: impl Fn(Real) -> Real,
) {
    let engine = AnalyticRoughHestonEngine::with_pricer(pricer);
    let model = Arc::new(RwLock::new(HestonModel::new(process(market, p)).unwrap()));
    let heston = AnalyticHestonEngine::with_laguerre(model, 192);
    for option_type in [Call, Put] {
        for strike in [80.0, 90.0, 100.0, 110.0, 125.0] {
            for months in [6, 12, 24] {
                let option = VanillaOption::european(
                    PlainVanillaPayoff::new(option_type, strike),
                    in_months(months),
                );
                let calculated = engine.calculate(&option).unwrap().value;
                let expected = heston.calculate(&option).unwrap().value;
                assert!(
                    (calculated - expected).abs() <= tolerance(expected),
                    "{option_type:?} at {strike} in {months} months, rho {}, sigma {}: \
                     {calculated} against {expected}",
                    p.rho,
                    p.sigma
                );
            }
        }
    }
}

const CLASSICAL: Params = Params {
    v0: 0.05,
    kappa: 1.5,
    theta: 0.04,
    sigma: 0.5,
    rho: -0.75,
};

const CLASSICAL_MARKET: Market = Market { r: 0.05, q: 0.02 };

/// C++'s engine caches weights that depend on the Hurst exponent; here the
/// pricer must follow the model.
#[test]
fn test_weight_cache_invalidation() {
    let p = Params {
        kappa: 1.5,
        sigma: 0.3,
        ..PARAMS
    };
    let market = Market { r: 0.03, q: 0.01 };
    for approximation in [AdamsPredictorCorrector, Pade, Lifted { factors: 20 }] {
        let model = rough(market, p, 0.1);
        let moving = pricer(&model, 128, 64, approximation);
        let first = price(&moving, Call, 100.0, 1.0);
        let mut params = model.read().unwrap().params();
        params[5] = 0.3;
        model.write().unwrap().set_params(&params).unwrap();
        let moved = price(&moving, Call, 100.0, 1.0);
        let fresh = pricer(&rough(market, p, 0.3), 128, 64, approximation);
        assert_eq!(moved, price(&fresh, Call, 100.0, 1.0));
        assert!((moved - first).abs() > 1.0e-6);
    }
}

#[test]
fn test_equivalence_with_heston_model() {
    for (sigma, rho) in [(0.5, -0.75), (0.5, 0.02), (0.1, -0.75)] {
        let p = Params {
            sigma,
            rho,
            ..CLASSICAL
        };
        let model = rough(CLASSICAL_MARKET, p, 0.5);
        let pricer = pricer(&model, 128, 512, AdamsPredictorCorrector);
        let heston = AnalyticHestonPricer::new(Arc::new(RwLock::new(
            HestonModel::new(process(CLASSICAL_MARKET, p)).unwrap(),
        )));
        for u in [0.5, 1.0, 5.0, 10.0, 25.0, 50.0] {
            for t in [0.5, 2.0] {
                let z = Complex64::new(u, -0.5);
                let difference = pricer.chf(z, t).unwrap() - heston.chf(z, t).unwrap();
                assert!(difference.norm() <= 1.0e-5, "{difference} at {z}, {t}");
            }
        }
        check_heston_prices(pricer, CLASSICAL_MARKET, p, |_| 5.0e-4);
    }
}

#[test]
fn test_integration_algorithm_consistency() {
    let model = rough(Market { r: 0.03, q: 0.0 }, PARAMS, 0.1);
    let laguerre = pricer(&model, 128, 256, AdamsPredictorCorrector);
    let lobatto = laguerre
        .clone()
        .with_integration(FourierIntegration::GaussLobatto {
            rel_tolerance: Some(1.0e-10),
            abs_tolerance: Some(1.0e-10),
            max_evaluations: 100_000,
        });
    let dc = DayCounter::new(Actual365Fixed::new());
    for strike in [75.0, 100.0, 130.0] {
        for months in [3, 12] {
            let t = dc.year_fraction(today(), in_months(months));
            let difference = price(&laguerre, Call, strike, t) - price(&lobatto, Call, strike, t);
            assert!(difference.abs() <= 1.0e-6, "{strike}, {t}: {difference}");
        }
    }
}

/// Prices of an independent NumPy implementation, quoted by C++.
#[test]
fn test_known_reference_values() {
    let model = rough(Market { r: 0.03, q: 0.0 }, PARAMS, 0.1);
    let pricer = pricer(&model, 128, 512, AdamsPredictorCorrector);
    for (t, strike, expected) in [
        (0.25, 75.0, 25.762400),
        (0.25, 100.0, 3.793313),
        (0.25, 130.0, 0.001586),
        (1.00, 75.0, 28.394103),
        (1.00, 100.0, 8.336634),
        (1.00, 130.0, 0.202295),
        (2.00, 75.0, 31.520600),
        (2.00, 100.0, 12.722717),
        (2.00, 130.0, 1.285820),
    ] {
        let calculated = price(&pricer, Call, strike, t);
        assert!(
            (calculated - expected).abs() <= 5.0e-4,
            "{strike}, {t}: {calculated} against {expected}"
        );
    }
}

/// Prices, characteristic functions and Riccati solutions of QuantLib 1.44
/// on a grid of 100 steps.
#[test]
fn test_against_quantlib() {
    // (H, [puts at 80 and 105 in 0.1 and 1.5 years], chf(3 - i/2, 1.5),
    // h(3 - 0.3i, 0.7)) for the Adams, Padé and lifted solutions
    type Row = (Real, RiccatiApproximation, [Real; 4], [Real; 2], [Real; 2]);
    let lifted = Lifted { factors: 15 };
    #[rustfmt::skip]
    let cases: [Row; 9] = [
        (0.1, AdamsPredictorCorrector, [0.078733098941500976, 5.0968357568474936, 2.4788204538529643, 8.8218415855112848], [0.81946042315946466, 0.074026486138360464], [-2.705049989645846, 0.77263120796944229]),
        (0.1, Pade, [0.078122505471506912, 5.1020043892570319, 2.4706979362908759, 8.825551447043626], [0.81947997917637194, 0.073597858586726364], [-2.7028672629466213, 0.76639895468916697]),
        (0.1, lifted, [0.077092824840079149, 5.1015795310731447, 2.4790047967664068, 8.8462240752741721], [0.818587050981331, 0.073733774352451029], [-2.6886882791096132, 0.75699550011282957]),
        (0.3, AdamsPredictorCorrector, [0.028174577370504633, 5.2813856203980851, 2.5114897516615646, 8.8121827152515948], [0.81789400825401304, 0.074584765017239166], [-2.7328825536593171, 0.60774223489745371]),
        (0.3, Pade, [0.028852889681311025, 5.2856973090480235, 2.4863392164876923, 8.7886450049710376], [0.81909704791435278, 0.073612430060134862], [-2.7179208808448574, 0.6052271356453397]),
        (0.3, lifted, [0.02789610051553864, 5.2832555925941964, 2.5113959275556388, 8.8214780871465095], [0.81757375192696635, 0.074469767167958598], [-2.7243209479929731, 0.60195467391453439]),
        (0.5, AdamsPredictorCorrector, [0.0078871093436004985, 5.4570269563479989, 2.5656180178261279, 8.7951961710027433], [0.81524139468978651, 0.075240640004239703], [-2.6444724331927261, 0.381109961807586]),
        (0.5, Pade, [0.007973893806149485, 5.4556345374070778, 2.5098692096433783, 8.69596994023901], [0.81965266798805836, 0.073996514873824346], [-2.6233056812145676, 0.39131958627959756]),
        (0.5, lifted, [0.0078876965877801991, 5.4570312587330365, 2.5655456647528241, 8.7952360067026429], [0.81523537759284892, 0.075234131562985557], [-2.6444775449361946, 0.38110713518807926]),
    ];
    let market = Market { r: 0.03, q: 0.01 };
    let p = Params {
        theta: 0.05,
        ..PARAMS
    };
    for (hurst, approximation, prices, chf, h) in cases {
        let what = format!("H {hurst}, {approximation:?}");
        let pricer = pricer(&rough(market, p, hurst), 64, 100, approximation);
        let points = [(0.1, 80.0), (0.1, 105.0), (1.5, 80.0), (1.5, 105.0)];
        for ((t, strike), expected) in points.into_iter().zip(prices) {
            let calculated = price(&pricer, Put, strike, t);
            assert!(
                (calculated - expected).abs() < 1.0e-9,
                "{what}, {strike}, {t}: {calculated} against {expected}"
            );
        }
        let calculated = pricer.chf(Complex64::new(3.0, -0.5), 1.5).unwrap();
        assert!((calculated - Complex64::new(chf[0], chf[1])).norm() < 1.0e-11);
        let calculated = pricer
            .riccati_solution(Complex64::new(3.0, -0.3), 0.7)
            .unwrap();
        assert!(
            (calculated - Complex64::new(h[0], h[1])).norm() < 1.0e-10,
            "{what}: {calculated}"
        );
    }

    // another contour and an adaptive integration
    let pricer = pricer(&rough(market, p, 0.1), 64, 100, Pade)
        .with_integration(FourierIntegration::GaussLobatto {
            rel_tolerance: Some(1.0e-9),
            abs_tolerance: Some(1.0e-9),
            max_evaluations: 100_000,
        })
        .with_alpha(-0.4)
        .unwrap()
        .with_andersen_piterbarg_epsilon(1.0e-20)
        .unwrap();
    assert!((price(&pricer, Call, 105.0, 1.5) - 6.9570098148745423).abs() < 1.0e-9);
}

#[test]
fn test_put_call_parity() {
    let market = Market { r: 0.03, q: 0.01 };
    for hurst in [0.1, 0.3, 0.5] {
        let pricer = pricer(
            &rough(market, PARAMS, hurst),
            128,
            256,
            AdamsPredictorCorrector,
        );
        for strike in [70.0, 100.0, 130.0] {
            for t in [0.1, 1.0, 2.0] {
                let parity = price(&pricer, Call, strike, t) - price(&pricer, Put, strike, t);
                let expected = 100.0 * (-0.01 * t).exp() - strike * (-0.03 * t).exp();
                assert!((parity - expected).abs() <= 1.0e-6);
            }
        }
    }
}

/// Calls at 1 year are within the no-arbitrage bounds, decreasing and convex
/// in the strike.
fn check_arbitrage(pricer: &AnalyticRoughHestonPricer, strikes: &[Real]) {
    let spot = 100.0 * (-0.01_f64).exp();
    let prices: Vec<Real> = strikes
        .iter()
        .map(|&strike| price(pricer, Call, strike, 1.0))
        .collect();
    for (strike, price) in strikes.iter().zip(&prices) {
        let lower = (spot - strike * (-0.03_f64).exp()).max(0.0);
        assert!(*price >= lower - 1.0e-8 && *price <= spot + 1.0e-8);
    }
    for pair in prices.windows(2) {
        assert!(pair[1] <= pair[0] + 1.0e-8, "{prices:?}");
    }
    for triple in prices.windows(3) {
        assert!(triple[2] - 2.0 * triple[1] + triple[0] >= -1.0e-6);
    }
}

#[test]
fn test_monotonicity_and_bounds() {
    let model = rough(Market { r: 0.03, q: 0.01 }, PARAMS, 0.15);
    check_arbitrage(
        &pricer(&model, 128, 256, AdamsPredictorCorrector),
        &[60.0, 70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0, 140.0],
    );
}

#[test]
fn test_input_validation() {
    let model = rough(Market { r: 0.03, q: 0.0 }, PARAMS, 0.15);
    let pricer = AnalyticRoughHestonPricer::new(Arc::clone(&model));
    let refused = |result: rustingale_core::Result<AnalyticRoughHestonPricer>, message: &str| {
        assert!(result.unwrap_err().to_string().contains(message));
    };
    refused(
        pricer.clone().with_time_steps(0),
        "at least one time step required",
    );
    for alpha in [0.0, -1.0, 0.5] {
        refused(pricer.clone().with_alpha(alpha), "must be in (-1, 0)");
    }
    refused(
        pricer.clone().with_approximation(Lifted { factors: 0 }),
        "at least one lifted factor required",
    );
    refused(
        pricer.clone().with_andersen_piterbarg_epsilon(0.0),
        "must be positive",
    );
    for t in [0.0, -1.0] {
        let error = pricer.npv(Call, 100.0, today(), t).unwrap_err();
        assert!(error.to_string().contains("maturity must be positive"));
    }
    assert!(pricer.npv(Call, 0.0, today(), 1.0).is_err());

    let engine = AnalyticRoughHestonEngine::new(Arc::clone(&model));
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let american = VanillaOption::new(
        payoff,
        Exercise::american(today(), in_months(12), false).unwrap(),
    );
    let error = engine.calculate(&american).unwrap_err();
    assert!(error.to_string().contains("not an European option"));
    let expired = VanillaOption::european(payoff, today() - 1);
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);

    for hurst in [-0.1, 0.51] {
        assert!(RoughHestonModel::new(process(FLAT, PARAMS), hurst).is_err());
    }
    for p in [
        Params { v0: 0.0, ..PARAMS },
        Params {
            rho: -1.1,
            ..PARAMS
        },
    ] {
        assert!(RoughHestonModel::new(process(FLAT, p), 0.1).is_err());
    }
}

/// The at-the-money skew grows like `T^(H - 1/2)` at short maturities.
#[test]
fn test_short_maturity_skew_explosion() {
    let skew_ratio = |hurst| {
        let pricer = pricer(
            &rough(FLAT, PARAMS, hurst),
            128,
            512,
            AdamsPredictorCorrector,
        );
        let skew = |t: Time| {
            let dk = 0.02;
            let [down, up] = [-dk, dk].map(|k: Real| {
                let strike = 100.0 * k.exp();
                let price = price(&pricer, Call, strike, t);
                implied_std_dev(strike, 100.0, price, 1.0) / t.sqrt()
            });
            (up - down) / (2.0 * dk)
        };
        skew(0.1) / skew(0.4)
    };
    let classical = skew_ratio(0.5);
    for hurst in [0.05, 0.1, 0.3] {
        let ratio = skew_ratio(hurst);
        let expected = 0.25_f64.powf(hurst - 0.5);
        assert!(
            (ratio - expected).abs() <= 0.15 * expected,
            "H {hurst}: {ratio} against {expected}"
        );
        assert!(classical <= Real::midpoint(ratio, 1.0));
    }
}

fn implied_std_dev(strike: Real, forward: Real, price: Real, discount: Real) -> Real {
    black_formula_implied_std_dev(
        Call, strike, forward, price, discount, 0.0, None, 1.0e-6, 100,
    )
    .unwrap()
}

/// Calibrates from wrong parameters to a surface of the same approximation.
fn check_calibration(approximation: RiccatiApproximation) {
    let market = Market { r: 0.02, q: 0.0 };
    let hurst = 0.12;
    let true_params = Params {
        v0: 0.0225,
        kappa: 0.6,
        theta: 0.04,
        sigma: 0.35,
        rho: -0.65,
    };
    let true_pricer = pricer(&rough(market, true_params, hurst), 64, 256, approximation);
    let calendar = Calendar::new(NullCalendar::new());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(100.0));

    let mut model = rough(
        market,
        Params {
            v0: 0.04,
            kappa: 1.0,
            theta: 0.02,
            sigma: 0.25,
            rho: -0.4,
        },
        0.2,
    );
    let pricer: Arc<dyn HestonOptionPricer> = Arc::new(pricer(&model, 64, 256, approximation));
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut helpers = Vec::new();
    for months in [3, 6, 12, 24] {
        let t = dc.year_fraction(today(), in_months(months));
        let discount = (-0.02 * t).exp();
        for strike in [80.0, 90.0, 100.0, 110.0, 120.0] {
            let price = price(&true_pricer, Call, strike, t);
            let std_dev = implied_std_dev(strike, 100.0 / discount, price, discount);
            helpers.push(
                HestonModelHelper::with_spot_quote(
                    Period::new(months, TimeUnit::Months),
                    &calendar,
                    Arc::clone(&spot),
                    strike,
                    Arc::new(SimpleQuote::new(std_dev / t.sqrt())),
                    curve(market.r),
                    curve(market.q),
                    CalibrationErrorType::ImpliedVolError,
                )
                .unwrap()
                .with_pricer(Arc::clone(&pricer)),
            );
        }
    }

    let mut method = LevenbergMarquardt::new(1.0e-8, 1.0e-8, 1.0e-8, false);
    let criteria = EndCriteria::new(400, Some(40), 1.0e-8, 1.0e-8, Some(1.0e-8)).unwrap();
    calibrate_model(
        &mut model,
        &mut helpers,
        &mut method,
        &criteria,
        None,
        &[],
        &[],
    )
    .unwrap();
    let error: Real = helpers
        .iter_mut()
        .map(|helper| helper.calibration_error().unwrap().powi(2))
        .sum();
    let calibrated = model.read().unwrap();
    assert!(error <= 1.0e-8, "error {error}: {calibrated:?}");
    assert!((calibrated.hurst() - hurst).abs() <= 0.02, "{calibrated:?}");
}

#[test]
fn test_calibration() {
    check_calibration(AdamsPredictorCorrector);
}

#[test]
fn test_pade_riccati_asymptotics() {
    for hurst in [0.1, 0.3] {
        let a = hurst + 0.5;
        let pricer = pricer(&rough(FLAT, PARAMS, hurst), 128, 256, Pade);
        for u in [0.5, 2.0, 5.0] {
            let z = Complex64::new(u, -0.5);
            // h ~ b1 t^a at short times
            let b1 = -0.5 * z * (z + I) / GammaFunction.value(1.0 + a);
            let t: Time = 1.0e-7;
            let ratio = pricer.riccati_solution(z, t).unwrap() / t.powf(a);
            assert!((ratio - b1).norm() / b1.norm() <= 1.0e-3);
            // the attracting root of the quadratic at long times
            let w = PARAMS.kappa / PARAMS.sigma - I * (PARAMS.rho * z);
            let limit = (w - (z * (z + I) + w * w).sqrt()) / PARAMS.sigma;
            let h = pricer.riccati_solution(z, 1.0e8).unwrap();
            assert!((h - limit).norm() / limit.norm() <= 1.0e-3);
        }
    }
}

/// At `z = 0` and `z = -i` the solution is zero.
#[test]
fn test_pade_trivial_contour() {
    for hurst in [0.05, 0.2, 0.4] {
        let pricer = pricer(&rough(FLAT, PARAMS, hurst), 128, 256, Pade);
        for z in [Complex64::new(0.0, 0.0), -I] {
            for t in [0.01, 1.0, 5.0] {
                assert!(pricer.riccati_solution(z, t).unwrap().norm() <= 1.0e-10);
                assert!((pricer.chf(z, t).unwrap() - 1.0).norm() <= 1.0e-10);
            }
        }
    }
}

const HURSTS: [Real; 3] = [0.05, 0.1, 0.2];

/// The largest relative difference of the Riccati solutions over the
/// contour used in calibrations.
fn riccati_error(a: &AnalyticRoughHestonPricer, reference: &AnalyticRoughHestonPricer) -> Real {
    let mut error: Real = 0.0;
    for u in [0.5, 1.0, 2.0, 5.0, 10.0, 20.0] {
        for t in [0.25, 1.0, 2.0] {
            let z = Complex64::new(u, -0.5);
            let expected = reference.riccati_solution(z, t).unwrap();
            let calculated = a.riccati_solution(z, t).unwrap();
            error = error.max((calculated - expected).norm() / expected.norm());
        }
    }
    error
}

/// The largest difference of the prices.
fn price_error(
    a: &AnalyticRoughHestonPricer,
    reference: &AnalyticRoughHestonPricer,
    option_type: OptionType,
) -> Real {
    let mut error: Real = 0.0;
    for strike in [80.0, 90.0, 100.0, 110.0, 120.0] {
        for t in [0.25, 1.0, 2.0] {
            let expected = price(reference, option_type, strike, t);
            error = error.max((price(a, option_type, strike, t) - expected).abs());
        }
    }
    error
}

#[test]
fn test_pade_against_adams_riccati() {
    for hurst in HURSTS {
        for rho in [-0.7, 0.3] {
            let model = rough(FLAT, Params { rho, ..PARAMS }, hurst);
            let error = riccati_error(
                &pricer(&model, 128, 256, Pade),
                &pricer(&model, 128, 1024, AdamsPredictorCorrector),
            );
            assert!(error <= 2.0e-2, "H {hurst}, rho {rho}: {error}");
        }
    }
}

#[test]
fn test_pade_against_adams_pricing() {
    for hurst in HURSTS {
        for rho in [-0.7, 0.3] {
            let model = rough(Market { r: 0.03, q: 0.01 }, Params { rho, ..PARAMS }, hurst);
            let pade = pricer(&model, 128, 256, Pade);
            let adams = pricer(&model, 128, 512, AdamsPredictorCorrector);
            for option_type in [Call, Put] {
                let error = price_error(&pade, &adams, option_type);
                assert!(error <= 5.0e-2, "H {hurst}, rho {rho}: {error}");
            }
        }
    }
}

#[test]
fn test_pade_heston_limit() {
    let model = rough(CLASSICAL_MARKET, CLASSICAL, 0.5);
    check_heston_prices(
        pricer(&model, 128, 256, Pade),
        CLASSICAL_MARKET,
        CLASSICAL,
        |expected| (0.04 * expected).max(0.05),
    );
}

#[test]
fn test_pade_monotonicity_and_bounds() {
    let model = rough(Market { r: 0.03, q: 0.01 }, PARAMS, 0.1);
    check_arbitrage(
        &pricer(&model, 128, 256, Pade),
        &[70.0, 80.0, 90.0, 100.0, 110.0, 120.0, 130.0],
    );
}

#[test]
fn test_pade_calibration() {
    check_calibration(Pade);
}

#[test]
fn test_lifted_against_adams_riccati() {
    for hurst in HURSTS {
        for rho in [-0.7, 0.3] {
            let model = rough(FLAT, Params { rho, ..PARAMS }, hurst);
            let adams = pricer(&model, 128, 1024, AdamsPredictorCorrector);
            let mut previous = Real::MAX;
            for factors in [10, 40, 160] {
                let error = riccati_error(&pricer(&model, 128, 512, Lifted { factors }), &adams);
                assert!(
                    error <= previous / 6.0,
                    "H {hurst}, rho {rho}, {factors} factors: {error} after {previous}"
                );
                previous = error;
            }
            assert!(previous <= 5.0e-3, "H {hurst}, rho {rho}: {previous}");
        }
    }
}

#[test]
fn test_lifted_heston_limit() {
    let model = rough(CLASSICAL_MARKET, CLASSICAL, 0.5);
    check_heston_prices(
        pricer(&model, 128, 256, Lifted { factors: 20 }),
        CLASSICAL_MARKET,
        CLASSICAL,
        |_| 5.0e-4,
    );
}

#[test]
fn test_lifted_against_adams_pricing() {
    for hurst in HURSTS {
        for rho in [-0.7, 0.3] {
            let model = rough(Market { r: 0.03, q: 0.01 }, Params { rho, ..PARAMS }, hurst);
            let adams = pricer(&model, 128, 1024, AdamsPredictorCorrector);
            let mut previous = Real::MAX;
            for factors in [10, 40, 160] {
                let lifted = pricer(&model, 128, 512, Lifted { factors });
                let error = price_error(&lifted, &adams, Call);
                assert!(
                    error <= previous / 4.0,
                    "H {hurst}, rho {rho}, {factors} factors: {error} after {previous}"
                );
                previous = error;
            }
            assert!(previous <= 3.0e-3, "H {hurst}, rho {rho}: {previous}");
        }
    }
}

#[test]
fn test_lifted_calibration() {
    check_calibration(Lifted { factors: 20 });
}
