//! Unit tests ported from `QuantExt/test/crossassetmodelparametrizations.cpp`.

use rustingale_core::{Real, SimpleQuote, close_enough_n};
use rustingale_currencies::EURCurrency;
use rustingale_currencies::USDCurrency;
use rustingale_math::integrals::piecewise_function;
use rustingale_termstructures::{FlatForward, TermStructure, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month};
use std::sync::Arc;

use rustingale_ore::models::fx_bs::{
    FxBsConstantParametrization, FxBsParametrization, FxBsPiecewiseConstantParametrization,
};
use rustingale_ore::models::ir_lgm1f::{
    IrLgm1fConstantParametrization, IrLgm1fParametrization,
    IrLgm1fPiecewiseConstantHullWhiteAdaptor, IrLgm1fPiecewiseConstantParametrization,
};
use rustingale_ore::models::parametrization::{
    PiecewiseConstantHelper1, PiecewiseConstantHelper2, PiecewiseConstantHelper3,
};

fn check(name: &str, x: Real, y: Real, expected: Real, n: usize) {
    assert!(
        close_enough_n(y, expected, n),
        "failed to verify {name}({x}) = {expected}, got {y} (diff = {})",
        y - expected
    );
}

fn check_tol(name: &str, x: Real, y: Real, expected: Real, tol: Real) {
    assert!(
        (y - expected).abs() <= tol,
        "failed to verify {name}({x}) = {expected}, got {y} (diff = {}, tol = {tol})",
        y - expected
    );
}

#[test]
fn test_parametrization_helpers() {
    let no_times: Vec<Real> = Vec::new();
    let mut helper11 = PiecewiseConstantHelper1::new(no_times.clone(), None, true, false).unwrap();
    helper11.p_mut().set_param(0, 3.0_f64.sqrt()).unwrap();
    helper11.update();
    check("helper11.y", 0.0, helper11.y(0.0), 3.0, 42);
    check("helper11.y", 1.0, helper11.y(1.0), 3.0, 42);
    check("helper11.y", 3.0, helper11.y(3.0), 3.0, 42);
    check("helper11.int_y_sqr", 0.0, helper11.int_y_sqr(0.0), 0.0, 42);
    check("helper11.int_y_sqr", 1.0, helper11.int_y_sqr(1.0), 9.0, 42);
    check("helper11.int_y_sqr", 3.0, helper11.int_y_sqr(3.0), 27.0, 42);

    let mut helper21 = PiecewiseConstantHelper2::new(no_times.clone(), None).unwrap();
    helper21.p_mut().set_param(0, 3.0).unwrap();
    helper21.update();
    check("helper21.y", 0.0, helper21.y(0.0), 3.0, 42);
    check("helper21.y", 1.0, helper21.y(1.0), 3.0, 42);
    check("helper21.y", 3.0, helper21.y(3.0), 3.0, 42);
    check("helper21.exp_m_int_y", 0.0, helper21.exp_m_int_y(0.0), 1.0, 42);
    check("helper21.exp_m_int_y", 1.0, helper21.exp_m_int_y(1.0), (-3.0_f64).exp(), 42);
    check("helper21.exp_m_int_y", 3.0, helper21.exp_m_int_y(3.0), (-9.0_f64).exp(), 42);
    check("helper21.int_exp_m_int_y", 0.0, helper21.int_exp_m_int_y(0.0), 0.0, 42);
    check(
        "helper21.int_exp_m_int_y",
        1.0,
        helper21.int_exp_m_int_y(1.0),
        (1.0 - (-3.0_f64).exp()) / 3.0,
        42,
    );
    check(
        "helper21.int_exp_m_int_y",
        3.0,
        helper21.int_exp_m_int_y(3.0),
        (1.0 - (-9.0_f64).exp()) / 3.0,
        42,
    );

    let mut helper31 = PiecewiseConstantHelper3::new(no_times.clone(), no_times, None, None).unwrap();
    helper31.p1_mut().set_param(0, 3.0_f64.sqrt()).unwrap();
    helper31.p2_mut().set_param(0, 2.0).unwrap();
    helper31.update();
    check("helper31.y1", 0.0, helper31.y1(0.0), 3.0, 42);
    check("helper31.y2", 1.0, helper31.y2(1.0), 2.0, 42);
    check(
        "helper31.int_y1_sqr_exp_2_int_y2",
        1.0,
        helper31.int_y1_sqr_exp_2_int_y2(1.0),
        9.0 / 4.0 * (4.0_f64.exp() - 1.0),
        42,
    );
    check(
        "helper31.int_y1_sqr_exp_2_int_y2",
        3.0,
        helper31.int_y1_sqr_exp_2_int_y2(3.0),
        9.0 / 4.0 * (12.0_f64.exp() - 1.0),
        42,
    );

    let times1 = vec![0.1, 0.5];
    let times2 = vec![0.2, 0.5, 1.0];
    let mut helper32 = PiecewiseConstantHelper3::new(times1, times2, None, None).unwrap();
    helper32.update();
    assert_eq!(helper32.t_union(), &[0.1, 0.2, 0.5, 1.0]);

    let times = vec![1.0, 2.0, 3.0];
    let values: [Real; 4] = [1.0, 2.0, 0.0, 3.0];
    let mut helper12 = PiecewiseConstantHelper1::new(times.clone(), None, true, false).unwrap();
    for (i, &v) in values.iter().enumerate() {
        helper12.p_mut().set_param(i, v.sqrt()).unwrap();
    }
    helper12.update();
    check("helper12.y", 0.0, helper12.y(0.0), 1.0, 42);
    check("helper12.y", 1.0, helper12.y(1.0), 2.0, 42);
    check("helper12.y", 2.2, helper12.y(2.2), 0.0, 42);
    check("helper12.y", 3.0, helper12.y(3.0), 3.0, 42);
    check("helper12.int_y_sqr", 1.2, helper12.int_y_sqr(1.2), 1.0 + 4.0 * 0.2, 42);
    check("helper12.int_y_sqr", 5.0, helper12.int_y_sqr(5.0), 1.0 + 4.0 + 9.0 * 2.0, 42);

    let mut helper23 = PiecewiseConstantHelper2::new(times, None).unwrap();
    for (i, &v) in values.iter().enumerate() {
        helper23.p_mut().set_param(i, v).unwrap();
    }
    helper23.update();
    check("helper23.exp_m_int_y", 5.0, helper23.exp_m_int_y(5.0), (-9.0_f64).exp(), 42);

    let ref_date = Date::new(5, Month::February, 2016).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let yts = FlatForward::continuous(ref_date, 0.0, dc).unwrap();
    let dates = vec![
        ref_date.checked_add_days(100).unwrap(),
        ref_date.checked_add_days(200).unwrap(),
        ref_date.checked_add_days(250).unwrap(),
        ref_date.checked_add_days(2385).unwrap(),
    ];
    let helper1x = PiecewiseConstantHelper1::from_dates(&dates, &yts, None, true, false).unwrap();
    for (i, &d) in dates.iter().enumerate() {
        check("time from date", 0.0, helper1x.t()[i], yts.time_from_reference(d), 42);
    }
}

#[expect(clippy::too_many_lines, reason = "ported multi-case verification loop from QuantExt")]
#[test]
fn test_ir_lgm1f_parametrizations() {
    let ref_date = Date::new(5, Month::February, 2016).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let flat_yts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(ref_date, 0.02, dc).unwrap());

    let irlgm1f_2 = IrLgm1fConstantParametrization::new(
        EURCurrency::new(),
        Arc::clone(&flat_yts),
        0.01,
        0.01,
        None,
    )
    .unwrap();
    let irlgm1f_3 = IrLgm1fConstantParametrization::new(
        EURCurrency::new(),
        Arc::clone(&flat_yts),
        0.01,
        0.00,
        None,
    )
    .unwrap();

    let alpha_times: Vec<Real> = (1..100).map(Real::from).collect();
    let kappa_times = alpha_times.clone();
    let alpha: Vec<Real> = (0..100).map(|i| Real::from(i) * 0.0010).collect();
    let sigma = alpha.clone();
    let kappa: Vec<Real> = (0..100).map(|i| (Real::from(i) - 50.0) * 0.001).collect();

    let irlgm1f_4 = IrLgm1fPiecewiseConstantParametrization::new(
        EURCurrency::new(),
        Arc::clone(&flat_yts),
        alpha_times.clone(),
        &alpha,
        kappa_times.clone(),
        &kappa,
        None,
        None,
        None,
    )
    .unwrap();

    let irlgm1f_5 = IrLgm1fPiecewiseConstantHullWhiteAdaptor::new(
        EURCurrency::new(),
        Arc::clone(&flat_yts),
        alpha_times.clone(),
        &sigma,
        alpha_times.clone(),
        &kappa,
        None,
        None,
        None,
    )
    .unwrap();

    let h = 1.0e-6;
    let h2 = 1.0e-4;
    let mut t = 0.0;
    let step = 0.05;
    while t < 100.0 {
        let (zp4, zp5, hp4, hp5) = if t < h / 2.0 {
            (
                (irlgm1f_4.zeta(t + h) - irlgm1f_4.zeta(t)) / h,
                (irlgm1f_5.zeta(t + h) - irlgm1f_5.zeta(t)) / h,
                (irlgm1f_4.h(t + h) - irlgm1f_4.h(t)) / h,
                (irlgm1f_5.h(t + h) - irlgm1f_5.h(t)) / h,
            )
        } else {
            (
                (irlgm1f_4.zeta(t + h / 2.0) - irlgm1f_4.zeta(t - h / 2.0)) / h,
                (irlgm1f_5.zeta(t + h / 2.0) - irlgm1f_5.zeta(t - h / 2.0)) / h,
                (irlgm1f_4.h(t + h / 2.0) - irlgm1f_4.h(t - h / 2.0)) / h,
                (irlgm1f_5.h(t + h / 2.0) - irlgm1f_5.h(t - h / 2.0)) / h,
            )
        };
        let (hpp4, hpp5) = if t < h2 {
            (
                (irlgm1f_4.h(2.0 * h2) - 2.0 * irlgm1f_4.h(h2) + irlgm1f_4.h(0.0)) / (h2 * h2),
                (irlgm1f_5.h(2.0 * h2) - 2.0 * irlgm1f_5.h(h2) + irlgm1f_5.h(0.0)) / (h2 * h2),
            )
        } else {
            (
                (irlgm1f_4.h(t + h2) - 2.0 * irlgm1f_4.h(t) + irlgm1f_4.h(t - h2)) / (h2 * h2),
                (irlgm1f_5.h(t + h2) - 2.0 * irlgm1f_5.h(t) + irlgm1f_5.h(t - h2)) / (h2 * h2),
            )
        };

        check("irlgm1f_2.alpha", t, irlgm1f_2.alpha(t), 0.01, 42);
        check("irlgm1f_3.alpha", t, irlgm1f_3.alpha(t), 0.01, 42);
        check(
            "irlgm1f_4.alpha",
            t,
            irlgm1f_4.alpha(t),
            piecewise_function(&alpha_times, &alpha, t),
            42,
        );
        check(
            "irlgm1f_5.hw_sigma",
            t,
            irlgm1f_5.hull_white_sigma(t),
            piecewise_function(&alpha_times, &sigma, t),
            42,
        );
        check("irlgm1f_2.kappa", t, irlgm1f_2.kappa(t), 0.01, 42);
        check("irlgm1f_3.kappa", t, irlgm1f_3.kappa(t), 0.00, 42);
        check(
            "irlgm1f_4.kappa",
            t,
            irlgm1f_4.kappa(t),
            piecewise_function(&kappa_times, &kappa, t),
            42,
        );
        if (t - (t + 0.5).floor()).abs() > h {
            check_tol(
                "sqrt(d/dt irlgm1f_4.zeta)",
                t,
                zp4.sqrt(),
                piecewise_function(&alpha_times, &alpha, t),
                1.0e-7,
            );
            check_tol(
                "sqrt(d/dt irlgm1f_5.zeta)*H'",
                t,
                zp5.sqrt() * hp5,
                piecewise_function(&alpha_times, &sigma, t),
                1.0e-6,
            );
            check_tol("irlgm1f_4.Hprime", t, irlgm1f_4.h_prime(t), hp4, 1.0e-6);
            check_tol("irlgm1f_5.Hprime", t, irlgm1f_5.h_prime(t), hp5, 1.0e-6);
        }
        if (t - (t + 0.5).floor()).abs() > h2 {
            check_tol(
                "irlgm1f_4.(-H''/H')",
                t,
                -hpp4 / hp4,
                piecewise_function(&kappa_times, &kappa, t),
                5.0e-5,
            );
            check_tol(
                "irlgm1f_5.(-H''/H')",
                t,
                -hpp5 / hp5,
                piecewise_function(&alpha_times, &kappa, t),
                5.0e-5,
            );
        }
        t += step;
    }
    let _ = NullCalendar::new();
}

#[test]
fn test_fx_bs_parametrizations() {
    let spot = Arc::new(SimpleQuote::new(1.10));
    let fxbs_0 = FxBsConstantParametrization::new(USDCurrency::new(), spot.clone(), 0.10, None)
        .unwrap();

    check("fxbs_0.variance", 0.0, fxbs_0.variance(0.0), 0.0, 42);
    check("fxbs_0.variance", 1.0, fxbs_0.variance(1.0), 0.01, 42);
    check("fxbs_0.variance", 3.0, fxbs_0.variance(3.0), 0.03, 42);
    check("fxbs_0.std_dev", 2.0, fxbs_0.std_deviation(2.0), 0.02_f64.sqrt(), 42);
    check("fxbs_0.sigma", 2.0, fxbs_0.sigma(2.0), 0.10, 42);

    let times = vec![1.0, 2.0, 3.0];
    let sigma = [0.10, 0.20, 0.0, 0.15];
    let fxbs_1 = FxBsPiecewiseConstantParametrization::new(
        USDCurrency::new(),
        spot,
        times,
        &sigma,
        None,
    )
    .unwrap();

    check("fxbs_1.variance", 0.0, fxbs_1.variance(0.0), 0.0, 42);
    check("fxbs_1.variance", 0.5, fxbs_1.variance(0.5), 0.10 * 0.10 * 0.5, 42);
    check("fxbs_1.variance", 1.0, fxbs_1.variance(1.0), 0.01, 42);
    check("fxbs_1.variance", 1.5, fxbs_1.variance(1.5), 0.01 + 0.04 * 0.5, 42);
    check("fxbs_1.variance", 2.0, fxbs_1.variance(2.0), 0.05, 42);
    check("fxbs_1.variance", 3.0, fxbs_1.variance(3.0), 0.05, 42);
    check("fxbs_1.variance", 5.0, fxbs_1.variance(5.0), 0.05 + 2.0 * 0.15 * 0.15, 42);
    check("fxbs_1.sigma", 0.0, fxbs_1.sigma(0.0), 0.10, 42);
    check("fxbs_1.sigma", 1.0, fxbs_1.sigma(1.0), 0.20, 42);
    check("fxbs_1.sigma", 2.0, fxbs_1.sigma(2.0), 0.0, 42);
    check("fxbs_1.sigma", 3.0, fxbs_1.sigma(3.0), 0.15, 42);
}
