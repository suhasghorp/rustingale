//! Port of QuantLib `test-suite/dividendoption.cpp`.
//!
//! C++ reprices one option after setting quotes and moving the global evaluation
//! date. Here each scenario builds its own immutable market and engine; a moved
//! evaluation date is a market built on that date with the same dividend dates.
//! `Date::todaysDate()` is replaced by a fixed date.

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_cashflows::{Dividend, dividend_vector};
use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{
    AnalyticDividendEuropeanEngine, AnalyticEuropeanEngine, CashDividendEuropeanEngine,
    CashDividendModel, FdBlackScholesVanillaEngine,
};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::{Actual360, Actual365Fixed};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

const TYPES: [OptionType; 2] = [OptionType::Call, OptionType::Put];
const STRIKES: [Real; 5] = [50.0, 99.5, 100.0, 100.5, 150.0];

fn a360() -> DayCounter {
    DayCounter::new(Actual360::new())
}

fn a365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn months(n: i32) -> Period {
    Period::new(n, TimeUnit::Months)
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

/// Flat Black-Scholes-Merton market on `today` (C++ `flatRate`/`flatVol`).
fn process(
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    dc: &DayCounter,
) -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            Arc::new(FlatForward::continuous(today, q, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap()),
            Arc::new(BlackConstantVol::new(
                today,
                Calendar::new(NullCalendar::new()),
                v,
                dc.clone(),
            )),
        )
        .unwrap(),
    )
}

/// C++ `relativeError`.
fn relative_error(x1: Real, x2: Real, reference: Real) -> Real {
    if reference == 0.0 {
        (x1 - x2).abs()
    } else {
        (x1 - x2).abs() / reference
    }
}

/// Dividends of `amount` every six months from three months after `today`,
/// strictly before `expiry`.
fn semiannual(today: Date, expiry: Date, amount: Real) -> Vec<Arc<dyn Dividend>> {
    let mut dates = Vec::new();
    let mut d = today + months(3);
    while d < expiry {
        dates.push(d);
        d += months(6);
    }
    dividend_vector(&dates, &vec![amount; dates.len()]).unwrap()
}

fn analytic_dividend(
    p: &Arc<GeneralizedBlackScholesProcess>,
    dividends: &[Arc<dyn Dividend>],
    option: &VanillaOption,
) -> OptionResults {
    AnalyticDividendEuropeanEngine::new(Arc::clone(p), dividends.to_vec())
        .calculate(option)
        .unwrap()
}

/// Calls `f(u, q, r, v)` on C++'s market grid (spot 100).
fn for_each_market(
    q_rates: &[Real],
    r_rates: &[Real],
    vols: &[Real],
    mut f: impl FnMut(Real, Real, Real, Real),
) {
    for &q in q_rates {
        for &r in r_rates {
            for &v in vols {
                f(100.0, q, r, v);
            }
        }
    }
}

#[test]
fn test_european_values() {
    let tolerance = 1.0e-5;
    let today = today();
    let dc = a360();
    for t in TYPES {
        for strike in STRIKES {
            for length in [1, 2] {
                let ex_date = today + years(length);
                let option = VanillaOption::european(PlainVanillaPayoff::new(t, strike), ex_date);
                let zero = semiannual(today, ex_date, 0.0);
                let after_expiry = dividend_vector(&[ex_date + months(6)], &[1.0]).unwrap();
                for_each_market(
                    &[0.0, 0.10, 0.30],
                    &[0.01, 0.05, 0.15],
                    &[0.05, 0.20, 0.70],
                    |u, q, r, v| {
                        let p = process(today, u, q, r, v, &dc);
                        let expected = AnalyticEuropeanEngine::new(Arc::clone(&p))
                            .calculate(&option)
                            .unwrap()
                            .npv();
                        for dividends in [&zero, &after_expiry] {
                            let calculated = analytic_dividend(&p, dividends, &option).npv();
                            assert!(
                                (calculated - expected).abs() <= tolerance,
                                "{t} K={strike} q={q} r={r} v={v}: {calculated} vs {expected}"
                            );
                        }
                    },
                );
            }
        }
    }
}

/// Hull, "Options, Futures, and Other Derivatives" 5th ed., p. 253, exercise 12.8.
#[test]
fn test_european_known_value() {
    let today = today();
    let option =
        VanillaOption::european(PlainVanillaPayoff::new(OptionType::Call, 40.0), today + 180);
    let dividends = dividend_vector(&[today + 60, today + 150], &[0.50, 0.50]).unwrap();
    let calculated = analytic_dividend(
        &process(today, 40.0, 0.0, 0.09, 0.30, &a360()),
        &dividends,
        &option,
    )
    .npv();
    assert!((calculated - 3.67).abs() <= 1.0e-2, "{calculated}");
}

#[test]
fn test_european_start_limit() {
    let tolerance = 1.0e-5;
    let dividend_value = 10.0;
    let today = today();
    let dc = a360();
    let dividends = dividend_vector(&[today], &[dividend_value]).unwrap();
    for t in TYPES {
        for strike in STRIKES {
            for length in [1, 2] {
                let option = VanillaOption::european(
                    PlainVanillaPayoff::new(t, strike),
                    today + years(length),
                );
                for_each_market(
                    &[0.0, 0.10, 0.30],
                    &[0.01, 0.05, 0.15],
                    &[0.05, 0.20, 0.70],
                    |u, q, r, v| {
                        let calculated = analytic_dividend(
                            &process(today, u, q, r, v, &dc),
                            &dividends,
                            &option,
                        )
                        .npv();
                        let expected = AnalyticEuropeanEngine::new(process(
                            today,
                            u - dividend_value,
                            q,
                            r,
                            v,
                            &dc,
                        ))
                        .calculate(&option)
                        .unwrap()
                        .npv();
                        assert!(
                            (calculated - expected).abs() <= tolerance,
                            "{t} K={strike} q={q} r={r} v={v}: {calculated} vs {expected}"
                        );
                    },
                );
            }
        }
    }
}

#[test]
fn test_european_greeks() {
    let tolerance = 1.0e-5;
    let today = today();
    let dc = a360();
    for t in TYPES {
        for strike in STRIKES {
            for length in [1, 2] {
                let ex_date = today + years(length);
                let option = VanillaOption::european(PlainVanillaPayoff::new(t, strike), ex_date);
                let dividends = semiannual(today, ex_date, 5.0);
                for_each_market(
                    &[0.0, 0.10, 0.30],
                    &[0.01, 0.05, 0.15],
                    &[0.05, 0.20, 0.40],
                    |u, q, r, v| {
                        let on = |today: Date, u: Real, r: Real, v: Real| {
                            analytic_dividend(&process(today, u, q, r, v, &dc), &dividends, &option)
                        };
                        let base = on(today, u, r, v);
                        if base.npv() <= u * 1.0e-5 {
                            return;
                        }
                        let du = u * 1.0e-4;
                        let (up, down) = (on(today, u + du, r, v), on(today, u - du, r, v));
                        let dr = r * 1.0e-4;
                        let dv = v * 1.0e-4;
                        let dt = dc.year_fraction(today - 1, today + 1);
                        let expected = BTreeMap::from([
                            ("delta", (up.npv() - down.npv()) / (2.0 * du)),
                            (
                                "gamma",
                                (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du),
                            ),
                            (
                                "rho",
                                (on(today, u, r + dr, v).npv() - on(today, u, r - dr, v).npv())
                                    / (2.0 * dr),
                            ),
                            (
                                "vega",
                                (on(today, u, r, v + dv).npv() - on(today, u, r, v - dv).npv())
                                    / (2.0 * dv),
                            ),
                            (
                                "theta",
                                (on(today + 1, u, r, v).npv() - on(today - 1, u, r, v).npv()) / dt,
                            ),
                        ]);
                        let calculated = BTreeMap::from([
                            ("delta", base.delta().unwrap()),
                            ("gamma", base.gamma().unwrap()),
                            ("rho", base.rho().unwrap()),
                            ("vega", base.vega().unwrap()),
                            ("theta", base.theta().unwrap()),
                        ]);
                        for (greek, calcl) in calculated {
                            let expct = expected[greek];
                            let error = relative_error(expct, calcl, u);
                            assert!(
                                error <= tolerance,
                                "{t} K={strike} T={length}y q={q} r={r} v={v} {greek}: \
                             expected {expct}, calculated {calcl}, error {error}"
                            );
                        }
                    },
                );
            }
        }
    }
}

#[test]
fn test_fd_european_values() {
    let tolerance = 1.0e-2;
    let today = today();
    let dc = a360();
    for t in TYPES {
        for strike in STRIKES {
            for length in [1, 2] {
                let ex_date = today + years(length);
                let option = VanillaOption::european(PlainVanillaPayoff::new(t, strike), ex_date);
                let dividends = semiannual(today, ex_date, 5.0);
                for_each_market(
                    &[0.0, 0.10, 0.30],
                    &[0.01, 0.05, 0.15],
                    &[0.05, 0.20, 0.40],
                    |u, q, r, v| {
                        let p = process(today, u, q, r, v, &dc);
                        let calculated = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
                            .with_t_grid(40)
                            .with_x_grid(400)
                            .with_dividends(dividends.clone())
                            .with_cash_dividend_model(CashDividendModel::Escrowed)
                            .calculate(&option)
                            .unwrap()
                            .npv();
                        if calculated > u * 1.0e-5 {
                            let expected = analytic_dividend(&p, &dividends, &option).npv();
                            assert!(
                                (calculated - expected).abs() <= tolerance,
                                "{t} K={strike} T={length}y q={q} r={r} v={v}: {calculated} vs {expected}"
                            );
                        }
                    },
                );
            }
        }
    }
}

/// C++ `testFdGreeks`: FD delta and gamma against bumping the FD engine itself.
fn fd_greeks(today: Date, exercise: &Exercise, model: CashDividendModel) {
    let dc = a365();
    for t in TYPES {
        for strike in STRIKES {
            let mut dates = Vec::new();
            let mut d = today + months(3);
            while d < exercise.last_date().unwrap() {
                dates.push(d);
                d += months(6);
            }
            let dividends = dividend_vector(&dates, &vec![5.0; dates.len()]).unwrap();
            let option = VanillaOption::new(PlainVanillaPayoff::new(t, strike), exercise.clone());
            for_each_market(
                &[0.0, 0.10, 0.20],
                &[0.01, 0.05, 0.15],
                &[0.05, 0.20, 0.50],
                |u, q, r, v| {
                    let on = |u: Real| {
                        FdBlackScholesVanillaEngine::new(process(today, u, q, r, v, &dc))
                            .with_dividends(dividends.clone())
                            .with_cash_dividend_model(model)
                            .calculate(&option)
                            .unwrap()
                    };
                    let base = on(u);
                    if base.npv() <= u * 1.0e-5 {
                        return;
                    }
                    let du = u * 1.0e-4;
                    let (up, down) = (on(u + du), on(u - du));
                    for (greek, expct, calcl, tol) in [
                        (
                            "delta",
                            (up.npv() - down.npv()) / (2.0 * du),
                            base.delta().unwrap(),
                            5.0e-3,
                        ),
                        (
                            "gamma",
                            (up.delta().unwrap() - down.delta().unwrap()) / (2.0 * du),
                            base.gamma().unwrap(),
                            7.0e-3,
                        ),
                    ] {
                        let error = relative_error(expct, calcl, u);
                        assert!(
                            error <= tol,
                            "{model:?} {t} K={strike} q={q} r={r} v={v} {greek}: \
                         expected {expct}, calculated {calcl}, error {error}"
                        );
                    }
                },
            );
        }
    }
}

#[test]
fn test_fd_european_greeks() {
    let today = today();
    for length in [1, 2] {
        let exercise = Exercise::european(today + years(length));
        fd_greeks(today, &exercise, CashDividendModel::Spot);
        fd_greeks(today, &exercise, CashDividendModel::Escrowed);
    }
}

#[test]
fn test_fd_american_greeks() {
    let today = today();
    for length in [1, 2] {
        let exercise = Exercise::american(today, today + years(length), false).unwrap();
        fd_greeks(today, &exercise, CashDividendModel::Spot);
    }
}

/// C++ `testFdDegenerate`: no dividends, an empty schedule and zero dividends all
/// give the same value.
fn fd_degenerate(today: Date, exercise: &Exercise, model: CashDividendModel) {
    let p = process(today, 54.625, 0.0, 0.052706, 0.282922, &a360());
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Call, 55.0),
        exercise.clone(),
    );
    let engine = || {
        FdBlackScholesVanillaEngine::new(Arc::clone(&p))
            .with_t_grid(100)
            .with_x_grid(300)
            .with_cash_dividend_model(model)
    };
    let ref_value = engine().calculate(&option).unwrap().npv();
    let value = engine()
        .with_dividends(Vec::new())
        .calculate(&option)
        .unwrap()
        .npv();
    assert!(
        (ref_value - value).abs() <= 1.0e-6,
        "empty set: {value} vs {ref_value}"
    );
    let mut dates = Vec::new();
    for i in 1..=6 {
        dates.push(today + i);
        let dividends = dividend_vector(&dates, &vec![0.0; dates.len()]).unwrap();
        let value = engine()
            .with_dividends(dividends)
            .calculate(&option)
            .unwrap()
            .npv();
        assert!(
            (ref_value - value).abs() <= 1.0e-6,
            "{model:?} {i} null dividends: {value} vs {ref_value}"
        );
    }
}

fn degenerate_dates() -> (Date, Date) {
    (
        Date::new(27, Month::February, 2005).unwrap(),
        Date::new(13, Month::April, 2005).unwrap(),
    )
}

#[test]
fn test_fd_european_degenerate() {
    let (today, ex_date) = degenerate_dates();
    let exercise = Exercise::european(ex_date);
    fd_degenerate(today, &exercise, CashDividendModel::Spot);
    fd_degenerate(today, &exercise, CashDividendModel::Escrowed);
}

#[test]
fn test_fd_american_degenerate() {
    let (today, ex_date) = degenerate_dates();
    let exercise = Exercise::american(today, ex_date, false).unwrap();
    fd_degenerate(today, &exercise, CashDividendModel::Spot);
    fd_degenerate(today, &exercise, CashDividendModel::Escrowed);
}

/// C++ `testFdDividendAtTZero`: today's dividend is taken into account; the spot
/// model has a stopping time at `0`, so it provides no theta.
fn fd_dividend_at_t_zero(today: Date, exercise: &Exercise, model: CashDividendModel) {
    let p = process(today, 54.625, 0.0, 0.0, 0.282922, &a360());
    let payoff = PlainVanillaPayoff::new(OptionType::Call, 55.0);
    let dividends = dividend_vector(&[today], &[1.0]).unwrap();
    let results = FdBlackScholesVanillaEngine::new(Arc::clone(&p))
        .with_t_grid(50)
        .with_x_grid(400)
        .with_dividends(dividends.clone())
        .with_cash_dividend_model(model)
        .calculate(&VanillaOption::new(payoff, exercise.clone()))
        .unwrap();
    match model {
        CashDividendModel::Spot => assert!(results.theta().is_err(), "spot model theta"),
        CashDividendModel::Escrowed => assert!(results.theta().is_ok(), "escrowed model theta"),
    }
    let european = VanillaOption::european(payoff, exercise.last_date().unwrap());
    let expected = analytic_dividend(&p, &dividends, &european).npv();
    assert!(
        (results.npv() - expected).abs() <= 1e-4,
        "{model:?}: {} vs {expected}",
        results.npv()
    );
}

#[test]
fn test_fd_european_with_dividend_today() {
    let (today, ex_date) = degenerate_dates();
    let exercise = Exercise::european(ex_date);
    fd_dividend_at_t_zero(today, &exercise, CashDividendModel::Spot);
    fd_dividend_at_t_zero(today, &exercise, CashDividendModel::Escrowed);
}

#[test]
fn test_fd_american_with_dividend_today() {
    let (today, ex_date) = degenerate_dates();
    let exercise = Exercise::american(today, ex_date, false).unwrap();
    fd_dividend_at_t_zero(today, &exercise, CashDividendModel::Spot);
}

#[test]
fn test_escrowed_dividend_model() {
    let today = Date::new(12, Month::October, 2019).unwrap();
    let p = process(today, 100.0, 0.063, 0.094, 0.3, &a365());
    let option = VanillaOption::european(
        PlainVanillaPayoff::new(OptionType::Put, 100.0),
        today + years(1),
    );
    let dividends = dividend_vector(&[today + months(3), today + months(9)], &[8.3, 6.8]).unwrap();
    let analytic = analytic_dividend(&p, &dividends, &option);
    let pde = FdBlackScholesVanillaEngine::new(p)
        .with_t_grid(50)
        .with_x_grid(200)
        .with_damping_steps(1)
        .with_dividends(dividends)
        .with_cash_dividend_model(CashDividendModel::Escrowed)
        .calculate(&option)
        .unwrap();
    let tol = 0.0025;
    assert!(
        (pde.npv() - analytic.npv()).abs() <= tol,
        "NPV {} vs {}",
        pde.npv(),
        analytic.npv()
    );
    assert!(
        (pde.delta().unwrap() - analytic.delta().unwrap()).abs() <= tol,
        "delta {} vs {}",
        pde.delta().unwrap(),
        analytic.delta().unwrap()
    );
}

#[test]
fn test_american_options_with_escrowed_dividends() {
    let dc = a365();
    let today = Date::new(26, Month::October, 2025).unwrap();
    let maturity_date = today + months(18);
    let maturity_time = dc.year_fraction(today, maturity_date);
    let (spot, v, dividend) = (100.0, 0.3, 5.0);
    for t in TYPES {
        for dividend_date in [
            today,
            Date::new(1, Month::January, 2026).unwrap(),
            Date::new(1, Month::January, 2027).unwrap(),
            maturity_date,
        ] {
            let option = VanillaOption::new(
                PlainVanillaPayoff::new(t, 95.0),
                Exercise::american_until(maturity_date, false),
            );
            let dividends = dividend_vector(&[dividend_date], &[dividend]).unwrap();
            let npv = |vol: Real, model: CashDividendModel| {
                FdBlackScholesVanillaEngine::new(process(today, spot, 0.05, 0.15, vol, &dc))
                    .with_t_grid(100)
                    .with_x_grid(400)
                    .with_dividends(dividends.clone())
                    .with_cash_dividend_model(model)
                    .calculate(&option)
                    .unwrap()
                    .npv()
            };
            let escrowed = npv(v, CashDividendModel::Escrowed);
            // spot-model volatility matching the escrowed model's variance
            let ratio = (spot - dividend) / spot;
            let spot_vol = ((v * v * dc.year_fraction(today, dividend_date) * ratio * ratio
                + v * v * dc.year_fraction(dividend_date, maturity_date))
                / maturity_time)
                .sqrt();
            let cash = npv(spot_vol, CashDividendModel::Spot);
            assert!(
                (cash - escrowed).abs() <= 0.1,
                "{t} dividend {dividend_date}: escrowed {escrowed}, spot {cash}"
            );
        }
    }
}

/// `ZeroCurve` on Actual/365 (C++'s defaults: linear in continuous zero
/// rates).
fn zero_curve(dates: Vec<Date>, rates: Vec<Real>) -> Arc<dyn YieldTermStructure> {
    Arc::new(ZeroCurve::new(dates, rates, a365()).unwrap())
}

/// A process on curves and a `BlackVarianceCurve` (C++'s process picks the
/// curve's exact local volatility by its type; the port's has a
/// constructor for it).
fn variance_curve_process(
    today: Date,
    q: Arc<dyn YieldTermStructure>,
    r: Arc<dyn YieldTermStructure>,
    vol_dates: &[Date],
    vols: &[Real],
) -> Arc<GeneralizedBlackScholesProcess> {
    let curve = BlackVarianceCurve::new(
        today,
        vol_dates,
        vols,
        a365(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(100.0).into_arc(),
        q,
        r,
        Arc::new(curve),
    ))
}

/// Relative tolerance against QuantLib's values.
const CASH_DIVIDEND_QUANTLIB_TOLERANCE: Real = 1e-10;

fn assert_quantlib(what: &str, calculated: Real, quantlib: Real) {
    let error = (calculated - quantlib).abs() / quantlib.abs().max(1.0);
    assert!(
        error <= CASH_DIVIDEND_QUANTLIB_TOLERANCE,
        "{what}: QuantLib {quantlib}, calculated {calculated}, error {error:e}"
    );
}

const MODELS: [CashDividendModel; 2] = [CashDividendModel::Spot, CashDividendModel::Escrowed];

/// C++ `testCashDividendEuropeanEngine`: against the FD engine on term
/// structures of rates and volatility, with dividends before today and
/// after maturity among them, both dividend models.
#[test]
#[expect(clippy::too_many_lines, reason = "C++'s market and 32 values")]
fn test_cash_dividend_european_engine() {
    // QuantLib's FD and cash-dividend values, in loop order
    const QUANTLIB: [[Real; 2]; 32] = [
        [35.272021329998765, 35.270853462568297],
        [18.783886582685394, 18.783183293825953],
        [14.026061699635777, 14.025500068352219],
        [8.1743546768134934, 8.1739401981411302],
        [42.111024147863766, 42.10933697418308],
        [26.708731721986076, 26.707580036291922],
        [21.71710472257298, 21.71611426844709],
        [14.867067027755487, 14.866310971974725],
        [5.7631755103435678, 5.7645103979969612],
        [26.379668310159751, 26.380875185967845],
        [40.17403517815363, 40.175209438850729],
        [71.426606217541007, 71.427684525352859],
        [4.9988179937135184, 4.9994606165485749],
        [21.465570569799617, 21.466012003237495],
        [32.408304732009533, 32.408700397682701],
        [57.426851454742369, 57.427205425790412],
        [33.837900417922363, 33.837086658567785],
        [16.75265304279732, 16.752312742791847],
        [12.087393814878576, 12.087215223527105],
        [6.6230777176017384, 6.62309893459362],
        [41.026840475227367, 41.025502805006532],
        [24.947087632539148, 24.946430808298146],
        [19.885208733319281, 19.884772248491387],
        [13.129721302818574, 13.129586385757023],
        [4.3307698851356742, 4.3307435939964538],
        [24.350132763298639, 24.350004634933743],
        [38.237058530839747, 38.236924594025609],
        [69.87700853614146, 69.876843261805334],
        [3.9156523763516047, 3.9156264473720284],
        [19.704920546248513, 19.704862775243729],
        [30.577393935852676, 30.577358377726995],
        [55.690478331076378, 55.690480839572714],
    ];
    let today = Date::new(1, Month::January, 2024).unwrap();
    let d = |day, month, year| Date::new(day, month, year).unwrap();
    let r_ts = zero_curve(
        vec![
            today,
            d(1, Month::May, 2024),
            d(1, Month::November, 2024),
            d(1, Month::January, 2027),
        ],
        vec![0.3, 0.15, 0.1, 0.15],
    );
    let q_ts = zero_curve(
        vec![
            today,
            d(1, Month::May, 2024),
            d(1, Month::November, 2025),
            d(1, Month::January, 2027),
        ],
        vec![0.05, 0.03, 0.1, 0.05],
    );
    let process = variance_curve_process(
        today,
        q_ts,
        r_ts,
        &[
            d(2, Month::January, 2024),
            d(1, Month::July, 2024),
            d(1, Month::August, 2024),
            d(1, Month::January, 2027),
        ],
        &[0.3, 0.4, 0.42, 0.5],
    );
    let dividends = dividend_vector(
        &[
            d(1, Month::April, 2024),
            d(1, Month::November, 2024),
            d(1, Month::October, 2024),
            d(1, Month::April, 2026),
            d(27, Month::March, 2028),
            d(1, Month::October, 2023),
        ],
        &[4.0, 10.0, 2.0, 5.0, 25.0, 15.0],
    )
    .unwrap();
    let mut quantlib = QUANTLIB.iter();
    for model in MODELS {
        let fd = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
            .with_t_grid(100)
            .with_x_grid(800)
            .with_dividends(dividends.clone())
            .with_cash_dividend_model(model);
        let cash = CashDividendEuropeanEngine::new(Arc::clone(&process), dividends.clone())
            .with_cash_dividend_model(model);
        for option_type in TYPES {
            for maturity in [d(1, Month::April, 2026), d(1, Month::January, 2027)] {
                for strike in [50.0, 100.0, 125.0, 175.0] {
                    let option = VanillaOption::new(
                        PlainVanillaPayoff::new(option_type, strike),
                        Exercise::european(maturity),
                    );
                    let case = format!("{model:?} {option_type:?} {maturity} K={strike}");
                    let fd_npv = fd.calculate(&option).unwrap().value;
                    let cash_npv = cash.calculate(&option).unwrap().value;
                    assert!(
                        (fd_npv - cash_npv).abs() <= 0.005,
                        "{case}: FD {fd_npv}, cash {cash_npv}"
                    );
                    let [q_fd, q_cash] = quantlib.next().unwrap();
                    assert_quantlib(&format!("{case} FD"), fd_npv, *q_fd);
                    assert_quantlib(&format!("{case} cash dividend"), cash_npv, *q_cash);
                }
            }
        }
    }
}

/// C++ `testCashDividendEuropeanEngineWithManyDividends`: 262 small random
/// dividends (C++'s Mersenne twister, seed 1234), against the FD engine.
#[test]
fn test_cash_dividend_european_engine_with_many_dividends() {
    // QuantLib's FD and cash-dividend values
    const QUANTLIB: [Real; 2] = [13.845013487108449, 13.824332825988206];
    let today = Date::new(9, Month::November, 2025).unwrap();
    let d = |day, month, year| Date::new(day, month, year).unwrap();
    let maturity = today + years(2);
    let process = variance_curve_process(
        today,
        Arc::new(FlatForward::continuous(today, 0.05, a365()).unwrap()),
        zero_curve(
            vec![
                today,
                d(1, Month::May, 2026),
                d(1, Month::November, 2027),
                d(1, Month::January, 2032),
            ],
            vec![0.05, 0.075, 0.04, 0.06],
        ),
        &[
            d(2, Month::January, 2026),
            d(1, Month::July, 2026),
            d(1, Month::August, 2027),
            d(1, Month::January, 2032),
        ],
        &[0.3, 0.4, 0.42, 0.5],
    );
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Call, 110.0),
        Exercise::european(maturity),
    );
    let mut rng = MersenneTwisterUniformRng::new(1234);
    let mut dates = vec![today - months(1)];
    let mut amounts = vec![1.0];
    while *dates.last().unwrap() < maturity + months(1) {
        let days = 1 + i32::try_from(rng.next_int32() % 5).unwrap();
        let next = *dates.last().unwrap() + days;
        dates.push(next);
        amounts.push(0.1 * rng.next_real());
    }
    assert_eq!(dates.len(), 262);
    let dividends = dividend_vector(&dates, &amounts).unwrap();

    let expected = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
        .with_t_grid(10)
        .with_x_grid(500)
        .with_dividends(dividends.clone())
        .calculate(&option)
        .unwrap()
        .value;
    let calculated = CashDividendEuropeanEngine::new(process, dividends)
        .calculate(&option)
        .unwrap()
        .value;
    assert!(
        (expected - calculated).abs() <= 0.04,
        "FD {expected}, cash {calculated}"
    );
    assert_quantlib("FD", expected, QUANTLIB[0]);
    assert_quantlib("cash dividend", calculated, QUANTLIB[1]);
}

/// C++ `testCashDividendEuropeanEngineWithSingleDividends`: one dividend
/// yesterday, today, tomorrow, in six months, at maturity and after it,
/// both models, against the FD engine.
#[test]
fn test_cash_dividend_european_engine_with_single_dividends() {
    // QuantLib's FD and cash-dividend values, in loop order
    const QUANTLIB: [[Real; 2]; 24] = [
        [14.06442900222191, 14.063853595410551],
        [12.783488630811334, 12.783310989379713],
        [14.06442900222191, 14.063853595410551],
        [12.783488630811334, 12.783310989379713],
        [11.464620721871947, 11.463918522718435],
        [14.823537109768747, 14.823046607380672],
        [11.464343355321697, 11.463918522718435],
        [14.823261274142801, 14.823046607380672],
        [11.465685227790717, 11.46502165439929],
        [14.824919350080176, 14.824467535608576],
        [11.464174125111532, 11.463749298953074],
        [14.82340985296338, 14.823195180162367],
        [11.665593137778853, 11.664947638646439],
        [15.082375181840119, 15.081952946677156],
        [11.433543044999777, 11.433119910355702],
        [14.850340459893301, 14.850125218386419],
        [12.068032638045798, 12.067282655493086],
        [15.60370722598531, 15.603206955137544],
        [11.370387635801542, 11.369968079685371],
        [14.906108706701097, 14.905892379329829],
        [14.06442900222191, 14.063853595410551],
        [12.783488630811334, 12.783310989379713],
        [14.06442900222191, 14.063853595410551],
        [12.783488630811334, 12.783310989379713],
    ];
    let today = Date::new(11, Month::November, 2025).unwrap();
    let maturity = today + months(18);
    let process = process(today, 100.0, 0.05, 0.025, 0.3, &a365());
    let exercise = Exercise::european(maturity);
    let mut quantlib = QUANTLIB.iter();
    for date in [
        today - 1,
        today,
        today + 1,
        today + months(6),
        maturity,
        maturity + 1,
    ] {
        for model in MODELS {
            let dividends = dividend_vector(&[date], &[5.0]).unwrap();
            let fd = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
                .with_t_grid(200)
                .with_x_grid(400)
                .with_dividends(dividends.clone())
                .with_cash_dividend_model(model);
            let cash = CashDividendEuropeanEngine::new(Arc::clone(&process), dividends)
                .with_cash_dividend_model(model);
            for option_type in TYPES {
                let option = VanillaOption::new(
                    PlainVanillaPayoff::new(option_type, 95.0),
                    exercise.clone(),
                );
                let case = format!("{model:?} {option_type:?} dividend on {date}");
                let expected = fd.calculate(&option).unwrap().value;
                let calculated = cash.calculate(&option).unwrap().value;
                assert!(
                    (expected - calculated).abs() <= 0.001,
                    "{case}: FD {expected}, cash {calculated}"
                );
                let [q_fd, q_cash] = quantlib.next().unwrap();
                assert_quantlib(&format!("{case} FD"), expected, *q_fd);
                assert_quantlib(&format!("{case} cash dividend"), calculated, *q_cash);
            }
        }
    }
}

/// C++ `testZeroStrikeCallWithCashDividends`: a zero-strike call is worth
/// the dividend-adjusted forward (FD with escrowed dividends, and the cash
/// dividend engine with spot dividends), and its American version the spot.
#[test]
fn test_zero_strike_call_with_cash_dividends() {
    // QuantLib's FD European, cash-dividend and FD American values
    const QUANTLIB: [[Real; 3]; 3] = [
        [89.199905271721391, 89.199630000467664, 99.99999999900632],
        [89.226544359764148, 89.226269006305941, 99.999999999006022],
        [89.343209271202539, 89.342933557709486, 99.999999999004757],
    ];
    let today = Date::new(26, Month::October, 2025).unwrap();
    let maturity = today + years(1);
    let process = process(today, 100.0, 0.063, 0.094, 0.3, &a365());
    let q_ts = process.dividend_yield();
    let r_ts = process.risk_free_rate();
    let dividend = 5.0;
    let call = PlainVanillaPayoff::new(OptionType::Call, 0.0);
    let european = VanillaOption::new(call, Exercise::european(maturity));
    let american = VanillaOption::new(call, Exercise::american(today, maturity, false).unwrap());
    let dates = [today, Date::new(1, Month::January, 2026).unwrap(), maturity];
    for (date, [q_fd, q_cash, q_american]) in dates.into_iter().zip(QUANTLIB) {
        let dividends = dividend_vector(&[date], &[dividend]).unwrap();
        let fd = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
            .with_t_grid(100)
            .with_x_grid(400)
            .with_dividends(dividends.clone())
            .with_cash_dividend_model(CashDividendModel::Escrowed);
        let q_maturity = q_ts.discount(maturity, false).unwrap();
        let expected = 100.0 * q_maturity
            - dividend * r_ts.discount(date, false).unwrap() / q_ts.discount(date, false).unwrap()
                * q_maturity;
        let tol = 1e-3;
        let fd_npv = fd.calculate(&european).unwrap().value;
        assert!(
            (fd_npv - expected).abs() <= tol,
            "{date}: FD {fd_npv}, expected {expected}"
        );
        let cash_npv = CashDividendEuropeanEngine::new(Arc::clone(&process), dividends)
            .calculate(&european)
            .unwrap()
            .value;
        assert!(
            (cash_npv - expected).abs() <= tol,
            "{date}: cash {cash_npv}, expected {expected}"
        );
        let american_npv = fd.calculate(&american).unwrap().value;
        assert!(
            (american_npv - 100.0).abs() <= tol,
            "{date}: American {american_npv}"
        );
        assert_quantlib(&format!("{date} FD"), fd_npv, q_fd);
        assert_quantlib(&format!("{date} cash dividend"), cash_npv, q_cash);
        assert_quantlib(&format!("{date} American"), american_npv, q_american);
    }
}

/// The cash-dividend engine's argument checks and expired options; without
/// dividends it is the Black-Scholes engine.
#[test]
fn test_cash_dividend_european_engine_errors_and_expiry() {
    let process = process(today(), 100.0, 0.02, 0.05, 0.25, &a365());
    let dividends = dividend_vector(&[today() + months(3)], &[2.0]).unwrap();
    let engine = CashDividendEuropeanEngine::new(Arc::clone(&process), dividends);
    let call = PlainVanillaPayoff::new(OptionType::Call, 100.0);
    let american = VanillaOption::new(
        call,
        Exercise::american(today(), today() + years(1), false).unwrap(),
    );
    assert!(
        engine
            .calculate(&american)
            .unwrap_err()
            .to_string()
            .contains("not an European option")
    );
    let digital = VanillaOption::new(
        rustingale_core::CashOrNothingPayoff::new(OptionType::Call, 100.0, 1.0),
        Exercise::european(today() + years(1)),
    );
    assert!(
        engine
            .calculate(&digital)
            .unwrap_err()
            .to_string()
            .contains("non-striked payoff given")
    );
    let expired = VanillaOption::new(call, Exercise::european(today() - 1));
    assert_eq!(engine.calculate(&expired).unwrap().value, 0.0);
    // expiring today, the option is still alive: it pays its intrinsic value
    let in_the_money = PlainVanillaPayoff::new(OptionType::Call, 90.0);
    let today_expiry = VanillaOption::new(in_the_money, Exercise::european(today()));
    let value = engine.calculate(&today_expiry).unwrap().value;
    assert!((value - 10.0).abs() <= 1e-12, "expiring today: {value}");

    let option = VanillaOption::new(call, Exercise::european(today() + years(1)));
    let without = CashDividendEuropeanEngine::new(Arc::clone(&process), vec![])
        .calculate(&option)
        .unwrap()
        .value;
    let black_scholes = AnalyticEuropeanEngine::new(Arc::clone(&process))
        .calculate(&option)
        .unwrap()
        .value;
    assert_eq!(without, black_scholes);

    // a zero dividend is dropped, as in C++; kept, it would move the
    // spot model's basket a little
    let zero = dividend_vector(&[today() + months(3)], &[0.0]).unwrap();
    let put = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Put, 105.0),
        Exercise::european(today() + years(1)),
    );
    let with_zero = CashDividendEuropeanEngine::new(Arc::clone(&process), zero)
        .calculate(&put)
        .unwrap()
        .value;
    let none = CashDividendEuropeanEngine::new(Arc::clone(&process), vec![])
        .calculate(&put)
        .unwrap()
        .value;
    assert_eq!(with_zero, none);
}
