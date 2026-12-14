//! Port of QuantLib `test-suite/quantooption.cpp`.
//!
//! C++ reprices one option after setting quotes and moving the global
//! evaluation date. Here each scenario builds its own immutable market and
//! engine; a moved evaluation date is a market built on that date.
//! `Date::todaysDate()` is replaced by a fixed date. C++'s
//! `QuantoVanillaOption` and `QuantoForwardVanillaOption` are the plain
//! options priced by a `QuantoEngine`.

use std::collections::BTreeMap;
use std::sync::Arc;

use rustingale_core::{OptionType, PlainVanillaPayoff, Real, Result, SimpleQuote};
use rustingale_engines::{
    AnalyticEuropeanEngine, ForwardPerformanceVanillaEngine, ForwardVanillaEngine, QuantoEngine,
};
use rustingale_instruments::{
    ForwardVanillaOption, OneAssetOption, OptionResults, PricingEngine, QuantoOptionResults,
    VanillaOption,
};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{BlackConstantVol, BlackVolTermStructure};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

const CALL: OptionType = OptionType::Call;
const PUT: OptionType = OptionType::Put;

fn today() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn dc() -> DayCounter {
    DayCounter::new(Actual360::new())
}

/// C++ `timeToDays` (Actual/360 days).
fn time_to_days(today: Date, t: Real) -> Date {
    today + (t * 360.0 + 0.5) as i32
}

fn flat_rate(today: Date, r: Real) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc()).unwrap())
}

fn flat_vol(today: Date, v: Real) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::new(NullCalendar::new()),
        v,
        dc(),
    ))
}

/// A quanto market: the underlying's (spot, q, r, vol) and the exchange
/// rate's (foreign rate, vol, correlation), all on `today`.
#[derive(Debug, Clone, Copy)]
struct Market {
    today: Date,
    s: Real,
    q: Real,
    r: Real,
    v: Real,
    fxr: Real,
    fxv: Real,
    corr: Real,
}

impl Market {
    fn engine<F>(self, factory: F) -> QuantoEngine<F> {
        let process = Arc::new(
            GeneralizedBlackScholesProcess::with_constant_vol(
                SimpleQuote::new(self.s).into_arc(),
                flat_rate(self.today, self.q),
                flat_rate(self.today, self.r),
                flat_vol(self.today, self.v),
            )
            .unwrap(),
        );
        QuantoEngine::new(
            process,
            flat_rate(self.today, self.fxr),
            flat_vol(self.today, self.fxv) as Arc<dyn BlackVolTermStructure>,
            SimpleQuote::new(self.corr).into_arc(),
            factory,
        )
    }
}

#[expect(clippy::unnecessary_wraps, reason = "the engine factory signature")]
fn analytic(p: Arc<GeneralizedBlackScholesProcess>) -> Result<AnalyticEuropeanEngine> {
    Ok(AnalyticEuropeanEngine::new(p))
}

#[expect(clippy::unnecessary_wraps, reason = "the engine factory signature")]
fn forward(p: Arc<GeneralizedBlackScholesProcess>) -> Result<ForwardVanillaEngine> {
    Ok(ForwardVanillaEngine::analytic(p))
}

#[expect(clippy::unnecessary_wraps, reason = "the engine factory signature")]
fn forward_performance(
    p: Arc<GeneralizedBlackScholesProcess>,
) -> Result<ForwardPerformanceVanillaEngine> {
    Ok(ForwardPerformanceVanillaEngine::analytic(p))
}

fn forward_option(
    option_type: OptionType,
    moneyness: Real,
    reset: Date,
    expiry: Date,
) -> ForwardVanillaOption {
    ForwardVanillaOption::new(
        moneyness,
        reset,
        PlainVanillaPayoff::new(option_type, 0.0),
        Exercise::european(expiry),
    )
    .unwrap()
}

/// C++ `relativeError`.
fn relative_error(x1: Real, x2: Real, reference: Real) -> Real {
    if reference == 0.0 {
        (x1 - x2).abs()
    } else {
        (x1 - x2).abs() / reference
    }
}

/// Haug, "Option pricing formulas", McGraw-Hill 1998, pp. 105-106 and the VBA code.
#[test]
fn test_values() {
    let today = today();
    // type, strike, spot, q, r, t, vol, fx rate, fx vol, correlation, value
    let values = [
        (
            CALL,
            105.0,
            100.0,
            0.04,
            0.08,
            0.5,
            0.2,
            0.05,
            0.10,
            0.3,
            5.3280 / 1.5,
        ),
        (
            PUT, 105.0, 100.0, 0.04, 0.08, 0.5, 0.2, 0.05, 0.10, 0.3, 8.1636,
        ),
    ];
    for (option_type, strike, s, q, r, t, v, fxr, fxv, corr, expected) in values {
        let market = Market {
            today,
            s,
            q,
            r,
            v,
            fxr,
            fxv,
            corr,
        };
        let option = VanillaOption::european(
            PlainVanillaPayoff::new(option_type, strike),
            time_to_days(today, t),
        );
        let calculated = market
            .engine(analytic)
            .calculate(&option)
            .unwrap()
            .results
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-4,
            "{option_type:?} K={strike}: expected {expected}, calculated {calculated}"
        );
    }
}

/// `(type, moneyness, spot, q, r, reset, maturity, vol, fx rate, fx vol,
/// correlation, value)` (C++ `QuantoForwardOptionData`; tolerance 1e-4).
type QuantoForwardOptionData = (
    OptionType,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
    Real,
);

fn check_forward_values<F, E>(values: &[QuantoForwardOptionData], factory: F)
where
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> Result<E> + Copy,
    E: PricingEngine<ForwardVanillaOption, Results = OptionResults>,
{
    let today = today();
    for &(option_type, moneyness, s, q, r, start, t, v, fxr, fxv, corr, expected) in values {
        let market = Market {
            today,
            s,
            q,
            r,
            v,
            fxr,
            fxv,
            corr,
        };
        let option = forward_option(
            option_type,
            moneyness,
            time_to_days(today, start),
            time_to_days(today, t),
        );
        let calculated = market
            .engine(factory)
            .calculate(&option)
            .unwrap()
            .results
            .value;
        assert!(
            (calculated - expected).abs() <= 1e-4,
            "{option_type:?} moneyness {moneyness} reset {start}: expected {expected}, calculated {calculated}"
        );
    }
}

#[test]
fn test_forward_values() {
    check_forward_values(
        &[
            // reset 0: quanto (not forward) options
            (
                CALL,
                1.05,
                100.0,
                0.04,
                0.08,
                0.00,
                0.5,
                0.20,
                0.05,
                0.10,
                0.3,
                5.3280 / 1.5,
            ),
            (
                PUT, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 8.1636,
            ),
            // quanto forward options (cursory checked against FinCAD 7)
            (
                CALL, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 2.0171,
            ),
            (
                PUT, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 6.7296,
            ),
        ],
        forward,
    );
}

#[test]
fn test_forward_performance_values() {
    check_forward_values(
        &[
            // reset 0: one hundredth of the non-performance version
            (
                CALL,
                1.05,
                100.0,
                0.04,
                0.08,
                0.00,
                0.5,
                0.20,
                0.05,
                0.10,
                0.3,
                5.3280 / 150.0,
            ),
            (
                PUT, 1.05, 100.0, 0.04, 0.08, 0.00, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0816,
            ),
            // roughly one hundredth of the non-performance version
            (
                CALL, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0201,
            ),
            (
                PUT, 1.05, 100.0, 0.04, 0.08, 0.25, 0.5, 0.20, 0.05, 0.10, 0.3, 0.0672,
            ),
        ],
        forward_performance,
    );
}

/// Every Greek and quanto sensitivity against bump-and-reprice, relative to
/// the spot at 1e-5, over C++'s market grid (`testGreeks`, `testForwardGreeks`).
#[expect(clippy::too_many_lines, reason = "C++'s nested scenario loops")]
fn check_quanto_greeks<I, F, E>(option: &I, label: &str, factory: F)
where
    I: OneAssetOption,
    F: Fn(Arc<GeneralizedBlackScholesProcess>) -> Result<E> + Copy,
    E: PricingEngine<I, Results = OptionResults>,
{
    let today = today();
    let dt = dc().year_fraction(today - 1, today + 1);
    let price = |m: Market| -> QuantoOptionResults { m.engine(factory).calculate(option).unwrap() };
    let u = 100.0;
    let rates = [0.01, 0.05, 0.15];
    let vols = [0.11, 1.20];
    for q in [0.04, 0.05] {
        for r in rates {
            for v in vols {
                for fxr in rates {
                    for fxv in vols {
                        for corr in [0.10, 0.90] {
                            let m = Market {
                                today,
                                s: u,
                                q,
                                r,
                                v,
                                fxr,
                                fxv,
                                corr,
                            };
                            let results = price(m);
                            if results.results.value <= u * 1.0e-5 {
                                continue;
                            }
                            let central = |up: Market, down: Market, h: Real| {
                                (price(up).results.value - price(down).results.value) / (2.0 * h)
                            };
                            let du = u * 1.0e-4;
                            let (up, down) = (
                                price(Market { s: u + du, ..m }),
                                price(Market { s: u - du, ..m }),
                            );
                            let (dr, dq, dv) = (r * 1.0e-4, q * 1.0e-4, v * 1.0e-4);
                            let (dfxr, dfxv, dcorr) = (fxr * 1.0e-4, fxv * 1.0e-4, corr * 1.0e-4);
                            let mut expected = BTreeMap::new();
                            expected.insert(
                                "delta",
                                (up.results.value - down.results.value) / (2.0 * du),
                            );
                            expected.insert(
                                "gamma",
                                (up.results.delta().unwrap() - down.results.delta().unwrap())
                                    / (2.0 * du),
                            );
                            expected.insert(
                                "rho",
                                central(Market { r: r + dr, ..m }, Market { r: r - dr, ..m }, dr),
                            );
                            expected.insert(
                                "divRho",
                                central(Market { q: q + dq, ..m }, Market { q: q - dq, ..m }, dq),
                            );
                            expected.insert(
                                "vega",
                                central(Market { v: v + dv, ..m }, Market { v: v - dv, ..m }, dv),
                            );
                            expected.insert(
                                "qrho",
                                central(
                                    Market {
                                        fxr: fxr + dfxr,
                                        ..m
                                    },
                                    Market {
                                        fxr: fxr - dfxr,
                                        ..m
                                    },
                                    dfxr,
                                ),
                            );
                            expected.insert(
                                "qvega",
                                central(
                                    Market {
                                        fxv: fxv + dfxv,
                                        ..m
                                    },
                                    Market {
                                        fxv: fxv - dfxv,
                                        ..m
                                    },
                                    dfxv,
                                ),
                            );
                            expected.insert(
                                "qlambda",
                                central(
                                    Market {
                                        corr: corr + dcorr,
                                        ..m
                                    },
                                    Market {
                                        corr: corr - dcorr,
                                        ..m
                                    },
                                    dcorr,
                                ),
                            );
                            expected.insert(
                                "theta",
                                (price(Market {
                                    today: today + 1,
                                    ..m
                                })
                                .results
                                .value
                                    - price(Market {
                                        today: today - 1,
                                        ..m
                                    })
                                    .results
                                    .value)
                                    / dt,
                            );
                            let calculated = [
                                ("delta", results.results.delta()),
                                ("gamma", results.results.gamma()),
                                ("theta", results.results.theta()),
                                ("rho", results.results.rho()),
                                ("divRho", results.results.dividend_rho()),
                                ("vega", results.results.vega()),
                                ("qrho", results.qrho()),
                                ("qvega", results.qvega()),
                                ("qlambda", results.qlambda()),
                            ];
                            for (greek, calculated) in calculated {
                                let calculated = calculated.unwrap();
                                let expected = expected[greek];
                                let error = relative_error(expected, calculated, u);
                                assert!(
                                    error <= 1.0e-5,
                                    "{label} q={q} r={r} v={v} fxr={fxr} fxv={fxv} corr={corr}: {greek} \
                                     expected {expected}, calculated {calculated}, error {error}"
                                );
                            }
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_greeks() {
    let expiry = today() + Period::new(2, TimeUnit::Years);
    for option_type in [CALL, PUT] {
        for strike in [50.0, 99.5, 100.0, 100.5, 150.0] {
            let option =
                VanillaOption::european(PlainVanillaPayoff::new(option_type, strike), expiry);
            check_quanto_greeks(&option, &format!("{option_type:?} K={strike}"), analytic);
        }
    }
}

#[test]
fn test_forward_greeks() {
    let today = today();
    let expiry = today + Period::new(2, TimeUnit::Years);
    for option_type in [CALL, PUT] {
        for moneyness in [0.9, 1.0, 1.1] {
            for start_months in [6, 9] {
                let reset = today + Period::new(start_months, TimeUnit::Months);
                let option = forward_option(option_type, moneyness, reset, expiry);
                let label = format!("{option_type:?} moneyness {moneyness} reset {start_months}M");
                check_quanto_greeks(&option, &label, forward);
            }
        }
    }
}

/// Rust-only: with no foreign-rate or volatility difference the quanto
/// option is the plain option on the adjusted dividend yield, and with zero
/// correlation and equal rates the plain option itself.
#[test]
fn test_quanto_reduces_to_plain() {
    let today = today();
    let expiry = today + 180;
    let option = VanillaOption::european(PlainVanillaPayoff::new(CALL, 105.0), expiry);
    let market = Market {
        today,
        s: 100.0,
        q: 0.04,
        r: 0.08,
        v: 0.2,
        fxr: 0.08,
        fxv: 0.1,
        corr: 0.0,
    };
    let quanto = market.engine(analytic).calculate(&option).unwrap();
    let plain = AnalyticEuropeanEngine::new(Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(100.0).into_arc(),
            flat_rate(today, 0.04),
            flat_rate(today, 0.08),
            flat_vol(today, 0.2),
        )
        .unwrap(),
    ))
    .calculate(&option)
    .unwrap();
    assert!((quanto.results.value - plain.value).abs() < 1e-12);
    assert!((quanto.results.delta().unwrap() - plain.delta.unwrap()).abs() < 1e-12);
    assert!((quanto.qrho().unwrap() + plain.dividend_rho.unwrap()).abs() < 1e-12);
    // a non-positive spot is rejected
    let bad = Market { s: 0.0, ..market };
    assert!(bad.engine(analytic).calculate(&option).is_err());
}

mod fd {
    use std::sync::{Arc, RwLock};

    use rustingale_cashflows::dividend_vector;
    use rustingale_core::{OptionType, PlainVanillaPayoff, Real, SimpleQuote};
    use rustingale_engines::{FdBlackScholesVanillaEngine, FdHestonVanillaEngine};
    use rustingale_instruments::{PricingEngine, VanillaOption};
    use rustingale_math::distributions::InverseCumulativeNormal;
    use rustingale_methods::finitedifferences::{Fdm1dMesher, FdmSchemeDesc};
    use rustingale_models::equity::HestonModel;
    use rustingale_models::finitedifferences::{
        FdmBlackScholesMesherParams, FdmQuantoHelper, fdm_black_scholes_mesher,
    };
    use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
    use rustingale_termstructures::volatility::{
        BlackConstantVol, BlackVolTermStructure, LocalConstantVol, LocalVolTermStructure,
    };
    use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
    use rustingale_time::calendars::null_calendar::NullCalendar;
    use rustingale_time::daycounters::{Actual360, Actual365Fixed};
    use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

    use super::{Market, analytic, time_to_days};

    fn rate(today: Date, r: Real, dc: &DayCounter) -> Arc<dyn YieldTermStructure> {
        Arc::new(FlatForward::continuous(today, r, dc.clone()).unwrap())
    }

    fn vol(today: Date, v: Real, dc: &DayCounter) -> Arc<BlackConstantVol> {
        Arc::new(BlackConstantVol::new(
            today,
            Calendar::new(NullCalendar::new()),
            v,
            dc.clone(),
        ))
    }

    fn bsm(
        today: Date,
        s: Real,
        q: Real,
        r: Real,
        v: Real,
        dc: &DayCounter,
    ) -> GeneralizedBlackScholesProcess {
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(s).into_arc(),
            rate(today, q, dc),
            rate(today, r, dc),
            vol(today, v, dc),
        )
        .unwrap()
    }

    fn quanto_helper(
        today: Date,
        r: Real,
        fxr: Real,
        fxv: Real,
        corr: Real,
        dc: &DayCounter,
    ) -> Arc<FdmQuantoHelper> {
        Arc::new(FdmQuantoHelper::new(
            rate(today, r, dc),
            rate(today, fxr, dc),
            vol(today, fxv, dc) as Arc<dyn BlackVolTermStructure>,
            corr,
            1.0,
        ))
    }

    #[test]
    fn test_fdm_quanto_helper() {
        let dc = DayCounter::new(Actual360::new());
        let today = Date::new(22, Month::April, 2019).unwrap();
        let (s, domestic_r, foreign_r, q, vol, fx_vol, corr) =
            (100.0, 0.1, 0.2, 0.3, 0.3, 0.2, -0.75);
        let process = bsm(today, s, q, domestic_r, vol, &dc);
        let helper = quanto_helper(today, domestic_r, foreign_r, fx_vol, corr, &dc);
        let tol = 1e-10;

        let calculated = helper.quanto_adjustment(vol, 0.0, 1.0).unwrap();
        let expected = domestic_r - foreign_r + corr * vol * fx_vol;
        assert!(
            (calculated - expected).abs() <= tol,
            "quanto drift {calculated} vs {expected}"
        );

        let maturity = dc.year_fraction(today, today + Period::new(6, TimeUnit::Months));
        let (eps, scaling_factor) = (0.0002, 1.25);
        let params = FdmBlackScholesMesherParams {
            eps,
            scale_factor: scaling_factor,
            quanto_helper: Some(helper),
            ..FdmBlackScholesMesherParams::default()
        };
        let mesher = fdm_black_scholes_mesher(3, &process, maturity, s, &params, &[]).unwrap();
        let norm_inv_eps = InverseCumulativeNormal::default().value(1.0 - eps);
        let sigma_sqrt_t = vol * maturity.sqrt();
        let q_quanto = q + expected;
        let log_fwd = s.ln() + (domestic_r - q_quanto) * maturity;
        let x_min = log_fwd - sigma_sqrt_t * norm_inv_eps * scaling_factor;
        let x_max = s.ln() + sigma_sqrt_t * norm_inv_eps * scaling_factor;
        let loc = mesher.locations();
        assert!(
            (loc[0] - x_min).abs() <= tol && (loc[loc.len() - 1] - x_max).abs() <= tol,
            "grid ({}, {}) vs ({x_min}, {x_max})",
            loc[0],
            loc[loc.len() - 1]
        );
    }

    /// The FD engine with the quanto helper against the analytic quanto
    /// engine. C++ compares the delta three times (under "delta", "gamma" and
    /// "theta"), so value and delta are what it checks. The real gamma is not
    /// compared: at the money with C++'s 50 Douglas steps on 500 points the FD
    /// gamma oscillates 15% off (0.041 against 0.049 for the second case, in
    /// the plain non-quanto engine too; 500 time steps give 0.04862).
    #[test]
    fn test_pde_option_values() {
        let dc = DayCounter::new(Actual360::new());
        let today = Date::new(21, Month::April, 2019).unwrap();
        // type, strike, spot, q, domestic r, t, vol, foreign r, fx vol, correlation
        let values = [
            (
                OptionType::Call,
                105.0,
                100.0,
                0.04,
                0.08,
                0.5,
                0.2,
                0.05,
                0.10,
                0.3,
            ),
            (
                OptionType::Call,
                100.0,
                100.0,
                0.16,
                0.08,
                0.25,
                0.15,
                0.05,
                0.20,
                -0.3,
            ),
            (
                OptionType::Call,
                105.0,
                100.0,
                0.04,
                0.08,
                0.5,
                0.2,
                0.05,
                0.10,
                0.3,
            ),
            (
                OptionType::Put,
                105.0,
                100.0,
                0.04,
                0.08,
                0.5,
                0.2,
                0.05,
                0.10,
                0.3,
            ),
            (
                OptionType::Call,
                0.0,
                100.0,
                0.04,
                0.08,
                0.3,
                0.3,
                0.05,
                0.10,
                0.75,
            ),
        ];
        for (option_type, strike, s, q, r, t, v, fxr, fxv, corr) in values {
            let option = VanillaOption::european(
                PlainVanillaPayoff::new(option_type, strike),
                time_to_days(today, t),
            );
            let pde = FdBlackScholesVanillaEngine::new(Arc::new(bsm(today, s, q, r, v, &dc)))
                .with_quanto_helper(quanto_helper(today, r, fxr, fxv, corr, &dc))
                .with_t_grid((t * 200.0) as usize)
                .with_x_grid(500)
                .with_damping_steps(1)
                .calculate(&option)
                .unwrap();
            let market = Market {
                today,
                s,
                q,
                r,
                v,
                fxr,
                fxv,
                corr,
            };
            let analytic = market.engine(analytic).calculate(&option).unwrap().results;
            for (greek, calculated, expected, tol) in [
                ("npv", pde.value, analytic.value, 2e-4),
                ("delta", pde.delta.unwrap(), analytic.delta.unwrap(), 1e-4),
            ] {
                assert!(
                    (calculated - expected).abs() <= tol,
                    "{option_type:?} K={strike}: {greek} FD {calculated}, analytic {expected}"
                );
            }
        }
    }

    #[test]
    fn test_american_quanto_option() {
        let dc = DayCounter::new(Actual365Fixed::new());
        let today = Date::new(21, Month::April, 2019).unwrap();
        let maturity = today + Period::new(9, TimeUnit::Months);
        let (s, domestic_r, foreign_r, q, vol, fx_vol, corr) =
            (100.0, 0.025, 0.075, 0.03, 0.3, 0.15, -0.75);
        let process = Arc::new(bsm(today, s, q, domestic_r, vol, &dc));
        let helper = quanto_helper(today, domestic_r, foreign_r, fx_vol, corr, &dc);
        let strike = 105.0;
        let dividends =
            dividend_vector(&[today + Period::new(6, TimeUnit::Months)], &[8.0]).unwrap();
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(OptionType::Call, strike),
            Exercise::american_until(maturity, false),
        );
        let tol = 1e-4;
        let expected = 8.906_117_34;

        // C++ prices with two identically built engines, labelled Black-Scholes
        // and local volatility
        let bs = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
            .with_dividends(dividends.clone())
            .with_quanto_helper(Arc::clone(&helper))
            .with_t_grid(100)
            .with_x_grid(400)
            .with_damping_steps(1)
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (expected - bs).abs() <= tol,
            "Black-Scholes: {bs} vs {expected}"
        );

        let v0 = vol * vol;
        let heston_engine = |v0: Real, theta: Real| {
            let process = Arc::new(HestonProcess::new(
                rate(today, domestic_r, &dc),
                rate(today, q, &dc),
                SimpleQuote::new(s).into_arc(),
                v0,
                1.0,
                theta,
                1e-4,
                0.0,
            ));
            FdHestonVanillaEngine::new(Arc::new(RwLock::new(HestonModel::new(process).unwrap())))
                .with_dividends(dividends.clone())
                .with_quanto_helper(Arc::clone(&helper))
                .with_t_grid(100)
                .with_x_grid(400)
                .with_v_grid(3)
                .with_damping_steps(1)
        };
        let heston = heston_engine(v0, v0).calculate(&option).unwrap().value;
        assert!(
            (expected - heston).abs() <= tol,
            "Heston: {heston} vs {expected}"
        );

        // half the volatility from the Heston part, doubled by the leverage
        let leverage: Arc<dyn LocalVolTermStructure> =
            Arc::new(LocalConstantVol::new(today, 2.0, dc.clone()));
        let slv = heston_engine(0.25 * v0, 0.25 * v0)
            .with_scheme(FdmSchemeDesc::hundsdorfer())
            .with_leverage_function(leverage)
            .calculate(&option)
            .unwrap()
            .value;
        assert!(
            (expected - slv).abs() <= tol,
            "Heston local vol: {slv} vs {expected}"
        );
    }
}

#[expect(clippy::unnecessary_wraps, reason = "the engine factory signature")]
fn analytic_barrier(
    p: Arc<GeneralizedBlackScholesProcess>,
) -> Result<rustingale_engines::AnalyticBarrierEngine> {
    Ok(rustingale_engines::AnalyticBarrierEngine::new(p))
}

/// C++'s `QuantoBarrierOption` is a `BarrierOption` priced by a
/// `QuantoEngine` over the analytic barrier engine.
#[test]
#[expect(
    clippy::too_many_lines,
    reason = "the C++ data table, one field per line"
)]
fn test_barrier_values() {
    use rustingale_instruments::{BarrierOption, BarrierType};
    // TODO in C++: bench results against an existing prop calculator
    // (barrier type, barrier, rebate, type, spot, strike, q, r, T, vol, fx
    // risk-free rate, fx vol, corr, result, tol)
    let values = [
        (
            BarrierType::DownOut,
            95.0,
            3.0,
            OptionType::Call,
            100.0,
            90.0,
            0.04,
            0.0212,
            0.50,
            0.25,
            0.05,
            0.2,
            0.3,
            8.247,
            0.5,
        ),
        (
            BarrierType::DownOut,
            95.0,
            3.0,
            OptionType::Put,
            100.0,
            90.0,
            0.04,
            0.0212,
            0.50,
            0.25,
            0.05,
            0.2,
            0.3,
            2.274,
            0.5,
        ),
        (
            BarrierType::DownIn,
            95.0,
            0.0,
            OptionType::Put,
            100.0,
            90.0,
            0.04,
            0.0212,
            0.50,
            0.25,
            0.05,
            0.2,
            0.3,
            2.85,
            0.5,
        ),
    ];
    for (
        barrier_type,
        barrier,
        rebate,
        option_type,
        s,
        strike,
        q,
        r,
        t,
        v,
        fxr,
        fxv,
        corr,
        expected,
        tol,
    ) in values
    {
        let today = today();
        let market = Market {
            today,
            s,
            q,
            r,
            v,
            fxr,
            fxv,
            corr,
        };
        let option = BarrierOption::new(
            barrier_type,
            barrier,
            rebate,
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(time_to_days(today, t)),
        );
        let calculated = market
            .engine(analytic_barrier)
            .calculate(&option)
            .unwrap()
            .results
            .value;
        let error = (calculated - expected).abs();
        assert!(
            error <= tol,
            "{barrier_type} {option_type:?}: expected {expected}, calculated {calculated}, error {error}"
        );
    }
}
