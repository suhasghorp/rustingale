//! Deterministic, arbitrage-free simulated market data generator backed by Rustingale models.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::PlainVanillaPayoff;
use rustingale::engines::AnalyticHestonEngine;
use rustingale::engines::credit::MidPointCdsEngine;
use rustingale::indexes::SwapIndex;
use rustingale::instruments::{
    CreditDefaultSwap, MakeCreditDefaultSwap, PricingEngine, VanillaOption,
};
use rustingale::math::interpolations::{
    NoArbSabrSmileSection, VolatilityType as MathVolatilityType,
};
use rustingale::math::matrix::Matrix;
use rustingale::math::matrix_utilities::cholesky_decomposition;
use rustingale::models::equity::HestonModel;
use rustingale::models::processes::HestonProcess;
use rustingale::termstructures::black_formula_implied_std_dev;
use rustingale::termstructures::credit::InterpolatedHazardRateCurve;
use rustingale::termstructures::yields::ZeroCurve;
use rustingale::time::daycounters::Actual365Fixed;
use rustingale::{
    BusinessDayConvention, Date, DayCounter, Exercise, Extrapolator, FlatForward,
    InterestRateIndex, MakeSchedule, OptionType, Period, Quote, SimpleQuote, TimeUnit,
    YieldTermStructure,
};
use serde_json::{Value, json};
use std::sync::RwLock;

use crate::tools::common::CurrencyKind;
use crate::validation::{from_ql_date, parse_tenor, to_ql_date};

const EVAL_DATE_STR: &str = "2026-06-15";

/// Generated JSON market dataset ready to write to disk and serve as an MCP Resource.
#[derive(Debug, Clone)]
pub struct GeneratedDataset {
    /// Target filename under `tools/rustingale-mcp/data/`.
    pub filename: &'static str,
    /// Pretty-printed JSON payload.
    pub json_pretty: String,
}

/// Nelson–Siegel–Svensson parameters for continuous zero/forward rate generation.
#[derive(Clone, Copy)]
struct NssParams {
    beta0: f64,
    beta1: f64,
    beta2: f64,
    beta3: f64,
    tau1: f64,
    tau2: f64,
}

impl NssParams {
    fn zero_rate(self, t: f64) -> f64 {
        if t <= 1e-8 {
            return self.beta0 + self.beta1;
        }
        let x1 = t / self.tau1;
        let x2 = t / self.tau2;
        let e1 = (-x1).exp();
        let e2 = (-x2).exp();
        let f1 = (1.0 - e1) / x1;
        let f2 = f1 - e1;
        let f3 = (1.0 - e2) / x2 - e2;
        self.beta0 + self.beta1 * f1 + self.beta2 * f2 + self.beta3 * f3
    }

    fn discount_factor(self, t: f64) -> f64 {
        (-self.zero_rate(t) * t).exp()
    }
}

fn eval_ql_date() -> Result<Date, String> {
    let naive = NaiveDate::parse_from_str(EVAL_DATE_STR, "%Y-%m-%d").map_err(|e| e.to_string())?;
    to_ql_date(naive)
}

fn build_nss_zero_curve(
    eval_date: Date,
    nss: NssParams,
) -> Result<Arc<dyn YieldTermStructure>, String> {
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut dates = Vec::with_capacity(40);
    let mut yields = Vec::with_capacity(40);

    dates.push(eval_date);
    yields.push(nss.zero_rate(0.0));

    let months = [
        1, 2, 3, 6, 9, 12, 18, 24, 36, 48, 60, 84, 120, 180, 240, 360,
    ];
    for m in months {
        let d = eval_date
            .checked_add_period(Period::new(m, TimeUnit::Months))
            .map_err(|e| e.to_string())?;
        let t = dc.year_fraction(eval_date, d);
        dates.push(d);
        yields.push(nss.zero_rate(t));
    }

    let mut curve = ZeroCurve::new(dates, yields, dc).map_err(|e| format!("ZeroCurve: {e}"))?;
    curve.enable_extrapolation();
    Ok(Arc::new(curve))
}

fn par_deposit_and_swap_instruments(
    eval_date: Date,
    nss: NssParams,
    currency: CurrencyKind,
) -> Result<Vec<Value>, String> {
    let cal = currency.default_calendar();
    let dc = DayCounter::new(Actual365Fixed::new());
    let mut instruments = Vec::new();

    for tenor in ["1M", "3M", "6M"] {
        let p = parse_tenor(tenor)?;
        let spot = cal
            .advance(
                eval_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| e.to_string())?;
        let mat = cal
            .advance(
                spot,
                p.length(),
                p.units(),
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .map_err(|e| e.to_string())?;
        let t0 = dc.year_fraction(eval_date, spot);
        let t1 = dc.year_fraction(eval_date, mat);
        let delta = dc.year_fraction(spot, mat);
        let rate = (nss.discount_factor(t0) / nss.discount_factor(t1) - 1.0) / delta;
        instruments.push(json!({
            "type": "deposit",
            "tenor": tenor,
            "rate_decimal": round6(rate),
        }));
    }

    for tenor in ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"] {
        let p = parse_tenor(tenor)?;
        let spot = cal
            .advance(
                eval_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| e.to_string())?;
        let mat = cal
            .advance(
                spot,
                p.length(),
                p.units(),
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .map_err(|e| e.to_string())?;
        let sched = MakeSchedule::new()
            .from(spot)
            .to(mat)
            .with_tenor(Period::new(6, TimeUnit::Months))
            .with_calendar(cal.clone())
            .with_convention(BusinessDayConvention::ModifiedFollowing)
            .build()
            .map_err(|e| e.to_string())?;
        let t0 = dc.year_fraction(eval_date, spot);
        let tn = dc.year_fraction(eval_date, mat);
        let p0 = nss.discount_factor(t0);
        let pn = nss.discount_factor(tn);
        let mut annuity = 0.0;
        for w in sched.dates().windows(2) {
            let dt = dc.year_fraction(w[0], w[1]);
            let ti = dc.year_fraction(eval_date, w[1]);
            annuity += dt * nss.discount_factor(ti);
        }
        let par_swap = (p0 - pn) / annuity;
        instruments.push(json!({
            "type": "swap",
            "tenor": tenor,
            "rate_decimal": round6(par_swap),
        }));
    }

    Ok(instruments)
}

fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

fn generate_sofr_curve(
    filename: &'static str,
    regime: &str,
    nss: NssParams,
) -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let payload = json!({
        "metadata": {
            "regime": regime,
            "model": "Nelson-Siegel-Svensson (1994)",
            "parameters": {
                "beta0": nss.beta0,
                "beta1": nss.beta1,
                "beta2": nss.beta2,
                "beta3": nss.beta3,
                "tau1": nss.tau1,
                "tau2": nss.tau2
            },
            "evaluation_date": EVAL_DATE_STR
        },
        "bootstrap_yield_curve": {
            "evaluation_date": EVAL_DATE_STR,
            "currency": "USD",
            "day_count": "Actual365Fixed",
            "interpolation": "MonotonicLogCubicDiscount",
            "instruments": instruments,
            "output_tenors": ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
        }
    });
    Ok(GeneratedDataset {
        filename,
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_treasury_curve(nss: NssParams) -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let benchmark_bonds = vec![
        json!({
            "issue_date": "2026-06-15",
            "settlement_date": "2026-06-17",
            "maturity_date": "2028-06-15",
            "bond_type": "fixed",
            "coupon_rate_decimal": round6(nss.zero_rate(2.0)),
            "frequency": "Semiannual",
            "day_count": "ActualActualISDA"
        }),
        json!({
            "issue_date": "2026-06-15",
            "settlement_date": "2026-06-17",
            "maturity_date": "2031-06-15",
            "bond_type": "fixed",
            "coupon_rate_decimal": round6(nss.zero_rate(5.0)),
            "frequency": "Semiannual",
            "day_count": "ActualActualISDA"
        }),
        json!({
            "issue_date": "2026-06-15",
            "settlement_date": "2026-06-17",
            "maturity_date": "2036-06-15",
            "bond_type": "fixed",
            "coupon_rate_decimal": round6(nss.zero_rate(10.0)),
            "frequency": "Semiannual",
            "day_count": "ActualActualISDA"
        }),
    ];

    let payload = json!({
        "metadata": {
            "regime": "treasury-normal",
            "model": "Nelson-Siegel-Svensson (1994)",
            "evaluation_date": EVAL_DATE_STR
        },
        "bootstrap_yield_curve": {
            "evaluation_date": EVAL_DATE_STR,
            "currency": "USD",
            "day_count": "ActualActualISDA",
            "interpolation": "MonotonicLogCubicDiscount",
            "instruments": instruments,
            "output_tenors": ["3M", "1Y", "2Y", "5Y", "10Y", "30Y"]
        },
        "benchmark_bonds": benchmark_bonds
    });
    Ok(GeneratedDataset {
        filename: "treasury_curve_normal.json",
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_equity_vol_surface() -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let spot = 100.0;
    let rate = 0.045;
    let div = 0.015;
    let (v0, kappa, theta, sigma, rho) = (0.036, 1.8, 0.048, 0.38, -0.70);

    let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, rate, dc.clone()).map_err(|e| e.to_string())?);
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, div, dc.clone()).map_err(|e| e.to_string())?);

    let proc = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        spot_quote,
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));
    let model = Arc::new(RwLock::new(
        HestonModel::new(proc).map_err(|e| format!("HestonModel: {e}"))?,
    ));
    let engine = AnalyticHestonEngine::new(model);

    let expiry_tenors = ["3M", "6M", "1Y", "18M", "2Y"];
    let strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0];
    let mut expiry_dates = Vec::with_capacity(expiry_tenors.len());
    let mut expiry_strs = Vec::with_capacity(expiry_tenors.len());
    for t_str in expiry_tenors {
        let p = parse_tenor(t_str)?;
        let d = eval_date.checked_add_period(p).map_err(|e| e.to_string())?;
        expiry_dates.push(d);
        expiry_strs.push(from_ql_date(d)?.to_string());
    }

    let mut vol_matrix = vec![vec![0.0_f64; expiry_dates.len()]; strikes.len()];
    let mut ah_quotes = Vec::with_capacity(strikes.len() * expiry_dates.len());
    let mut option_chain = Vec::with_capacity(strikes.len() * expiry_dates.len());

    for (c_idx, &exp_d) in expiry_dates.iter().enumerate() {
        let t = dc.year_fraction(eval_date, exp_d);
        let df_r = r_ts.discount(exp_d, true).map_err(|e| e.to_string())?;
        let df_q = q_ts.discount(exp_d, true).map_err(|e| e.to_string())?;
        let fwd = spot * df_q / df_r;
        let exp_str = from_ql_date(exp_d)?.to_string();

        for (r_idx, &k) in strikes.iter().enumerate() {
            let call_opt = VanillaOption::new(
                PlainVanillaPayoff::new(OptionType::Call, k),
                Exercise::european(exp_d),
            );
            let put_opt = VanillaOption::new(
                PlainVanillaPayoff::new(OptionType::Put, k),
                Exercise::european(exp_d),
            );
            let call_mid = engine
                .calculate(&call_opt)
                .map_err(|e| format!("Heston call failed: {e}"))?
                .value;
            let put_mid = engine
                .calculate(&put_opt)
                .map_err(|e| format!("Heston put failed: {e}"))?
                .value;

            let std_dev = black_formula_implied_std_dev(
                OptionType::Call,
                k,
                fwd,
                call_mid,
                df_r,
                0.0,
                None,
                1e-9,
                200,
            )
            .map_err(|e| format!("IV inversion failed at ({exp_str}, {k}): {e}"))?;
            let iv = round6(std_dev / t.sqrt());
            vol_matrix[r_idx][c_idx] = iv;

            ah_quotes.push(json!({
                "expiry_date": exp_str,
                "strike": k,
                "vol_decimal": iv,
                "option_type": "call"
            }));

            let call_spread = (call_mid * 0.004).max(0.01);
            let put_spread = (put_mid * 0.004).max(0.01);
            option_chain.push(json!({
                "expiry_date": exp_str,
                "strike": k,
                "implied_vol_decimal": iv,
                "call_bid": round6((call_mid - call_spread).max(0.001)),
                "call_mid": round6(call_mid),
                "call_ask": round6(call_mid + call_spread),
                "put_bid": round6((put_mid - put_spread).max(0.001)),
                "put_mid": round6(put_mid),
                "put_ask": round6(put_mid + put_spread)
            }));
        }
    }

    let payload = json!({
        "metadata": {
            "ticker": "SPX-SIM",
            "model": "Heston (1993) Analytic Option Chain + Inverted Black IV Surface",
            "evaluation_date": EVAL_DATE_STR,
            "ground_truth_heston": {
                "spot": spot,
                "rate_decimal": rate,
                "dividend_yield_decimal": div,
                "v0": v0,
                "kappa": kappa,
                "theta": theta,
                "sigma": sigma,
                "rho": rho,
                "feller_ratio": round6(2.0 * kappa * theta / (sigma * sigma))
            }
        },
        "build_black_vol_surface": {
            "evaluation_date": EVAL_DATE_STR,
            "expiry_dates": expiry_strs,
            "strikes": strikes,
            "vol_matrix": vol_matrix,
            "spot": spot,
            "rate_decimal": rate,
            "dividend_yield_decimal": div,
            "queries": [
                { "expiry_date": "2027-06-15", "strike": 90.0 },
                { "expiry_date": "2027-06-15", "strike": 100.0 },
                { "expiry_date": "2027-06-15", "strike": 110.0 }
            ]
        },
        "calibrate_andreasen_huge_surface": {
            "evaluation_date": EVAL_DATE_STR,
            "spot": spot,
            "rate_decimal": rate,
            "dividend_yield_decimal": div,
            "interpolation_type": "cubic_spline",
            "calibration_type": "call",
            "n_grid_points": 80,
            "quotes": ah_quotes,
            "queries": [
                { "expiry_date": "2027-06-15", "strike": 90.0 },
                { "expiry_date": "2027-06-15", "strike": 100.0 },
                { "expiry_date": "2027-06-15", "strike": 110.0 }
            ]
        },
        "option_chain": option_chain
    });

    Ok(GeneratedDataset {
        filename: "equity_vol_surface_spx.json",
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_swaption_vol_cube(nss: NssParams) -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let discount_curve = build_nss_zero_curve(eval_date, nss)?;

    let ibor = CurrencyKind::USD.default_ibor_index(
        Period::new(3, TimeUnit::Months),
        Some(Arc::clone(&discount_curve)),
    )?;
    let swap_index = SwapIndex::with_discounting(
        "USD-SOFR-SWAP",
        Period::new(2, TimeUnit::Years),
        2,
        CurrencyKind::USD.into_ql_currency(),
        CurrencyKind::USD.default_calendar(),
        Period::new(6, TimeUnit::Months),
        BusinessDayConvention::ModifiedFollowing,
        DayCounter::new(Actual365Fixed::new()),
        ibor,
        Some(Arc::clone(&discount_curve)),
    );

    let option_tenors = ["1Y", "2Y", "5Y", "10Y"];
    let swap_tenors = ["2Y", "5Y", "10Y"];
    let strike_spreads = [-0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015];

    let cal = CurrencyKind::USD.default_calendar();
    let mut atm_vol_matrix = vec![vec![0.0_f64; swap_tenors.len()]; option_tenors.len()];
    let mut vol_spreads_matrix = Vec::with_capacity(option_tenors.len() * swap_tenors.len());

    for (r, opt_str) in option_tenors.iter().enumerate() {
        let opt_p = parse_tenor(opt_str)?;
        let opt_date = cal
            .advance(
                eval_date,
                opt_p.length(),
                opt_p.units(),
                BusinessDayConvention::ModifiedFollowing,
                false,
            )
            .map_err(|e| e.to_string())?;
        let tau = dc.year_fraction(eval_date, opt_date);

        for (c, swap_str) in swap_tenors.iter().enumerate() {
            let swap_p = parse_tenor(swap_str)?;
            let fwd = swap_index
                .clone_with_tenor(swap_p)
                .forecast_fixing(opt_date)
                .map_err(|e| format!("forecast_fixing failed: {e}"))?;
            let swap_len = swap_p.years().map_err(|e| e.to_string())?;
            let nu = (0.42 - 0.015 * tau).max(0.25);
            let rho = -0.15;
            let alpha = 0.048 - 0.0008 * tau - 0.0005 * swap_len;
            let beta = 0.50;

            let smile = NoArbSabrSmileSection::new(
                tau,
                fwd,
                &[alpha, beta, nu, rho],
                0.0,
                MathVolatilityType::ShiftedLognormal,
            )
            .map_err(|e| format!("NoArbSabrSmileSection: {e}"))?;

            let atm_vol = smile.volatility(fwd);
            atm_vol_matrix[r][c] = round6(atm_vol);

            let mut spreads_row = Vec::with_capacity(strike_spreads.len());
            for &ds in &strike_spreads {
                let k = (fwd + ds).max(0.001);
                let v = smile.volatility(k);
                spreads_row.push(round6(v - atm_vol));
            }
            vol_spreads_matrix.push(spreads_row);
        }
    }

    let sofr_instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let payload = json!({
        "metadata": {
            "currency": "USD",
            "model": "Doust (2012) No-Arbitrage SABR Cube consistent with NSS Normal SOFR",
            "evaluation_date": EVAL_DATE_STR
        },
        "evaluate_swaption_vol_surface": {
            "evaluation_date": EVAL_DATE_STR,
            "option_tenors": option_tenors,
            "swap_tenors": swap_tenors,
            "atm_vol_matrix": atm_vol_matrix,
            "vol_type": "shifted_lognormal",
            "sabr_cube": {
                "discount_curve": {
                    "type": "bootstrapped",
                    "evaluation_date": EVAL_DATE_STR,
                    "currency": "USD",
                    "day_count": "Actual365Fixed",
                    "interpolation": "MonotonicLogCubicDiscount",
                    "instruments": sofr_instruments
                },
                "currency": "USD",
                "strike_spreads": strike_spreads,
                "vol_spreads_matrix": vol_spreads_matrix,
                "fixed_beta": 0.5
            },
            "queries": [
                { "option_tenor": "1Y", "swap_tenor": "5Y" },
                { "option_tenor": "5Y", "swap_tenor": "10Y", "strike": 0.045 },
                { "option_tenor": "10Y", "swap_tenor": "10Y", "strike": 0.055 }
            ]
        }
    });

    Ok(GeneratedDataset {
        filename: "swaption_vol_cube_usd.json",
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_capfloor_vol_surface(nss: NssParams) -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let sofr_instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let option_tenors = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"];
    let strikes = [0.02, 0.03, 0.04, 0.05, 0.06];
    let atm_anchor = 0.042;

    let mut vol_matrix = Vec::with_capacity(option_tenors.len());
    for tenor in option_tenors {
        let p = parse_tenor(tenor)?;
        let t = p.years().map_err(|e| e.to_string())?;
        // Smooth term structure + gentle symmetric/skewed SABR-like smile
        let base_atm = 0.235 - 0.005 * t.sqrt() - 0.002 * t.min(6.0);
        let row: Vec<f64> = strikes
            .iter()
            .map(|&k| {
                let d = k - atm_anchor;
                let smile = -0.35 * d + 18.0 * d * d;
                round6((base_atm + smile).max(0.12))
            })
            .collect();
        vol_matrix.push(row);
    }

    let payload = json!({
        "metadata": {
            "currency": "USD",
            "model": "Term-Consistent Parametric Cap/Floor Smile Matrix",
            "evaluation_date": EVAL_DATE_STR
        },
        "strip_capfloor_vol": {
            "evaluation_date": EVAL_DATE_STR,
            "option_tenors": option_tenors,
            "strikes": strikes,
            "vol_matrix": vol_matrix,
            "discount_curve": {
                "type": "bootstrapped",
                "evaluation_date": EVAL_DATE_STR,
                "currency": "USD",
                "day_count": "Actual365Fixed",
                "interpolation": "MonotonicLogCubicDiscount",
                "instruments": sofr_instruments
            },
            "currency": "USD",
            "vol_type": "shifted_lognormal",
            "queries": [
                { "tenor": "1Y", "strike": 0.04 },
                { "tenor": "3Y", "strike": 0.04 },
                { "tenor": "5Y", "strike": 0.05 }
            ]
        }
    });

    Ok(GeneratedDataset {
        filename: "capfloor_vol_surface_usd.json",
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_credit_spreads(
    filename: &'static str,
    tier: &str,
    lambda0: f64,
    lambda_inf: f64,
    kappa: f64,
    nss: NssParams,
) -> Result<GeneratedDataset, String> {
    let eval_date = eval_ql_date()?;
    let cal = CurrencyKind::USD.default_calendar();
    let dc = DayCounter::new(Actual365Fixed::new());
    let discount_curve = build_nss_zero_curve(eval_date, nss)?;
    let recovery = 0.40;

    let tenors = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"];
    let mut haz_dates = vec![eval_date];
    let mut haz_rates = vec![lambda0];

    for &t_str in &tenors {
        let p = parse_tenor(t_str)?;
        let d = cal
            .advance(
                eval_date,
                p.length(),
                p.units(),
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| e.to_string())?;
        let t = dc.year_fraction(eval_date, d);
        let lam = lambda_inf - (lambda_inf - lambda0) * (-kappa * t).exp();
        haz_dates.push(d);
        haz_rates.push(lam);
    }

    let mut hazard_curve = InterpolatedHazardRateCurve::new(haz_dates, haz_rates, dc)
        .map_err(|e| format!("InterpolatedHazardRateCurve: {e}"))?;
    hazard_curve.enable_extrapolation();
    let hazard_arc: Arc<dyn rustingale::DefaultProbabilityTermStructure> = Arc::new(hazard_curve);

    let engine =
        MidPointCdsEngine::new(hazard_arc, recovery, Arc::clone(&discount_curve), eval_date);

    let mut cds_quotes = Vec::with_capacity(tenors.len());
    for &t_str in &tenors {
        let p = parse_tenor(t_str)?;
        let cds: CreditDefaultSwap = MakeCreditDefaultSwap::from_tenor(p, 0.01, eval_date)
            .build()
            .map_err(|e| format!("MakeCreditDefaultSwap({t_str}): {e}"))?;
        let res = engine
            .calculate(&cds)
            .map_err(|e| format!("MidPointCdsEngine({t_str}): {e}"))?;
        let fair = res
            .fair_spread()
            .map_err(|e| format!("fair_spread({t_str}): {e}"))?;
        cds_quotes.push(json!({
            "tenor": t_str,
            "spread_bps": round2(fair * 10_000.0)
        }));
    }

    let sofr_instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let payload = json!({
        "metadata": {
            "tier": tier,
            "model": "Duffie-Singleton (1999) Hazard-Rate Curve + MidPoint Par CDS Pricing",
            "parameters": {
                "lambda0": lambda0,
                "lambda_inf": lambda_inf,
                "kappa": kappa,
                "recovery_rate": recovery
            },
            "evaluation_date": EVAL_DATE_STR
        },
        "bootstrap_credit_curve": {
            "evaluation_date": EVAL_DATE_STR,
            "discount_curve": {
                "type": "bootstrapped",
                "evaluation_date": EVAL_DATE_STR,
                "currency": "USD",
                "day_count": "Actual365Fixed",
                "interpolation": "MonotonicLogCubicDiscount",
                "instruments": sofr_instruments
            },
            "recovery_rate": recovery,
            "cds_quotes": cds_quotes,
            "output_tenors": ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"]
        }
    });

    Ok(GeneratedDataset {
        filename,
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

fn generate_multi_asset_basket() -> Result<GeneratedDataset, String> {
    // 1-factor correlation matrix: C_ij = beta_i * beta_j (i != j), guaranteed strictly PD.
    let loadings = [0.85_f64, 0.88, 0.78, 0.65];
    let n = loadings.len();
    let mut corr = Matrix::zeros(n, n);
    let mut corr_json = vec![vec![0.0_f64; n]; n];
    for i in 0..n {
        for j in 0..n {
            let v = if i == j {
                1.0
            } else {
                round6(loadings[i] * loadings[j])
            };
            corr[(i, j)] = v;
            corr_json[i][j] = v;
        }
    }
    let _chol = cholesky_decomposition(&corr, false)
        .map_err(|e| format!("Basket correlation failed Cholesky PD check: {e}"))?;

    let payload = json!({
        "metadata": {
            "basket_name": "GLOBAL-EQ-4",
            "model": "1-Factor Positive-Definite Correlation Basket",
            "factor_loadings": loadings,
            "cholesky_verified": true
        },
        "price_basket_option": {
            "evaluation_date": EVAL_DATE_STR,
            "expiry_date": "2027-06-15",
            "rate_decimal": 0.045,
            "option_type": "call",
            "exercise": "european",
            "payoff_type": "average",
            "strike": 100.0,
            "assets": [
                { "spot": 100.0, "dividend_yield_decimal": 0.015, "vol_decimal": 0.18, "weight": 0.35 },
                { "spot": 100.0, "dividend_yield_decimal": 0.008, "vol_decimal": 0.23, "weight": 0.30 },
                { "spot": 100.0, "dividend_yield_decimal": 0.028, "vol_decimal": 0.20, "weight": 0.20 },
                { "spot": 100.0, "dividend_yield_decimal": 0.018, "vol_decimal": 0.21, "weight": 0.15 }
            ],
            "correlation_matrix": corr_json,
            "engine": "choi"
        }
    });

    Ok(GeneratedDataset {
        filename: "multi_asset_basket.json",
        json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
    })
}

/// Generates all 9 deterministic, arbitrage-free simulated market snapshots.
pub fn generate_all_datasets() -> Result<Vec<GeneratedDataset>, String> {
    let normal_nss = NssParams {
        beta0: 0.046,
        beta1: -0.008,
        beta2: -0.012,
        beta3: 0.006,
        tau1: 1.5,
        tau2: 4.0,
    };
    let inverted_nss = NssParams {
        beta0: 0.041,
        beta1: 0.013,
        beta2: -0.018,
        beta3: -0.008,
        tau1: 1.2,
        tau2: 3.5,
    };
    let treasury_nss = NssParams {
        beta0: 0.044,
        beta1: -0.007,
        beta2: -0.010,
        beta3: 0.005,
        tau1: 1.6,
        tau2: 4.2,
    };

    Ok(vec![
        generate_sofr_curve("sofr_curve_normal.json", "normal", normal_nss)?,
        generate_sofr_curve("sofr_curve_inverted.json", "inverted", inverted_nss)?,
        generate_treasury_curve(treasury_nss)?,
        generate_equity_vol_surface()?,
        generate_swaption_vol_cube(normal_nss)?,
        generate_capfloor_vol_surface(normal_nss)?,
        generate_credit_spreads(
            "credit_spreads_ig.json",
            "investment-grade",
            0.0065,
            0.028,
            0.18,
            normal_nss,
        )?,
        generate_credit_spreads(
            "credit_spreads_hy.json",
            "high-yield",
            0.035,
            0.090,
            0.22,
            normal_nss,
        )?,
        generate_multi_asset_basket()?,
    ])
}
