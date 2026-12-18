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
use rustingale::time::daycounters::{Actual360, Actual365Fixed};
use rustingale::{
    BusinessDayConvention, Date, DayCounter, Exercise, Extrapolator, FlatForward,
    InterestRateIndex, MakeSchedule, OptionType, Period, Quote, SimpleQuote, TimeUnit,
    YieldTermStructure,
};
use serde_json::{Value, json};
use std::sync::RwLock;

use crate::tools::common::CurrencyKind;
use crate::validation::{from_ql_date, parse_tenor, to_ql_date};

/// Evaluation date of the fixed datasets embedded from `data/`.
const EMBEDDED_EVAL_DATE: &str = "2026-06-15";

/// Generated JSON market dataset ready to write to disk and serve as an MCP Resource.
#[derive(Debug, Clone)]
pub struct GeneratedDataset {
    /// Target filename under `tools/rustingale-mcp/data/`.
    pub filename: &'static str,
    /// Pretty-printed JSON payload.
    pub json_pretty: String,
}

/// Nelson–Siegel–Svensson parameters for continuous zero/forward rate generation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct NssParams {
    pub(crate) beta0: f64,
    pub(crate) beta1: f64,
    pub(crate) beta2: f64,
    pub(crate) beta3: f64,
    pub(crate) tau1: f64,
    pub(crate) tau2: f64,
}

/// Market inputs of the Heston option chain; the remaining Heston parameters are fixed.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct EquityParams {
    pub(crate) spot: f64,
    pub(crate) rate: f64,
    /// Instantaneous Heston variance.
    pub(crate) v0: f64,
}

/// Hazard-rate term structure `lambda(t) = inf - (inf - 0) * exp(-kappa * t)` of a credit tier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CreditParams {
    pub(crate) tier: &'static str,
    pub(crate) lambda0: f64,
    pub(crate) lambda_inf: f64,
    pub(crate) kappa: f64,
}

/// Baseline investment-grade corporate tier.
pub(crate) const INVESTMENT_GRADE: CreditParams = CreditParams {
    tier: "investment-grade",
    lambda0: 0.0065,
    lambda_inf: 0.028,
    kappa: 0.18,
};

/// Baseline high-yield corporate tier.
pub(crate) const HIGH_YIELD: CreditParams = CreditParams {
    tier: "high-yield",
    lambda0: 0.035,
    lambda_inf: 0.090,
    kappa: 0.22,
};

impl NssParams {
    pub(crate) fn zero_rate(self, t: f64) -> f64 {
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

    pub(crate) fn discount_factor(self, t: f64) -> f64 {
        (-self.zero_rate(t) * t).exp()
    }
}

/// Calendar date `years` after `eval`, matching the option expiry grid.
fn years_after(eval: NaiveDate, years: i32) -> Result<NaiveDate, String> {
    let date = to_ql_date(eval)?
        .checked_add_period(Period::new(years, TimeUnit::Years))
        .map_err(|e| e.to_string())?;
    from_ql_date(date)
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
        // Money-market convention, as bootstrap_yield_curve reads deposit quotes.
        let delta = DayCounter::new(Actual360::new()).year_fraction(spot, mat);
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

pub(crate) fn round6(x: f64) -> f64 {
    (x * 1_000_000.0).round() / 1_000_000.0
}

fn round2(x: f64) -> f64 {
    (x * 100.0).round() / 100.0
}

pub(crate) fn sofr_curve(eval: NaiveDate, regime: &str, nss: NssParams) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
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
            "evaluation_date": eval
        },
        "bootstrap_yield_curve": {
            "evaluation_date": eval,
            "currency": "USD",
            "day_count": "Actual365Fixed",
            "interpolation": "MonotonicLogCubicDiscount",
            "instruments": instruments,
            "output_tenors": ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
        }
    });
    Ok(payload)
}

/// EUR curve quotes. Swaps state their fixed-leg terms because the tool's EUR defaults differ.
pub(crate) fn eur_curve(eval: NaiveDate, nss: NssParams) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
    let mut instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::EUR)?;
    for instrument in &mut instruments {
        if instrument["type"] == "swap" {
            instrument["fixed_frequency"] = json!("Semiannual");
            instrument["fixed_day_count"] = json!("Actual365Fixed");
        }
    }
    Ok(json!({
        "metadata": {
            "model": "Nelson-Siegel-Svensson (1994)",
            "evaluation_date": eval
        },
        "bootstrap_yield_curve": {
            "evaluation_date": eval,
            "currency": "EUR",
            "day_count": "Actual365Fixed",
            "interpolation": "MonotonicLogCubicDiscount",
            "instruments": instruments,
            "output_tenors": ["3M", "6M", "1Y", "2Y", "3Y", "5Y", "7Y", "10Y", "20Y", "30Y"]
        }
    }))
}

pub(crate) fn treasury_curve(
    eval: NaiveDate,
    regime: &str,
    nss: NssParams,
) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
    let instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let settlement = from_ql_date(
        CurrencyKind::USD
            .default_calendar()
            .advance(
                eval_date,
                2,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
            .map_err(|e| e.to_string())?,
    )?;
    let benchmark_bonds = [2, 5, 10]
        .into_iter()
        .map(|years| {
            Ok(json!({
                "issue_date": eval,
                "settlement_date": settlement,
                "maturity_date": years_after(eval, years)?,
                "bond_type": "fixed",
                "coupon_rate_decimal": round6(nss.zero_rate(f64::from(years))),
                "frequency": "Semiannual",
                "day_count": "ActualActualISDA"
            }))
        })
        .collect::<Result<Vec<_>, String>>()?;

    let payload = json!({
        "metadata": {
            "regime": regime,
            "model": "Nelson-Siegel-Svensson (1994)",
            "evaluation_date": eval
        },
        "bootstrap_yield_curve": {
            "evaluation_date": eval,
            "currency": "USD",
            "day_count": "ActualActualISDA",
            "interpolation": "MonotonicLogCubicDiscount",
            "instruments": instruments,
            "output_tenors": ["3M", "1Y", "2Y", "5Y", "10Y", "30Y"]
        },
        "benchmark_bonds": benchmark_bonds
    });
    Ok(payload)
}

/// Continuous dividend yield of the simulated equity index.
pub(crate) const EQUITY_DIVIDEND_YIELD: f64 = 0.015;

const HESTON_KAPPA: f64 = 1.8;
const HESTON_THETA: f64 = 0.048;
const HESTON_SIGMA: f64 = 0.38;
const HESTON_RHO: f64 = -0.70;

/// Heston pricing engine together with the flat curves it discounts on.
struct HestonMarket {
    engine: AnalyticHestonEngine,
    rate_curve: Arc<dyn YieldTermStructure>,
    dividend_curve: Arc<dyn YieldTermStructure>,
    spot: f64,
}

impl HestonMarket {
    fn new(eval_date: Date, params: EquityParams) -> Result<Self, String> {
        let flat = |rate: f64| -> Result<Arc<dyn YieldTermStructure>, String> {
            let dc = DayCounter::new(Actual365Fixed::new());
            let curve = FlatForward::continuous(eval_date, rate, dc).map_err(|e| e.to_string())?;
            Ok(Arc::new(curve))
        };
        let rate_curve = flat(params.rate)?;
        let dividend_curve = flat(EQUITY_DIVIDEND_YIELD)?;
        let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(params.spot));
        let process = Arc::new(HestonProcess::new(
            Arc::clone(&rate_curve),
            Arc::clone(&dividend_curve),
            spot_quote,
            params.v0,
            HESTON_KAPPA,
            HESTON_THETA,
            HESTON_SIGMA,
            HESTON_RHO,
        ));
        let model = HestonModel::new(process).map_err(|e| format!("HestonModel: {e}"))?;
        Ok(Self {
            engine: AnalyticHestonEngine::new(Arc::new(RwLock::new(model))),
            rate_curve,
            dividend_curve,
            spot: params.spot,
        })
    }

    fn price(&self, option_type: OptionType, strike: f64, expiry: Date) -> Result<f64, String> {
        let option = VanillaOption::new(
            PlainVanillaPayoff::new(option_type, strike),
            Exercise::european(expiry),
        );
        self.engine
            .calculate(&option)
            .map(|results| results.value)
            .map_err(|e| format!("Heston {option_type:?} failed: {e}"))
    }

    /// Black volatility implied by the Heston price of a call, `call_price`.
    fn implied_vol(
        &self,
        eval_date: Date,
        strike: f64,
        expiry: Date,
        call_price: f64,
    ) -> Result<f64, String> {
        let t = DayCounter::new(Actual365Fixed::new()).year_fraction(eval_date, expiry);
        let df_r = self
            .rate_curve
            .discount(expiry, true)
            .map_err(|e| e.to_string())?;
        let df_q = self
            .dividend_curve
            .discount(expiry, true)
            .map_err(|e| e.to_string())?;
        let forward = self.spot * df_q / df_r;
        let std_dev = black_formula_implied_std_dev(
            OptionType::Call,
            strike,
            forward,
            call_price,
            df_r,
            0.0,
            None,
            1e-9,
            200,
        )
        .map_err(|e| format!("IV inversion failed at ({expiry}, {strike}): {e}"))?;
        Ok(round6(std_dev / t.sqrt()))
    }
}

/// One-year at-the-money volatility, equal to that point of [`equity_vol_surface`].
pub(crate) fn one_year_atm_vol(eval: NaiveDate, params: EquityParams) -> Result<f64, String> {
    let eval_date = to_ql_date(eval)?;
    let expiry = to_ql_date(years_after(eval, 1)?)?;
    let strike = round2(params.spot);
    let market = HestonMarket::new(eval_date, params)?;
    let call = market.price(OptionType::Call, strike, expiry)?;
    market.implied_vol(eval_date, strike, expiry, call)
}

pub(crate) fn equity_vol_surface(eval: NaiveDate, params: EquityParams) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
    let EquityParams { spot, rate, v0 } = params;
    let div = EQUITY_DIVIDEND_YIELD;
    let (kappa, theta, sigma, rho) = (HESTON_KAPPA, HESTON_THETA, HESTON_SIGMA, HESTON_RHO);
    let strike_at = |moneyness_pct: f64| round2(spot * moneyness_pct / 100.0);
    let market = HestonMarket::new(eval_date, params)?;

    let query_expiry = years_after(eval, 1)?;
    let expiry_tenors = ["3M", "6M", "1Y", "18M", "2Y"];
    let strikes = [80.0, 85.0, 90.0, 95.0, 100.0, 105.0, 110.0, 115.0, 120.0].map(strike_at);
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
        let exp_str = from_ql_date(exp_d)?.to_string();

        for (r_idx, &k) in strikes.iter().enumerate() {
            let call_mid = market.price(OptionType::Call, k, exp_d)?;
            let put_mid = market.price(OptionType::Put, k, exp_d)?;
            let iv = market.implied_vol(eval_date, k, exp_d, call_mid)?;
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
            "evaluation_date": eval,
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
            "evaluation_date": eval,
            "expiry_dates": expiry_strs,
            "strikes": strikes,
            "vol_matrix": vol_matrix,
            "spot": spot,
            "rate_decimal": rate,
            "dividend_yield_decimal": div,
            "queries": [
                { "expiry_date": query_expiry, "strike": strike_at(90.0) },
                { "expiry_date": query_expiry, "strike": strike_at(100.0) },
                { "expiry_date": query_expiry, "strike": strike_at(110.0) }
            ]
        },
        "calibrate_andreasen_huge_surface": {
            "evaluation_date": eval,
            "spot": spot,
            "rate_decimal": rate,
            "dividend_yield_decimal": div,
            "interpolation_type": "cubic_spline",
            "calibration_type": "call",
            "n_grid_points": 80,
            "quotes": ah_quotes,
            "queries": [
                { "expiry_date": query_expiry, "strike": strike_at(90.0) },
                { "expiry_date": query_expiry, "strike": strike_at(100.0) },
                { "expiry_date": query_expiry, "strike": strike_at(110.0) }
            ]
        },
        "option_chain": option_chain
    });

    Ok(payload)
}

/// `vol_scale` multiplies the SABR `alpha`, moving the whole cube up or down.
pub(crate) fn swaption_vol_cube(
    eval: NaiveDate,
    nss: NssParams,
    vol_scale: f64,
) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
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
            let alpha = vol_scale * (0.048 - 0.0008 * tau - 0.0005 * swap_len);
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
            "evaluation_date": eval
        },
        "evaluate_swaption_vol_surface": {
            "evaluation_date": eval,
            "option_tenors": option_tenors,
            "swap_tenors": swap_tenors,
            "atm_vol_matrix": atm_vol_matrix,
            "vol_type": "shifted_lognormal",
            "sabr_cube": {
                "discount_curve": {
                    "type": "bootstrapped",
                    "evaluation_date": eval,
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

    Ok(payload)
}

/// `vol_scale` multiplies the whole matrix; `atm_anchor` is the strike at the smile's centre.
pub(crate) fn capfloor_vol_surface(
    eval: NaiveDate,
    nss: NssParams,
    vol_scale: f64,
    atm_anchor: f64,
) -> Result<Value, String> {
    let eval_date = to_ql_date(eval)?;
    let sofr_instruments = par_deposit_and_swap_instruments(eval_date, nss, CurrencyKind::USD)?;
    let option_tenors = ["1Y", "2Y", "3Y", "5Y", "7Y", "10Y"];
    let strikes = [0.02, 0.03, 0.04, 0.05, 0.06];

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
                round6(((base_atm + smile) * vol_scale).max(0.12))
            })
            .collect();
        vol_matrix.push(row);
    }

    let payload = json!({
        "metadata": {
            "currency": "USD",
            "model": "Term-Consistent Parametric Cap/Floor Smile Matrix",
            "evaluation_date": eval
        },
        "strip_capfloor_vol": {
            "evaluation_date": eval,
            "option_tenors": option_tenors,
            "strikes": strikes,
            "vol_matrix": vol_matrix,
            "discount_curve": {
                "type": "bootstrapped",
                "evaluation_date": eval,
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

    Ok(payload)
}

pub(crate) fn credit_spreads(
    eval: NaiveDate,
    credit: CreditParams,
    nss: NssParams,
) -> Result<Value, String> {
    let CreditParams {
        tier,
        lambda0,
        lambda_inf,
        kappa,
    } = credit;
    let eval_date = to_ql_date(eval)?;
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
            "evaluation_date": eval
        },
        "bootstrap_credit_curve": {
            "evaluation_date": eval,
            "discount_curve": {
                "type": "bootstrapped",
                "evaluation_date": eval,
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

    Ok(payload)
}

/// `vol_scale` multiplies every asset's base volatility.
pub(crate) fn equity_basket(eval: NaiveDate, rate: f64, vol_scale: f64) -> Result<Value, String> {
    let vol = |base: f64| round6(base * vol_scale);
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
            "evaluation_date": eval,
            "expiry_date": years_after(eval, 1)?,
            "rate_decimal": rate,
            "option_type": "call",
            "exercise": "european",
            "payoff_type": "average",
            "strike": 100.0,
            "assets": [
                { "spot": 100.0, "dividend_yield_decimal": 0.015, "vol_decimal": vol(0.18), "weight": 0.35 },
                { "spot": 100.0, "dividend_yield_decimal": 0.008, "vol_decimal": vol(0.23), "weight": 0.30 },
                { "spot": 100.0, "dividend_yield_decimal": 0.028, "vol_decimal": vol(0.20), "weight": 0.20 },
                { "spot": 100.0, "dividend_yield_decimal": 0.018, "vol_decimal": vol(0.21), "weight": 0.15 }
            ],
            "correlation_matrix": corr_json,
            "engine": "choi"
        }
    });

    Ok(payload)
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

    let eval =
        NaiveDate::parse_from_str(EMBEDDED_EVAL_DATE, "%Y-%m-%d").map_err(|e| e.to_string())?;
    let equity = EquityParams {
        spot: 100.0,
        rate: 0.045,
        v0: 0.036,
    };

    let datasets = [
        (
            "sofr_curve_normal.json",
            sofr_curve(eval, "normal", normal_nss)?,
        ),
        (
            "sofr_curve_inverted.json",
            sofr_curve(eval, "inverted", inverted_nss)?,
        ),
        (
            "treasury_curve_normal.json",
            treasury_curve(eval, "treasury-normal", treasury_nss)?,
        ),
        (
            "equity_vol_surface_spx.json",
            equity_vol_surface(eval, equity)?,
        ),
        (
            "swaption_vol_cube_usd.json",
            swaption_vol_cube(eval, normal_nss, 1.0)?,
        ),
        (
            "capfloor_vol_surface_usd.json",
            capfloor_vol_surface(eval, normal_nss, 1.0, 0.042)?,
        ),
        (
            "credit_spreads_ig.json",
            credit_spreads(eval, INVESTMENT_GRADE, normal_nss)?,
        ),
        (
            "credit_spreads_hy.json",
            credit_spreads(eval, HIGH_YIELD, normal_nss)?,
        ),
        (
            "multi_asset_basket.json",
            equity_basket(eval, equity.rate, 1.0)?,
        ),
    ];
    datasets
        .into_iter()
        .map(|(filename, payload)| {
            Ok(GeneratedDataset {
                filename,
                json_pretty: serde_json::to_string_pretty(&payload).map_err(|e| e.to_string())?,
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_files_are_reproduced_byte_for_byte() {
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("data");
        let datasets = generate_all_datasets().expect("generate embedded datasets");
        assert_eq!(datasets.len(), 9);
        for ds in datasets {
            let on_disk = std::fs::read_to_string(dir.join(ds.filename)).expect("embedded file");
            assert_eq!(on_disk, format!("{}\n", ds.json_pretty), "{}", ds.filename);
        }
    }
}
