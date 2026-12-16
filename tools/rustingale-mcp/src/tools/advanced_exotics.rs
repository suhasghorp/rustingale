//! `price_advanced_barrier_option` and `price_multi_exotic_option` tool adapters.

use std::sync::Arc;

use chrono::NaiveDate;
use rustingale::core::{
    AssetOrNothingPayoff, CashOrNothingPayoff, PercentageStrikePayoff, PlainVanillaPayoff,
    StrikedPayoff,
};
use rustingale::engines::{
    AnalyticAmericanMargrabeEngine, AnalyticBinaryBarrierEngine, AnalyticCliquetEngine,
    AnalyticComplexChooserEngine, AnalyticCompoundOptionEngine, AnalyticDoubleBarrierEngine,
    AnalyticEuropeanEngine, AnalyticEuropeanMargrabeEngine, AnalyticHolderExtensibleOptionEngine,
    AnalyticPartialTimeBarrierOptionEngine, AnalyticSimpleChooserEngine, AnalyticSoftBarrierEngine,
    AnalyticTwoAssetBarrierEngine, AnalyticTwoAssetCorrelationEngine,
    AnalyticWriterExtensibleOptionEngine, ForwardVanillaEngine, QuantoEngine,
};
use rustingale::instruments::{
    BarrierOption, CliquetOption, ComplexChooserOption, CompoundOption, DoubleBarrierOption,
    DoubleBarrierType, ForwardVanillaOption, HolderExtensibleOption, MargrabeOption,
    PartialBarrierRange, PartialTimeBarrierOption, PricingEngine, SimpleChooserOption,
    SoftBarrierOption, TwoAssetBarrierOption, TwoAssetCorrelationOption, VanillaOption,
    WriterExtensibleOption,
};
use rustingale::models::processes::GeneralizedBlackScholesProcess;
use rustingale::time::calendars::NullCalendar;
use rustingale::{
    BlackConstantVol, BlackVolTermStructure, Calendar, DayCounter, Exercise, FlatForward, Quote,
    SimpleQuote, YieldTermStructure,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::tools::common::{DayCountKind, OptionKind};
use crate::tools::exotic_option::BarrierKind;
use crate::tools::vanilla_option::ExerciseKind;
use crate::validation::{ensure_finite, to_ql_date};

fn make_bsm_process(
    spot: f64,
    rate: f64,
    div: f64,
    vol: f64,
    eval_date: rustingale::Date,
    dc: &DayCounter,
) -> Result<Arc<GeneralizedBlackScholesProcess>, String> {
    let spot_quote: Arc<dyn Quote> = Arc::new(SimpleQuote::new(spot));
    let r_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, rate, dc.clone()).map_err(|e| e.to_string())?);
    let q_ts: Arc<dyn YieldTermStructure> =
        Arc::new(FlatForward::continuous(eval_date, div, dc.clone()).map_err(|e| e.to_string())?);
    let vol_ts: Arc<dyn BlackVolTermStructure> = Arc::new(BlackConstantVol::new(
        eval_date,
        Calendar::new(NullCalendar::new()),
        vol,
        dc.clone(),
    ));
    Ok(Arc::new(GeneralizedBlackScholesProcess::new(
        spot_quote, q_ts, r_ts, vol_ts,
    )))
}

// ---------------------------------------------------------------------------
// price_advanced_barrier_option
// ---------------------------------------------------------------------------

/// Double-barrier monitoring payoff convention.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum DoubleBarrierKind {
    /// Touching either barrier knocks the option in.
    KnockIn,
    /// Touching either barrier knocks the option out.
    KnockOut,
    /// Lower barrier knocks in, upper barrier knocks out (KIKO).
    Kiko,
    /// Lower barrier knocks out, upper barrier knocks in (KOKI).
    Koki,
}

impl DoubleBarrierKind {
    const fn into_ql(self) -> DoubleBarrierType {
        match self {
            Self::KnockIn => DoubleBarrierType::KnockIn,
            Self::KnockOut => DoubleBarrierType::KnockOut,
            Self::Kiko => DoubleBarrierType::Kiko,
            Self::Koki => DoubleBarrierType::Koki,
        }
    }
}

/// Partial-time barrier monitoring window.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum PartialBarrierRangeKind {
    /// Monitored from valuation date until `cover_event_date`.
    Start,
    /// Monitored from `cover_event_date` until expiry (two-sided knock-out).
    EndB1,
    /// Monitored from `cover_event_date` until expiry (one-sided immediate knock-out if breached at start).
    EndB2,
}

impl PartialBarrierRangeKind {
    const fn into_ql(self) -> PartialBarrierRange {
        match self {
            Self::Start => PartialBarrierRange::Start,
            Self::EndB1 => PartialBarrierRange::EndB1,
            Self::EndB2 => PartialBarrierRange::EndB2,
        }
    }
}

/// Payoff style for binary barrier options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum BinaryPayoffStyle {
    /// Fixed cash amount paid if triggered/unbreached at expiry.
    CashOrNothing,
    /// Underlying asset value paid if triggered/unbreached at expiry.
    AssetOrNothing,
}

/// Advanced barrier option variant specification.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "barrier_style", rename_all = "snake_case", deny_unknown_fields)]
pub enum AdvancedBarrierSpec {
    /// Double-barrier option (Ikeda-Kunitomo series).
    DoubleBarrier {
        /// Option strike $K > 0$.
        strike: f64,
        /// Double-barrier type (`knock_in`, `knock_out`, `kiko`, `koki`).
        barrier_type: DoubleBarrierKind,
        /// Lower barrier level $L > 0$.
        barrier_lo: f64,
        /// Upper barrier level $U > L$.
        barrier_hi: f64,
        /// Rebate paid on knock-out (default `0.0`).
        #[serde(default)]
        rebate: f64,
    },
    /// Soft-barrier option with continuous trigger band `[barrier_lo, barrier_hi]`.
    SoftBarrier {
        /// Option strike $K > 0$.
        strike: f64,
        /// Single-barrier side (`down_in`, `up_in`, `down_out`, `up_out`).
        barrier_type: BarrierKind,
        /// Lower edge of the soft barrier band.
        barrier_lo: f64,
        /// Upper edge of the soft barrier band.
        barrier_hi: f64,
    },
    /// Partial-time barrier option monitored before or after `cover_event_date`.
    PartialTimeBarrier {
        /// Option strike $K > 0$.
        strike: f64,
        /// Barrier side (`down_in`, `up_in`, `down_out`, `up_out`).
        barrier_type: BarrierKind,
        /// Partial monitoring window (`start`, `end_b1`, `end_b2`).
        barrier_range: PartialBarrierRangeKind,
        /// Barrier trigger level.
        barrier_level: f64,
        /// Cover event / window switch date (YYYY-MM-DD), strictly between `evaluation_date` and `expiry_date`.
        cover_event_date: NaiveDate,
        /// Rebate amount (default `0.0`).
        #[serde(default)]
        rebate: f64,
    },
    /// Two-asset outside barrier option (payoff on primary asset, barrier on secondary asset).
    TwoAssetBarrier {
        /// Option strike $K > 0$ on primary asset.
        strike: f64,
        /// Barrier side on secondary asset (`down_in`, `up_in`, `down_out`, `up_out`).
        barrier_type: BarrierKind,
        /// Barrier level on secondary asset.
        barrier_level: f64,
        /// Secondary barrier-monitoring asset spot price.
        spot2: f64,
        /// Secondary asset dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield2_decimal: f64,
        /// Secondary asset Black volatility (decimal).
        vol2_decimal: f64,
        /// Correlation between the two assets $\rho \in [-1, 1]$.
        correlation: f64,
    },
    /// American binary barrier option (cash-or-nothing or asset-or-nothing paid at expiry).
    BinaryBarrier {
        /// Strike $K > 0$.
        strike: f64,
        /// Single-barrier side (`down_in`, `up_in`, `down_out`, `up_out`).
        barrier_type: BarrierKind,
        /// Barrier trigger level.
        barrier_level: f64,
        /// Fixed cash amount for `cash_or_nothing` (default `1.0`).
        #[serde(default = "default_cash_payoff")]
        cash_payoff: f64,
        /// Binary payoff convention (`cash_or_nothing` or `asset_or_nothing`, default `cash_or_nothing`).
        #[serde(default = "default_binary_style")]
        payoff_style: BinaryPayoffStyle,
    },
}

const fn default_cash_payoff() -> f64 {
    1.0
}

const fn default_binary_style() -> BinaryPayoffStyle {
    BinaryPayoffStyle::CashOrNothing
}

const fn default_day_count() -> DayCountKind {
    DayCountKind::Actual365Fixed
}

/// Input parameters for `price_advanced_barrier_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceAdvancedBarrierParams {
    /// Current primary underlying spot price.
    pub spot: f64,
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Option expiry date (YYYY-MM-DD).
    pub expiry_date: NaiveDate,
    /// Continuously compounded risk-free rate (decimal).
    pub rate_decimal: f64,
    /// Continuously compounded dividend yield on primary asset (decimal, default `0.0`).
    #[serde(default)]
    pub dividend_yield_decimal: f64,
    /// Primary asset Black volatility (decimal).
    pub vol_decimal: f64,
    /// Option payoff side (`call` or `put`).
    pub option_type: OptionKind,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Advanced barrier specification.
    pub spec: AdvancedBarrierSpec,
}

/// Output payload for `price_advanced_barrier_option` and `price_multi_exotic_option`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExoticResultOutput {
    /// Present value (NPV).
    pub npv: f64,
    /// Engine name evaluated.
    pub engine: String,
    /// Delta, when populated.
    pub delta: Option<f64>,
    /// Gamma, when populated.
    pub gamma: Option<f64>,
    /// Vega, when populated.
    pub vega: Option<f64>,
    /// Theta, when populated.
    pub theta: Option<f64>,
    /// Rho, when populated.
    pub rho: Option<f64>,
}

impl PriceAdvancedBarrierParams {
    /// Validates parameters.
    pub fn validate(&self) -> Result<(), String> {
        if !self.spot.is_finite() || self.spot <= 0.0 {
            return Err("spot must be finite and positive.".into());
        }
        if self.expiry_date <= self.evaluation_date {
            return Err("expiry_date must be strictly after evaluation_date.".into());
        }
        if !self.rate_decimal.is_finite()
            || !self.dividend_yield_decimal.is_finite()
            || !self.vol_decimal.is_finite()
            || self.vol_decimal <= 0.0
        {
            return Err("Rates must be finite and vol_decimal positive.".into());
        }
        match &self.spec {
            AdvancedBarrierSpec::DoubleBarrier {
                strike,
                barrier_lo,
                barrier_hi,
                rebate,
                ..
            } => {
                if *strike <= 0.0
                    || *barrier_lo <= 0.0
                    || *barrier_hi <= *barrier_lo
                    || !rebate.is_finite()
                {
                    return Err(
                        "Require strike > 0, 0 < barrier_lo < barrier_hi, finite rebate.".into(),
                    );
                }
            }
            AdvancedBarrierSpec::SoftBarrier {
                strike,
                barrier_lo,
                barrier_hi,
                ..
            } => {
                if *strike <= 0.0 || *barrier_lo <= 0.0 || *barrier_hi <= *barrier_lo {
                    return Err("Require strike > 0 and 0 < barrier_lo < barrier_hi.".into());
                }
            }
            AdvancedBarrierSpec::PartialTimeBarrier {
                strike,
                barrier_level,
                cover_event_date,
                rebate,
                ..
            } => {
                if *strike <= 0.0 || *barrier_level <= 0.0 || !rebate.is_finite() {
                    return Err("Require strike > 0, barrier_level > 0, finite rebate.".into());
                }
                if *cover_event_date <= self.evaluation_date
                    || *cover_event_date >= self.expiry_date
                {
                    return Err("cover_event_date must lie strictly between evaluation_date and expiry_date.".into());
                }
            }
            AdvancedBarrierSpec::TwoAssetBarrier {
                strike,
                barrier_level,
                spot2,
                vol2_decimal,
                correlation,
                ..
            } => {
                if *strike <= 0.0 || *barrier_level <= 0.0 || *spot2 <= 0.0 || *vol2_decimal <= 0.0
                {
                    return Err(
                        "Require positive strike, barrier_level, spot2, and vol2_decimal.".into(),
                    );
                }
                if !(-1.0..=1.0).contains(correlation) {
                    return Err("correlation must be in [-1.0, 1.0].".into());
                }
            }
            AdvancedBarrierSpec::BinaryBarrier {
                strike,
                barrier_level,
                cash_payoff,
                ..
            } => {
                if *strike <= 0.0
                    || *barrier_level <= 0.0
                    || !cash_payoff.is_finite()
                    || *cash_payoff <= 0.0
                {
                    return Err("Require positive strike, barrier_level, and cash_payoff.".into());
                }
            }
        }
        Ok(())
    }
}

fn to_barrier_type(b: BarrierKind) -> rustingale::instruments::BarrierType {
    match b {
        BarrierKind::DownIn => rustingale::instruments::BarrierType::DownIn,
        BarrierKind::UpIn => rustingale::instruments::BarrierType::UpIn,
        BarrierKind::DownOut => rustingale::instruments::BarrierType::DownOut,
        BarrierKind::UpOut => rustingale::instruments::BarrierType::UpOut,
    }
}

/// Prices double, soft, partial-time, two-asset, or binary barrier options.
pub fn run_advanced_barrier(
    params: &PriceAdvancedBarrierParams,
) -> Result<ExoticResultOutput, String> {
    params.validate()?;

    let eval_date = to_ql_date(params.evaluation_date)?;
    let expiry = to_ql_date(params.expiry_date)?;
    let dc = params.day_count.into_day_counter();
    let proc = make_bsm_process(
        params.spot,
        params.rate_decimal,
        params.dividend_yield_decimal,
        params.vol_decimal,
        eval_date,
        &dc,
    )?;
    let euro = Exercise::european(expiry);

    let (res, engine): (rustingale::OptionResults, &str) = match &params.spec {
        AdvancedBarrierSpec::DoubleBarrier {
            strike,
            barrier_type,
            barrier_lo,
            barrier_hi,
            rebate,
        } => {
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let opt = DoubleBarrierOption::new(
                barrier_type.into_ql(),
                *barrier_lo,
                *barrier_hi,
                *rebate,
                payoff,
                euro,
            );
            (
                AnalyticDoubleBarrierEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("AnalyticDoubleBarrierEngine failed: {e}"))?,
                "AnalyticDoubleBarrierEngine",
            )
        }
        AdvancedBarrierSpec::SoftBarrier {
            strike,
            barrier_type,
            barrier_lo,
            barrier_hi,
        } => {
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let opt = SoftBarrierOption::new(
                to_barrier_type(*barrier_type),
                *barrier_lo,
                *barrier_hi,
                payoff,
                euro,
            )
            .map_err(|e| format!("SoftBarrierOption failed: {e}"))?;
            (
                AnalyticSoftBarrierEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("AnalyticSoftBarrierEngine failed: {e}"))?,
                "AnalyticSoftBarrierEngine",
            )
        }
        AdvancedBarrierSpec::PartialTimeBarrier {
            strike,
            barrier_type,
            barrier_range,
            barrier_level,
            cover_event_date,
            rebate,
        } => {
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let cover = to_ql_date(*cover_event_date)?;
            let opt = PartialTimeBarrierOption::new(
                to_barrier_type(*barrier_type),
                barrier_range.into_ql(),
                *barrier_level,
                *rebate,
                cover,
                payoff,
                euro,
            )
            .map_err(|e| format!("PartialTimeBarrierOption failed: {e}"))?;
            (
                AnalyticPartialTimeBarrierOptionEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("AnalyticPartialTimeBarrierOptionEngine failed: {e}"))?,
                "AnalyticPartialTimeBarrierOptionEngine",
            )
        }
        AdvancedBarrierSpec::TwoAssetBarrier {
            strike,
            barrier_type,
            barrier_level,
            spot2,
            dividend_yield2_decimal,
            vol2_decimal,
            correlation,
        } => {
            let proc2 = make_bsm_process(
                *spot2,
                params.rate_decimal,
                *dividend_yield2_decimal,
                *vol2_decimal,
                eval_date,
                &dc,
            )?;
            let payoff = PlainVanillaPayoff::new(params.option_type.into_ql(), *strike);
            let opt = TwoAssetBarrierOption::new(
                to_barrier_type(*barrier_type),
                *barrier_level,
                payoff,
                euro,
            )
            .map_err(|e| format!("TwoAssetBarrierOption failed: {e}"))?;
            (
                AnalyticTwoAssetBarrierEngine::new(proc, proc2, *correlation)
                    .calculate(&opt)
                    .map_err(|e| format!("AnalyticTwoAssetBarrierEngine failed: {e}"))?,
                "AnalyticTwoAssetBarrierEngine",
            )
        }
        AdvancedBarrierSpec::BinaryBarrier {
            strike,
            barrier_type,
            barrier_level,
            cash_payoff,
            payoff_style,
        } => {
            let payoff: StrikedPayoff = match payoff_style {
                BinaryPayoffStyle::CashOrNothing => {
                    CashOrNothingPayoff::new(params.option_type.into_ql(), *strike, *cash_payoff)
                        .into()
                }
                BinaryPayoffStyle::AssetOrNothing => {
                    AssetOrNothingPayoff::new(params.option_type.into_ql(), *strike).into()
                }
            };
            let amer = Exercise::american(eval_date, expiry, true)
                .map_err(|e| format!("Exercise::american failed: {e}"))?;
            let opt = BarrierOption::new(
                to_barrier_type(*barrier_type),
                *barrier_level,
                0.0,
                payoff,
                amer,
            );
            (
                AnalyticBinaryBarrierEngine::new(proc)
                    .calculate(&opt)
                    .map_err(|e| format!("AnalyticBinaryBarrierEngine failed: {e}"))?,
                "AnalyticBinaryBarrierEngine",
            )
        }
    };

    ensure_finite(&[("npv", res.value)])?;

    Ok(ExoticResultOutput {
        npv: res.value,
        engine: engine.to_string(),
        delta: res.delta.filter(|v| v.is_finite()),
        gamma: res.gamma.filter(|v| v.is_finite()),
        vega: res.vega.filter(|v| v.is_finite()),
        theta: res.theta.filter(|v| v.is_finite()),
        rho: res.rho.filter(|v| v.is_finite()),
    })
}

// ---------------------------------------------------------------------------
// price_multi_exotic_option
// ---------------------------------------------------------------------------

/// Tagged specification for non-barrier exotic option pricers.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "exotic_style", rename_all = "snake_case", deny_unknown_fields)]
pub enum MultiExoticSpec {
    /// Quanto-adjusted European vanilla option paid in domestic currency.
    Quanto {
        /// Underlying asset spot price.
        spot: f64,
        /// Option strike $K > 0$.
        strike: f64,
        /// Domestic risk-free rate (decimal).
        rate_decimal: f64,
        /// Foreign risk-free rate (decimal).
        foreign_rate_decimal: f64,
        /// Asset dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Asset volatility (decimal).
        vol_decimal: f64,
        /// FX rate volatility (decimal).
        fx_vol_decimal: f64,
        /// Correlation between asset and FX rate $\rho \in [-1, 1]$.
        correlation: f64,
        /// Option payoff side (`call` or `put`).
        option_type: OptionKind,
        /// Option expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
    },
    /// Cliquet (ratchet) series of forward-starting reset options.
    Cliquet {
        /// Current underlying spot price.
        spot: f64,
        /// Strike moneyness multiplier relative to each reset spot (e.g., `1.0` for ATM).
        moneyness: f64,
        /// Strictly increasing reset dates (YYYY-MM-DD), all strictly between `evaluation_date` and `expiry_date`.
        #[schemars(length(min = 1, max = 100))]
        reset_dates: Vec<NaiveDate>,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
        /// Option side (`call` or `put`).
        option_type: OptionKind,
        /// Final expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
    },
    /// Forward-start European vanilla option with strike fixed at `reset_date`.
    ForwardStart {
        /// Current underlying spot price.
        spot: f64,
        /// Strike moneyness multiplier (e.g., `1.0`).
        moneyness: f64,
        /// Reset date when strike is determined (YYYY-MM-DD).
        reset_date: NaiveDate,
        /// Option expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
        /// Option side (`call` or `put`).
        option_type: OptionKind,
    },
    /// Simple chooser option allowing holder to choose Call or Put at `choosing_date` with common strike.
    SimpleChooser {
        /// Current underlying spot price.
        spot: f64,
        /// Common Call/Put strike $K > 0$.
        strike: f64,
        /// Choosing date (YYYY-MM-DD).
        choosing_date: NaiveDate,
        /// Option expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
    },
    /// Complex chooser option with distinct Call and Put strikes and expiries.
    ComplexChooser {
        /// Current underlying spot price.
        spot: f64,
        /// Call strike $K_c > 0$.
        call_strike: f64,
        /// Put strike $K_p > 0$.
        put_strike: f64,
        /// Choosing date (YYYY-MM-DD).
        choosing_date: NaiveDate,
        /// Call expiry date (YYYY-MM-DD).
        call_expiry_date: NaiveDate,
        /// Put expiry date (YYYY-MM-DD).
        put_expiry_date: NaiveDate,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
    },
    /// Geske compound option (option on an option).
    Compound {
        /// Current underlying spot price.
        spot: f64,
        /// Outer (mother) option side (`call` or `put`).
        mother_type: OptionKind,
        /// Outer (mother) option strike.
        mother_strike: f64,
        /// Outer (mother) expiry date (YYYY-MM-DD).
        mother_expiry_date: NaiveDate,
        /// Inner (daughter) option side (`call` or `put`).
        daughter_type: OptionKind,
        /// Inner (daughter) option strike.
        daughter_strike: f64,
        /// Inner (daughter) expiry date (YYYY-MM-DD), after `mother_expiry_date`.
        daughter_expiry_date: NaiveDate,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
    },
    /// Margrabe exchange option paying `max(q1*S1 - q2*S2, 0)`.
    Margrabe {
        /// Asset 1 spot price.
        spot1: f64,
        /// Asset 1 quantity multiplier (integer >= 1, default `1`).
        #[serde(default = "default_qty")]
        q_asset1: u32,
        /// Asset 1 dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield1_decimal: f64,
        /// Asset 1 volatility (decimal).
        vol1_decimal: f64,
        /// Asset 2 spot price.
        spot2: f64,
        /// Asset 2 quantity multiplier (integer >= 1, default `1`).
        #[serde(default = "default_qty")]
        q_asset2: u32,
        /// Asset 2 dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield2_decimal: f64,
        /// Asset 2 volatility (decimal).
        vol2_decimal: f64,
        /// Correlation between asset 1 and asset 2 $\rho \in [-1, 1]$.
        correlation: f64,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Exercise style (`european` or `american`, default `european`).
        #[serde(default = "default_euro")]
        exercise: ExerciseKind,
        /// Option expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
    },
    /// Two-asset correlation digital/vanilla payoff triggered on a second asset vs `strike2`.
    TwoAssetCorrelation {
        /// Asset 1 spot price.
        spot1: f64,
        /// Asset 1 strike $K_1$.
        strike1: f64,
        /// Asset 1 dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield1_decimal: f64,
        /// Asset 1 volatility (decimal).
        vol1_decimal: f64,
        /// Asset 2 spot price.
        spot2: f64,
        /// Asset 2 trigger threshold $K_2$.
        strike2: f64,
        /// Asset 2 dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield2_decimal: f64,
        /// Asset 2 volatility (decimal).
        vol2_decimal: f64,
        /// Correlation $\rho \in [-1, 1]$.
        correlation: f64,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Option side (`call` or `put`).
        option_type: OptionKind,
        /// Option expiry date (YYYY-MM-DD).
        expiry_date: NaiveDate,
    },
    /// Holder-extensible European option (holder pays `extension_premium` at first expiry to extend).
    HolderExtensible {
        /// Current underlying spot price.
        spot: f64,
        /// Initial strike.
        strike: f64,
        /// First expiry date (YYYY-MM-DD).
        first_expiry_date: NaiveDate,
        /// Extended strike if extended.
        second_strike: f64,
        /// Extended expiry date (YYYY-MM-DD), after `first_expiry_date`.
        second_expiry_date: NaiveDate,
        /// Extension premium paid by holder at `first_expiry_date`.
        extension_premium: f64,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
        /// Option side (`call` or `put`).
        option_type: OptionKind,
    },
    /// Writer-extensible option automatically extending if out of the money at first expiry.
    WriterExtensible {
        /// Current underlying spot price.
        spot: f64,
        /// Initial strike.
        strike: f64,
        /// First expiry date (YYYY-MM-DD).
        first_expiry_date: NaiveDate,
        /// Second strike if extended.
        second_strike: f64,
        /// Second expiry date (YYYY-MM-DD), after `first_expiry_date`.
        second_expiry_date: NaiveDate,
        /// Risk-free rate (decimal).
        rate_decimal: f64,
        /// Dividend yield (decimal, default `0.0`).
        #[serde(default)]
        dividend_yield_decimal: f64,
        /// Volatility (decimal).
        vol_decimal: f64,
        /// Option side (`call` or `put`).
        option_type: OptionKind,
    },
}

const fn default_qty() -> u32 {
    1
}

const fn default_euro() -> ExerciseKind {
    ExerciseKind::European
}

/// Input parameters for `price_multi_exotic_option`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PriceMultiExoticParams {
    /// Valuation / evaluation date (YYYY-MM-DD).
    pub evaluation_date: NaiveDate,
    /// Day-count convention (default `Actual365Fixed`).
    #[serde(default = "default_day_count")]
    pub day_count: DayCountKind,
    /// Exotic option configuration.
    pub spec: MultiExoticSpec,
}

fn check_pos(val: f64, name: &str) -> Result<(), String> {
    if !val.is_finite() || val <= 0.0 {
        return Err(format!("{name} must be finite and positive."));
    }
    Ok(())
}

/// Prices Quanto, Cliquet, Forward-Start, Chooser, Compound, Margrabe, Two-Asset Correlation, or Extensible options.
pub fn run_multi_exotic(params: &PriceMultiExoticParams) -> Result<ExoticResultOutput, String> {
    let eval_date = to_ql_date(params.evaluation_date)?;
    let dc = params.day_count.into_day_counter();
    let cal = Calendar::new(NullCalendar::new());

    let (npv, engine, delta, gamma, vega, theta, rho) = match &params.spec {
        MultiExoticSpec::Quanto {
            spot,
            strike,
            rate_decimal,
            foreign_rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
            fx_vol_decimal,
            correlation,
            option_type,
            expiry_date,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*strike, "strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            check_pos(*fx_vol_decimal, "fx_vol_decimal")?;
            if *expiry_date <= params.evaluation_date {
                return Err("expiry_date must be after evaluation_date.".into());
            }
            if !(-1.0..=1.0).contains(correlation) {
                return Err("correlation must be in [-1.0, 1.0].".into());
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let rf_ts: Arc<dyn YieldTermStructure> = Arc::new(
                FlatForward::continuous(eval_date, *foreign_rate_decimal, dc.clone())
                    .map_err(|e| e.to_string())?,
            );
            let fx_vol_ts: Arc<dyn BlackVolTermStructure> =
                Arc::new(BlackConstantVol::new(eval_date, cal, *fx_vol_decimal, dc));
            let opt = VanillaOption::new(
                PlainVanillaPayoff::new(option_type.into_ql(), *strike),
                Exercise::european(to_ql_date(*expiry_date)?),
            );
            let res = QuantoEngine::new(
                proc,
                rf_ts,
                fx_vol_ts,
                Arc::new(SimpleQuote::new(*correlation)),
                |p| Ok(AnalyticEuropeanEngine::new(p)),
            )
            .calculate(&opt)
            .map_err(|e| format!("QuantoEngine failed: {e}"))?;
            (
                res.results.value,
                "QuantoEngine".to_string(),
                res.results.delta,
                res.results.gamma,
                res.results.vega,
                res.results.theta,
                res.results.rho,
            )
        }
        MultiExoticSpec::Cliquet {
            spot,
            moneyness,
            reset_dates,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
            option_type,
            expiry_date,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*moneyness, "moneyness")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if reset_dates.is_empty() || *expiry_date <= params.evaluation_date {
                return Err(
                    "Cliquet requires non-empty reset_dates and expiry_date > evaluation_date."
                        .into(),
                );
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let mut resets = Vec::with_capacity(reset_dates.len());
            for &d in reset_dates {
                resets.push(to_ql_date(d)?);
            }
            let opt = CliquetOption::new(
                PercentageStrikePayoff::new(option_type.into_ql(), *moneyness),
                Exercise::european(to_ql_date(*expiry_date)?),
                resets,
            )
            .map_err(|e| format!("CliquetOption failed: {e}"))?;
            let res = AnalyticCliquetEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticCliquetEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticCliquetEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::ForwardStart {
            spot,
            moneyness,
            reset_date,
            expiry_date,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
            option_type,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*moneyness, "moneyness")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *reset_date <= params.evaluation_date || *expiry_date <= *reset_date {
                return Err("Require evaluation_date < reset_date < expiry_date.".into());
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = ForwardVanillaOption::new(
                *moneyness,
                to_ql_date(*reset_date)?,
                PlainVanillaPayoff::new(option_type.into_ql(), *spot),
                Exercise::european(to_ql_date(*expiry_date)?),
            )
            .map_err(|e| format!("ForwardVanillaOption failed: {e}"))?;
            let res = ForwardVanillaEngine::new(
                proc,
                (|p| Ok(AnalyticEuropeanEngine::new(p)))
                    as fn(
                        Arc<GeneralizedBlackScholesProcess>,
                    ) -> rustingale::Result<AnalyticEuropeanEngine>,
            )
            .calculate(&opt)
            .map_err(|e| format!("ForwardVanillaEngine failed: {e}"))?;
            (
                res.value,
                "ForwardVanillaEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::SimpleChooser {
            spot,
            strike,
            choosing_date,
            expiry_date,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*strike, "strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *choosing_date <= params.evaluation_date || *expiry_date <= *choosing_date {
                return Err("Require evaluation_date < choosing_date < expiry_date.".into());
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = SimpleChooserOption::new(
                to_ql_date(*choosing_date)?,
                *strike,
                Exercise::european(to_ql_date(*expiry_date)?),
            )
            .map_err(|e| format!("SimpleChooserOption failed: {e}"))?;
            let res = AnalyticSimpleChooserEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticSimpleChooserEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticSimpleChooserEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::ComplexChooser {
            spot,
            call_strike,
            put_strike,
            choosing_date,
            call_expiry_date,
            put_expiry_date,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*call_strike, "call_strike")?;
            check_pos(*put_strike, "put_strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *choosing_date <= params.evaluation_date
                || *call_expiry_date <= *choosing_date
                || *put_expiry_date <= *choosing_date
            {
                return Err(
                    "choosing_date must lie between evaluation_date and both expiries.".into(),
                );
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = ComplexChooserOption::new(
                to_ql_date(*choosing_date)?,
                *call_strike,
                *put_strike,
                Exercise::european(to_ql_date(*call_expiry_date)?),
                Exercise::european(to_ql_date(*put_expiry_date)?),
            )
            .map_err(|e| format!("ComplexChooserOption failed: {e}"))?;
            let res = AnalyticComplexChooserEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticComplexChooserEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticComplexChooserEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::Compound {
            spot,
            mother_type,
            mother_strike,
            mother_expiry_date,
            daughter_type,
            daughter_strike,
            daughter_expiry_date,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*mother_strike, "mother_strike")?;
            check_pos(*daughter_strike, "daughter_strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *mother_expiry_date <= params.evaluation_date
                || *daughter_expiry_date <= *mother_expiry_date
            {
                return Err(
                    "Require evaluation_date < mother_expiry_date < daughter_expiry_date.".into(),
                );
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = CompoundOption::new(
                PlainVanillaPayoff::new(mother_type.into_ql(), *mother_strike),
                Exercise::european(to_ql_date(*mother_expiry_date)?),
                PlainVanillaPayoff::new(daughter_type.into_ql(), *daughter_strike),
                Exercise::european(to_ql_date(*daughter_expiry_date)?),
            )
            .map_err(|e| format!("CompoundOption failed: {e}"))?;
            let res = AnalyticCompoundOptionEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticCompoundOptionEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticCompoundOptionEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::Margrabe {
            spot1,
            q_asset1,
            dividend_yield1_decimal,
            vol1_decimal,
            spot2,
            q_asset2,
            dividend_yield2_decimal,
            vol2_decimal,
            correlation,
            rate_decimal,
            exercise,
            expiry_date,
        } => {
            check_pos(*spot1, "spot1")?;
            check_pos(*spot2, "spot2")?;
            check_pos(*vol1_decimal, "vol1_decimal")?;
            check_pos(*vol2_decimal, "vol2_decimal")?;
            if *expiry_date <= params.evaluation_date {
                return Err("expiry_date must be after evaluation_date.".into());
            }
            if !(-1.0..=1.0).contains(correlation) {
                return Err("correlation must be in [-1.0, 1.0].".into());
            }
            let p1 = make_bsm_process(
                *spot1,
                *rate_decimal,
                *dividend_yield1_decimal,
                *vol1_decimal,
                eval_date,
                &dc,
            )?;
            let p2 = make_bsm_process(
                *spot2,
                *rate_decimal,
                *dividend_yield2_decimal,
                *vol2_decimal,
                eval_date,
                &dc,
            )?;
            let ql_exp = to_ql_date(*expiry_date)?;
            let ex = match exercise {
                ExerciseKind::European => Exercise::european(ql_exp),
                ExerciseKind::American => Exercise::american(eval_date, ql_exp, false)
                    .map_err(|e| format!("Exercise::american failed: {e}"))?,
            };
            let opt = MargrabeOption::new(*q_asset1, *q_asset2, ex)
                .map_err(|e| format!("MargrabeOption failed: {e}"))?;
            let (res, name) = match exercise {
                ExerciseKind::European => (
                    AnalyticEuropeanMargrabeEngine::new(p1, p2, *correlation)
                        .calculate(&opt)
                        .map_err(|e| format!("AnalyticEuropeanMargrabeEngine failed: {e}"))?,
                    "AnalyticEuropeanMargrabeEngine",
                ),
                ExerciseKind::American => (
                    AnalyticAmericanMargrabeEngine::new(p1, p2, *correlation)
                        .calculate(&opt)
                        .map_err(|e| format!("AnalyticAmericanMargrabeEngine failed: {e}"))?,
                    "AnalyticAmericanMargrabeEngine",
                ),
            };
            (
                res.results.value,
                name.to_string(),
                res.delta1,
                res.gamma1,
                None,
                res.results.theta,
                res.results.rho,
            )
        }
        MultiExoticSpec::TwoAssetCorrelation {
            spot1,
            strike1,
            dividend_yield1_decimal,
            vol1_decimal,
            spot2,
            strike2,
            dividend_yield2_decimal,
            vol2_decimal,
            correlation,
            rate_decimal,
            option_type,
            expiry_date,
        } => {
            check_pos(*spot1, "spot1")?;
            check_pos(*spot2, "spot2")?;
            check_pos(*strike1, "strike1")?;
            check_pos(*strike2, "strike2")?;
            check_pos(*vol1_decimal, "vol1_decimal")?;
            check_pos(*vol2_decimal, "vol2_decimal")?;
            if *expiry_date <= params.evaluation_date {
                return Err("expiry_date must be after evaluation_date.".into());
            }
            if !(-1.0..=1.0).contains(correlation) {
                return Err("correlation must be in [-1.0, 1.0].".into());
            }
            let p1 = make_bsm_process(
                *spot1,
                *rate_decimal,
                *dividend_yield1_decimal,
                *vol1_decimal,
                eval_date,
                &dc,
            )?;
            let p2 = make_bsm_process(
                *spot2,
                *rate_decimal,
                *dividend_yield2_decimal,
                *vol2_decimal,
                eval_date,
                &dc,
            )?;
            let opt = TwoAssetCorrelationOption::new(
                option_type.into_ql(),
                *strike1,
                *strike2,
                Exercise::european(to_ql_date(*expiry_date)?),
            )
            .map_err(|e| format!("TwoAssetCorrelationOption failed: {e}"))?;
            let res = AnalyticTwoAssetCorrelationEngine::new(p1, p2, *correlation)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticTwoAssetCorrelationEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticTwoAssetCorrelationEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::HolderExtensible {
            spot,
            strike,
            first_expiry_date,
            second_strike,
            second_expiry_date,
            extension_premium,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
            option_type,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*strike, "strike")?;
            check_pos(*second_strike, "second_strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *first_expiry_date <= params.evaluation_date
                || *second_expiry_date <= *first_expiry_date
            {
                return Err(
                    "Require evaluation_date < first_expiry_date < second_expiry_date.".into(),
                );
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = HolderExtensibleOption::new(
                *extension_premium,
                to_ql_date(*second_expiry_date)?,
                *second_strike,
                PlainVanillaPayoff::new(option_type.into_ql(), *strike),
                Exercise::european(to_ql_date(*first_expiry_date)?),
            )
            .map_err(|e| format!("HolderExtensibleOption failed: {e}"))?;
            let res = AnalyticHolderExtensibleOptionEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticHolderExtensibleOptionEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticHolderExtensibleOptionEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
        MultiExoticSpec::WriterExtensible {
            spot,
            strike,
            first_expiry_date,
            second_strike,
            second_expiry_date,
            rate_decimal,
            dividend_yield_decimal,
            vol_decimal,
            option_type,
        } => {
            check_pos(*spot, "spot")?;
            check_pos(*strike, "strike")?;
            check_pos(*second_strike, "second_strike")?;
            check_pos(*vol_decimal, "vol_decimal")?;
            if *first_expiry_date <= params.evaluation_date
                || *second_expiry_date <= *first_expiry_date
            {
                return Err(
                    "Require evaluation_date < first_expiry_date < second_expiry_date.".into(),
                );
            }
            let proc = make_bsm_process(
                *spot,
                *rate_decimal,
                *dividend_yield_decimal,
                *vol_decimal,
                eval_date,
                &dc,
            )?;
            let opt = WriterExtensibleOption::new(
                PlainVanillaPayoff::new(option_type.into_ql(), *strike),
                Exercise::european(to_ql_date(*first_expiry_date)?),
                PlainVanillaPayoff::new(option_type.into_ql(), *second_strike),
                Exercise::european(to_ql_date(*second_expiry_date)?),
            )
            .map_err(|e| format!("WriterExtensibleOption failed: {e}"))?;
            let res = AnalyticWriterExtensibleOptionEngine::new(proc)
                .calculate(&opt)
                .map_err(|e| format!("AnalyticWriterExtensibleOptionEngine failed: {e}"))?;
            (
                res.value,
                "AnalyticWriterExtensibleOptionEngine".to_string(),
                res.delta,
                res.gamma,
                res.vega,
                res.theta,
                res.rho,
            )
        }
    };

    ensure_finite(&[("npv", npv)])?;

    Ok(ExoticResultOutput {
        npv,
        engine,
        delta: delta.filter(|v| v.is_finite()),
        gamma: gamma.filter(|v| v.is_finite()),
        vega: vega.filter(|v| v.is_finite()),
        theta: theta.filter(|v| v.is_finite()),
        rho: rho.filter(|v| v.is_finite()),
    })
}
