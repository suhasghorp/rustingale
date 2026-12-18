//! Internal tool catalog supporting lazy discovery (`search_tools`, `describe_tool`, `execute_tool`).

use std::collections::BTreeSet;

use schemars::JsonSchema;
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use serde_json::{Map, Value};

use crate::cache::CurveCache;
use crate::tools::{
    advanced_exotics::{
        self, ExoticResultOutput, PriceAdvancedBarrierParams, PriceMultiExoticParams,
    },
    basket_option::{self, PriceBasketOptionOutput, PriceBasketOptionParams},
    bond::{self, PriceBondOutput, PriceBondParams},
    credit_curve::{self, BootstrapCreditCurveOutput, BootstrapCreditCurveParams},
    exotic_option::{self, PriceExoticOptionOutput, PriceExoticOptionParams},
    historical_var::{self, ComputeHistoricalVarOutput, ComputeHistoricalVarParams},
    market_data::{self, GetMarketDataOutput, GetMarketDataParams},
    rates_options::{
        self, PriceCapFloorOutput, PriceCapFloorParams, PriceSwaptionOutput, PriceSwaptionParams,
    },
    rates_vol::{
        self, EvaluateSwaptionVolOutput, EvaluateSwaptionVolParams, StripCapFloorVolOutput,
        StripCapFloorVolParams,
    },
    schedule::{self, GenerateScheduleOutput, GenerateScheduleParams},
    simulate_paths::{self, SimulatePathsOutput, SimulatePathsParams},
    stochastic_vol_option::{self, PriceStochasticVolOptionOutput, PriceStochasticVolOptionParams},
    swap::{self, PriceSwapOutput, PriceSwapParams},
    vanilla_option::{
        self, CalculateImpliedVolOutput, CalculateImpliedVolParams, PriceVanillaOptionOutput,
        PriceVanillaOptionParams,
    },
    vol_surface::{
        self, BuildBlackVolSurfaceOutput, BuildBlackVolSurfaceParams, CalibrateAndreasenHugeOutput,
        CalibrateAndreasenHugeParams,
    },
    volatility_smile::{self, EvaluateSmileOutput, EvaluateSmileParams},
    xva_portfolio::{self, ComputePortfolioXvaOutput, ComputePortfolioXvaParams},
    yield_curve::{self, BootstrapYieldCurveOutput, BootstrapYieldCurveParams},
};

type SchemaFn = fn() -> Value;
type DispatchFn = fn(Value, &CurveCache) -> Result<Value, String>;

/// Catalog metadata and schema/dispatch hooks for a single Rustingale MCP tool.
#[derive(Clone, Copy)]
pub struct ToolCatalogEntry {
    /// Unique MCP tool identifier.
    pub name: &'static str,
    /// Functional domain category (e.g., `curves`, `credit`, `equity`, `fixed_income`, `rates`).
    pub category: &'static str,
    /// Concise one-line summary returned in search results.
    pub summary: &'static str,
    /// Searchable domain keywords.
    pub keywords: &'static [&'static str],
    input_schema: SchemaFn,
    output_schema: SchemaFn,
    dispatch: DispatchFn,
}

impl ToolCatalogEntry {
    fn schema_of<T: JsonSchema>() -> Value {
        serde_json::to_value(schemars::schema_for!(T)).unwrap_or(Value::Null)
    }

    fn entry<P, O>(
        name: &'static str,
        category: &'static str,
        summary: &'static str,
        keywords: &'static [&'static str],
        dispatch: DispatchFn,
    ) -> Self
    where
        P: JsonSchema,
        O: JsonSchema,
    {
        Self {
            name,
            category,
            summary,
            keywords,
            input_schema: Self::schema_of::<P>,
            output_schema: Self::schema_of::<O>,
            dispatch,
        }
    }

    /// Generates the JSON Schema for this tool's input parameters.
    pub fn input_schema(&self) -> Value {
        (self.input_schema)()
    }

    /// Generates the JSON Schema for this tool's structured output.
    pub fn output_schema(&self) -> Value {
        (self.output_schema)()
    }

    /// Executes this tool against deserialized JSON arguments and shared curve cache.
    pub fn execute(&self, arguments: Value, cache: &CurveCache) -> Result<Value, String> {
        (self.dispatch)(arguments, cache)
    }
}

fn dispatch_typed<P, O, F>(arguments: Value, cache: &CurveCache, f: F) -> Result<Value, String>
where
    P: DeserializeOwned,
    O: Serialize,
    F: FnOnce(&P, &CurveCache) -> Result<O, String>,
{
    let params: P =
        serde_json::from_value(arguments).map_err(|e| format!("Invalid tool arguments: {e}"))?;
    let out = f(&params, cache)?;
    serde_json::to_value(out).map_err(|e| format!("Failed to serialize tool output: {e}"))
}

/// Input parameters for `search_tools`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchToolsParams {
    /// Optional keyword query matched across tool names, categories, keywords, and summaries.
    #[serde(default)]
    pub query: Option<String>,
    /// Optional category filter (e.g., `curves`, `credit`, `equity`, `fixed_income`, `rates`, `schedules`).
    #[serde(default)]
    pub category: Option<String>,
    /// Maximum number of matches to return (defaults to 10, capped at 50).
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Compact descriptor for a catalog tool returned by `search_tools`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ToolSummary {
    /// Tool name to pass to `describe_tool` or `execute_tool`.
    pub name: String,
    /// Domain category of the tool.
    pub category: String,
    /// Concise description of what the tool computes.
    pub summary: String,
}

/// Output payload for `search_tools`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct SearchToolsOutput {
    /// Total number of tools registered in the Rustingale catalog.
    pub total_catalog_tools: usize,
    /// Available catalog categories.
    pub categories: Vec<String>,
    /// Matching tools ranked by relevance.
    pub matches: Vec<ToolSummary>,
}

/// Input parameters for `describe_tool`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeToolParams {
    /// Exact tool name from `search_tools`.
    pub name: String,
}

/// Output payload for `describe_tool`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DescribeToolOutput {
    /// Tool name.
    pub name: String,
    /// Domain category.
    pub category: String,
    /// Concise summary.
    pub summary: String,
    /// JSON Schema describing expected `arguments` for `execute_tool`.
    pub input_schema: Value,
    /// JSON Schema describing the `result` returned by `execute_tool`.
    pub output_schema: Value,
}

/// Input parameters for `execute_tool`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecuteToolParams {
    /// Exact tool name discovered via `search_tools`.
    pub name: String,
    /// JSON object matching the tool's `input_schema` from `describe_tool`.
    #[serde(default)]
    pub arguments: Map<String, Value>,
}

/// Output payload for `execute_tool`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct ExecuteToolOutput {
    /// Name of the catalog tool that ran.
    pub tool: String,
    /// Structured JSON output returned by the executed tool.
    pub result: Value,
}

/// Searchable catalog of Rustingale quantitative finance tools.
pub struct ToolRegistry {
    entries: Vec<ToolCatalogEntry>,
}

impl ToolRegistry {
    /// Builds the default catalog containing all Rustingale MCP quantitative finance tools.
    pub fn default_catalog() -> Self {
        Self {
            entries: vec![
                ToolCatalogEntry::entry::<GetMarketDataParams, GetMarketDataOutput>(
                    "get_market_data",
                    "market_data",
                    "Get simulated market data (curves, FX, vol surfaces, credit spreads, equity basket, VaR history) for today or a date in the last two years.",
                    &[
                        "market", "data", "today", "latest", "quotes", "sofr", "treasury", "eur",
                        "fx", "spot", "vol", "surface", "cds", "spreads", "basket", "simulated", "history",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| market_data::run(p)),
                ),
                ToolCatalogEntry::entry::<GenerateScheduleParams, GenerateScheduleOutput>(
                    "generate_schedule",
                    "schedules",
                    "Compute business-day adjusted cashflow dates and accrual year fractions.",
                    &[
                        "schedule", "calendar", "dates", "accrual", "coupon", "tenor",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| schedule::run(p)),
                ),
                ToolCatalogEntry::entry::<BootstrapYieldCurveParams, BootstrapYieldCurveOutput>(
                    "bootstrap_yield_curve",
                    "curves",
                    "Bootstrap a yield term structure from deposits, OIS, and swaps and cache curve_id.",
                    &[
                        "yield", "discount", "zero", "forward", "ois", "swap", "deposit", "curve",
                    ],
                    |args, cache| dispatch_typed(args, cache, yield_curve::run),
                ),
                ToolCatalogEntry::entry::<BootstrapCreditCurveParams, BootstrapCreditCurveOutput>(
                    "bootstrap_credit_curve",
                    "credit",
                    "Bootstrap a survival/hazard-rate credit curve from par CDS spreads (in bps).",
                    &[
                        "credit", "cds", "hazard", "survival", "default", "recovery", "curve",
                    ],
                    |args, cache| dispatch_typed(args, cache, credit_curve::run),
                ),
                ToolCatalogEntry::entry::<PriceVanillaOptionParams, PriceVanillaOptionOutput>(
                    "price_vanilla_option",
                    "equity",
                    "Price a European or American vanilla call/put option and compute Greeks.",
                    &[
                        "option",
                        "vanilla",
                        "european",
                        "american",
                        "black-scholes",
                        "greeks",
                        "qd+",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| vanilla_option::run_price(p)),
                ),
                ToolCatalogEntry::entry::<CalculateImpliedVolParams, CalculateImpliedVolOutput>(
                    "calculate_implied_vol",
                    "equity",
                    "Invert an observed European or American option price into Black-Scholes implied vol.",
                    &[
                        "implied",
                        "volatility",
                        "vol",
                        "iv",
                        "option",
                        "solver",
                        "black-scholes",
                    ],
                    |args, cache| {
                        dispatch_typed(args, cache, |p, _| vanilla_option::run_implied_vol(p))
                    },
                ),
                ToolCatalogEntry::entry::<PriceExoticOptionParams, PriceExoticOptionOutput>(
                    "price_exotic_option",
                    "equity",
                    "Price Barrier, discrete Asian, or continuous Lookback options (Analytic, FDM, Monte Carlo).",
                    &[
                        "exotic",
                        "barrier",
                        "asian",
                        "lookback",
                        "fdm",
                        "finite-difference",
                        "monte-carlo",
                        "mc",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| exotic_option::run(p)),
                ),
                ToolCatalogEntry::entry::<PriceBondParams, PriceBondOutput>(
                    "price_bond",
                    "fixed_income",
                    "Value fixed, floating, or zero-coupon bonds with price, YTM, duration, convexity, and DV01.",
                    &[
                        "bond",
                        "fixed",
                        "floating",
                        "zero-coupon",
                        "ytm",
                        "duration",
                        "convexity",
                        "dv01",
                    ],
                    |args, cache| dispatch_typed(args, cache, bond::run),
                ),
                ToolCatalogEntry::entry::<PriceSwapParams, PriceSwapOutput>(
                    "price_interest_rate_swap",
                    "rates",
                    "Value a vanilla fixed-vs-floating interest rate swap (NPV, fair rate, fair spread, leg BPS).",
                    &[
                        "swap", "irs", "interest", "rate", "fixed", "floating", "bps", "payer",
                        "receiver",
                    ],
                    |args, cache| dispatch_typed(args, cache, swap::run),
                ),
                ToolCatalogEntry::entry::<EvaluateSmileParams, EvaluateSmileOutput>(
                    "evaluate_smile_section",
                    "volatility",
                    "Evaluate or calibrate SABR, No-Arb SABR, SVI, ZABR, Kahale, or interpolated volatility smiles.",
                    &[
                        "smile",
                        "sabr",
                        "noarb",
                        "svi",
                        "zabr",
                        "kahale",
                        "calibrate",
                        "skew",
                        "density",
                        "volatility",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| volatility_smile::run(p)),
                ),
                ToolCatalogEntry::entry::<BuildBlackVolSurfaceParams, BuildBlackVolSurfaceOutput>(
                    "build_black_vol_surface",
                    "volatility",
                    "Construct a 2-D Black variance surface and optionally extract Dupire local volatilities.",
                    &[
                        "vol",
                        "surface",
                        "black",
                        "variance",
                        "dupire",
                        "local_vol",
                        "implied",
                        "volatility",
                    ],
                    |args, cache| {
                        dispatch_typed(args, cache, |p, _| vol_surface::run_black_vol_surface(p))
                    },
                ),
                ToolCatalogEntry::entry::<CalibrateAndreasenHugeParams, CalibrateAndreasenHugeOutput>(
                    "calibrate_andreasen_huge_surface",
                    "volatility",
                    "Calibrate an arbitrage-free Andreasen-Huge local-volatility surface to vanilla option quotes.",
                    &[
                        "andreasen",
                        "huge",
                        "local_vol",
                        "volatility",
                        "surface",
                        "calibrate",
                        "arbitrage-free",
                    ],
                    |args, cache| {
                        dispatch_typed(args, cache, |p, _| vol_surface::run_andreasen_huge(p))
                    },
                ),
                ToolCatalogEntry::entry::<EvaluateSwaptionVolParams, EvaluateSwaptionVolOutput>(
                    "evaluate_swaption_vol_surface",
                    "volatility",
                    "Build a SwaptionVolatilityMatrix and optional SABR swaption volatility cube.",
                    &[
                        "swaption",
                        "volatility",
                        "matrix",
                        "cube",
                        "sabr",
                        "normal",
                        "shifted",
                        "rates",
                    ],
                    |args, cache| dispatch_typed(args, cache, rates_vol::run_swaption_vol),
                ),
                ToolCatalogEntry::entry::<StripCapFloorVolParams, StripCapFloorVolOutput>(
                    "strip_capfloor_vol",
                    "volatility",
                    "Build a CapFloorTermVolSurface and optionally strip forward caplet/optionlet volatilities.",
                    &[
                        "cap",
                        "floor",
                        "caplet",
                        "optionlet",
                        "strip",
                        "volatility",
                        "surface",
                        "rates",
                    ],
                    |args, cache| dispatch_typed(args, cache, rates_vol::run_strip_capfloor_vol),
                ),
                ToolCatalogEntry::entry::<
                    PriceStochasticVolOptionParams,
                    PriceStochasticVolOptionOutput,
                >(
                    "price_stochastic_vol_option",
                    "equity",
                    "Price vanilla options under Heston, Bates, Rough Heston, CEV, SABR FD, or Merton Jump-Diffusion.",
                    &[
                        "heston",
                        "bates",
                        "rough",
                        "cev",
                        "sabr",
                        "jump",
                        "merton",
                        "stochastic",
                        "vol",
                        "fdm",
                        "mc",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| stochastic_vol_option::run(p)),
                ),
                ToolCatalogEntry::entry::<PriceBasketOptionParams, PriceBasketOptionOutput>(
                    "price_basket_option",
                    "equity",
                    "Price multi-asset basket/spread/rainbow options (Stulz, Deng-Li-Zhou, Choi, FDM, Monte Carlo).",
                    &[
                        "basket",
                        "spread",
                        "rainbow",
                        "stulz",
                        "choi",
                        "deng",
                        "multi-asset",
                        "american",
                        "mc",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| basket_option::run(p)),
                ),
                ToolCatalogEntry::entry::<PriceAdvancedBarrierParams, ExoticResultOutput>(
                    "price_advanced_barrier_option",
                    "equity",
                    "Price double, soft, partial-time, two-asset outside, and American binary barrier options.",
                    &[
                        "double",
                        "barrier",
                        "soft",
                        "partial",
                        "two-asset",
                        "binary",
                        "kiko",
                        "koki",
                        "exotic",
                    ],
                    |args, cache| {
                        dispatch_typed(args, cache, |p, _| {
                            advanced_exotics::run_advanced_barrier(p)
                        })
                    },
                ),
                ToolCatalogEntry::entry::<PriceMultiExoticParams, ExoticResultOutput>(
                    "price_multi_exotic_option",
                    "equity",
                    "Price Quanto, Cliquet, Forward-Start, Chooser, Compound, Margrabe, Correlation, and Extensible options.",
                    &[
                        "quanto",
                        "cliquet",
                        "forward",
                        "chooser",
                        "compound",
                        "margrabe",
                        "exchange",
                        "correlation",
                        "extensible",
                    ],
                    |args, cache| {
                        dispatch_typed(args, cache, |p, _| advanced_exotics::run_multi_exotic(p))
                    },
                ),
                ToolCatalogEntry::entry::<PriceSwaptionParams, PriceSwaptionOutput>(
                    "price_swaption",
                    "rates",
                    "Price European or Bermudan swaptions using Black, Bachelier, or Hull-White tree/FDM engines.",
                    &[
                        "swaption",
                        "bermudan",
                        "european",
                        "black",
                        "bachelier",
                        "hull-white",
                        "tree",
                        "fdm",
                        "rates",
                    ],
                    |args, cache| dispatch_typed(args, cache, rates_options::run_swaption),
                ),
                ToolCatalogEntry::entry::<PriceCapFloorParams, PriceCapFloorOutput>(
                    "price_capfloor",
                    "rates",
                    "Price interest-rate Caps, Floors, and Collars with Black/Bachelier and optional implied vol solver.",
                    &[
                        "cap",
                        "floor",
                        "collar",
                        "caplet",
                        "floorlet",
                        "black",
                        "bachelier",
                        "implied_vol",
                        "rates",
                    ],
                    |args, cache| dispatch_typed(args, cache, rates_options::run_capfloor),
                ),
                ToolCatalogEntry::entry::<SimulatePathsParams, SimulatePathsOutput>(
                    "simulate_paths",
                    "equity",
                    "Simulate up to 10,000 Monte Carlo price paths (Black-Scholes or Heston): percentile bands and sample paths for charting, plus CSV/binary links to every path.",
                    &[
                        "monte_carlo", "simulation", "paths", "plot", "chart", "fan", "bands",
                        "percentile", "gbm", "black-scholes", "heston", "fx", "download", "csv",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| simulate_paths::run(p)),
                ),
                ToolCatalogEntry::entry::<ComputePortfolioXvaParams, ComputePortfolioXvaOutput>(
                    "compute_portfolio_xva",
                    "xva",
                    "Compute portfolio & standalone EPE, ENE, PFE, Basel EE/EEPE, and CVA/DVA across IR, FX, and path-dependent equity/Bermudan trades under CrossAssetModel Monte Carlo.",
                    &[
                        "xva",
                        "cva",
                        "dva",
                        "epe",
                        "ene",
                        "pfe",
                        "exposure",
                        "portfolio",
                        "counterparty",
                        "netting",
                        "path_dependent",
                        "barrier",
                        "asian",
                        "lookback",
                        "bermudan",
                        "swap",
                        "cross_asset",
                    ],
                    |args, cache| dispatch_typed(args, cache, xva_portfolio::run),
                ),
                ToolCatalogEntry::entry::<ComputeHistoricalVarParams, ComputeHistoricalVarOutput>(
                    "compute_historical_var",
                    "market_risk",
                    "Compute Historical Simulation VaR and Expected Shortfall across MPOR windows with Clean/Dirty P&L, risk-class breakdown, and factor attribution.",
                    &[
                        "var",
                        "historical_var",
                        "histsim",
                        "expected_shortfall",
                        "es",
                        "cvar",
                        "market_risk",
                        "pnl",
                        "mpor",
                        "clean_pnl",
                        "dirty_pnl",
                        "risk_factor",
                        "attribution",
                        "portfolio",
                        "tail_risk",
                    ],
                    |args, cache| dispatch_typed(args, cache, |p, _| historical_var::run(p)),
                ),
            ],
        }
    }

    /// Searches catalog tools by optional query tokens and category filter.
    pub fn search(&self, params: &SearchToolsParams) -> SearchToolsOutput {
        let categories: Vec<String> = self
            .entries
            .iter()
            .map(|e| e.category.to_string())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let category_filter = params
            .category
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let tokens: Vec<String> = params
            .query
            .as_deref()
            .unwrap_or("")
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '-')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase)
            .collect();

        let limit = params.limit.unwrap_or(10).clamp(1, 50);

        let mut scored: Vec<(usize, &ToolCatalogEntry)> = self
            .entries
            .iter()
            .filter(|entry| {
                category_filter
                    .as_ref()
                    .is_none_or(|cat| entry.category.eq_ignore_ascii_case(cat))
            })
            .filter_map(|entry| {
                if tokens.is_empty() {
                    return Some((1, entry));
                }
                let score = score_entry(entry, &tokens);
                (score > 0).then_some((score, entry))
            })
            .collect();

        scored.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.name.cmp(b.1.name)));

        let matches = scored
            .into_iter()
            .take(limit)
            .map(|(_, e)| ToolSummary {
                name: e.name.to_string(),
                category: e.category.to_string(),
                summary: e.summary.to_string(),
            })
            .collect();

        SearchToolsOutput {
            total_catalog_tools: self.entries.len(),
            categories,
            matches,
        }
    }

    /// Looks up full JSON schemas and metadata for `name`.
    pub fn describe(&self, name: &str) -> Result<DescribeToolOutput, String> {
        let entry = self.find_entry(name)?;
        Ok(DescribeToolOutput {
            name: entry.name.to_string(),
            category: entry.category.to_string(),
            summary: entry.summary.to_string(),
            input_schema: entry.input_schema(),
            output_schema: entry.output_schema(),
        })
    }

    /// Dispatches `arguments` to the registered catalog tool `name`.
    pub fn execute(
        &self,
        name: &str,
        arguments: Map<String, Value>,
        cache: &CurveCache,
    ) -> Result<ExecuteToolOutput, String> {
        let entry = self.find_entry(name)?;
        let result = entry.execute(Value::Object(arguments), cache)?;
        Ok(ExecuteToolOutput {
            tool: entry.name.to_string(),
            result,
        })
    }

    fn find_entry(&self, name: &str) -> Result<&ToolCatalogEntry, String> {
        let trimmed = name.trim();
        self.entries
            .iter()
            .find(|e| e.name == trimmed)
            .ok_or_else(|| {
                let available: Vec<&str> = self.entries.iter().map(|e| e.name).collect();
                format!(
                    "Unknown catalog tool '{trimmed}'. Available tools: {}",
                    available.join(", ")
                )
            })
    }
}

fn score_entry(entry: &ToolCatalogEntry, tokens: &[String]) -> usize {
    let name = entry.name.to_ascii_lowercase();
    let category = entry.category.to_ascii_lowercase();
    let summary = entry.summary.to_ascii_lowercase();

    let mut total = 0_usize;
    for tok in tokens {
        if name == *tok {
            total += 10;
        } else if name.contains(tok) {
            total += 5;
        }
        if category == *tok {
            total += 4;
        } else if category.contains(tok) {
            total += 2;
        }
        if entry
            .keywords
            .iter()
            .any(|kw| kw.to_ascii_lowercase().contains(tok))
        {
            total += 4;
        }
        if summary.contains(tok) {
            total += 1;
        }
    }
    total
}
