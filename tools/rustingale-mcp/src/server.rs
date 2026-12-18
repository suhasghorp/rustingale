//! `rmcp` MCP server wiring the Rustingale quantitative finance tools.

use std::env;
use std::sync::Arc;

use rmcp::{
    ErrorData, RoleServer, ServerHandler,
    handler::server::{
        router::tool::ToolRouter,
        wrapper::{Json, Parameters},
    },
    model::{
        CallToolResult, ContentBlock, Implementation, ListResourcesResult, PaginatedRequestParams,
        ReadResourceRequestParams, ReadResourceResponse, ReadResourceResult, ResourceContents,
        ServerCapabilities, ServerConfig,
    },
    service::RequestContext,
    tool, tool_handler, tool_router,
};
use tokio::sync::Semaphore;

use crate::cache::CurveCache;
use crate::registry::{
    DescribeToolOutput, DescribeToolParams, ExecuteToolOutput, ExecuteToolParams,
    SearchToolsOutput, SearchToolsParams, ToolRegistry,
};
use crate::resources::{self, DatedResource};
use crate::tools::{
    bond::{self, PriceBondOutput, PriceBondParams},
    credit_curve::{self, BootstrapCreditCurveOutput, BootstrapCreditCurveParams},
    exotic_option::{self, PriceExoticOptionOutput, PriceExoticOptionParams},
    market_data::{self, GetMarketDataOutput, GetMarketDataParams},
    schedule::{self, GenerateScheduleOutput, GenerateScheduleParams},
    swap::{self, PriceSwapOutput, PriceSwapParams},
    vanilla_option::{
        self, CalculateImpliedVolOutput, CalculateImpliedVolParams, PriceVanillaOptionOutput,
        PriceVanillaOptionParams,
    },
    yield_curve::{self, BootstrapYieldCurveOutput, BootstrapYieldCurveParams},
};

const META_TOOLS: &[&str] = &["search_tools", "describe_tool", "execute_tool"];
const HYBRID_LAZY_ONLY_TOOLS: &[&str] = &[
    "generate_schedule",
    "bootstrap_credit_curve",
    "calculate_implied_vol",
    "price_exotic_option",
];
const ALL_NATIVE_TOOLS: &[&str] = &[
    "generate_schedule",
    "bootstrap_yield_curve",
    "bootstrap_credit_curve",
    "price_vanilla_option",
    "calculate_implied_vol",
    "price_exotic_option",
    "price_bond",
    "price_interest_rate_swap",
];

/// Controls how tools are advertised in `tools/list`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ToolExposureMode {
    /// Expose every native tool directly in `tools/list` (legacy mode).
    All,
    /// Expose 4 core tools and `get_market_data` alongside `search_tools`/`describe_tool`/`execute_tool`.
    Hybrid,
    /// Expose only `get_market_data`, `search_tools`, `describe_tool`, and `execute_tool` to minimize context size (default).
    #[default]
    Lazy,
}

impl ToolExposureMode {
    /// Reads `MCP_TOOL_MODE` (`lazy` | `hybrid` | `all`), defaulting to [`ToolExposureMode::Lazy`].
    pub fn from_env() -> Self {
        match env::var("MCP_TOOL_MODE")
            .ok()
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("all") => Self::All,
            Some("hybrid") => Self::Hybrid,
            _ => Self::Lazy,
        }
    }

    /// Canonical lowercase label for logs and diagnostics.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::All => "all",
            Self::Hybrid => "hybrid",
            Self::Lazy => "lazy",
        }
    }
}

/// MCP server exposing pure-Rust QuantLib (`rustingale`) quantitative workflows.
#[derive(Clone)]
pub struct RustingaleMcpServer {
    tool_router: ToolRouter<Self>,
    cache: Arc<CurveCache>,
    compute_semaphore: Arc<Semaphore>,
    registry: Arc<ToolRegistry>,
    tool_mode: ToolExposureMode,
}

impl RustingaleMcpServer {
    /// Creates a new server instance in [`ToolExposureMode::Lazy`] sharing `cache` and `compute_semaphore`.
    pub fn new(cache: Arc<CurveCache>, compute_semaphore: Arc<Semaphore>) -> Self {
        Self::with_mode(cache, compute_semaphore, ToolExposureMode::Lazy)
    }

    /// Creates a new server instance with an explicit [`ToolExposureMode`].
    pub fn with_mode(
        cache: Arc<CurveCache>,
        compute_semaphore: Arc<Semaphore>,
        tool_mode: ToolExposureMode,
    ) -> Self {
        let mut tool_router = Self::tool_router();
        let routes_to_remove: &[&str] = match tool_mode {
            ToolExposureMode::All => META_TOOLS,
            ToolExposureMode::Hybrid => HYBRID_LAZY_ONLY_TOOLS,
            ToolExposureMode::Lazy => ALL_NATIVE_TOOLS,
        };
        for name in routes_to_remove {
            tool_router.remove_route(name);
        }

        Self {
            tool_router,
            cache,
            compute_semaphore,
            registry: Arc::new(ToolRegistry::default_catalog()),
            tool_mode,
        }
    }

    async fn run_compute<T, F>(&self, work: F) -> Result<Json<T>, CallToolResult>
    where
        T: Send + 'static,
        F: FnOnce(&CurveCache) -> Result<T, String> + Send + 'static,
    {
        self.run_blocking(work).await.map(Json).map_err(tool_error)
    }

    /// Runs `work` on a blocking thread once a compute permit is free.
    async fn run_blocking<T, F>(&self, work: F) -> Result<T, String>
    where
        T: Send + 'static,
        F: FnOnce(&CurveCache) -> Result<T, String> + Send + 'static,
    {
        let _permit = self
            .compute_semaphore
            .acquire()
            .await
            .map_err(|_| "Server compute semaphore closed".to_string())?;
        let cache = Arc::clone(&self.cache);
        tokio::task::spawn_blocking(move || work(&cache))
            .await
            .map_err(|e| format!("Compute task panicked or cancelled: {e}"))?
    }
}

fn tool_error(message: String) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message)])
}

#[tool_router]
impl RustingaleMcpServer {
    /// Returns simulated market data for today or a recent business day.
    #[tool(
        name = "get_market_data",
        description = "Returns simulated market data for the latest business day, or any date in the last two years: SOFR, Treasury and EUR curves, FX, equity/swaption/cap vol surfaces, IG/HY CDS spreads, and an equity basket. Also provides a one-year history for compute_historical_var. Objects in `data` named after a tool are arguments for that tool. Values are realistic but do not match the actual market."
    )]
    async fn get_market_data(
        &self,
        Parameters(params): Parameters<GetMarketDataParams>,
    ) -> Result<Json<GetMarketDataOutput>, CallToolResult> {
        self.run_compute(move |_| market_data::run(&params)).await
    }

    /// Computes business-day adjusted cashflow dates and accrual year fractions.
    #[tool(
        name = "generate_schedule",
        description = "Computes exact business-day adjusted cashflow dates and accrual year fractions for a bond, swap, or fixed-income schedule."
    )]
    async fn generate_schedule(
        &self,
        Parameters(params): Parameters<GenerateScheduleParams>,
    ) -> Result<Json<GenerateScheduleOutput>, CallToolResult> {
        self.run_compute(move |_| schedule::run(&params)).await
    }

    /// Bootstraps a zero/discount yield curve from deposits, OIS, and swap instruments.
    #[tool(
        name = "bootstrap_yield_curve",
        description = "Bootstraps a yield term structure from deposits, OIS, and interest rate swaps. Returns a reusable UUID curve_id and evaluated discount factors, zero rates, and instantaneous forward rates."
    )]
    async fn bootstrap_yield_curve(
        &self,
        Parameters(params): Parameters<BootstrapYieldCurveParams>,
    ) -> Result<Json<BootstrapYieldCurveOutput>, CallToolResult> {
        self.run_compute(move |cache| yield_curve::run(&params, cache))
            .await
    }

    /// Bootstraps a survival/hazard-rate credit curve from par CDS spread quotes.
    #[tool(
        name = "bootstrap_credit_curve",
        description = "Bootstraps a credit default / survival probability curve from par CDS spreads (in bps) and a discount curve. Returns a credit_curve_id and survival/default probabilities and hazard rates."
    )]
    async fn bootstrap_credit_curve(
        &self,
        Parameters(params): Parameters<BootstrapCreditCurveParams>,
    ) -> Result<Json<BootstrapCreditCurveOutput>, CallToolResult> {
        self.run_compute(move |cache| credit_curve::run(&params, cache))
            .await
    }

    /// Prices a European or American vanilla call/put option and computes Greeks.
    #[tool(
        name = "price_vanilla_option",
        description = "Prices a European (Black-Scholes analytic) or American (QD+ fixed-point) vanilla call/put option and returns NPV and Greeks."
    )]
    async fn price_vanilla_option(
        &self,
        Parameters(params): Parameters<PriceVanillaOptionParams>,
    ) -> Result<Json<PriceVanillaOptionOutput>, CallToolResult> {
        self.run_compute(move |_| vanilla_option::run_price(&params))
            .await
    }

    /// Solves for Black-Scholes implied volatility given an option market price.
    #[tool(
        name = "calculate_implied_vol",
        description = "Solves for Black-Scholes implied volatility (as decimal) for a European or American vanilla option from its observed market price."
    )]
    async fn calculate_implied_vol(
        &self,
        Parameters(params): Parameters<CalculateImpliedVolParams>,
    ) -> Result<Json<CalculateImpliedVolOutput>, CallToolResult> {
        self.run_compute(move |_| vanilla_option::run_implied_vol(&params))
            .await
    }

    /// Prices Barrier, discrete Asian, or continuous Lookback exotic options.
    #[tool(
        name = "price_exotic_option",
        description = "Prices Barrier, discrete-averaging Asian, or continuous Lookback options using Analytic, FiniteDifference, or MonteCarlo engines (capped at 50,000 MC paths and 500 grid steps)."
    )]
    async fn price_exotic_option(
        &self,
        Parameters(params): Parameters<PriceExoticOptionParams>,
    ) -> Result<Json<PriceExoticOptionOutput>, CallToolResult> {
        self.run_compute(move |_| exotic_option::run(&params)).await
    }

    /// Values fixed-rate, floating-rate, or zero-coupon bonds with yield and risk metrics.
    #[tool(
        name = "price_bond",
        description = "Values fixed-rate, floating-rate, or zero-coupon bonds on a cached or inline yield curve, returning clean/dirty price, accrued interest, YTM, modified duration, convexity, and DV01."
    )]
    async fn price_bond(
        &self,
        Parameters(params): Parameters<PriceBondParams>,
    ) -> Result<Json<PriceBondOutput>, CallToolResult> {
        self.run_compute(move |cache| bond::run(&params, cache))
            .await
    }

    /// Values a vanilla fixed-vs-floating interest rate swap.
    #[tool(
        name = "price_interest_rate_swap",
        description = "Values a vanilla fixed-vs-floating interest rate swap on discount and projection yield curves, returning NPV, fair fixed rate, fair spread, and leg BPS/NPVs."
    )]
    async fn price_interest_rate_swap(
        &self,
        Parameters(params): Parameters<PriceSwapParams>,
    ) -> Result<Json<PriceSwapOutput>, CallToolResult> {
        self.run_compute(move |cache| swap::run(&params, cache))
            .await
    }

    /// Searches the internal Rustingale tool catalog by keyword or domain category.
    #[tool(
        name = "search_tools",
        description = "Searches the Rustingale quantitative finance tool catalog by keyword or category (curves, credit, equity, fixed_income, rates, schedules) and returns matching tool names."
    )]
    async fn search_tools(
        &self,
        Parameters(params): Parameters<SearchToolsParams>,
    ) -> Result<Json<SearchToolsOutput>, CallToolResult> {
        Ok(Json(self.registry.search(&params)))
    }

    /// Returns the JSON input and output schemas for a catalog tool.
    #[tool(
        name = "describe_tool",
        description = "Returns the JSON input_schema, output_schema, and metadata for a catalog tool discovered via search_tools."
    )]
    async fn describe_tool(
        &self,
        Parameters(params): Parameters<DescribeToolParams>,
    ) -> Result<Json<DescribeToolOutput>, CallToolResult> {
        self.registry
            .describe(&params.name)
            .map(Json)
            .map_err(tool_error)
    }

    /// Executes any catalog tool by name using JSON arguments matching `describe_tool`.
    #[tool(
        name = "execute_tool",
        description = "Executes any catalog tool discovered via search_tools and described via describe_tool, sharing the curve cache and concurrency guardrails."
    )]
    async fn execute_tool(
        &self,
        Parameters(params): Parameters<ExecuteToolParams>,
    ) -> Result<Json<ExecuteToolOutput>, CallToolResult> {
        let registry = Arc::clone(&self.registry);
        self.run_compute(move |cache| registry.execute(&params.name, params.arguments, cache))
            .await
    }
}

#[expect(
    clippy::unused_async_trait_impl,
    reason = "generated by rmcp #[tool_handler] macro"
)]
#[tool_handler(router = self.tool_router)]
impl ServerHandler for RustingaleMcpServer {
    fn get_info(&self) -> ServerConfig {
        let base_instructions = "Pure-Rust QuantLib (Rustingale) quantitative finance MCP server. \
            Pass interest rates, yields, and volatilities as decimals (e.g. 0.045 for 4.5%) \
            and CDS spreads in basis points (e.g. 150.0 for 150 bps). \
            Curves bootstrapped via bootstrap_yield_curve return a UUID curve_id usable in \
            subsequent calls, or you may pass an inline flat/bootstrapped curve. \
            Call get_market_data for today's or a past day's market; it is simulated, so say so when reporting results.";

        let instructions = match self.tool_mode {
            ToolExposureMode::All => format!(
                "{base_instructions} Simulated market datasets (SOFR/Treasury curves, SPX option chain/vol surface, \
                 swaption cube, cap/floor surface, IG/HY credit spreads, equity basket) are available via \
                 resources/list and resources/read (`rustingale://market-data/...`)."
            ),
            ToolExposureMode::Hybrid => format!(
                "{base_instructions} Specialized tools beyond the core 4 are loaded lazily: \
                 call search_tools -> describe_tool -> execute_tool to discover and run them. \
                 Simulated market datasets are available via resources/list and resources/read (`rustingale://market-data/...`)."
            ),
            ToolExposureMode::Lazy => format!(
                "{base_instructions} All domain tools are loaded lazily to keep context minimal: \
                 call search_tools -> describe_tool -> execute_tool to discover and run any tool. \
                 Simulated market datasets are available via resources/list and resources/read (`rustingale://market-data/...`)."
            ),
        };

        ServerConfig::new(
            ServerCapabilities::builder()
                .enable_tools()
                .enable_resources()
                .build(),
        )
        .with_server_info(Implementation::new(
            "rustingale-mcp",
            env!("CARGO_PKG_VERSION"),
        ))
        .with_instructions(instructions)
    }

    async fn list_resources(
        &self,
        _request: Option<PaginatedRequestParams>,
        _context: RequestContext<RoleServer>,
    ) -> Result<ListResourcesResult, ErrorData> {
        Ok(ListResourcesResult::with_all_items(
            resources::list_resources(),
        ))
    }

    async fn read_resource(
        &self,
        request: ReadResourceRequestParams,
        _context: RequestContext<RoleServer>,
    ) -> Result<ReadResourceResponse, ErrorData> {
        let json = if let Some(embedded) = resources::read_resource(&request.uri) {
            embedded.to_owned()
        } else {
            let resource = DatedResource::parse(&request.uri)
                .ok_or_else(|| ErrorData::resource_not_found(request.uri.clone(), None))?;
            self.run_blocking(move |_| resource.read())
                .await
                .map_err(|message| ErrorData::resource_not_found(message, None))?
        };
        Ok(ReadResourceResult::new(vec![
            ResourceContents::text(json, request.uri).with_mime_type("application/json"),
        ])
        .into())
    }
}
