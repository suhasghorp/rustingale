//! `rmcp` MCP server wiring all 8 Rustingale quantitative finance tools.

use std::sync::Arc;

use rmcp::{
    ServerHandler,
    handler::server::{
        router::tool::ToolRouter,
        wrapper::{Json, Parameters},
    },
    model::{CallToolResult, ContentBlock, Implementation, ServerCapabilities, ServerConfig},
    tool, tool_handler, tool_router,
};
use tokio::sync::Semaphore;

use crate::cache::CurveCache;
use crate::tools::{
    bond::{self, PriceBondOutput, PriceBondParams},
    credit_curve::{self, BootstrapCreditCurveOutput, BootstrapCreditCurveParams},
    exotic_option::{self, PriceExoticOptionOutput, PriceExoticOptionParams},
    schedule::{self, GenerateScheduleOutput, GenerateScheduleParams},
    swap::{self, PriceSwapOutput, PriceSwapParams},
    vanilla_option::{
        self, CalculateImpliedVolOutput, CalculateImpliedVolParams, PriceVanillaOptionOutput,
        PriceVanillaOptionParams,
    },
    yield_curve::{self, BootstrapYieldCurveOutput, BootstrapYieldCurveParams},
};

/// MCP server exposing pure-Rust QuantLib (`rustingale`) quantitative workflows.
#[derive(Clone)]
pub struct RustingaleMcpServer {
    tool_router: ToolRouter<Self>,
    cache: Arc<CurveCache>,
    compute_semaphore: Arc<Semaphore>,
}

impl RustingaleMcpServer {
    /// Creates a new server instance sharing `cache` and `compute_semaphore`.
    pub fn new(cache: Arc<CurveCache>, compute_semaphore: Arc<Semaphore>) -> Self {
        Self {
            tool_router: Self::tool_router(),
            cache,
            compute_semaphore,
        }
    }

    async fn run_compute<T, F>(&self, work: F) -> Result<Json<T>, CallToolResult>
    where
        T: Send + 'static,
        F: FnOnce(&CurveCache) -> Result<T, String> + Send + 'static,
    {
        let _permit = self
            .compute_semaphore
            .acquire()
            .await
            .map_err(|_| tool_error("Server compute semaphore closed".into()))?;
        let cache = Arc::clone(&self.cache);
        let result = tokio::task::spawn_blocking(move || work(&cache))
            .await
            .map_err(|e| tool_error(format!("Compute task panicked or cancelled: {e}")))?;

        match result {
            Ok(val) => Ok(Json(val)),
            Err(msg) => Err(tool_error(msg)),
        }
    }
}

fn tool_error(message: String) -> CallToolResult {
    CallToolResult::error(vec![ContentBlock::text(message)])
}

#[tool_router]
impl RustingaleMcpServer {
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
        self.run_compute(move |_| exotic_option::run(&params))
            .await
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
}

#[expect(
    clippy::unused_async_trait_impl,
    reason = "generated by rmcp #[tool_handler] macro"
)]
#[tool_handler(router = self.tool_router)]
impl ServerHandler for RustingaleMcpServer {
    fn get_info(&self) -> ServerConfig {
        ServerConfig::new(ServerCapabilities::builder().enable_tools().build())
            .with_server_info(Implementation::new(
                "rustingale-mcp",
                env!("CARGO_PKG_VERSION"),
            ))
            .with_instructions(
                "Pure-Rust QuantLib (Rustingale) quantitative finance MCP server. \
                 Pass interest rates, yields, and volatilities as decimals (e.g. 0.045 for 4.5%) \
                 and CDS spreads in basis points (e.g. 150.0 for 150 bps). \
                 Curves bootstrapped via bootstrap_yield_curve return a UUID curve_id usable in \
                 subsequent calls, or you may pass an inline flat/bootstrapped curve.",
            )
    }
}
