# Pure-Rust QuantLib MCP Server: Architecture, Schema Enforcement, Azure Deployment, Rate Limiting & API Key Distribution Plan

## 1. Executive Summary & Architectural Advantage
Because QuantLib has been completely ported to pure Rust (with zero C++ FFI or `libQuantLib.so` shared library dependencies), the deployment and runtime architecture becomes dramatically simpler, safer, and cheaper:

* **Memory Safety & Concurrency:** Native Rust ownership eliminates C++ global singleton bottlenecks (such as `Settings::instance().evaluationDate()`), allowing safe, lock-free or `DashMap`-backed concurrent curve caching across async Tokio tasks.
* **Ultra-Slim Container Footprint:** A statically linked Rust binary (built with `musl` or `debian:bookworm-slim`) compiles down to ~15–30 MB with sub-50ms cold starts and ~20 MB idle RAM usage.
* **Zero-Cost MSDN Hosting:** Running on **Azure Container Apps** (with scale-to-zero) behind **Azure API Management (Consumption Tier)** fits comfortably inside the Azure Always Free grant and monthly MSDN/Visual Studio credits ($50–$150/month).

---

## 2. Core MCP Tool Surface Design
Design MCP tools around high-level quantitative workflows rather than 1-to-1 class wrappers. Use server-side session caching (`curve_id` / `surface_id`) so large term structures are not passed back and forth in the LLM's context window.

| Tool Name | Primary Purpose | Key Inputs | Key Outputs |
| :--- | :--- | :--- | :--- |
| `bootstrap_yield_curve` | Builds a zero/discount curve from market instruments. | `evaluation_date`, `currency`, `day_count`, `interpolation`, `instruments[]`, `output_tenors[]` | `curve_id`, `curve_points[]` (`discount_factor`, `zero_rate`, `forward_rate`) |
| `bootstrap_credit_curve` | Builds a survival/hazard rate curve from CDS spreads. | `evaluation_date`, `discount_curve_id`, `recovery_rate`, `cds_quotes[]` | `credit_curve_id`, `curve_points[]` (`survival_prob`, `default_prob`, `hazard_rate`) |
| `price_vanilla_option` | Prices European/American equity or FX options. | `spot`, `strike`, `expiry_date`, `rate`, `dividend_yield`, `vol`, `option_type`, `exercise` | `npv`, `delta`, `gamma`, `vega`, `theta`, `rho` |
| `price_exotic_option` | Prices Barrier, Asian, or Lookback options via MC/FDM. | Contract specs, barrier/averaging rules, `engine` (`MonteCarlo` / `FiniteDifference`) | `npv`, `standard_error` (for MC), sensitivities |
| `calculate_implied_vol` | Solves for Black-Scholes or Heston implied volatility. | `market_price`, contract specs, `model` | `implied_vol_decimal` |
| `price_bond` | Values fixed, floating, or zero-coupon bonds. | `settlement_date`, `maturity_date`, `coupon_rate`, `frequency`, `discount_curve_id` | `clean_price`, `dirty_price`, `ytm`, `modified_duration`, `convexity`, `dv01` |
| `price_interest_rate_swap` | Values vanilla fixed-vs-floating IRS contracts. | `notional`, `fixed_rate`, `schedule`, `discount_curve_id`, `projection_curve_id` | `npv`, `fair_rate`, `fixed_leg_bpv`, `floating_leg_bpv` |
| `generate_schedule` | Computes exact business-day adjusted cashflow dates. | `effective_date`, `termination_date`, `tenor`, `calendar`, `convention` | `dates[]`, `year_fractions[]` |

---

## 3. Strict JSON Schema Contract Enforcement (`rmcp` + `serde` + `schemars`)
In Rust with the `rmcp` crate, inbound JSON contracts are enforced at two layers:
1. **Protocol Boundary (`serde` + `schemars`):** `rmcp` generates the `tools/list` JSON Schema from `#[derive(JsonSchema)]` and automatically rejects invalid payloads before your handler runs.
2. **Domain Validation (`CallToolResult::error`):** Business-logic errors (such as unsorted instrument maturities or negative forward rates) are returned as `Ok(CallToolResult::error(...))` rather than raw JSON-RPC protocol errors so the LLM reads the feedback and self-corrects.

### Example Rust Implementation (`src/tools/yield_curve.rs`)

```rust
use chrono::NaiveDate;
use rmcp::{
    handler::server::wrapper::Parameters,
    model::{CallToolResult, ContentBlock},
    schemars::{self, JsonSchema},
    tool, tool_router, ErrorData as McpError,
};
use serde::{Deserialize, Serialize};

// 1. Strict Enums compile to JSON Schema "enum" arrays
#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
pub enum DayCount {
    Actual360,
    Actual365Fixed,
    Thirty360,
    ActualActualISDA,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
pub enum Interpolation {
    LogLinearDiscount,
    LinearZero,
    CubicSplineZero,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
pub enum Currency {
    USD,
    EUR,
    GBP,
    JPY,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
pub enum Frequency {
    Annual,
    Semiannual,
    Quarterly,
    Monthly,
}

// 2. Discriminated Union compiles to JSON Schema "oneOf"
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case", deny_unknown_fields)]
pub enum CurveInstrument {
    Deposit {
        #[schemars(
            regex(pattern = r"^\d+[DWMY]$"),
            description = "Deposit tenor (e.g., '1D', '1M', '3M')"
        )]
        tenor: String,
        #[schemars(
            range(min = -0.10, max = 1.0),
            description = "Interest rate as decimal (e.g., 0.045 for 4.5%, NOT 4.5)"
        )]
        rate_decimal: f64,
    },
    Ois {
        #[schemars(
            regex(pattern = r"^\d+[MY]$"),
            description = "OIS tenor (e.g., '6M', '1Y', '2Y')"
        )]
        tenor: String,
        #[schemars(
            range(min = -0.10, max = 1.0),
            description = "OIS fixed rate as decimal"
        )]
        rate_decimal: f64,
    },
    Swap {
        #[schemars(
            regex(pattern = r"^\d+Y$"),
            description = "Swap tenor in years (e.g., '2Y', '5Y', '10Y')"
        )]
        tenor: String,
        #[schemars(
            range(min = -0.10, max = 1.0),
            description = "Swap par rate as decimal"
        )]
        rate_decimal: f64,
        #[serde(default)]
        fixed_frequency: Option<Frequency>,
        #[serde(default)]
        fixed_day_count: Option<DayCount>,
    },
}

// 3. Root Input Payload with strict unknown-field rejection
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct BootstrapYieldCurveParams {
    /// Valuation date in ISO-8601 format (YYYY-MM-DD)
    pub evaluation_date: NaiveDate,

    pub currency: Currency,

    #[serde(default = "default_day_count")]
    pub day_count: DayCount,

    #[serde(default = "default_interpolation")]
    pub interpolation: Interpolation,

    #[schemars(length(min = 1, max = 50))]
    pub instruments: Vec<CurveInstrument>,

    #[serde(default = "default_output_tenors")]
    #[schemars(description = "Tenors at which to evaluate zero rates and discount factors")]
    pub output_tenors: Vec<String>,
}

fn default_day_count() -> DayCount {
    DayCount::Actual360
}

fn default_interpolation() -> Interpolation {
    Interpolation::LogLinearDiscount
}

fn default_output_tenors() -> Vec<String> {
    vec!["3M".into(), "6M".into(), "1Y".into(), "2Y".into(), "5Y".into(), "10Y".into()]
}

// 4. Structured Output Payload
#[derive(Debug, Serialize)]
pub struct CurvePoint {
    pub tenor: String,
    pub date: NaiveDate,
    pub discount_factor: f64,
    pub zero_rate_decimal: f64,
    pub instantaneous_forward_decimal: f64,
}

#[derive(Debug, Serialize)]
pub struct BootstrapYieldCurveOutput {
    pub curve_id: String,
    pub evaluation_date: NaiveDate,
    pub curve_points: Vec<CurvePoint>,
}

// 5. MCP Tool Handler
#[derive(Clone)]
pub struct QuantLibMcpServer {
    // Thread-safe curve store using pure Rust types (e.g., Arc<DashMap<String, YieldTermStructure>>)
}

#[tool_router(server_handler)]
impl QuantLibMcpServer {
    #[tool(
        name = "bootstrap_yield_curve",
        description = "Bootstraps a zero-coupon and discount curve from money market deposits, OIS, and interest rate swaps. Returns a reusable curve_id and evaluated curve points."
    )]
    async fn bootstrap_yield_curve(
        &self,
        Parameters(params): Parameters<BootstrapYieldCurveParams>,
    ) -> Result<CallToolResult, McpError> {
        // Domain-level validation (fed back to LLM on failure)
        if let Err(validation_err) = validate_instruments(&params) {
            return Ok(CallToolResult::error(vec![ContentBlock::text(validation_err)]));
        }

        // Invoke pure-Rust QuantLib bootstrapping engine here...
        // Store curve in DashMap under `curve_id`
        let output = BootstrapYieldCurveOutput {
            curve_id: format!("yc_{}_{}", format!("{:?}", params.currency).to_lowercase(), params.evaluation_date),
            evaluation_date: params.evaluation_date,
            curve_points: vec![], // Populate from pure-Rust QuantLib curve
        };

        let json_text = serde_json::to_string_pretty(&output)
            .map_err(|e| McpError::internal_error(e.to_string(), None))?;

        Ok(CallToolResult::success(vec![ContentBlock::text(json_text)]))
    }
}

fn validate_instruments(params: &BootstrapYieldCurveParams) -> Result<(), String> {
    if params.instruments.is_empty() {
        return Err("instruments array cannot be empty.".into());
    }
    for t in &params.output_tenors {
        if !t.ends_with(['D', 'W', 'M', 'Y']) {
            return Err(format!("Invalid output tenor '{}'. Expected format like '6M' or '5Y'.", t));
        }
    }
    Ok(())
}
```

### Key Schema Best Practices
* **`#[serde(deny_unknown_fields)]`:** Forces `schemars` to emit `"additionalProperties": false`. Without this, LLMs frequently hallucinate extra fields that silently pass deserialization.
* **Native `chrono::NaiveDate`:** With `schemars`'s `chrono` feature enabled, `NaiveDate` automatically generates `"type": "string", "format": "date"` in the JSON Schema.
* **Unit-Explicit Field Names:** Naming fields `rate_decimal` and `spread_bps` alongside `#[schemars(range(...))]` prevents the LLM from passing `4.5` instead of `0.045`.

---

## 4. Azure Cloud Hosting Plan (MSDN Subscription)

### Architecture Topology
```text
[MCP Client (Claude / Cursor / Custom Agent)]
       │  HTTPS + Ocp-Apim-Subscription-Key
       ▼
[Azure API Management (Consumption Tier)]  ──► Enforces Rate Limits & Monthly Quotas
       │  Internal/Ingress HTTPS
       ▼
[Azure Container Apps (Consumption Plan)]  ──► Scales 0 to N replicas (Pure-Rust Binary)
       │  (Optional if scaling > 1 replica)
       ▼
[Azure Cache for Redis / Upstash]          ──► Shared Curve State (Optional)
```

### Component Breakdown & Cost Estimate (MSDN Credits)

| Azure Resource | Tier / SKU | Purpose | Monthly Cost (MSDN) |
| :--- | :--- | :--- | :--- |
| **Azure Container Apps** | Consumption (0.25 vCPU, 0.5 GiB RAM, `minReplicas: 0`) | Runs the pure-Rust `rmcp` HTTP/SSE container. Scales to zero when idle. | **$0.00** (Covered by Always Free grant: 180k vCPU-sec + 2M requests/mo) |
| **Azure API Management (APIM)** | **Consumption Tier** (Serverless) | Terminates TLS, validates API keys, enforces rate limits & quotas. | **$0.00** (First 1M calls/mo free; ~$3.50/M thereafter) |
| **Container Registry** | GitHub Container Registry (`ghcr.io`) *or* Azure ACR Basic | Stores the compiled Docker image. | **$0.00** (GHCR) or **~$5.00** (ACR Basic) |
| **Azure Monitor / Log Analytics** | Basic Ingestion (5 GB/mo free) | Captures container stdout logs and APIM request metrics. | **$0.00** (Within 5 GB/mo free tier) |

### Multi-Stage Pure-Rust `Dockerfile`
Because there are no C++ dependencies, you can compile a static binary using `rust:1.85-slim` and copy it into a distroless or minimal Debian image (~25 MB final image size):

```dockerfile
# Stage 1: Build static pure-Rust binary
FROM rust:1.85-slim-bookworm AS builder
WORKDIR /app

# Cache dependencies first
COPY Cargo.toml Cargo.lock ./
RUN mkdir src && echo "fn main() {}" > src/main.rs
RUN cargo build --release && rm -rf src

# Build actual application
COPY src ./src
RUN touch src/main.rs && cargo build --release --locked

# Stage 2: Minimal runtime image
FROM gcr.io/distroless/cc-debian12:nonroot
WORKDIR /app
COPY --from=builder /app/target/release/quantlib-mcp-server /app/quantlib-mcp-server

EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/app/quantlib-mcp-server"]
```

### Azure CLI Provisioning Script
Run these commands to deploy the entire stack under your MSDN subscription:

```bash
# 1. Variables
RG="rg-quantlib-mcp"
LOC="eastus"
ENV_NAME="cae-quantlib-mcp"
APP_NAME="ca-quantlib-mcp"
APIM_NAME="apim-quantlib-mcp"
IMAGE="ghcr.io/<your-github-username>/quantlib-mcp-server:latest"

# 2. Create Resource Group
az group create --name $RG --location $LOC

# 3. Create Container Apps Environment & Deploy Container (Scale-to-Zero)
az containerapp env create   --name $ENV_NAME   --resource-group $RG   --location $LOC

az containerapp create   --name $APP_NAME   --resource-group $RG   --environment $ENV_NAME   --image $IMAGE   --target-port 8080   --ingress external   --min-replicas 0   --max-replicas 3   --cpu 0.25   --memory 0.5Gi

# 4. Create Azure API Management (Consumption Tier - Pay per call)
az apim create   --name $APIM_NAME   --resource-group $RG   --location $LOC   --publisher-email "admin@yourdomain.com"   --publisher-name "QuantLib MCP"   --sku-name Consumption
```

### MSDN Subscription Safeguards
1. **Verify Spending Limit:** Ensure the MSDN **Spending Limit** remains active in the Azure Cost Management portal so resources automatically pause rather than billing a card if traffic spikes unexpectedly.
2. **Set Budget Alerts:** Configure an Azure Budget alert at **50%** and **80%** of your monthly MSDN credit allocation.
3. **Avoid Higher APIM Tiers:** Never deploy APIM *Developer* (~$50/mo) or *Standard* (~$700/mo); always specify `--sku-name Consumption`.

---

## 5. Multi-Layer Rate Limiting & Quota Strategy

To protect your MSDN credits from runaway AI agent loops and enforce free-tier limits per user, combine **Edge Quota Enforcement (Azure APIM)** with **In-Process Burst Protection (Rust `tower_governor`)**.

### Layer 1: Edge Quotas & API Keys via Azure API Management
1. In Azure APIM, create a **Product** named `Free Tier` with `Requires subscription = true` and `Auto-approve = true` (or manual approval).
2. Attach the following inbound XML policy to the `Free Tier` product:

```xml
<policies>
    <inbound>
        <base />
        <!-- 1. Burst Protection: Max 10 tool calls per minute per API key -->
        <rate-limit-by-key calls="10" renewal-period="60" counter-key="@(context.Subscription.Key)" />

        <!-- 2. Hard Monthly Free Quota: Max 100 tool calls per 30 days per API key -->
        <quota-by-key calls="100" renewal-period="2592000" counter-key="@(context.Subscription.Key)" />

        <!-- 3. Restrict heavy Monte Carlo payloads by body size (max 64 KB) -->
        <choose>
            <when condition="@(context.Request.Body?.As<string>(preserveContent: true)?.Length > 65536)">
                <return-response>
                    <set-status code="413" reason="Payload Too Large" />
                    <set-body>{"error": "Request payload exceeds 64KB limit."}</set-body>
                </return-response>
            </when>
        </choose>
    </inbound>
    <backend>
        <!-- Increase timeout to 60s for heavy Monte Carlo simulations -->
        <forward-request timeout="60" />
    </backend>
    <outbound>
        <base />
        <!-- Expose remaining quota in response headers for client visibility -->
        <set-header name="X-Quota-Remaining" exists-action="override">
            <value>@(context.Response.Headers.GetValueOrDefault("X-RateLimit-Remaining", "unknown"))</value>
        </set-header>
    </outbound>
</policies>
```

3. **Lock Down Container App Ingress:** Restrict Azure Container Apps ingress IP restrictions so **only** your Azure APIM gateway can reach the container directly, preventing users from bypassing rate limits.

### Layer 2: In-Process Rust Rate Limiter (`tower_governor`)
Add a lightweight token-bucket rate limiter inside your Axum router as a fallback defense if someone hits the container directly or if an agent sends rapid-fire concurrent tool calls:

```rust
use axum::Router;
use std::sync::Arc;
use std::time::Duration;
use tower_governor::{
    governor::GovernorConfigBuilder,
    key_extractor::SmartIpKeyExtractor,
    GovernorLayer,
};

pub fn build_router(mcp_service: axum::routing::MethodRouter) -> Router {
    // Refill 1 request every 3 seconds (20 req/min), allowing bursts up to 5
    let governor_conf = Arc::new(
        GovernorConfigBuilder::default()
            .per_second(3)
            .burst_size(5)
            .key_extractor(SmartIpKeyExtractor)
            .finish()
            .expect("Failed to build GovernorConfig"),
    );

    // Periodically clean up expired IP entries to keep memory flat
    let governor_limiter = governor_conf.limiter().clone();
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(60));
        loop {
            interval.tick().await;
            governor_limiter.retain_recent();
        }
    });

    Router::new()
        .route("/mcp", mcp_service)
        .layer(GovernorLayer {
            config: governor_conf,
        })
}
```

### Layer 3: Tool-Level Compute Guardrails
In addition to HTTP request limits, cap computational parameters inside your `schemars` structs so a single free call cannot tie up your CPU:
* **Monte Carlo Paths:** Restrict `num_paths` to `#[schemars(range(min = 100, max = 50_000))]`.
* **Grid Steps (FDM):** Restrict time/spatial grid steps to `max = 500`.
* **Curve Instruments:** Restrict `instruments.len()` to `max = 50`.

---

## 6. How Users Obtain Their API Keys

> **Important Note on Azure APIM Consumption Tier:** The serverless Consumption tier does **not** include Azure’s built-in Developer Portal website. Use one of the following three patterns to distribute free keys to users at $0 cost:

### Option A: Self-Service Signup Page via Azure Static Web Apps (Free & Automated)
Host a lightweight single-page signup form on **Azure Static Web Apps (Free Tier)** backed by an **Azure Function** or a `/register` endpoint on your Rust Container App:

1. **User enters their email** on your static web page (protected by Cloudflare Turnstile or Google reCAPTCHA to prevent bot abuse).
2. **Backend calls the Azure APIM Management REST API** via Managed Identity (using a deterministic hash of the normalized email as the subscription ID so each user gets at most one free key) and returns the generated `primaryKey`:

```http
PUT https://management.azure.com/subscriptions/{subId}/resourceGroups/rg-quantlib-mcp/providers/Microsoft.ApiManagement/service/apim-quantlib-mcp/subscriptions/{user-email-hash}?api-version=2022-08-01
Authorization: Bearer <MANAGED_IDENTITY_TOKEN>
Content-Type: application/json

{
  "properties": {
    "scope": "/products/free-tier",
    "displayName": "user@example.com",
    "state": "active"
  }
}
```

3. **Display Ready-to-Copy MCP Config:** Immediately render the `mcpServers` JSON snippet on screen (or send via email) so the user can paste it straight into Claude Desktop or Cursor.

### Option B: Manual / Invite-Only Issuance (Zero Extra Code)
For beta testers, colleagues, or early adopters, generate keys directly via the Azure Portal or a 1-line Azure CLI command:

```bash
az apim subscription create   --resource-group rg-quantlib-mcp   --service-name apim-quantlib-mcp   --subscription-id "user-alice"   --display-name "Alice (Free Tier)"   --scope "/products/free-tier"   --state active   --query "primaryKey" -o tsv
```
Because each subscription is scoped to `/products/free-tier`, Azure APIM automatically enforces the 100-call/month quota independently per user.

### Option C: Zero-Key "Anonymous IP" Trial Tier (Lowest Onboarding Friction)
To let users test your MCP server immediately without signing up for a key, disable `subscriptionRequired` on an unauthenticated trial API/operation in APIM and rate-limit by caller IP address:

```xml
<policies>
    <inbound>
        <base />
        <!-- Anonymous trial: 5 calls/min and 20 calls/month per IP -->
        <rate-limit-by-key calls="5" renewal-period="60" counter-key="@(context.Request.IpAddress)" />
        <quota-by-key calls="20" renewal-period="2592000" counter-key="@(context.Request.IpAddress)" />
    </inbound>
</policies>
```
* **Hybrid Best Practice:** Offer **Option C** (20 free calls/month by IP, no key required) for instant frictionless discovery, and **Option A** (100 free calls/month with a free API key) for registered users.

---

## 7. MCP Client Configuration Example
Once deployed, users connect to your Azure-hosted MCP server in Claude Desktop, Cursor, or any MCP-compatible client:

```json
{
  "mcpServers": {
    "quantlib-rust": {
      "url": "https://apim-quantlib-mcp.azure-api.net/mcp",
      "headers": {
        "Ocp-Apim-Subscription-Key": "YOUR_FREE_TIER_API_KEY"
      }
    }
  }
}
```
