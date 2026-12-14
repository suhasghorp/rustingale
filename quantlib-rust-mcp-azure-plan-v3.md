# Rustingale Pure-Rust MCP Server: Local Docker PoC & Azure Deployment Plan (v3)

## 1. Executive Summary & Local-First / Azure-Ready Strategy

Because `rustingale` is a pure-Rust port of QuantLib (`v1.44`) with zero C++ FFI dependencies, `unsafe_code = "forbid"`, and `Send + Sync` domain types (no global `Settings::instance()` singleton), it runs cleanly inside an async Tokio + `rmcp` MCP server.

This v3 plan resolves architectural gaps identified in [quantlib-rust-mcp-azure-plan-v2.md](file:///home/suhasghorp/rustingale/quantlib-rust-mcp-azure-plan-v2.md) and adopts a **local-first Docker Proof of Concept (PoC)** that is **Azure-ready from day one**:

* **Phase 1 (Local Docker PoC):** Build `tools/rustingale-mcp`, run and test locally via `docker compose up --build` (and `--stdio` for local desktop clients), and validate all 8 tools and JSON Schemas end-to-end.
* **Phase 2 (Azure Deployment):** Deploy the exact same container image to **Azure Container Apps (Consumption)** behind **Azure API Management (Consumption Tier)** under an MSDN subscription—without rewriting transport, caching, or auth logic.

### Key Fixes Over v2
1. **Resilient Hybrid Curve State:** `DashMap` with UUID v4 `curve_id`s, bounded capacity, and TTL eviction, paired with inline `flat` and `bootstrapped` `CurveInput` variants so Azure scale-to-zero or multi-replica routing never breaks follow-up calls.
2. **Gateway Secret Instead of Unsupported IP Lock:** Azure APIM **Consumption Tier** has no dedicated static outbound IP or VNet integration. Container App ingress is locked down using a shared `X-Internal-Gateway-Secret` header (`MCP_GATEWAY_SECRET`) rather than IP allowlisting.
3. **Stateless Streamable HTTP & CPU Isolation:** `POST /mcp` returns JSON (avoiding APIM Consumption SSE/streaming issues), and blocking quant math runs on `tokio::task::spawn_blocking` gated by a `Semaphore`.
4. **End-to-End JSON Schema Enforcement:** Enforces both `inputSchema` (`Parameters<T>`) and `outputSchema` (`Json<T>` -> `structuredContent`), plus explicit runtime bounds/regex validation, `FiniteF64` guards against `NaN`/`Infinity`, and `jsonschema` CI contract tests.

---

## 2. Workspace & Crate Layout

The `rustingale` repository is a 13-crate Cargo workspace (`edition = "2024"`, `rust-version = "1.85"`). To keep `cargo test --workspace` fast and avoid pulling `tokio`, `axum`, `rmcp`, and `tower_governor` into core library builds, the MCP server lives as an **excluded** crate under `tools/rustingale-mcp/` (mirroring `examples/`):

```text
rustingale/
├── Cargo.toml                  # exclude = ["examples", "tools/rustingale-mcp"]
├── crates/
│   └── rustingale/             # Facade crate re-exporting all 12 domain crates
└── tools/
    └── rustingale-mcp/
        ├── Cargo.toml          # Depends on rustingale = { path = "../../crates/rustingale" }
        ├── Dockerfile          # Workspace-aware multi-stage build (context = repo root)
        ├── docker-compose.yml  # Local PoC stack (port 8080)
        ├── src/
        │   ├── main.rs         # CLI (--http / --stdio), Axum router, /healthz, auth & governor
        │   ├── server.rs       # rmcp ServerHandler + #[tool_router] + Semaphore/spawn_blocking
        │   ├── cache.rs        # Bounded TTL DashMap for UUID curve_id / credit_curve_id
        │   ├── validation.rs   # FiniteF64 + domain validation helpers
        │   └── tools/          # 8 tool modules (schemas + QuantLib/Rustingale adapters)
        └── tests/
            └── schema_contract.rs  # jsonschema validation of tools/list & live tool calls
```

* **Hygiene & Lints:** `tools/rustingale-mcp` adopts `edition = "2024"`, `unsafe_code = "forbid"`, and strict clippy lints (`unwrap_used = "warn"`, `panic_in_result_fn = "warn"`).

---

## 3. Core MCP Tool Surface (All 8 Tools)

Tools wrap high-level quantitative workflows rather than 1-to-1 class bindings.

| Tool Name | Primary Purpose | Key Inputs | Key Outputs (`structuredContent`) |
| :--- | :--- | :--- | :--- |
| `generate_schedule` | Computes business-day adjusted cashflow dates. | `effective_date`, `termination_date`, `tenor`, `calendar`, `convention`, `rule` | `dates[]`, `year_fractions[]` |
| `bootstrap_yield_curve` | Bootstraps a zero/discount curve via `PiecewiseYieldCurve`. | `evaluation_date`, `currency`, `day_count`, `interpolation`, `instruments[]`, `output_tenors[]` | `curve_id` (UUID), `evaluation_date`, `curve_points[]` (`discount_factor`, `zero_rate_decimal`, `forward_rate_decimal`) |
| `bootstrap_credit_curve` | Bootstraps a survival/hazard curve via `PiecewiseDefaultCurve` (`SpreadCdsHelper`). | `evaluation_date`, `discount_curve` (`CurveInput`), `recovery_rate`, `cds_quotes[]`, `output_tenors[]` | `credit_curve_id` (UUID), `curve_points[]` (`survival_prob`, `default_prob`, `hazard_rate`) |
| `price_vanilla_option` | Prices European (`AnalyticEuropeanEngine`) or American (`QdFpAmericanEngine`) options. | `spot`, `strike`, `evaluation_date`, `expiry_date`, `rate_decimal`, `dividend_yield_decimal`, `vol_decimal`, `option_type`, `exercise` | `npv`, `delta`, `gamma`, `vega`, `theta`, `rho` |
| `price_exotic_option` | Prices **Barrier**, **Asian**, or **Lookback** options via analytic, FDM, or MC engines. | Discriminated `exotic` spec + `engine` (`Analytic` / `FiniteDifference` / `MonteCarlo`) + capped `num_paths`/`grid_steps` | `npv`, `standard_error` (MC), available Greeks |
| `calculate_implied_vol` | Solves Black-Scholes implied volatility (European & American) via `rustingale_instruments::implied_volatility`. | `market_price`, contract specs, `rate_decimal`, `dividend_yield_decimal`, `option_type`, `exercise` | `implied_vol_decimal` |
| `price_bond` | Values Fixed, Floating, or Zero-Coupon bonds via `DiscountingBondEngine`. | `settlement_date`, `maturity_date`, `bond_type`, `coupon_rate_decimal`, `frequency`, `discount_curve` (`CurveInput`) | `clean_price`, `dirty_price`, `ytm_decimal`, `modified_duration`, `convexity`, `dv01` |
| `price_interest_rate_swap` | Values vanilla fixed-vs-floating `VanillaSwap` via `DiscountingSwapEngine`. | `notional`, `fixed_rate_decimal`, `schedule`, `discount_curve` (`CurveInput`), `projection_curve` (`CurveInput`) | `npv`, `fair_rate_decimal`, `fixed_leg_bps`, `floating_leg_bps` |

> **Scope Note on `calculate_implied_vol`:** The PoC scopes `calculate_implied_vol` to **Black-Scholes implied volatility** (European & American). Multi-parameter Heston calibration is explicitly deferred rather than overloaded onto a scalar IV endpoint.

### Hybrid Curve State (`CurveInput` + Bounded TTL Cache)
Tools that consume curves (`bootstrap_credit_curve`, `price_bond`, `price_interest_rate_swap`) accept a discriminated union `CurveInput`:

1. `{"type": "cached", "curve_id": "<uuid-v4>"}` — looks up a previously bootstrapped curve in the server's `DashMap` cache.
2. `{"type": "flat", "evaluation_date": "...", "rate_decimal": 0.045, "day_count": "Actual365Fixed"}` — constructs a `FlatForward` inline with zero server state.
3. `{"type": "bootstrapped", ...}` — runs `PiecewiseYieldCurve` inline from instruments in the same request.

**Cache Safeguards:**
* **UUID v4 Keys:** Prevents cross-tenant collisions (unlike v2's `yc_usd_2025-01-15`).
* **Bounded Capacity & TTL Eviction:** `DashMap` stores `(Arc<dyn YieldTermStructure>, Instant)` capped at `256` entries (configurable) with a `30`-minute TTL swept periodically, keeping memory flat on a 0.5 GiB container.

---

## 4. End-to-End JSON Schema Enforcement (Inputs AND Results)

Enforcing JSON Schema in `rmcp` requires covering both **tool inputs (`inputSchema`)** and **tool outputs (`outputSchema` + `structuredContent`)**, plus closing the gap between what `serde` checks at runtime and what `schemars` advertises in JSON Schema.

### A. Input Schema Enforcement (`inputSchema`)
1. **Advertisement & Strict Structure (`Parameters<T>` + `schemars`):**
   * Tool handlers accept `rmcp::handler::server::wrapper::Parameters<T>`, where `T: Deserialize + JsonSchema`.
   * The `#[tool]` macro generates `inputSchema` in `tools/list` from `T`.
   * Every input struct and enum variant carries `#[serde(deny_unknown_fields)]`, forcing `schemars` to emit `"additionalProperties": false` so LLM-hallucinated fields are rejected.
2. **Boundary Deserialization (`serde`):**
   * Before the handler executes, `rmcp` deserializes the incoming JSON arguments into `T`, automatically rejecting missing fields, wrong types, invalid enum variants, invalid `NaiveDate` strings, and unknown fields.
3. **Runtime Constraint & Domain Validation (Closing the `serde` Gap):**
   * **Important:** `serde` does **not** enforce JSON Schema attributes like `#[schemars(range(min = ..., max = ...))]`, `#[schemars(regex(pattern = ...))]`, or `#[schemars(length(min = ..., max = ...))]` during deserialization—those attributes only populate schema metadata for clients/LLMs.
   * Therefore, every parameter struct implements a `validate(&self) -> Result<(), String>` method (checking numeric ranges, tenor regexes, array lengths, unsorted dates, and compute caps) plus Rustingale domain validation.
   * Failures return a tool error (`CallToolResult::error` / `isError: true`) rather than crashing or returning an opaque internal error, allowing the LLM to read the message and self-correct.

### B. Result Schema Enforcement (`outputSchema` + `structuredContent`)
1. **Compile-Time Output Typing & Advertisement (`Json<T>`):**
   * Tool handlers return `Result<Json<OutputStruct>, CallToolResult>` (or `Result<Json<OutputStruct>, McpError>`), using `rmcp::handler::server::wrapper::Json<T>` where `OutputStruct: Serialize + JsonSchema`.
   * `rmcp` automatically derives `outputSchema` in `tools/list` from `OutputStruct` and serializes the return value into `CallToolResult.structuredContent` (instead of untyped text).
   * Because `OutputStruct` is a concrete Rust struct (no `serde_json::Value` escape hatches), every field name, nesting level, and type is enforced by the Rust compiler at build time.
2. **Quant-Specific `FiniteF64` Guard (Preventing `NaN` -> `null` Violations):**
   * Standard `serde_json` serializes `f64::NAN` and `f64::INFINITY` as JSON `null`, which **violates** `"type": "number"` in `outputSchema`.
   * Wrap or validate all output floats with a `FiniteF64` check before returning `Json<OutputStruct>`. Any non-finite numerical result is caught and returned as a structured domain error rather than emitting schema-invalid `null` values.
3. **Automated CI Contract Tests (`jsonschema` crate):**
   * An integration test suite (`tests/schema_contract.rs`) calls `tools/list`, compiles every tool's advertised `inputSchema` and `outputSchema` using the `jsonschema` crate, asserts that valid tool calls produce `structuredContent` conforming to `outputSchema`, and verifies that out-of-range/unknown-field inputs are rejected.

### Example Implementation Pattern (`rmcp` + `Parameters<T>` + `Json<T>`)

```rust
use chrono::NaiveDate;
use rmcp::{
    handler::server::wrapper::{Json, Parameters},
    model::{CallToolResult, Content},
    schemars::{self, JsonSchema},
    tool, tool_router,
};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Copy, Deserialize, Serialize, JsonSchema)]
#[serde(rename_all = "snake_case")]
pub enum OptionKind {
    Call,
    Put,
}

#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)] // Emits "additionalProperties": false
pub struct VanillaOptionParams {
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub spot: f64,
    #[schemars(extend("minimum" = 1e-6, "maximum" = 1_000_000.0))]
    pub strike: f64,
    pub evaluation_date: NaiveDate,
    pub expiry_date: NaiveDate,
    #[schemars(extend("minimum" = -0.20, "maximum" = 1.0))]
    pub rate_decimal: f64,
    #[schemars(extend("minimum" = 0.0, "maximum" = 1.0))]
    pub dividend_yield_decimal: f64,
    #[schemars(extend("minimum" = 1e-4, "maximum" = 5.0))]
    pub vol_decimal: f64,
    pub option_type: OptionKind,
}

impl VanillaOptionParams {
    /// Enforces JSON Schema bounds and domain invariants at runtime
    /// because serde does not evaluate `#[schemars(...)]` constraints.
    pub fn validate(&self) -> Result<(), String> {
        if !(1e-6..=1_000_000.0).contains(&self.spot) || !self.spot.is_finite() {
            return Err("spot must be finite and in [1e-6, 1_000_000]".into());
        }
        if self.expiry_date <= self.evaluation_date {
            return Err("expiry_date must be strictly after evaluation_date".into());
        }
        if !(1e-4..=5.0).contains(&self.vol_decimal) || !self.vol_decimal.is_finite() {
            return Err("vol_decimal must be finite and in [0.0001, 5.0]".into());
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct VanillaOptionOutput {
    pub npv: f64,
    pub delta: f64,
    pub gamma: f64,
    pub vega: f64,
    pub theta: f64,
    pub rho: f64,
}

impl VanillaOptionOutput {
    /// Prevents serde_json from turning NaN/Inf into `null` (which breaks `outputSchema`).
    pub fn ensure_finite(&self) -> Result<(), String> {
        let vals = [self.npv, self.delta, self.gamma, self.vega, self.theta, self.rho];
        if vals.iter().all(|v| v.is_finite()) {
            Ok(())
        } else {
            Err("Pricing produced non-finite numerical output".into())
        }
    }
}

// Inside #[tool_router]
#[tool(
    name = "price_vanilla_option",
    description = "Prices a European or American vanilla option and returns NPV and Greeks."
)]
async fn price_vanilla_option(
    &self,
    Parameters(params): Parameters<VanillaOptionParams>,
) -> Result<Json<VanillaOptionOutput>, CallToolResult> {
    if let Err(msg) = params.validate() {
        return Err(CallToolResult::error(vec![Content::text(msg)]));
    }

    // Acquire semaphore permit + run Rustingale pricing on spawn_blocking...
    let out = VanillaOptionOutput {
        npv: 10.45,
        delta: 0.63,
        gamma: 0.018,
        vega: 37.5,
        theta: -6.4,
        rho: 53.2,
    };

    out.ensure_finite()
        .map_err(|msg| CallToolResult::error(vec![Content::text(msg)]))?;

    Ok(Json(out))
}
```

### Automated Contract Test Pattern (`tests/schema_contract.rs`)

```rust
// Compile every tool's advertised inputSchema and outputSchema from tools/list
// and assert every live tool response's structuredContent conforms to outputSchema.
let input_validator = jsonschema::validator_for(&tool["inputSchema"]).unwrap();
let output_validator = jsonschema::validator_for(&tool["outputSchema"]).unwrap();

assert!(input_validator.is_valid(&valid_args));
let result = call_tool(&app, tool_name, valid_args).await;
assert_ne!(result["isError"], serde_json::json!(true));
assert!(output_validator.is_valid(&result["structuredContent"]));
```

---

## 5. Transport, Concurrency & Security (Local + Azure)

### Dual Transport CLI
* **HTTP Mode (default, `--http`):** Binds `HOST:PORT` (default `0.0.0.0:8080`) using Axum + `rmcp` **stateless Streamable HTTP** (`StreamableHttpServerConfig::default().with_legacy_session_mode(false).with_json_response(true).with_max_request_body_bytes(65_536)`) at `/mcp` alongside `GET /healthz` (`200 OK` for Docker/Azure health probes). Stateless JSON responses avoid long-lived SSE stream issues on Azure APIM Consumption. Because `rmcp 3.13` defaults `allowed_hosts` to loopback-only hosts, configure `MCP_ALLOWED_HOSTS` (e.g., `*` or your Azure APIM/Container App hostnames) for container & cloud ingress.
* **Stdio Mode (`--stdio`):** Runs `rmcp` over standard input/output for direct local testing in Claude Desktop or Cursor without Docker.

### CPU Isolation & Compute Guardrails
* Every quant tool acquires a `tokio::sync::Semaphore` permit (`MCP_MAX_CONCURRENT_JOBS`, default `4`) and executes inside `tokio::task::spawn_blocking`, ensuring heavy Monte Carlo, FDM, or bootstrapping runs never block Tokio's async I/O workers on a 0.25 vCPU container.
* Hard parameter caps enforced in `validate()`:
  * `num_paths`: `100..=50_000` (Monte Carlo)
  * `grid_steps` (time/space): `10..=500` (FDM)
  * `instruments.len()` / `cds_quotes.len()`: `1..=50`
  * `output_tenors.len()`: `<= 32`

### Azure-Ready Auth & Rate Limiting (No-Op Locally)
* **Gateway Secret (`MCP_GATEWAY_SECRET`):**
  * When **unset** (local Docker PoC), `POST /mcp` is directly accessible for fast testing.
  * When **set** (Azure deployment), Axum middleware requires `X-Internal-Gateway-Secret` to match using constant-time comparison, returning `401 Unauthorized` otherwise. `/healthz` stays unauthenticated for Container Apps liveness/readiness probes.
* **In-Process Rate Limiter (`tower_governor`):**
  * Controlled via `MCP_RATE_LIMIT_RPM` (optional). Uses a custom key extractor: `Ocp-Apim-Subscription-Key` -> `X-Forwarded-For` -> peer socket IP, preventing all APIM traffic from colliding on a single gateway IP bucket.

---

## 6. Local Docker PoC Packaging & Verification

### Workspace-Aware Multi-Stage `Dockerfile` (`tools/rustingale-mcp/Dockerfile`)
Because `tools/rustingale-mcp` path-depends on `crates/rustingale` and its 12 sub-crates, the Docker build context is the **repository root**:

```dockerfile
# syntax=docker/dockerfile:1
FROM rust:1.100-slim-bookworm AS builder
WORKDIR /workspace

# Copy workspace manifests first for dependency caching
COPY Cargo.toml Cargo.lock ./
COPY crates ./crates
COPY tools/rustingale-mcp/Cargo.toml tools/rustingale-mcp/Cargo.lock ./tools/rustingale-mcp/

# Build actual MCP server binary
COPY tools/rustingale-mcp/src ./tools/rustingale-mcp/src
RUN cargo build --manifest-path tools/rustingale-mcp/Cargo.toml --release --locked

# Minimal non-root runtime image (~25 MB)
FROM gcr.io/distroless/cc-debian12:nonroot
WORKDIR /app
COPY --from=builder /workspace/tools/rustingale-mcp/target/release/rustingale-mcp /app/rustingale-mcp

ENV HOST=0.0.0.0
ENV PORT=8080
EXPOSE 8080
USER nonroot:nonroot
ENTRYPOINT ["/app/rustingale-mcp"]
```

*(Note: `rmcp 3.13` sets an MSRV of `1.88`, while the local toolchain uses Rust `1.100.0`; `rust:1.100-slim-bookworm` keeps Docker builds aligned with local builds.)*

### Local Compose (`tools/rustingale-mcp/docker-compose.yml`)
```yaml
services:
  rustingale-mcp:
    build:
      context: ../..
      dockerfile: tools/rustingale-mcp/Dockerfile
    ports:
      - "8080:8080"
    environment:
      RUST_LOG: info
      MCP_MAX_CONCURRENT_JOBS: "4"
      # Leave MCP_GATEWAY_SECRET unset locally; set in Azure
    healthcheck:
      test: ["CMD", "/app/rustingale-mcp", "--healthcheck"] # or host curl /healthz
      interval: 15s
      timeout: 3s
      retries: 3
```
*(Distroless has no `curl`/`sh`, so adding a tiny `--healthcheck` flag or checking `http://localhost:8080/healthz` from the host keeps the distroless image minimal.)*

### Verification Plan (Phase 1)
1. `cargo test --manifest-path tools/rustingale-mcp/Cargo.toml` — unit tests for all 8 tools + `jsonschema` contract tests validating `tools/list` (`inputSchema` and `outputSchema`) and round-trip `structuredContent`.
2. `cargo clippy --manifest-path tools/rustingale-mcp/Cargo.toml --all-targets -- -D warnings` — enforces workspace lint hygiene.
3. `docker compose -f tools/rustingale-mcp/docker-compose.yml up --build -d` — builds and boots the container on `localhost:8080`.
4. Smoke-test `GET http://localhost:8080/healthz` and JSON-RPC `POST http://localhost:8080/mcp` (`initialize`, `tools/list`, `bootstrap_yield_curve` -> `price_bond` using `curve_id`, plus inline `flat` curve, option pricing, implied vol, CDS bootstrap, swap pricing, and invalid-input error feedback).

---

## 7. Phase 2: Azure Deployment (MSDN Subscription)

Once the local Docker PoC is verified, deploy the exact image to Azure without code changes:

### Topology
```text
[MCP Client (Claude / Cursor / Custom Agent)]
       │  HTTPS + Ocp-Apim-Subscription-Key
       ▼
[Azure API Management (Consumption Tier)]  ──► Rate limits, monthly quotas, injects X-Internal-Gateway-Secret
       │  HTTPS
       ▼
[Azure Container Apps (Consumption Plan)]  ──► Validates X-Internal-Gateway-Secret, scales 0..3
```

### Cost Estimate (MSDN Credits)
| Azure Resource | Tier / SKU | Purpose | Monthly Cost (MSDN) |
| :--- | :--- | :--- | :--- |
| **Azure Container Apps** | Consumption (`0.25 vCPU`, `0.5 GiB`, `minReplicas: 0`) | Pure-Rust `rustingale-mcp` binary | **$0.00** (Always Free grant: 180k vCPU-sec + 2M req/mo) |
| **Azure API Management** | Consumption (Serverless) | TLS, API keys, rate limits, quotas | **$0.00** (First 1M calls/mo free; ~$3.50/M after) |
| **Container Registry** | `ghcr.io` | Hosts multi-stage Docker image | **$0.00** |
| **Azure Monitor / Logs** | Basic Ingestion (5 GB/mo free) | Container stdout + APIM metrics | **$0.00** |

### Corrected Azure APIM Policy (Consumption Tier)
Fixes v2's `X-RateLimit-Remaining` bug (explicitly captures `remaining-calls-header-name`) and injects `X-Internal-Gateway-Secret` (using an APIM Named Value) since APIM Consumption has no static IP:

```xml
<policies>
    <inbound>
        <base />
        <!-- 1. Burst limit: 10 calls/min per key; expose remaining count in header -->
        <rate-limit-by-key calls="10" renewal-period="60"
            counter-key="@(context.Subscription.Key)"
            remaining-calls-header-name="X-RateLimit-Remaining" />

        <!-- 2. Hard monthly quota: 100 calls/30 days per key -->
        <quota-by-key calls="100" renewal-period="2592000"
            counter-key="@(context.Subscription.Key)"
            remaining-calls-header-name="X-Quota-Remaining" />

        <!-- 3. Cap request body at 64 KB -->
        <choose>
            <when condition="@(context.Request.Body?.As<string>(preserveContent: true)?.Length > 65536)">
                <return-response>
                    <set-status code="413" reason="Payload Too Large" />
                    <set-body>{"error": "Request payload exceeds 64KB limit."}</set-body>
                </return-response>
            </when>
        </choose>

        <!-- 4. Authenticate APIM -> Container App (replaces IP lock) -->
        <set-header name="X-Internal-Gateway-Secret" exists-action="override">
            <value>{{mcp-gateway-secret}}</value>
        </set-header>
    </inbound>
    <backend>
        <forward-request timeout="60" />
    </backend>
    <outbound>
        <base />
    </outbound>
</policies>
```

### API Key Distribution & MSDN Safeguards
* **v1 Launch (Zero Extra Code):** Use APIM Consumption **CLI / Portal invite keys** (`az apim subscription create ... --scope "/products/free-tier"`) or an unauthenticated trial operation rate-limited by `context.Request.IpAddress` (20 calls/month).
* **Self-Service Later (Optional):** Azure Static Web Apps (Free) + Azure Function with Managed Identity calling APIM Management REST API, gated by Turnstile/reCAPTCHA.
* **MSDN Credit Protection:** Keep the MSDN Spending Limit enabled, set Azure Budget alerts at 50% and 80%, and always pass `--sku-name Consumption` for APIM.
