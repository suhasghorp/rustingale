//! Axum HTTP transport, `/healthz`, access checks, and rate limiting.

use std::env;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json as AxumJson, Router,
    body::Body,
    extract::{Request, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde::{Deserialize, Serialize};
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tower_governor::{
    GovernorError, GovernorLayer,
    governor::GovernorConfigBuilder,
    key_extractor::{KeyExtractor, SmartIpKeyExtractor},
};
use tower_http::trace::TraceLayer;

use crate::access::{ApiKeys, ParseApiKeysError, User, Users};
use crate::cache::CurveCache;
use crate::download;
use crate::server::{RustingaleMcpServer, ToolExposureMode};

/// Largest accepted request body.
const MAX_BODY_BYTES: usize = 65_536;

/// JSON-RPC error code for a request refused by a limit, from the range left to servers.
const RATE_LIMITED: i32 = -32_029;

/// HTTP server security and transport configuration.
#[derive(Debug, Clone, Default)]
pub struct HttpConfig {
    /// Optional shared secret expected in `X-Internal-Gateway-Secret`. Not subject to per-user limits.
    pub gateway_secret: Option<String>,
    /// Optional per-user keys, sent as `Authorization: Bearer <key>`.
    pub api_keys: Option<ApiKeys>,
    /// File that keeps daily usage across restarts. Its folder must exist.
    pub usage_file: Option<PathBuf>,
    /// Optional per-caller requests-per-minute rate limit.
    pub rate_limit_rpm: Option<u64>,
    /// Optional `Host` header allowlist; `Some(vec!["*"])` disables host validation.
    pub allowed_hosts: Option<Vec<String>>,
    /// Default tool exposure mode served at `/mcp` (reads `MCP_TOOL_MODE`, defaulting to `Lazy`).
    pub tool_mode: ToolExposureMode,
}

impl HttpConfig {
    /// Loads HTTP settings from `MCP_GATEWAY_SECRET`, `MCP_API_KEYS`, `MCP_USAGE_FILE`,
    /// `MCP_RATE_LIMIT_RPM`, `MCP_ALLOWED_HOSTS`, and `MCP_TOOL_MODE`.
    ///
    /// # Errors
    ///
    /// Fails if `MCP_API_KEYS` is set but invalid, so that a mistake cannot open the server.
    pub fn from_env() -> Result<Self, ParseApiKeysError> {
        let gateway_secret = env::var("MCP_GATEWAY_SECRET")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let api_keys = env::var("MCP_API_KEYS")
            .ok()
            .map(|json| json.parse())
            .transpose()?;
        let usage_file = env::var_os("MCP_USAGE_FILE")
            .filter(|path| !path.is_empty())
            .map(PathBuf::from);

        let rate_limit_rpm = env::var("MCP_RATE_LIMIT_RPM")
            .ok()
            .and_then(|v| v.parse::<u64>().ok())
            .filter(|&rpm| rpm > 0);

        let allowed_hosts = env::var("MCP_ALLOWED_HOSTS").ok().map(|raw| {
            raw.split(',')
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>()
        });

        Ok(Self {
            gateway_secret,
            api_keys,
            usage_file,
            rate_limit_rpm,
            allowed_hosts,
            tool_mode: ToolExposureMode::from_env(),
        })
    }
}

#[derive(Serialize)]
struct HealthResponse {
    status: &'static str,
    service: &'static str,
}

async fn healthz() -> impl IntoResponse {
    (
        StatusCode::OK,
        AxumJson(HealthResponse {
            status: "ok",
            service: "rustingale-mcp",
        }),
    )
}

/// Who may call the server. With neither a secret nor keys configured, everyone may.
#[derive(Debug)]
struct Access {
    gateway_secret: Option<String>,
    users: Option<Users>,
}

impl Access {
    fn has_gateway_secret(&self, headers: &HeaderMap) -> bool {
        let provided = headers.get("x-internal-gateway-secret");
        match (&self.gateway_secret, provided) {
            (Some(expected), Some(actual)) => {
                bool::from(actual.as_bytes().ct_eq(expected.as_bytes()))
            }
            _ => false,
        }
    }

    fn find_user(&self, headers: &HeaderMap) -> Option<Arc<User>> {
        let value = headers.get(header::AUTHORIZATION)?.to_str().ok()?;
        let (scheme, key) = value.split_once(' ')?;
        if !scheme.eq_ignore_ascii_case("bearer") {
            return None;
        }
        self.users.as_ref()?.find(key.trim())
    }
}

/// Admits the gateway secret without per-user limits, and API keys within their user's limits.
async fn authorize(State(access): State<Arc<Access>>, request: Request, next: Next) -> Response {
    if access.has_gateway_secret(request.headers()) {
        return next.run(request).await;
    }
    let (Some(users), Some(user)) = (&access.users, access.find_user(request.headers())) else {
        return (
            StatusCode::UNAUTHORIZED,
            [(header::WWW_AUTHENTICATE, "Bearer")],
            AxumJson(serde_json::json!({
                "error": "Unauthorized: missing or invalid API key"
            })),
        )
            .into_response();
    };

    let is_download = request.uri().path().starts_with("/download/");
    let (parts, body) = request.into_parts();
    let Ok(body) = axum::body::to_bytes(body, MAX_BODY_BYTES).await else {
        return StatusCode::PAYLOAD_TOO_LARGE.into_response();
    };
    let call = if is_download {
        Call::download()
    } else {
        Call::parse(&body)
    };

    if let Err(wait) = user.check_minute() {
        tracing::info!(user = user.name, "per-minute limit reached");
        let seconds = wait.as_secs() + 1;
        return call.refuse(
            wait,
            &format!("Too many requests. Try again in {seconds} s."),
        );
    }
    // Held until the calculation finishes, so that one user cannot take every compute slot.
    let _running = if call.is_calculation {
        let permit = user
            .running
            .acquire()
            .await
            .expect("the semaphore is never closed");
        if let Err(reached) = users.charge(&user).await {
            tracing::info!(user = user.name, "daily limit reached");
            let message = format!(
                "Daily limit of {} calculations reached. It resets at 00:00 UTC.",
                reached.limit
            );
            return call.refuse(reached.resets_in, &message);
        }
        Some(permit)
    } else {
        None
    };
    tracing::info!(
        user = user.name,
        path = parts.uri.path(),
        calculation = call.is_calculation,
        "request"
    );
    next.run(Request::from_parts(parts, Body::from(body))).await
}

/// What the limits need to know about a request.
#[derive(Debug)]
struct Call {
    /// The JSON-RPC request ID to answer to; `None` for downloads, which are not JSON-RPC.
    rpc_id: Option<serde_json::Value>,
    is_calculation: bool,
}

impl Call {
    const fn download() -> Self {
        Self {
            rpc_id: None,
            is_calculation: true,
        }
    }

    /// Counts every tool call except looking up tools. A body that cannot be read counts too, so
    /// that an unusual one cannot get around the limit.
    fn parse(body: &[u8]) -> Self {
        #[derive(Deserialize)]
        struct Message {
            #[serde(default)]
            id: serde_json::Value,
            method: Option<String>,
            #[serde(default)]
            params: serde_json::Value,
        }
        // GET requests have no body.
        if body.is_empty() {
            return Self {
                rpc_id: Some(serde_json::Value::Null),
                is_calculation: false,
            };
        }
        let Ok(message) = serde_json::from_slice::<Message>(body) else {
            return Self {
                rpc_id: Some(serde_json::Value::Null),
                is_calculation: true,
            };
        };
        let is_lookup = matches!(
            message.params["name"].as_str(),
            Some("search_tools" | "describe_tool")
        );
        Self {
            rpc_id: Some(message.id),
            is_calculation: message.method.as_deref() == Some("tools/call") && !is_lookup,
        }
    }

    /// `429 Too Many Requests`, readable by MCP clients and people.
    fn refuse(self, wait: Duration, message: &str) -> Response {
        let body = match self.rpc_id {
            Some(id) => serde_json::json!({
                "jsonrpc": "2.0",
                "id": id,
                "error": { "code": RATE_LIMITED, "message": message }
            }),
            None => serde_json::json!({ "error": message }),
        };
        let retry_after = HeaderValue::from(wait.as_secs() + 1);
        (
            StatusCode::TOO_MANY_REQUESTS,
            [(header::RETRY_AFTER, retry_after)],
            AxumJson(body),
        )
            .into_response()
    }
}

/// Extracts a rate-limit key preferring `Ocp-Apim-Subscription-Key`, then `X-Forwarded-For`,
/// then `SmartIpKeyExtractor` (or `"local"` in test environments without socket info).
#[derive(Debug, Clone, Copy, Default)]
struct ClientIdentityKeyExtractor;

impl KeyExtractor for ClientIdentityKeyExtractor {
    type Key = String;

    fn extract<T>(&self, req: &Request<T>) -> Result<Self::Key, GovernorError> {
        if let Some(sub_key) = req
            .headers()
            .get("ocp-apim-subscription-key")
            .and_then(|v| v.to_str().ok())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(format!("sub:{sub_key}"));
        }

        if let Some(xff) = req
            .headers()
            .get("x-forwarded-for")
            .and_then(|v| v.to_str().ok())
            .and_then(|s| s.split(',').next())
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            return Ok(format!("ip:{xff}"));
        }

        match SmartIpKeyExtractor.extract(req) {
            Ok(ip) => Ok(format!("ip:{ip}")),
            Err(_) => Ok("local-test".to_string()),
        }
    }
}

fn make_mcp_service(
    cache: &Arc<CurveCache>,
    compute_semaphore: &Arc<Semaphore>,
    mcp_config: StreamableHttpServerConfig,
    mode: ToolExposureMode,
) -> StreamableHttpService<RustingaleMcpServer, LocalSessionManager> {
    let factory_cache = Arc::clone(cache);
    let factory_sem = Arc::clone(compute_semaphore);
    StreamableHttpService::new(
        move || {
            Ok(RustingaleMcpServer::with_mode(
                Arc::clone(&factory_cache),
                Arc::clone(&factory_sem),
                mode,
            ))
        },
        Arc::new(LocalSessionManager::default()),
        mcp_config,
    )
}

/// Builds the Axum router with `/healthz`, `/mcp`, `/mcp/all`, `/mcp/hybrid`, `/mcp/lazy`, `/download/...`, and optional guards.
pub fn build_router(
    cache: &Arc<CurveCache>,
    compute_semaphore: &Arc<Semaphore>,
    config: HttpConfig,
) -> Router {
    let mut mcp_config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_max_request_body_bytes(MAX_BODY_BYTES);

    if let Some(hosts) = &config.allowed_hosts {
        if hosts.iter().any(|h| h == "*") {
            mcp_config = mcp_config.disable_allowed_hosts();
        } else if !hosts.is_empty() {
            mcp_config = mcp_config.with_allowed_hosts(hosts.clone());
        }
    }

    let default_service = make_mcp_service(
        cache,
        compute_semaphore,
        mcp_config.clone(),
        config.tool_mode,
    );
    let all_service = make_mcp_service(
        cache,
        compute_semaphore,
        mcp_config.clone(),
        ToolExposureMode::All,
    );
    let hybrid_service = make_mcp_service(
        cache,
        compute_semaphore,
        mcp_config.clone(),
        ToolExposureMode::Hybrid,
    );
    let lazy_service =
        make_mcp_service(cache, compute_semaphore, mcp_config, ToolExposureMode::Lazy);

    let mut mcp_router = Router::new()
        .nest_service("/mcp/all", all_service)
        .nest_service("/mcp/hybrid", hybrid_service)
        .nest_service("/mcp/lazy", lazy_service)
        .nest_service("/mcp", default_service)
        // Merged here so that the rate limit and gateway check also cover downloads.
        .merge(download::routes(Arc::clone(compute_semaphore)));

    if let Some(rpm) = config.rate_limit_rpm {
        let period_ms = (60_000 / rpm.max(1)).max(1);
        let burst = u32::try_from(rpm.clamp(1, 100)).unwrap_or(10);
        if let Some(governor_conf) = GovernorConfigBuilder::default()
            .period(Duration::from_millis(period_ms))
            .burst_size(burst)
            .key_extractor(ClientIdentityKeyExtractor)
            .finish()
        {
            let governor_conf = Arc::new(governor_conf);
            let limiter = governor_conf.limiter().clone();
            tokio::spawn(async move {
                let mut interval = tokio::time::interval(Duration::from_secs(60));
                loop {
                    interval.tick().await;
                    limiter.retain_recent();
                }
            });
            mcp_router = mcp_router.layer(GovernorLayer::new(governor_conf));
        }
    }

    if config.gateway_secret.is_some() || config.api_keys.is_some() {
        let usage_file = config.usage_file;
        let access = Access {
            gateway_secret: config.gateway_secret,
            users: config.api_keys.map(|keys| Users::new(keys, usage_file)),
        };
        mcp_router = mcp_router.layer(middleware::from_fn_with_state(Arc::new(access), authorize));
    }

    Router::new()
        .route("/healthz", get(healthz))
        .merge(mcp_router)
        .layer(TraceLayer::new_for_http())
}
