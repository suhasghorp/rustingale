//! Axum HTTP transport, `/healthz`, Azure gateway secret check, and rate limiting.

use std::env;
use std::sync::Arc;
use std::time::Duration;

use axum::{
    Json as AxumJson, Router,
    extract::{Request, State},
    http::{HeaderMap, StatusCode},
    middleware::{self, Next},
    response::{IntoResponse, Response},
    routing::get,
};
use rmcp::transport::streamable_http_server::{
    StreamableHttpServerConfig, StreamableHttpService, session::local::LocalSessionManager,
};
use serde::Serialize;
use subtle::ConstantTimeEq;
use tokio::sync::Semaphore;
use tower_http::trace::TraceLayer;
use tower_governor::{
    GovernorError, GovernorLayer,
    governor::GovernorConfigBuilder,
    key_extractor::{KeyExtractor, SmartIpKeyExtractor},
};

use crate::cache::CurveCache;
use crate::server::RustingaleMcpServer;

/// HTTP server security and transport configuration.
#[derive(Debug, Clone, Default)]
pub struct HttpConfig {
    /// Optional shared secret expected in `X-Internal-Gateway-Secret` (enforced behind Azure APIM).
    pub gateway_secret: Option<String>,
    /// Optional per-caller requests-per-minute rate limit.
    pub rate_limit_rpm: Option<u64>,
    /// Optional `Host` header allowlist; `Some(vec!["*"])` disables host validation.
    pub allowed_hosts: Option<Vec<String>>,
}

impl HttpConfig {
    /// Loads HTTP settings from `MCP_GATEWAY_SECRET`, `MCP_RATE_LIMIT_RPM`, and `MCP_ALLOWED_HOSTS`.
    pub fn from_env() -> Self {
        let gateway_secret = env::var("MCP_GATEWAY_SECRET")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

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

        Self {
            gateway_secret,
            rate_limit_rpm,
            allowed_hosts,
        }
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

async fn verify_gateway_secret(
    State(expected): State<Arc<String>>,
    headers: HeaderMap,
    request: Request,
    next: Next,
) -> Response {
    let provided = headers
        .get("x-internal-gateway-secret")
        .and_then(|v| v.to_str().ok());

    let authorized = match provided {
        Some(actual) => {
            actual.len() == expected.len()
                && bool::from(actual.as_bytes().ct_eq(expected.as_bytes()))
        }
        None => false,
    };

    if authorized {
        next.run(request).await
    } else {
        (
            StatusCode::UNAUTHORIZED,
            AxumJson(serde_json::json!({
                "error": "Unauthorized: missing or invalid X-Internal-Gateway-Secret"
            })),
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

/// Builds the Axum router with `/healthz`, stateless Streamable HTTP `/mcp`, and optional guards.
pub fn build_router(
    cache: &Arc<CurveCache>,
    compute_semaphore: &Arc<Semaphore>,
    config: HttpConfig,
) -> Router {
    let mut mcp_config = StreamableHttpServerConfig::default()
        .with_legacy_session_mode(false)
        .with_json_response(true)
        .with_max_request_body_bytes(65_536);

    if let Some(hosts) = &config.allowed_hosts {
        if hosts.iter().any(|h| h == "*") {
            mcp_config = mcp_config.disable_allowed_hosts();
        } else if !hosts.is_empty() {
            mcp_config = mcp_config.with_allowed_hosts(hosts.clone());
        }
    }

    let factory_cache = Arc::clone(cache);
    let factory_sem = Arc::clone(compute_semaphore);
    let mcp_service = StreamableHttpService::new(
        move || {
            Ok(RustingaleMcpServer::new(
                Arc::clone(&factory_cache),
                Arc::clone(&factory_sem),
            ))
        },
        Arc::new(LocalSessionManager::default()),
        mcp_config,
    );

    let mut mcp_router = Router::new().nest_service("/mcp", mcp_service);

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

    if let Some(secret) = config.gateway_secret {
        mcp_router = mcp_router.layer(middleware::from_fn_with_state(
            Arc::new(secret),
            verify_gateway_secret,
        ));
    }

    Router::new()
        .route("/healthz", get(healthz))
        .merge(mcp_router)
        .layer(TraceLayer::new_for_http())
}
