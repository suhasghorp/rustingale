//! API keys and per-user limits, through the HTTP router.

use std::fmt::Write;
use std::sync::Arc;
use std::time::Duration;

use axum::Router;
use axum::body::Body;
use axum::http::{Request, Response, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use tokio::sync::Semaphore;
use tower::ServiceExt;

use rustingale_mcp::cache::CurveCache;
use rustingale_mcp::http::{HttpConfig, build_router};

fn key_entry(user: &str, key: &str, per_minute: u32, per_day: u32) -> Value {
    let mut sha256 = String::new();
    for byte in Sha256::digest(key) {
        write!(sha256, "{byte:02x}").expect("writing to a String");
    }
    json!({ "user": user, "sha256": sha256, "per_minute": per_minute, "per_day": per_day })
}

fn app(gateway_secret: Option<&str>, keys: &Value) -> Router {
    let cache = Arc::new(CurveCache::new(8, Duration::from_secs(60)));
    let config = HttpConfig {
        gateway_secret: gateway_secret.map(str::to_owned),
        api_keys: Some(keys.to_string().parse().expect("valid keys")),
        allowed_hosts: Some(vec!["*".to_owned()]),
        ..HttpConfig::default()
    };
    build_router(&cache, &Arc::new(Semaphore::new(2)), config)
}

async fn post(app: &Router, header: (&str, &str), body: String) -> Response<Body> {
    let request = Request::post("/mcp")
        .header("host", "localhost")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream")
        .header(header.0, header.1)
        .body(Body::from(body))
        .expect("request");
    app.clone().oneshot(request).await.expect("response")
}

async fn json_body(response: Response<Body>) -> Value {
    let bytes = response.into_body().collect().await.expect("body");
    serde_json::from_slice(&bytes.to_bytes()).expect("JSON body")
}

fn list_tools() -> String {
    json!({ "jsonrpc": "2.0", "id": 1, "method": "tools/list" }).to_string()
}

fn call(tool: &str, arguments: &Value) -> String {
    json!({
        "jsonrpc": "2.0", "id": 7, "method": "tools/call",
        "params": { "name": tool, "arguments": arguments }
    })
    .to_string()
}

fn schedule() -> String {
    call(
        "execute_tool",
        &json!({ "name": "generate_schedule", "arguments": {} }),
    )
}

#[tokio::test]
async fn only_valid_keys_and_the_gateway_secret_are_admitted() {
    let app = app(
        Some("gateway"),
        &json!([key_entry("alice", "alice-key", 100, 100)]),
    );
    for (header, expected) in [
        (("authorization", "Bearer alice-key"), StatusCode::OK),
        (("authorization", "bearer alice-key"), StatusCode::OK),
        (("x-internal-gateway-secret", "gateway"), StatusCode::OK),
        (("authorization", "Bearer wrong"), StatusCode::UNAUTHORIZED),
        (("authorization", "Bearer "), StatusCode::UNAUTHORIZED),
        (
            ("authorization", "Basic alice-key"),
            StatusCode::UNAUTHORIZED,
        ),
        (
            ("authorization", "Bearer gateway"),
            StatusCode::UNAUTHORIZED,
        ),
        (
            ("x-internal-gateway-secret", "alice-key"),
            StatusCode::UNAUTHORIZED,
        ),
        (("x-other", "none"), StatusCode::UNAUTHORIZED),
    ] {
        let response = post(&app, header, list_tools()).await;
        assert_eq!(response.status(), expected, "{header:?}");
    }
}

#[tokio::test]
async fn an_empty_key_list_admits_nobody() {
    let response = post(
        &app(None, &json!([])),
        ("authorization", "Bearer x"),
        list_tools(),
    )
    .await;
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
}

#[tokio::test]
async fn daily_limit_counts_calculations_and_not_lookups() {
    let app = app(
        Some("gateway"),
        &json!([
            key_entry("alice", "alice-key", 100, 2),
            key_entry("bob", "bob-key", 100, 2)
        ]),
    );
    let alice = ("authorization", "Bearer alice-key");
    for body in [
        list_tools(),
        call("search_tools", &json!({ "query": "bond" })),
        call("describe_tool", &json!({ "name": "price_bond" })),
        schedule(),
        schedule(),
        list_tools(),
    ] {
        let response = post(&app, alice, body.clone()).await;
        assert_eq!(response.status(), StatusCode::OK, "{body}");
    }

    let refused = post(&app, alice, schedule()).await;
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    let retry_after: u64 = refused.headers()["retry-after"]
        .to_str()
        .expect("ASCII")
        .parse()
        .expect("seconds");
    assert!((1..=86_401).contains(&retry_after), "{retry_after}");
    let body = json_body(refused).await;
    assert_eq!(body["id"], 7);
    let message = body["error"]["message"].as_str().expect("message");
    assert!(message.contains("Daily limit of 2"), "{message}");

    // Downloads and bodies the limiter cannot read also count.
    let download = Request::get("/download/paths.csv")
        .header(alice.0, alice.1)
        .body(Body::empty())
        .expect("request");
    let download = app.clone().oneshot(download).await.expect("response");
    assert_eq!(download.status(), StatusCode::TOO_MANY_REQUESTS);
    let batch = format!("[{}]", schedule());
    assert_eq!(
        post(&app, alice, batch).await.status(),
        StatusCode::TOO_MANY_REQUESTS
    );

    // Others are unaffected.
    for header in [
        ("authorization", "Bearer bob-key"),
        ("x-internal-gateway-secret", "gateway"),
    ] {
        let response = post(&app, header, schedule()).await;
        assert_eq!(response.status(), StatusCode::OK, "{header:?}");
    }
}

#[tokio::test]
async fn per_minute_limit_counts_every_request() {
    let app = app(None, &json!([key_entry("alice", "alice-key", 2, 100)]));
    let alice = ("authorization", "Bearer alice-key");
    for _ in 0..2 {
        assert_eq!(
            post(&app, alice, list_tools()).await.status(),
            StatusCode::OK
        );
    }
    let refused = post(&app, alice, list_tools()).await;
    assert_eq!(refused.status(), StatusCode::TOO_MANY_REQUESTS);
    assert!(refused.headers().contains_key("retry-after"));
}

#[tokio::test]
async fn parallel_calculations_from_one_user_all_finish() {
    let app = app(None, &json!([key_entry("alice", "alice-key", 100, 100)]));
    let mut calls = tokio::task::JoinSet::new();
    for _ in 0..8 {
        let app = app.clone();
        calls.spawn(async move {
            post(&app, ("authorization", "Bearer alice-key"), schedule())
                .await
                .status()
        });
    }
    while let Some(status) = calls.join_next().await {
        assert_eq!(status.expect("call"), StatusCode::OK);
    }
}
