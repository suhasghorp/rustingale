//! Integration and JSON Schema contract tests for all 8 Rustingale MCP tools.

use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;

use axum::body::Body;
use axum::http::{Method, Request, StatusCode};
use http_body_util::BodyExt;
use serde_json::{Value, json};
use tokio::sync::Semaphore;
use tower::ServiceExt;

use rustingale_mcp::cache::CurveCache;
use rustingale_mcp::http::{HttpConfig, build_router};

fn test_app(config: HttpConfig) -> axum::Router {
    let cache = Arc::new(CurveCache::new(64, Duration::from_secs(300)));
    let sem = Arc::new(Semaphore::new(4));
    build_router(&cache, &sem, config)
}

async fn post_mcp(app: &axum::Router, body: Value, extra_headers: &[(&str, &str)]) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri("/mcp")
        .header("host", "localhost:8080")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");

    for &(k, v) in extra_headers {
        builder = builder.header(k, v);
    }

    let req = builder
        .body(Body::from(serde_json::to_vec(&body).expect("serialize JSON-RPC")))
        .expect("build request");

    let resp = app
        .clone()
        .oneshot(req)
        .await
        .expect("router oneshot");
    let status = resp.status();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("collect body")
        .to_bytes();

    let json = if bytes.is_empty() {
        Value::Null
    } else {
        serde_json::from_slice(&bytes).unwrap_or_else(|e| {
            panic!(
                "Expected JSON response (status {status}), got error {e}: {}",
                String::from_utf8_lossy(&bytes)
            )
        })
    };
    (status, json)
}

async fn call_tool(app: &axum::Router, id: u64, name: &str, arguments: Value) -> Value {
    let (status, resp) = post_mcp(
        app,
        json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "tools/call",
            "params": {
                "name": name,
                "arguments": arguments
            }
        }),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK, "HTTP status for {name}: {resp}");
    assert!(
        resp.get("error").is_none(),
        "Unexpected JSON-RPC protocol error for {name}: {resp}"
    );
    resp["result"].clone()
}

#[tokio::test]
async fn healthz_and_gateway_secret_guard() {
    let app = test_app(HttpConfig {
        gateway_secret: Some("super-secret-token".to_string()),
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
    });

    let health_req = Request::builder()
        .method(Method::GET)
        .uri("/healthz")
        .body(Body::empty())
        .expect("health request");
    let health_resp = app.clone().oneshot(health_req).await.expect("health oneshot");
    assert_eq!(health_resp.status(), StatusCode::OK);

    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    });

    // Missing secret -> 401
    let (status_unauth, _) = post_mcp(&app, list_req.clone(), &[]).await;
    assert_eq!(status_unauth, StatusCode::UNAUTHORIZED);

    // Wrong secret -> 401
    let (status_wrong, _) =
        post_mcp(&app, list_req.clone(), &[("x-internal-gateway-secret", "wrong")]).await;
    assert_eq!(status_wrong, StatusCode::UNAUTHORIZED);

    // Matching secret -> 200
    let (status_ok, body) = post_mcp(
        &app,
        list_req,
        &[("x-internal-gateway-secret", "super-secret-token")],
    )
    .await;
    assert_eq!(status_ok, StatusCode::OK);
    assert!(body["result"]["tools"].is_array());
}

#[tokio::test]
async fn all_eight_tools_enforce_input_and_output_json_schemas() {
    let app = test_app(HttpConfig {
        gateway_secret: None,
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
    });

    // 1. Initialize handshake
    let (init_status, init_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "contract-test", "version": "0.1.0" }
            }
        }),
        &[],
    )
    .await;
    assert_eq!(init_status, StatusCode::OK);
    assert_eq!(init_resp["result"]["serverInfo"]["name"], "rustingale-mcp");

    // 2. Discover tools and compile every inputSchema & outputSchema
    let (list_status, list_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/list",
            "params": {}
        }),
        &[],
    )
    .await;
    assert_eq!(list_status, StatusCode::OK);

    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("tools array");
    assert_eq!(tools.len(), 8, "Expected 8 MCP tools");

    let mut input_validators = HashMap::new();
    let mut output_validators = HashMap::new();

    for tool in tools {
        let name = tool["name"].as_str().expect("tool name").to_string();
        let input_schema = &tool["inputSchema"];
        let output_schema = &tool["outputSchema"];

        assert_eq!(
            input_schema["additionalProperties"],
            json!(false),
            "Tool {name} must forbid unknown input fields"
        );
        assert!(
            output_schema.is_object(),
            "Tool {name} must advertise an outputSchema"
        );

        let in_val = jsonschema::validator_for(input_schema)
            .unwrap_or_else(|e| panic!("Invalid inputSchema for {name}: {e}"));
        let out_val = jsonschema::validator_for(output_schema)
            .unwrap_or_else(|e| panic!("Invalid outputSchema for {name}: {e}"));

        input_validators.insert(name.clone(), in_val);
        output_validators.insert(name, out_val);
    }

    // Helper closure to validate input against inputSchema, execute tool, and validate output against outputSchema
    let assert_tool_contract = |name: &str, args: Value, result: Value| {
        assert!(
            input_validators[name].is_valid(&args),
            "Test args failed inputSchema for {name}"
        );
        assert_ne!(
            result["isError"],
            json!(true),
            "Tool {name} returned error: {result}"
        );
        let structured = &result["structuredContent"];
        assert!(
            structured.is_object(),
            "Tool {name} missing structuredContent: {result}"
        );
        if let Err(err) = output_validators[name].validate(structured) {
            panic!("Tool {name} output violated outputSchema: {err}\nOutput: {structured}");
        }
    };

    // Tool 1: generate_schedule
    let sched_args = json!({
        "effective_date": "2025-01-15",
        "termination_date": "2026-01-15",
        "tenor": "6M",
        "calendar": "TARGET",
        "convention": "ModifiedFollowing",
        "rule": "Backward"
    });
    let sched_res = call_tool(&app, 10, "generate_schedule", sched_args.clone()).await;
    assert_tool_contract("generate_schedule", sched_args, sched_res.clone());
    assert_eq!(sched_res["structuredContent"]["period_count"], json!(2));

    // Tool 2: bootstrap_yield_curve
    let yc_args = json!({
        "evaluation_date": "2025-01-15",
        "currency": "USD",
        "day_count": "Actual365Fixed",
        "interpolation": "LogLinearDiscount",
        "instruments": [
            { "type": "deposit", "tenor": "3M", "rate_decimal": 0.045 },
            { "type": "deposit", "tenor": "6M", "rate_decimal": 0.044 },
            { "type": "swap", "tenor": "2Y", "rate_decimal": 0.042 },
            { "type": "swap", "tenor": "5Y", "rate_decimal": 0.041 },
            { "type": "swap", "tenor": "10Y", "rate_decimal": 0.0425 }
        ],
        "output_tenors": ["3M", "1Y", "5Y", "10Y"]
    });
    let yc_res = call_tool(&app, 11, "bootstrap_yield_curve", yc_args.clone()).await;
    assert_tool_contract("bootstrap_yield_curve", yc_args, yc_res.clone());
    let curve_id = yc_res["structuredContent"]["curve_id"]
        .as_str()
        .expect("curve_id")
        .to_string();

    // Tool 3: price_bond (using cached curve_id from bootstrap_yield_curve)
    let bond_args = json!({
        "issue_date": "2025-01-15",
        "settlement_date": "2025-01-15",
        "maturity_date": "2030-01-15",
        "bond_type": "fixed",
        "coupon_rate_decimal": 0.045,
        "frequency": "Semiannual",
        "discount_curve": {
            "type": "cached",
            "curve_id": curve_id
        }
    });
    let bond_res = call_tool(&app, 12, "price_bond", bond_args.clone()).await;
    assert_tool_contract("price_bond", bond_args, bond_res);

    // Tool 4: price_interest_rate_swap (using cached discount_curve + inline flat projection_curve)
    let swap_args = json!({
        "swap_type": "payer",
        "notional": 1_000_000.0,
        "fixed_rate_decimal": 0.041,
        "schedule": {
            "effective_date": "2025-01-17",
            "termination_date": "2030-01-17",
            "currency": "USD"
        },
        "discount_curve": {
            "type": "cached",
            "curve_id": curve_id
        },
        "projection_curve": {
            "type": "flat",
            "evaluation_date": "2025-01-15",
            "rate_decimal": 0.042
        }
    });
    let swap_res = call_tool(&app, 13, "price_interest_rate_swap", swap_args.clone()).await;
    assert_tool_contract("price_interest_rate_swap", swap_args, swap_res);

    // Tool 5: bootstrap_credit_curve
    let cds_args = json!({
        "evaluation_date": "2025-01-15",
        "discount_curve": {
            "type": "flat",
            "evaluation_date": "2025-01-15",
            "rate_decimal": 0.04
        },
        "recovery_rate": 0.40,
        "cds_quotes": [
            { "tenor": "1Y", "spread_bps": 100.0 },
            { "tenor": "3Y", "spread_bps": 125.0 },
            { "tenor": "5Y", "spread_bps": 150.0 }
        ],
        "output_tenors": ["1Y", "3Y", "5Y"]
    });
    let cds_res = call_tool(&app, 14, "bootstrap_credit_curve", cds_args.clone()).await;
    assert_tool_contract("bootstrap_credit_curve", cds_args, cds_res);

    // Tool 6: price_vanilla_option (European + American)
    let opt_args = json!({
        "spot": 100.0,
        "strike": 100.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.05,
        "dividend_yield_decimal": 0.01,
        "vol_decimal": 0.20,
        "option_type": "call",
        "exercise": "european"
    });
    let opt_res = call_tool(&app, 15, "price_vanilla_option", opt_args.clone()).await;
    assert_tool_contract("price_vanilla_option", opt_args, opt_res.clone());
    let priced_npv = opt_res["structuredContent"]["npv"]
        .as_f64()
        .expect("option npv");

    // Tool 7: calculate_implied_vol (invert priced_npv back to ~0.20)
    let iv_args = json!({
        "market_price": priced_npv,
        "spot": 100.0,
        "strike": 100.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.05,
        "dividend_yield_decimal": 0.01,
        "option_type": "call",
        "exercise": "european"
    });
    let iv_res = call_tool(&app, 16, "calculate_implied_vol", iv_args.clone()).await;
    assert_tool_contract("calculate_implied_vol", iv_args, iv_res.clone());
    let iv = iv_res["structuredContent"]["implied_vol_decimal"]
        .as_f64()
        .expect("iv");
    assert!((iv - 0.20).abs() < 1e-4, "Expected IV ~0.20, got {iv}");

    // Tool 8: price_exotic_option (Barrier, Asian, Lookback)
    let barrier_args = json!({
        "spot": 100.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.05,
        "dividend_yield_decimal": 0.01,
        "vol_decimal": 0.20,
        "option_type": "call",
        "engine": "analytic",
        "spec": {
            "exotic_type": "barrier",
            "strike": 100.0,
            "barrier_type": "down_out",
            "barrier_level": 80.0,
            "rebate": 0.0
        }
    });
    let barrier_res = call_tool(&app, 17, "price_exotic_option", barrier_args.clone()).await;
    assert_tool_contract("price_exotic_option", barrier_args, barrier_res);

    let asian_args = json!({
        "spot": 100.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.05,
        "vol_decimal": 0.20,
        "option_type": "call",
        "engine": "monte_carlo",
        "num_paths": 2000,
        "spec": {
            "exotic_type": "asian",
            "strike": 100.0,
            "average_type": "arithmetic",
            "fixing_dates": ["2025-04-15", "2025-07-15", "2025-10-15", "2026-01-15"]
        }
    });
    let asian_res = call_tool(&app, 18, "price_exotic_option", asian_args.clone()).await;
    assert_tool_contract("price_exotic_option", asian_args, asian_res);

    let lookback_args = json!({
        "spot": 100.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.05,
        "dividend_yield_decimal": 0.01,
        "vol_decimal": 0.20,
        "option_type": "call",
        "engine": "analytic",
        "spec": {
            "exotic_type": "lookback",
            "style": "floating_strike"
        }
    });
    let lookback_res = call_tool(&app, 22, "price_exotic_option", lookback_args.clone()).await;
    assert_tool_contract("price_exotic_option", lookback_args, lookback_res);

    let american_args = json!({
        "spot": 36.0,
        "strike": 40.0,
        "evaluation_date": "2025-01-15",
        "expiry_date": "2026-01-15",
        "rate_decimal": 0.06,
        "dividend_yield_decimal": 0.0,
        "vol_decimal": 0.20,
        "option_type": "put",
        "exercise": "american"
    });
    let american_res = call_tool(&app, 23, "price_vanilla_option", american_args.clone()).await;
    assert_tool_contract("price_vanilla_option", american_args, american_res);

    // 3. Negative contract tests: unknown fields & out-of-range / domain violations
    let (_, unknown_field_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 19,
            "method": "tools/call",
            "params": {
                "name": "price_vanilla_option",
                "arguments": {
                    "spot": 100.0,
                    "strike": 100.0,
                    "evaluation_date": "2025-01-15",
                    "expiry_date": "2026-01-15",
                    "rate_decimal": 0.05,
                    "vol_decimal": 0.20,
                    "option_type": "call",
                    "hallucinated_extra_field": 123
                }
            }
        }),
        &[],
    )
    .await;
    assert!(
        unknown_field_resp.get("error").is_some()
            || unknown_field_resp["result"]["isError"] == json!(true),
        "Unknown field must be rejected: {unknown_field_resp}"
    );

    let out_of_range_res = call_tool(
        &app,
        20,
        "price_vanilla_option",
        json!({
            "spot": 100.0,
            "strike": 100.0,
            "evaluation_date": "2025-01-15",
            "expiry_date": "2026-01-15",
            "rate_decimal": 0.05,
            "vol_decimal": 99.0,
            "option_type": "call"
        }),
    )
    .await;
    assert_eq!(out_of_range_res["isError"], json!(true));

    let missing_curve_res = call_tool(
        &app,
        21,
        "price_bond",
        json!({
            "settlement_date": "2025-01-15",
            "maturity_date": "2030-01-15",
            "discount_curve": {
                "type": "cached",
                "curve_id": "00000000-0000-0000-0000-000000000000"
            }
        }),
    )
    .await;
    assert_eq!(missing_curve_res["isError"], json!(true));
}
