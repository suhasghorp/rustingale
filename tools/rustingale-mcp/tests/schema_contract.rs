//! Integration and JSON Schema contract tests for all 8 Rustingale MCP tools.

use std::collections::{BTreeSet, HashMap};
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
use rustingale_mcp::server::ToolExposureMode;

fn test_app(config: HttpConfig) -> axum::Router {
    let cache = Arc::new(CurveCache::new(64, Duration::from_secs(300)));
    let sem = Arc::new(Semaphore::new(4));
    build_router(&cache, &sem, config)
}

async fn post_mcp_at(
    app: &axum::Router,
    uri: &str,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri(uri)
        .header("host", "localhost:8080")
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");

    for &(k, v) in extra_headers {
        builder = builder.header(k, v);
    }

    let req = builder
        .body(Body::from(
            serde_json::to_vec(&body).expect("serialize JSON-RPC"),
        ))
        .expect("build request");

    let resp = app.clone().oneshot(req).await.expect("router oneshot");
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

async fn post_mcp(
    app: &axum::Router,
    body: Value,
    extra_headers: &[(&str, &str)],
) -> (StatusCode, Value) {
    post_mcp_at(app, "/mcp", body, extra_headers).await
}

async fn call_tool_at(
    app: &axum::Router,
    uri: &str,
    id: u64,
    name: &str,
    arguments: Value,
) -> Value {
    let (status, resp) = post_mcp_at(
        app,
        uri,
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

async fn call_tool(app: &axum::Router, id: u64, name: &str, arguments: Value) -> Value {
    call_tool_at(app, "/mcp", id, name, arguments).await
}

#[tokio::test]
async fn healthz_and_gateway_secret_guard() {
    let app = test_app(HttpConfig {
        gateway_secret: Some("super-secret-token".to_string()),
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
        tool_mode: ToolExposureMode::All,
        ..HttpConfig::default()
    });

    let health_req = Request::builder()
        .method(Method::GET)
        .uri("/healthz")
        .body(Body::empty())
        .expect("health request");
    let health_resp = app
        .clone()
        .oneshot(health_req)
        .await
        .expect("health oneshot");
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
    let (status_wrong, _) = post_mcp(
        &app,
        list_req.clone(),
        &[("x-internal-gateway-secret", "wrong")],
    )
    .await;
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
        tool_mode: ToolExposureMode::All,
        ..HttpConfig::default()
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
    assert_eq!(tools.len(), 9, "Expected 9 MCP tools");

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

#[tokio::test]
async fn lazy_mode_minimizes_tools_list_and_chains_search_describe_execute() {
    let app = test_app(HttpConfig {
        gateway_secret: None,
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
        tool_mode: ToolExposureMode::default(),
        ..HttpConfig::default()
    });

    let list_req = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/list",
        "params": {}
    });

    let (full_status, full_list) = post_mcp_at(&app, "/mcp/all", list_req.clone(), &[]).await;
    assert_eq!(full_status, StatusCode::OK);
    let full_bytes = serde_json::to_vec(&full_list["result"]["tools"])
        .expect("serialize full tools")
        .len();

    // Default `/mcp` endpoint now defaults to Lazy mode.
    let (lazy_status, lazy_list) = post_mcp_at(&app, "/mcp", list_req, &[]).await;
    assert_eq!(lazy_status, StatusCode::OK);
    let lazy_tools = lazy_list["result"]["tools"]
        .as_array()
        .expect("lazy tools array");
    let lazy_bytes = serde_json::to_vec(lazy_tools)
        .expect("serialize lazy tools")
        .len();

    assert_eq!(
        lazy_tools.len(),
        4,
        "Default /mcp (Lazy) endpoint must expose only get_market_data and 3 meta-tools"
    );
    assert!(
        lazy_bytes < full_bytes / 4,
        "Expected lazy tools payload ({lazy_bytes} B) to be <25% of full payload ({full_bytes} B)"
    );

    let lazy_names: BTreeSet<&str> = lazy_tools
        .iter()
        .map(|t| t["name"].as_str().expect("tool name"))
        .collect();
    assert_eq!(
        lazy_names,
        BTreeSet::from([
            "describe_tool",
            "execute_tool",
            "get_market_data",
            "search_tools"
        ])
    );

    for tool in lazy_tools {
        let name = tool["name"].as_str().expect("name");
        assert_eq!(
            tool["inputSchema"]["additionalProperties"],
            json!(false),
            "Meta-tool {name} must enforce deny_unknown_fields"
        );
        jsonschema::validator_for(&tool["inputSchema"])
            .unwrap_or_else(|e| panic!("Invalid inputSchema for {name}: {e}"));
        jsonschema::validator_for(&tool["outputSchema"])
            .unwrap_or_else(|e| panic!("Invalid outputSchema for {name}: {e}"));
    }

    // 1. Search for exotic pricing tools
    let search_res = call_tool_at(
        &app,
        "/mcp/lazy",
        2,
        "search_tools",
        json!({ "query": "barrier exotic" }),
    )
    .await;
    assert_ne!(search_res["isError"], json!(true));
    assert_eq!(
        search_res["structuredContent"]["total_catalog_tools"],
        json!(23)
    );
    let matches = search_res["structuredContent"]["matches"]
        .as_array()
        .expect("matches array");
    assert!(
        matches
            .iter()
            .any(|m| m["name"] == json!("price_exotic_option"))
    );

    // 2. Describe price_exotic_option on demand and compile its returned schemas
    let desc_res = call_tool_at(
        &app,
        "/mcp/lazy",
        3,
        "describe_tool",
        json!({ "name": "price_exotic_option" }),
    )
    .await;
    assert_ne!(desc_res["isError"], json!(true));
    let exotic_in = jsonschema::validator_for(&desc_res["structuredContent"]["input_schema"])
        .expect("valid input schema from describe_tool");
    let exotic_out = jsonschema::validator_for(&desc_res["structuredContent"]["output_schema"])
        .expect("valid output schema from describe_tool");

    // 3. Execute price_exotic_option via execute_tool
    let exotic_args = json!({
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
    assert!(exotic_in.is_valid(&exotic_args));
    let exec_res = call_tool_at(
        &app,
        "/mcp/lazy",
        4,
        "execute_tool",
        json!({
            "name": "price_exotic_option",
            "arguments": exotic_args
        }),
    )
    .await;
    assert_ne!(exec_res["isError"], json!(true), "exec error: {exec_res}");
    assert_eq!(
        exec_res["structuredContent"]["tool"],
        json!("price_exotic_option")
    );
    let result_payload = &exec_res["structuredContent"]["result"];
    assert!(exotic_out.is_valid(result_payload));
    assert!(
        result_payload["npv"].as_f64().expect("npv") > 0.0,
        "Expected positive barrier NPV"
    );

    // 4. Verify CurveCache works seamlessly across lazy execute_tool calls
    let yc_exec = call_tool_at(
        &app,
        "/mcp/lazy",
        5,
        "execute_tool",
        json!({
            "name": "bootstrap_yield_curve",
            "arguments": {
                "evaluation_date": "2025-01-15",
                "currency": "USD",
                "instruments": [
                    { "type": "deposit", "tenor": "3M", "rate_decimal": 0.045 },
                    { "type": "swap", "tenor": "2Y", "rate_decimal": 0.042 },
                    { "type": "swap", "tenor": "5Y", "rate_decimal": 0.041 }
                ],
                "output_tenors": ["1Y", "5Y"]
            }
        }),
    )
    .await;
    assert_ne!(yc_exec["isError"], json!(true), "yc error: {yc_exec}");
    let curve_id = yc_exec["structuredContent"]["result"]["curve_id"]
        .as_str()
        .expect("curve_id")
        .to_string();

    let bond_exec = call_tool_at(
        &app,
        "/mcp/lazy",
        6,
        "execute_tool",
        json!({
            "name": "price_bond",
            "arguments": {
                "issue_date": "2025-01-15",
                "settlement_date": "2025-01-15",
                "maturity_date": "2030-01-15",
                "bond_type": "fixed",
                "coupon_rate_decimal": 0.045,
                "discount_curve": {
                    "type": "cached",
                    "curve_id": curve_id
                }
            }
        }),
    )
    .await;
    assert_ne!(bond_exec["isError"], json!(true), "bond error: {bond_exec}");
    assert!(
        bond_exec["structuredContent"]["result"]["clean_price"]
            .as_f64()
            .is_some()
    );

    // 5. Negative checks for describe_tool / execute_tool
    let unknown_desc = call_tool_at(
        &app,
        "/mcp/lazy",
        7,
        "describe_tool",
        json!({ "name": "nonexistent_tool" }),
    )
    .await;
    assert_eq!(unknown_desc["isError"], json!(true));

    let bad_exec = call_tool_at(
        &app,
        "/mcp/lazy",
        8,
        "execute_tool",
        json!({
            "name": "price_vanilla_option",
            "arguments": { "spot": 100.0 }
        }),
    )
    .await;
    assert_eq!(bad_exec["isError"], json!(true));
}

#[tokio::test]
async fn hybrid_mode_exposes_core_four_plus_meta_tools() {
    let app = test_app(HttpConfig {
        gateway_secret: None,
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
        tool_mode: ToolExposureMode::All,
        ..HttpConfig::default()
    });

    let (status, list_resp) = post_mcp_at(
        &app,
        "/mcp/hybrid",
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/list",
            "params": {}
        }),
        &[],
    )
    .await;
    assert_eq!(status, StatusCode::OK);

    let tools = list_resp["result"]["tools"]
        .as_array()
        .expect("hybrid tools");
    let names: BTreeSet<&str> = tools
        .iter()
        .map(|t| t["name"].as_str().expect("name"))
        .collect();
    assert_eq!(
        names,
        BTreeSet::from([
            "bootstrap_yield_curve",
            "describe_tool",
            "execute_tool",
            "get_market_data",
            "price_bond",
            "price_interest_rate_swap",
            "price_vanilla_option",
            "search_tools",
        ])
    );

    // Core tool executes natively
    let vanilla_res = call_tool_at(
        &app,
        "/mcp/hybrid",
        2,
        "price_vanilla_option",
        json!({
            "spot": 100.0,
            "strike": 100.0,
            "evaluation_date": "2025-01-15",
            "expiry_date": "2026-01-15",
            "rate_decimal": 0.05,
            "vol_decimal": 0.20,
            "option_type": "call"
        }),
    )
    .await;
    assert_ne!(vanilla_res["isError"], json!(true));

    // Non-core tool executes via execute_tool
    let sched_res = call_tool_at(
        &app,
        "/mcp/hybrid",
        3,
        "execute_tool",
        json!({
            "name": "generate_schedule",
            "arguments": {
                "effective_date": "2025-01-15",
                "termination_date": "2026-01-15",
                "tenor": "6M"
            }
        }),
    )
    .await;
    assert_ne!(sched_res["isError"], json!(true));
    assert_eq!(
        sched_res["structuredContent"]["result"]["period_count"],
        json!(2)
    );
}

#[tokio::test]
async fn all_eleven_new_vol_and_option_tools_pass_schema_and_execution_contracts() {
    async fn run_contract(app: &axum::Router, id: u64, tool_name: &str, args: Value) -> Value {
        let desc = call_tool_at(
            app,
            "/mcp",
            id * 10,
            "describe_tool",
            json!({ "name": tool_name }),
        )
        .await;
        assert_ne!(
            desc["isError"],
            json!(true),
            "describe_tool({tool_name}): {desc}"
        );
        let in_val = jsonschema::validator_for(&desc["structuredContent"]["input_schema"])
            .unwrap_or_else(|e| panic!("Invalid input_schema for {tool_name}: {e}"));
        let out_val = jsonschema::validator_for(&desc["structuredContent"]["output_schema"])
            .unwrap_or_else(|e| panic!("Invalid output_schema for {tool_name}: {e}"));
        if let Err(err) = in_val.validate(&args) {
            panic!("Test args for {tool_name} failed input_schema: {err}\nArgs: {args}");
        }

        let exec = call_tool_at(
            app,
            "/mcp",
            id * 10 + 1,
            "execute_tool",
            json!({ "name": tool_name, "arguments": args }),
        )
        .await;
        assert_ne!(
            exec["isError"],
            json!(true),
            "execute_tool({tool_name}): {exec}"
        );
        let payload = exec["structuredContent"]["result"].clone();
        if let Err(err) = out_val.validate(&payload) {
            panic!("Output for {tool_name} failed output_schema: {err}\nOutput: {payload}");
        }
        payload
    }

    let app = test_app(HttpConfig {
        gateway_secret: None,
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
        tool_mode: ToolExposureMode::default(),
        ..HttpConfig::default()
    });

    // 1. evaluate_smile_section (SABR, No-Arb SABR, SVI, ZABR, Kahale, Calibrate SABR)
    for (idx, spec) in [
        json!({ "model": "sabr", "alpha": 0.03, "beta": 0.5, "nu": 0.4, "rho": -0.1 }),
        json!({ "model": "no_arb_sabr", "alpha": 0.03, "beta": 0.5, "nu": 0.4, "rho": -0.1 }),
        json!({ "model": "svi", "a": 0.04, "b": 0.1, "sigma": 0.1, "rho": -0.3, "m": 0.0 }),
        json!({ "model": "zabr", "alpha": 0.03, "beta": 0.5, "nu": 0.4, "rho": -0.1, "gamma": 1.0, "evaluation": "short_maturity_lognormal" }),
        json!({
            "model": "kahale",
            "strikes": [0.02, 0.03, 0.04, 0.05, 0.06],
            "vols": [0.28, 0.23, 0.20, 0.21, 0.24]
        }),
        json!({
            "model": "calibrate_sabr",
            "strikes": [0.02, 0.03, 0.04, 0.05, 0.06],
            "vols": [0.27, 0.23, 0.20, 0.19, 0.20],
            "fixed_beta": true,
            "initial_beta": 0.5
        }),
    ]
    .into_iter()
    .enumerate()
    {
        let out = run_contract(
            &app,
            100 + idx as u64,
            "evaluate_smile_section",
            json!({
                "time_to_expiry_years": 1.0,
                "forward": 0.04,
                "spec": spec,
                "query_strikes": [0.03, 0.04, 0.05]
            }),
        )
        .await;
        assert_eq!(out["points"].as_array().expect("points").len(), 3);
    }

    // 2. build_black_vol_surface (with Dupire local vol)
    let bvs = run_contract(
        &app,
        200,
        "build_black_vol_surface",
        json!({
            "evaluation_date": "2025-01-15",
            "expiry_dates": ["2025-07-15", "2026-01-15", "2027-01-15"],
            "strikes": [80.0, 100.0, 120.0],
            "vol_matrix": [
                [0.24, 0.23, 0.22],
                [0.20, 0.20, 0.20],
                [0.22, 0.215, 0.21]
            ],
            "spot": 100.0,
            "rate_decimal": 0.04,
            "dividend_yield_decimal": 0.01,
            "queries": [
                { "expiry_date": "2026-01-15", "strike": 100.0 },
                { "expiry_date": "2026-07-15", "strike": 95.0 }
            ]
        }),
    )
    .await;
    assert!(bvs["points"][0]["local_vol"].as_f64().is_some());

    // 3. calibrate_andreasen_huge_surface
    let ah = run_contract(
        &app,
        210,
        "calibrate_andreasen_huge_surface",
        json!({
            "evaluation_date": "2025-01-15",
            "spot": 100.0,
            "rate_decimal": 0.03,
            "dividend_yield_decimal": 0.01,
            "n_grid_points": 60,
            "quotes": [
                { "expiry_date": "2025-07-15", "strike": 90.0, "vol_decimal": 0.23 },
                { "expiry_date": "2025-07-15", "strike": 100.0, "vol_decimal": 0.20 },
                { "expiry_date": "2025-07-15", "strike": 110.0, "vol_decimal": 0.19 },
                { "expiry_date": "2026-01-15", "strike": 90.0, "vol_decimal": 0.225 },
                { "expiry_date": "2026-01-15", "strike": 100.0, "vol_decimal": 0.20 },
                { "expiry_date": "2026-01-15", "strike": 110.0, "vol_decimal": 0.195 }
            ],
            "queries": [
                { "expiry_date": "2026-01-15", "strike": 100.0 }
            ]
        }),
    )
    .await;
    assert!(ah["avg_error"].as_f64().expect("avg_error") < 0.05);

    // 4. evaluate_swaption_vol_surface (ATM matrix + SABR cube)
    let sw_vol = run_contract(
        &app,
        220,
        "evaluate_swaption_vol_surface",
        json!({
            "evaluation_date": "2025-01-15",
            "option_tenors": ["1Y", "2Y"],
            "swap_tenors": ["2Y", "5Y"],
            "atm_vol_matrix": [
                [0.25, 0.24],
                [0.23, 0.22]
            ],
            "sabr_cube": {
                "discount_curve": {
                    "type": "flat",
                    "evaluation_date": "2025-01-15",
                    "rate_decimal": 0.04
                },
                "strike_spreads": [-0.01, 0.0, 0.01],
                "vol_spreads_matrix": [
                    [0.02, 0.0, 0.015],
                    [0.018, 0.0, 0.012],
                    [0.015, 0.0, 0.01],
                    [0.014, 0.0, 0.01]
                ],
                "fixed_beta": 0.5
            },
            "queries": [
                { "option_tenor": "1Y", "swap_tenor": "5Y" }
            ]
        }),
    )
    .await;
    assert_eq!(sw_vol["sabr_cube_calibrated"], json!(true));

    // 5. strip_capfloor_vol
    let cf_vol = run_contract(
        &app,
        230,
        "strip_capfloor_vol",
        json!({
            "evaluation_date": "2025-01-15",
            "option_tenors": ["1Y", "2Y", "3Y"],
            "strikes": [0.02, 0.04, 0.06],
            "vol_matrix": [
                [0.24, 0.20, 0.22],
                [0.23, 0.195, 0.215],
                [0.22, 0.19, 0.21]
            ],
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2025-01-15",
                "rate_decimal": 0.04
            },
            "queries": [
                { "tenor": "1Y", "strike": 0.04 },
                { "tenor": "2Y", "strike": 0.04 }
            ]
        }),
    )
    .await;
    assert_eq!(cf_vol["optionlets_stripped"], json!(true));
    assert!(
        cf_vol["points"][0]["stripped_optionlet_vol"]
            .as_f64()
            .is_some()
    );

    // 6. price_stochastic_vol_option (Heston, Bates, JumpDiffusion, CEV, RoughHeston, SABR FD)
    for (idx, spec) in [
        json!({ "model": "heston", "v0": 0.04, "kappa": 1.5, "theta": 0.04, "sigma": 0.3, "rho": -0.6, "engine": "analytic" }),
        json!({ "model": "bates", "v0": 0.04, "kappa": 1.5, "theta": 0.04, "sigma": 0.3, "rho": -0.6, "lambda": 0.5, "nu": -0.05, "delta": 0.15, "engine": "analytic" }),
        json!({ "model": "jump_diffusion", "vol_decimal": 0.20, "jump_intensity": 0.5, "jump_mean": -0.05, "jump_vol": 0.15 }),
        json!({ "model": "cev", "alpha": 0.20, "beta": 0.85, "engine": "analytic" }),
        json!({ "model": "rough_heston", "v0": 0.04, "kappa": 1.5, "theta": 0.04, "sigma": 0.3, "rho": -0.6, "hurst": 0.12 }),
        json!({ "model": "sabr_fd", "alpha": 0.20, "beta": 0.5, "nu": 0.3, "rho": -0.2, "t_grid": 20, "f_grid": 80, "x_grid": 20 }),
    ]
    .into_iter()
    .enumerate()
    {
        let out = run_contract(
            &app,
            240 + idx as u64,
            "price_stochastic_vol_option",
            json!({
                "spot": 100.0,
                "strike": 100.0,
                "evaluation_date": "2025-01-15",
                "expiry_date": "2026-01-15",
                "rate_decimal": 0.04,
                "dividend_yield_decimal": 0.01,
                "option_type": "call",
                "spec": spec
            }),
        )
        .await;
        assert!(out["npv"].as_f64().expect("npv") > 0.0);
    }

    // 7. price_basket_option (Stulz, Deng-Li-Zhou, Choi, MC American)
    let two_assets = json!([
        { "spot": 100.0, "dividend_yield_decimal": 0.01, "vol_decimal": 0.20 },
        { "spot": 100.0, "dividend_yield_decimal": 0.02, "vol_decimal": 0.25 }
    ]);
    let corr2 = json!([[1.0, 0.5], [0.5, 1.0]]);
    for (idx, (payoff, exercise, engine, strike)) in [
        ("max", "european", "stulz", 100.0),
        ("spread", "european", "deng_li_zhou", 2.0),
        ("average", "european", "choi", 100.0),
        ("max", "american", "monte_carlo", 100.0),
    ]
    .into_iter()
    .enumerate()
    {
        let out = run_contract(
            &app,
            250 + idx as u64,
            "price_basket_option",
            json!({
                "evaluation_date": "2025-01-15",
                "expiry_date": "2026-01-15",
                "rate_decimal": 0.04,
                "option_type": "call",
                "exercise": exercise,
                "payoff_type": payoff,
                "strike": strike,
                "assets": two_assets,
                "correlation_matrix": corr2,
                "engine": engine,
                "num_paths": 1000,
                "time_steps": 10
            }),
        )
        .await;
        assert!(out["npv"].as_f64().expect("npv") > 0.0);
    }

    // 8. price_advanced_barrier_option (all 5 styles)
    for (idx, spec) in [
        json!({ "barrier_style": "double_barrier", "strike": 100.0, "barrier_type": "knock_out", "barrier_lo": 80.0, "barrier_hi": 130.0 }),
        json!({ "barrier_style": "soft_barrier", "strike": 100.0, "barrier_type": "down_out", "barrier_lo": 75.0, "barrier_hi": 85.0 }),
        json!({ "barrier_style": "partial_time_barrier", "strike": 100.0, "barrier_type": "down_out", "barrier_range": "start", "barrier_level": 80.0, "cover_event_date": "2025-07-15" }),
        json!({ "barrier_style": "two_asset_barrier", "strike": 100.0, "barrier_type": "down_out", "barrier_level": 80.0, "spot2": 100.0, "vol2_decimal": 0.25, "correlation": 0.4 }),
        json!({ "barrier_style": "binary_barrier", "strike": 100.0, "barrier_type": "up_in", "barrier_level": 115.0, "cash_payoff": 10.0, "payoff_style": "cash_or_nothing" }),
    ]
    .into_iter()
    .enumerate()
    {
        let out = run_contract(
            &app,
            260 + idx as u64,
            "price_advanced_barrier_option",
            json!({
                "spot": 100.0,
                "evaluation_date": "2025-01-15",
                "expiry_date": "2026-01-15",
                "rate_decimal": 0.04,
                "dividend_yield_decimal": 0.01,
                "vol_decimal": 0.20,
                "option_type": "call",
                "spec": spec
            }),
        )
        .await;
        assert!(out["npv"].as_f64().expect("npv") > 0.0);
    }

    // 9. price_multi_exotic_option (10 exotic structures)
    for (idx, spec) in [
        json!({ "exotic_style": "quanto", "spot": 100.0, "strike": 100.0, "rate_decimal": 0.04, "foreign_rate_decimal": 0.02, "vol_decimal": 0.20, "fx_vol_decimal": 0.12, "correlation": 0.3, "option_type": "call", "expiry_date": "2026-01-15" }),
        json!({ "exotic_style": "cliquet", "spot": 100.0, "moneyness": 1.0, "reset_dates": ["2025-04-15", "2025-07-15", "2025-10-15"], "rate_decimal": 0.04, "vol_decimal": 0.20, "option_type": "call", "expiry_date": "2026-01-15" }),
        json!({ "exotic_style": "forward_start", "spot": 100.0, "moneyness": 1.0, "reset_date": "2025-07-15", "expiry_date": "2026-01-15", "rate_decimal": 0.04, "vol_decimal": 0.20, "option_type": "call" }),
        json!({ "exotic_style": "simple_chooser", "spot": 100.0, "strike": 100.0, "choosing_date": "2025-07-15", "expiry_date": "2026-01-15", "rate_decimal": 0.04, "vol_decimal": 0.20 }),
        json!({ "exotic_style": "complex_chooser", "spot": 100.0, "call_strike": 105.0, "put_strike": 95.0, "choosing_date": "2025-07-15", "call_expiry_date": "2026-01-15", "put_expiry_date": "2026-04-15", "rate_decimal": 0.04, "vol_decimal": 0.20 }),
        json!({ "exotic_style": "compound", "spot": 100.0, "mother_type": "call", "mother_strike": 5.0, "mother_expiry_date": "2025-07-15", "daughter_type": "call", "daughter_strike": 100.0, "daughter_expiry_date": "2026-01-15", "rate_decimal": 0.04, "vol_decimal": 0.20 }),
        json!({ "exotic_style": "margrabe", "spot1": 100.0, "vol1_decimal": 0.20, "spot2": 100.0, "vol2_decimal": 0.25, "correlation": 0.4, "rate_decimal": 0.04, "expiry_date": "2026-01-15" }),
        json!({ "exotic_style": "two_asset_correlation", "spot1": 100.0, "strike1": 100.0, "vol1_decimal": 0.20, "spot2": 100.0, "strike2": 95.0, "vol2_decimal": 0.25, "correlation": 0.5, "rate_decimal": 0.04, "option_type": "call", "expiry_date": "2026-01-15" }),
        json!({ "exotic_style": "holder_extensible", "spot": 100.0, "strike": 100.0, "first_expiry_date": "2025-07-15", "second_strike": 105.0, "second_expiry_date": "2026-01-15", "extension_premium": 1.0, "rate_decimal": 0.04, "vol_decimal": 0.20, "option_type": "call" }),
        json!({ "exotic_style": "writer_extensible", "spot": 100.0, "strike": 100.0, "first_expiry_date": "2025-07-15", "second_strike": 105.0, "second_expiry_date": "2026-01-15", "rate_decimal": 0.04, "vol_decimal": 0.20, "option_type": "call" }),
    ]
    .into_iter()
    .enumerate()
    {
        let out = run_contract(
            &app,
            270 + idx as u64,
            "price_multi_exotic_option",
            json!({
                "evaluation_date": "2025-01-15",
                "spec": spec
            }),
        )
        .await;
        assert!(out["npv"].as_f64().expect("npv") > 0.0);
    }

    // 10. price_swaption (Black, Bachelier, Hull-White Tree Bermudan)
    for (idx, (ex_dates, model, vol, grid)) in [
        (json!(["2026-01-15"]), "black", Some(0.22), 20),
        (json!(["2026-01-15"]), "bachelier", Some(0.008), 20),
        (
            json!(["2026-01-15", "2027-01-15", "2028-01-15"]),
            "hull_white_tree",
            None,
            25,
        ),
    ]
    .into_iter()
    .enumerate()
    {
        let mut args = json!({
            "evaluation_date": "2025-01-15",
            "exercise_dates": ex_dates,
            "swap_start_date": "2026-01-19",
            "swap_maturity_date": "2031-01-19",
            "notional": 1_000_000.0,
            "fixed_rate_decimal": 0.04,
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2025-01-15",
                "rate_decimal": 0.04
            },
            "model": model,
            "grid_steps": grid
        });
        if let Some(v) = vol {
            args.as_object_mut()
                .expect("obj")
                .insert("vol_decimal".into(), json!(v));
        }
        let out = run_contract(&app, 290 + idx as u64, "price_swaption", args).await;
        assert!(out["npv"].as_f64().expect("npv") > 0.0);
    }

    // 11. price_capfloor (Black Cap + IV roundtrip, Bachelier Floor, Collar)
    let cap_out = run_contract(
        &app,
        300,
        "price_capfloor",
        json!({
            "evaluation_date": "2025-01-15",
            "start_date": "2025-01-17",
            "maturity_date": "2028-01-17",
            "notional": 1_000_000.0,
            "cap_floor_type": "cap",
            "cap_rate_decimal": 0.04,
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2025-01-15",
                "rate_decimal": 0.04
            },
            "vol_decimal": 0.22
        }),
    )
    .await;
    let cap_npv = cap_out["npv"].as_f64().expect("cap npv");
    assert!(cap_npv > 0.0);

    let iv_cap = run_contract(
        &app,
        301,
        "price_capfloor",
        json!({
            "evaluation_date": "2025-01-15",
            "start_date": "2025-01-17",
            "maturity_date": "2028-01-17",
            "notional": 1_000_000.0,
            "cap_floor_type": "cap",
            "cap_rate_decimal": 0.04,
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2025-01-15",
                "rate_decimal": 0.04
            },
            "vol_decimal": 0.15,
            "target_price": cap_npv
        }),
    )
    .await;
    let recovered_vol = iv_cap["implied_vol_decimal"].as_f64().expect("iv");
    assert!(
        (recovered_vol - 0.22).abs() < 1e-4,
        "Expected Cap IV ~0.22, got {recovered_vol}"
    );

    let collar_out = run_contract(
        &app,
        302,
        "price_capfloor",
        json!({
            "evaluation_date": "2025-01-15",
            "start_date": "2025-01-17",
            "maturity_date": "2028-01-17",
            "notional": 1_000_000.0,
            "cap_floor_type": "collar",
            "cap_rate_decimal": 0.05,
            "floor_rate_decimal": 0.03,
            "model": "bachelier",
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2025-01-15",
                "rate_decimal": 0.04
            },
            "vol_decimal": 0.008
        }),
    )
    .await;
    assert!(collar_out["optionlet_count"].as_u64().expect("count") > 0);
}

#[tokio::test]
async fn market_data_resources_list_read_and_feed_tools_end_to_end() {
    async fn read_json_resource(app: &axum::Router, id: u64, uri: &str) -> Value {
        let (status, resp) = post_mcp(
            app,
            json!({
                "jsonrpc": "2.0",
                "id": id,
                "method": "resources/read",
                "params": { "uri": uri }
            }),
            &[],
        )
        .await;
        assert_eq!(status, StatusCode::OK, "read_resource({uri}): {resp}");
        assert!(resp.get("error").is_none(), "read_resource error: {resp}");
        let contents = resp["result"]["contents"]
            .as_array()
            .expect("contents array");
        assert_eq!(contents.len(), 1);
        assert_eq!(contents[0]["mimeType"], json!("application/json"));
        let text = contents[0]["text"].as_str().expect("resource text");
        serde_json::from_str(text).expect("valid JSON resource payload")
    }

    let app = test_app(HttpConfig {
        gateway_secret: None,
        rate_limit_rpm: None,
        allowed_hosts: Some(vec!["*".to_string()]),
        tool_mode: ToolExposureMode::default(),
        ..HttpConfig::default()
    });

    // 1. Initialize advertises resources capability
    let (init_status, init_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "resource-test", "version": "0.1.0" }
            }
        }),
        &[],
    )
    .await;
    assert_eq!(init_status, StatusCode::OK);
    assert!(
        init_resp["result"]["capabilities"]["resources"].is_object(),
        "Server must advertise resources capability: {init_resp}"
    );

    // 2. List all 9 simulated market resources
    let (list_status, list_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "resources/list",
            "params": {}
        }),
        &[],
    )
    .await;
    assert_eq!(list_status, StatusCode::OK);
    let resources = list_resp["result"]["resources"]
        .as_array()
        .expect("resources array");
    assert_eq!(
        resources.len(),
        21,
        "Expected 10 embedded and 11 latest simulated market resources"
    );

    let mut uris = BTreeSet::new();
    for res in resources {
        assert_eq!(res["mimeType"], json!("application/json"));
        uris.insert(res["uri"].as_str().expect("uri").to_string());
    }
    assert!(uris.contains("rustingale://market-data/sofr-curve/normal"));
    assert!(uris.contains("rustingale://market-data/sofr-curve/inverted"));
    assert!(uris.contains("rustingale://market-data/treasury-curve/normal"));
    assert!(uris.contains("rustingale://market-data/equity-vol-surface/spx-sim"));
    assert!(uris.contains("rustingale://market-data/swaption-vol-cube/usd-sim"));
    assert!(uris.contains("rustingale://market-data/capfloor-vol-surface/usd-sim"));
    assert!(uris.contains("rustingale://market-data/credit-spreads/ig-corp"));
    assert!(uris.contains("rustingale://market-data/credit-spreads/hy-corp"));
    assert!(uris.contains("rustingale://market-data/multi-asset/equity-basket"));
    assert!(uris.contains("rustingale://market-data/historical-scenarios/multi-asset-sim"));

    // Unknown URI returns JSON-RPC error
    let (_, missing_resp) = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "resources/read",
            "params": { "uri": "rustingale://market-data/nonexistent" }
        }),
        &[],
    )
    .await;
    assert!(missing_resp.get("error").is_some());

    // 3. Read resources and feed directly into execute_tool to verify arbitrage-freedom
    let sofr_normal =
        read_json_resource(&app, 10, "rustingale://market-data/sofr-curve/normal").await;
    let yc_res = call_tool(
        &app,
        11,
        "execute_tool",
        json!({
            "name": "bootstrap_yield_curve",
            "arguments": sofr_normal["bootstrap_yield_curve"]
        }),
    )
    .await;
    assert_ne!(yc_res["isError"], json!(true), "sofr normal yc: {yc_res}");
    let curve_id = yc_res["structuredContent"]["result"]["curve_id"]
        .as_str()
        .expect("curve_id")
        .to_string();

    let sofr_inv =
        read_json_resource(&app, 12, "rustingale://market-data/sofr-curve/inverted").await;
    let inv_res = call_tool(
        &app,
        13,
        "execute_tool",
        json!({
            "name": "bootstrap_yield_curve",
            "arguments": sofr_inv["bootstrap_yield_curve"]
        }),
    )
    .await;
    assert_ne!(
        inv_res["isError"],
        json!(true),
        "sofr inverted yc: {inv_res}"
    );

    let treasury =
        read_json_resource(&app, 14, "rustingale://market-data/treasury-curve/normal").await;
    let mut bond_args = treasury["benchmark_bonds"][1].clone();
    bond_args.as_object_mut().expect("obj").insert(
        "discount_curve".into(),
        json!({ "type": "cached", "curve_id": curve_id }),
    );
    let bond_res = call_tool(
        &app,
        15,
        "execute_tool",
        json!({
            "name": "price_bond",
            "arguments": bond_args
        }),
    )
    .await;
    assert_ne!(
        bond_res["isError"],
        json!(true),
        "treasury bond: {bond_res}"
    );

    let ig_credit =
        read_json_resource(&app, 16, "rustingale://market-data/credit-spreads/ig-corp").await;
    let ig_res = call_tool(
        &app,
        17,
        "execute_tool",
        json!({
            "name": "bootstrap_credit_curve",
            "arguments": ig_credit["bootstrap_credit_curve"]
        }),
    )
    .await;
    assert_ne!(ig_res["isError"], json!(true), "ig credit: {ig_res}");

    let hy_credit =
        read_json_resource(&app, 18, "rustingale://market-data/credit-spreads/hy-corp").await;
    let hy_res = call_tool(
        &app,
        19,
        "execute_tool",
        json!({
            "name": "bootstrap_credit_curve",
            "arguments": hy_credit["bootstrap_credit_curve"]
        }),
    )
    .await;
    assert_ne!(hy_res["isError"], json!(true), "hy credit: {hy_res}");

    let eq_vol = read_json_resource(
        &app,
        20,
        "rustingale://market-data/equity-vol-surface/spx-sim",
    )
    .await;
    let bvs_res = call_tool(
        &app,
        21,
        "execute_tool",
        json!({
            "name": "build_black_vol_surface",
            "arguments": eq_vol["build_black_vol_surface"]
        }),
    )
    .await;
    assert_ne!(
        bvs_res["isError"],
        json!(true),
        "spx black vol surface: {bvs_res}"
    );
    assert!(
        bvs_res["structuredContent"]["result"]["points"][1]["local_vol"]
            .as_f64()
            .expect("dupire local_vol")
            > 0.0
    );

    let ah_res = call_tool(
        &app,
        22,
        "execute_tool",
        json!({
            "name": "calibrate_andreasen_huge_surface",
            "arguments": eq_vol["calibrate_andreasen_huge_surface"]
        }),
    )
    .await;
    assert_ne!(
        ah_res["isError"],
        json!(true),
        "spx andreasen-huge: {ah_res}"
    );
    assert!(
        ah_res["structuredContent"]["result"]["avg_error"]
            .as_f64()
            .expect("avg_error")
            < 0.05
    );

    let sw_cube = read_json_resource(
        &app,
        23,
        "rustingale://market-data/swaption-vol-cube/usd-sim",
    )
    .await;
    let sw_res = call_tool(
        &app,
        24,
        "execute_tool",
        json!({
            "name": "evaluate_swaption_vol_surface",
            "arguments": sw_cube["evaluate_swaption_vol_surface"]
        }),
    )
    .await;
    assert_ne!(
        sw_res["isError"],
        json!(true),
        "swaption vol cube: {sw_res}"
    );

    let cf_surf = read_json_resource(
        &app,
        25,
        "rustingale://market-data/capfloor-vol-surface/usd-sim",
    )
    .await;
    let cf_res = call_tool(
        &app,
        26,
        "execute_tool",
        json!({
            "name": "strip_capfloor_vol",
            "arguments": cf_surf["strip_capfloor_vol"]
        }),
    )
    .await;
    assert_ne!(cf_res["isError"], json!(true), "capfloor strip: {cf_res}");
    assert_eq!(
        cf_res["structuredContent"]["result"]["optionlets_stripped"],
        json!(true)
    );

    let basket = read_json_resource(
        &app,
        27,
        "rustingale://market-data/multi-asset/equity-basket",
    )
    .await;
    let basket_res = call_tool(
        &app,
        28,
        "execute_tool",
        json!({
            "name": "price_basket_option",
            "arguments": basket["price_basket_option"]
        }),
    )
    .await;
    assert_ne!(basket_res["isError"], json!(true), "basket: {basket_res}");
}

#[tokio::test]
async fn test_compute_portfolio_xva_contract_and_path_dependent_portfolio() {
    let app = test_app(HttpConfig::default());
    let _init = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "xva-test", "version": "1.0.0" }
            }
        }),
        &[],
    )
    .await;

    // 1. Discover `compute_portfolio_xva` via search_tools
    let search_res = call_tool(
        &app,
        2,
        "search_tools",
        json!({ "query": "epe ene cva portfolio", "category": "xva" }),
    )
    .await;
    assert_ne!(search_res["isError"], json!(true), "search: {search_res}");
    assert_eq!(
        search_res["structuredContent"]["total_catalog_tools"],
        json!(23)
    );
    let matches = search_res["structuredContent"]["matches"]
        .as_array()
        .expect("matches array");
    assert!(
        matches
            .iter()
            .any(|m| m["name"] == json!("compute_portfolio_xva")),
        "compute_portfolio_xva missing from search results: {matches:?}"
    );

    // 2. Describe and compile JSON Schemas
    let desc_res = call_tool(
        &app,
        3,
        "describe_tool",
        json!({ "name": "compute_portfolio_xva" }),
    )
    .await;
    assert_ne!(desc_res["isError"], json!(true), "describe: {desc_res}");
    let xva_in = jsonschema::validator_for(&desc_res["structuredContent"]["input_schema"])
        .expect("valid input schema");
    let xva_out = jsonschema::validator_for(&desc_res["structuredContent"]["output_schema"])
        .expect("valid output schema");

    // 3. Execute multi-asset portfolio containing vanilla + path-dependent instruments
    let xva_args = json!({
        "evaluation_date": "2025-01-15",
        "base_currency": "USD",
        "curves": [
            {
                "currency": "USD",
                "discount_curve": {
                    "type": "flat",
                    "evaluation_date": "2025-01-15",
                    "rate_decimal": 0.04
                },
                "lgm_sigma": 0.012,
                "lgm_kappa": 0.02
            },
            {
                "currency": "EUR",
                "discount_curve": {
                    "type": "flat",
                    "evaluation_date": "2025-01-15",
                    "rate_decimal": 0.025
                },
                "lgm_sigma": 0.01,
                "lgm_kappa": 0.02,
                "fx_spot": 1.10,
                "fx_vol": 0.12
            }
        ],
        "equities": [
            {
                "underlying_id": "SPX",
                "currency": "USD",
                "spot": 100.0,
                "volatility": 0.25,
                "dividend_yield": 0.015
            }
        ],
        "correlations": [
            {
                "factor_a": { "kind": "ir", "id": "USD" },
                "factor_b": { "kind": "fx", "id": "EUR" },
                "correlation": -0.25
            },
            {
                "factor_a": { "kind": "ir", "id": "USD" },
                "factor_b": { "kind": "eq", "id": "SPX" },
                "correlation": 0.15
            }
        ],
        "counterparty_credit": {
            "type": "flat_hazard",
            "hazard_rate_decimal": 0.02,
            "recovery_rate": 0.40
        },
        "own_credit": {
            "type": "flat_spread",
            "spread_bps": 100.0,
            "recovery_rate": 0.40
        },
        "grid_tenor": "6M",
        "num_paths": 100,
        "seed": 42,
        "pfe_quantile": 0.95,
        "netting_enabled": true,
        "trades": [
            {
                "trade_id": "USD_SWAP_5Y",
                "instrument": {
                    "instrument_type": "interest_rate_swap",
                    "currency": "USD",
                    "side": "payer",
                    "notional": 1000000.0,
                    "fixed_rate": 0.04,
                    "maturity_date": "2030-01-15"
                }
            },
            {
                "trade_id": "EUR_FX_FWD_2Y",
                "instrument": {
                    "instrument_type": "fx_forward",
                    "foreign_currency": "EUR",
                    "side": "buy_foreign",
                    "foreign_notional": 500000.0,
                    "strike": 1.12,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "EUR_FX_CALL_2Y",
                "instrument": {
                    "instrument_type": "fx_option",
                    "foreign_currency": "EUR",
                    "option_type": "call",
                    "position": "short",
                    "foreign_notional": 400000.0,
                    "strike": 1.10,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "SPX_VANILLA_CALL",
                "instrument": {
                    "instrument_type": "european_equity_option",
                    "underlying_id": "SPX",
                    "option_type": "call",
                    "position": "long",
                    "quantity": 1000.0,
                    "strike": 100.0,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "SPX_BARRIER_UPOUT",
                "instrument": {
                    "instrument_type": "barrier_equity_option",
                    "underlying_id": "SPX",
                    "option_type": "call",
                    "position": "long",
                    "barrier_type": "up_out",
                    "quantity": 1000.0,
                    "strike": 95.0,
                    "barrier_level": 135.0,
                    "rebate": 2.0,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "SPX_ASIAN_ARITH",
                "instrument": {
                    "instrument_type": "asian_equity_option",
                    "underlying_id": "SPX",
                    "option_type": "call",
                    "position": "long",
                    "average_type": "arithmetic",
                    "quantity": 1000.0,
                    "strike": 100.0,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "SPX_LOOKBACK_FIXED",
                "instrument": {
                    "instrument_type": "lookback_equity_option",
                    "underlying_id": "SPX",
                    "option_type": "call",
                    "position": "long",
                    "style": "fixed_strike",
                    "quantity": 500.0,
                    "strike": 100.0,
                    "maturity_date": "2027-01-15"
                }
            },
            {
                "trade_id": "USD_BERMUDAN_SWAPTION",
                "instrument": {
                    "instrument_type": "bermudan_swaption",
                    "currency": "USD",
                    "swap_side": "payer",
                    "position": "long",
                    "notional": 1000000.0,
                    "fixed_rate": 0.04,
                    "exercise_dates": ["2026-01-15", "2027-01-15", "2028-01-15"],
                    "maturity_date": "2030-01-15",
                    "settlement": "physical"
                }
            }
        ]
    });
    assert!(xva_in.validate(&xva_args).is_ok(), "input schema invalid");

    let exec_res = call_tool(
        &app,
        4,
        "execute_tool",
        json!({ "name": "compute_portfolio_xva", "arguments": xva_args }),
    )
    .await;
    assert_ne!(exec_res["isError"], json!(true), "xva exec error: {exec_res}");

    let out = &exec_res["structuredContent"]["result"];
    assert!(
        xva_out.validate(out).is_ok(),
        "output schema validation failed: {out}"
    );

    let cva = out["cva"].as_f64().expect("cva");
    let dva = out["dva"].as_f64().expect("dva");
    let bcva = out["bilateral_cva"].as_f64().expect("bilateral_cva");
    let peak_epe = out["peak_epe"].as_f64().expect("peak_epe");
    let peak_ene = out["peak_ene"].as_f64().expect("peak_ene");
    let peak_pfe = out["peak_pfe"].as_f64().expect("peak_pfe");
    let sum_cva = out["sum_standalone_cva"].as_f64().expect("sum_standalone_cva");
    assert!(cva > 0.0, "expected positive CVA, got {cva}");
    assert!(dva > 0.0, "expected positive DVA, got {dva}");
    assert!((bcva - (cva - dva)).abs() < 1e-6);
    assert!(peak_epe > 0.0 && peak_ene > 0.0 && peak_pfe >= peak_epe);
    assert!(
        cva <= sum_cva + 1e-9,
        "netted CVA ({cva}) cannot exceed sum of standalone CVAs ({sum_cva})"
    );
    assert_eq!(out["trade_summaries"].as_array().expect("summaries").len(), 8);

    // 4. Error handling: unknown equity underlying returns tool error cleanly
    let bad_res = call_tool(
        &app,
        5,
        "execute_tool",
        json!({
            "name": "compute_portfolio_xva",
            "arguments": {
                "evaluation_date": "2025-01-15",
                "curves": [{
                    "currency": "USD",
                    "discount_curve": {
                        "type": "flat",
                        "evaluation_date": "2025-01-15",
                        "rate_decimal": 0.04
                    }
                }],
                "counterparty_credit": {
                    "type": "flat_hazard",
                    "hazard_rate_decimal": 0.02,
                    "recovery_rate": 0.4
                },
                "trades": [{
                    "trade_id": "BAD_EQ",
                    "instrument": {
                        "instrument_type": "barrier_equity_option",
                        "underlying_id": "MISSING",
                        "option_type": "call",
                        "barrier_type": "up_out",
                        "quantity": 10.0,
                        "strike": 100.0,
                        "barrier_level": 120.0,
                        "maturity_date": "2026-01-15"
                    }
                }]
            }
        }),
    )
    .await;
    assert_eq!(bad_res["isError"], json!(true));
}

#[tokio::test]
async fn test_compute_historical_var_contract_and_multi_asset_book() {
    let app = test_app(HttpConfig::default());
    let _init = post_mcp(
        &app,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-11-25",
                "capabilities": {},
                "clientInfo": { "name": "histvar-test", "version": "1.0.0" }
            }
        }),
        &[],
    )
    .await;

    // 1. Discover `compute_historical_var` via search_tools
    let search_res = call_tool(
        &app,
        2,
        "search_tools",
        json!({ "query": "historical var expected shortfall", "category": "market_risk" }),
    )
    .await;
    assert_ne!(search_res["isError"], json!(true), "search: {search_res}");
    assert_eq!(
        search_res["structuredContent"]["total_catalog_tools"],
        json!(23)
    );
    let matches = search_res["structuredContent"]["matches"]
        .as_array()
        .expect("matches array");
    assert!(
        matches
            .iter()
            .any(|m| m["name"] == json!("compute_historical_var")),
        "compute_historical_var missing from search: {matches:?}"
    );

    // 2. Describe and compile JSON Schemas
    let desc_res = call_tool(
        &app,
        3,
        "describe_tool",
        json!({ "name": "compute_historical_var" }),
    )
    .await;
    assert_ne!(desc_res["isError"], json!(true), "describe: {desc_res}");
    let var_in = jsonschema::validator_for(&desc_res["structuredContent"]["input_schema"])
        .expect("valid input schema");
    let var_out = jsonschema::validator_for(&desc_res["structuredContent"]["output_schema"])
        .expect("valid output schema");

    // 3. Execute Clean Historical VaR on multi-asset linear + non-linear portfolio
    let trades_json = json!([
        {
            "trade_id": "USD_IRS_5Y",
            "instrument": {
                "instrument_type": "interest_rate_swap",
                "currency": "USD",
                "side": "payer",
                "notional": 2000000.0,
                "fixed_rate": 0.04,
                "maturity_date": "2030-01-15"
            }
        },
        {
            "trade_id": "XCCY_EUR_USD_5Y",
            "instrument": {
                "instrument_type": "cross_currency_swap",
                "pay_currency": "EUR",
                "pay_notional": 1000000.0,
                "receive_currency": "USD",
                "receive_notional": 1100000.0,
                "maturity_date": "2030-01-15",
                "notional_exchange": true
            }
        },
        {
            "trade_id": "FXFWD_EUR_2Y",
            "instrument": {
                "instrument_type": "fx_forward",
                "foreign_currency": "EUR",
                "side": "buy_foreign",
                "foreign_notional": 500000.0,
                "strike": 1.12,
                "maturity_date": "2027-01-15"
            }
        },
        {
            "trade_id": "FXOPT_EUR_CALL",
            "instrument": {
                "instrument_type": "fx_option",
                "foreign_currency": "EUR",
                "option_type": "call",
                "position": "long",
                "foreign_notional": 400000.0,
                "strike": 1.14,
                "fx_vol": 0.12,
                "maturity_date": "2026-07-15"
            }
        },
        {
            "trade_id": "USD_CORP_BOND_5Y",
            "instrument": {
                "instrument_type": "fixed_rate_bond",
                "currency": "USD",
                "face_amount": 1000000.0,
                "coupon_rate": 0.05,
                "maturity_date": "2030-01-15",
                "credit_spread": 0.012
            }
        },
        {
            "trade_id": "SPX_VANILLA_CALL",
            "instrument": {
                "instrument_type": "european_equity_option",
                "underlying_id": "SPX",
                "currency": "USD",
                "option_type": "call",
                "position": "long",
                "quantity": 1000.0,
                "strike": 100.0,
                "maturity_date": "2026-07-15"
            }
        },
        {
            "trade_id": "SPX_BARRIER_UPOUT",
            "instrument": {
                "instrument_type": "barrier_equity_option",
                "underlying_id": "SPX",
                "currency": "USD",
                "option_type": "call",
                "position": "long",
                "barrier_type": "up_out",
                "quantity": 1000.0,
                "strike": 95.0,
                "barrier_level": 135.0,
                "rebate": 2.0,
                "maturity_date": "2026-07-15"
            }
        },
        {
            "trade_id": "SPX_ASIAN_ARITH",
            "instrument": {
                "instrument_type": "asian_equity_option",
                "underlying_id": "SPX",
                "currency": "USD",
                "option_type": "call",
                "position": "long",
                "average_type": "arithmetic",
                "quantity": 1000.0,
                "strike": 98.0,
                "maturity_date": "2026-07-15"
            }
        },
        {
            "trade_id": "SPX_LOOKBACK_FIXED",
            "instrument": {
                "instrument_type": "lookback_equity_option",
                "underlying_id": "SPX",
                "currency": "USD",
                "option_type": "call",
                "position": "long",
                "style": "fixed_strike",
                "quantity": 500.0,
                "strike": 100.0,
                "maturity_date": "2026-07-15"
            }
        }
    ]);

    let clean_args = json!({
        "evaluation_date": "2025-01-15",
        "base_currency": "USD",
        "scenarios": {
            "type": "embedded_resource",
            "resource_id": "historical-scenarios/multi-asset-sim"
        },
        "mpor_days": 10,
        "overlapping": true,
        "mpor_calendar": "UnitedStates",
        "include_expected_shortfall": true,
        "include_theta": false,
        "include_period_cashflows": false,
        "include_risk_class_breakdown": true,
        "include_risk_factor_breakdown": true,
        "equity_dividend_yields": { "SPX": 0.015 },
        "trades": trades_json
    });
    assert!(var_in.validate(&clean_args).is_ok(), "clean input schema invalid");

    let clean_res = call_tool(
        &app,
        4,
        "execute_tool",
        json!({ "name": "compute_historical_var", "arguments": clean_args }),
    )
    .await;
    assert_ne!(clean_res["isError"], json!(true), "clean histvar err: {clean_res}");

    let out = &clean_res["structuredContent"]["result"];
    assert!(var_out.validate(out).is_ok(), "output schema invalid: {out}");
    assert_eq!(out["pnl_mode"], json!("clean"));
    let n_win = out["num_windows"].as_u64().expect("num_windows");
    assert!(n_win > 200, "expected >200 rolling windows, got {n_win}");

    let var95 = out["var_95"].as_f64().expect("var_95");
    let var99 = out["var_99"].as_f64().expect("var_99");
    let es99 = out["es_99"].as_f64().expect("es_99");
    assert!(var95 > 0.0, "expected positive 95% VaR: {var95}");
    assert!(var99 >= var95, "expected var99 ({var99}) >= var95 ({var95})");
    assert!(es99 >= var99, "expected es99 ({es99}) >= var99 ({var99})");

    assert_eq!(out["trade_summaries"].as_array().expect("trades").len(), 9);
    let rc_rows = out["risk_class_breakdown"].as_array().expect("rc rows");
    assert!(rc_rows.iter().any(|r| r["risk_class"] == json!("All")));
    assert!(rc_rows.iter().any(|r| r["risk_class"] == json!("InterestRate")));
    assert!(rc_rows.iter().any(|r| r["risk_class"] == json!("FX")));
    assert!(rc_rows.iter().any(|r| r["risk_class"] == json!("Equity")));
    let attr_len = out["worst_window_factor_attribution"].as_array().expect("attr").len();
    assert!(attr_len > 0, "expected non-empty worst_window_factor_attribution");

    // 4. Dirty P&L mode (include_theta + include_period_cashflows)
    let dirty_args = json!({
        "evaluation_date": "2025-01-15",
        "base_currency": "USD",
        "scenarios": {
            "type": "embedded_resource",
            "resource_id": "historical-scenarios/multi-asset-sim"
        },
        "mpor_days": 10,
        "overlapping": true,
        "include_theta": true,
        "include_period_cashflows": true,
        "include_risk_class_breakdown": false,
        "include_risk_factor_breakdown": false,
        "trades": [trades_json[0], trades_json[1], trades_json[2]]
    });
    let dirty_res = call_tool(
        &app,
        5,
        "execute_tool",
        json!({ "name": "compute_historical_var", "arguments": dirty_args }),
    )
    .await;
    assert_ne!(dirty_res["isError"], json!(true), "dirty histvar err: {dirty_res}");
    assert_eq!(dirty_res["structuredContent"]["result"]["pnl_mode"], json!("dirty"));

    // 5. Invalid scenario resource returns clean tool error
    let bad_res = call_tool(
        &app,
        6,
        "execute_tool",
        json!({
            "name": "compute_historical_var",
            "arguments": {
                "evaluation_date": "2025-01-15",
                "scenarios": { "type": "embedded_resource", "resource_id": "does-not-exist" },
                "trades": [trades_json[0]]
            }
        }),
    )
    .await;
    assert_eq!(bad_res["isError"], json!(true));
}

#[tokio::test]
async fn daily_market_data_is_served_by_tool_and_resource() {
    async fn read_resource(app: &axum::Router, uri: &str) -> Value {
        let request = json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "resources/read",
            "params": { "uri": uri }
        });
        post_mcp(app, request, &[]).await.1
    }

    let app = test_app(HttpConfig {
        allowed_hosts: Some(vec!["*".to_string()]),
        ..HttpConfig::default()
    });

    let latest = call_tool(&app, 2, "get_market_data", json!({ "dataset": "sofr_curve" })).await;
    assert_ne!(latest["isError"], json!(true), "{latest}");
    let latest = &latest["structuredContent"];
    assert_eq!(latest["simulated"], json!(true));
    let day = latest["market_date"].as_str().expect("market_date");
    assert_eq!(
        latest["data"]["bootstrap_yield_curve"]["evaluation_date"],
        json!(day)
    );

    // Asking for the same day by date, and through the resource URI, gives the same data.
    let dated = call_tool(
        &app,
        3,
        "get_market_data",
        json!({ "dataset": "sofr_curve", "date": day }),
    )
    .await;
    assert_eq!(dated["structuredContent"]["data"], latest["data"]);
    let uri = format!("rustingale://market-data/{day}/sofr-curve");
    let resource = read_resource(&app, &uri).await;
    let text = resource["result"]["contents"][0]["text"]
        .as_str()
        .unwrap_or_else(|| panic!("resource text: {resource}"));
    let parsed: Value = serde_json::from_str(text).expect("JSON payload");
    assert_eq!(parsed, latest["data"]);

    // The payload prices as is.
    let priced = call_tool(
        &app,
        4,
        "execute_tool",
        json!({
            "name": "bootstrap_yield_curve",
            "arguments": latest["data"]["bootstrap_yield_curve"]
        }),
    )
    .await;
    assert_ne!(priced["isError"], json!(true), "{priced}");

    let future = call_tool(
        &app,
        5,
        "get_market_data",
        json!({ "dataset": "fx_rates", "date": "2999-01-04" }),
    )
    .await;
    assert_eq!(future["isError"], json!(true));
    for uri in [
        "rustingale://market-data/2999-01-04/fx-rates",
        "rustingale://market-data/latest/unknown",
        "rustingale://market-data/not-a-date/fx-rates",
    ] {
        assert!(read_resource(&app, uri).await.get("error").is_some(), "{uri}");
    }
}

#[tokio::test]
async fn historical_var_runs_on_the_daily_simulated_history() {
    let app = test_app(HttpConfig {
        allowed_hosts: Some(vec!["*".to_string()]),
        ..HttpConfig::default()
    });
    let var = async |id: u64, arguments: &Value| {
        call_tool(
            &app,
            id,
            "execute_tool",
            json!({ "name": "compute_historical_var", "arguments": arguments }),
        )
        .await
    };

    let res = call_tool(
        &app,
        1,
        "get_market_data",
        json!({ "dataset": "historical_scenarios" }),
    )
    .await;
    assert_ne!(res["isError"], json!(true), "{res}");
    assert!(
        res["structuredContent"].to_string().len() < 2_000,
        "the history itself must not be returned to the model"
    );
    let mut arguments = res["structuredContent"]["data"]["compute_historical_var"].clone();
    arguments["trades"] = json!([
        {
            "trade_id": "SPX_CALL",
            "instrument": {
                "instrument_type": "european_equity_option",
                "underlying_id": "SPX",
                "currency": "USD",
                "option_type": "call",
                "position": "long",
                "quantity": 1000.0,
                "strike": 110.0,
                "maturity_date": "2035-01-15"
            }
        },
        {
            "trade_id": "EUR_FORWARD",
            "instrument": {
                "instrument_type": "fx_forward",
                "foreign_currency": "EUR",
                "side": "buy_foreign",
                "foreign_notional": 500_000.0,
                "strike": 1.10,
                "maturity_date": "2035-01-15"
            }
        }
    ]);

    let by_date = var(2, &arguments).await;
    assert_ne!(by_date["isError"], json!(true), "{by_date}");
    let out = &by_date["structuredContent"]["result"];
    assert!(out["num_windows"].as_u64().expect("windows") > 250, "{out}");
    let var_95 = out["var_95"].as_f64().expect("var_95");
    let var_99 = out["var_99"].as_f64().expect("var_99");
    assert!(0.0 < var_95 && var_95 <= var_99);

    let mut latest = arguments.clone();
    latest["scenarios"]["resource_id"] = json!("latest/historical-scenarios");
    let by_latest = var(3, &latest).await;
    assert_eq!(
        by_latest["structuredContent"]["result"]["var_99"],
        out["var_99"]
    );

    // A history that ends after the valuation date would leak future market moves.
    latest["evaluation_date"] = json!("2026-01-15");
    let look_ahead = var(4, &latest).await;
    assert_eq!(look_ahead["isError"], json!(true));
    assert!(look_ahead.to_string().contains("2026-01-15/historical-scenarios"));

    let mut wrong_dataset = arguments;
    wrong_dataset["scenarios"]["resource_id"] = json!("latest/fx-rates");
    assert_eq!(var(5, &wrong_dataset).await["isError"], json!(true));
}

#[tokio::test]
async fn capfloor_calendar_defaults_to_the_currency() {
    let app = test_app(HttpConfig {
        allowed_hosts: Some(vec!["*".to_string()]),
        ..HttpConfig::default()
    });
    let npv = async |currency: &str, calendar: Option<&str>| {
        let mut arguments = json!({
            "evaluation_date": "2026-05-27",
            "start_date": "2026-05-29",
            // 31 May 2027 is a US holiday but a TARGET business day.
            "maturity_date": "2027-05-31",
            "notional": 10_000_000.0,
            "cap_floor_type": "cap",
            "cap_rate_decimal": 0.04,
            "currency": currency,
            "discount_curve": {
                "type": "flat",
                "evaluation_date": "2026-05-27",
                "rate_decimal": 0.045
            },
            "vol_decimal": 0.20
        });
        if let Some(calendar) = calendar {
            arguments["calendar"] = json!(calendar);
        }
        let res = call_tool(
            &app,
            1,
            "execute_tool",
            json!({ "name": "price_capfloor", "arguments": arguments }),
        )
        .await;
        assert_ne!(res["isError"], json!(true), "{res}");
        res["structuredContent"]["result"]["npv"].as_f64().expect("npv")
    };

    let usd = npv("USD", None).await;
    assert_eq!(usd, npv("USD", Some("UnitedStates")).await);
    assert_ne!(usd, npv("USD", Some("TARGET")).await);
    assert_eq!(npv("EUR", None).await, npv("EUR", Some("TARGET")).await);
}

#[tokio::test]
async fn simulate_paths_matches_its_schemas_and_returns_chart_data() {
    let app = test_app(HttpConfig {
        allowed_hosts: Some(vec!["*".to_string()]),
        ..HttpConfig::default()
    });
    let describe = call_tool(
        &app,
        1,
        "describe_tool",
        json!({ "name": "simulate_paths" }),
    )
    .await;
    let schemas = &describe["structuredContent"];
    let input = jsonschema::validator_for(&schemas["input_schema"]).expect("input schema");
    let output = jsonschema::validator_for(&schemas["output_schema"]).expect("output schema");

    for model in [
        json!({ "model": "black_scholes", "vol_decimal": 0.2 }),
        json!({
            "model": "heston", "v0": 0.04, "kappa": 1.8, "theta": 0.048, "sigma": 0.38, "rho": -0.7
        }),
    ] {
        let arguments = json!({ "model": model, "spot": 100.0, "rate_decimal": 0.045 });
        assert!(input.is_valid(&arguments), "{arguments}");
        let res = call_tool(
            &app,
            2,
            "execute_tool",
            json!({ "name": "simulate_paths", "arguments": arguments }),
        )
        .await;
        assert_ne!(res["isError"], json!(true), "{res}");
        let out = &res["structuredContent"]["result"];
        assert!(output.is_valid(out), "{out}");
        assert_eq!(out["num_paths"], json!(10_000));
        assert!(out.to_string().len() < 20_000, "must stay small enough for a model");
    }
}
