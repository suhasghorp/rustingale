//! CLI entrypoint for the Rustingale MCP server (`--http`, `--stdio`, `--healthcheck`).

use std::env;
use std::io::{Read, Write};
use std::net::{SocketAddr, TcpStream};
use std::sync::Arc;
use std::time::Duration;

use rmcp::ServiceExt;
use rmcp::transport::stdio;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tracing_subscriber::EnvFilter;

use rustingale_mcp::cache::CurveCache;
use rustingale_mcp::download::set_public_base_url;
use rustingale_mcp::http::{HttpConfig, build_router};
use rustingale_mcp::server::{RustingaleMcpServer, ToolExposureMode};

fn parse_env_usize(key: &str, default: usize) -> usize {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn parse_env_u64(key: &str, default: u64) -> u64 {
    env::var(key)
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&n| n > 0)
        .unwrap_or(default)
}

fn run_healthcheck(port: u16) -> Result<(), String> {
    let addr = format!("127.0.0.1:{port}");
    let mut stream = TcpStream::connect(&addr)
        .map_err(|e| format!("Healthcheck TCP connect to {addr} failed: {e}"))?;
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .map_err(|e| e.to_string())?;
    stream
        .write_all(b"GET /healthz HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
        .map_err(|e| format!("Healthcheck write failed: {e}"))?;
    let mut buf = String::new();
    stream
        .read_to_string(&mut buf)
        .map_err(|e| format!("Healthcheck read failed: {e}"))?;
    if buf.starts_with("HTTP/1.1 200") || buf.starts_with("HTTP/1.0 200") {
        Ok(())
    } else {
        Err(format!("Healthcheck returned unexpected response: {buf}"))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = env::args().collect();
    let port: u16 = env::var("PORT")
        .ok()
        .and_then(|p| p.parse().ok())
        .unwrap_or(8080);

    if args.iter().any(|a| a == "--healthcheck") {
        if let Err(err) = run_healthcheck(port) {
            tracing::error!("{err}");
            std::process::exit(1);
        }
        return Ok(());
    }

    let is_stdio = args.iter().any(|a| a == "--stdio");
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_writer(std::io::stderr)
        .init();

    let cache_capacity = parse_env_usize("MCP_CACHE_MAX_ENTRIES", 256);
    let cache_ttl_secs = parse_env_u64("MCP_CACHE_TTL_SECS", 30 * 60);
    let max_jobs = parse_env_usize("MCP_MAX_CONCURRENT_JOBS", 4);

    let cache = Arc::new(CurveCache::new(
        cache_capacity,
        Duration::from_secs(cache_ttl_secs),
    ));
    let semaphore = Arc::new(Semaphore::new(max_jobs));

    let tool_mode = ToolExposureMode::from_env();

    if is_stdio {
        tracing::info!(
            mode = tool_mode.as_str(),
            "Starting rustingale-mcp in stdio mode"
        );
        let server = RustingaleMcpServer::with_mode(cache, semaphore, tool_mode);
        let running = server.serve(stdio()).await?;
        running.waiting().await?;
        return Ok(());
    }

    let sweep_cache = Arc::clone(&cache);
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(Duration::from_secs(60));
        loop {
            interval.tick().await;
            sweep_cache.sweep_expired();
        }
    });

    let public_url = env::var("MCP_PUBLIC_BASE_URL")
        .ok()
        .map(|url| url.trim().to_string())
        .filter(|url| !url.is_empty());
    if public_url.is_none() {
        tracing::warn!("MCP_PUBLIC_BASE_URL is not set; download links will point to localhost");
    }
    set_public_base_url(&public_url.unwrap_or_else(|| format!("http://localhost:{port}")));

    let config = HttpConfig::from_env()?;
    let mode_label = config.tool_mode.as_str();
    let host = env::var("HOST").unwrap_or_else(|_| "0.0.0.0".to_string());
    let addr: SocketAddr = format!("{host}:{port}").parse()?;

    let app = build_router(&cache, &semaphore, config);
    let listener = TcpListener::bind(addr).await?;
    tracing::info!(
        mode = mode_label,
        "rustingale-mcp listening on http://{addr} (/mcp, /mcp/all, /mcp/hybrid, /mcp/lazy, /healthz)"
    );

    axum::serve(
        listener,
        app.into_make_service_with_connect_info::<SocketAddr>(),
    )
    .await?;
    Ok(())
}
