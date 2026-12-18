//! `/download/paths.csv` and `/download/paths.bin`: every path behind a `simulate_paths` result.
//!
//! Nothing is stored. A link carries the simulation inputs and seed, and the endpoint runs the
//! same deterministic simulation again, so links keep working after a restart.

use std::fmt::Write;
use std::sync::{Arc, OnceLock};

use axum::{
    Json as AxumJson, Router,
    body::{Body, Bytes},
    extract::{Query, State},
    http::{HeaderValue, StatusCode, header},
    response::{IntoResponse, Response},
    routing::get,
};
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use crate::tools::simulate_paths::{PathModel, PathSet, SimulatePathsParams, simulate};

/// Version of the simulation. Increase it when a change alters the paths for given inputs, so that
/// older links fail clearly instead of returning different data.
const PATHS_VERSION: u32 = 1;

/// Downloads held in memory at once, including those still being sent to slow clients.
const MAX_ACTIVE_DOWNLOADS: usize = 4;

static PUBLIC_BASE_URL: OnceLock<String> = OnceLock::new();

/// Sets the address clients use to reach this server. Only the first call has an effect; without
/// one, `simulate_paths` returns no links.
pub fn set_public_base_url(url: &str) {
    PUBLIC_BASE_URL.get_or_init(|| url.trim_end_matches('/').to_owned());
}

/// Links to the full set of paths.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct PathDownload {
    /// CSV link: a header row of times in years, then one row per path.
    pub csv_url: String,
    /// Binary link: little-endian 32-bit floats, row by row, without a header.
    pub binary_url: String,
    /// Rows in both files: one per path (the CSV also has its header).
    pub rows: usize,
    /// Columns in both files: the initial price followed by one price per step.
    pub columns: usize,
    /// Size of the binary file in bytes. The CSV is about 2.5 times as large.
    pub binary_bytes: usize,
}

/// Links for `params`, or `None` if the server has no public address.
pub(crate) fn link_for(params: &SimulatePathsParams) -> Result<Option<PathDownload>, String> {
    PUBLIC_BASE_URL
        .get()
        .map(|base| links(base, params))
        .transpose()
}

fn links(base: &str, params: &SimulatePathsParams) -> Result<PathDownload, String> {
    let query = serde_urlencoded::to_string(PathQuery::from(*params)).map_err(|e| e.to_string())?;
    let columns = params.num_steps + 1;
    Ok(PathDownload {
        csv_url: format!("{base}/download/paths.csv?{query}"),
        binary_url: format!("{base}/download/paths.bin?{query}"),
        rows: params.num_paths,
        columns,
        binary_bytes: params.num_paths * columns * size_of::<f32>(),
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
enum ModelName {
    BlackScholes,
    Heston,
}

/// [`SimulatePathsParams`] as flat query parameters, which cannot express a nested model.
#[derive(Debug, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct PathQuery {
    v: u32,
    model: ModelName,
    vol_decimal: Option<f64>,
    v0: Option<f64>,
    kappa: Option<f64>,
    theta: Option<f64>,
    sigma: Option<f64>,
    rho: Option<f64>,
    spot: f64,
    rate_decimal: f64,
    dividend_yield_decimal: f64,
    horizon_years: f64,
    num_steps: usize,
    num_paths: usize,
    seed: u32,
}

impl From<SimulatePathsParams> for PathQuery {
    fn from(params: SimulatePathsParams) -> Self {
        let base = Self {
            v: PATHS_VERSION,
            model: ModelName::BlackScholes,
            vol_decimal: None,
            v0: None,
            kappa: None,
            theta: None,
            sigma: None,
            rho: None,
            spot: params.spot,
            rate_decimal: params.rate_decimal,
            dividend_yield_decimal: params.dividend_yield_decimal,
            horizon_years: params.horizon_years,
            num_steps: params.num_steps,
            num_paths: params.num_paths,
            seed: params.seed,
        };
        match params.model {
            PathModel::BlackScholes { vol_decimal } => Self {
                vol_decimal: Some(vol_decimal),
                ..base
            },
            PathModel::Heston {
                v0,
                kappa,
                theta,
                sigma,
                rho,
            } => Self {
                model: ModelName::Heston,
                v0: Some(v0),
                kappa: Some(kappa),
                theta: Some(theta),
                sigma: Some(sigma),
                rho: Some(rho),
                ..base
            },
        }
    }
}

impl TryFrom<PathQuery> for SimulatePathsParams {
    type Error = String;

    fn try_from(query: PathQuery) -> Result<Self, String> {
        let required =
            |name: &str, value: Option<f64>| value.ok_or_else(|| format!("Missing '{name}'."));
        let model = match query.model {
            ModelName::BlackScholes => PathModel::BlackScholes {
                vol_decimal: required("vol_decimal", query.vol_decimal)?,
            },
            ModelName::Heston => PathModel::Heston {
                v0: required("v0", query.v0)?,
                kappa: required("kappa", query.kappa)?,
                theta: required("theta", query.theta)?,
                sigma: required("sigma", query.sigma)?,
                rho: required("rho", query.rho)?,
            },
        };
        let params = Self {
            model,
            spot: query.spot,
            rate_decimal: query.rate_decimal,
            dividend_yield_decimal: query.dividend_yield_decimal,
            horizon_years: query.horizon_years,
            num_steps: query.num_steps,
            num_paths: query.num_paths,
            seed: query.seed,
        };
        params.validate()?;
        Ok(params)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FileFormat {
    Csv,
    Binary,
}

impl FileFormat {
    const fn content_type(self) -> &'static str {
        match self {
            Self::Csv => "text/csv; charset=utf-8",
            Self::Binary => "application/octet-stream",
        }
    }

    const fn content_disposition(self) -> &'static str {
        match self {
            Self::Csv => "attachment; filename=\"paths.csv\"",
            Self::Binary => "attachment; filename=\"paths.bin\"",
        }
    }

    fn encode(self, set: &PathSet) -> Vec<u8> {
        match self {
            Self::Csv => encode_csv(set).into_bytes(),
            Self::Binary => set
                .paths()
                .flatten()
                .flat_map(|price| price.to_le_bytes())
                .collect(),
        }
    }
}

fn encode_csv(set: &PathSet) -> String {
    fn push_row<T: std::fmt::Display>(out: &mut String, row: &[T]) {
        for (i, value) in row.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            // Writing to a String cannot fail.
            let _ = write!(out, "{value}");
        }
        out.push('\n');
    }

    let mut out = String::with_capacity(set.paths().len() * set.times.len() * 9);
    push_row(&mut out, &set.times);
    for path in set.paths() {
        push_row(&mut out, path);
    }
    out
}

/// File contents that keep their download slot until the response has been sent.
struct SlotBytes {
    contents: Vec<u8>,
    _slot: OwnedSemaphorePermit,
}

impl AsRef<[u8]> for SlotBytes {
    fn as_ref(&self) -> &[u8] {
        &self.contents
    }
}

#[derive(Clone)]
struct DownloadState {
    /// Shared with the MCP tools, so downloads cannot exceed the server's compute limit.
    compute: Arc<Semaphore>,
    slots: Arc<Semaphore>,
}

/// Routes serving the files behind `simulate_paths` links.
pub(crate) fn routes(compute: Arc<Semaphore>) -> Router {
    let state = DownloadState {
        compute,
        slots: Arc::new(Semaphore::new(MAX_ACTIVE_DOWNLOADS)),
    };
    Router::new()
        .route(
            "/download/paths.csv",
            get(|state, query| serve(state, query, FileFormat::Csv)),
        )
        .route(
            "/download/paths.bin",
            get(|state, query| serve(state, query, FileFormat::Binary)),
        )
        .with_state(state)
}

async fn serve(
    State(state): State<DownloadState>,
    Query(query): Query<PathQuery>,
    format: FileFormat,
) -> Response {
    let mut response = match build_file(&state, query, format).await {
        Ok(file) => (
            [
                (header::CONTENT_TYPE, format.content_type()),
                (header::CONTENT_DISPOSITION, format.content_disposition()),
            ],
            Body::from(Bytes::from_owner(file)),
        )
            .into_response(),
        Err((status, message)) => {
            (status, AxumJson(serde_json::json!({ "error": message }))).into_response()
        }
    };
    // The data is public, so any web page may read it.
    response.headers_mut().insert(
        header::ACCESS_CONTROL_ALLOW_ORIGIN,
        HeaderValue::from_static("*"),
    );
    response
}

async fn build_file(
    state: &DownloadState,
    query: PathQuery,
    format: FileFormat,
) -> Result<SlotBytes, (StatusCode, String)> {
    if query.v != PATHS_VERSION {
        return Err((
            StatusCode::GONE,
            "This link was made by another version of the simulation. Run simulate_paths again."
                .into(),
        ));
    }
    let params = SimulatePathsParams::try_from(query).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    let slot = Arc::clone(&state.slots).try_acquire_owned().map_err(|_| {
        (
            StatusCode::SERVICE_UNAVAILABLE,
            "Too many downloads are in progress. Try again shortly.".to_owned(),
        )
    })?;
    let internal = |message: String| (StatusCode::INTERNAL_SERVER_ERROR, message);
    let _permit = state
        .compute
        .acquire()
        .await
        .map_err(|e| internal(e.to_string()))?;
    let contents =
        tokio::task::spawn_blocking(move || simulate(&params).map(|set| format.encode(&set)))
            .await
            .map_err(|e| internal(format!("Simulation panicked or was cancelled: {e}")))?
            .map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    Ok(SlotBytes {
        contents,
        _slot: slot,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    const MODELS: [PathModel; 2] = [
        PathModel::BlackScholes { vol_decimal: 0.2 },
        PathModel::Heston {
            v0: 0.041_234_567_89,
            kappa: 1.8,
            theta: 0.048,
            sigma: 0.38,
            rho: -0.7,
        },
    ];

    fn params(model: PathModel) -> SimulatePathsParams {
        SimulatePathsParams {
            model,
            spot: 122.752_655,
            rate_decimal: 0.045_47,
            dividend_yield_decimal: 0.015,
            horizon_years: 1.0,
            num_steps: 12,
            num_paths: 100,
            seed: 7,
        }
    }

    fn router() -> Router {
        routes(Arc::new(Semaphore::new(2)))
    }

    async fn fetch(app: Router, uri: &str) -> Response {
        use tower::ServiceExt;
        let request = axum::http::Request::get(uri)
            .body(Body::empty())
            .expect("request");
        app.oneshot(request).await.expect("response")
    }

    async fn body(response: Response) -> Vec<u8> {
        axum::body::to_bytes(response.into_body(), usize::MAX)
            .await
            .expect("body")
            .to_vec()
    }

    #[tokio::test]
    async fn links_return_exactly_the_simulated_paths() {
        for model in MODELS {
            let params = params(model);
            let expected = simulate(&params).expect("simulate");
            let link = links("", &params).expect("links");

            let response = fetch(router(), &link.binary_url).await;
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(response.headers()["access-control-allow-origin"], "*");
            let bytes = body(response).await;
            assert_eq!(bytes.len(), link.binary_bytes);
            let prices: Vec<f32> = bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect();
            assert!(prices.iter().eq(expected.paths().flatten()));

            let csv = body(fetch(router(), &link.csv_url).await).await;
            let csv = String::from_utf8(csv).expect("utf-8");
            let rows: Vec<Vec<f32>> = csv
                .lines()
                .skip(1)
                .map(|row| row.split(',').map(|v| v.parse().expect("price")).collect())
                .collect();
            assert_eq!(rows.len(), link.rows);
            assert!(rows.iter().all(|row| row.len() == link.columns));
            assert!(rows.iter().flatten().eq(expected.paths().flatten()));
        }
    }

    #[tokio::test]
    async fn bad_links_fail_clearly() {
        let url = links("", &params(MODELS[0])).expect("links").csv_url;
        for (from, to, status) in [
            ("v=1", "v=0", StatusCode::GONE),
            (
                "num_paths=100",
                "num_paths=1000000",
                StatusCode::BAD_REQUEST,
            ),
            ("seed=7", "seed=0", StatusCode::BAD_REQUEST),
            ("&vol_decimal=0.2", "", StatusCode::BAD_REQUEST),
            ("seed=7", "seed=7&extra=1", StatusCode::BAD_REQUEST),
        ] {
            assert!(url.contains(from), "{url}");
            let response = fetch(router(), &url.replacen(from, to, 1)).await;
            assert_eq!(response.status(), status, "{from} -> {to}");
        }
    }

    #[tokio::test]
    async fn a_download_keeps_its_slot_until_it_has_been_sent() {
        let app = router();
        let url = links("", &params(MODELS[0])).expect("links").binary_url;
        let mut unread = Vec::new();
        for _ in 0..MAX_ACTIVE_DOWNLOADS {
            unread.push(fetch(app.clone(), &url).await);
        }
        let busy = fetch(app.clone(), &url).await;
        assert_eq!(busy.status(), StatusCode::SERVICE_UNAVAILABLE);
        drop(unread);
        assert_eq!(fetch(app, &url).await.status(), StatusCode::OK);
    }
}
