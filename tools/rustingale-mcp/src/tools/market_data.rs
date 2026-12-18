//! `get_market_data`: simulated market data for today or a recent business day.

use chrono::NaiveDate;
use schemars::JsonSchema;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::market_data::EQUITY_DIVIDEND_YIELD;
use crate::market_path::GENERATOR_VERSION;
use crate::market_store::{HISTORY_EQUITY_ID, MarketDataset, MarketSnapshot, MarketStore};

/// Input parameters for `get_market_data`.
#[derive(Debug, Clone, Deserialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetMarketDataParams {
    /// Dataset to return.
    pub dataset: MarketDataset,
    /// Market date (YYYY-MM-DD) within the last two years. Omit for the latest business day; weekends and US holidays use the previous business day.
    #[serde(default)]
    pub date: Option<NaiveDate>,
}

/// Output payload for `get_market_data`.
#[derive(Debug, Clone, Serialize, JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct GetMarketDataOutput {
    /// Dataset returned.
    pub dataset: MarketDataset,
    /// Business day the data belongs to; use it as `evaluation_date` in pricing calls.
    pub market_date: NaiveDate,
    /// Always `true`: values are simulated and do not match the actual market.
    pub simulated: bool,
    /// Version of the simulation; data for a date only changes when this does.
    pub generator_version: u32,
    /// Dataset payload. Objects named after a tool are arguments for that tool.
    pub data: Value,
}

/// Returns the requested dataset, generating it if it is not cached.
pub fn run(params: &GetMarketDataParams) -> Result<GetMarketDataOutput, String> {
    let snapshot = MarketStore::global().get(params.dataset, params.date)?;
    Ok(GetMarketDataOutput {
        dataset: params.dataset,
        market_date: snapshot.date.get(),
        simulated: true,
        generator_version: GENERATOR_VERSION,
        data: match params.dataset {
            MarketDataset::HistoricalScenarios => history_reference(&snapshot),
            _ => Value::clone(&snapshot.data),
        },
    })
}

/// Describes a VaR history and how to use it. The history itself would flood a model's context, so
/// `compute_historical_var` loads it by `resource_id` instead.
fn history_reference(snapshot: &MarketSnapshot) -> Value {
    let date = snapshot.date.get();
    json!({
        "metadata": snapshot.data["metadata"],
        "note": "Add `trades` to these compute_historical_var arguments; the server loads the history itself.",
        "compute_historical_var": {
            "evaluation_date": date,
            "base_currency": "USD",
            "scenarios": {
                "type": "embedded_resource",
                "resource_id": format!("{date}/{}", MarketDataset::HistoricalScenarios.slug())
            },
            "equity_dividend_yields": { HISTORY_EQUITY_ID: EQUITY_DIVIDEND_YIELD }
        }
    })
}
