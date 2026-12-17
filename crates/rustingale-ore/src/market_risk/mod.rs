//! Market Risk & Historical Simulation Value-at-Risk (`OREAnalytics`).
//!
//! Covers ORE's risk-factor keys, return transformations (`Absolute`, `Relative`, `Log`),
//! MPOR historical scenario windowing (`HistoricalScenarioLoader` &
//! `HistoricalScenarioGenerator`), clean/dirty P&L revaluation conventions, and
//! tail-quantile / expected-shortfall calculation (`HistoricalSimulationVarCalculator`).

pub mod historical_scenario;
pub mod historical_var;
pub mod risk_factor;

pub use historical_scenario::{
    HistoricalScenarioGenerator, HistoricalScenarioLoader, HistoricalScenarioWindow,
    MarketScenario, parse_ore_date,
};
pub use historical_var::{
    HistoricalPnlMode, HistoricalSimulationVarCalculator, HistoricalVarReport, RiskClassVarSummary,
    RiskFactorAttribution, VarDistributionSummary,
};
pub use risk_factor::{
    ReturnConfiguration, ReturnSpec, ReturnType, RiskClass, RiskFactorKey, RiskFactorKeyType,
};
