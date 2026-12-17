//! Embedded simulated market-data MCP Resources (`rustingale://market-data/...`).

use rmcp::model::Resource;

struct EmbeddedResource {
    uri: &'static str,
    name: &'static str,
    title: &'static str,
    description: &'static str,
    contents: &'static str,
}

const MARKET_RESOURCES: &[EmbeddedResource] = &[
    EmbeddedResource {
        uri: "rustingale://market-data/sofr-curve/normal",
        name: "sofr_curve_normal",
        title: "USD SOFR Yield Curve (Normal NSS Regime)",
        description: "Simulated USD SOFR deposit and swap quotes generated from Nelson-Siegel-Svensson (1994) normal curve parameters, formatted for bootstrap_yield_curve.",
        contents: include_str!("../data/sofr_curve_normal.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/sofr-curve/inverted",
        name: "sofr_curve_inverted",
        title: "USD SOFR Yield Curve (Inverted NSS Regime)",
        description: "Simulated inverted USD SOFR yield curve generated from Nelson-Siegel-Svensson (1994) tightening-cycle parameters, formatted for bootstrap_yield_curve.",
        contents: include_str!("../data/sofr_curve_inverted.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/treasury-curve/normal",
        name: "treasury_curve_normal",
        title: "US Treasury Curve & Benchmark Bonds",
        description: "Simulated US Treasury NSS yield curve instruments plus 2Y/5Y/10Y fixed-rate benchmark bond payloads for bootstrap_yield_curve and price_bond.",
        contents: include_str!("../data/treasury_curve_normal.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/equity-vol-surface/spx-sim",
        name: "equity_vol_surface_spx",
        title: "Simulated SPX Equity Option Chain & Vol Surface (Heston 1993)",
        description: "Arbitrage-free equity option chain (call/put bid/mid/ask) and implied volatility matrix generated from Heston (1993), formatted for build_black_vol_surface and calibrate_andreasen_huge_surface.",
        contents: include_str!("../data/equity_vol_surface_spx.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/swaption-vol-cube/usd-sim",
        name: "swaption_vol_cube_usd",
        title: "USD Swaption ATM Matrix & No-Arb SABR Cube",
        description: "USD swaption ATM volatility matrix and No-Arbitrage SABR (Doust 2012) smile spreads consistent with the normal SOFR curve, formatted for evaluate_swaption_vol_surface.",
        contents: include_str!("../data/swaption_vol_cube_usd.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/capfloor-vol-surface/usd-sim",
        name: "capfloor_vol_surface_usd",
        title: "USD Cap/Floor Term Volatility Surface",
        description: "Term-consistent USD cap/floor implied volatility matrix (1Y-10Y x 2%-6%) formatted for strip_capfloor_vol.",
        contents: include_str!("../data/capfloor_vol_surface_usd.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/credit-spreads/ig-corp",
        name: "credit_spreads_ig",
        title: "Investment Grade Corporate Par CDS Spreads",
        description: "Arbitrage-free IG par CDS curve (1Y-10Y bps, 40% recovery) generated from a Duffie-Singleton hazard curve, formatted for bootstrap_credit_curve.",
        contents: include_str!("../data/credit_spreads_ig.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/credit-spreads/hy-corp",
        name: "credit_spreads_hy",
        title: "High Yield Corporate Par CDS Spreads",
        description: "Arbitrage-free HY par CDS curve (1Y-10Y bps, 40% recovery) generated from a Duffie-Singleton hazard curve, formatted for bootstrap_credit_curve.",
        contents: include_str!("../data/credit_spreads_hy.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/multi-asset/equity-basket",
        name: "multi_asset_basket",
        title: "Global 4-Asset Equity Basket & PD Correlation Matrix",
        description: "Simulated 4-equity basket parameters and Cholesky-verified positive-definite correlation matrix formatted for price_basket_option.",
        contents: include_str!("../data/multi_asset_basket.json"),
    },
    EmbeddedResource {
        uri: "rustingale://market-data/historical-scenarios/multi-asset-sim",
        name: "historical_scenarios_multi_asset",
        title: "Multi-Asset Historical Market Scenarios (1Y Daily, USD/EUR/SPX)",
        description: "272 correlated daily business-day market snapshots across USD and EUR zero curves (6 pillars), EUR/USD FX spot, SPX equity spot, and SPX implied volatility for compute_historical_var.",
        contents: include_str!("../data/historical_scenarios_multi_asset.json"),
    },
];

/// Lists all embedded simulated market-data MCP [`Resource`] descriptors.
pub fn list_resources() -> Vec<Resource> {
    MARKET_RESOURCES
        .iter()
        .map(|entry| {
            let mut res = Resource::new(entry.uri, entry.name)
                .with_title(entry.title)
                .with_description(entry.description)
                .with_mime_type("application/json");
            if let Ok(len) = u64::try_from(entry.contents.len()) {
                res = res.with_size(len);
            }
            res
        })
        .collect()
}

/// Looks up the JSON payload for an embedded market-data resource URI.
pub fn read_resource(uri: &str) -> Option<&'static str> {
    MARKET_RESOURCES
        .iter()
        .find(|entry| entry.uri == uri)
        .map(|entry| entry.contents)
}
