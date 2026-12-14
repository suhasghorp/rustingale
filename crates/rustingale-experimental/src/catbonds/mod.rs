//! Catastrophe bonds (`ql/experimental/catbonds/`).

mod cat_bond;
mod cat_risk;
mod monte_carlo_cat_bond_engine;
mod risky_notional;

pub use cat_bond::{CatBond, CatBondResults};
pub use cat_risk::{
    BetaRisk, BetaRiskSimulation, CatEvent, CatRisk, CatSimulation, EventSet, EventSetSimulation,
};
pub use monte_carlo_cat_bond_engine::MonteCarloCatBondEngine;
pub use risky_notional::{
    DigitalNotionalRisk, EventPaymentOffset, NoOffset, NotionalPath, NotionalRisk,
    ProportionalNotionalRisk,
};
