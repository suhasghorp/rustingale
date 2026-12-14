//! Inflation pricing engines (`ql/pricingengines/inflation`).

pub mod cap_floor;

pub use cap_floor::{
    YoYInflationCapFloorEngine, YoYOptionletFormula, price_yoy_inflation_cap_floor,
};
