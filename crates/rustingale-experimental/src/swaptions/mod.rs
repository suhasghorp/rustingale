//! Swaptions on swaps with irregular notionals and rates
//! (`ql/experimental/swaptions/`).

mod hagan_irregular_swaption_engine;
mod irregular_swap;
mod irregular_swaption;

pub use hagan_irregular_swaption_engine::{
    HaganIrregularSwaptionEngine, IrregularSwapBasket, irregular_swaption_implied_volatility,
};
pub use irregular_swap::IrregularSwap;
pub use irregular_swaption::IrregularSwaption;
