//! Swap engines (`ql/pricingengines/swap`) and the vanilla-swap builder
//! (`ql/instruments/makevanillaswap`).

/// Builder setter: `$name(value)` stores `value` in `$field`.
macro_rules! setter {
    ($(#[$doc:meta])* $name:ident, $field:ident: $ty:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: $ty) -> Self {
            self.$field = value.into();
            self
        }
    };
}

pub mod counterparty_adj_swap_engine;
pub mod discounting_cross_currency_swap_engine;
pub mod discounting_swap_engine;
pub mod make_cms;
pub mod make_multiple_resets_swap;
pub mod make_ois;
pub mod make_vanilla_swap;
pub mod underlying_swap;

pub use counterparty_adj_swap_engine::{
    CounterpartyAdjSwapEngine, CounterpartyAdjSwapResults, SwaptionEngine,
};
pub use discounting_cross_currency_swap_engine::DiscountingConstNotionalCrossCurrencySwapEngine;
pub use discounting_swap_engine::DiscountingSwapEngine;
pub use make_cms::MakeCms;
pub use make_multiple_resets_swap::{MakeMultipleResetsSwap, MultipleResetsSwapEngine};
pub use make_ois::{MakeOis, OvernightIndexedSwapEngine};
pub use make_vanilla_swap::{MakeVanillaSwap, VanillaSwapEngine};
pub use underlying_swap::{underlying_swap, underlying_swap_engine};
