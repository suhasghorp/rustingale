//! Barrier and double-barrier engines (`ql/experimental/barrieroption/`).
//!
//! C++'s `QuantoDoubleBarrierOption` is a
//! [`DoubleBarrierOption`](rustingale_instruments::DoubleBarrierOption)
//! priced by a [`QuantoEngine`](rustingale_engines::QuantoEngine), whose
//! results carry the quanto sensitivities.

mod binomial_double_barrier_engine;
mod mc_double_barrier_engine;
mod perturbative_engine;
mod suo_wang_double_barrier_engine;
mod vanna_volga;
mod vanna_volga_engines;

pub use binomial_double_barrier_engine::BinomialDoubleBarrierEngine;
pub use mc_double_barrier_engine::McDoubleBarrierEngine;
pub use perturbative_engine::{PerturbationOrder, PerturbativeBarrierOptionEngine};
pub use suo_wang_double_barrier_engine::SuoWangDoubleBarrierEngine;
pub use vanna_volga::{VannaVolgaInterpolation, VannaVolgaMarket};
pub use vanna_volga_engines::{VannaVolgaBarrierEngine, VannaVolgaDoubleBarrierEngine};
