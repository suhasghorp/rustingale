//! Generic term-structure bootstrapping traits and algorithms (`BootstrapHelper`,
//! `BootstrappableCurve`, `BootstrapTraits`, `IterativeBootstrap`, `LocalBootstrap`,
//! `GlobalBootstrap`, `MultiCurveBootstrap`).

pub mod global_bootstrap;
pub mod helper;
pub mod iterative_bootstrap;
pub mod local_bootstrap;
pub mod traits;

pub use global_bootstrap::{
    AdditionalBootstrapVariables, AdditionalDatesFn, AdditionalPenaltiesFn, BootstrapQuote,
    GlobalBootstrap, InitialGuessFn, MultiCurveBootstrap, MultiCurveBootstrapContributor,
    PreparedGlobalState, SimpleQuoteVariables,
};
pub use helper::{BootstrapHelper, PillarChoice, read_quote_value, sort_helpers_by_pillar};
pub use iterative_bootstrap::IterativeBootstrap;
pub use local_bootstrap::LocalBootstrap;
pub use traits::{BootstrapTraits, BootstrappableCurve};
