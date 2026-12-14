//! Analytic engines for exotic options (`ql/pricingengines/exotic/`).

mod analytic_american_margrabe_engine;
mod analytic_complex_chooser_engine;
mod analytic_compound_option_engine;
mod analytic_european_margrabe_engine;
mod analytic_holder_extensible_option_engine;
mod analytic_simple_chooser_engine;
mod analytic_two_asset_correlation_engine;
mod analytic_writer_extensible_option_engine;

use rustingale_instruments::MargrabeOptionResults;

use crate::vanilla::expired_results;

pub use analytic_american_margrabe_engine::AnalyticAmericanMargrabeEngine;
pub use analytic_complex_chooser_engine::AnalyticComplexChooserEngine;
pub use analytic_compound_option_engine::AnalyticCompoundOptionEngine;
pub use analytic_european_margrabe_engine::AnalyticEuropeanMargrabeEngine;
pub use analytic_holder_extensible_option_engine::AnalyticHolderExtensibleOptionEngine;
pub use analytic_simple_chooser_engine::AnalyticSimpleChooserEngine;
pub use analytic_two_asset_correlation_engine::AnalyticTwoAssetCorrelationEngine;
pub use analytic_writer_extensible_option_engine::AnalyticWriterExtensibleOptionEngine;

/// An expired Margrabe option's results: zero value and Greeks.
fn expired_margrabe_results() -> MargrabeOptionResults {
    let zero = Some(0.0);
    MargrabeOptionResults {
        results: expired_results(),
        delta1: zero,
        delta2: zero,
        gamma1: zero,
        gamma2: zero,
    }
}
