//! Default-probability term structures and curves. The CDS helpers to
//! bootstrap them on are in `rustingale-engines`, with the CDS engines.

pub mod default_term_structure;
pub mod flat_hazard_rate;
pub mod interpolated_curves;
pub mod piecewise_default_curve;

pub use default_term_structure::{
    DefaultDensityStructure, DefaultProbabilityHelper, DefaultProbabilityTermStructure,
    HazardRateStructure, SurvivalProbabilityStructure, default_density_survival_probability_impl,
    hazard_rate_default_density_impl, hazard_rate_survival_probability_impl,
    survival_probability_default_density_impl,
};
pub use flat_hazard_rate::FlatHazardRate;
pub use interpolated_curves::{
    DefaultDensityCurve, HazardRateCurve, InterpolatedDefaultDensityCurve,
    InterpolatedHazardRateCurve, InterpolatedSurvivalProbabilityCurve, SurvivalProbabilityCurve,
};
pub use piecewise_default_curve::{
    CreditBootstrapSolver, CreditBootstrapTrait, CreditInterpolatorKind, DefaultDensityTraits,
    HazardRateTraits, PiecewiseDefaultCurve, SurvivalProbabilityTraits,
};
