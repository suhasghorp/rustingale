//! Inflation term structures, seasonality models, and interpolated/flat curves
//! matching `ql/termstructures/inflationtermstructure.hpp` and `ql/termstructures/inflation/`.

pub mod inflation_term_structure;
pub mod piecewise;
pub mod seasonality;
pub mod yoy_inflation_curve;
pub mod zero_inflation_curve;

pub use inflation_term_structure::{
    InflationTermStructure, YoYInflationTermStructure, ZeroInflationTermStructure,
    inflation_period, inflation_year_fraction,
};
pub use piecewise::{
    PiecewiseYoYInflationCurve, PiecewiseZeroInflationCurve, YoYInflationTraits,
    ZeroInflationTraits,
};
pub use seasonality::{KerkhofSeasonality, MultiplicativePriceSeasonality, Seasonality};
pub use yoy_inflation_curve::{
    FlatYoYInflationCurve, InterpolatedYoYInflationCurve, YoYInflationCurve,
};
pub use zero_inflation_curve::{
    FlatZeroInflationCurve, InterpolatedZeroInflationCurve, ZeroInflationCurve,
};
