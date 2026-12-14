//! Inflation cap and floor prices, ported from `ql/experimental/inflation`.
//!
//! The interpolation of `polynomial2Dspline.hpp` is
//! [`Polynomial2D`](rustingale_math::interpolations::Polynomial2D).

mod cpi_cap_floor_engine;
mod cpi_cap_floor_term_price_surface;
mod yoy_optionlet_helper;

pub use cpi_cap_floor_engine::InterpolatingCPICapFloorEngine;
pub use cpi_cap_floor_term_price_surface::{CPICapFloorPriceQuotes, CPICapFloorTermPriceSurface};
pub use yoy_optionlet_helper::{YoYOptionletHelper, YoYOptionletTerms};
