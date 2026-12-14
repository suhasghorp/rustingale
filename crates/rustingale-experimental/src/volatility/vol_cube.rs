//! Volatility surfaces of several index tenors
//! (`ql/experimental/volatility/volcube.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Result, ql_require};
use rustingale_time::Period;

use super::{BlackAtmVolCurve, InterestRateVolSurface};

/// Interest-rate volatility surfaces by index tenor, and at-the-money curves
/// (`QuantLib::VolatilityCube`).
///
/// It only holds them, as in C++, where the comments announce more.
#[derive(Clone)]
pub struct VolatilityCube {
    surfaces: Vec<Arc<dyn InterestRateVolSurface>>,
    curves: Vec<Arc<dyn BlackAtmVolCurve>>,
}

impl std::fmt::Debug for VolatilityCube {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let tenors: Vec<_> = self.surfaces.iter().map(|s| s.index().tenor()).collect();
        f.debug_struct("VolatilityCube")
            .field("index_tenors", &tenors)
            .field("curves", &self.curves.len())
            .finish()
    }
}

impl VolatilityCube {
    /// Cube of `surfaces`, by increasing index tenor, and `curves`.
    ///
    /// # Errors
    /// Returns an error if there are fewer than two surfaces, their index
    /// tenors do not increase (not checked by C++), or the reference dates
    /// differ.
    pub fn new(
        surfaces: Vec<Arc<dyn InterestRateVolSurface>>,
        curves: Vec<Arc<dyn BlackAtmVolCurve>>,
    ) -> Result<Self> {
        ql_require!(surfaces.len() > 1, "at least 2 surfaces are needed");
        let reference_date = surfaces[0].reference_date();
        ql_require!(
            surfaces
                .iter()
                .all(|s| s.reference_date() == reference_date)
                && curves.iter().all(|c| c.reference_date() == reference_date),
            "different reference dates"
        );
        ql_require!(
            surfaces
                .windows(2)
                .all(|s| s[0].index().tenor() < s[1].index().tenor()),
            "the index tenors do not increase"
        );
        Ok(Self { surfaces, curves })
    }

    /// The shortest index tenor (declared by C++, but not defined).
    pub fn min_index_tenor(&self) -> Period {
        self.surfaces[0].index().tenor()
    }

    /// The longest index tenor (declared by C++, but not defined).
    pub fn max_index_tenor(&self) -> Period {
        self.surfaces[self.surfaces.len() - 1].index().tenor()
    }

    /// The surfaces, by increasing index tenor.
    pub fn surfaces(&self) -> &[Arc<dyn InterestRateVolSurface>] {
        &self.surfaces
    }

    /// The at-the-money curves.
    pub fn curves(&self) -> &[Arc<dyn BlackAtmVolCurve>] {
        &self.curves
    }
}
