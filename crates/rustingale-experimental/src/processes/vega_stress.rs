//! Black-Scholes process with a stressed volatility
//! (`ql/experimental/processes/vegastressedblackscholesprocess.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Rate, Real, Result, Time, Volatility, ql_require};
use rustingale_math::interpolations::Extrapolator;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::volatility::{LocalVolTermStructure, VolatilityTermStructure};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter};

/// Shift of the local volatility of a process between two times and two
/// prices, for stress tests.
///
/// [`apply_to`](Self::apply_to) takes the place of C++'s
/// `VegaStressedBlackScholesProcess`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VegaStress {
    /// First and last times of the stress.
    pub times: (Time, Time),
    /// Lowest and highest prices of the stress.
    pub assets: (Real, Real),
    /// What is added to the local volatility.
    pub level: Volatility,
}

impl VegaStress {
    /// Stress of all prices at all times.
    pub const fn everywhere(level: Volatility) -> Self {
        Self {
            times: (0.0, Time::INFINITY),
            assets: (0.0, Real::INFINITY),
            level,
        }
    }

    /// `process` with the stressed local volatility, evolved by Euler's
    /// scheme unless [another](GeneralizedBlackScholesProcess::with_scheme)
    /// is set.
    ///
    /// Its paths, and the engines that use its local volatility, feel the
    /// stress whatever the volatility surface. In C++ the paths ignore it if
    /// the volatility doesn't depend on the strike, and the engines do always.
    /// The Black volatility stays as it was.
    ///
    /// # Errors
    /// Returns an error if a border is below the other.
    pub fn apply_to(
        self,
        process: &GeneralizedBlackScholesProcess,
    ) -> Result<GeneralizedBlackScholesProcess> {
        ql_require!(
            self.times.0 <= self.times.1 && self.assets.0 <= self.assets.1,
            "the borders of the stress are the wrong way round"
        );
        Ok(GeneralizedBlackScholesProcess::with_local_vol(
            Arc::clone(process.state_variable()),
            Arc::clone(process.dividend_yield()),
            Arc::clone(process.risk_free_rate()),
            Arc::clone(process.black_volatility()),
            Arc::new(StressedLocalVol {
                allows_extrapolation: process.local_volatility().allows_extrapolation(),
                base: Arc::clone(process.local_volatility()),
                stress: self,
            }),
        ))
    }
}

/// A local volatility surface with a [`VegaStress`].
struct StressedLocalVol {
    base: Arc<dyn LocalVolTermStructure>,
    stress: VegaStress,
    allows_extrapolation: bool,
}

impl LocalVolTermStructure for StressedLocalVol {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let VegaStress {
            times,
            assets,
            level,
        } = self.stress;
        let is_stressed =
            (times.0..=times.1).contains(&t) && (assets.0..=assets.1).contains(&strike);
        let vol = self.base.local_vol_time(t, strike, true)?;
        Ok(if is_stressed { vol + level } else { vol })
    }
}

impl Extrapolator for StressedLocalVol {
    fn enable_extrapolation(&mut self) {
        self.allows_extrapolation = true;
    }

    fn disable_extrapolation(&mut self) {
        self.allows_extrapolation = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.allows_extrapolation
    }
}

impl TermStructure for StressedLocalVol {
    fn day_counter(&self) -> &DayCounter {
        self.base.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.base.reference_date()
    }

    fn max_date(&self) -> Date {
        self.base.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.base.calendar()
    }

    fn max_time(&self) -> Time {
        self.base.max_time()
    }
}

impl VolatilityTermStructure for StressedLocalVol {
    fn business_day_convention(&self) -> BusinessDayConvention {
        self.base.business_day_convention()
    }

    fn min_strike(&self) -> Rate {
        self.base.min_strike()
    }

    fn max_strike(&self) -> Rate {
        self.base.max_strike()
    }
}
