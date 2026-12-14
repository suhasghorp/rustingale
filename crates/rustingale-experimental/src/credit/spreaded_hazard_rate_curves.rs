//! Default curves with a spread over the hazard rates of another
//! (`ql/experimental/credit/{,factor}spreadedhazardratecurve.hpp`).

use std::fmt::Debug;
use std::sync::Arc;

use rustingale_core::{Natural, Probability, Quote, Rate, Real, Result, Time};
use rustingale_math::interpolations::Extrapolator;
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, HazardRateStructure};
use rustingale_termstructures::termstructure::TermStructure;
use rustingale_time::{Calendar, Date, DayCounter};

/// What the two curves do to the hazard rate.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Spread {
    Additive,
    Multiplicative,
}

/// The curve behind both types.
#[derive(Clone)]
struct Spreaded {
    original: Arc<dyn DefaultProbabilityTermStructure>,
    spread: Arc<dyn Quote>,
    kind: Spread,
    extrapolate: bool,
}

impl Spreaded {
    fn hazard_rate(&self, t: Time) -> Result<Rate> {
        let rate = self.original.hazard_rate_impl(t)?;
        let spread = self.spread.value()?;
        Ok(match self.kind {
            Spread::Additive => rate + spread,
            Spread::Multiplicative => rate * (1.0 + spread),
        })
    }

    fn survival_probability(&self, t: Time) -> Result<Probability> {
        let survival = self.original.survival_probability_impl(t)?;
        let spread = self.spread.value()?;
        Ok(match self.kind {
            Spread::Additive => survival * (-spread * t).exp(),
            Spread::Multiplicative => survival.powf(1.0 + spread),
        })
    }
}

macro_rules! spreaded_curve {
    ($(#[$doc:meta])* $name:ident, $kind:expr) => {
        $(#[$doc])*
        ///
        /// The survival probability is exact: C++ integrates the hazard rate
        /// numerically, and loses the jumps of the original curve.
        #[derive(Clone)]
        pub struct $name(Spreaded);

        impl $name {
            /// The curve with `spread` over the hazard rates of `original`.
            pub const fn new(
                original: Arc<dyn DefaultProbabilityTermStructure>,
                spread: Arc<dyn Quote>,
            ) -> Self {
                Self(Spreaded {
                    original,
                    spread,
                    kind: $kind,
                    extrapolate: false,
                })
            }
        }

        impl Debug for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.debug_struct(stringify!($name))
                    .field("reference_date", &self.reference_date())
                    .field("spread", &self.0.spread.value().ok())
                    .finish_non_exhaustive()
            }
        }

        impl Extrapolator for $name {
            fn enable_extrapolation(&mut self) {
                self.0.extrapolate = true;
            }

            fn disable_extrapolation(&mut self) {
                self.0.extrapolate = false;
            }

            fn allows_extrapolation(&self) -> bool {
                self.0.extrapolate
            }
        }

        impl TermStructure for $name {
            fn day_counter(&self) -> &DayCounter {
                self.0.original.day_counter()
            }

            fn reference_date(&self) -> Date {
                self.0.original.reference_date()
            }

            fn max_date(&self) -> Date {
                self.0.original.max_date()
            }

            fn max_time(&self) -> Time {
                self.0.original.max_time()
            }

            fn calendar(&self) -> &Calendar {
                self.0.original.calendar()
            }

            fn settlement_days(&self) -> Option<Natural> {
                self.0.original.settlement_days()
            }
        }

        impl HazardRateStructure for $name {}

        impl DefaultProbabilityTermStructure for $name {
            fn flat_hazard_nodes(&self) -> Option<Vec<Date>> {
                self.0.original.flat_hazard_nodes()
            }

            fn snapshot(&self) -> Option<Arc<dyn DefaultProbabilityTermStructure>> {
                Some(Arc::new(self.clone()))
            }

            fn survival_probability_impl(&self, t: Time) -> Result<Probability> {
                self.0.survival_probability(t)
            }

            fn default_density_impl(&self, t: Time) -> Result<Real> {
                Ok(self.0.hazard_rate(t)? * self.survival_probability_time(t, true)?)
            }

            fn hazard_rate_impl(&self, t: Time) -> Result<Rate> {
                self.0.hazard_rate(t)
            }

            fn jump_dates(&self) -> &[Date] {
                self.0.original.jump_dates()
            }

            fn jump_times(&self) -> &[Time] {
                self.0.original.jump_times()
            }

            fn jump_effect(&self, t: Time) -> Result<Probability> {
                self.0.original.jump_effect(t)
            }
        }
    };
}

spreaded_curve!(
    /// Default curve whose hazard rates are those of another plus a spread
    /// (`QuantLib::SpreadedHazardRateCurve`).
    SpreadedHazardRateCurve,
    Spread::Additive
);

spreaded_curve!(
    /// Default curve whose hazard rates are those of another times one plus
    /// a spread (`QuantLib::FactorSpreadedHazardRateCurve`).
    FactorSpreadedHazardRateCurve,
    Spread::Multiplicative
);
