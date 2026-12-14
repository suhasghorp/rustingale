//! Zero-inflation caps and floors from quoted prices, matching
//! `ql/experimental/inflation/cpicapfloorengines.{hpp,cpp}`.

use super::CPICapFloorTermPriceSurface;
use rustingale_core::{OptionType, Real, Result, ql_require};
use rustingale_indexes::{CpiInterpolationType, InflationIndex};
use rustingale_instruments::{CPICapFloor, Instrument, PricingEngine};
use rustingale_termstructures::inflation_period;
use std::sync::Arc;

/// Reads the price of a zero-inflation cap or floor from a surface
/// (`QuantLib::InterpolatingCPICapFloorEngine`).
///
/// An observation lag longer than that of the surface is taken as a shorter
/// maturity. An expired option is worth zero.
///
/// The C++ engine returns the price for the nominal of the surface whatever
/// the nominal of the option; here it is scaled to that of the option.
#[derive(Debug, Clone)]
pub struct InterpolatingCPICapFloorEngine {
    surface: Arc<CPICapFloorTermPriceSurface>,
}

impl InterpolatingCPICapFloorEngine {
    /// An engine reading prices from `surface`.
    #[must_use]
    pub const fn new(surface: Arc<CPICapFloorTermPriceSurface>) -> Self {
        Self { surface }
    }
}

impl PricingEngine<CPICapFloor> for InterpolatingCPICapFloorEngine {
    type Results = Real;

    /// The net present value.
    ///
    /// # Errors
    /// Returns an error if the observation lag is shorter than that of the
    /// surface, or the two cannot be compared.
    fn calculate(&self, instrument: &CPICapFloor) -> Result<Real> {
        let quotes = self.surface.quotes();
        if instrument.is_expired(self.surface.reference_date())? {
            return Ok(0.0);
        }
        let terms = instrument.terms();
        let lag_difference = terms.observation_lag.checked_sub(quotes.observation_lag)?;
        ql_require!(
            lag_difference.length() >= 0,
            "lag difference must be non-negative: {lag_difference}"
        );
        // the time axis of the surface uses the maturities of the quoted options
        let effective_maturity = instrument
            .payment_date()
            .checked_sub_period(lag_difference)?;
        let price = |date| match terms.option_type {
            OptionType::Call => self.surface.cap_price(date, terms.strike),
            OptionType::Put => self.surface.floor_price(date, terms.strike),
        };

        let quoted = match terms.observation_interpolation {
            CpiInterpolationType::AsIndex => price(effective_maturity)?,
            interpolation => {
                let (start, last) = inflation_period(effective_maturity, terms.index.frequency())?;
                // a flat observation does not change during the period
                let start_price = price(start)?;
                if interpolation == CpiInterpolationType::Linear {
                    let end = last.checked_add_days(1)?;
                    let weight = Real::from(effective_maturity - start) / Real::from(end - start);
                    start_price + (price(end)? - start_price) * weight
                } else {
                    start_price
                }
            }
        };
        Ok(quoted * terms.nominal / quotes.nominal)
    }
}
