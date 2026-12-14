//! The no-arbitrage SABR smile of `rustingale-math` as a [`SmileSection`]
//! (`ql/experimental/volatility/noarbsabrsmilesection.hpp`).

use std::sync::LazyLock;

use rustingale_core::{OptionType, QL_MAX_REAL, Rate, Real, Result, Time, Volatility};
use rustingale_math::interpolations::NoArbSabrSmileSection;
use rustingale_time::DayCounter;
use rustingale_time::daycounters::Actual365Fixed;

use crate::volatility::smile_section::SmileSection;

/// C++'s default; the section is given its exercise as a time.
static DAY_COUNTER: LazyLock<DayCounter> = LazyLock::new(|| DayCounter::new(Actual365Fixed::new()));

/// Prices and densities are the model's own, not those of the Black formula
/// at the implied volatility.
impl SmileSection for NoArbSabrSmileSection {
    fn min_strike(&self) -> Rate {
        Self::min_strike(self)
    }

    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }

    fn atm_level(&self) -> Option<Real> {
        Some(Self::atm_level(self))
    }

    fn exercise_time(&self) -> Time {
        self.model().expiry_time()
    }

    fn day_counter(&self) -> &DayCounter {
        &DAY_COUNTER
    }

    fn volatility_impl(&self, strike: Rate) -> Result<Volatility> {
        Ok(Self::volatility(self, strike))
    }

    fn option_price(&self, strike: Rate, option_type: OptionType, discount: Real) -> Result<Real> {
        Ok(Self::option_price(self, strike, option_type, discount))
    }

    fn digital_option_price(
        &self,
        strike: Rate,
        option_type: OptionType,
        discount: Real,
        _gap: Real,
    ) -> Result<Real> {
        Ok(Self::digital_option_price(
            self,
            strike,
            option_type,
            discount,
        ))
    }

    fn density(&self, strike: Rate, discount: Real, _gap: Real) -> Result<Real> {
        Ok(Self::density(self, strike, discount))
    }
}
