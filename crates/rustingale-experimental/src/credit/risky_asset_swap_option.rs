//! Option on an asset swap
//! (`ql/experimental/credit/riskyassetswapoption.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Rate, Real, Result, Volatility, ql_require};
use rustingale_instruments::{Instrument, PricingEngine};
use rustingale_termstructures::bachelier_black_formula;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};

use super::risky_asset_swap::RiskyAssetSwap;

/// European option to enter a [`RiskyAssetSwap`]
/// (`QuantLib::RiskyAssetSwapOption`).
///
/// Entering as the fixed payer is worth it if the spread received is above
/// the market's: the option is a put on the spread, and a call for the other
/// side.
#[derive(Debug, Clone)]
pub struct RiskyAssetSwapOption {
    swap: RiskyAssetSwap,
    expiry: Date,
}

impl RiskyAssetSwapOption {
    /// Option to enter `swap` on `expiry`, at the swap's spread.
    pub const fn new(swap: RiskyAssetSwap, expiry: Date) -> Self {
        Self { swap, expiry }
    }

    /// The swap.
    pub const fn underlying(&self) -> &RiskyAssetSwap {
        &self.swap
    }

    /// The expiry.
    pub const fn expiry(&self) -> Date {
        self.expiry
    }
}

impl Instrument for RiskyAssetSwapOption {
    /// Expired after the expiry date.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.expiry < evaluation_date)
    }
}

/// Prices [`RiskyAssetSwapOption`]s with a normally distributed spread (the
/// calculations of `QuantLib::RiskyAssetSwapOption`, which take the call for
/// the put, against their own comment).
#[derive(Clone)]
pub struct BachelierRiskyAssetSwapOptionEngine {
    discount_curve: Arc<dyn YieldTermStructure>,
    market_spread: Rate,
    volatility: Volatility,
    evaluation_date: Date,
}

impl std::fmt::Debug for BachelierRiskyAssetSwapOptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BachelierRiskyAssetSwapOptionEngine")
            .field("market_spread", &self.market_spread)
            .field("volatility", &self.volatility)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl BachelierRiskyAssetSwapOptionEngine {
    /// Engine with the forward `market_spread` of the swap and the absolute
    /// `volatility` of it, as of `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the volatility is negative.
    pub fn new(
        discount_curve: Arc<dyn YieldTermStructure>,
        market_spread: Rate,
        volatility: Volatility,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            volatility >= 0.0,
            "volatility ({volatility}) must not be negative"
        );
        Ok(Self {
            discount_curve,
            market_spread,
            volatility,
            evaluation_date,
        })
    }
}

impl PricingEngine<RiskyAssetSwapOption> for BachelierRiskyAssetSwapOptionEngine {
    /// The value.
    type Results = Real;

    fn calculate(&self, option: &RiskyAssetSwapOption) -> Result<Real> {
        if option.is_expired(self.evaluation_date)? {
            return Ok(0.0);
        }
        let swap = option.underlying();
        let time = DayCounter::new(Actual365Fixed::new())
            .year_fraction(self.evaluation_date, option.expiry());
        bachelier_black_formula(
            if swap.is_fixed_payer() {
                OptionType::Put
            } else {
                OptionType::Call
            },
            swap.spread(),
            self.market_spread,
            self.volatility * time.sqrt(),
            swap.nominal() * swap.floating_annuity(self.discount_curve.as_ref())?,
        )
    }
}
