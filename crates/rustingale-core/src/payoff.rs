//! Option payoff abstractions matching the striked-payoff core of
//! `ql/payoff.hpp` and `ql/instruments/payoffs.hpp`.

use std::fmt;

use crate::errors::Result;
use crate::option::OptionType;
use crate::ql_require;
use crate::types::Real;

/// Function of the underlying price at expiry (`QuantLib::Payoff`).
pub trait Payoff: Send + Sync + fmt::Debug {
    /// Payoff name, e.g. `"Vanilla"`.
    fn name(&self) -> &str;
    /// Payoff for the underlying `price`.
    fn value(&self, price: Real) -> Real;
}

/// Payoff with an option type and a strike (`QuantLib::StrikedTypePayoff`).
pub trait StrikedTypePayoff: Payoff {
    /// Call or put.
    fn option_type(&self) -> OptionType;
    /// Strike.
    fn strike(&self) -> Real;
}

/// Plain vanilla payoff `max(ω (S - K), 0)` (`QuantLib::PlainVanillaPayoff`).
///
/// # Examples
///
/// ```
/// use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff};
///
/// let call = PlainVanillaPayoff::new(OptionType::Call, 100.0);
/// assert_eq!(call.value(110.0), 10.0);
/// assert_eq!(call.value(90.0), 0.0);
/// ```
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PlainVanillaPayoff {
    option_type: OptionType,
    strike: Real,
}

impl PlainVanillaPayoff {
    /// Creates a vanilla payoff.
    pub const fn new(option_type: OptionType, strike: Real) -> Self {
        Self {
            option_type,
            strike,
        }
    }
}

impl Payoff for PlainVanillaPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "Vanilla"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        (self.option_type.sign() * (price - self.strike)).max(0.0)
    }
}

impl StrikedTypePayoff for PlainVanillaPayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// Payoff of a forward, `ω (S - K)`, which may be negative
/// (`QuantLib::VanillaForwardPayoff`). Swing options pay it at each exercise.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct VanillaForwardPayoff {
    option_type: OptionType,
    strike: Real,
}

impl VanillaForwardPayoff {
    /// Creates a forward payoff.
    pub const fn new(option_type: OptionType, strike: Real) -> Self {
        Self {
            option_type,
            strike,
        }
    }
}

impl Payoff for VanillaForwardPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "ForwardTypePayoff"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        self.option_type.sign() * (price - self.strike)
    }
}

impl StrikedTypePayoff for VanillaForwardPayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// Payoff with a strike given as a fraction of the price, the moneyness:
/// `S max(ω (1 - m), 0)` (`QuantLib::PercentageStrikePayoff`). A cliquet's
/// periods pay it on the forward-starting strike.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct PercentageStrikePayoff {
    option_type: OptionType,
    moneyness: Real,
}

impl PercentageStrikePayoff {
    /// Payoff of type `option_type` struck at `moneyness` times the price.
    pub const fn new(option_type: OptionType, moneyness: Real) -> Self {
        Self {
            option_type,
            moneyness,
        }
    }
}

impl Payoff for PercentageStrikePayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "PercentageStrike"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        price * (self.option_type.sign() * (1.0 - self.moneyness)).max(0.0)
    }
}

impl StrikedTypePayoff for PercentageStrikePayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    /// The moneyness.
    fn strike(&self) -> Real {
        self.moneyness
    }
}

/// Digital payoff paying `cash` when `ω (S - K) > 0` (`QuantLib::CashOrNothingPayoff`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CashOrNothingPayoff {
    option_type: OptionType,
    strike: Real,
    cash_payoff: Real,
}

impl CashOrNothingPayoff {
    /// Creates a cash-or-nothing payoff.
    pub const fn new(option_type: OptionType, strike: Real, cash_payoff: Real) -> Self {
        Self {
            option_type,
            strike,
            cash_payoff,
        }
    }

    /// Amount paid when in the money.
    pub const fn cash_payoff(&self) -> Real {
        self.cash_payoff
    }
}

impl Payoff for CashOrNothingPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "CashOrNothing"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        if self.option_type.sign() * (price - self.strike) > 0.0 {
            self.cash_payoff
        } else {
            0.0
        }
    }
}

impl StrikedTypePayoff for CashOrNothingPayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// Digital payoff paying the asset `S` when `ω (S - K) > 0` (`QuantLib::AssetOrNothingPayoff`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AssetOrNothingPayoff {
    option_type: OptionType,
    strike: Real,
}

impl AssetOrNothingPayoff {
    /// Creates an asset-or-nothing payoff.
    pub const fn new(option_type: OptionType, strike: Real) -> Self {
        Self {
            option_type,
            strike,
        }
    }
}

impl Payoff for AssetOrNothingPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "AssetOrNothing"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        if self.option_type.sign() * (price - self.strike) > 0.0 {
            price
        } else {
            0.0
        }
    }
}

impl StrikedTypePayoff for AssetOrNothingPayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// Gap payoff `ω (S - K₂)` when `ω (S - K) ≥ 0`, where `K` triggers the payment and
/// `K₂` (the second, or payoff, strike) sets its size (`QuantLib::GapPayoff`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GapPayoff {
    option_type: OptionType,
    strike: Real,
    second_strike: Real,
}

impl GapPayoff {
    /// Creates a gap payoff with trigger `strike` and payoff `second_strike`.
    pub const fn new(option_type: OptionType, strike: Real, second_strike: Real) -> Self {
        Self {
            option_type,
            strike,
            second_strike,
        }
    }

    /// The payoff strike `K₂`.
    pub const fn second_strike(&self) -> Real {
        self.second_strike
    }
}

impl Payoff for GapPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "Gap"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        let sign = self.option_type.sign();
        if sign * (price - self.strike) >= 0.0 {
            sign * (price - self.second_strike)
        } else {
            0.0
        }
    }
}

impl StrikedTypePayoff for GapPayoff {
    fn option_type(&self) -> OptionType {
        self.option_type
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// Checks the range `[strike, second_strike)` of a payoff.
fn check_strike_range(strike: Real, second_strike: Real) -> Result<()> {
    ql_require!(
        strike.is_finite() && second_strike.is_finite() && strike < second_strike,
        "second strike ({second_strike}) must be higher than first strike ({strike})"
    );
    Ok(())
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct SuperFundPayoffRaw {
    strike: Real,
    second_strike: Real,
}

#[cfg(feature = "serde")]
impl TryFrom<SuperFundPayoffRaw> for SuperFundPayoff {
    type Error = crate::errors::QlError;

    fn try_from(raw: SuperFundPayoffRaw) -> Result<Self> {
        Self::new(raw.strike, raw.second_strike)
    }
}

/// Superfund payoff `S / K` when `K ≤ S < K₂` (`QuantLib::SuperFundPayoff`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "SuperFundPayoffRaw")
)]
pub struct SuperFundPayoff {
    strike: Real,
    second_strike: Real,
}

impl SuperFundPayoff {
    /// Payoff on the range from `strike` to `second_strike`.
    ///
    /// # Errors
    /// Returns an error unless `0 < strike < second_strike` and both are finite.
    pub fn new(strike: Real, second_strike: Real) -> Result<Self> {
        ql_require!(
            strike.is_finite() && strike > 0.0,
            "strike ({strike}) must be positive"
        );
        check_strike_range(strike, second_strike)?;
        Ok(Self {
            strike,
            second_strike,
        })
    }

    /// The upper end `K₂` of the range.
    pub const fn second_strike(&self) -> Real {
        self.second_strike
    }
}

impl Payoff for SuperFundPayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "SuperFund"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        if (self.strike..self.second_strike).contains(&price) {
            price / self.strike
        } else {
            0.0
        }
    }
}

impl StrikedTypePayoff for SuperFundPayoff {
    /// A call, as in C++.
    fn option_type(&self) -> OptionType {
        OptionType::Call
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

#[cfg(feature = "serde")]
#[derive(serde::Deserialize)]
struct SuperSharePayoffRaw {
    strike: Real,
    second_strike: Real,
    cash_payoff: Real,
}

#[cfg(feature = "serde")]
impl TryFrom<SuperSharePayoffRaw> for SuperSharePayoff {
    type Error = crate::errors::QlError;

    fn try_from(raw: SuperSharePayoffRaw) -> Result<Self> {
        Self::new(raw.strike, raw.second_strike, raw.cash_payoff)
    }
}

/// Supershare payoff: a fixed amount when `K ≤ S < K₂`
/// (`QuantLib::SuperSharePayoff`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(
    feature = "serde",
    derive(serde::Serialize, serde::Deserialize),
    serde(try_from = "SuperSharePayoffRaw")
)]
pub struct SuperSharePayoff {
    strike: Real,
    second_strike: Real,
    cash_payoff: Real,
}

impl SuperSharePayoff {
    /// Pays `cash_payoff` on the range from `strike` to `second_strike`.
    ///
    /// # Errors
    /// Returns an error unless `strike < second_strike` and both are finite.
    pub fn new(strike: Real, second_strike: Real, cash_payoff: Real) -> Result<Self> {
        check_strike_range(strike, second_strike)?;
        Ok(Self {
            strike,
            second_strike,
            cash_payoff,
        })
    }

    /// The upper end `K₂` of the range.
    pub const fn second_strike(&self) -> Real {
        self.second_strike
    }

    /// The amount paid.
    pub const fn cash_payoff(&self) -> Real {
        self.cash_payoff
    }
}

impl Payoff for SuperSharePayoff {
    #[expect(
        clippy::unnecessary_literal_bound,
        reason = "Payoff trait returns &str so custom payoffs can borrow owned names"
    )]
    fn name(&self) -> &str {
        "SuperShare"
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        if (self.strike..self.second_strike).contains(&price) {
            self.cash_payoff
        } else {
            0.0
        }
    }
}

impl StrikedTypePayoff for SuperSharePayoff {
    /// A call, as in C++.
    fn option_type(&self) -> OptionType {
        OptionType::Call
    }

    fn strike(&self) -> Real {
        self.strike
    }
}

/// The striked payoffs a vanilla option can have. The superfund and
/// supershare ones have no closed-form calculator (nor in C++), only
/// numerical engines.
///
/// C++ dispatches on the payoff's dynamic type with an acyclic visitor and fails at
/// run time on anything else; this closed enum makes the supported set explicit.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum StrikedPayoff {
    /// [`PlainVanillaPayoff`].
    PlainVanilla(PlainVanillaPayoff),
    /// [`CashOrNothingPayoff`].
    CashOrNothing(CashOrNothingPayoff),
    /// [`AssetOrNothingPayoff`].
    AssetOrNothing(AssetOrNothingPayoff),
    /// [`GapPayoff`].
    Gap(GapPayoff),
    /// [`SuperFundPayoff`].
    SuperFund(SuperFundPayoff),
    /// [`SuperSharePayoff`].
    SuperShare(SuperSharePayoff),
}

impl Payoff for StrikedPayoff {
    #[inline]
    fn name(&self) -> &str {
        match self {
            Self::PlainVanilla(p) => p.name(),
            Self::CashOrNothing(p) => p.name(),
            Self::AssetOrNothing(p) => p.name(),
            Self::Gap(p) => p.name(),
            Self::SuperFund(p) => p.name(),
            Self::SuperShare(p) => p.name(),
        }
    }

    #[inline]
    fn value(&self, price: Real) -> Real {
        match self {
            Self::PlainVanilla(p) => p.value(price),
            Self::CashOrNothing(p) => p.value(price),
            Self::AssetOrNothing(p) => p.value(price),
            Self::Gap(p) => p.value(price),
            Self::SuperFund(p) => p.value(price),
            Self::SuperShare(p) => p.value(price),
        }
    }
}

impl StrikedTypePayoff for StrikedPayoff {
    #[inline]
    fn option_type(&self) -> OptionType {
        match self {
            Self::PlainVanilla(p) => p.option_type(),
            Self::CashOrNothing(p) => p.option_type(),
            Self::AssetOrNothing(p) => p.option_type(),
            Self::Gap(p) => p.option_type(),
            Self::SuperFund(p) => p.option_type(),
            Self::SuperShare(p) => p.option_type(),
        }
    }

    #[inline]
    fn strike(&self) -> Real {
        match self {
            Self::PlainVanilla(p) => p.strike(),
            Self::CashOrNothing(p) => p.strike(),
            Self::AssetOrNothing(p) => p.strike(),
            Self::Gap(p) => p.strike(),
            Self::SuperFund(p) => p.strike(),
            Self::SuperShare(p) => p.strike(),
        }
    }
}

impl From<PlainVanillaPayoff> for StrikedPayoff {
    fn from(p: PlainVanillaPayoff) -> Self {
        Self::PlainVanilla(p)
    }
}

impl From<CashOrNothingPayoff> for StrikedPayoff {
    fn from(p: CashOrNothingPayoff) -> Self {
        Self::CashOrNothing(p)
    }
}

impl From<AssetOrNothingPayoff> for StrikedPayoff {
    fn from(p: AssetOrNothingPayoff) -> Self {
        Self::AssetOrNothing(p)
    }
}

impl From<GapPayoff> for StrikedPayoff {
    fn from(p: GapPayoff) -> Self {
        Self::Gap(p)
    }
}

impl From<SuperFundPayoff> for StrikedPayoff {
    fn from(p: SuperFundPayoff) -> Self {
        Self::SuperFund(p)
    }
}

impl From<SuperSharePayoff> for StrikedPayoff {
    fn from(p: SuperSharePayoff) -> Self {
        Self::SuperShare(p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn plain_vanilla_values() {
        let call = PlainVanillaPayoff::new(OptionType::Call, 1.0);
        let put = PlainVanillaPayoff::new(OptionType::Put, 1.0);
        assert_eq!(call.value(1.5), 0.5);
        assert_eq!(call.value(0.5), 0.0);
        assert_eq!(put.value(0.5), 0.5);
        assert_eq!(put.strike(), 1.0);
        assert_eq!(put.option_type(), OptionType::Put);
    }

    #[test]
    fn percentage_strike_values() {
        let call = PercentageStrikePayoff::new(OptionType::Call, 0.9);
        let put = PercentageStrikePayoff::new(OptionType::Put, 1.25);
        assert!((call.value(50.0) - 5.0).abs() < 1e-12);
        assert!((put.value(40.0) - 10.0).abs() < 1e-12);
        assert_eq!(
            PercentageStrikePayoff::new(OptionType::Call, 1.1).value(50.0),
            0.0
        );
        assert_eq!(
            PercentageStrikePayoff::new(OptionType::Put, 0.9).value(50.0),
            0.0
        );
        assert_eq!(put.strike(), 1.25);
        assert_eq!(put.option_type(), OptionType::Put);
        assert_eq!(call.name(), "PercentageStrike");
    }

    #[test]
    fn cash_or_nothing_values() {
        let call = CashOrNothingPayoff::new(OptionType::Call, 1.0, 0.01);
        let put = CashOrNothingPayoff::new(OptionType::Put, 1.0, 0.01);
        assert_eq!(call.value(1.5), 0.01);
        assert_eq!(call.value(1.0), 0.0);
        assert_eq!(put.value(0.5), 0.01);
        assert_eq!(put.value(1.5), 0.0);
        assert_eq!(call.cash_payoff(), 0.01);
    }

    #[test]
    fn asset_or_nothing_and_gap_values() {
        let aon = AssetOrNothingPayoff::new(OptionType::Put, 1.0);
        assert_eq!(aon.value(0.5), 0.5);
        assert_eq!(aon.value(1.0), 0.0);
        let gap = GapPayoff::new(OptionType::Call, 1.0, 1.2);
        assert!((gap.value(1.0) - -0.2).abs() < 1e-15);
        assert_eq!(gap.value(0.9), 0.0);
        let put_gap = StrikedPayoff::from(GapPayoff::new(OptionType::Put, 1.0, 1.2));
        assert!((put_gap.value(1.0) - 0.2).abs() < 1e-15);
        assert_eq!(put_gap.strike(), 1.0);
        assert_eq!(put_gap.name(), "Gap");
    }

    #[test]
    fn super_fund_and_super_share_values() {
        let fund = StrikedPayoff::from(SuperFundPayoff::new(100.0, 110.0).unwrap());
        let share = StrikedPayoff::from(SuperSharePayoff::new(100.0, 110.0, 5.0).unwrap());
        for (price, of_fund, of_share) in [
            (99.9, 0.0, 0.0),
            (100.0, 1.0, 5.0),
            (105.0, 1.05, 5.0),
            (110.0, 0.0, 0.0),
        ] {
            assert_eq!(fund.value(price), of_fund);
            assert_eq!(share.value(price), of_share);
        }
        assert_eq!(fund.name(), "SuperFund");
        assert_eq!(share.name(), "SuperShare");
        assert_eq!(share.strike(), 100.0);
        assert_eq!(fund.option_type(), OptionType::Call);
        assert!(SuperFundPayoff::new(0.0, 110.0).is_err());
        assert!(SuperFundPayoff::new(110.0, 110.0).is_err());
        assert!(SuperFundPayoff::new(Real::NAN, 110.0).is_err());
        assert!(SuperFundPayoff::new(100.0, Real::NAN).is_err());
        assert!(SuperFundPayoff::new(Real::INFINITY, 110.0).is_err());
        assert!(SuperSharePayoff::new(110.0, 100.0, 5.0).is_err());
        assert!(SuperSharePayoff::new(Real::NAN, 100.0, 5.0).is_err());
        assert!(SuperSharePayoff::new(100.0, Real::INFINITY, 5.0).is_err());
    }

    #[test]
    fn vanilla_forward_values() {
        let call = VanillaForwardPayoff::new(OptionType::Call, 100.0);
        let put = VanillaForwardPayoff::new(OptionType::Put, 100.0);
        assert_eq!(call.name(), "ForwardTypePayoff");
        assert_eq!(call.value(110.0), 10.0);
        assert_eq!(call.value(90.0), -10.0);
        assert_eq!(put.value(90.0), 10.0);
        assert_eq!(put.value(110.0), -10.0);
    }
}
