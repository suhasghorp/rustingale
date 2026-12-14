//! Options on a basket of assets (`ql/instruments/basketoption.hpp` and
//! `ql/instruments/multiassetoption.hpp`).

use rustingale_core::{Payoff, Real, Result, StrikedPayoff, ql_require};
use rustingale_time::{Date, Exercise};

/// How a basket's prices combine into the one its payoff sees
/// (C++'s `BasketPayoff` subclasses).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BasketType {
    /// The lowest price (`MinBasketPayoff`).
    Min,
    /// The highest price (`MaxBasketPayoff`).
    Max,
    /// The weighted sum of the prices (`AverageBasketPayoff`).
    Average {
        /// One weight per asset.
        weights: Vec<Real>,
    },
    /// The first price less the second (`SpreadBasketPayoff`).
    Spread,
}

/// A payoff on a combination of a basket's prices
/// (`QuantLib::BasketPayoff`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BasketPayoff {
    basket_type: BasketType,
    base_payoff: StrikedPayoff,
}

impl BasketPayoff {
    /// `base_payoff` on the lowest price.
    pub fn min(base_payoff: impl Into<StrikedPayoff>) -> Self {
        Self::new(BasketType::Min, base_payoff)
    }

    /// `base_payoff` on the highest price.
    pub fn max(base_payoff: impl Into<StrikedPayoff>) -> Self {
        Self::new(BasketType::Max, base_payoff)
    }

    /// `base_payoff` on the prices weighted by `weights`.
    pub fn average(base_payoff: impl Into<StrikedPayoff>, weights: Vec<Real>) -> Self {
        Self::new(BasketType::Average { weights }, base_payoff)
    }

    /// `base_payoff` on the plain average of `assets` prices.
    pub fn equally_weighted(base_payoff: impl Into<StrikedPayoff>, assets: usize) -> Self {
        let weights = if assets == 0 {
            Vec::new()
        } else {
            vec![1.0 / assets as Real; assets]
        };
        Self::average(base_payoff, weights)
    }

    /// Fallible constructor for an equally weighted basket payoff, requiring `assets > 0`.
    ///
    /// # Errors
    /// Returns an error if `assets == 0`.
    pub fn try_equally_weighted(
        base_payoff: impl Into<StrikedPayoff>,
        assets: usize,
    ) -> Result<Self> {
        ql_require!(assets > 0, "basket must have at least one asset");
        Ok(Self::equally_weighted(base_payoff, assets))
    }

    /// `base_payoff` on the first price less the second.
    pub fn spread(base_payoff: impl Into<StrikedPayoff>) -> Self {
        Self::new(BasketType::Spread, base_payoff)
    }

    fn new(basket_type: BasketType, base_payoff: impl Into<StrikedPayoff>) -> Self {
        Self {
            basket_type,
            base_payoff: base_payoff.into(),
        }
    }

    /// How the prices combine.
    pub const fn basket_type(&self) -> &BasketType {
        &self.basket_type
    }

    /// The payoff on the combined price.
    pub const fn base_payoff(&self) -> &StrikedPayoff {
        &self.base_payoff
    }

    /// The combined price of `prices` (C++ `accumulate`). The average uses
    /// as many prices as there are weights, or fewer if fewer are given.
    ///
    /// # Errors
    /// Returns an error if `prices` is empty, or if a spread is not given
    /// exactly two.
    pub fn accumulate(&self, prices: &[Real]) -> Result<Real> {
        ql_require!(!prices.is_empty(), "no prices given");
        Ok(match &self.basket_type {
            BasketType::Min => prices.iter().copied().fold(Real::INFINITY, Real::min),
            BasketType::Max => prices.iter().copied().fold(Real::NEG_INFINITY, Real::max),
            BasketType::Average { weights } => weights.iter().zip(prices).map(|(w, p)| w * p).sum(),
            BasketType::Spread => {
                ql_require!(
                    prices.len() == 2,
                    "payoff is only defined for two underlyings"
                );
                prices[0] - prices[1]
            }
        })
    }

    /// The payoff on `prices`.
    ///
    /// # Errors
    /// As [`Self::accumulate`].
    pub fn value(&self, prices: &[Real]) -> Result<Real> {
        Ok(self.base_payoff.value(self.accumulate(prices)?))
    }
}

/// An option on a basket of assets (`QuantLib::BasketOption`, a
/// `MultiAssetOption`). Its results are [`crate::OptionResults`].
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BasketOption {
    payoff: BasketPayoff,
    exercise: Exercise,
}

impl BasketOption {
    /// Option paying `payoff` on `exercise`.
    pub const fn new(payoff: BasketPayoff, exercise: Exercise) -> Self {
        Self { payoff, exercise }
    }

    /// The payoff.
    pub const fn payoff(&self) -> &BasketPayoff {
        &self.payoff
    }

    /// The exercise.
    pub const fn exercise(&self) -> &Exercise {
        &self.exercise
    }
}

impl crate::instrument::Instrument for BasketOption {
    /// The option has expired once its last exercise date is before
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the exercise has no dates.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.exercise.last_date()? < evaluation_date)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::instrument::Instrument;
    use rustingale_core::{OptionType, PlainVanillaPayoff, StrikedTypePayoff};
    use rustingale_time::Month;

    fn call() -> PlainVanillaPayoff {
        PlainVanillaPayoff::new(OptionType::Call, 100.0)
    }

    #[test]
    fn payoffs_combine_the_prices() {
        let prices = [90.0, 120.0, 105.0];
        assert_eq!(BasketPayoff::min(call()).value(&prices).unwrap(), 0.0);
        assert_eq!(
            BasketPayoff::max(call()).accumulate(&prices).unwrap(),
            120.0
        );
        assert_eq!(BasketPayoff::max(call()).value(&prices).unwrap(), 20.0);
        assert_eq!(BasketPayoff::min(call()).accumulate(&prices).unwrap(), 90.0);
        let average = BasketPayoff::average(call(), vec![0.5, 0.25, 0.25]);
        assert_eq!(average.accumulate(&prices).unwrap(), 101.25);
        assert_eq!(average.value(&prices).unwrap(), 1.25);
        // fewer weights than prices: the rest are left out
        assert_eq!(
            BasketPayoff::average(call(), vec![1.0])
                .accumulate(&prices)
                .unwrap(),
            90.0
        );
        let equal = BasketPayoff::equally_weighted(call(), 3);
        assert!((equal.accumulate(&prices).unwrap() - 105.0).abs() < 1e-12);
        assert_eq!(
            equal.basket_type(),
            &BasketType::Average {
                weights: vec![1.0 / 3.0; 3]
            }
        );
        let spread = BasketPayoff::spread(PlainVanillaPayoff::new(OptionType::Put, 5.0));
        assert_eq!(spread.accumulate(&[100.0, 98.0]).unwrap(), 2.0);
        assert_eq!(spread.value(&[100.0, 98.0]).unwrap(), 3.0);
        assert_eq!(spread.base_payoff().strike(), 5.0);

        let err = |r: Result<Real>| r.unwrap_err().to_string();
        assert!(err(spread.accumulate(&prices)).contains("only defined for two underlyings"));
        assert!(err(BasketPayoff::max(call()).value(&[])).contains("no prices given"));
    }

    #[test]
    fn option_expires_after_its_last_date() {
        let date = Date::new(1, Month::June, 2026).unwrap();
        let option = BasketOption::new(BasketPayoff::max(call()), Exercise::european(date));
        assert!(!option.is_expired(date).unwrap());
        assert!(option.is_expired(date + 1).unwrap());
        assert_eq!(option.exercise().last_date().unwrap(), date);
        assert_eq!(option.payoff(), &BasketPayoff::max(call()));
    }
}
