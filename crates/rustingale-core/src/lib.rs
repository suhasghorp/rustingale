//! Core primitive types, error handling, floating-point comparisons, rounding,
//! compounding, positions, option types, quotes, and prices for Rustingale.

pub mod comparison;
pub mod compounding;
pub mod constants;
pub mod errors;
pub mod option;
pub mod payoff;
pub mod position;
pub mod prices;
pub mod quote;
pub mod rounding;
pub mod types;

pub use comparison::{close, close_enough, close_enough_n, close_n};
pub use compounding::Compounding;
pub use errors::{QlError, Result};
pub use option::OptionType;
pub use payoff::{
    AssetOrNothingPayoff, CashOrNothingPayoff, GapPayoff, Payoff, PercentageStrikePayoff,
    PlainVanillaPayoff, StrikedPayoff, StrikedTypePayoff, SuperFundPayoff, SuperSharePayoff,
    VanillaForwardPayoff,
};
pub use position::Position;
pub use prices::{IntervalPrice, IntervalPriceType, PriceType, mid_equivalent, mid_safe};
pub use quote::{CompositeQuote, DerivedQuote, MultiCompositeQuote, Quote, SimpleQuote};
pub use rounding::{Rounding, RoundingType};
pub use types::{
    BigInteger, BigNatural, Decimal, DiscountFactor, Integer, Natural, Probability, QL_EPSILON,
    QL_MAX_INTEGER, QL_MAX_REAL, QL_MIN_INTEGER, QL_MIN_POSITIVE_REAL, QL_MIN_REAL, Rate, Real,
    Size, Spread, Time, Volatility,
};
