//! Cryptocurrencies matching `ql/currencies/crypto.hpp` and `ql/currencies/crypto.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Bitcoin (`BTC`, numeric code `10000`).
    BTCCurrency => ("Bitcoin", "BTC", 10000, "BTC", "", 100000, Rounding::none()),
    /// Ethereum (`ETH`, numeric code `10001`).
    ETHCurrency => ("Ethereum", "ETH", 10001, "ETH", "", 100000, Rounding::none()),
    /// Ethereum Classic (`ETC`, numeric code `10002`).
    ETCCurrency => ("Ethereum Classic", "ETC", 10002, "ETC", "", 100000, Rounding::none()),
    /// Bitcoin Cash (`BCH`, numeric code `10003`).
    BCHCurrency => ("Bitcoin Cash", "BCH", 10003, "BCH", "", 100000, Rounding::none()),
    /// Ripple (`XRP`, numeric code `10004`).
    XRPCurrency => ("Ripple", "XRP", 10004, "XRP", "", 100000, Rounding::none()),
    /// Litecoin (`LTC`, numeric code `10005`).
    LTCCurrency => ("Litecoin", "LTC", 10005, "LTC", "", 100000, Rounding::none()),
    /// Dash coin (`DASH`, numeric code `10006`).
    DASHCurrency => ("Dash coin", "DASH", 10006, "DASH", "", 100000, Rounding::none()),
    /// Zcash (`ZEC`, numeric code `10007`).
    ZECCurrency => ("Zcash", "ZEC", 10007, "ZEC", "", 100000, Rounding::none()),
}
