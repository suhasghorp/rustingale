//! Oceanian currencies matching `ql/currencies/oceania.hpp` and `ql/currencies/oceania.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Australian dollar (`AUD`, numeric code `36`, divided into 100 cents).
    AUDCurrency => ("Australian dollar", "AUD", 36, "A$", "", 100, Rounding::none()),
    /// New Zealand dollar (`NZD`, numeric code `554`, divided into 100 cents).
    NZDCurrency => ("New Zealand dollar", "NZD", 554, "NZ$", "", 100, Rounding::none()),
}
