//! African currencies matching `ql/currencies/africa.hpp` and `ql/currencies/africa.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Angolan kwanza (`AOA`, numeric code `973`, divided into 100 cêntimo).
    AOACurrency => ("Angolan kwanza", "AOA", 973, "AOA", "", 100, Rounding::none()),
    /// Botswanan pula (`BWP`, numeric code `72`, divided into 100 thebe).
    BWPCurrency => ("Botswanan pula", "BWP", 72, "P", "", 100, Rounding::none()),
    /// Egyptian pound (`EGP`, numeric code `818`, divided into 100 piastres).
    EGPCurrency => ("Egyptian pound", "EGP", 818, "EGP", "", 100, Rounding::none()),
    /// Ethiopian birr (`ETB`, numeric code `230`, divided into 100 santim).
    ETBCurrency => ("Ethiopian birr", "ETB", 230, "ETB", "", 100, Rounding::none()),
    /// Ghanaian cedi (`GHS`, numeric code `936`, divided into 100 pesewas).
    GHSCurrency => ("Ghanaian cedi", "GHS", 936, "GHS", "", 100, Rounding::none()),
    /// Kenyan shilling (`KES`, numeric code `404`, divided into 100 cents).
    KESCurrency => ("Kenyan shilling", "KES", 404, "KES", "", 100, Rounding::none()),
    /// Moroccan dirham (`MAD`, numeric code `504`, divided into 100 santim).
    MADCurrency => ("Moroccan dirham", "MAD", 504, "MAD", "", 100, Rounding::none()),
    /// Mauritian rupee (`MUR`, numeric code `480`, divided into 100 cents).
    MURCurrency => ("Mauritian rupee", "MUR", 480, "MUR", "", 100, Rounding::none()),
    /// Nigerian Naira (`NGN`, numeric code `566`, divided into 100 kobo).
    NGNCurrency => ("Nigerian Naira", "NGN", 566, "N", "K", 100, Rounding::none()),
    /// Tunisian dinar (`TND`, numeric code `788`, divided into 1000 millim).
    TNDCurrency => ("Tunisian dinar", "TND", 788, "TND", "", 1000, Rounding::none()),
    /// Ugandan shilling (`UGX`, numeric code `800`, no subdivisions).
    UGXCurrency => ("Ugandan shilling", "UGX", 800, "UGX", "", 1, Rounding::none()),
    /// West African CFA franc (`XOF`, numeric code `952`, divided into 100 centime).
    XOFCurrency => ("West African CFA franc", "XOF", 952, "XOF", "", 100, Rounding::none()),
    /// South-African rand (`ZAR`, numeric code `710`, divided into 100 cents).
    ZARCurrency => ("South-African rand", "ZAR", 710, "R", "", 100, Rounding::none()),
    /// Zambian kwacha (`ZMW`, numeric code `967`, divided into 100 ngwee).
    ZMWCurrency => ("Zambian kwacha", "ZMW", 967, "ZMW", "", 100, Rounding::none()),
}
