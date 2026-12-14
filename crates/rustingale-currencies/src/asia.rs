//! Asian currencies matching `ql/currencies/asia.hpp` and `ql/currencies/asia.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Bangladesh taka (`BDT`, numeric code `50`, divided into 100 paisa).
    BDTCurrency => ("Bangladesh taka", "BDT", 50, "Bt", "", 100, Rounding::none()),
    /// Chinese yuan (`CNY`, numeric code `156`, divided into 100 fen).
    CNYCurrency => ("Chinese yuan", "CNY", 156, "Y", "", 100, Rounding::none()),
    /// Hong Kong dollar (`HKD`, numeric code `344`, divided into 100 cents).
    HKDCurrency => ("Hong Kong dollar", "HKD", 344, "HK$", "", 100, Rounding::none()),
    /// Indonesian Rupiah (`IDR`, numeric code `360`, divided into 100 sen).
    IDRCurrency => ("Indonesian Rupiah", "IDR", 360, "Rp", "", 100, Rounding::none()),
    /// Israeli shekel (`ILS`, numeric code `376`, divided into 100 agorot).
    ILSCurrency => ("Israeli shekel", "ILS", 376, "NIS", "", 100, Rounding::none()),
    /// Indian rupee (`INR`, numeric code `356`, divided into 100 paise).
    INRCurrency => ("Indian rupee", "INR", 356, "Rs", "", 100, Rounding::none()),
    /// Iraqi dinar (`IQD`, numeric code `368`, divided into 1000 fils).
    IQDCurrency => ("Iraqi dinar", "IQD", 368, "ID", "", 1000, Rounding::none()),
    /// Iranian rial (`IRR`, numeric code `364`, no subdivisions).
    IRRCurrency => ("Iranian rial", "IRR", 364, "Rls", "", 1, Rounding::none()),
    /// Japanese yen (`JPY`, numeric code `392`, divided into 100 sen).
    JPYCurrency => ("Japanese yen", "JPY", 392, "\u{00A5}", "", 100, Rounding::none()),
    /// South-Korean won (`KRW`, numeric code `410`, divided into 100 chon).
    KRWCurrency => ("South-Korean won", "KRW", 410, "W", "", 100, Rounding::none()),
    /// Kuwaiti dinar (`KWD`, numeric code `414`, divided into 1000 fils).
    KWDCurrency => ("Kuwaiti dinar", "KWD", 414, "KD", "", 1000, Rounding::none()),
    /// Kazakhstani Tenge (`KZT`, numeric code `398`, divided into 100 tijin).
    KZTCurrency => ("Kazakstanti Tenge", "KZT", 398, "Kzt", "", 100, Rounding::none()),
    /// Malaysian Ringgit (`MYR`, numeric code `458`, divided into 100 sen).
    MYRCurrency => ("Malaysian Ringgit", "MYR", 458, "RM", "", 100, Rounding::none()),
    /// Nepal rupee (`NPR`, numeric code `524`, divided into 100 paise).
    NPRCurrency => ("Nepal rupee", "NPR", 524, "NRs", "", 100, Rounding::none()),
    /// Pakistani rupee (`PKR`, numeric code `586`, divided into 100 paisa).
    PKRCurrency => ("Pakistani rupee", "PKR", 586, "Rs", "", 100, Rounding::none()),
    /// Saudi riyal (`SAR`, numeric code `682`, divided into 100 halalat).
    SARCurrency => ("Saudi riyal", "SAR", 682, "SRls", "", 100, Rounding::none()),
    /// Singapore dollar (`SGD`, numeric code `702`, divided into 100 cents).
    SGDCurrency => ("Singapore dollar", "SGD", 702, "S$", "", 100, Rounding::none()),
    /// Thai baht (`THB`, numeric code `764`, divided into 100 stang).
    THBCurrency => ("Thai baht", "THB", 764, "Bht", "", 100, Rounding::none()),
    /// Taiwan dollar (`TWD`, numeric code `901`, divided into 100 cents).
    TWDCurrency => ("Taiwan dollar", "TWD", 901, "NT$", "", 100, Rounding::none()),
    /// Vietnamese Dong (`VND`, numeric code `704`, divided into 100 xu).
    VNDCurrency => ("Vietnamese Dong", "VND", 704, "", "", 100, Rounding::none()),
    /// Qatari riyal (`QAR`, numeric code `634`, divided into 100 diram).
    QARCurrency => ("Qatari riyal", "QAR", 634, "QAR", "", 100, Rounding::none()),
    /// Bahraini dinar (`BHD`, numeric code `48`, divided into 1000 fils).
    BHDCurrency => ("Bahraini dinar", "BHD", 48, "BHD", "", 1000, Rounding::none()),
    /// Omani rial (`OMR`, numeric code `512`, divided into 1000 baisa).
    OMRCurrency => ("Omani rial", "OMR", 512, "OMR", "", 1000, Rounding::none()),
    /// Jordanian dinar (`JOD`, numeric code `400`, divided into 1000 qirshes).
    JODCurrency => ("Jordanian dinar", "JOD", 400, "JOD", "", 1000, Rounding::none()),
    /// United Arab Emirates dirham (`AED`, numeric code `784`, divided into 100 fils).
    AEDCurrency => ("United Arab Emirates dirham", "AED", 784, "AED", "", 100, Rounding::none()),
    /// Philippine peso (`PHP`, numeric code `608`, divided into 100 centavo).
    PHPCurrency => ("Philippine peso", "PHP", 608, "PHP", "", 100, Rounding::none()),
    /// Chinese yuan (Hong Kong) (`CNH`, numeric code `156`, divided into 100 fen).
    CNHCurrency => ("Chinese yuan (Hong Kong)", "CNH", 156, "CNH", "", 100, Rounding::none()),
    /// Sri Lankan rupee (`LKR`, numeric code `144`, divided into 100 cents).
    LKRCurrency => ("Sri Lankan rupee", "LKR", 144, "LKR", "", 100, Rounding::none()),
    /// Uzbekistani Som (`UZS`, numeric code `860`, divided into 100 tiyin).
    UZSCurrency => ("Uzbekistani Som", "UZS", 860, "UZS", "", 100, Rounding::none()),
}
