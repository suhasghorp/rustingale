//! European currencies matching `ql/currencies/europe.hpp` and `ql/currencies/europe.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Bulgarian lev (`BGL`, numeric code `100`, divided into 100 stotinki).
    BGLCurrency => ("Bulgarian lev", "BGL", 100, "lv", "", 100, Rounding::none()),
    /// Bulgarian lev (`BGN`, numeric code `975`, divided into 100 stotinki).
    BGNCurrency => ("Bulgarian lev", "BGN", 975, "BGN", "", 100, Rounding::none()),
    /// Belarussian ruble (`BYR`, numeric code `974`, no subdivisions).
    BYRCurrency => ("Belarussian ruble", "BYR", 974, "BR", "", 1, Rounding::none()),
    /// Swiss franc (`CHF`, numeric code `756`, divided into 100 cents).
    CHFCurrency => ("Swiss franc", "CHF", 756, "SwF", "", 100, Rounding::none()),
    /// Czech koruna (`CZK`, numeric code `203`, divided into 100 haleru).
    CZKCurrency => ("Czech koruna", "CZK", 203, "Kc", "", 100, Rounding::none()),
    /// Danish krone (`DKK`, numeric code `208`, divided into 100 øre).
    DKKCurrency => ("Danish krone", "DKK", 208, "Dkr", "", 100, Rounding::none()),
    /// Estonian kroon (`EEK`, numeric code `233`, divided into 100 senti).
    EEKCurrency => ("Estonian kroon", "EEK", 233, "KR", "", 100, Rounding::none()),
    /// European Euro (`EUR`, numeric code `978`, divided into 100 cents, closest rounding to 2 decimals).
    EURCurrency => ("European Euro", "EUR", 978, "", "", 100, Rounding::closest(2)),
    /// British pound sterling (`GBP`, numeric code `826`, divided into 100 pence).
    GBPCurrency => ("British pound sterling", "GBP", 826, "\u{00A3}", "p", 100, Rounding::none()),
    /// Georgian lari (`GEL`, numeric code `981`, divided into 100 tetri).
    GELCurrency => ("Georgian lari", "GEL", 981, "GEL", "", 100, Rounding::none()),
    /// Hungarian forint (`HUF`, numeric code `348`, no subdivisions).
    HUFCurrency => ("Hungarian forint", "HUF", 348, "Ft", "", 1, Rounding::none()),
    /// Icelandic krona (`ISK`, numeric code `352`, divided into 100 aurar).
    ISKCurrency => ("Iceland krona", "ISK", 352, "IKr", "", 100, Rounding::none()),
    /// Lithuanian litas (`LTL`, numeric code `440`, divided into 100 centu).
    LTLCurrency => ("Lithuanian litas", "LTL", 440, "Lt", "", 100, Rounding::none()),
    /// Latvian lat (`LVL`, numeric code `428`, divided into 100 santims).
    LVLCurrency => ("Latvian lat", "LVL", 428, "Ls", "", 100, Rounding::none()),
    /// Macedonian denar (`MKD`, numeric code `807`, divided into 100 deni).
    MKDCurrency => ("Macedonian denar", "MKD", 807, "den", "", 100, Rounding::none()),
    /// Norwegian krone (`NOK`, numeric code `578`, divided into 100 øre).
    NOKCurrency => ("Norwegian krone", "NOK", 578, "NKr", "", 100, Rounding::none()),
    /// Polish zloty (`PLN`, numeric code `985`, divided into 100 groszy).
    PLNCurrency => ("Polish zloty", "PLN", 985, "zl", "", 100, Rounding::none()),
    /// Romanian leu (`ROL`, numeric code `642`, obsoleted by `RON` since July 2005).
    ROLCurrency => ("Romanian leu", "ROL", 642, "L", "", 100, Rounding::none()),
    /// Romanian new leu (`RON`, numeric code `946`, divided into 100 bani).
    RONCurrency => ("Romanian new leu", "RON", 946, "L", "", 100, Rounding::none()),
    /// Serbian dinar (`RSD`, numeric code `941`, divided into 100 para).
    RSDCurrency => ("Serbian dinar", "RSD", 941, "RSD", "", 100, Rounding::none()),
    /// Russian ruble (`RUB`, numeric code `643`, divided into 100 kopeyki).
    RUBCurrency => ("Russian ruble", "RUB", 643, "", "", 100, Rounding::none()),
    /// Swedish krona (`SEK`, numeric code `752`, divided into 100 öre).
    SEKCurrency => ("Swedish krona", "SEK", 752, "kr", "", 100, Rounding::none()),
    /// Slovenian tolar (`SIT`, numeric code `705`, divided into 100 stotinov).
    SITCurrency => ("Slovenian tolar", "SIT", 705, "SlT", "", 100, Rounding::none()),
    /// Turkish lira (`TRL`, numeric code `792`, obsoleted by `TRY` since 2005).
    TRLCurrency => ("Turkish lira", "TRL", 792, "TL", "", 100, Rounding::none()),
    /// New Turkish lira (`TRY`, numeric code `949`, divided into 100 new kurus).
    TRYCurrency => ("New Turkish lira", "TRY", 949, "YTL", "", 100, Rounding::none()),
    /// Ukrainian hryvnia (`UAH`, numeric code `980`, divided into 100 kopiykas).
    UAHCurrency => ("Ukrainian hryvnia", "UAH", 980, "hrn", "", 100, Rounding::none()),
    // Currencies obsoleted by Euro
    /// Austrian shilling (`ATS`, numeric code `40`, obsoleted by `EUR` since 1999).
    ATSCurrency => ("Austrian shilling", "ATS", 40, "", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Belgian franc (`BEF`, numeric code `56`, obsoleted by `EUR` since 1999).
    BEFCurrency => ("Belgian franc", "BEF", 56, "", "", 1, Rounding::none(), EURCurrency::currency()),
    /// Cyprus pound (`CYP`, numeric code `196`, obsoleted by `EUR` since 2008).
    CYPCurrency => ("Cyprus pound", "CYP", 196, "\u{00A3}C", "", 100, Rounding::none()),
    /// Deutsche mark (`DEM`, numeric code `276`, obsoleted by `EUR` since 1999).
    DEMCurrency => ("Deutsche mark", "DEM", 276, "DM", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Spanish peseta (`ESP`, numeric code `724`, obsoleted by `EUR` since 1999).
    ESPCurrency => ("Spanish peseta", "ESP", 724, "Pta", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Finnish markka (`FIM`, numeric code `246`, obsoleted by `EUR` since 1999).
    FIMCurrency => ("Finnish markka", "FIM", 246, "mk", "", 100, Rounding::none(), EURCurrency::currency()),
    /// French franc (`FRF`, numeric code `250`, obsoleted by `EUR` since 1999).
    FRFCurrency => ("French franc", "FRF", 250, "", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Greek drachma (`GRD`, numeric code `300`, obsoleted by `EUR` since 2001).
    GRDCurrency => ("Greek drachma", "GRD", 300, "", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Croatian kuna (`HRK`, numeric code `191`, obsoleted by `EUR` since 2023).
    HRKCurrency => ("Croatian kuna", "HRK", 191, "HRK", "", 100, Rounding::none()),
    /// Irish punt (`IEP`, numeric code `372`, obsoleted by `EUR` since 1999).
    IEPCurrency => ("Irish punt", "IEP", 372, "", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Italian lira (`ITL`, numeric code `380`, obsoleted by `EUR` since 1999).
    ITLCurrency => ("Italian lira", "ITL", 380, "L", "", 1, Rounding::none(), EURCurrency::currency()),
    /// Luxembourg franc (`LUF`, numeric code `442`, obsoleted by `EUR` since 1999).
    LUFCurrency => ("Luxembourg franc", "LUF", 442, "F", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Maltese lira (`MTL`, numeric code `470`, obsoleted by `EUR` since 2008).
    MTLCurrency => ("Maltese lira", "MTL", 470, "Lm", "", 100, Rounding::none()),
    /// Dutch guilder (`NLG`, numeric code `528`, obsoleted by `EUR` since 1999).
    NLGCurrency => ("Dutch guilder", "NLG", 528, "f", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Portuguese escudo (`PTE`, numeric code `620`, obsoleted by `EUR` since 1999).
    PTECurrency => ("Portuguese escudo", "PTE", 620, "Esc", "", 100, Rounding::none(), EURCurrency::currency()),
    /// Slovak koruna (`SKK`, numeric code `703`, obsoleted by `EUR` since 2009).
    SKKCurrency => ("Slovak koruna", "SKK", 703, "Sk", "", 100, Rounding::none()),
}
