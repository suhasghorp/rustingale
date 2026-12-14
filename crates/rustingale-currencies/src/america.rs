//! American currencies matching `ql/currencies/america.hpp` and `ql/currencies/america.cpp`.

use crate::currency::define_currencies;
use rustingale_core::Rounding;

define_currencies! {
    /// Argentinian peso (`ARS`, numeric code `32`, divided into 100 centavos).
    ARSCurrency => ("Argentinian peso", "ARS", 32, "", "", 100, Rounding::none()),
    /// Brazilian real (`BRL`, numeric code `986`, divided into 100 centavos).
    BRLCurrency => ("Brazilian real", "BRL", 986, "R$", "", 100, Rounding::none()),
    /// Canadian dollar (`CAD`, numeric code `124`, divided into 100 cents).
    CADCurrency => ("Canadian dollar", "CAD", 124, "Can$", "", 100, Rounding::none()),
    /// Chilean peso (`CLP`, numeric code `152`, divided into 100 centavos).
    CLPCurrency => ("Chilean peso", "CLP", 152, "Ch$", "", 100, Rounding::none()),
    /// Colombian peso (`COP`, numeric code `170`, divided into 100 centavos).
    COPCurrency => ("Colombian peso", "COP", 170, "Col$", "", 100, Rounding::none()),
    /// Mexican peso (`MXN`, numeric code `484`, divided into 100 centavos).
    MXNCurrency => ("Mexican peso", "MXN", 484, "Mex$", "", 100, Rounding::none()),
    /// Peruvian nuevo sol (`PEN`, numeric code `604`, divided into 100 centimos).
    PENCurrency => ("Peruvian nuevo sol", "PEN", 604, "S/.", "", 100, Rounding::none()),
    /// Peruvian inti (`PEI`, numeric code `998`, obsoleted by `PEN` since July 1991).
    PEICurrency => ("Peruvian inti", "PEI", 998, "I/.", "", 100, Rounding::none()),
    /// Peruvian sol (`PEH`, numeric code `999`, obsoleted by `PEI` since February 1985).
    PEHCurrency => ("Peruvian sol", "PEH", 999, "S./", "", 100, Rounding::none()),
    /// Trinidad & Tobago dollar (`TTD`, numeric code `780`, divided into 100 cents).
    TTDCurrency => ("Trinidad & Tobago dollar", "TTD", 780, "TT$", "", 100, Rounding::none()),
    /// U.S. dollar (`USD`, numeric code `840`, divided into 100 cents).
    USDCurrency => ("U.S. dollar", "USD", 840, "$", "\u{00A2}", 100, Rounding::none()),
    /// Venezuelan bolivar (`VEB`, numeric code `862`, divided into 100 centimos).
    VEBCurrency => ("Venezuelan bolivar", "VEB", 862, "Bs", "", 100, Rounding::none()),
    /// Mexican Unidad de Inversion (`MXV`, numeric code `979`, unit of account).
    MXVCurrency => ("Mexican Unidad de Inversion", "MXV", 979, "MXV", "", 1, Rounding::none()),
    /// Unidad de Valor Real (`COU`, numeric code `970`, funds code used in Colombia).
    COUCurrency => ("Unidad de Valor Real (UVR) (funds code)", "COU", 970, "COU", "", 100, Rounding::none()),
    /// Unidad de Fomento (`CLF`, numeric code `990`, funds code used in Chile).
    CLFCurrency => ("Unidad de Fomento (funds code)", "CLF", 990, "CLF", "", 1, Rounding::none()),
    /// Uruguayan peso (`UYU`, numeric code `858`, unit of account used in Uruguay).
    UYUCurrency => ("Uruguayan peso", "UYU", 858, "UYU", "", 1, Rounding::none()),
}
