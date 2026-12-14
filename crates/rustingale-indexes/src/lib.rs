//! Financial market indexes (IBOR, Overnight, Swap, BMA, Inflation, and Equity)
//! and explicit historical fixing storage ([`FixingHistory`]) for Rustingale.
//!
//! # Examples
//!
//! ```
//! use rustingale_indexes::{Euribor6M, Index};
//! use rustingale_termstructures::{FlatForward, YieldTermStructure};
//! use rustingale_time::{Date, DayCounter, Month, daycounters::Actual365Fixed};
//! use std::sync::Arc;
//!
//! let eval_date = Date::new(15, Month::January, 2025)?;
//! let dc = DayCounter::new(Actual365Fixed::new());
//! let curve: Arc<dyn YieldTermStructure> = Arc::new(FlatForward::continuous(eval_date, 0.03, dc)?);
//! let euribor = Euribor6M::with_forwarding(Some(curve));
//! let fixing_date = Date::new(17, Month::February, 2025)?;
//! let rate = euribor.fixing(fixing_date, eval_date, false)?;
//! assert!(rate > 0.0);
//! # Ok::<(), rustingale_core::QlError>(())
//! ```

pub mod bma_index;
pub mod equity_index;
pub mod fixing_history;
pub mod ibor;
pub mod ibor_index;
pub mod index;
pub mod inflation;
pub mod inflation_index;
pub mod interest_rate_index;
pub mod quotes;
pub mod region;
pub mod swap;
pub mod swap_index;
pub mod swap_spread_index;

pub use bma_index::{BMAIndex, BmaIndex};
pub use equity_index::EquityIndex;
pub use fixing_history::FixingHistory;
pub use ibor::{
    AUDLibor, Aonia, Bbsw, Bbsw1M, Bbsw2M, Bbsw3M, Bbsw4M, Bbsw5M, Bbsw6M, Bibor, Bibor1M, Bibor1Y,
    Bibor2M, Bibor3M, Bibor6M, BiborSW, Bkbm, Bkbm1M, Bkbm2M, Bkbm3M, Bkbm4M, Bkbm5M, Bkbm6M,
    CADLibor, CADLiborON, CHFLibor, Cdor, Corra, DKKLibor, DailyTenorCHFLibor, DailyTenorEURLibor,
    DailyTenorGBPLibor, DailyTenorJPYLibor, DailyTenorUSDLibor, Destr, EURLibor, EURLibor1M,
    EURLibor1Y, EURLibor3M, EURLibor6M, EURLiborON, Eonia, Estr, EurLibor, Euribor, Euribor1M,
    Euribor1W, Euribor1Y, Euribor3M, Euribor6M, Euribor365, FedFunds, GBPLibor, GBPLiborON,
    JPYLibor, Jibar, Kofr, Mosprime, NZDLibor, Nibor, Nzocr, Pribor, Robor, SEKLibor, Saron,
    Shibor, Shir, Sofr, Sonia, Swestr, THBFIX, TRLibor, Tibor, Tona, Tonar, USDLibor, USDLiborON,
    Wibor, Zaronia, Zibor,
};
pub use ibor_index::{Cdi, CustomIborIndex, DailyTenorLibor, IborIndex, Libor, OvernightIndex};
pub use index::Index;
pub use inflation::{
    AUCPI, AuCpi, EUHICP, EUHICPXT, EuHicp, EuHicpXt, FRHICP, FrHicp, GenericCPI, GenericCpi,
    UKHICP, UKRPI, USCPI, UkHicp, UkRpi, UsCpi, YYAUCPI, YYEUHICP, YYEUHICPXT, YYFRHICP,
    YYGenericCPI, YYUKRPI, YYUSCPI, YYZACPI, YyAuCpi, YyEuHicp, YyEuHicpXt, YyFrHicp, YyGenericCpi,
    YyUkRpi, YyUsCpi, YyZaCpi, ZACPI, ZaCpi,
};
pub use inflation_index::{
    Cpi, CpiInterpolationType, InflationIndex, YoYInflationIndex, ZeroInflationIndex,
};
pub use interest_rate_index::{InterestRateIndex, RateAveragingType};
pub use quotes::{ForwardValueQuote, LastFixingQuote};
pub use region::{
    AustraliaRegion, CustomRegion, EURegion, FranceRegion, GenericRegion, Region, UKRegion,
    USRegion, ZARegion,
};
pub use swap::{
    ChfLiborSwapIsdaFix, EurLiborSwapIfrFix, EurLiborSwapIsdaFixA, EurLiborSwapIsdaFixB,
    EuriborSwapIfrFix, EuriborSwapIsdaFixA, EuriborSwapIsdaFixB, GbpLiborSwapIsdaFix,
    JpyLiborSwapIsdaFixAm, JpyLiborSwapIsdaFixPm, UsdLiborSwapIsdaFixAm, UsdLiborSwapIsdaFixPm,
};
pub use swap_index::{OvernightIndexedSwapIndex, SwapIndex, SwapIndexAtmStrikeProvider};
pub use swap_spread_index::SwapSpreadIndex;
