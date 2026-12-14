//! Concrete IBOR and Overnight interest-rate index implementations matching
//! `ql/indexes/ibor/*.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::ibor_index::{
    DailyTenorLibor, IborIndex, Libor, OvernightIndex, build_eurlibor, libor_convention, libor_eom,
};
use crate::index::Index;
use crate::interest_rate_index::InterestRateIndex;
use rustingale_core::{Natural, QlError, Rate, Real, Result};
use rustingale_currencies::{
    AUDCurrency, CADCurrency, CHFCurrency, CNYCurrency, CZKCurrency, Currency, DKKCurrency,
    EURCurrency, GBPCurrency, ILSCurrency, JPYCurrency, KRWCurrency, NOKCurrency, NZDCurrency,
    PLNCurrency, RONCurrency, RUBCurrency, SEKCurrency, THBCurrency, TRYCurrency, USDCurrency,
    ZARCurrency,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::calendars::{
    Australia, Canada, China, ChinaMarket, CzechRepublic, Denmark, Israel, IsraelMarket, Japan,
    NewZealand, Norway, Poland, PolandMarket, Romania, Russia, SouthAfrica, SouthKorea,
    SouthKoreaMarket, Sweden, Switzerland, Target, Thailand, Turkey, UnitedKingdom,
    UnitedKingdomMarket, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual360, Actual365Fixed, ActualActual, ActualActualConvention,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::ops::Deref;
use std::sync::Arc;

macro_rules! impl_ibor_wrapper {
    ($name:ident) => {
        impl $name {
            /// Attaches a shared [`FixingHistory`] to this index.
            pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
                self.0 = self.0.with_fixing_history(fixing_history);
                self
            }

            /// Returns a clone linked to a different forwarding curve.
            pub fn clone_with_forwarding(
                &self,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Self {
                Self(self.0.clone_with_forwarding(forwarding))
            }

            /// Converts into [`IborIndex`].
            #[inline]
            pub fn into_ibor(self) -> IborIndex {
                self.0.into()
            }
        }

        impl Deref for $name {
            type Target = IborIndex;

            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl From<$name> for IborIndex {
            fn from(idx: $name) -> Self {
                idx.0.into()
            }
        }

        impl Index for $name {
            fn name(&self) -> String {
                self.0.name()
            }

            fn fixing_calendar(&self) -> Calendar {
                self.0.fixing_calendar()
            }

            fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
                self.0.is_valid_fixing_date(fixing_date)
            }

            fn fixing_history(&self) -> &FixingHistory {
                self.0.fixing_history()
            }

            fn fixing(
                &self,
                fixing_date: Date,
                eval_date: Date,
                forecast_todays_fixing: bool,
            ) -> Result<Real> {
                self.0
                    .fixing(fixing_date, eval_date, forecast_todays_fixing)
            }
        }

        impl InterestRateIndex for $name {
            fn family_name(&self) -> &str {
                self.0.family_name()
            }

            fn tenor(&self) -> Period {
                self.0.tenor()
            }

            fn fixing_days(&self) -> Natural {
                self.0.fixing_days()
            }

            fn currency(&self) -> &Currency {
                self.0.currency()
            }

            fn day_counter(&self) -> &DayCounter {
                self.0.day_counter()
            }

            fn fixing_date(&self, value_date: Date) -> Result<Date> {
                self.0.fixing_date(value_date)
            }

            fn value_date(&self, fixing_date: Date) -> Result<Date> {
                self.0.value_date(fixing_date)
            }

            fn maturity_date(&self, value_date: Date) -> Result<Date> {
                self.0.maturity_date(value_date)
            }

            fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
                self.0.forecast_fixing(fixing_date)
            }
        }
    };
}

macro_rules! define_overnight_index {
    ($(#[$meta:meta])* $name:ident, $family:expr, $ccy:expr, $cal:expr, $dc:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(OvernightIndex);

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a new instance without a forwarding curve.
            pub fn new() -> Self {
                Self::with_forwarding(None)
            }

            /// Creates a new instance with an optional forwarding [`YieldTermStructure`].
            pub fn with_forwarding(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
                Self(OvernightIndex::with_forwarding(
                    $family,
                    0,
                    $ccy,
                    $cal,
                    $dc,
                    forwarding,
                ))
            }

            /// Attaches a shared [`FixingHistory`] to this index.
            pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
                self.0 = self.0.with_fixing_history(fixing_history);
                self
            }

            /// Returns a clone linked to a different forwarding curve.
            pub fn clone_with_forwarding(
                &self,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Self {
                Self(self.0.clone_with_forwarding(forwarding))
            }

            /// Converts into [`OvernightIndex`].
            #[inline]
            pub fn into_overnight(self) -> OvernightIndex {
                self.0
            }

            /// Converts into [`IborIndex`].
            #[inline]
            pub fn into_ibor(self) -> IborIndex {
                self.0.into_ibor()
            }
        }

        impl Deref for $name {
            type Target = OvernightIndex;

            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl From<$name> for OvernightIndex {
            fn from(idx: $name) -> Self {
                idx.0
            }
        }

        impl From<$name> for IborIndex {
            fn from(idx: $name) -> Self {
                idx.0.into_ibor()
            }
        }

        impl Index for $name {
            fn name(&self) -> String {
                self.0.name()
            }

            fn fixing_calendar(&self) -> Calendar {
                self.0.fixing_calendar()
            }

            fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
                self.0.is_valid_fixing_date(fixing_date)
            }

            fn fixing_history(&self) -> &FixingHistory {
                self.0.fixing_history()
            }

            fn fixing(
                &self,
                fixing_date: Date,
                eval_date: Date,
                forecast_todays_fixing: bool,
            ) -> Result<Real> {
                self.0.fixing(fixing_date, eval_date, forecast_todays_fixing)
            }
        }

        impl InterestRateIndex for $name {
            fn family_name(&self) -> &str {
                self.0.family_name()
            }

            fn tenor(&self) -> Period {
                self.0.tenor()
            }

            fn fixing_days(&self) -> Natural {
                self.0.fixing_days()
            }

            fn currency(&self) -> &Currency {
                self.0.currency()
            }

            fn day_counter(&self) -> &DayCounter {
                self.0.day_counter()
            }

            fn fixing_date(&self, value_date: Date) -> Result<Date> {
                self.0.fixing_date(value_date)
            }

            fn value_date(&self, fixing_date: Date) -> Result<Date> {
                self.0.value_date(fixing_date)
            }

            fn maturity_date(&self, value_date: Date) -> Result<Date> {
                self.0.maturity_date(value_date)
            }

            fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
                self.0.forecast_fixing(fixing_date)
            }
        }
    };
}

macro_rules! define_libor_index {
    ($(#[$meta:meta])* $name:ident, $family:expr, $days:expr, $ccy:expr, $cal:expr, $dc:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(Libor);

        impl $name {
            /// Creates a new instance without a forwarding curve.
            pub fn new(tenor: Period) -> Result<Self> {
                Self::with_forwarding(tenor, None)
            }

            /// Creates a new instance with an optional forwarding [`YieldTermStructure`].
            pub fn with_forwarding(
                tenor: Period,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Result<Self> {
                Ok(Self(Libor::new(
                    $family,
                    tenor,
                    $days,
                    $ccy,
                    $cal,
                    $dc,
                    forwarding,
                )?))
            }

            /// Returns the joint London + financial center calendar.
            pub fn joint_calendar(&self) -> &Calendar {
                self.0.joint_calendar()
            }
        }

        impl_ibor_wrapper!($name);
    };
}

macro_rules! define_daily_tenor_libor {
    ($(#[$meta:meta])* $name:ident, $family:expr, $ccy:expr, $cal:expr, $dc:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(DailyTenorLibor);

        impl $name {
            /// Creates a new instance with `settlement_days` and optional forwarding curve.
            pub fn new(
                settlement_days: Natural,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Result<Self> {
                Ok(Self(DailyTenorLibor::new(
                    $family,
                    settlement_days,
                    $ccy,
                    $cal,
                    $dc,
                    forwarding,
                )?))
            }
        }

        impl_ibor_wrapper!($name);
    };
}

macro_rules! define_on_libor {
    ($(#[$meta:meta])* $name:ident, $family:expr, $ccy:expr, $cal:expr, $dc:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(DailyTenorLibor);

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a new overnight LIBOR instance without a forwarding curve.
            pub fn new() -> Self {
                Self::with_forwarding(None)
            }

            /// Creates a new overnight LIBOR instance with an optional forwarding curve.
            pub fn with_forwarding(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
                // DailyTenorLibor only fails for EURCurrency; non-EUR currencies always succeed.
                let inner = DailyTenorLibor::new($family, 0, $ccy, $cal, $dc, forwarding)
                    .unwrap_or_else(|_| unreachable!("non-EUR currency is always valid"));
                Self(inner)
            }
        }

        impl_ibor_wrapper!($name);
    };
}

macro_rules! define_fixed_tenor_ibor {
    ($(#[$meta:meta])* $name:ident, $parent:ident, $tenor:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name($parent);

        impl Default for $name {
            fn default() -> Self {
                Self::new()
            }
        }

        impl $name {
            /// Creates a new instance without a forwarding curve.
            pub fn new() -> Self {
                Self::with_forwarding(None)
            }

            /// Creates a new instance with an optional forwarding [`YieldTermStructure`].
            pub fn with_forwarding(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
                let inner = $parent::with_forwarding($tenor, forwarding)
                    .unwrap_or_else(|_| unreachable!("hardcoded fixed tenor is always valid"));
                Self(inner)
            }
        }

        impl_ibor_wrapper!($name);
    };
}

macro_rules! define_simple_ibor {
    ($(#[$meta:meta])* $name:ident, $family:expr, $days_fn:expr, $ccy:expr, $cal:expr, $conv_fn:expr, $eom:expr, $dc:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(IborIndex);

        impl $name {
            /// Creates a new instance without a forwarding curve.
            pub fn new(tenor: Period) -> Result<Self> {
                Self::with_forwarding(tenor, None)
            }

            /// Creates a new instance with an optional forwarding [`YieldTermStructure`].
            pub fn with_forwarding(
                tenor: Period,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Result<Self> {
                let days: Natural = ($days_fn)(tenor);
                let conv: BusinessDayConvention = ($conv_fn)(tenor)?;
                Ok(Self(IborIndex::with_forwarding(
                    $family,
                    tenor,
                    days,
                    $ccy,
                    $cal,
                    conv,
                    $eom,
                    $dc,
                    forwarding,
                )))
            }
        }

        impl_ibor_wrapper!($name);
    };
}

// ---------------------------------------------------------------------------
// Overnight indexes
// ---------------------------------------------------------------------------

define_overnight_index!(
    /// Aonia (Australia Overnight Index Average) rate fixed by the RBA (`QuantLib::Aonia`).
    Aonia,
    "Aonia",
    AUDCurrency::new(),
    Australia::default().into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// CORRA (Canadian Overnight Repo Rate Average) (`QuantLib::Corra`).
    Corra,
    "CORRA",
    CADCurrency::new(),
    Canada::default().into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// DESTR (Denmark Short-Term Rate) (`QuantLib::Destr`).
    Destr,
    "DESTR",
    DKKCurrency::new(),
    Denmark::new().into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// Eonia (Euro Overnight Index Average) fixed by the ECB (`QuantLib::Eonia`).
    Eonia,
    "Eonia",
    EURCurrency::new(),
    Target::new().into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// ESTR (Euro Short-Term Rate) fixed by the ECB (`QuantLib::Estr`).
    Estr,
    "ESTR",
    EURCurrency::new(),
    Target::new().into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// Fed Funds effective rate fixed by the Federal Reserve (`QuantLib::FedFunds`).
    FedFunds,
    "FedFunds",
    USDCurrency::new(),
    UnitedStates::new(UnitedStatesMarket::FederalReserve).into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// KOFR (Korea Overnight Financing Repo Rate) (`QuantLib::Kofr`).
    Kofr,
    "KOFR",
    KRWCurrency::new(),
    SouthKorea::new(SouthKoreaMarket::Settlement).into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// NZOCR (New Zealand Official Cash Rate) fixed by the RBNZ (`QuantLib::Nzocr`).
    Nzocr,
    "Nzocr",
    NZDCurrency::new(),
    NewZealand::default().into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// SARON (Swiss Average Rate Overnight) (`QuantLib::Saron`).
    Saron,
    "SARON",
    CHFCurrency::new(),
    Switzerland::new().into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// SHIR (Shekel Overnight Interest Rate) published by the Bank of Israel (`QuantLib::Shir`).
    Shir,
    "Shir",
    ILSCurrency::new(),
    Israel::new(IsraelMarket::SHIR).into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// SOFR (Secured Overnight Financing Rate) (`QuantLib::Sofr`).
    Sofr,
    "SOFR",
    USDCurrency::new(),
    UnitedStates::new(UnitedStatesMarket::SOFR).into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// SONIA (Sterling Overnight Index Average) (`QuantLib::Sonia`).
    Sonia,
    "Sonia",
    GBPCurrency::new(),
    UnitedKingdom::new(UnitedKingdomMarket::Exchange).into(),
    Actual365Fixed::new().into()
);

define_overnight_index!(
    /// SWESTR (Swedish krona Short Term Rate) (`QuantLib::Swestr`).
    Swestr,
    "SWESTR",
    SEKCurrency::new(),
    Sweden::new().into(),
    Actual360::new().into()
);

define_overnight_index!(
    /// TONAR (Tokyo Overnight Average Rate) fixed by the BOJ (`QuantLib::Tonar`).
    Tonar,
    "Tonar",
    JPYCurrency::new(),
    Japan::new().into(),
    Actual365Fixed::new().into()
);

/// Alias for [`Tonar`] (`QuantLib::Tona`, deprecated in QuantLib v1.40).
pub type Tona = Tonar;

define_overnight_index!(
    /// ZARONIA (South African Rand Overnight Index Average) (`QuantLib::Zaronia`).
    Zaronia,
    "ZARONIA",
    ZARCurrency::new(),
    SouthAfrica::new().into(),
    Actual365Fixed::new().into()
);

// ---------------------------------------------------------------------------
// LIBOR family
// ---------------------------------------------------------------------------

define_libor_index!(
    /// AUD LIBOR rate (`QuantLib::AUDLibor`).
    AUDLibor,
    "AUDLibor",
    2,
    AUDCurrency::new(),
    Australia::default().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// CAD LIBOR rate (`QuantLib::CADLibor`).
    CADLibor,
    "CADLibor",
    0,
    CADCurrency::new(),
    Canada::default().into(),
    Actual365Fixed::new().into()
);

define_on_libor!(
    /// Overnight CAD LIBOR index (`QuantLib::CADLiborON`).
    CADLiborON,
    "CADLibor",
    CADCurrency::new(),
    Canada::default().into(),
    Actual365Fixed::new().into()
);

define_libor_index!(
    /// CHF LIBOR rate (`QuantLib::CHFLibor`).
    CHFLibor,
    "CHFLibor",
    2,
    CHFCurrency::new(),
    Switzerland::new().into(),
    Actual360::new().into()
);

define_daily_tenor_libor!(
    /// Daily-tenor CHF LIBOR index (`QuantLib::DailyTenorCHFLibor`).
    DailyTenorCHFLibor,
    "CHFLibor",
    CHFCurrency::new(),
    Switzerland::new().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// DKK LIBOR rate (`QuantLib::DKKLibor`).
    DKKLibor,
    "DKKLibor",
    2,
    DKKCurrency::new(),
    Denmark::new().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// GBP LIBOR rate (`QuantLib::GBPLibor`).
    GBPLibor,
    "GBPLibor",
    0,
    GBPCurrency::new(),
    UnitedKingdom::new(UnitedKingdomMarket::Exchange).into(),
    Actual365Fixed::new().into()
);

define_daily_tenor_libor!(
    /// Daily-tenor GBP LIBOR index (`QuantLib::DailyTenorGBPLibor`).
    DailyTenorGBPLibor,
    "GBPLibor",
    GBPCurrency::new(),
    UnitedKingdom::new(UnitedKingdomMarket::Exchange).into(),
    Actual365Fixed::new().into()
);

define_on_libor!(
    /// Overnight GBP LIBOR index (`QuantLib::GBPLiborON`).
    GBPLiborON,
    "GBPLibor",
    GBPCurrency::new(),
    UnitedKingdom::new(UnitedKingdomMarket::Exchange).into(),
    Actual365Fixed::new().into()
);

define_libor_index!(
    /// JPY LIBOR rate (`QuantLib::JPYLibor`).
    JPYLibor,
    "JPYLibor",
    2,
    JPYCurrency::new(),
    Japan::new().into(),
    Actual360::new().into()
);

define_daily_tenor_libor!(
    /// Daily-tenor JPY LIBOR index (`QuantLib::DailyTenorJPYLibor`).
    DailyTenorJPYLibor,
    "JPYLibor",
    JPYCurrency::new(),
    Japan::new().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// NZD LIBOR rate (`QuantLib::NZDLibor`).
    NZDLibor,
    "NZDLibor",
    2,
    NZDCurrency::new(),
    NewZealand::default().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// SEK LIBOR rate (`QuantLib::SEKLibor`).
    SEKLibor,
    "SEKLibor",
    2,
    SEKCurrency::new(),
    Sweden::new().into(),
    Actual360::new().into()
);

define_libor_index!(
    /// USD LIBOR rate (`QuantLib::USDLibor`).
    USDLibor,
    "USDLibor",
    2,
    USDCurrency::new(),
    UnitedStates::new(UnitedStatesMarket::LiborImpact).into(),
    Actual360::new().into()
);

define_daily_tenor_libor!(
    /// Daily-tenor USD LIBOR index (`QuantLib::DailyTenorUSDLibor`).
    DailyTenorUSDLibor,
    "USDLibor",
    USDCurrency::new(),
    UnitedStates::new(UnitedStatesMarket::LiborImpact).into(),
    Actual360::new().into()
);

define_on_libor!(
    /// Overnight USD LIBOR index (`QuantLib::USDLiborON`).
    USDLiborON,
    "USDLibor",
    USDCurrency::new(),
    UnitedStates::new(UnitedStatesMarket::LiborImpact).into(),
    Actual360::new().into()
);

// ---------------------------------------------------------------------------
// EURIBOR & EUR-LIBOR
// ---------------------------------------------------------------------------

/// Euribor rate fixed by the ECB (`QuantLib::Euribor`).
#[derive(Debug, Clone)]
pub struct Euribor(IborIndex);

impl Euribor {
    /// Creates an `Euribor` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates an `Euribor` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        let conv = libor_convention(tenor)?;
        let eom = libor_eom(tenor)?;
        let idx = IborIndex::with_forwarding(
            "Euribor",
            tenor,
            2,
            EURCurrency::new(),
            Target::new().into(),
            conv,
            eom,
            Actual360::new().into(),
            forwarding,
        );
        if idx.tenor().units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                idx.tenor()
            )));
        }
        Ok(Self(idx))
    }
}

impl_ibor_wrapper!(Euribor);

/// Actual/365 Euribor index (`QuantLib::Euribor365`).
#[derive(Debug, Clone)]
pub struct Euribor365(IborIndex);

impl Euribor365 {
    /// Creates an `Euribor365` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates an `Euribor365` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        let conv = libor_convention(tenor)?;
        let eom = libor_eom(tenor)?;
        let idx = IborIndex::with_forwarding(
            "Euribor365",
            tenor,
            2,
            EURCurrency::new(),
            Target::new().into(),
            conv,
            eom,
            Actual365Fixed::new().into(),
            forwarding,
        );
        if idx.tenor().units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                idx.tenor()
            )));
        }
        Ok(Self(idx))
    }
}

impl_ibor_wrapper!(Euribor365);

define_fixed_tenor_ibor!(
    /// 1-week Euribor index (`QuantLib::Euribor1W`).
    Euribor1W,
    Euribor,
    Period::new(1, TimeUnit::Weeks)
);
define_fixed_tenor_ibor!(
    /// 1-month Euribor index (`QuantLib::Euribor1M`).
    Euribor1M,
    Euribor,
    Period::new(1, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 3-month Euribor index (`QuantLib::Euribor3M`).
    Euribor3M,
    Euribor,
    Period::new(3, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 6-month Euribor index (`QuantLib::Euribor6M`).
    Euribor6M,
    Euribor,
    Period::new(6, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 1-year Euribor index (`QuantLib::Euribor1Y`).
    Euribor1Y,
    Euribor,
    Period::new(1, TimeUnit::Years)
);

/// ICE EUR LIBOR index (`QuantLib::EURLibor`).
#[derive(Debug, Clone)]
pub struct EURLibor(IborIndex);

/// Idiomatic alias for [`EURLibor`].
pub type EurLibor = EURLibor;

impl EURLibor {
    /// Creates an `EURLibor` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates an `EURLibor` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        Ok(Self(build_eurlibor(tenor, forwarding)?))
    }
}

impl_ibor_wrapper!(EURLibor);

/// One-day deposit ICE EUR LIBOR index (`QuantLib::DailyTenorEURLibor`).
#[derive(Debug, Clone)]
pub struct DailyTenorEURLibor(IborIndex);

impl DailyTenorEURLibor {
    /// Creates a `DailyTenorEURLibor` index with `settlement_days` and optional forwarding curve.
    pub fn new(settlement_days: Natural, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(IborIndex::with_forwarding(
            "EURLibor",
            Period::new(1, TimeUnit::Days),
            settlement_days,
            EURCurrency::new(),
            Target::new().into(),
            BusinessDayConvention::Following,
            false,
            Actual360::new().into(),
            forwarding,
        ))
    }
}

impl_ibor_wrapper!(DailyTenorEURLibor);

/// Overnight EUR LIBOR index (`QuantLib::EURLiborON`).
#[derive(Debug, Clone)]
pub struct EURLiborON(DailyTenorEURLibor);

impl Default for EURLiborON {
    fn default() -> Self {
        Self::new()
    }
}

impl EURLiborON {
    /// Creates an `EURLiborON` index without a forwarding curve.
    pub fn new() -> Self {
        Self::with_forwarding(None)
    }

    /// Creates an `EURLiborON` index with an optional forwarding curve.
    pub fn with_forwarding(forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self(DailyTenorEURLibor::new(0, forwarding))
    }
}

impl_ibor_wrapper!(EURLiborON);

define_fixed_tenor_ibor!(
    /// 1-month EUR LIBOR index (`QuantLib::EURLibor1M`).
    EURLibor1M,
    EURLibor,
    Period::new(1, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 3-month EUR LIBOR index (`QuantLib::EURLibor3M`).
    EURLibor3M,
    EURLibor,
    Period::new(3, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 6-month EUR LIBOR index (`QuantLib::EURLibor6M`).
    EURLibor6M,
    EURLibor,
    Period::new(6, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 1-year EUR LIBOR index (`QuantLib::EURLibor1Y`).
    EURLibor1Y,
    EURLibor,
    Period::new(1, TimeUnit::Years)
);

// ---------------------------------------------------------------------------
// BBSW, BIBOR, BKBM
// ---------------------------------------------------------------------------

/// BBSW (Australia Bank Bill Swap Rate) index fixed by AFMA (`QuantLib::Bbsw`).
#[derive(Debug, Clone)]
pub struct Bbsw(IborIndex);

impl Bbsw {
    /// Creates a `Bbsw` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates a `Bbsw` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        let idx = IborIndex::with_forwarding(
            "Bbsw",
            tenor,
            0,
            AUDCurrency::new(),
            Australia::default().into(),
            BusinessDayConvention::HalfMonthModifiedFollowing,
            true,
            Actual365Fixed::new().into(),
            forwarding,
        );
        if idx.tenor().units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                idx.tenor()
            )));
        }
        Ok(Self(idx))
    }
}

impl_ibor_wrapper!(Bbsw);

define_fixed_tenor_ibor!(
    /// 1-month BBSW index (`QuantLib::Bbsw1M`).
    Bbsw1M,
    Bbsw,
    Period::new(1, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 2-month BBSW index (`QuantLib::Bbsw2M`).
    Bbsw2M,
    Bbsw,
    Period::new(2, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 3-month BBSW index (`QuantLib::Bbsw3M`).
    Bbsw3M,
    Bbsw,
    Period::new(3, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 4-month BBSW index (`QuantLib::Bbsw4M`).
    Bbsw4M,
    Bbsw,
    Period::new(4, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 5-month BBSW index (`QuantLib::Bbsw5M`).
    Bbsw5M,
    Bbsw,
    Period::new(5, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 6-month BBSW index (`QuantLib::Bbsw6M`).
    Bbsw6M,
    Bbsw,
    Period::new(6, TimeUnit::Months)
);

/// BIBOR (Bangkok Interbank Offered Rate) fixed by the Bank of Thailand (`QuantLib::Bibor`).
#[derive(Debug, Clone)]
pub struct Bibor(IborIndex);

impl Bibor {
    /// Creates a `Bibor` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates a `Bibor` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        let conv = libor_convention(tenor)?;
        let eom = libor_eom(tenor)?;
        let idx = IborIndex::with_forwarding(
            "Bibor",
            tenor,
            2,
            THBCurrency::new(),
            Thailand::new().into(),
            conv,
            eom,
            Actual365Fixed::new().into(),
            forwarding,
        );
        if idx.tenor().units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                idx.tenor()
            )));
        }
        Ok(Self(idx))
    }
}

impl_ibor_wrapper!(Bibor);

define_fixed_tenor_ibor!(
    /// 1-week BIBOR index (`QuantLib::BiborSW`).
    BiborSW,
    Bibor,
    Period::new(1, TimeUnit::Weeks)
);
define_fixed_tenor_ibor!(
    /// 1-month BIBOR index (`QuantLib::Bibor1M`).
    Bibor1M,
    Bibor,
    Period::new(1, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 2-month BIBOR index (`QuantLib::Bibor2M`).
    Bibor2M,
    Bibor,
    Period::new(2, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 3-month BIBOR index (`QuantLib::Bibor3M`).
    Bibor3M,
    Bibor,
    Period::new(3, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 6-month BIBOR index (`QuantLib::Bibor6M`).
    Bibor6M,
    Bibor,
    Period::new(6, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 1-year BIBOR index (`QuantLib::Bibor1Y`).
    Bibor1Y,
    Bibor,
    Period::new(1, TimeUnit::Years)
);

/// BKBM (New Zealand Bank Bill Reference Rate) fixed by NZFMA (`QuantLib::Bkbm`).
#[derive(Debug, Clone)]
pub struct Bkbm(IborIndex);

impl Bkbm {
    /// Creates a `Bkbm` index for `tenor`, rejecting daily tenors.
    pub fn new(tenor: Period) -> Result<Self> {
        Self::with_forwarding(tenor, None)
    }

    /// Creates a `Bkbm` index for `tenor` with an optional forwarding curve.
    pub fn with_forwarding(
        tenor: Period,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
    ) -> Result<Self> {
        let idx = IborIndex::with_forwarding(
            "Bkbm",
            tenor,
            0,
            NZDCurrency::new(),
            NewZealand::default().into(),
            BusinessDayConvention::ModifiedFollowing,
            true,
            Actual365Fixed::new().into(),
            forwarding,
        );
        if idx.tenor().units() == TimeUnit::Days {
            return Err(QlError::InvalidArgument(format!(
                "for daily tenors ({}) dedicated DailyTenor constructor must be used",
                idx.tenor()
            )));
        }
        Ok(Self(idx))
    }
}

impl_ibor_wrapper!(Bkbm);

define_fixed_tenor_ibor!(
    /// 1-month BKBM index (`QuantLib::Bkbm1M`).
    Bkbm1M,
    Bkbm,
    Period::new(1, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 2-month BKBM index (`QuantLib::Bkbm2M`).
    Bkbm2M,
    Bkbm,
    Period::new(2, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 3-month BKBM index (`QuantLib::Bkbm3M`).
    Bkbm3M,
    Bkbm,
    Period::new(3, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 4-month BKBM index (`QuantLib::Bkbm4M`).
    Bkbm4M,
    Bkbm,
    Period::new(4, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 5-month BKBM index (`QuantLib::Bkbm5M`).
    Bkbm5M,
    Bkbm,
    Period::new(5, TimeUnit::Months)
);
define_fixed_tenor_ibor!(
    /// 6-month BKBM index (`QuantLib::Bkbm6M`).
    Bkbm6M,
    Bkbm,
    Period::new(6, TimeUnit::Months)
);

// ---------------------------------------------------------------------------
// Remaining regional IBOR indexes
// ---------------------------------------------------------------------------

define_simple_ibor!(
    /// CDOR (Canadian Dollar Offered Rate) (`QuantLib::Cdor`).
    Cdor,
    "CDOR",
    |_: Period| 0,
    CADCurrency::new(),
    Canada::default().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual365Fixed::new().into()
);

define_simple_ibor!(
    /// JIBAR (Johannesburg Interbank Agreed Rate) (`QuantLib::Jibar`).
    Jibar,
    "Jibar",
    |_: Period| 0,
    ZARCurrency::new(),
    SouthAfrica::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual365Fixed::new().into()
);

define_simple_ibor!(
    /// MOSPRIME (Moscow Prime Offered Rate) (`QuantLib::Mosprime`).
    Mosprime,
    "MOSPRIME",
    |t: Period| u32::from(t != Period::new(1, TimeUnit::Days)),
    RUBCurrency::new(),
    Russia::default().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    ActualActual::new(ActualActualConvention::ISDA).into()
);

define_simple_ibor!(
    /// NOK-NIBOR (Norwegian Interbank Offered Rate) (`QuantLib::Nibor`).
    Nibor,
    "NOK-NIBOR",
    |_: Period| 2,
    NOKCurrency::new(),
    Norway::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual360::new().into()
);

define_simple_ibor!(
    /// PRIBOR (Prague Interbank Offered Rate) (`QuantLib::Pribor`).
    Pribor,
    "PRIBOR",
    |t: Period| if t == Period::new(1, TimeUnit::Days) {
        0
    } else {
        2
    },
    CZKCurrency::new(),
    CzechRepublic::default().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual360::new().into()
);

define_simple_ibor!(
    /// ROBOR (Romanian Interbank Offered Rate) (`QuantLib::Robor`).
    Robor,
    "ROBOR",
    |t: Period| if t == Period::new(1, TimeUnit::Days) {
        0
    } else {
        2
    },
    RONCurrency::new(),
    Romania::default().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual360::new().into()
);

define_simple_ibor!(
    /// SHIBOR (Shanghai Interbank Offered Rate) (`QuantLib::Shibor`).
    Shibor,
    "Shibor",
    |t: Period| u32::from(t != Period::new(1, TimeUnit::Days)),
    CNYCurrency::new(),
    China::new(ChinaMarket::IB).into(),
    libor_convention,
    false,
    Actual360::new().into()
);

define_simple_ibor!(
    /// THBFIX (Thai Baht implied FX swap rate) (`QuantLib::THBFIX`).
    THBFIX,
    "THBFIX",
    |_: Period| 2,
    THBCurrency::new(),
    Thailand::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    true,
    Actual365Fixed::new().into()
);

define_simple_ibor!(
    /// JPY TIBOR (Tokyo Interbank Offered Rate) (`QuantLib::Tibor`).
    Tibor,
    "Tibor",
    |_: Period| 2,
    JPYCurrency::new(),
    Japan::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual365Fixed::new().into()
);

define_simple_ibor!(
    /// TRY LIBOR (`QuantLib::TRLibor`).
    TRLibor,
    "TRLibor",
    |_: Period| 0,
    TRYCurrency::new(),
    Turkey::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual360::new().into()
);

define_simple_ibor!(
    /// WIBOR (Warsaw Interbank Offered Rate) (`QuantLib::Wibor`).
    Wibor,
    "WIBOR",
    |t: Period| if t == Period::new(1, TimeUnit::Days) {
        0
    } else {
        2
    },
    PLNCurrency::new(),
    Poland::new(PolandMarket::Settlement).into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual365Fixed::new().into()
);

define_simple_ibor!(
    /// CHF ZIBOR (Zurich Interbank Offered Rate) (`QuantLib::Zibor`).
    Zibor,
    "Zibor",
    |_: Period| 2,
    CHFCurrency::new(),
    Switzerland::new().into(),
    |_: Period| Ok::<_, QlError>(BusinessDayConvention::ModifiedFollowing),
    false,
    Actual360::new().into()
);
