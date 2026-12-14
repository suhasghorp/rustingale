//! Concrete regional zero-coupon and year-on-year inflation indexes matching
//! `ql/indexes/inflation/*.hpp`.

use crate::fixing_history::FixingHistory;
use crate::index::Index;
use crate::inflation_index::{InflationIndex, YoYInflationIndex, ZeroInflationIndex};
use crate::region::{
    AustraliaRegion, EURegion, FranceRegion, GenericRegion, Region, UKRegion, USRegion, ZARegion,
};
use rustingale_core::{Rate, Real, Result};
use rustingale_currencies::{
    AUDCurrency, Currency, EURCurrency, GBPCurrency, USDCurrency, ZARCurrency,
};
use rustingale_termstructures::{YoYInflationTermStructure, ZeroInflationTermStructure};
use rustingale_time::{Calendar, Date, Frequency, Period, TimeUnit};
use std::ops::Deref;
use std::sync::Arc;

macro_rules! impl_zero_inflation_wrapper {
    ($name:ident) => {
        impl $name {
            /// Attaches a shared [`FixingHistory`] to this index.
            pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
                self.0 = self.0.with_fixing_history(fixing_history);
                self
            }

            /// Returns a clone linked to a different [`ZeroInflationTermStructure`].
            pub fn clone_with_ts(&self, ts: Option<Arc<dyn ZeroInflationTermStructure>>) -> Self {
                Self(self.0.clone_with_ts(ts))
            }

            /// Converts into [`ZeroInflationIndex`].
            #[inline]
            pub fn into_zero_inflation(self) -> ZeroInflationIndex {
                self.0
            }
        }

        impl Deref for $name {
            type Target = ZeroInflationIndex;

            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl From<$name> for ZeroInflationIndex {
            fn from(idx: $name) -> Self {
                idx.0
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

            fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
                self.0.past_fixing(fixing_date)
            }

            fn add_fixing(
                &self,
                fixing_date: Date,
                fixing: Real,
                force_overwrite: bool,
            ) -> Result<()> {
                self.0.add_fixing(fixing_date, fixing, force_overwrite)
            }
        }

        impl InflationIndex for $name {
            fn family_name(&self) -> &str {
                self.0.family_name()
            }

            fn region(&self) -> &Region {
                self.0.region()
            }

            fn revised(&self) -> bool {
                self.0.revised()
            }

            fn frequency(&self) -> Frequency {
                self.0.frequency()
            }

            fn availability_lag(&self) -> Period {
                self.0.availability_lag()
            }

            fn currency(&self) -> &Currency {
                self.0.currency()
            }
        }
    };
}

macro_rules! impl_yoy_inflation_wrapper {
    ($name:ident) => {
        impl $name {
            /// Attaches a shared [`FixingHistory`] to this index.
            pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
                self.0 = self.0.with_fixing_history(fixing_history);
                self
            }

            /// Returns a clone linked to a different [`YoYInflationTermStructure`].
            pub fn clone_with_ts(&self, ts: Option<Arc<dyn YoYInflationTermStructure>>) -> Self {
                Self(self.0.clone_with_ts(ts))
            }

            /// Converts into [`YoYInflationIndex`].
            #[inline]
            pub fn into_yoy_inflation(self) -> YoYInflationIndex {
                self.0
            }
        }

        impl Deref for $name {
            type Target = YoYInflationIndex;

            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl From<$name> for YoYInflationIndex {
            fn from(idx: $name) -> Self {
                idx.0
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
            ) -> Result<Rate> {
                self.0
                    .fixing(fixing_date, eval_date, forecast_todays_fixing)
            }

            fn past_fixing(&self, fixing_date: Date) -> Result<Option<Real>> {
                self.0.past_fixing(fixing_date)
            }

            fn add_fixing(
                &self,
                fixing_date: Date,
                fixing: Real,
                force_overwrite: bool,
            ) -> Result<()> {
                self.0.add_fixing(fixing_date, fixing, force_overwrite)
            }
        }

        impl InflationIndex for $name {
            fn family_name(&self) -> &str {
                self.0.family_name()
            }

            fn region(&self) -> &Region {
                self.0.region()
            }

            fn revised(&self) -> bool {
                self.0.revised()
            }

            fn frequency(&self) -> Frequency {
                self.0.frequency()
            }

            fn availability_lag(&self) -> Period {
                self.0.availability_lag()
            }

            fn currency(&self) -> &Currency {
                self.0.currency()
            }
        }
    };
}

macro_rules! define_monthly_zero_inflation {
    ($(#[$meta:meta])* $name:ident, $alias:ident, $family:expr, $region:expr, $lag_months:expr, $ccy:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(ZeroInflationIndex);

        /// Idiomatic alias for [`
        #[doc = stringify!($name)]
        /// `].
        pub type $alias = $name;

        impl Default for $name {
            fn default() -> Self {
                Self::new(None)
            }
        }

        impl $name {
            /// Creates a new instance with an optional [`ZeroInflationTermStructure`].
            pub fn new(ts: Option<Arc<dyn ZeroInflationTermStructure>>) -> Self {
                Self(ZeroInflationIndex::new(
                    $family,
                    $region,
                    false,
                    Frequency::Monthly,
                    Period::new($lag_months, TimeUnit::Months),
                    $ccy,
                    ts,
                ))
            }
        }

        impl_zero_inflation_wrapper!($name);
    };
}

macro_rules! define_monthly_yoy_inflation {
    ($(#[$meta:meta])* $name:ident, $alias:ident, $family:expr, $region:expr, $lag_months:expr, $ccy:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(YoYInflationIndex);

        /// Idiomatic alias for [`
        #[doc = stringify!($name)]
        /// `].
        pub type $alias = $name;

        impl Default for $name {
            fn default() -> Self {
                Self::new(None)
            }
        }

        impl $name {
            /// Creates a new instance with an optional [`YoYInflationTermStructure`].
            pub fn new(ts: Option<Arc<dyn YoYInflationTermStructure>>) -> Self {
                Self(YoYInflationIndex::new(
                    $family,
                    $region,
                    false,
                    Frequency::Monthly,
                    Period::new($lag_months, TimeUnit::Months),
                    $ccy,
                    ts,
                ))
            }
        }

        impl_yoy_inflation_wrapper!($name);
    };
}

/// Australian CPI index (`QuantLib::AUCPI`).
#[derive(Debug, Clone)]
pub struct AUCPI(ZeroInflationIndex);

/// Idiomatic alias for [`AUCPI`].
pub type AuCpi = AUCPI;

impl AUCPI {
    /// Creates an `AUCPI` index with the given `frequency`, `revised` flag, and optional curve.
    pub fn new(
        frequency: Frequency,
        revised: bool,
        ts: Option<Arc<dyn ZeroInflationTermStructure>>,
    ) -> Self {
        Self(ZeroInflationIndex::new(
            "CPI",
            AustraliaRegion::new(),
            revised,
            frequency,
            Period::new(2, TimeUnit::Months),
            AUDCurrency::new(),
            ts,
        ))
    }
}

impl_zero_inflation_wrapper!(AUCPI);

/// Quoted year-on-year Australian CPI index (`QuantLib::YYAUCPI`).
#[derive(Debug, Clone)]
pub struct YYAUCPI(YoYInflationIndex);

/// Idiomatic alias for [`YYAUCPI`].
pub type YyAuCpi = YYAUCPI;

impl YYAUCPI {
    /// Creates a `YYAUCPI` index with the given `frequency`, `revised` flag, and optional curve.
    pub fn new(
        frequency: Frequency,
        revised: bool,
        ts: Option<Arc<dyn YoYInflationTermStructure>>,
    ) -> Self {
        Self(YoYInflationIndex::new(
            "YY_CPI",
            AustraliaRegion::new(),
            revised,
            frequency,
            Period::new(2, TimeUnit::Months),
            AUDCurrency::new(),
            ts,
        ))
    }
}

impl_yoy_inflation_wrapper!(YYAUCPI);

/// Consumer price index of no region in particular (`QuantLib::GenericCPI`).
#[derive(Debug, Clone)]
pub struct GenericCPI(ZeroInflationIndex);

/// Idiomatic alias for [`GenericCPI`].
pub type GenericCpi = GenericCPI;

impl GenericCPI {
    /// Index published with `frequency` after `availability_lag`.
    pub fn new(
        frequency: Frequency,
        revised: bool,
        availability_lag: Period,
        currency: Currency,
        ts: Option<Arc<dyn ZeroInflationTermStructure>>,
    ) -> Self {
        Self(ZeroInflationIndex::new(
            "CPI",
            GenericRegion::new(),
            revised,
            frequency,
            availability_lag,
            currency,
            ts,
        ))
    }
}

impl_zero_inflation_wrapper!(GenericCPI);

/// Quoted year-on-year consumer price index of no region in particular (`QuantLib::YYGenericCPI`).
#[derive(Debug, Clone)]
pub struct YYGenericCPI(YoYInflationIndex);

/// Idiomatic alias for [`YYGenericCPI`].
pub type YyGenericCpi = YYGenericCPI;

impl YYGenericCPI {
    /// Index published with `frequency` after `availability_lag`.
    pub fn new(
        frequency: Frequency,
        revised: bool,
        availability_lag: Period,
        currency: Currency,
        ts: Option<Arc<dyn YoYInflationTermStructure>>,
    ) -> Self {
        Self(YoYInflationIndex::new(
            "YY_CPI",
            GenericRegion::new(),
            revised,
            frequency,
            availability_lag,
            currency,
            ts,
        ))
    }
}

impl_yoy_inflation_wrapper!(YYGenericCPI);

define_monthly_zero_inflation!(
    /// EU HICP index (`QuantLib::EUHICP`).
    EUHICP,
    EuHicp,
    "HICP",
    EURegion::new(),
    1,
    EURCurrency::new()
);
define_monthly_zero_inflation!(
    /// EU HICPXT (excluding tobacco) index (`QuantLib::EUHICPXT`).
    EUHICPXT,
    EuHicpXt,
    "HICPXT",
    EURegion::new(),
    1,
    EURCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year EU HICP index (`QuantLib::YYEUHICP`).
    YYEUHICP,
    YyEuHicp,
    "YY_HICP",
    EURegion::new(),
    1,
    EURCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year EU HICPXT index (`QuantLib::YYEUHICPXT`).
    YYEUHICPXT,
    YyEuHicpXt,
    "YY_HICPXT",
    EURegion::new(),
    1,
    EURCurrency::new()
);

define_monthly_zero_inflation!(
    /// French HICP index (`QuantLib::FRHICP`).
    FRHICP,
    FrHicp,
    "HICP",
    FranceRegion::new(),
    1,
    EURCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year French HICP index (`QuantLib::YYFRHICP`).
    YYFRHICP,
    YyFrHicp,
    "YY_HICP",
    FranceRegion::new(),
    1,
    EURCurrency::new()
);

define_monthly_zero_inflation!(
    /// UK HICP index (`QuantLib::UKHICP`).
    UKHICP,
    UkHicp,
    "HICP",
    UKRegion::new(),
    1,
    GBPCurrency::new()
);
define_monthly_zero_inflation!(
    /// UK Retail Price Inflation index (`QuantLib::UKRPI`).
    UKRPI,
    UkRpi,
    "RPI",
    UKRegion::new(),
    1,
    GBPCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year UK RPI index (`QuantLib::YYUKRPI`).
    YYUKRPI,
    YyUkRpi,
    "YY_RPI",
    UKRegion::new(),
    1,
    GBPCurrency::new()
);

define_monthly_zero_inflation!(
    /// US CPI index (`QuantLib::USCPI`).
    USCPI,
    UsCpi,
    "CPI",
    USRegion::new(),
    1,
    USDCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year US CPI index (`QuantLib::YYUSCPI`).
    YYUSCPI,
    YyUsCpi,
    "YY_CPI",
    USRegion::new(),
    1,
    USDCurrency::new()
);

define_monthly_zero_inflation!(
    /// South African CPI index (`QuantLib::ZACPI`).
    ZACPI,
    ZaCpi,
    "CPI",
    ZARegion::new(),
    1,
    ZARCurrency::new()
);
define_monthly_yoy_inflation!(
    /// Quoted year-on-year South African CPI index (`QuantLib::YYZACPI`).
    YYZACPI,
    YyZaCpi,
    "YY_CPI",
    ZARegion::new(),
    1,
    ZARCurrency::new()
);
