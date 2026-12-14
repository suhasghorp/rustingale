//! Concrete swap-rate index implementations matching `ql/indexes/swap/*.{hpp,cpp}`.

use crate::fixing_history::FixingHistory;
use crate::ibor::{CHFLibor, EURLibor, Euribor, GBPLibor, JPYLibor, USDLibor};
use crate::ibor_index::IborIndex;
use crate::index::Index;
use crate::interest_rate_index::InterestRateIndex;
use crate::swap_index::SwapIndex;
use rustingale_core::{Natural, Rate, Real, Result};
use rustingale_currencies::{
    CHFCurrency, Currency, EURCurrency, GBPCurrency, JPYCurrency, USDCurrency,
};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::calendars::{
    Target, UnitedKingdom, UnitedKingdomMarket, UnitedStates, UnitedStatesMarket,
};
use rustingale_time::daycounters::{
    Actual365Fixed, ActualActual, ActualActualConvention, Thirty360, Thirty360Convention,
};
use rustingale_time::{BusinessDayConvention, Calendar, Date, DayCounter, Period, TimeUnit};
use std::ops::Deref;
use std::sync::Arc;

macro_rules! define_swap_index {
    ($(#[$meta:meta])* $name:ident, $build_fn:expr) => {
        $(#[$meta])*
        #[derive(Debug, Clone)]
        pub struct $name(SwapIndex);

        impl $name {
            /// Creates a new instance without a yield curve.
            pub fn new(tenor: Period) -> Result<Self> {
                Self::with_forwarding(tenor, None)
            }

            /// Creates a new instance with an optional forwarding [`YieldTermStructure`].
            pub fn with_forwarding(
                tenor: Period,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
            ) -> Result<Self> {
                Ok(Self(($build_fn)(tenor, forwarding, None, false)?))
            }

            /// Creates a new instance with explicit forwarding and exogenous discounting curves.
            pub fn with_curves(
                tenor: Period,
                forwarding: Option<Arc<dyn YieldTermStructure>>,
                discounting: Option<Arc<dyn YieldTermStructure>>,
            ) -> Result<Self> {
                Ok(Self(($build_fn)(tenor, forwarding, discounting, true)?))
            }

            /// Attaches a shared [`FixingHistory`] to this index.
            pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
                self.0 = self.0.with_fixing_history(fixing_history);
                self
            }

            /// Converts into [`SwapIndex`].
            #[inline]
            pub fn into_swap_index(self) -> SwapIndex {
                self.0
            }
        }

        impl Deref for $name {
            type Target = SwapIndex;

            fn deref(&self) -> &Self::Target {
                &self.0
            }
        }

        impl From<$name> for SwapIndex {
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

fn ibor_tenor_6m_or_3m(tenor: Period) -> Period {
    if tenor > Period::new(1, TimeUnit::Years) {
        Period::new(6, TimeUnit::Months)
    } else {
        Period::new(3, TimeUnit::Months)
    }
}

struct SwapSpec {
    family_name: &'static str,
    tenor: Period,
    settlement_days: Natural,
    currency: Currency,
    fixing_calendar: Calendar,
    fixed_leg_tenor: Period,
    fixed_leg_dc: DayCounter,
    ibor: IborIndex,
}

fn make_swap_index(
    spec: SwapSpec,
    discounting: Option<Arc<dyn YieldTermStructure>>,
    exogenous: bool,
) -> SwapIndex {
    if exogenous {
        SwapIndex::with_discounting(
            spec.family_name,
            spec.tenor,
            spec.settlement_days,
            spec.currency,
            spec.fixing_calendar,
            spec.fixed_leg_tenor,
            BusinessDayConvention::ModifiedFollowing,
            spec.fixed_leg_dc,
            spec.ibor,
            discounting,
        )
    } else {
        SwapIndex::new(
            spec.family_name,
            spec.tenor,
            spec.settlement_days,
            spec.currency,
            spec.fixing_calendar,
            spec.fixed_leg_tenor,
            BusinessDayConvention::ModifiedFollowing,
            spec.fixed_leg_dc,
            spec.ibor,
        )
    }
}

define_swap_index!(
    /// CHF LIBOR ISDA swap fix index (`QuantLib::ChfLiborSwapIsdaFix`).
    ChfLiborSwapIsdaFix,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = CHFLibor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "ChfLiborSwapIsdaFix",
                tenor,
                settlement_days: 2,
                currency: CHFCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// Euribor ISDA Fix A swap index (11am Frankfurt) (`QuantLib::EuriborSwapIsdaFixA`).
    EuriborSwapIsdaFixA,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = Euribor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EuriborSwapIsdaFixA",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// Euribor ISDA Fix B swap index (12pm Frankfurt) (`QuantLib::EuriborSwapIsdaFixB`).
    EuriborSwapIsdaFixB,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = Euribor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EuriborSwapIsdaFixB",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// Euribor IFR Fix swap index (`QuantLib::EuriborSwapIfrFix`).
    EuriborSwapIfrFix,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = Euribor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EuriborSwapIfrFix",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// EUR LIBOR ISDA Fix A swap index (10am London) (`QuantLib::EurLiborSwapIsdaFixA`).
    EurLiborSwapIsdaFixA,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = EURLibor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EurLiborSwapIsdaFixA",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// EUR LIBOR ISDA Fix B swap index (11am London) (`QuantLib::EurLiborSwapIsdaFixB`).
    EurLiborSwapIsdaFixB,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = EURLibor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EurLiborSwapIsdaFixB",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// EUR LIBOR IFR Fix swap index (`QuantLib::EurLiborSwapIfrFix`).
    EurLiborSwapIfrFix,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = EURLibor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "EurLiborSwapIfrFix",
                tenor,
                settlement_days: 2,
                currency: EURCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(1, TimeUnit::Years),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// GBP LIBOR ISDA Fix swap index (11am London) (`QuantLib::GbpLiborSwapIsdaFix`).
    GbpLiborSwapIsdaFix,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = GBPLibor::with_forwarding(ibor_tenor_6m_or_3m(tenor), fwd)?.into_ibor();
        let fixed_tenor = if tenor > Period::new(1, TimeUnit::Years) {
            ibor_tenor_6m_or_3m(tenor)
        } else {
            Period::new(1, TimeUnit::Years)
        };
        Ok(make_swap_index(
            SwapSpec {
                family_name: "GbpLiborSwapIsdaFix",
                tenor,
                settlement_days: 0,
                currency: GBPCurrency::new(),
                fixing_calendar: UnitedKingdom::new(UnitedKingdomMarket::Exchange).into(),
                fixed_leg_tenor: fixed_tenor,
                fixed_leg_dc: Actual365Fixed::new().into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// JPY LIBOR ISDA Fix AM swap index (10am Tokyo) (`QuantLib::JpyLiborSwapIsdaFixAm`).
    JpyLiborSwapIsdaFixAm,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = JPYLibor::with_forwarding(Period::new(6, TimeUnit::Months), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "JpyLiborSwapIsdaFixAm",
                tenor,
                settlement_days: 2,
                currency: JPYCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(6, TimeUnit::Months),
                fixed_leg_dc: ActualActual::new(ActualActualConvention::ISDA).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// JPY LIBOR ISDA Fix PM swap index (3pm Tokyo) (`QuantLib::JpyLiborSwapIsdaFixPm`).
    JpyLiborSwapIsdaFixPm,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = JPYLibor::with_forwarding(Period::new(6, TimeUnit::Months), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "JpyLiborSwapIsdaFixPm",
                tenor,
                settlement_days: 2,
                currency: JPYCurrency::new(),
                fixing_calendar: Target::new().into(),
                fixed_leg_tenor: Period::new(6, TimeUnit::Months),
                fixed_leg_dc: ActualActual::new(ActualActualConvention::ISDA).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// USD LIBOR ISDA Fix AM swap index (11am New York) (`QuantLib::UsdLiborSwapIsdaFixAm`).
    UsdLiborSwapIsdaFixAm,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "UsdLiborSwapIsdaFixAm",
                tenor,
                settlement_days: 2,
                currency: USDCurrency::new(),
                fixing_calendar: UnitedStates::new(UnitedStatesMarket::GovernmentBond).into(),
                fixed_leg_tenor: Period::new(6, TimeUnit::Months),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);

define_swap_index!(
    /// USD LIBOR ISDA Fix PM swap index (3pm New York) (`QuantLib::UsdLiborSwapIsdaFixPm`).
    UsdLiborSwapIsdaFixPm,
    |tenor: Period, fwd, disc, exog| -> Result<SwapIndex> {
        let ibor = USDLibor::with_forwarding(Period::new(3, TimeUnit::Months), fwd)?.into_ibor();
        Ok(make_swap_index(
            SwapSpec {
                family_name: "UsdLiborSwapIsdaFixPm",
                tenor,
                settlement_days: 2,
                currency: USDCurrency::new(),
                fixing_calendar: UnitedStates::new(UnitedStatesMarket::GovernmentBond).into(),
                fixed_leg_tenor: Period::new(6, TimeUnit::Months),
                fixed_leg_dc: Thirty360::new(Thirty360Convention::BondBasis).into(),
                ibor,
            },
            disc,
            exog,
        ))
    }
);
