//! Zero-inflation cap and floor (`ql/instruments/cpicapfloor.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{OptionType, Rate, Real, Result, ql_require};
use rustingale_indexes::{CpiInterpolationType, InflationIndex, ZeroInflationIndex};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Period};

use crate::Instrument;

/// The terms of a [`CPICapFloor`] (C++'s constructor arguments).
#[derive(Debug, Clone)]
pub struct CPICapFloorTerms {
    /// Call for a cap, put for a floor.
    pub option_type: OptionType,
    /// The nominal.
    pub nominal: Real,
    /// The start date of the contract.
    pub start_date: Date,
    /// The base CPI.
    pub base_cpi: Real,
    /// The maturity, before any adjustment.
    pub maturity: Date,
    /// Adjusts the fixing date.
    pub fixing_calendar: Calendar,
    /// Adjusts the fixing date. Inflation is usually available on every day,
    /// so there is usually nothing to adjust.
    pub fixing_convention: BusinessDayConvention,
    /// Adjusts the payment date.
    pub payment_calendar: Calendar,
    /// Adjusts the payment date.
    pub payment_convention: BusinessDayConvention,
    /// The strike, as a yearly inflation rate.
    pub strike: Rate,
    /// The index.
    pub index: Arc<ZeroInflationIndex>,
    /// The time between the observation of the index and the payment.
    pub observation_lag: Period,
    /// How the index is observed; C++'s default is flat.
    pub observation_interpolation: CpiInterpolationType,
}

/// An option on the inflation accumulated up to its maturity
/// (`QuantLib::CPICapFloor`).
///
/// With a nominal `N`, a strike `K` and a maturity of `T` years, a cap pays
/// `N * max(I(T) / I(0) - (1 + K)^T, 0)` and a floor the opposite. There is a
/// single payment at maturity, not one per period as in a nominal cap.
#[derive(Debug, Clone)]
pub struct CPICapFloor {
    terms: CPICapFloorTerms,
}

impl CPICapFloor {
    /// The option on `terms`.
    ///
    /// # Errors
    /// Returns an error if the observation lag is shorter than the index's
    /// availability lag or, when the index is interpolated, not longer.
    pub fn new(terms: CPICapFloorTerms) -> Result<Self> {
        let (lag, availability) = (terms.observation_lag, terms.index.availability_lag());
        if terms.observation_interpolation == CpiInterpolationType::Linear {
            ql_require!(
                lag > availability,
                "the observation lag ({lag}) must be greater than the availability lag of the \
                 inflation index ({availability}) when the observation is linear"
            );
        } else {
            ql_require!(
                lag >= availability,
                "the observation lag ({lag}) must be at least the availability lag of the \
                 inflation index ({availability}) when the observation is flat"
            );
        }
        Ok(Self { terms })
    }

    /// The terms.
    #[must_use]
    pub const fn terms(&self) -> &CPICapFloorTerms {
        &self.terms
    }

    /// The date on which the index is observed. With a linear observation,
    /// two fixings around it are used.
    ///
    /// # Errors
    /// Returns an error if the date is out of range.
    pub fn fixing_date(&self) -> Result<Date> {
        let t = &self.terms;
        let unadjusted = t.maturity.checked_sub_period(t.observation_lag)?;
        Ok(t.fixing_calendar.adjust(unadjusted, t.fixing_convention))
    }

    /// The payment date.
    #[must_use]
    pub fn payment_date(&self) -> Date {
        let t = &self.terms;
        t.payment_calendar.adjust(t.maturity, t.payment_convention)
    }
}

impl Instrument for CPICapFloor {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(evaluation_date > self.terms.maturity)
    }
}
