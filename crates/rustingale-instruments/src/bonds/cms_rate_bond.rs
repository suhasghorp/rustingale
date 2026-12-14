//! CMS-rate bond (`ql/instruments/bonds/cmsratebond.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::CmsLeg;
use rustingale_core::{Natural, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::SwapIndex;
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};

use super::bond::Bond;
use crate::instrument::Instrument;

/// The terms of a [`CmsRateBond`], with C++'s defaults.
#[derive(Debug, Clone)]
pub struct CmsRateBondTerms {
    /// Settlement days.
    pub settlement_days: Natural,
    /// Face amount.
    pub face_amount: Real,
    /// Coupon schedule.
    pub schedule: Schedule,
    /// The swap index the coupons fix on.
    pub swap_index: Arc<SwapIndex>,
    /// Payment day counter.
    pub payment_day_counter: DayCounter,
    /// Payment adjustment (`Following`).
    pub payment_convention: BusinessDayConvention,
    /// Fixing days; `None` takes the index's.
    pub fixing_days: Option<Natural>,
    /// Gearings (one of 1).
    pub gearings: Vec<Real>,
    /// Spreads (one of 0).
    pub spreads: Vec<Spread>,
    /// Caps (none).
    pub caps: Vec<Rate>,
    /// Floors (none).
    pub floors: Vec<Rate>,
    /// Whether the coupons fix in arrears.
    pub in_arrears: bool,
    /// Redemption, percent of face (100).
    pub redemption: Real,
    /// Issue date.
    pub issue_date: Option<Date>,
}

impl CmsRateBondTerms {
    /// The terms with C++'s defaults for the rest.
    pub fn new(
        settlement_days: Natural,
        face_amount: Real,
        schedule: Schedule,
        swap_index: Arc<SwapIndex>,
        payment_day_counter: DayCounter,
    ) -> Self {
        Self {
            settlement_days,
            face_amount,
            schedule,
            swap_index,
            payment_day_counter,
            payment_convention: BusinessDayConvention::Following,
            fixing_days: None,
            gearings: vec![1.0],
            spreads: vec![0.0],
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            redemption: 100.0,
            issue_date: None,
        }
    }
}

/// A bond paying CMS coupons (`QuantLib::CmsRateBond`).
///
/// The coupons need a CMS pricer, set on [`Bond::cashflows`] as in C++.
#[derive(Debug, Clone)]
pub struct CmsRateBond {
    bond: Bond,
}

impl CmsRateBond {
    /// Bond with the given terms.
    ///
    /// # Errors
    /// Returns an error if the coupons cannot be built.
    pub fn new(terms: CmsRateBondTerms) -> Result<Self> {
        let calendar = terms.schedule.calendar().clone();
        let maturity_date = terms.schedule.end_date()?;
        let mut leg = CmsLeg::new(terms.schedule, terms.swap_index)
            .with_notionals(vec![terms.face_amount])
            .with_payment_day_counter(terms.payment_day_counter)
            .with_payment_adjustment(terms.payment_convention)
            .with_gearings(terms.gearings)
            .with_spreads(terms.spreads)
            .with_caps(terms.caps)
            .with_floors(terms.floors)
            .in_arrears(terms.in_arrears);
        if let Some(days) = terms.fixing_days {
            leg = leg.with_fixing_days(days);
        }
        let bond = Bond::from_coupons(
            terms.settlement_days,
            calendar,
            terms.issue_date,
            maturity_date,
            leg.build()?,
            &[terms.redemption],
        )?;
        ql_require!(
            bond.redemptions().len() == 1,
            "multiple redemptions created"
        );
        Ok(Self { bond })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Bond> for CmsRateBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for CmsRateBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
