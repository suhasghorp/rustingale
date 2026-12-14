//! Nth-to-default swap (`ql/experimental/credit/nthtodefault.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FixedRateCoupon};
use rustingale_core::{Rate, Real, Result, Size, ql_require};
use rustingale_instruments::{Instrument, InstrumentResults, ProtectionSide};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Schedule};

use super::basket::Basket;
use super::synthetic_cdo::premium_leg;

/// The terms of a [`NthToDefault`].
#[derive(Debug, Clone)]
pub struct NthToDefaultTerms {
    /// How many defaults trigger the protection.
    pub rank: Size,
    /// Whether the protection is bought or sold.
    pub side: ProtectionSide,
    /// The upfront, as a fraction of the nominal.
    pub upfront_rate: Rate,
    /// The running premium.
    pub premium_rate: Rate,
    /// The day counter of the premium.
    pub day_counter: DayCounter,
    /// The protected amount.
    pub nominal: Real,
    /// Whether the premium accrued at the default is paid.
    pub settles_premium_accrual: bool,
}

/// Swap of a premium against protection from the nth default in a basket
/// (`QuantLib::NthToDefault`).
#[derive(Debug, Clone)]
pub struct NthToDefault {
    basket: Arc<Basket>,
    premium_leg: Vec<FixedRateCoupon>,
    terms: NthToDefaultTerms,
}

impl NthToDefault {
    /// Swap on `basket` with the premium paid on `premium_schedule`.
    ///
    /// # Errors
    /// Returns an error if the rank is zero or larger than the basket, the
    /// basket starts after the premium, or the schedule or rates are not
    /// valid.
    pub fn new(
        basket: Arc<Basket>,
        premium_schedule: Schedule,
        terms: NthToDefaultTerms,
    ) -> Result<Self> {
        ql_require!(
            (1..=basket.size()).contains(&terms.rank),
            "rank {} is not in a basket of {}",
            terms.rank,
            basket.size()
        );
        ql_require!(
            basket.inception_date() <= premium_schedule.start_date()?,
            "basket did not exist before contract start"
        );
        let premium_leg = premium_leg(
            premium_schedule,
            terms.nominal,
            terms.premium_rate,
            terms.day_counter.clone(),
            BusinessDayConvention::Unadjusted,
        )?;
        Ok(Self {
            basket,
            premium_leg,
            terms,
        })
    }

    /// The basket.
    pub fn basket(&self) -> &Basket {
        &self.basket
    }

    /// The premium coupons.
    pub fn premium_leg(&self) -> &[FixedRateCoupon] {
        &self.premium_leg
    }

    /// The terms.
    pub const fn terms(&self) -> &NthToDefaultTerms {
        &self.terms
    }
}

impl Instrument for NthToDefault {
    /// Expired once the last premium date is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .premium_leg
            .iter()
            .all(|coupon| coupon.date() <= evaluation_date))
    }
}

/// The values of a [`NthToDefault`] (`NthToDefault::results`), signed for
/// its side.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NthToDefaultResults {
    /// The net present value: the sum of the following four.
    pub value: Real,
    /// The premiums paid if the swap is not triggered before. C++'s
    /// `premiumLegNPV` adds the upfront.
    pub premium_leg_npv: Real,
    /// The premium accrued when the swap is triggered. C++ includes it in
    /// the value but does not report it.
    pub accrual_npv: Real,
    /// The protection.
    pub protection_leg_npv: Real,
    /// The upfront.
    pub upfront_npv: Real,
    /// The running premium that makes the swap worth its upfront, if there is
    /// a premium leg to scale.
    pub fair_premium: Option<Rate>,
}

impl InstrumentResults for NthToDefaultResults {
    fn npv(&self) -> Real {
        self.value
    }
}
