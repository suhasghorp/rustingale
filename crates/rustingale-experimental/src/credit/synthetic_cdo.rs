//! Synthetic CDO tranche (`ql/experimental/credit/syntheticcdo.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, FixedRateCoupon, FixedRateLeg};
use rustingale_core::{Compounding, QlError, Rate, Real, Result, ql_require};
use rustingale_instruments::{Instrument, InstrumentResults, ProtectionSide};
use rustingale_time::{BusinessDayConvention, Date, DayCounter, Frequency, Schedule};

use super::basket::Basket;

/// The terms of a [`SyntheticCdo`].
#[derive(Debug, Clone)]
pub struct SyntheticCdoTerms {
    /// Whether the protection is bought or sold.
    pub side: ProtectionSide,
    /// The upfront, as a fraction of the notional.
    pub upfront_rate: Rate,
    /// The running premium.
    pub running_rate: Rate,
    /// The day counter of the premium.
    pub day_counter: DayCounter,
    /// The adjustment of the premium dates.
    pub payment_convention: BusinessDayConvention,
    /// The notional of the swap, if not that of the basket's tranche.
    pub notional: Option<Real>,
}

/// Swap of a premium on what is left of a tranche against its losses
/// (`QuantLib::SyntheticCDO`).
#[derive(Debug, Clone)]
pub struct SyntheticCdo {
    basket: Arc<Basket>,
    premium_leg: Vec<FixedRateCoupon>,
    terms: SyntheticCdoTerms,
}

impl SyntheticCdo {
    /// Swap on the tranche of `basket` with the premium paid on `schedule`.
    ///
    /// # Errors
    /// Returns an error if the basket starts after the premium, the notional
    /// is not positive, or the schedule or rates are not valid.
    pub fn new(basket: Arc<Basket>, schedule: Schedule, terms: SyntheticCdoTerms) -> Result<Self> {
        ql_require!(
            basket.inception_date() <= schedule.start_date()?,
            "basket did not exist before contract start"
        );
        let notional = terms.notional.unwrap_or_else(|| basket.tranche_notional());
        ql_require!(notional > 0.0, "notional ({notional}) must be positive");
        let premium_leg = premium_leg(
            schedule,
            notional,
            terms.running_rate,
            terms.day_counter.clone(),
            terms.payment_convention,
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

    /// The premium coupons, on the whole notional.
    pub fn premium_leg(&self) -> &[FixedRateCoupon] {
        &self.premium_leg
    }

    /// The terms.
    pub const fn terms(&self) -> &SyntheticCdoTerms {
        &self.terms
    }

    /// The notional.
    pub fn notional(&self) -> Real {
        self.terms
            .notional
            .unwrap_or_else(|| self.basket.tranche_notional())
    }

    /// The notional of the swap for each unit of that of the basket's tranche
    /// (`leverageFactor`).
    pub fn leverage_factor(&self) -> Real {
        self.notional() / self.basket.tranche_notional()
    }

    /// The notional left after the losses settled up to `date`
    /// (`remainingNotional`).
    ///
    /// # Errors
    /// Returns an error if a loss cannot be evaluated.
    pub fn remaining_notional(&self, date: Date) -> Result<Real> {
        let basket = self.basket();
        let lost = basket.tranche_loss(basket.settled_loss(date)?);
        Ok(self.leverage_factor() * (basket.tranche_notional() - lost))
    }
}

impl Instrument for SyntheticCdo {
    /// Expired once the last premium date is reached.
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self
            .premium_leg
            .iter()
            .all(|coupon| coupon.date() <= evaluation_date))
    }
}

/// The values of a [`SyntheticCdo`] (`SyntheticCDO::results`), signed for
/// its side: what is received is positive. C++'s inspectors instead make the
/// premium leg negative and the protection leg positive for both sides.
#[derive(Debug, Clone, PartialEq, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SyntheticCdoResults {
    /// The net present value: the sum of the following three.
    pub value: Real,
    /// The premiums.
    pub premium_leg_npv: Real,
    /// The protection.
    pub protection_leg_npv: Real,
    /// The upfront.
    pub upfront_npv: Real,
    /// The running premium that makes the swap worth zero given its upfront,
    /// if there is a premium leg to scale.
    pub fair_premium: Option<Rate>,
    /// The upfront that makes the swap worth zero given its running premium,
    /// if it is not past. C++ does not discount it, and gives a protection
    /// buyer the opposite.
    pub fair_upfront: Option<Rate>,
    /// The expected loss of the basket's tranche at the start of the first
    /// period to pay and at the end of each, zero for those paid.
    pub expected_tranche_losses: Vec<Real>,
}

impl InstrumentResults for SyntheticCdoResults {
    fn npv(&self) -> Real {
        self.value
    }
}

/// The sign of the premium for `side`.
pub(super) fn side_sign(side: ProtectionSide) -> Real {
    if side == ProtectionSide::Seller {
        1.0
    } else {
        -1.0
    }
}

/// Fixed-rate coupons on `schedule`.
pub(super) fn premium_leg(
    schedule: Schedule,
    notional: Real,
    rate: Rate,
    day_counter: DayCounter,
    convention: BusinessDayConvention,
) -> Result<Vec<FixedRateCoupon>> {
    let leg = FixedRateLeg::new(schedule)
        .with_notional(notional)
        .with_coupon_rate(rate, day_counter, Compounding::Simple, Frequency::Annual)?
        .with_payment_adjustment(convention)
        .build()?;
    ql_require!(!leg.is_empty(), "no premium periods in the schedule");
    leg.iter()
        .map(|flow| {
            flow.as_any()
                .downcast_ref::<FixedRateCoupon>()
                .cloned()
                .ok_or_else(|| QlError::InvalidArgument("fixed-rate coupon expected".into()))
        })
        .collect()
}
