//! Zero-coupon bond (`ql/instruments/bonds/zerocouponbond.{hpp,cpp}`).

use rustingale_core::{Natural, Real, Result};
use rustingale_time::{BusinessDayConvention, Calendar, Date};

use super::bond::Bond;
use crate::instrument::Instrument;

/// A bond paying only its redemption (`QuantLib::ZeroCouponBond`).
#[derive(Debug, Clone)]
pub struct ZeroCouponBond {
    bond: Bond,
}

impl ZeroCouponBond {
    /// Bond of `face_amount` redeemed at `redemption` percent on
    /// `maturity_date`, adjusted by `payment_convention` (C++'s defaults:
    /// `Following`, 100, no issue date).
    ///
    /// # Errors
    /// Returns an error if the redemption cannot be built.
    pub fn new(
        settlement_days: Natural,
        calendar: Calendar,
        face_amount: Real,
        maturity_date: Date,
        payment_convention: BusinessDayConvention,
        redemption: Real,
        issue_date: Option<Date>,
    ) -> Result<Self> {
        let redemption_date = calendar.adjust(maturity_date, payment_convention);
        Ok(Self {
            bond: Bond::single_redemption(
                settlement_days,
                calendar,
                issue_date,
                maturity_date,
                face_amount,
                redemption,
                redemption_date,
            )?,
        })
    }

    /// The bond.
    pub const fn bond(&self) -> &Bond {
        &self.bond
    }
}

impl AsRef<Bond> for ZeroCouponBond {
    fn as_ref(&self) -> &Bond {
        &self.bond
    }
}

impl Instrument for ZeroCouponBond {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.bond.is_expired(evaluation_date)
    }
}
