//! Forward-rate agreement (`ql/instruments/forwardrateagreement.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Compounding, Position, QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Frequency, InterestRate};

use crate::instrument::Instrument;

/// A forward-rate agreement: at its value date it pays the notional times
/// the difference between the forward rate and the strike over the
/// accrual, discounted back over that period
/// (`QuantLib::ForwardRateAgreement`).
///
/// C++ computes the price in the instrument; here [`Self::npv`] and the
/// other values take the evaluation date.
#[derive(Clone)]
pub struct ForwardRateAgreement {
    index: Arc<IborIndex>,
    value_date: Date,
    maturity_date: Date,
    position: Position,
    strike: Rate,
    notional: Real,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    use_indexed_coupon: bool,
}

impl std::fmt::Debug for ForwardRateAgreement {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ForwardRateAgreement")
            .field("index", &self.index.name())
            .field("value_date", &self.value_date)
            .field("maturity_date", &self.maturity_date)
            .field("position", &self.position)
            .field("strike", &self.strike)
            .field("notional", &self.notional)
            .field("use_indexed_coupon", &self.use_indexed_coupon)
            .finish_non_exhaustive()
    }
}

impl ForwardRateAgreement {
    /// A FRA on `index` from `value_date` to the index's maturity for it,
    /// whose forward rate is the index fixing.
    ///
    /// # Errors
    /// See [`Self::with_maturity`].
    pub fn new(
        index: Arc<IborIndex>,
        value_date: Date,
        position: Position,
        strike: Rate,
        notional: Real,
    ) -> Result<Self> {
        let maturity_date = index.maturity_date(value_date)?;
        let mut fra =
            Self::with_maturity(index, value_date, maturity_date, position, strike, notional)?;
        fra.use_indexed_coupon = true;
        Ok(fra)
    }

    /// A FRA on `index` from `value_date` to `maturity_date` (adjusted on
    /// the index's calendar), whose forward rate is the par rate
    /// forecast between the two dates.
    ///
    /// # Errors
    /// Returns "notionalAmount must be positive" or "valueDate must be
    /// earlier than maturityDate".
    pub fn with_maturity(
        index: Arc<IborIndex>,
        value_date: Date,
        maturity_date: Date,
        position: Position,
        strike: Rate,
        notional: Real,
    ) -> Result<Self> {
        let maturity_date = index
            .fixing_calendar()
            .adjust(maturity_date, index.business_day_convention());
        ql_require!(notional > 0.0, "notionalAmount must be positive");
        ql_require!(
            value_date < maturity_date,
            "valueDate must be earlier than maturityDate"
        );
        Ok(Self {
            index,
            value_date,
            maturity_date,
            position,
            strike,
            notional,
            discount_curve: None,
            use_indexed_coupon: false,
        })
    }

    /// Discounted on `curve` instead of the index's forwarding curve.
    #[must_use]
    pub fn with_discount_curve(mut self, curve: Arc<dyn YieldTermStructure>) -> Self {
        self.discount_curve = Some(curve);
        self
    }

    /// The index.
    pub const fn index(&self) -> &Arc<IborIndex> {
        &self.index
    }

    /// Start of the accrual.
    pub const fn value_date(&self) -> Date {
        self.value_date
    }

    /// End of the accrual.
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    /// The index fixing date for the value date.
    ///
    /// # Errors
    /// Returns an error if the date cannot be computed.
    pub fn fixing_date(&self) -> Result<Date> {
        self.index.fixing_date(self.value_date)
    }

    /// The strike, simple on the index's day counter.
    ///
    /// # Errors
    /// Returns an error if the rate cannot be built.
    pub fn strike_forward_rate(&self) -> Result<InterestRate> {
        self.simple_rate(self.strike)
    }

    fn simple_rate(&self, rate: Rate) -> Result<InterestRate> {
        InterestRate::new(
            rate,
            self.index.day_counter().clone(),
            Compounding::Simple,
            Frequency::Once,
        )
    }

    fn forwarding_curve(&self) -> Result<&Arc<dyn YieldTermStructure>> {
        self.index.forwarding_term_structure().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                self.index.name()
            ))
        })
    }

    /// The forward rate: the index fixing, or the par rate forecast from
    /// the value date to the maturity.
    ///
    /// # Errors
    /// Returns an error if the index has no forwarding curve or a fixing is
    /// missing.
    pub fn forward_rate(&self, evaluation_date: Date) -> Result<InterestRate> {
        let rate = if self.use_indexed_coupon {
            self.index
                .fixing(self.fixing_date()?, evaluation_date, false)?
        } else {
            let curve = self.forwarding_curve()?;
            (curve.discount(self.value_date, false)? / curve.discount(self.maturity_date, false)?
                - 1.0)
                / self
                    .index
                    .day_counter()
                    .year_fraction(self.value_date, self.maturity_date)
        };
        self.simple_rate(rate)
    }

    /// The amount paid at the value date.
    ///
    /// # Errors
    /// See [`Self::forward_rate`].
    pub fn amount(&self, evaluation_date: Date) -> Result<Real> {
        let forward = self.forward_rate(evaluation_date)?.rate();
        let t = self
            .index
            .day_counter()
            .year_fraction(self.value_date, self.maturity_date);
        Ok(
            self.notional * self.position.sign() * (forward - self.strike) * t
                / (1.0 + forward * t),
        )
    }

    /// The amount discounted from the value date.
    ///
    /// # Errors
    /// See [`Self::forward_rate`]; also if no curve discounts.
    pub fn npv(&self, evaluation_date: Date) -> Result<Real> {
        let amount = self.amount(evaluation_date)?;
        let discount = match &self.discount_curve {
            Some(curve) => curve,
            None => self.forwarding_curve()?,
        };
        Ok(amount * discount.discount(self.value_date, false)?)
    }
}

impl Instrument for ForwardRateAgreement {
    /// Expired once the value date is reached (C++'s default for events on
    /// the evaluation date).
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        Ok(self.value_date <= evaluation_date)
    }
}
