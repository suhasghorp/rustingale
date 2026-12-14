//! Zero-coupon swap (`ql/instruments/zerocouponswap.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{
    CashFlow, CompoundingMultipleResetsPricer, FixedRateCoupon, Leg, MultipleResetsCoupon,
    SimpleCashFlow,
};
use rustingale_core::{Compounding, Natural, QlError, Rate, Real, Result, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, InterestRate, MakeSchedule,
    TimeUnit,
};

use crate::instrument::Instrument;
use crate::swap::{Swap, SwapResults, SwapType};

/// The fixed side of a [`ZeroCouponSwap`]: one payment at maturity.
#[derive(Debug, Clone)]
pub enum ZeroCouponFixedLeg {
    /// A given amount.
    Payment(Real),
    /// The base notional compounded annually at `rate` over the swap's life,
    /// less the notional: `N((1 + R)^T - 1)`.
    Rate {
        /// The fixed rate.
        rate: Rate,
        /// Day counter of the accrual time `T`.
        day_counter: DayCounter,
    },
}

/// The terms of a [`ZeroCouponSwap`] other than its fixed side.
#[derive(Debug, Clone)]
pub struct ZeroCouponSwapTerms {
    /// Payer or receiver of the fixed leg.
    pub swap_type: SwapType,
    /// Notional the floating leg compounds.
    pub base_nominal: Real,
    /// Start of the accrual.
    pub start_date: Date,
    /// End of the accrual.
    pub maturity_date: Date,
    /// The index compounded by the floating leg.
    pub ibor_index: Arc<IborIndex>,
    /// Calendar of the payment date.
    pub payment_calendar: Calendar,
    /// Convention of the payment date.
    pub payment_convention: BusinessDayConvention,
    /// Business days from maturity to payment.
    pub payment_delay: Natural,
}

/// A swap exchanging one fixed payment for the compounded index, both paid at
/// maturity (`QuantLib::ZeroCouponSwap`).
///
/// Leg 0 is the fixed leg, leg 1 the floating one, each holding one cash flow.
#[derive(Debug, Clone)]
pub struct ZeroCouponSwap {
    swap: Swap,
    terms: ZeroCouponSwapTerms,
    payment_date: Date,
}

impl ZeroCouponSwap {
    /// Swap with the given terms and fixed side.
    ///
    /// # Errors
    /// Returns an error if the base notional is negative, if the start date is
    /// not before the maturity date, or if a leg cannot be built.
    pub fn new(terms: ZeroCouponSwapTerms, fixed: ZeroCouponFixedLeg) -> Result<Self> {
        ql_require!(terms.base_nominal >= 0.0, "base nominal cannot be negative");
        ql_require!(
            terms.start_date < terms.maturity_date,
            "start date ({}) later than or equal to maturity date ({})",
            terms.start_date,
            terms.maturity_date
        );
        let payment_date = terms.payment_calendar.advance(
            terms.maturity_date,
            terms.payment_delay.try_into().map_err(|_| {
                QlError::InvalidArgument(format!(
                    "payment delay too large ({})",
                    terms.payment_delay
                ))
            })?,
            TimeUnit::Days,
            terms.payment_convention,
            false,
        )?;
        let floating: Arc<dyn CashFlow> = Arc::new(compounded_sub_periodic_coupon(
            payment_date,
            terms.start_date,
            terms.maturity_date,
            terms.base_nominal,
            &terms.ibor_index,
        )?);
        let fixed: Arc<dyn CashFlow> = match fixed {
            ZeroCouponFixedLeg::Payment(amount) => {
                Arc::new(SimpleCashFlow::new(amount, payment_date)?)
            }
            ZeroCouponFixedLeg::Rate { rate, day_counter } => {
                Arc::new(FixedRateCoupon::from_interest_rate(
                    payment_date,
                    terms.base_nominal,
                    InterestRate::new(
                        rate,
                        day_counter,
                        Compounding::Compounded,
                        Frequency::Annual,
                    )?,
                    terms.start_date,
                    terms.maturity_date,
                    None,
                    None,
                    None,
                ))
            }
        };
        let swap = match terms.swap_type {
            SwapType::Payer => Swap::new(vec![fixed], vec![floating]),
            SwapType::Receiver => {
                Swap::from_legs(vec![vec![fixed], vec![floating]], &[false, true])?
            }
        };
        Ok(Self {
            swap,
            terms,
            payment_date,
        })
    }

    /// The underlying two-leg swap.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// Payer or receiver.
    pub const fn swap_type(&self) -> SwapType {
        self.terms.swap_type
    }

    /// The base notional.
    pub const fn base_nominal(&self) -> Real {
        self.terms.base_nominal
    }

    /// Start of the accrual.
    pub const fn start_date(&self) -> Date {
        self.terms.start_date
    }

    /// End of the accrual.
    pub const fn maturity_date(&self) -> Date {
        self.terms.maturity_date
    }

    /// The payment date of both legs.
    pub const fn payment_date(&self) -> Date {
        self.payment_date
    }

    /// The Ibor index.
    pub const fn ibor_index(&self) -> &Arc<IborIndex> {
        &self.terms.ibor_index
    }

    /// The fixed leg.
    pub fn fixed_leg(&self) -> &Leg {
        &self.swap.legs()[0]
    }

    /// The floating leg.
    pub fn floating_leg(&self) -> &Leg {
        &self.swap.legs()[1]
    }

    /// The fixed payment.
    ///
    /// # Errors
    /// Returns an error if the amount cannot be computed.
    pub fn fixed_payment(&self, evaluation_date: Date) -> Result<Real> {
        self.fixed_leg()[0].amount(evaluation_date)
    }

    /// The fixed payment making the swap worth zero, from `results`.
    ///
    /// # Errors
    /// Returns "result not available" when the results carry no discount to
    /// the fixed leg's maturity (an expired swap).
    pub fn fair_fixed_payment(&self, results: &SwapResults) -> Result<Real> {
        // NPV = D_fix * (sign * fixed) + D_float * (-sign * float) = 0, so the
        // fair amount is the floating value over the fixed discount, with the
        // floating value's payer sign undone
        let end_discount = results
            .end_discounts
            .first()
            .copied()
            .flatten()
            .filter(|&d| d != 0.0)
            .ok_or_else(|| QlError::InvalidOperation("result not available".into()))?;
        let scaling = if self.swap.payer(1)? { -1.0 } else { 1.0 };
        Ok(results.leg_npv(1)? / (end_discount * scaling))
    }

    /// The fixed rate making the swap worth zero, annually compounded with
    /// `day_counter` (`N^fix = N((1 + R)^T - 1)`), from `results`.
    ///
    /// # Errors
    /// See [`Self::fair_fixed_payment`]; also fails for a non-positive
    /// compound factor.
    pub fn fair_fixed_rate(&self, results: &SwapResults, day_counter: DayCounter) -> Result<Rate> {
        let compound = self.fair_fixed_payment(results)? / self.terms.base_nominal + 1.0;
        Ok(InterestRate::implied_rate_dates(
            compound,
            day_counter,
            Compounding::Compounded,
            Frequency::Annual,
            self.terms.start_date,
            self.terms.maturity_date,
            None,
            None,
        )?
        .rate())
    }
}

/// The floating leg's one coupon: the index compounded over sub-periods of its
/// tenor, rolled backwards from maturity.
fn compounded_sub_periodic_coupon(
    payment_date: Date,
    start_date: Date,
    maturity_date: Date,
    nominal: Real,
    index: &Arc<IborIndex>,
) -> Result<MultipleResetsCoupon> {
    let schedule = MakeSchedule::new()
        .from(start_date)
        .to(maturity_date)
        .with_tenor(index.tenor())
        .with_calendar(index.fixing_calendar())
        .with_convention(index.business_day_convention())
        .backwards()
        .end_of_month(index.end_of_month())
        .build()?;
    MultipleResetsCoupon::new(
        payment_date,
        nominal,
        &schedule,
        Some(index.fixing_days()),
        Arc::clone(index),
        1.0,
        0.0,
        0.0,
        None,
        None,
        None,
        None,
    )?
    .with_pricer(CompoundingMultipleResetsPricer::new().into_arc())
}

impl AsRef<Swap> for ZeroCouponSwap {
    fn as_ref(&self) -> &Swap {
        &self.swap
    }
}

impl Instrument for ZeroCouponSwap {
    fn is_expired(&self, evaluation_date: Date) -> Result<bool> {
        self.swap.is_expired(evaluation_date)
    }
}
