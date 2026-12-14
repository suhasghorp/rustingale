//! Swaptions as deterministic cash flows
//! (`ql/experimental/basismodels/swaptioncfs.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon, FixedRateCoupon, Leg, SimpleCashFlow};
use rustingale_core::{QlError, Real, Result, Time, close_enough, ql_require};
use rustingale_instruments::{FixedVsFloatingSwap, Swaption};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter};

/// How the spread of an Ibor rate over the discount curve is compounded
/// (C++'s `contTenorSpread` flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum TenorSpreadCompounding {
    /// The ratio of the two compound factors, less one, paid at the start
    /// of the accrual period.
    #[default]
    Continuous,
    /// The difference of the two rates, paid when the coupon is.
    Simple,
}

fn time_from(reference_date: Date, date: Date) -> Time {
    DayCounter::new(Actual365Fixed::new()).year_fraction(reference_date, date)
}

fn times_and_weights(leg: &Leg, reference_date: Date) -> Result<(Vec<Time>, Vec<Real>)> {
    leg.iter()
        .map(|cf| {
            Ok((
                time_from(reference_date, cf.date()),
                cf.amount(reference_date)?,
            ))
        })
        .collect::<Result<Vec<_>>>()
        .map(|flows| flows.into_iter().unzip())
}

/// An Ibor leg as fixed flows on the discount curve: the notional received
/// at the start and paid back at the end, and in between the tenor spreads
/// (`QuantLib::IborLegCashFlows`).
///
/// Discounted, the flows are worth as much as the leg. Coupons whose accrual
/// started before the reference date of the curve are left out. Times are on
/// the Actual/365 (Fixed) day counter from that date.
#[derive(Clone)]
pub struct IborLegCashFlows {
    reference_date: Date,
    leg: Leg,
    times: Vec<Time>,
    weights: Vec<Real>,
}

impl std::fmt::Debug for IborLegCashFlows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IborLegCashFlows")
            .field("reference_date", &self.reference_date)
            .field("times", &self.times)
            .field("weights", &self.weights)
            .finish_non_exhaustive()
    }
}

fn as_coupon(cash_flow: &Arc<dyn CashFlow>) -> Result<&dyn Coupon> {
    cash_flow
        .as_coupon()
        .ok_or_else(|| QlError::InvalidArgument("leg cash flow is no coupon".into()))
}

impl IborLegCashFlows {
    /// The flows equivalent to `ibor_leg` on `discount_curve`.
    ///
    /// # Errors
    /// Returns an error if a flow of the leg is not a coupon or cannot be
    /// forecast, or if the notional changes along the leg: only the first and
    /// last are exchanged, and C++ gives a wrong value.
    pub fn new(
        ibor_leg: &Leg,
        discount_curve: &dyn YieldTermStructure,
        compounding: TenorSpreadCompounding,
    ) -> Result<Self> {
        let reference_date = discount_curve.reference_date();
        let coupons = ibor_leg.iter().map(as_coupon).collect::<Result<Vec<_>>>()?;
        let first = coupons
            .iter()
            .position(|c| c.accrual_start_date() >= reference_date)
            .unwrap_or(coupons.len());
        let coupons = &coupons[first..];
        let mut leg = Leg::with_capacity(coupons.len() + 2);
        if let (Some(first), Some(last)) = (coupons.first(), coupons.last()) {
            let nominal = first.nominal();
            ql_require!(
                coupons.iter().all(|c| close_enough(c.nominal(), nominal)),
                "the notional must be constant along the floating leg"
            );
            leg.push(Arc::new(SimpleCashFlow::new(
                nominal,
                first.accrual_start_date(),
            )?));
            for coupon in coupons {
                leg.push(Arc::new(Self::spread_payment(
                    *coupon,
                    discount_curve,
                    compounding,
                )?));
            }
            leg.push(Arc::new(SimpleCashFlow::new(
                -nominal,
                last.accrual_end_date(),
            )?));
        }
        let (times, weights) = times_and_weights(&leg, reference_date)?;
        Ok(Self {
            reference_date,
            leg,
            times,
            weights,
        })
    }

    fn spread_payment(
        coupon: &dyn Coupon,
        discount_curve: &dyn YieldTermStructure,
        compounding: TenorSpreadCompounding,
    ) -> Result<FixedRateCoupon> {
        let (start, end) = (coupon.accrual_start_date(), coupon.accrual_end_date());
        let tau = coupon.accrual_period();
        let libor = coupon.rate(discount_curve.reference_date())?;
        let compound =
            discount_curve.discount(start, false)? / discount_curve.discount(end, false)?;
        let (spread, payment_date) = match compounding {
            TenorSpreadCompounding::Continuous => {
                (((1.0 + tau * libor) / compound - 1.0) / tau, start)
            }
            TenorSpreadCompounding::Simple => (libor - (compound - 1.0) / tau, coupon.date()),
        };
        FixedRateCoupon::new(
            payment_date,
            coupon.nominal(),
            spread,
            coupon.day_counter().clone(),
            start,
            end,
            None,
            None,
            None,
        )
    }

    /// The reference date of the times.
    pub const fn reference_date(&self) -> Date {
        self.reference_date
    }

    /// The notional, the spread payments and the notional paid back.
    pub const fn leg(&self) -> &Leg {
        &self.leg
    }

    /// The payment times.
    pub fn times(&self) -> &[Time] {
        &self.times
    }

    /// The amounts.
    pub fn weights(&self) -> &[Real] {
        &self.weights
    }
}

/// A swap as fixed flows on the discount curve (`QuantLib::SwapCashFlows`).
#[derive(Clone)]
pub struct SwapCashFlows {
    float: IborLegCashFlows,
    fixed_leg: Leg,
    fixed_times: Vec<Time>,
    fixed_weights: Vec<Real>,
    annuity_weights: Vec<Real>,
}

impl std::fmt::Debug for SwapCashFlows {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapCashFlows")
            .field("float", &self.float)
            .field("fixed_times", &self.fixed_times)
            .field("fixed_weights", &self.fixed_weights)
            .field("annuity_weights", &self.annuity_weights)
            .finish_non_exhaustive()
    }
}

impl SwapCashFlows {
    /// The flows equivalent to `swap` on `discount_curve`; both legs are
    /// taken as received.
    ///
    /// # Errors
    /// See [`IborLegCashFlows::new`].
    pub fn new(
        swap: &FixedVsFloatingSwap,
        discount_curve: &dyn YieldTermStructure,
        compounding: TenorSpreadCompounding,
    ) -> Result<Self> {
        let float = IborLegCashFlows::new(swap.floating_leg(), discount_curve, compounding)?;
        let reference_date = float.reference_date;
        let mut fixed_leg = Leg::new();
        let mut annuity_weights = Vec::new();
        for cash_flow in swap.fixed_leg() {
            let coupon = as_coupon(cash_flow)?;
            if coupon.accrual_start_date() >= reference_date {
                annuity_weights.push(coupon.nominal() * coupon.accrual_period());
                fixed_leg.push(Arc::clone(cash_flow));
            }
        }
        let (fixed_times, fixed_weights) = times_and_weights(&fixed_leg, reference_date)?;
        Ok(Self {
            float,
            fixed_leg,
            fixed_times,
            fixed_weights,
            annuity_weights,
        })
    }

    /// The flows of the floating leg.
    pub const fn float(&self) -> &IborLegCashFlows {
        &self.float
    }

    /// The fixed coupons not yet accruing.
    pub const fn fixed_leg(&self) -> &Leg {
        &self.fixed_leg
    }

    /// The payment times of the fixed coupons.
    pub fn fixed_times(&self) -> &[Time] {
        &self.fixed_times
    }

    /// The amounts of the fixed coupons.
    pub fn fixed_weights(&self) -> &[Real] {
        &self.fixed_weights
    }

    /// The notional times the accrual period of each fixed coupon.
    pub fn annuity_weights(&self) -> &[Real] {
        &self.annuity_weights
    }
}

/// A swaption as fixed flows on the discount curve
/// (`QuantLib::SwaptionCashFlows`).
#[derive(Debug, Clone)]
pub struct SwaptionCashFlows {
    swap: SwapCashFlows,
    exercise_times: Vec<Time>,
}

impl SwaptionCashFlows {
    /// The flows equivalent to the swap underlying `swaption`, and the times
    /// of the exercise dates after the reference date.
    ///
    /// # Errors
    /// See [`IborLegCashFlows::new`].
    pub fn new(
        swaption: &Swaption,
        discount_curve: &dyn YieldTermStructure,
        compounding: TenorSpreadCompounding,
    ) -> Result<Self> {
        let swap = SwapCashFlows::new(swaption.underlying(), discount_curve, compounding)?;
        let reference_date = swap.float.reference_date;
        let exercise_times = swaption
            .exercise()
            .dates()
            .iter()
            .filter(|&&date| date > reference_date)
            .map(|&date| time_from(reference_date, date))
            .collect();
        Ok(Self {
            swap,
            exercise_times,
        })
    }

    /// The flows of the underlying swap.
    pub const fn swap(&self) -> &SwapCashFlows {
        &self.swap
    }

    /// The future exercise times.
    pub fn exercise_times(&self) -> &[Time] {
        &self.exercise_times
    }
}
