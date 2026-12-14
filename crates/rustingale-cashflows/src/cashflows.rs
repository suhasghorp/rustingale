//! Cash flow leg analytics: NPV, BPS, ATM rate, yield (IRR), duration, convexity,
//! BPV, YVBP, Z-spread, and coupon inspection (C++ `ql/cashflows/cashflows.hpp`).

use std::sync::Arc;

use rustingale_core::{
    Compounding, DiscountFactor, Natural, Rate, Real, Result, Spread, Time, ql_require,
};
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::solvers1d::{Brent, NewtonSafe};
use rustingale_termstructures::{TermStructure, YieldTermStructure};
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate};

use crate::cashflow::CashFlow;
use crate::coupon::Coupon;
use crate::duration::DurationType;

/// Zero-spreaded yield term structure borrowing an underlying [`YieldTermStructure`]
/// (C++ `ql/termstructures/yield/zerospreadedtermstructure.hpp`).
///
/// Shifts the zero yield of an underlying [`YieldTermStructure`] by an additive spread
/// defined under a given [`Compounding`], [`Frequency`], and optional [`DayCounter`].
pub struct BorrowedZeroSpreadedTermStructure<'a> {
    underlying: &'a dyn YieldTermStructure,
    spread: Spread,
    compounding: Compounding,
    frequency: Frequency,
    day_counter: DayCounter,
    allows_extrapolation: bool,
}

impl std::fmt::Debug for BorrowedZeroSpreadedTermStructure<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BorrowedZeroSpreadedTermStructure")
            .field("spread", &self.spread)
            .field("compounding", &self.compounding)
            .field("frequency", &self.frequency)
            .finish_non_exhaustive()
    }
}

impl<'a> BorrowedZeroSpreadedTermStructure<'a> {
    /// Construct a new [`BorrowedZeroSpreadedTermStructure`] using `underlying.day_counter()`.
    pub fn new(
        underlying: &'a dyn YieldTermStructure,
        spread: Spread,
        compounding: Compounding,
        frequency: Frequency,
    ) -> Self {
        Self {
            underlying,
            spread,
            compounding,
            frequency,
            day_counter: underlying.day_counter().clone(),
            allows_extrapolation: underlying.allows_extrapolation(),
        }
    }

    /// Override the [`DayCounter`] used to convert the spread into continuous compounding.
    #[must_use]
    pub fn with_day_counter(mut self, day_counter: DayCounter) -> Self {
        self.day_counter = day_counter;
        self
    }

    fn zero_yield_impl(&self, t: Time) -> Result<Rate> {
        let zero_rate =
            self.underlying
                .zero_rate_time(t, self.compounding, self.frequency, true)?;
        let spreaded = InterestRate::new(
            zero_rate.rate() + self.spread,
            self.day_counter.clone(),
            self.compounding,
            self.frequency,
        )?;
        let equiv = spreaded.equivalent_rate(
            Compounding::Continuous,
            Frequency::NoFrequency,
            t.max(1e-12),
        )?;
        Ok(equiv.rate())
    }
}

impl Extrapolator for BorrowedZeroSpreadedTermStructure<'_> {
    fn enable_extrapolation(&mut self) {
        self.allows_extrapolation = true;
    }

    fn disable_extrapolation(&mut self) {
        self.allows_extrapolation = false;
    }

    fn allows_extrapolation(&self) -> bool {
        self.allows_extrapolation
    }
}

impl TermStructure for BorrowedZeroSpreadedTermStructure<'_> {
    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn reference_date(&self) -> Date {
        self.underlying.reference_date()
    }

    fn max_date(&self) -> Date {
        self.underlying.max_date()
    }

    fn calendar(&self) -> &Calendar {
        self.underlying.calendar()
    }

    fn settlement_days(&self) -> Option<Natural> {
        self.underlying.settlement_days()
    }
}

impl YieldTermStructure for BorrowedZeroSpreadedTermStructure<'_> {
    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        if t == 0.0 {
            Ok(1.0)
        } else {
            Ok((-self.zero_yield_impl(t)? * t).exp())
        }
    }
}

/// Namespace of cash-flow leg analytics (C++ `QuantLib::CashFlows`).
#[derive(Debug, Clone, Copy)]
pub struct CashFlows;

fn resolve_settlement(settlement_date: Option<Date>, default_date: Date) -> Date {
    settlement_date.unwrap_or(default_date)
}

impl CashFlows {
    /// Return the earliest start date (accrual start for coupons, cash-flow date otherwise).
    pub fn start_date(leg: &[Arc<dyn CashFlow>]) -> Option<Date> {
        leg.iter()
            .map(|cf| {
                cf.as_coupon()
                    .map_or_else(|| cf.date(), Coupon::accrual_start_date)
            })
            .min()
    }

    /// Return the latest maturity date (accrual end for coupons, cash-flow date otherwise).
    pub fn maturity_date(leg: &[Arc<dyn CashFlow>]) -> Option<Date> {
        leg.iter()
            .map(|cf| {
                cf.as_coupon()
                    .map_or_else(|| cf.date(), Coupon::accrual_end_date)
            })
            .max()
    }

    /// Return `true` if every cash flow in `leg` has already occurred by `settlement_date`.
    pub fn is_expired(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> bool {
        leg.iter().all(|cf| {
            cf.has_occurred_on(
                settlement_date,
                eval_date,
                Some(include_settlement_date_flows),
                None,
            )
        })
    }

    /// Return the most recent cash flow that has occurred on or before `settlement_date`.
    pub fn previous_cashflow(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<&Arc<dyn CashFlow>> {
        let last_next = Self::next_cashflow_index(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        );
        match last_next {
            Some(0) => None,
            Some(idx) => {
                let prev_date = leg[idx - 1].date();
                leg[..idx].iter().rfind(|cf| cf.date() == prev_date)
            }
            None => leg.last(),
        }
    }

    /// Return the next cash flow occurring after `settlement_date`.
    pub fn next_cashflow(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<&Arc<dyn CashFlow>> {
        Self::next_cashflow_index(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )
        .and_then(|idx| leg.get(idx))
    }

    fn next_cashflow_index(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<usize> {
        let mut best: Option<(Date, usize)> = None;
        for (i, cf) in leg.iter().enumerate() {
            if !cf.has_occurred_on(
                settlement_date,
                eval_date,
                Some(include_settlement_date_flows),
                None,
            ) {
                match best {
                    None => best = Some((cf.date(), i)),
                    Some((d, _)) if cf.date() < d => best = Some((cf.date(), i)),
                    _ => {}
                }
            }
        }
        best.map(|(_, i)| i)
    }

    /// Return the date of the previous cash flow.
    pub fn previous_cashflow_date(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        Self::previous_cashflow(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )
        .map(|cf| cf.date())
    }

    /// Return the date of the next cash flow.
    pub fn next_cashflow_date(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        Self::next_cashflow(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )
        .map(|cf| cf.date())
    }

    /// Return the total amount of all cash flows falling on the previous cash-flow date.
    pub fn previous_cashflow_amount(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        let Some(prev_date) = Self::previous_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return Ok(0.0);
        };
        let mut total = 0.0;
        for cf in leg {
            if cf.date() == prev_date {
                total += cf.amount(eval_date)?;
            }
        }
        Ok(total)
    }

    /// Return the total amount of all cash flows falling on the next cash-flow date.
    pub fn next_cashflow_amount(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return Ok(0.0);
        };
        let mut total = 0.0;
        for cf in leg {
            if cf.date() == next_date {
                total += cf.amount(eval_date)?;
            }
        }
        Ok(total)
    }

    /// Return the weighted coupon rate on the previous cash-flow date.
    pub fn previous_coupon_rate(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        let Some(prev_date) = Self::previous_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return Ok(0.0);
        };
        Self::aggregate_coupon_rate(leg, prev_date, eval_date)
    }

    /// Return the weighted coupon rate on the next cash-flow date.
    pub fn next_coupon_rate(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return Ok(0.0);
        };
        Self::aggregate_coupon_rate(leg, next_date, eval_date)
    }

    fn aggregate_coupon_rate(
        leg: &[Arc<dyn CashFlow>],
        target_date: Date,
        eval_date: Date,
    ) -> Result<Rate> {
        let mut num = 0.0;
        let mut den = 0.0;
        let mut is_coupon = false;
        for cf in leg {
            if cf.date() == target_date
                && let Some(c) = cf.as_coupon()
            {
                is_coupon = true;
                let product = c.nominal() * c.accrual_period();
                if c.accrual_period() > 0.0 {
                    num += c.rate(eval_date)? * product;
                    den += product;
                }
            }
        }
        if !is_coupon {
            return Ok(0.0);
        }
        if den == 0.0 {
            for cf in leg {
                if cf.date() == target_date
                    && let Some(c) = cf.as_coupon()
                {
                    return c.rate(eval_date);
                }
            }
            Ok(0.0)
        } else {
            Ok(num / den)
        }
    }

    /// Return the nominal of the next coupon (or `0.0` if none).
    pub fn nominal(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Real {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return 0.0;
        };
        for cf in leg {
            if cf.date() == next_date
                && let Some(c) = cf.as_coupon()
            {
                return c.nominal();
            }
        }
        0.0
    }

    /// Return the accrual start date of the next coupon.
    pub fn accrual_start_date(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        let next_date = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )?;
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::accrual_start_date))
    }

    /// Return the accrual end date of the next coupon.
    pub fn accrual_end_date(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        let next_date = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )?;
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::accrual_end_date))
    }

    /// Return the reference period start date of the next coupon.
    pub fn reference_period_start(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        let next_date = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )?;
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::reference_period_start))
    }

    /// Return the reference period end date of the next coupon.
    pub fn reference_period_end(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Option<Date> {
        let next_date = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        )?;
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::reference_period_end))
    }

    /// Return the accrual period (year fraction) of the next coupon.
    pub fn accrual_period(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Time {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return 0.0;
        };
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::accrual_period))
            .unwrap_or(0.0)
    }

    /// Return the accrual days of the next coupon.
    pub fn accrual_days(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> i64 {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return 0;
        };
        leg.iter()
            .filter(|cf| cf.date() == next_date)
            .find_map(|cf| cf.as_coupon().map(Coupon::accrual_days))
            .unwrap_or(0)
            .into()
    }

    /// Return the accrued period up to `settlement_date` for the next coupon.
    pub fn accrued_period(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Time {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return 0.0;
        };
        for cf in leg {
            if cf.date() == next_date
                && let Some(c) = cf.as_coupon()
            {
                return c.accrued_period(settlement_date);
            }
        }
        0.0
    }

    /// Return the accrued days up to `settlement_date` for the next coupon.
    pub fn accrued_days(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> i64 {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return 0;
        };
        for cf in leg {
            if cf.date() == next_date
                && let Some(c) = cf.as_coupon()
            {
                return c.accrued_days(settlement_date).into();
            }
        }
        0
    }

    /// Return the total accrued amount at `settlement_date` across active coupons.
    pub fn accrued_amount(
        leg: &[Arc<dyn CashFlow>],
        include_settlement_date_flows: bool,
        settlement_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        let Some(next_date) = Self::next_cashflow_date(
            leg,
            include_settlement_date_flows,
            settlement_date,
            eval_date,
        ) else {
            return Ok(0.0);
        };
        let mut total = 0.0;
        for cf in leg {
            if cf.date() == next_date
                && let Some(c) = cf.as_coupon()
            {
                total += c.accrued_amount(settlement_date, eval_date)?;
            }
        }
        Ok(total)
    }

    /// Compute the NPV of `leg` using a [`YieldTermStructure`].
    ///
    /// If `settlement_date` is `None`, `discount_curve.reference_date()` is used.
    /// If `npv_date` is `None`, `settlement_date` is used.
    pub fn npv(
        leg: &[Arc<dyn CashFlow>],
        discount_curve: &dyn YieldTermStructure,
        include_settlement_date_flows: bool,
        settlement_date: Option<Date>,
        npv_date: Option<Date>,
        eval_date: Date,
    ) -> Result<Real> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let sett = resolve_settlement(settlement_date, discount_curve.reference_date());
        let npv_d = resolve_settlement(npv_date, sett);

        let mut total_npv = 0.0;
        for cf in leg {
            if !cf.has_occurred_on(sett, eval_date, Some(include_settlement_date_flows), None)
                && !cf.trading_ex_coupon(sett)
            {
                let d = discount_curve.discount(cf.date(), false)?;
                total_npv += cf.amount(eval_date)? * d;
            }
        }
        Ok(total_npv / discount_curve.discount(npv_d, false)?)
    }

    /// Compute the BPS (basis-point sensitivity) of `leg` using a [`YieldTermStructure`].
    pub fn bps(
        leg: &[Arc<dyn CashFlow>],
        discount_curve: &dyn YieldTermStructure,
        include_settlement_date_flows: bool,
        settlement_date: Option<Date>,
        npv_date: Option<Date>,
        eval_date: Date,
    ) -> Result<Real> {
        const BASIS_POINT: Real = 1.0e-4;
        if leg.is_empty() {
            return Ok(0.0);
        }
        let sett = resolve_settlement(settlement_date, discount_curve.reference_date());
        let npv_d = resolve_settlement(npv_date, sett);

        let mut total_bps = 0.0;
        for cf in leg {
            if !cf.has_occurred_on(sett, eval_date, Some(include_settlement_date_flows), None)
                && !cf.trading_ex_coupon(sett)
                && let Some(c) = cf.as_coupon()
            {
                total_bps +=
                    c.nominal() * c.accrual_period() * discount_curve.discount(cf.date(), false)?;
            }
        }
        Ok(total_bps * BASIS_POINT / discount_curve.discount(npv_d, false)?)
    }

    /// Compute `(npv, bps)` in a single pass over `leg`.
    pub fn npvbps(
        leg: &[Arc<dyn CashFlow>],
        discount_curve: &dyn YieldTermStructure,
        include_settlement_date_flows: bool,
        settlement_date: Option<Date>,
        npv_date: Option<Date>,
        eval_date: Date,
    ) -> Result<(Real, Real)> {
        const BASIS_POINT: Real = 1.0e-4;
        if leg.is_empty() {
            return Ok((0.0, 0.0));
        }
        let sett = resolve_settlement(settlement_date, discount_curve.reference_date());
        let npv_d = resolve_settlement(npv_date, sett);

        let mut total_npv = 0.0;
        let mut total_bps = 0.0;
        for cf in leg {
            if !cf.has_occurred_on(sett, eval_date, Some(include_settlement_date_flows), None)
                && !cf.trading_ex_coupon(sett)
            {
                let df = discount_curve.discount(cf.date(), false)?;
                total_npv += cf.amount(eval_date)? * df;
                if let Some(c) = cf.as_coupon() {
                    total_bps += c.nominal() * c.accrual_period() * df;
                }
            }
        }
        let npv_df = discount_curve.discount(npv_d, false)?;
        Ok((total_npv / npv_df, total_bps * BASIS_POINT / npv_df))
    }

    /// Return the at-the-money fixed rate: the coupon rate making the leg
    /// worth `target_npv` at `npv_date` (default: its value on the curve).
    /// Cash flows other than coupons (redemptions, say) keep their amounts.
    pub fn atm_rate(
        leg: &[Arc<dyn CashFlow>],
        discount_curve: &dyn YieldTermStructure,
        include_settlement_date_flows: bool,
        settlement_date: Option<Date>,
        npv_date: Option<Date>,
        eval_date: Date,
        target_npv: Option<Real>,
    ) -> Result<Rate> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let sett = resolve_settlement(settlement_date, discount_curve.reference_date());
        let npv_d = resolve_settlement(npv_date, sett);
        let mut npv = 0.0;
        let mut bps = 0.0;
        let mut non_sensitive_npv = 0.0;
        for cf in leg {
            if !cf.has_occurred_on(sett, eval_date, Some(include_settlement_date_flows), None)
                && !cf.trading_ex_coupon(sett)
            {
                let df = discount_curve.discount(cf.date(), false)?;
                let amount = cf.amount(eval_date)? * df;
                npv += amount;
                match cf.as_coupon() {
                    Some(c) => bps += c.nominal() * c.accrual_period() * df,
                    None => non_sensitive_npv += amount,
                }
            }
        }
        let target = match target_npv {
            None => npv - non_sensitive_npv,
            Some(target) => target * discount_curve.discount(npv_d, false)? - non_sensitive_npv,
        };
        if target == 0.0 {
            return Ok(0.0);
        }
        ql_require!(bps != 0.0, "null bps: impossible atm rate");
        Ok(target / bps)
    }

    /// The NPV of `leg` discounted at the flat yield `y`, compounding period
    /// by period between payment dates (`CashFlows::npv(leg, InterestRate,
    /// ...)`). Coupons trading ex at settlement count as zero but still
    /// advance the discounting.
    pub fn npv_yield(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let (y_main, y_exception) = stepwise_yields(y)?;
        let final_date = leg[leg.len() - 1].date();
        let dc = y.day_counter();
        let mut npv = 0.0;
        let mut discount = 1.0;
        let mut last_date = npv_date;
        let mut in_first_period = true;
        for cf in leg {
            if cf.has_occurred_on(
                settlement_date,
                eval_date,
                Some(include_settlement_date_flows),
                None,
            ) {
                continue;
            }
            let amount = if cf.trading_ex_coupon(settlement_date) {
                0.0
            } else {
                cf.amount(eval_date)?
            };
            let y_i = choose(
                &y_main,
                &y_exception,
                y.compounding(),
                in_first_period,
                cf.date(),
                final_date,
            );
            let dt = stepwise_discount_time(cf.as_ref(), dc, npv_date, last_date);
            discount *= y_i.discount_factor(dt)?;
            npv += amount * discount;
            last_date = cf.date();
            in_first_period = false;
        }
        Ok(npv)
    }

    /// The basis-point sensitivity of the coupons of `leg` at the flat yield
    /// `y` (`CashFlows::bps(leg, InterestRate, ...)`).
    pub fn bps_yield(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        const BASIS_POINT: Real = 1.0e-4;
        if leg.is_empty() {
            return Ok(0.0);
        }
        let (y_main, y_exception) = stepwise_yields(y)?;
        let final_date = leg[leg.len() - 1].date();
        let dc = y.day_counter();
        let mut bps = 0.0;
        let mut discount = 1.0;
        let mut last_date = npv_date;
        let mut in_first_period = true;
        for cf in leg {
            if cf.has_occurred_on(
                settlement_date,
                eval_date,
                Some(include_settlement_date_flows),
                None,
            ) {
                continue;
            }
            let Some(coupon) = cf.as_coupon() else {
                continue;
            };
            let y_i = choose(
                &y_main,
                &y_exception,
                y.compounding(),
                in_first_period,
                cf.date(),
                final_date,
            );
            let dt = stepwise_discount_time(cf.as_ref(), dc, npv_date, last_date);
            discount *= y_i.discount_factor(dt)?;
            bps += coupon.nominal() * coupon.accrual_period() * discount;
            last_date = cf.date();
            in_first_period = false;
        }
        Ok(BASIS_POINT * bps)
    }

    /// The yield making the NPV of `leg` equal to `target_npv`, by a
    /// Newton-safe search from `guess` (`CashFlows::yield`).
    ///
    /// # Errors
    /// Returns an error if the cash flows cannot reach `target_npv` given
    /// their signs, or if the solver fails.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ CashFlows signature"
    )]
    pub fn yield_rate(
        leg: &[Arc<dyn CashFlow>],
        target_npv: Real,
        day_counter: &DayCounter,
        compounding: Compounding,
        frequency: Frequency,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
        accuracy: Real,
        max_iterations: usize,
        guess: Rate,
    ) -> Result<Rate> {
        let finder = IrrFinder {
            leg,
            target_npv,
            day_counter: day_counter.clone(),
            compounding,
            frequency,
            include_settlement_date_flows,
            settlement_date,
            npv_date,
            eval_date,
        };
        finder.check_sign()?;
        let mut solver = NewtonSafe::new();
        solver.set_max_evaluations(max_iterations);
        let step = if guess.abs() > 1e-6 {
            guess.abs() / 10.0
        } else {
            0.01
        };
        solver.solve_fn_with_step(
            |x| finder.value(x).unwrap_or(f64::NAN),
            |x| finder.derivative(x).unwrap_or(f64::NAN),
            accuracy,
            guess,
            step,
        )
    }

    /// The duration of `leg` (simple, Macaulay or modified) at the flat
    /// yield `y`.
    ///
    /// # Errors
    /// Returns an error for a Macaulay duration on a yield that is not
    /// compounded.
    pub fn duration(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        duration_type: DurationType,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Time> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let results = |first, weighted| {
            cash_flow_results(
                leg,
                y,
                include_settlement_date_flows,
                settlement_date,
                npv_date,
                eval_date,
                first,
                false,
                weighted,
            )
        };
        match duration_type {
            DurationType::Simple => {
                let r = results(false, true)?;
                Ok(if r.npv == 0.0 {
                    0.0
                } else {
                    r.weighted_time / r.npv
                })
            }
            DurationType::Modified => Self::modified_duration(
                leg,
                y,
                include_settlement_date_flows,
                settlement_date,
                npv_date,
                eval_date,
            ),
            DurationType::Macaulay => {
                ql_require!(
                    y.compounding() == Compounding::Compounded,
                    "compounded rate required"
                );
                Ok((1.0 + y.rate() / f64::from(y.frequency().as_i32()))
                    * Self::modified_duration(
                        leg,
                        y,
                        include_settlement_date_flows,
                        settlement_date,
                        npv_date,
                        eval_date,
                    )?)
            }
        }
    }

    fn modified_duration(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Time> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let r = cash_flow_results(
            leg,
            y,
            include_settlement_date_flows,
            settlement_date,
            npv_date,
            eval_date,
            true,
            false,
            false,
        )?;
        Ok(if r.npv == 0.0 {
            0.0
        } else {
            -r.first_derivative / r.npv
        })
    }

    /// The convexity of `leg` at the flat yield `y`.
    pub fn convexity(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let r = cash_flow_results(
            leg,
            y,
            include_settlement_date_flows,
            settlement_date,
            npv_date,
            eval_date,
            true,
            true,
            false,
        )?;
        Ok(if r.npv == 0.0 {
            0.0
        } else {
            r.second_derivative / r.npv
        })
    }

    /// Compute the basis-point value (dollar duration for a 1bp shift in yield).
    pub fn basis_point_value(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let r = cash_flow_results(
            leg,
            y,
            include_settlement_date_flows,
            settlement_date,
            npv_date,
            eval_date,
            true,
            true,
            false,
        )?;
        let delta_y = -0.0001;
        let modified_dur = if r.npv == 0.0 {
            0.0
        } else {
            -r.first_derivative / r.npv
        };
        let convexity = if r.npv == 0.0 {
            0.0
        } else {
            r.second_derivative / r.npv
        };
        let mut d_npv = r.npv * modified_dur * delta_y;
        d_npv += 0.5 * r.npv * convexity * delta_y * delta_y;
        Ok(d_npv)
    }

    /// The yield change for a one-cent change in price per unit of NPV:
    /// `0.01 / (-npv * modified duration)` (`CashFlows::yieldValueBasisPoint`).
    ///
    /// # Errors
    /// Returns an error if the cash flows have zero price sensitivity to yield.
    pub fn yield_value_basis_point(
        leg: &[Arc<dyn CashFlow>],
        y: &InterestRate,
        include_settlement_date_flows: bool,
        settlement_date: Date,
        npv_date: Date,
        eval_date: Date,
    ) -> Result<Real> {
        if leg.is_empty() {
            return Ok(0.0);
        }
        let r = cash_flow_results(
            leg,
            y,
            include_settlement_date_flows,
            settlement_date,
            npv_date,
            eval_date,
            true,
            false,
            false,
        )?;
        let shift = 0.01;
        let denom = if r.npv == 0.0 {
            0.0
        } else {
            r.first_derivative
        };
        ql_require!(
            !rustingale_core::close(denom, 0.0),
            "null modified duration in yield_value_basis_point"
        );
        Ok(1.0 / denom * shift)
    }

    /// Solve for the constant Z-spread over `discount_curve` that equates leg NPV to `target_npv`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ CashFlows signature"
    )]
    pub fn z_spread(
        leg: &[Arc<dyn CashFlow>],
        target_npv: Real,
        discount_curve: &dyn YieldTermStructure,
        day_counter: &DayCounter,
        compounding: Compounding,
        frequency: Frequency,
        include_settlement_date_flows: bool,
        settlement_date: Option<Date>,
        npv_date: Option<Date>,
        eval_date: Date,
        accuracy: Real,
        max_iterations: usize,
        guess: Rate,
    ) -> Result<Spread> {
        let sett = resolve_settlement(settlement_date, discount_curve.reference_date());
        let npv_d = resolve_settlement(npv_date, sett);

        let mut cashflows = Vec::with_capacity(leg.len());
        for cf in leg {
            if !cf.has_occurred_on(sett, eval_date, Some(include_settlement_date_flows), None)
                && !cf.trading_ex_coupon(sett)
            {
                cashflows.push((cf.date(), cf.amount(eval_date)?));
            }
        }

        let f = |spread: Spread| -> Real {
            let spreaded = BorrowedZeroSpreadedTermStructure::new(
                discount_curve,
                spread,
                compounding,
                frequency,
            )
            .with_day_counter(day_counter.clone());
            let mut total_npv = 0.0;
            for &(d, amount) in &cashflows {
                let Ok(df) = spreaded.discount(d, false) else {
                    return f64::NAN;
                };
                total_npv += amount * df;
            }
            let Ok(npv_df) = spreaded.discount(npv_d, false) else {
                return f64::NAN;
            };
            target_npv - total_npv / npv_df
        };

        let mut solver = Brent::new();
        solver.set_max_evaluations(max_iterations);
        solver.solve_with_step(f, accuracy, guess, 0.01)
    }
}

/// The time from `last_date` to the payment of `cash_flow` for stepwise
/// discounting (`getStepwiseDiscountTime`): within a coupon's accrual, the
/// rest of its period on its own reference dates.
fn stepwise_discount_time(
    cash_flow: &dyn CashFlow,
    dc: &DayCounter,
    npv_date: Date,
    last_date: Date,
) -> Time {
    let date = cash_flow.date();
    if let Some(coupon) = cash_flow.as_coupon() {
        let (ref_start, ref_end) = (
            Some(coupon.reference_period_start()),
            Some(coupon.reference_period_end()),
        );
        let start = coupon.accrual_start_date();
        if last_date == start {
            dc.year_fraction_with_ref(last_date, date, ref_start, ref_end)
        } else {
            dc.year_fraction_with_ref(start, date, ref_start, ref_end)
                - dc.year_fraction_with_ref(start, last_date, ref_start, ref_end)
        }
    } else {
        // without a previous coupon date, fake one
        let ref_start = if last_date == npv_date {
            date - rustingale_time::Period::new(1, rustingale_time::TimeUnit::Years)
        } else {
            last_date
        };
        dc.year_fraction_with_ref(last_date, date, Some(ref_start), Some(date))
    }
}

/// The yields for the normal periods and, for the mixed compoundings, for
/// the exceptional (simple) one (`stepwiseYields`).
fn stepwise_yields(y: &InterestRate) -> Result<(InterestRate, InterestRate)> {
    let with = |compounding| {
        InterestRate::new(
            y.rate(),
            y.day_counter().clone(),
            compounding,
            y.frequency(),
        )
    };
    match y.compounding() {
        Compounding::SimpleThenCompounded | Compounding::CompoundedThenSimple => {
            Ok((with(Compounding::Compounded)?, with(Compounding::Simple)?))
        }
        _ => Ok((y.clone(), y.clone())),
    }
}

/// The first period is simple under `SimpleThenCompounded`, the last one
/// under `CompoundedThenSimple` (`choose`).
fn choose<'a>(
    main: &'a InterestRate,
    exception: &'a InterestRate,
    compounding: Compounding,
    in_first_period: bool,
    date: Date,
    final_date: Date,
) -> &'a InterestRate {
    match compounding {
        Compounding::SimpleThenCompounded if in_first_period => exception,
        Compounding::CompoundedThenSimple if date == final_date => exception,
        _ => main,
    }
}

/// The NPV of a leg at a flat yield and, as asked, its first and second
/// derivatives with respect to the yield and its time-weighted NPV
/// (`CashFlowResults`).
#[derive(Debug, Default)]
struct CashFlowResults {
    npv: Real,
    first_derivative: Real,
    second_derivative: Real,
    weighted_time: Real,
}

#[expect(
    clippy::too_many_arguments,
    clippy::fn_params_excessive_bools,
    reason = "mirrors QuantLib's cashFlowResults"
)]
fn cash_flow_results(
    leg: &[Arc<dyn CashFlow>],
    yield_rate: &InterestRate,
    include_settlement_date_flows: bool,
    settlement_date: Date,
    npv_date: Date,
    eval_date: Date,
    compute_first_derivative: bool,
    compute_second_derivative: bool,
    compute_weighted_time: bool,
) -> Result<CashFlowResults> {
    let mut results = CashFlowResults::default();
    if leg.is_empty() {
        return Ok(results);
    }
    let (y_main, y_exception) = stepwise_yields(yield_rate)?;
    let final_date = leg[leg.len() - 1].date();
    let dc = yield_rate.day_counter();
    let mut discount = 1.0;
    let mut first_derivative = 0.0;
    let mut second_derivative = 0.0;
    let mut t = 0.0;
    let mut last_date = npv_date;
    let mut in_first_period = true;
    for cf in leg {
        if cf.has_occurred_on(
            settlement_date,
            eval_date,
            Some(include_settlement_date_flows),
            None,
        ) {
            continue;
        }
        let amount = if cf.trading_ex_coupon(settlement_date) {
            0.0
        } else {
            cf.amount(eval_date)?
        };
        let dt = stepwise_discount_time(cf.as_ref(), dc, npv_date, last_date);
        t += dt;
        let previous_discount = discount;
        let previous_first = first_derivative;
        let previous_second = second_derivative;
        let y = choose(
            &y_main,
            &y_exception,
            yield_rate.compounding(),
            in_first_period,
            cf.date(),
            final_date,
        );
        let this_discount = y.discount_factor(dt)?;
        discount = previous_discount * this_discount;
        if compute_first_derivative {
            // the derivative of this period's discount factor times all
            // the preceding ones
            let this_first = y.discount_factor_first_derivative(dt)?;
            first_derivative = previous_first * this_discount + previous_discount * this_first;
            results.first_derivative += amount * first_derivative;
            if compute_second_derivative {
                let this_second = y.discount_factor_second_derivative(dt)?;
                second_derivative = previous_second * this_discount
                    + 2.0 * previous_first * this_first
                    + previous_discount * this_second;
                results.second_derivative += amount * second_derivative;
            }
        }
        results.npv += amount * discount;
        if compute_weighted_time {
            results.weighted_time += t * amount * discount;
        }
        last_date = cf.date();
        in_first_period = false;
    }
    Ok(results)
}

/// The yield search's objective (`CashFlows::IrrFinder`).
struct IrrFinder<'a> {
    leg: &'a [Arc<dyn CashFlow>],
    target_npv: Real,
    day_counter: DayCounter,
    compounding: Compounding,
    frequency: Frequency,
    include_settlement_date_flows: bool,
    settlement_date: Date,
    npv_date: Date,
    eval_date: Date,
}

impl IrrFinder<'_> {
    fn yield_at(&self, y: Rate) -> Result<InterestRate> {
        InterestRate::new(
            y,
            self.day_counter.clone(),
            self.compounding,
            self.frequency,
        )
    }

    fn npv(&self, y: &InterestRate) -> Result<Real> {
        CashFlows::npv_yield(
            self.leg,
            y,
            self.include_settlement_date_flows,
            self.settlement_date,
            self.npv_date,
            self.eval_date,
        )
    }

    fn value(&self, y: Rate) -> Result<Real> {
        Ok(self.npv(&self.yield_at(y)?)? - self.target_npv)
    }

    fn derivative(&self, y: Rate) -> Result<Real> {
        let y = self.yield_at(y)?;
        Ok(cash_flow_results(
            self.leg,
            &y,
            self.include_settlement_date_flows,
            self.settlement_date,
            self.npv_date,
            self.eval_date,
            true,
            false,
            false,
        )?
        .first_derivative)
    }

    /// The cash flows must have a sign opposite to the price's somewhere.
    fn check_sign(&self) -> Result<()> {
        let sign = |x: Real| -> i32 {
            if x > 0.0 {
                1
            } else if x < 0.0 {
                -1
            } else {
                0
            }
        };
        let mut last_sign = sign(-self.target_npv);
        let mut sign_changes = 0;
        for cf in self.leg {
            if !cf.has_occurred_on(
                self.settlement_date,
                self.eval_date,
                Some(self.include_settlement_date_flows),
                None,
            ) && !cf.trading_ex_coupon(self.settlement_date)
            {
                let this_sign = sign(cf.amount(self.eval_date)?);
                if last_sign * this_sign < 0 {
                    sign_changes += 1;
                }
                if this_sign != 0 {
                    last_sign = this_sign;
                }
            }
        }
        ql_require!(
            sign_changes > 0,
            "the given cash flows cannot result in the given market price due to their sign"
        );
        Ok(())
    }
}
