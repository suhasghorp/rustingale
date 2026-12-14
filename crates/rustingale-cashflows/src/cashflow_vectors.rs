//! Cash-flow vector helper utilities matching `ql/cashflows/cashflowvectors.{hpp,cpp}`.

use crate::cashflow::{CashFlow, Leg};
use crate::fixed_rate_coupon::FixedRateCoupon;
use rustingale_core::{Integer, Natural, Rate, Real, Result, Spread, ql_require};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, Schedule, TimeUnit,
};
use std::sync::Arc;

#[inline]
pub(crate) fn vec_get<T: Copy>(v: &[T], i: usize, default: T) -> T {
    if v.is_empty() {
        default
    } else if i < v.len() {
        v[i]
    } else {
        v[v.len() - 1]
    }
}

#[inline]
pub(crate) fn vec_get_opt<T: Copy>(v: &[Option<T>], i: usize) -> Option<T> {
    if v.is_empty() {
        None
    } else if i < v.len() {
        v[i]
    } else {
        v[v.len() - 1]
    }
}

/// Computes the effective fixed rate when `gearing == 0.0` in a floating/inflation leg.
pub(crate) fn effective_fixed_rate(
    spreads: &[Spread],
    caps: &[Option<Rate>],
    floors: &[Option<Rate>],
    i: usize,
) -> Rate {
    let mut result = vec_get(spreads, i, 0.0);
    if let Some(floor) = vec_get_opt(floors, i) {
        result = result.max(floor);
    }
    if let Some(cap) = vec_get_opt(caps, i) {
        result = result.min(cap);
    }
    result
}

/// Returns `true` if neither cap nor floor is present at index `i`.
#[inline]
pub(crate) fn no_option(caps: &[Option<Rate>], floors: &[Option<Rate>], i: usize) -> bool {
    vec_get_opt(caps, i).is_none() && vec_get_opt(floors, i).is_none()
}

/// Computes `(ref_start, ref_end)` for period `i` of `n` in `schedule`.
pub(crate) fn schedule_ref_dates(
    schedule: &Schedule,
    i: usize,
    n: usize,
    start: Date,
    end: Date,
) -> Result<(Date, Date)> {
    let calendar = schedule.calendar();
    let bdc = schedule.business_day_convention();
    let eom = schedule.end_of_month().unwrap_or(false);
    let mut ref_start = start;
    let mut ref_end = end;
    if i == 0
        && schedule.has_is_regular()
        && let Some(tenor) = schedule.tenor()
        && !schedule.is_regular_period(i + 1)?
    {
        let neg_tenor = Period::new(-tenor.length(), tenor.units());
        ref_start = calendar.advance_period(end, neg_tenor, bdc, eom)?;
    }
    if i == n - 1
        && schedule.has_is_regular()
        && let Some(tenor) = schedule.tenor()
        && !schedule.is_regular_period(i + 1)?
    {
        ref_end = calendar.advance_period(start, tenor, bdc, eom)?;
    }
    Ok((ref_start, ref_end))
}

/// Shared configuration and builder for floating-rate legs (`QuantLib::FloatingLeg`).
///
/// `make_base` builds the plain coupons and `make_capped_floored` those with a
/// cap or a floor; the arguments are those of the coupon constructors. This is
/// the building block for leg builders of coupon types defined elsewhere.
///
/// # Errors
///
/// Returns an error for a schedule without periods, a missing notional, lists
/// longer than the schedule, in-arrears coupons with zero payments, or a
/// coupon that cannot be built.
#[expect(
    clippy::too_many_lines,
    reason = "mirrors QuantLib FloatingLeg template"
)]
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors QuantLib C++ FloatingLeg template"
)]
pub fn build_floating_leg<FBase, FCapFloor>(
    schedule: &Schedule,
    nominals: &[Real],
    payment_day_counter: &DayCounter,
    payment_adj: BusinessDayConvention,
    fixing_days: &[Option<Natural>],
    default_fixing_days: Natural,
    gearings: &[Real],
    spreads: &[Spread],
    caps: &[Option<Rate>],
    floors: &[Option<Rate>],
    is_in_arrears: bool,
    is_zero: bool,
    payment_lag: Integer,
    payment_calendar: Option<&Calendar>,
    ex_coupon: Option<&(Period, Calendar, BusinessDayConvention, bool)>,
    mut make_base: FBase,
    mut make_capped_floored: FCapFloor,
) -> Result<Leg>
where
    FBase: FnMut(
        Date,
        Real,
        Date,
        Date,
        Natural,
        Real,
        Spread,
        Date,
        Date,
        Option<Date>,
    ) -> Result<Arc<dyn CashFlow>>,
    FCapFloor: FnMut(
        Date,
        Real,
        Date,
        Date,
        Natural,
        Real,
        Spread,
        Option<Rate>,
        Option<Rate>,
        Date,
        Date,
        Option<Date>,
    ) -> Result<Arc<dyn CashFlow>>,
{
    ql_require!(schedule.len() >= 2, "schedule has fewer than 2 dates");
    let n = schedule.len() - 1;
    ql_require!(!nominals.is_empty(), "no notional given");
    ql_require!(
        nominals.len() <= n,
        "too many nominals ({}), only {} required",
        nominals.len(),
        n
    );
    ql_require!(
        gearings.len() <= n,
        "too many gearings ({}), only {} required",
        gearings.len(),
        n
    );
    ql_require!(
        spreads.len() <= n,
        "too many spreads ({}), only {} required",
        spreads.len(),
        n
    );
    ql_require!(
        caps.len() <= n,
        "too many caps ({}), only {} required",
        caps.len(),
        n
    );
    ql_require!(
        floors.len() <= n,
        "too many floors ({}), only {} required",
        floors.len(),
        n
    );
    ql_require!(
        !is_zero || !is_in_arrears,
        "in-arrears and zero features are not compatible"
    );

    let mut leg = Vec::with_capacity(n);
    let calendar = schedule.calendar();
    let pay_cal = payment_calendar.unwrap_or(calendar);
    let last_payment_date = pay_cal.advance(
        schedule.date(n)?,
        payment_lag,
        TimeUnit::Days,
        payment_adj,
        false,
    )?;

    for i in 0..n {
        let start = schedule.date(i)?;
        let end = schedule.date(i + 1)?;
        let payment_date = if is_zero {
            last_payment_date
        } else {
            pay_cal.advance(end, payment_lag, TimeUnit::Days, payment_adj, false)?
        };
        let (ref_start, ref_end) = schedule_ref_dates(schedule, i, n, start, end)?;
        let ex_coupon_date = match ex_coupon {
            Some((period, ex_cal, ex_conv, ex_eom)) if period.length() != 0 => {
                let neg = Period::new(-period.length(), period.units());
                Some(ex_cal.advance_period(payment_date, neg, *ex_conv, *ex_eom)?)
            }
            _ => None,
        };

        let gearing = vec_get(gearings, i, 1.0);
        let nominal = vec_get(nominals, i, 1.0);
        if gearing == 0.0 {
            let eff_rate = effective_fixed_rate(spreads, caps, floors, i);
            leg.push(Arc::new(FixedRateCoupon::new(
                payment_date,
                nominal,
                eff_rate,
                payment_day_counter.clone(),
                start,
                end,
                Some(ref_start),
                Some(ref_end),
                ex_coupon_date,
            )?) as Arc<dyn CashFlow>);
        } else {
            let f_days = vec_get_opt(fixing_days, i).unwrap_or(default_fixing_days);
            let spread = vec_get(spreads, i, 0.0);
            if no_option(caps, floors, i) {
                leg.push(make_base(
                    payment_date,
                    nominal,
                    start,
                    end,
                    f_days,
                    gearing,
                    spread,
                    ref_start,
                    ref_end,
                    ex_coupon_date,
                )?);
            } else {
                leg.push(make_capped_floored(
                    payment_date,
                    nominal,
                    start,
                    end,
                    f_days,
                    gearing,
                    spread,
                    vec_get_opt(caps, i),
                    vec_get_opt(floors, i),
                    ref_start,
                    ref_end,
                    ex_coupon_date,
                )?);
            }
        }
    }
    Ok(leg)
}
