//! A swaption's dates as a tree sees them
//! (`DiscretizedSwaption::prepareSwaptionWithSnappedDates`,
//! `ql/pricingengines/swaption/discretizedswaption.cpp`).

use rustingale_cashflows::{FixedRateLeg, Leg};
use rustingale_core::{Compounding, QlError, Result};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{BusinessDayConvention, Calendar, Date, Frequency, Schedule};

use super::calibration_helpers::{CouponAdjustment, SwaptionArguments};

/// A swaption with the schedule dates within a week of an exercise moved
/// onto it, and when each coupon is added around an exercise: after it when
/// the date moved back.
///
/// As in C++, the moved schedules have no calendar, so payments fall on the
/// schedule dates.
#[derive(Debug, Clone)]
pub struct SnappedSwaption {
    /// The swaption on the moved dates.
    pub args: SwaptionArguments,
    /// When each fixed coupon is added.
    pub fixed_adjustments: Vec<CouponAdjustment>,
    /// When each floating coupon is added.
    pub floating_adjustments: Vec<CouponAdjustment>,
}

impl SnappedSwaption {
    /// Every date at which a coupon starts or is paid.
    pub fn dates(&self) -> impl Iterator<Item = Date> {
        self.args
            .fixed_reset_dates
            .iter()
            .chain(&self.args.fixed_pay_dates)
            .chain(&self.args.floating_reset_dates)
            .chain(&self.args.floating_pay_dates)
            .copied()
    }
}

/// Whether `d2` is in the week up to `d1`.
fn within_previous_week(d1: Date, d2: Date) -> bool {
    d2 >= d1 - 7 && d2 <= d1
}

/// Whether `d2` is in the week from `d1`.
fn within_next_week(d1: Date, d2: Date) -> bool {
    d2 >= d1 && d2 <= d1 + 7
}

fn snap(dates: &mut [Date], adjustments: &mut [CouponAdjustment], exercise_date: Date) {
    let n = dates.len().saturating_sub(1);
    for (date, adjustment) in dates[..n].iter_mut().zip(adjustments.iter_mut()) {
        let unadjusted = *date;
        if exercise_date != unadjusted
            && (within_previous_week(exercise_date, unadjusted)
                || within_next_week(exercise_date, unadjusted))
        {
            *date = exercise_date;
            if within_previous_week(exercise_date, unadjusted) {
                *adjustment = CouponAdjustment::Post;
            }
        }
    }
}

impl SwaptionArguments {
    /// The swaption with the dates of its swap within a week of any of
    /// `exercise_dates` moved onto it.
    ///
    /// # Errors
    /// Returns an error if a leg is empty or has a flow that is not a coupon,
    /// or if the moved fixed leg cannot be built.
    pub fn snapped(&self, exercise_dates: &[Date]) -> Result<SnappedSwaption> {
        let (mut fixed_dates, mut floating_dates) = self.schedule_dates()?;
        let mut fixed_adjustments = vec![CouponAdjustment::Pre; fixed_dates.len() - 1];
        let mut floating_adjustments = vec![CouponAdjustment::Pre; floating_dates.len() - 1];
        for &exercise_date in exercise_dates {
            snap(&mut fixed_dates, &mut fixed_adjustments, exercise_date);
            snap(
                &mut floating_dates,
                &mut floating_adjustments,
                exercise_date,
            );
        }

        let coupon = |leg: &Leg, i: usize| -> Result<_> {
            let coupon = leg[i].as_coupon().ok_or_else(|| {
                QlError::InvalidArgument("the swap has a flow that is not a coupon".into())
            })?;
            Ok((coupon.rate(fixed_dates[0]), coupon.day_counter().clone()))
        };
        let (fixed_rate, fixed_day_counter) = coupon(&self.fixed_leg, 0)?;
        let (_, floating_day_counter) = coupon(&self.floating_leg, 0)?;
        let schedule = Schedule::from_dates(
            fixed_dates,
            Calendar::new(NullCalendar::new()),
            BusinessDayConvention::Unadjusted,
            None,
            None,
            None,
            None,
            Vec::new(),
        )?;
        let fixed_leg = FixedRateLeg::new(schedule)
            .with_notional(self.nominal)
            .with_coupon_rate(
                fixed_rate?,
                fixed_day_counter,
                Compounding::Simple,
                Frequency::Annual,
            )?
            .build()?;
        let mut args = Self::from_legs(
            self.swap_type,
            self.nominal,
            self.spread,
            &fixed_leg,
            &Leg::new(),
            self.exercise_date,
            self.exercise_date,
        )?;
        // the floating coupons are worth par on the tree: only their dates,
        // accrual and spread matter, and a known amount for a coupon fixed in
        // the past (kept when its dates did not move)
        for (i, period) in floating_dates.windows(2).enumerate() {
            let (start, end) = (period[0], period[1]);
            args.floating_reset_dates.push(start);
            args.floating_pay_dates.push(end);
            args.floating_accrual_times
                .push(floating_day_counter.year_fraction(start, end));
            args.floating_spreads.push(self.floating_spreads[i]);
            let unmoved =
                self.floating_reset_dates[i] == start && self.floating_pay_dates[i] == end;
            args.floating_coupons.push(if unmoved {
                self.floating_coupons[i]
            } else {
                None
            });
        }
        args.floating_leg.clone_from(&self.floating_leg);
        Ok(SnappedSwaption {
            args,
            fixed_adjustments,
            floating_adjustments,
        })
    }
}
