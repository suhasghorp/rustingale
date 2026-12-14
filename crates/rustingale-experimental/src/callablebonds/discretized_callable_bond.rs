//! A callable bond on a lattice
//! (`ql/experimental/callablebonds/discretizedcallablefixedratebond.{hpp,cpp}`).

use rustingale_core::{Compounding, Real, Result, Size, Spread, Time, close_enough};
use rustingale_instruments::CallabilityType;
use rustingale_math::Array;
use rustingale_methods::lattices::{AssetState, DiscretizedAsset};
use rustingale_models::CouponAdjustment;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, Frequency, TimeGrid};

use super::callable_bond::CallableBondArguments;

struct Coupon {
    time: Time,
    amount: Real,
    /// Whether the coupon is added before (`Pre`) or after the calls and
    /// puts of the same time, going backwards.
    adjustment: CouponAdjustment,
}

struct Exercise {
    time: Time,
    /// The price for the whole face.
    price: Real,
    callability_type: CallabilityType,
}

/// The bond's payments and exercises as times on a curve.
pub(super) struct DiscretizedCallableBond {
    state: AssetState,
    grid: Option<TimeGrid>,
    redemption: Real,
    redemption_time: Time,
    coupons: Vec<Coupon>,
    exercises: Vec<Exercise>,
}

/// Whether `t2` is within the week from `t1`.
fn within_next_week(t1: Time, t2: Time) -> bool {
    t1 <= t2 && t2 <= t1 + 1.0 / 52.0
}

impl DiscretizedCallableBond {
    /// The bond in `args` timed on `curve`, with the exercises up to a week
    /// before a coupon moved onto it: their prices take the missing
    /// discounting, at `spread` over the curve. The grid comes later, from
    /// [`Self::set_grid`].
    ///
    /// # Errors
    /// Returns an error if the curve fails.
    pub(super) fn new(
        args: &CallableBondArguments,
        curve: &dyn YieldTermStructure,
        spread: Spread,
    ) -> Result<Self> {
        let day_counter = curve.day_counter();
        let time = |date: Date| curve.time_from_reference(date);
        let discount = |date: Date| -> Result<Real> {
            let zero = curve
                .zero_rate(
                    date,
                    day_counter,
                    Compounding::Continuous,
                    Frequency::NoFrequency,
                    false,
                )?
                .rate();
            Ok((-(zero + spread) * time(date)).exp())
        };

        let mut coupons: Vec<Coupon> = args
            .coupon_dates
            .iter()
            .zip(&args.coupon_amounts)
            .map(|(&date, &amount)| Coupon {
                time: time(date),
                amount,
                adjustment: CouponAdjustment::Post,
            })
            .collect();
        let mut exercises = Vec::with_capacity(args.callability.len());
        for call in &args.callability {
            let mut exercise = Exercise {
                time: time(call.date),
                price: call.price,
                callability_type: call.callability_type,
            };
            let snapped = coupons
                .iter_mut()
                .zip(&args.coupon_dates)
                .find(|(c, date)| within_next_week(exercise.time, c.time) && call.date < **date);
            if let Some((coupon, &coupon_date)) = snapped {
                exercise.time = coupon.time;
                // the coupon is paid after the exercise it now shares a
                // time with: going backwards, it must be added first
                coupon.adjustment = CouponAdjustment::Pre;
                exercise.price *= discount(call.date)? / discount(coupon_date)?;
            }
            exercise.price *= args.face_amount / 100.0;
            exercises.push(exercise);
        }
        // an exercise on a coupon date does not include the coupon, which
        // another one snapped to that date may have brought forward
        for (exercise, call) in exercises.iter_mut().zip(&args.callability) {
            for (coupon, &date) in coupons.iter().zip(&args.coupon_dates) {
                if coupon.adjustment == CouponAdjustment::Pre && call.date == date {
                    exercise.price += coupon.amount;
                }
            }
        }
        Ok(Self {
            state: AssetState::default(),
            grid: None,
            redemption: args.redemption,
            redemption_time: time(args.redemption_date),
            coupons,
            exercises,
        })
    }

    /// The time of the redemption.
    pub(super) const fn redemption_time(&self) -> Time {
        self.redemption_time
    }

    /// Sets the grid of the lattice the bond is about to be rolled on.
    pub(super) fn set_grid(&mut self, grid: TimeGrid) {
        self.grid = Some(grid);
    }

    fn is_on_time(&self, t: Time) -> Result<bool> {
        if t < 0.0 {
            return Ok(false);
        }
        let grid = self.grid.as_ref().ok_or_else(|| {
            rustingale_core::QlError::InvalidOperation("time grid not set".into())
        })?;
        Ok(close_enough(grid[grid.index(t)?], self.state.time))
    }

    fn add_coupons(&mut self, adjustment: CouponAdjustment) -> Result<()> {
        let mut total = 0.0;
        for coupon in &self.coupons {
            if coupon.adjustment == adjustment && self.is_on_time(coupon.time)? {
                total += coupon.amount;
            }
        }
        for value in &mut self.state.values {
            *value += total;
        }
        Ok(())
    }
}

impl DiscretizedAsset for DiscretizedCallableBond {
    fn state(&self) -> &AssetState {
        &self.state
    }

    fn state_mut(&mut self) -> &mut AssetState {
        &mut self.state
    }

    fn reset(&mut self, size: Size) -> Result<()> {
        self.state.values = Array::from_elem(size, self.redemption);
        self.adjust_values()
    }

    fn mandatory_times(&self) -> Vec<Time> {
        std::iter::once(self.redemption_time)
            .chain(self.coupons.iter().map(|c| c.time))
            .chain(self.exercises.iter().map(|e| e.time))
            .filter(|&t| t >= 0.0)
            .collect()
    }

    fn pre_adjust_values_impl(&mut self) -> Result<()> {
        self.add_coupons(CouponAdjustment::Pre)
    }

    fn post_adjust_values_impl(&mut self) -> Result<()> {
        for i in 0..self.exercises.len() {
            let Exercise {
                time,
                price,
                callability_type,
            } = self.exercises[i];
            if self.is_on_time(time)? {
                for value in &mut self.state.values {
                    *value = match callability_type {
                        CallabilityType::Call => value.min(price),
                        CallabilityType::Put => value.max(price),
                    };
                }
            }
        }
        self.add_coupons(CouponAdjustment::Post)
    }
}
