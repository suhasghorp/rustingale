//! Gaussian 1-D swaption, Jamshidian swaption, and cap/floor pricers matching
//! `ql/pricingengines/swaption/gaussian1dswaptionengine.cpp`,
//! `ql/pricingengines/swaption/gaussian1djamshidianswaptionengine.cpp`, and
//! `ql/pricingengines/capfloor/gaussian1dcapfloorengine.cpp`.

use crate::shortrate::calibration_helpers::{
    CapArguments, CapPricer, SwapType, SwaptionArguments, SwaptionPricer,
};
use crate::shortrate::gaussian1d::{Gaussian1dModel, integrate_gaussian_cubic_payoff};
use crate::shortrate::gaussian1d_rollback::{
    ExerciseProbabilityKind, Gaussian1dDiscounting, Gaussian1dIntegration, Gaussian1dRollback,
};
use rustingale_cashflows::{IborCoupon, Leg, OvernightIndexedCoupon};
use rustingale_core::{OptionType, QlError, Real, Result, Size, ql_require};
use rustingale_indexes::IborIndex;
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{Date, Schedule};
use std::sync::{Arc, PoisonError, RwLock};

/// Gaussian 1-D spline-integration European and Bermudan swaption pricer
/// (`QuantLib::Gaussian1dSwaptionEngine`).
#[derive(Clone)]
pub struct Gaussian1dSwaptionPricer<M> {
    model: Arc<RwLock<M>>,
    integration_points: Size,
    std_devs: Real,
    extrapolate_payoff: bool,
    flat_payoff_extrapolation: bool,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    ibor_index: Option<IborIndex>,
    probabilities: Option<ExerciseProbabilityKind>,
}

impl<M> std::fmt::Debug for Gaussian1dSwaptionPricer<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dSwaptionPricer")
            .field("integration_points", &self.integration_points)
            .field("std_devs", &self.std_devs)
            .field("extrapolate_payoff", &self.extrapolate_payoff)
            .field("flat_payoff_extrapolation", &self.flat_payoff_extrapolation)
            .finish_non_exhaustive()
    }
}

impl<M> Gaussian1dSwaptionPricer<M> {
    /// Creates a `Gaussian1dSwaptionPricer` with QuantLib defaults
    /// (`integration_points = 64`, `std_devs = 7.0`, `extrapolate_payoff = true`,
    /// `flat_payoff_extrapolation = false`).
    pub const fn new(model: Arc<RwLock<M>>) -> Self {
        Self {
            model,
            integration_points: 64,
            std_devs: 7.0,
            extrapolate_payoff: true,
            flat_payoff_extrapolation: false,
            discount_curve: None,
            ibor_index: None,
            probabilities: None,
        }
    }

    /// Creates a `Gaussian1dSwaptionPricer` with explicit numerical and discounting configuration.
    #[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib Gaussian1dSwaptionEngine/leg helper signatures"
)]
    pub fn with_params(
        model: Arc<RwLock<M>>,
        integration_points: Size,
        std_devs: Real,
        extrapolate_payoff: bool,
        flat_payoff_extrapolation: bool,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            model,
            integration_points,
            std_devs,
            extrapolate_payoff,
            flat_payoff_extrapolation,
            discount_curve,
            ibor_index: None,
            probabilities: None,
        }
    }

    /// Attaches an [`IborIndex`] used when projecting `SwaptionArguments` floating coupons.
    #[must_use]
    pub fn with_ibor_index(mut self, ibor_index: IborIndex) -> Self {
        self.ibor_index = Some(ibor_index);
        self
    }

    /// Also computes the probabilities of exercise.
    #[must_use]
    pub const fn with_probabilities(mut self, kind: ExerciseProbabilityKind) -> Self {
        self.probabilities = Some(kind);
        self
    }
}

struct FixedItem {
    accrual_start: Date,
    pay_date: Date,
    amount: Real,
}

struct FloatItem<'a> {
    accrual_start: Date,
    fixing_date: Date,
    pay_date: Date,
    nominal: Real,
    accrual_period: Real,
    gearing: Real,
    spread: Real,
    overnight: Option<&'a OvernightIndexedCoupon>,
}

fn extract_leg_items<'a>(
    fixed_leg: &Leg,
    floating_leg: &'a Leg,
    eval_date: Date,
) -> Result<(Vec<FixedItem>, Vec<FloatItem<'a>>)> {
    let fixed_items = fixed_leg
        .iter()
        .map(|cf| {
            let c = cf
                .as_coupon()
                .ok_or_else(|| QlError::InvalidArgument("expected fixed coupon".into()))?;
            Ok(FixedItem {
                accrual_start: c.accrual_start_date(),
                pay_date: cf.date(),
                amount: cf.amount(eval_date)?,
            })
        })
        .collect::<Result<Vec<_>>>()?;

    let mut float_items = Vec::with_capacity(floating_leg.len());
    for cf in floating_leg {
        let fc = cf
            .as_floating_coupon()
            .ok_or_else(|| QlError::InvalidArgument("expected floating coupon".into()))?;
        float_items.push(FloatItem {
            accrual_start: fc.accrual_start_date(),
            fixing_date: fc.fixing_date()?,
            pay_date: cf.date(),
            nominal: fc.nominal(),
            accrual_period: fc.accrual_period(),
            gearing: fc.gearing(),
            spread: fc.spread(),
            overnight: cf.as_any().downcast_ref::<OvernightIndexedCoupon>(),
        });
    }
    Ok((fixed_items, float_items))
}

impl<M: Gaussian1dModel + 'static> Gaussian1dSwaptionPricer<M> {
    /// Prices the European or Bermudan swaption on the legs of `args`, each
    /// floating coupon projected on its own index. Besides the value, gives
    /// the probabilities of exercising on each date left and of never doing
    /// so, if [`Self::with_probabilities`] asked for them.
    ///
    /// # Errors
    /// See [`Self::price_swaption_from_legs`].
    pub fn price_swaption(
        &self,
        args: &SwaptionArguments,
        exercise_dates: &[Date],
    ) -> Result<(Real, Vec<Real>)> {
        let first = args.floating_leg.first().map(|cf| cf.as_any());
        let ibor_index = self.ibor_index.as_ref().or_else(|| {
            first
                .and_then(|cf| cf.downcast_ref::<IborCoupon>())
                .map(|coupon| coupon.ibor_index().as_ref())
        });
        let forwarding_curve = first
            .and_then(|cf| cf.downcast_ref::<OvernightIndexedCoupon>())
            .and_then(|coupon| coupon.overnight_index().forwarding_term_structure());
        self.value_and_probabilities(
            args.swap_type,
            &args.fixed_leg,
            &args.floating_leg,
            ibor_index,
            forwarding_curve,
            exercise_dates,
        )
    }

    #[allow(
    clippy::too_many_arguments,
    reason = "matches QuantLib Gaussian1dSwaptionEngine/leg helper signatures"
)]
    fn leg_exercise_value(
        &self,
        guard: &M,
        fixed_items: &[FixedItem],
        float_items: &[FloatItem<'_>],
        ibor_index: Option<&IborIndex>,
        forwarding_curve: Option<&Arc<dyn YieldTermStructure>>,
        expiry0: Date,
        y: Real,
        opt_type: OptionType,
    ) -> Result<Real> {
        let disc = self.discount_curve.as_ref();
        let mut fl_npv = 0.0;
        for item in float_items {
            let fwd = if let Some(ois) = item.overnight {
                guard.compounded_rate(ois, expiry0, y, forwarding_curve)?
            } else if let Some(ibor) = ibor_index {
                guard.forward_rate(item.fixing_date, Some(expiry0), y, ibor)?
            } else {
                let df_p = guard.zerobond_date(item.pay_date, Some(expiry0), y, disc)?;
                fl_npv += item.nominal
                    * (guard.zerobond_date(item.accrual_start, Some(expiry0), y, disc)? - df_p)
                    + item.nominal * item.accrual_period * item.spread * df_p;
                continue;
            };
            let df_p = guard.zerobond_date(item.pay_date, Some(expiry0), y, disc)?;
            fl_npv +=
                item.nominal * item.accrual_period * (item.gearing * fwd + item.spread) * df_p;
        }
        let mut fx_npv = 0.0;
        for item in fixed_items {
            fx_npv += item.amount * guard.zerobond_date(item.pay_date, Some(expiry0), y, disc)?;
        }
        Ok(opt_type.sign() * (fl_npv - fx_npv))
    }

    /// Prices a European or Bermudan swaption directly from fixed and floating [`Leg`]s,
    /// supporting both IBOR coupons, [`OvernightIndexedCoupon`]s (including observation shifts
    /// and payment lags), and variable notionals.
    pub fn price_swaption_from_legs(
        &self,
        swap_type: SwapType,
        fixed_leg: &Leg,
        floating_leg: &Leg,
        ibor_index: Option<&IborIndex>,
        forwarding_curve: Option<&Arc<dyn YieldTermStructure>>,
        exercise_dates: &[Date],
    ) -> Result<Real> {
        self.value_and_probabilities(
            swap_type,
            fixed_leg,
            floating_leg,
            ibor_index,
            forwarding_curve,
            exercise_dates,
        )
        .map(|(value, _)| value)
    }

    fn value_and_probabilities(
        &self,
        swap_type: SwapType,
        fixed_leg: &Leg,
        floating_leg: &Leg,
        ibor_index: Option<&IborIndex>,
        forwarding_curve: Option<&Arc<dyn YieldTermStructure>>,
        exercise_dates: &[Date],
    ) -> Result<(Real, Vec<Real>)> {
        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let settlement = guard.term_structure().reference_date();
        let Some(&last_ex) = exercise_dates.last() else {
            return Ok((0.0, Vec::new()));
        };
        if last_ex <= settlement {
            return Ok((0.0, Vec::new()));
        }

        let (fixed_items, float_items) = extract_leg_items(fixed_leg, floating_leg, settlement)?;
        let option_type = match swap_type {
            SwapType::Payer => OptionType::Call,
            SwapType::Receiver => OptionType::Put,
        };
        let integration = Gaussian1dIntegration {
            points: self.integration_points,
            std_devs: self.std_devs,
            extrapolate_payoff: self.extrapolate_payoff,
            flat_payoff_extrapolation: self.flat_payoff_extrapolation,
        };
        let rollback = Gaussian1dRollback::new(&*guard, integration, option_type)?;
        let alive = &exercise_dates[exercise_dates.partition_point(|&d| d <= settlement)..];
        let discounting = Gaussian1dDiscounting {
            curve: self.discount_curve.clone(),
            spread: 0.0,
        };
        // the flows exercised into are those whose period starts later
        let first_flows: Vec<_> = alive
            .iter()
            .map(|&expiry| {
                (
                    fixed_items.partition_point(|item| item.accrual_start < expiry),
                    float_items.partition_point(|item| item.accrual_start < expiry),
                )
            })
            .collect();
        rollback.bermudan(alive, &discounting, self.probabilities, |i, expiry, y| {
            let (first_fixed, first_float) = first_flows[i];
            self.leg_exercise_value(
                &guard,
                &fixed_items[first_fixed..],
                &float_items[first_float..],
                ibor_index,
                forwarding_curve,
                expiry,
                y,
                option_type,
            )
        })
    }
}

impl<M: Gaussian1dModel + 'static> SwaptionPricer for Gaussian1dSwaptionPricer<M> {
    /// The European swaption on the legs of `args`. Forward rates come from
    /// the floating coupons' own index and forwarding curve, unless one was
    /// set with [`Gaussian1dSwaptionPricer::with_ibor_index`].
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        self.price_swaption(args, &[args.exercise_date])
            .map(|(value, _)| value)
    }
}

/// Gaussian 1-D Jamshidian decomposition European swaption pricer
/// (`QuantLib::Gaussian1dJamshidianSwaptionEngine`).
#[derive(Clone)]
pub struct Gaussian1dJamshidianSwaptionPricer<M> {
    model: Arc<RwLock<M>>,
    y_grid_points: Size,
    y_std_devs: Real,
}

impl<M> std::fmt::Debug for Gaussian1dJamshidianSwaptionPricer<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dJamshidianSwaptionPricer")
            .field("y_grid_points", &self.y_grid_points)
            .field("y_std_devs", &self.y_std_devs)
            .finish_non_exhaustive()
    }
}

impl<M> Gaussian1dJamshidianSwaptionPricer<M> {
    /// Creates a `Gaussian1dJamshidianSwaptionPricer` with QuantLib defaults.
    pub const fn new(model: Arc<RwLock<M>>) -> Self {
        Self {
            model,
            y_grid_points: 64,
            y_std_devs: 7.0,
        }
    }
}

impl<M: Gaussian1dModel + 'static> Gaussian1dJamshidianSwaptionPricer<M> {
    fn price_jamshidian_core(
        &self,
        guard: &M,
        swap_type: SwapType,
        exercise_and_value: (Date, Date),
        pay_dates: &[Date],
        amounts: &[Real],
        par_nominal: Real,
    ) -> Result<Real> {
        let (exercise_date, value_date) = exercise_and_value;
        let mut solver = Brent::new();
        solver.set_max_evaluations(10_000);
        solver.set_lower_bound(-8.0);
        solver.set_upper_bound(8.0);
        let mut inner_err: Option<QlError> = None;
        let y_star = solver.solve_with_bracket(
            |y| {
                if inner_err.is_some() {
                    return 0.0;
                }
                let mut val = par_nominal;
                for (&pd, &amt) in pay_dates.iter().zip(amounts.iter()) {
                    match (
                        guard.zerobond_date(pd, Some(exercise_date), y, None),
                        guard.zerobond_date(value_date, Some(exercise_date), y, None),
                    ) {
                        (Ok(d_pd), Ok(d_val)) => val -= amt * (d_pd / d_val),
                        (Err(e), _) | (_, Err(e)) => {
                            inner_err = Some(e);
                            return 0.0;
                        }
                    }
                }
                val
            },
            1.0e-8,
            0.0,
            -8.0,
            8.0,
        )?;
        if let Some(err) = inner_err {
            return Err(err);
        }

        let w = match swap_type {
            SwapType::Payer => OptionType::Put,
            SwapType::Receiver => OptionType::Call,
        };
        let mut value = 0.0;
        let d_val_star = guard.zerobond_date(value_date, Some(exercise_date), y_star, None)?;
        for (&pd, &amt) in pay_dates.iter().zip(amounts.iter()) {
            let strike = guard.zerobond_date(pd, Some(exercise_date), y_star, None)? / d_val_star;
            value += amt
                * guard.zerobond_option(
                    w,
                    exercise_date,
                    value_date,
                    pd,
                    strike,
                    None,
                    0.0,
                    None,
                    self.y_std_devs,
                    self.y_grid_points,
                    true,
                    false,
                )?;
        }
        Ok(value)
    }

    /// Prices the European swaption on a swap whose floating coupons accrue
    /// between consecutive dates of `float_schedule`. The cost of paying them
    /// later than their accrual ends is frozen at today's and taken off the
    /// notional, as in `Gaussian1dJamshidianSwaptionEngine::calculate`.
    ///
    /// # Errors
    /// Returns an error if no fixed coupon starts on or after the exercise
    /// date, or if the decomposition fails.
    pub fn price_swap_with_schedule(
        &self,
        swap_type: SwapType,
        nominal: Real,
        fixed_leg: &Leg,
        floating_leg: &Leg,
        float_schedule: &Schedule,
        exercise_date: Date,
    ) -> Result<Real> {
        let evaluation_date = self
            .model
            .read()
            .unwrap_or_else(PoisonError::into_inner)
            .term_structure()
            .reference_date();
        let args = SwaptionArguments::from_legs(
            swap_type,
            nominal,
            0.0,
            fixed_leg,
            floating_leg,
            exercise_date,
            evaluation_date,
        )?;
        self.price(&args, float_schedule.dates())
    }

    fn price(&self, args: &SwaptionArguments, float_dates: &[Date]) -> Result<Real> {
        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let curve = guard.term_structure();
        let start = args
            .fixed_reset_dates
            .partition_point(|&d| d < args.exercise_date);
        ql_require!(
            start < args.fixed_reset_dates.len(),
            "no fixed coupons remain after exercise date"
        );
        let value_date = args.fixed_reset_dates[start];

        let mut pay_dates = args.fixed_pay_dates[start..].to_vec();
        let mut amounts = args.fixed_coupons[start..].to_vec();
        amounts.push(args.nominal);
        pay_dates.push(
            *float_dates
                .last()
                .ok_or_else(|| QlError::InvalidArgument("empty floating schedule".into()))?,
        );

        let mut par_nominal = args.nominal;
        let value_discount = curve.discount(value_date, false)?;
        for (period, &pay_date) in float_dates.windows(2).zip(&args.floating_pay_dates) {
            let (accrual_start, accrual_end) = (period[0], period[1]);
            if accrual_start >= value_date && pay_date > accrual_end {
                let start_discount = curve.discount(accrual_start, false)?;
                let end_discount = curve.discount(accrual_end, false)?;
                let pay_discount = curve.discount(pay_date, false)?;
                par_nominal -= args.nominal
                    * (start_discount - end_discount)
                    * (1.0 - pay_discount / end_discount)
                    / value_discount;
            }
        }

        self.price_jamshidian_core(
            &guard,
            args.swap_type,
            (args.exercise_date, value_date),
            &pay_dates,
            &amounts,
            par_nominal,
        )
    }
}

impl<M: Gaussian1dModel + 'static> SwaptionPricer for Gaussian1dJamshidianSwaptionPricer<M> {
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        ql_require!(
            args.spread == 0.0,
            "non zero spread ({}) not allowed in Gaussian1dJamshidianSwaptionPricer",
            args.spread
        );
        let (_, float_dates) = args.schedule_dates()?;
        self.price(args, &float_dates)
    }
}

/// Gaussian 1-D spline-integration cap/floor pricer (`QuantLib::Gaussian1dCapFloorEngine`).
#[derive(Clone)]
pub struct Gaussian1dCapFloorPricer<M> {
    model: Arc<RwLock<M>>,
    integration_points: Size,
    std_devs: Real,
    extrapolate_payoff: bool,
    flat_payoff_extrapolation: bool,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    ibor_index: Option<IborIndex>,
}

impl<M> std::fmt::Debug for Gaussian1dCapFloorPricer<M> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Gaussian1dCapFloorPricer")
            .field("integration_points", &self.integration_points)
            .field("std_devs", &self.std_devs)
            .finish_non_exhaustive()
    }
}

impl<M> Gaussian1dCapFloorPricer<M> {
    /// Creates a `Gaussian1dCapFloorPricer` with QuantLib defaults (`64` points, `7.0` std devs).
    pub const fn new(model: Arc<RwLock<M>>) -> Self {
        Self {
            model,
            integration_points: 64,
            std_devs: 7.0,
            extrapolate_payoff: true,
            flat_payoff_extrapolation: false,
            discount_curve: None,
            ibor_index: None,
        }
    }

    /// Creates a `Gaussian1dCapFloorPricer` with explicit numerical settings.
    pub fn with_params(
        model: Arc<RwLock<M>>,
        integration_points: Size,
        std_devs: Real,
        extrapolate_payoff: bool,
        flat_payoff_extrapolation: bool,
        discount_curve: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            model,
            integration_points,
            std_devs,
            extrapolate_payoff,
            flat_payoff_extrapolation,
            discount_curve,
            ibor_index: None,
        }
    }

    /// Attaches an [`IborIndex`] for forward-rate projection.
    #[must_use]
    pub fn with_ibor_index(mut self, ibor_index: IborIndex) -> Self {
        self.ibor_index = Some(ibor_index);
        self
    }
}

impl<M: Gaussian1dModel + 'static> CapPricer for Gaussian1dCapFloorPricer<M> {
    fn price(&self, option_type: OptionType, args: &CapArguments) -> Result<Real> {
        let guard = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let ts = guard.term_structure();
        let settlement = ts.reference_date();
        let disc = self.discount_curve.as_ref();
        let num0 = guard.numeraire(0.0, 0.0, disc)?;
        let z = guard.y_grid_standard(self.std_devs, self.integration_points)?;
        let sign = option_type.sign();

        let mut total = 0.0;
        let n_caplets = args.start_dates.len();
        let mut p = vec![0.0; z.len()];

        for i in 0..n_caplets {
            let payment_date = args.end_dates[i];
            if payment_date <= settlement {
                continue;
            }
            let fixing_date = args.fixing_dates[i];
            let nominal = args.nominals[i];
            let acc = args.accrual_times[i];
            let strike = args.cap_rates[i];

            if fixing_date <= settlement {
                let df_pay = disc.unwrap_or(ts).discount(payment_date, true)?;
                total += (sign * (args.forwards[i] - strike)).max(0.0) * nominal * acc * df_pay;
                continue;
            }

            let fixing_time = ts.time_from_reference(fixing_date);
            let value_date = args.start_dates[i];
            let index = self.ibor_index.as_ref().or(args.indexes[i].as_deref());
            for (j, &zj) in z.as_slice().iter().enumerate() {
                let floating_npv = if let Some(ibor) = index {
                    acc * guard.forward_rate(fixing_date, Some(fixing_date), zj, ibor)?
                        * guard.zerobond_date(payment_date, Some(fixing_date), zj, disc)?
                } else {
                    guard.zerobond_date(value_date, Some(fixing_date), zj, disc)?
                        - guard.zerobond_date(payment_date, Some(fixing_date), zj, disc)?
                };
                let fixed_npv = strike
                    * acc
                    * guard.zerobond_date(payment_date, Some(fixing_date), zj, disc)?;
                let num = guard.numeraire(fixing_time, zj, disc)?;
                p[j] = (sign * (floating_npv - fixed_npv)).max(0.0) / num;
            }

            let price = integrate_gaussian_cubic_payoff(
                z.as_slice(),
                &p,
                self.extrapolate_payoff,
                self.flat_payoff_extrapolation,
                option_type,
            )?;
            total += price * num0 * nominal;
        }
        Ok(total)
    }
}
