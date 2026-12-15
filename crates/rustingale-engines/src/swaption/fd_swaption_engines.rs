//! Finite-difference swaption engines on affine short-rate models
//! (`ql/pricingengines/swaption/fd{hullwhite,g2}swaptionengine.{hpp,cpp}`,
//! `ql/methods/finitedifferences/utilities/fdmaffinemodel{swapinnervalue,termstructure}`).

use std::sync::Arc;

use rustingale_cashflows::{FloatingRateCoupon, IborCoupon};
use rustingale_core::{DiscountFactor, QlError, Real, Result, Size, Time, ql_require};
use rustingale_instruments::{
    Instrument, PricingEngine, SwapType, Swaption, SwaptionResults, SwaptionUnderlying,
};
use rustingale_math::Array;
use rustingale_math::interpolations::Extrapolator;
use rustingale_methods::finitedifferences::{
    Fdm1DimSolver, Fdm2DimSolver, FdmBoundaryConditionSet, FdmInnerValueCalculator,
    FdmLinearOpIterator, FdmMesher, FdmMesherComposite, FdmSchemeDesc, FdmSolverDesc,
    fdm_simple_process_1d_mesher,
};
use rustingale_models::finitedifferences::{FdmG2Op, FdmHullWhiteOp, vanilla_step_conditions};
use rustingale_models::processes::OrnsteinUhlenbeckProcess;
use rustingale_models::{
    AffineModel, G2, HullWhite, OneFactorModel, OneFactorShortRateDynamics,
    TermStructureConsistentModel,
};
use rustingale_termstructures::{TermStructure, YieldTermStructure};
use rustingale_time::{Calendar, Date, DayCounter};

/// The yield curve an affine model implies from a state on a later
/// reference date (`QuantLib::FdmAffineModelTermStructure`).
struct FdmAffineModelTermStructure {
    state: Array,
    calendar: Calendar,
    day_counter: DayCounter,
    reference_date: Date,
    offset: Time,
    model: Arc<dyn AffineModel>,
}

impl FdmAffineModelTermStructure {
    fn new(
        state: Array,
        curve: &dyn YieldTermStructure,
        reference_date: Date,
        model: Arc<dyn AffineModel>,
    ) -> Self {
        let day_counter = curve.day_counter().clone();
        Self {
            state,
            calendar: curve.calendar().clone(),
            offset: day_counter.year_fraction(curve.reference_date(), reference_date),
            day_counter,
            reference_date,
            model,
        }
    }
}

impl Extrapolator for FdmAffineModelTermStructure {
    fn enable_extrapolation(&mut self) {}

    fn disable_extrapolation(&mut self) {}

    /// The model's curve has no end.
    fn allows_extrapolation(&self) -> bool {
        true
    }
}

impl TermStructure for FdmAffineModelTermStructure {
    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn max_date(&self) -> Date {
        Date::max_date()
    }

    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl YieldTermStructure for FdmAffineModelTermStructure {
    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        self.model
            .discount_bond(self.offset, t + self.offset, &self.state)
    }
}

/// How a grid point maps to the model's state.
#[derive(Clone)]
enum StateMap {
    /// The short rate at the Ornstein-Uhlenbeck factor (Hull-White).
    ShortRate {
        discount: Arc<dyn OneFactorShortRateDynamics>,
        forward: Arc<dyn OneFactorShortRateDynamics>,
    },
    /// The two factors themselves (G2++).
    Factors,
}

/// A model and its curve.
#[derive(Clone)]
struct CurveModel {
    model: Arc<dyn AffineModel>,
    curve: Arc<dyn YieldTermStructure>,
}

/// Precomputed fixed-leg coupon for one exercise date.
#[derive(Clone, Copy)]
struct PreparedFixedCoupon {
    payment_time: Time,
    amount: Real,
}

/// Precomputed floating-leg coupon state for one exercise date.
#[derive(Clone, Copy)]
enum FloatingCouponKind {
    FixedAmount(Real),
    Forecast {
        value_time: Time,
        end_time: Time,
        spanning_time: Time,
        nominal_accrual: Real,
        gearing: Real,
        spread: Real,
    },
}

/// Precomputed floating-leg coupon for one exercise date.
#[derive(Clone, Copy)]
struct PreparedFloatingCoupon {
    payment_time: Time,
    kind: FloatingCouponKind,
}

/// Precomputed vanilla swap cash-flow geometry for one exercise date.
struct PreparedVanillaExercise {
    time: Time,
    offset: Time,
    fixed: Vec<PreparedFixedCoupon>,
    floating: Vec<PreparedFloatingCoupon>,
}

/// The exercise value of the underlying swap at a grid point
/// (`QuantLib::FdmAffineModelSwapInnerValue`): the swap's coupons
/// starting on or after the exercise date, forecast and discounted on the
/// curves the models imply from the point's state.
struct FdmAffineModelSwapInnerValue {
    discount: CurveModel,
    forward: CurveModel,
    states: StateMap,
    swap: SwaptionUnderlying,
    exercise_dates: Vec<(Time, Date)>,
    prepared_vanilla: Option<(SwapType, Vec<PreparedVanillaExercise>)>,
    mesher: Arc<dyn FdmMesher>,
    evaluation_date: Date,
}

fn prepare_vanilla_exercises(
    swap: &SwaptionUnderlying,
    exercise_dates: &[(Time, Date)],
    discount_curve: &dyn YieldTermStructure,
    forward_curve: &dyn YieldTermStructure,
    evaluation_date: Date,
) -> Result<Option<(SwapType, Vec<PreparedVanillaExercise>)>> {
    let SwaptionUnderlying::Vanilla(vanilla) = swap else {
        return Ok(None);
    };
    let base = vanilla.fixed_vs_floating();
    let disc_dc = discount_curve.day_counter();
    let disc_ref = discount_curve.reference_date();
    let fwd_dc = forward_curve.day_counter();
    let fwd_ref = forward_curve.reference_date();
    if disc_dc != fwd_dc || disc_ref != fwd_ref {
        return Ok(None);
    }

    let mut exercises = Vec::with_capacity(exercise_dates.len());
    for &(time, exercise_date) in exercise_dates {
        let offset = disc_dc.year_fraction(disc_ref, exercise_date);

        let mut fixed = Vec::new();
        for cf in base.fixed_leg() {
            let Some(coupon) = cf.as_coupon() else {
                return Ok(None);
            };
            if coupon.accrual_start_date() >= exercise_date {
                fixed.push(PreparedFixedCoupon {
                    payment_time: disc_dc.year_fraction(exercise_date, cf.date()) + offset,
                    amount: cf.amount(evaluation_date)?,
                });
            }
        }

        let mut floating = Vec::new();
        for cf in base.floating_leg() {
            let Some(coupon) = cf.as_coupon() else {
                return Ok(None);
            };
            if coupon.accrual_start_date() < exercise_date {
                continue;
            }
            let Some(ic) = cf.as_any().downcast_ref::<IborCoupon>() else {
                return Ok(None);
            };
            if ic.is_in_arrears() || ic.pricer().is_some() {
                return Ok(None);
            }
            let payment_time = disc_dc.year_fraction(exercise_date, cf.date()) + offset;
            let kind = if ic.has_fixed(evaluation_date, false) {
                FloatingCouponKind::FixedAmount(cf.amount(evaluation_date)?)
            } else {
                let value_time =
                    fwd_dc.year_fraction(exercise_date, ic.fixing_value_date()?) + offset;
                let end_time = fwd_dc.year_fraction(exercise_date, ic.fixing_end_date()?) + offset;
                let spanning_time = ic.spanning_time()?;
                ql_require!(
                    spanning_time.is_finite() && spanning_time > 0.0,
                    "non-positive or non-finite spanning time ({spanning_time}) in swap forecast"
                );
                FloatingCouponKind::Forecast {
                    value_time,
                    end_time,
                    spanning_time,
                    nominal_accrual: coupon.nominal() * coupon.accrual_period(),
                    gearing: ic.gearing(),
                    spread: ic.spread(),
                }
            };
            floating.push(PreparedFloatingCoupon { payment_time, kind });
        }

        exercises.push(PreparedVanillaExercise {
            time,
            offset,
            fixed,
            floating,
        });
    }

    Ok(Some((base.swap_type(), exercises)))
}

impl FdmAffineModelSwapInnerValue {
    fn new(
        discount: CurveModel,
        forward: CurveModel,
        states: StateMap,
        swap: SwaptionUnderlying,
        exercise_dates: Vec<(Time, Date)>,
        mesher: Arc<dyn FdmMesher>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let prepared_vanilla = prepare_vanilla_exercises(
            &swap,
            &exercise_dates,
            discount.curve.as_ref(),
            forward.curve.as_ref(),
            evaluation_date,
        )?;
        Ok(Self {
            discount,
            forward,
            states,
            swap,
            exercise_dates,
            prepared_vanilla,
            mesher,
            evaluation_date,
        })
    }

    fn state(&self, forward: bool, t: Time, iter: &FdmLinearOpIterator) -> Array {
        let x = self.mesher.location(iter, 0);
        match &self.states {
            StateMap::ShortRate {
                discount,
                forward: fwd,
            } => {
                let dynamics = if forward { fwd } else { discount };
                Array::from_vec(vec![dynamics.short_rate(t, x)])
            }
            StateMap::Factors => Array::from_vec(vec![x, self.mesher.location(iter, 1)]),
        }
    }
    fn prepared_inner_value(
        &self,
        swap_type: SwapType,
        exercises: &[PreparedVanillaExercise],
        iter: &FdmLinearOpIterator,
        t: Time,
    ) -> Result<Real> {
        let ex = exercises
            .iter()
            .find(|e| (e.time - t).abs() <= 1e-10)
            .ok_or_else(|| QlError::InvalidArgument(format!("no exercise date at time {t}")))?;
        let disc_state = self.state(false, t, iter);
        let fwd_state_buf;
        let fwd_state = match &self.states {
            StateMap::Factors => &disc_state,
            StateMap::ShortRate { .. } => {
                fwd_state_buf = self.state(true, t, iter);
                &fwd_state_buf
            }
        };
        let mut fixed_npv = 0.0;
        for c in &ex.fixed {
            fixed_npv += c.amount
                * self
                    .discount
                    .model
                    .discount_bond(ex.offset, c.payment_time, &disc_state)?;
        }
        let mut float_npv = 0.0;
        for c in &ex.floating {
            let amount = match c.kind {
                FloatingCouponKind::FixedAmount(a) => a,
                FloatingCouponKind::Forecast {
                    value_time,
                    end_time,
                    spanning_time,
                    nominal_accrual,
                    gearing,
                    spread,
                } => {
                    let p_val = self
                        .forward
                        .model
                        .discount_bond(ex.offset, value_time, fwd_state)?;
                    let p_end = self
                        .forward
                        .model
                        .discount_bond(ex.offset, end_time, fwd_state)?;
                    ql_require!(
                        p_end.is_finite() && p_end > 0.0,
                        "non-positive or non-finite end discount factor ({p_end}) in swap forecast"
                    );
                    let rate = (p_val / p_end - 1.0) / spanning_time;
                    nominal_accrual * (gearing * rate + spread)
                }
            };
            float_npv += amount
                * self
                    .discount
                    .model
                    .discount_bond(ex.offset, c.payment_time, &disc_state)?;
        }
        let mut npv = float_npv - fixed_npv;
        if swap_type == SwapType::Receiver {
            npv = -npv;
        }
        Ok(npv.max(0.0))
    }
}

impl FdmInnerValueCalculator for FdmAffineModelSwapInnerValue {
    fn inner_value(&self, iter: &FdmLinearOpIterator, t: Time) -> Result<Real> {
        if let Some((swap_type, exercises)) = &self.prepared_vanilla {
            return self.prepared_inner_value(*swap_type, exercises, iter, t);
        }

        let exercise_date = self
            .exercise_dates
            .iter()
            .find(|(time, _)| (time - t).abs() <= 1e-10)
            .map(|&(_, date)| date)
            .ok_or_else(|| QlError::InvalidArgument(format!("no exercise date at time {t}")))?;
        let curve = |cm: &CurveModel, forward: bool| -> Arc<dyn YieldTermStructure> {
            Arc::new(FdmAffineModelTermStructure::new(
                self.state(forward, t, iter),
                cm.curve.as_ref(),
                exercise_date,
                Arc::clone(&cm.model),
            ))
        };
        let discount = curve(&self.discount, false);
        let forward = curve(&self.forward, true);
        let (fixed_leg, floating_leg, swap_type) = match &self.swap {
            SwaptionUnderlying::Vanilla(swap) => {
                let swap = swap.with_forwarding(forward)?;
                let base = swap.fixed_vs_floating();
                (
                    base.fixed_leg().clone(),
                    base.floating_leg().clone(),
                    base.swap_type(),
                )
            }
            SwaptionUnderlying::OvernightIndexed(swap) => {
                let swap = swap.with_forwarding(forward)?;
                let base = swap.fixed_vs_floating();
                (
                    base.fixed_leg().clone(),
                    base.floating_leg().clone(),
                    base.swap_type(),
                )
            }
            _ => return Err(not_rebuildable()),
        };
        let leg_npv = |leg: &rustingale_cashflows::Leg| -> Result<Real> {
            leg.iter().try_fold(0.0, |npv, cf| {
                let coupon = cf
                    .as_coupon()
                    .ok_or_else(|| QlError::InvalidArgument("swap flow is not a coupon".into()))?;
                Ok(if coupon.accrual_start_date() >= exercise_date {
                    npv + cf.amount(self.evaluation_date)? * discount.discount(cf.date(), false)?
                } else {
                    npv
                })
            })
        };
        let mut npv = leg_npv(&floating_leg)? - leg_npv(&fixed_leg)?;
        if swap_type == SwapType::Receiver {
            npv = -npv;
        }
        Ok(npv.max(0.0))
    }
}

fn not_rebuildable() -> QlError {
    QlError::InvalidArgument(
        "the FD swaption engines need a vanilla or overnight-indexed underlying swap".into(),
    )
}

/// The forwarding curve of the underlying's index, which must share the
/// discount curve's day counter and reference date.
fn forwarding_curve(
    swap: &SwaptionUnderlying,
    discount: &dyn YieldTermStructure,
) -> Result<Arc<dyn YieldTermStructure>> {
    let forwarding = match swap {
        SwaptionUnderlying::Vanilla(swap) => swap.ibor_index().forwarding_term_structure(),
        SwaptionUnderlying::OvernightIndexed(swap) => {
            swap.terms().overnight_index.forwarding_term_structure()
        }
        _ => return Err(not_rebuildable()),
    }
    .cloned()
    .ok_or_else(|| QlError::InvalidArgument("no forwarding curve for the swap's index".into()))?;
    ql_require!(
        forwarding.day_counter() == discount.day_counter(),
        "day counter of forward and discount curve must match"
    );
    ql_require!(
        forwarding.reference_date() == discount.reference_date(),
        "reference date of forward and discount curve must match"
    );
    Ok(forwarding)
}

/// The grid and solver settings shared by the FD swaption engines.
#[derive(Debug, Clone, Copy)]
struct FdSettings {
    t_grid: Size,
    x_grid: Size,
    y_grid: Size,
    damping_steps: Size,
    inv_eps: Real,
    scheme: FdmSchemeDesc,
}

/// What both engines set up before solving: the solver description and
/// whether the swaption has expired.
fn solver_desc(
    swaption: &Swaption,
    curve: &Arc<dyn YieldTermStructure>,
    processes: &[OrnsteinUhlenbeckProcess],
    settings: &FdSettings,
    calculator: impl FnOnce(
        Arc<dyn FdmMesher>,
        Vec<(Time, Date)>,
    ) -> Result<FdmAffineModelSwapInnerValue>,
) -> Result<FdmSolverDesc> {
    let dc = curve.day_counter();
    let reference_date = curve.reference_date();
    let exercise = swaption.exercise();
    let maturity = dc.year_fraction(reference_date, exercise.last_date()?);
    let grids = [settings.x_grid, settings.y_grid];
    let meshers = processes
        .iter()
        .zip(grids)
        .map(|(process, size)| -> Result<Arc<dyn rustingale_methods::finitedifferences::Fdm1dMesher>> {
            Ok(Arc::new(fdm_simple_process_1d_mesher(
                size,
                process,
                maturity,
                1,
                settings.inv_eps,
                None,
            )?))
        })
        .collect::<Result<Vec<_>>>()?;
    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::new(meshers)?);
    let exercise_dates = exercise
        .dates()
        .iter()
        .map(|&d| {
            let t = dc.year_fraction(reference_date, d);
            ql_require!(t >= 0.0, "exercise dates must not contain past date");
            Ok((t, d))
        })
        .collect::<Result<Vec<_>>>()?;
    let calculator: Arc<dyn FdmInnerValueCalculator> =
        Arc::new(calculator(Arc::clone(&mesher), exercise_dates)?);
    let conditions =
        vanilla_step_conditions(&[], exercise, &mesher, &calculator, reference_date, dc)?;
    Ok(FdmSolverDesc {
        mesher,
        bc_set: FdmBoundaryConditionSet::default(),
        condition: Arc::new(conditions),
        calculator,
        maturity,
        time_steps: settings.t_grid,
        damping_steps: settings.damping_steps,
    })
}

macro_rules! fd_settings {
    () => {
        /// The number of time steps.
        #[must_use]
        pub const fn with_t_grid(mut self, t_grid: Size) -> Self {
            self.settings.t_grid = t_grid;
            self
        }

        /// The number of damping steps (0).
        #[must_use]
        pub const fn with_damping_steps(mut self, damping_steps: Size) -> Self {
            self.settings.damping_steps = damping_steps;
            self
        }

        /// The probability cut off at each end of the factor grids (1e-5).
        #[must_use]
        pub const fn with_inv_eps(mut self, inv_eps: Real) -> Self {
            self.settings.inv_eps = inv_eps;
            self
        }

        /// The finite-difference scheme.
        #[must_use]
        pub const fn with_scheme(mut self, scheme: FdmSchemeDesc) -> Self {
            self.settings.scheme = scheme;
            self
        }
    };
}

/// Prices European and Bermudan swaptions on a vanilla or
/// overnight-indexed swap by solving the Hull-White PDE
/// (`QuantLib::FdHullWhiteSwaptionEngine`). Defaults: 100 time steps, 100
/// grid points, no damping, Douglas scheme.
#[derive(Clone)]
pub struct FdHullWhiteSwaptionEngine {
    model: Arc<HullWhite>,
    settings: FdSettings,
    evaluation_date: Date,
}

impl std::fmt::Debug for FdHullWhiteSwaptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdHullWhiteSwaptionEngine")
            .field("settings", &self.settings)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl FdHullWhiteSwaptionEngine {
    /// An engine on `model` with C++'s default grids.
    pub fn new(model: Arc<HullWhite>, evaluation_date: Date) -> Self {
        Self {
            model,
            settings: FdSettings {
                t_grid: 100,
                x_grid: 100,
                y_grid: 0,
                damping_steps: 0,
                inv_eps: 1e-5,
                scheme: FdmSchemeDesc::douglas(),
            },
            evaluation_date,
        }
    }

    /// The number of short-rate grid points.
    #[must_use]
    pub const fn with_x_grid(mut self, x_grid: Size) -> Self {
        self.settings.x_grid = x_grid;
        self
    }

    fd_settings!();
}

impl PricingEngine<Swaption> for FdHullWhiteSwaptionEngine {
    type Results = SwaptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<SwaptionResults> {
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(SwaptionResults::default());
        }
        let model = &self.model;
        let curve = Arc::clone(model.term_structure());
        let swap = swaption.underlying_swap();
        let fwd_model =
            Arc::new(model.with_term_structure(forwarding_curve(swap, curve.as_ref())?)?);
        let process = OrnsteinUhlenbeckProcess::with_defaults(model.a(), model.sigma())?;
        let desc = solver_desc(
            swaption,
            &curve,
            &[process],
            &self.settings,
            |mesher, exercise_dates| {
                FdmAffineModelSwapInnerValue::new(
                    CurveModel {
                        model: Arc::clone(model) as Arc<dyn AffineModel>,
                        curve: Arc::clone(&curve),
                    },
                    CurveModel {
                        curve: Arc::clone(fwd_model.term_structure()),
                        model: Arc::clone(&fwd_model) as Arc<dyn AffineModel>,
                    },
                    StateMap::ShortRate {
                        discount: model.dynamics()?,
                        forward: fwd_model.dynamics()?,
                    },
                    swap.clone(),
                    exercise_dates,
                    mesher,
                    self.evaluation_date,
                )
            },
        )?;
        let op = FdmHullWhiteOp::new(&desc.mesher, model, 0)?;
        let solver = Fdm1DimSolver::new(&desc, self.settings.scheme, Box::new(op))?;
        Ok(SwaptionResults {
            value: solver.interpolate_at(0.0)?,
            ..SwaptionResults::default()
        })
    }
}

/// Prices European and Bermudan swaptions on a vanilla or
/// overnight-indexed swap by solving the G2++ PDE
/// (`QuantLib::FdG2SwaptionEngine`). Defaults: 100 time steps, 50 × 50
/// grid points, no damping, Hundsdorfer scheme.
#[derive(Clone)]
pub struct FdG2SwaptionEngine {
    model: Arc<G2>,
    settings: FdSettings,
    evaluation_date: Date,
}

impl std::fmt::Debug for FdG2SwaptionEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdG2SwaptionEngine")
            .field("settings", &self.settings)
            .field("evaluation_date", &self.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl FdG2SwaptionEngine {
    /// An engine on `model` with C++'s default grids.
    pub fn new(model: Arc<G2>, evaluation_date: Date) -> Self {
        Self {
            model,
            settings: FdSettings {
                t_grid: 100,
                x_grid: 50,
                y_grid: 50,
                damping_steps: 0,
                inv_eps: 1e-5,
                scheme: FdmSchemeDesc::hundsdorfer(),
            },
            evaluation_date,
        }
    }

    /// The number of grid points for each factor.
    #[must_use]
    pub const fn with_grids(mut self, x_grid: Size, y_grid: Size) -> Self {
        self.settings.x_grid = x_grid;
        self.settings.y_grid = y_grid;
        self
    }

    fd_settings!();
}

impl PricingEngine<Swaption> for FdG2SwaptionEngine {
    type Results = SwaptionResults;

    fn calculate(&self, swaption: &Swaption) -> Result<SwaptionResults> {
        if swaption.is_expired(self.evaluation_date)? {
            return Ok(SwaptionResults::default());
        }
        let model = &self.model;
        let curve = Arc::clone(model.term_structure());
        let swap = swaption.underlying_swap();
        let fwd_model = Arc::new(G2::new(
            forwarding_curve(swap, curve.as_ref())?,
            model.a(),
            model.sigma(),
            model.b(),
            model.eta(),
            model.rho(),
        )?);
        let processes = [
            OrnsteinUhlenbeckProcess::with_defaults(model.a(), model.sigma())?,
            OrnsteinUhlenbeckProcess::with_defaults(model.b(), model.eta())?,
        ];
        let desc = solver_desc(
            swaption,
            &curve,
            &processes,
            &self.settings,
            |mesher, exercise_dates| {
                FdmAffineModelSwapInnerValue::new(
                    CurveModel {
                        model: Arc::clone(model) as Arc<dyn AffineModel>,
                        curve: Arc::clone(&curve),
                    },
                    CurveModel {
                        curve: Arc::clone(fwd_model.term_structure()),
                        model: fwd_model as Arc<dyn AffineModel>,
                    },
                    StateMap::Factors,
                    swap.clone(),
                    exercise_dates,
                    mesher,
                    self.evaluation_date,
                )
            },
        )?;
        let op = FdmG2Op::new(&desc.mesher, model, 0, 1)?;
        let solver = Fdm2DimSolver::new(&desc, self.settings.scheme, Box::new(op))?;
        Ok(SwaptionResults {
            value: solver.interpolate_at(0.0, 0.0)?,
            ..SwaptionResults::default()
        })
    }
}
