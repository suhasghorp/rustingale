//! Credit default swap engines (`ql/pricingengines/credit/`) and the
//! swap's implied hazard rate and conventional spread.

mod integral;
mod isda;
mod midpoint;

pub use integral::IntegralCdsEngine;
pub use isda::{AccrualBias, ForwardsInCouponPeriod, IsdaCdsEngine, NumericalFix};
pub use midpoint::MidPointCdsEngine;

use std::sync::Arc;

use rustingale_core::{Real, Result};
use rustingale_instruments::{
    CdsPricingModel, CreditDefaultSwap, CreditDefaultSwapResults, PricingEngine, ProtectionSide,
};
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::credit::{DefaultProbabilityTermStructure, FlatHazardRate};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::calendars::weekends_only::WeekendsOnly;
use rustingale_time::{Calendar, Date, DayCounter};

/// Basis point.
const BASIS_POINT: Real = 1.0e-4;

/// The legs' unsigned values, before the swap's side signs them.
#[derive(Clone, Copy)]
struct Legs {
    default_leg: Real,
    coupon_leg: Real,
    upfront: Real,
    accrual_rebate: Real,
}

/// Signs the legs for the swap's side and derives the fair spread and
/// upfront and the BPS (the end of C++'s engines' `calculate`);
/// `upfront_sensitivity` is the upfront's discounted notional when the fair
/// upfront is defined.
fn finish(
    swap: &CreditDefaultSwap,
    legs: Legs,
    upfront_sensitivity: Option<Real>,
) -> CreditDefaultSwapResults {
    let Legs {
        mut default_leg,
        mut coupon_leg,
        mut upfront,
        mut accrual_rebate,
    } = legs;
    let upfront_sign = if swap.side() == ProtectionSide::Seller {
        default_leg = -default_leg;
        accrual_rebate = -accrual_rebate;
        1.0
    } else {
        coupon_leg = -coupon_leg;
        upfront = -upfront;
        -1.0
    };
    let spread = swap.running_spread();
    CreditDefaultSwapResults {
        value: default_leg + coupon_leg + upfront + accrual_rebate,
        default_leg_npv: default_leg,
        coupon_leg_npv: coupon_leg,
        upfront_npv: upfront,
        accrual_rebate_npv: accrual_rebate,
        fair_spread: (coupon_leg != 0.0)
            .then(|| -default_leg * spread / (coupon_leg + accrual_rebate)),
        fair_upfront: upfront_sensitivity
            .map(|s| -upfront_sign * (default_leg + coupon_leg + accrual_rebate) / s),
        coupon_leg_bps: (spread != 0.0).then(|| coupon_leg * BASIS_POINT / spread),
        upfront_bps: swap
            .upfront()
            .filter(|&u| u != 0.0)
            .map(|u| upfront * BASIS_POINT / u),
    }
}

/// The engine of `model` on a flat hazard rate `h`, for the implied hazard
/// rate and the conventional spread.
fn flat_hazard_engine(
    model: CdsPricingModel,
    h: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    day_counter: &DayCounter,
    recovery_rate: Real,
    evaluation_date: Date,
) -> Result<Box<dyn PricingEngine<CreditDefaultSwap, Results = CreditDefaultSwapResults>>> {
    let probability: Arc<dyn DefaultProbabilityTermStructure> =
        Arc::new(FlatHazardRate::from_settlement_days(
            evaluation_date,
            0,
            Calendar::new(WeekendsOnly::new()),
            h,
            day_counter.clone(),
        )?);
    match model {
        CdsPricingModel::Midpoint => Ok(Box::new(MidPointCdsEngine::new(
            probability,
            recovery_rate,
            Arc::clone(discount_curve),
            evaluation_date,
        ))),
        CdsPricingModel::Isda => Ok(Box::new(IsdaCdsEngine::new(
            probability,
            recovery_rate,
            Arc::clone(discount_curve),
            evaluation_date,
        ))),
    }
}

/// Solves for the flat hazard rate at which `swap`, priced by `model`, is
/// worth `target`, returning the last results too.
#[expect(clippy::too_many_arguments, reason = "implied_hazard_rate's arguments")]
fn solve_flat_hazard(
    swap: &CreditDefaultSwap,
    target: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    day_counter: &DayCounter,
    recovery_rate: Real,
    accuracy: Real,
    model: CdsPricingModel,
    evaluation_date: Date,
) -> Result<(Real, CreditDefaultSwapResults)> {
    let mut error = None;
    let mut last = CreditDefaultSwapResults::default();
    let f = |h: Real| {
        let value = flat_hazard_engine(
            model,
            h,
            discount_curve,
            day_counter,
            recovery_rate,
            evaluation_date,
        )
        .and_then(|engine| engine.calculate(swap));
        match value {
            Ok(results) => {
                last = results;
                results.value - target
            }
            Err(e) => {
                error.get_or_insert(e);
                Real::NAN
            }
        }
    };
    // a very close guess when the target is zero
    let guess = swap.running_spread() / (1.0 - recovery_rate) * 365.0 / 360.0;
    let solved = Brent::new().solve_with_step(f, accuracy, guess, 0.1 * guess);
    if let Some(e) = error {
        return Err(e);
    }
    Ok((solved?, last))
}

/// The flat hazard rate on `day_counter` at which `swap` is worth
/// `target_npv` (`CreditDefaultSwap::impliedHazardRate`), priced by
/// `model` on `discount_curve` as of `evaluation_date`; C++'s default
/// accuracy is 1e-8.
///
/// # Errors
/// Returns an error if the pricing or the root search fails.
#[expect(
    clippy::too_many_arguments,
    reason = "C++'s arguments plus the evaluation date"
)]
pub fn implied_hazard_rate(
    swap: &CreditDefaultSwap,
    target_npv: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    day_counter: &DayCounter,
    recovery_rate: Real,
    accuracy: Real,
    model: CdsPricingModel,
    evaluation_date: Date,
) -> Result<Real> {
    solve_flat_hazard(
        swap,
        target_npv,
        discount_curve,
        day_counter,
        recovery_rate,
        accuracy,
        model,
        evaluation_date,
    )
    .map(|(h, _)| h)
}

/// The fair spread of `swap` on the flat hazard rate at which it is worth
/// zero with `conventional_recovery` (`CreditDefaultSwap::conventionalSpread`).
///
/// # Errors
/// Returns an error if the pricing or the root search fails, or the fair
/// spread is not defined.
pub fn conventional_spread(
    swap: &CreditDefaultSwap,
    conventional_recovery: Real,
    discount_curve: &Arc<dyn YieldTermStructure>,
    day_counter: &DayCounter,
    model: CdsPricingModel,
    evaluation_date: Date,
) -> Result<Real> {
    let (_, results) = solve_flat_hazard(
        swap,
        0.0,
        discount_curve,
        day_counter,
        conventional_recovery,
        1e-9,
        model,
        evaluation_date,
    )?;
    results.fair_spread()
}
