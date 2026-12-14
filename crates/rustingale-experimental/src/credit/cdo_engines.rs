//! Engines for synthetic CDOs
//! (`ql/experimental/credit/{midpoint,integral}cdoengine.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CashFlow, Coupon};
use rustingale_core::{QL_EPSILON, Real, Result, ql_require};
use rustingale_instruments::{Instrument, PricingEngine};
use rustingale_math::solvers1d::Brent;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Period, TimeUnit};

use super::basket::TrancheLossModel;
use super::gaussian_lhp_loss_model::GaussianLhpLossModel;
use super::synthetic_cdo::{SyntheticCdo, SyntheticCdoResults, side_sign};

/// What both engines need.
#[derive(Clone)]
struct Market {
    model: Arc<dyn TrancheLossModel>,
    discount_curve: Arc<dyn YieldTermStructure>,
    evaluation_date: Date,
}

/// The legs of a protection seller, the premiums positive.
#[derive(Default)]
struct Legs {
    premium: Real,
    protection: Real,
    expected_losses: Vec<Real>,
}

impl Market {
    fn expected_loss(&self, cdo: &SyntheticCdo, date: Date) -> Result<Real> {
        cdo.basket()
            .expected_tranche_loss(self.model.as_ref(), self.evaluation_date, date)
    }

    /// What the tranche has already lost (`SyntheticCDO::remainingNotional`
    /// is the rest).
    fn settled_loss(&self, cdo: &SyntheticCdo) -> Result<Real> {
        let basket = cdo.basket();
        Ok(basket.tranche_loss(basket.settled_loss(self.evaluation_date)?))
    }

    /// The loss expected before the first premium period still to be paid
    /// starts, or that has already happened.
    fn initial_loss(&self, cdo: &SyntheticCdo) -> Result<Real> {
        let first = &cdo.premium_leg()[0];
        if first.has_occurred(self.evaluation_date, None, None) {
            return self.settled_loss(cdo);
        }
        let reference = self.discount_curve.reference_date();
        let start = first.accrual_start_date();
        if start <= reference {
            return self.settled_loss(cdo);
        }
        self.expected_loss(cdo, start)
    }

    /// Adds the upfront, signs the legs for the swap's side and derives the
    /// fair rates.
    fn finish(&self, cdo: &SyntheticCdo, legs: Legs) -> Result<SyntheticCdoResults> {
        let terms = cdo.terms();
        let Legs {
            premium,
            protection,
            expected_losses,
        } = legs;
        let start = cdo.premium_leg()[0].accrual_start_date();
        let upfront_unit = if start >= self.discount_curve.reference_date() {
            Some(cdo.notional() * self.discount_curve.discount(start, false)?)
        } else {
            None
        };
        let upfront = upfront_unit.map_or(0.0, |unit| unit * terms.upfront_rate);
        let sign = side_sign(terms.side);
        Ok(SyntheticCdoResults {
            value: sign * (premium + protection + upfront),
            premium_leg_npv: sign * premium,
            protection_leg_npv: sign * protection,
            upfront_npv: sign * upfront,
            fair_premium: (premium != 0.0)
                .then(|| -terms.running_rate * (protection + upfront) / premium),
            fair_upfront: upfront_unit.map(|unit| -(premium + protection) / unit),
            expected_tranche_losses: expected_losses,
        })
    }
}

/// The results of a swap with no premium left to pay.
fn expired() -> SyntheticCdoResults {
    SyntheticCdoResults {
        fair_premium: Some(0.0),
        fair_upfront: Some(0.0),
        ..SyntheticCdoResults::default()
    }
}

/// Prices synthetic CDOs assuming that the losses of each premium period
/// happen in its middle (`QuantLib::MidPointCDOEngine`).
///
/// The premium is paid on the notional left at the end of its period.
///
/// Three deviations from C++, as in [`IntegralCdoEngine`]: a notional other
/// than the tranche's scales both legs and the upfront, where C++ scales only
/// the premium; a swap whose first period has already started is priced, with
/// the upfront paid, where C++ fails until the first premium is paid; and
/// what the tranche has already lost reduces the premium but is not
/// protection to pay, where C++ counts it as a loss of the current period.
///
/// After defaults, the loss model must be that of the names still alive: see
/// [`Basket::remaining`](super::Basket::remaining).
#[derive(Clone)]
pub struct MidPointCdoEngine {
    market: Market,
}

impl std::fmt::Debug for MidPointCdoEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MidPointCdoEngine")
            .field("model", &self.market.model)
            .field("evaluation_date", &self.market.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl MidPointCdoEngine {
    /// Engine on the loss `model` and `discount_curve`, as of
    /// `evaluation_date`.
    pub const fn new(
        model: Arc<dyn TrancheLossModel>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            market: Market {
                model,
                discount_curve,
                evaluation_date,
            },
        }
    }
}

impl PricingEngine<SyntheticCdo> for MidPointCdoEngine {
    type Results = SyntheticCdoResults;

    fn calculate(&self, cdo: &SyntheticCdo) -> Result<SyntheticCdoResults> {
        let market = &self.market;
        let today = market.evaluation_date;
        if cdo.is_expired(today)? {
            return Ok(expired());
        }
        let curve = market.discount_curve.as_ref();
        let tranche = cdo.basket().tranche_notional();
        let scale = cdo.notional() / tranche;
        let mut loss = market.initial_loss(cdo)?;
        let mut legs = Legs {
            expected_losses: vec![loss],
            ..Legs::default()
        };
        for coupon in cdo.premium_leg() {
            if coupon.has_occurred(today, None, None) {
                legs.expected_losses.push(0.0);
                continue;
            }
            let start = coupon.accrual_start_date().max(curve.reference_date());
            let end = coupon.accrual_end_date();
            let default_date = start + (end - start) / 2;
            let previous = std::mem::replace(&mut loss, market.expected_loss(cdo, end)?);
            legs.expected_losses.push(loss);
            legs.premium += (tranche - loss) / tranche
                * coupon.amount(today)?
                * curve.discount(coupon.date(), false)?;
            legs.protection -= scale * (loss - previous) * curve.discount(default_date, false)?;
        }
        market.finish(cdo, legs)
    }
}

/// Prices synthetic CDOs by stepping through each premium period
/// (`QuantLib::IntegralCDOEngine`).
///
/// The premium accrues on the notional left at the end of each step, and both
/// it and the losses are paid there. See [`MidPointCdoEngine`] for the
/// deviations from C++.
#[derive(Clone)]
pub struct IntegralCdoEngine {
    market: Market,
    step: Period,
}

impl std::fmt::Debug for IntegralCdoEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IntegralCdoEngine")
            .field("model", &self.market.model)
            .field("step", &self.step)
            .field("evaluation_date", &self.market.evaluation_date)
            .finish_non_exhaustive()
    }
}

impl IntegralCdoEngine {
    /// Engine on the loss `model` and `discount_curve`, as of
    /// `evaluation_date`, with steps of three months.
    pub fn new(
        model: Arc<dyn TrancheLossModel>,
        discount_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Self {
        Self {
            market: Market {
                model,
                discount_curve,
                evaluation_date,
            },
            step: Period::new(3, TimeUnit::Months),
        }
    }

    /// Integrates in steps of `step`.
    ///
    /// # Errors
    /// Returns an error if the step is not positive.
    pub fn with_step(mut self, step: Period) -> Result<Self> {
        ql_require!(step.length() > 0, "integration step must be positive");
        self.step = step;
        Ok(self)
    }
}

impl PricingEngine<SyntheticCdo> for IntegralCdoEngine {
    type Results = SyntheticCdoResults;

    fn calculate(&self, cdo: &SyntheticCdo) -> Result<SyntheticCdoResults> {
        let market = &self.market;
        let today = market.evaluation_date;
        if cdo.is_expired(today)? {
            return Ok(expired());
        }
        let curve = market.discount_curve.as_ref();
        let tranche = cdo.basket().tranche_notional();
        let scale = cdo.notional() / tranche;
        let terms = cdo.terms();
        let mut loss = market.initial_loss(cdo)?;
        let mut legs = Legs {
            expected_losses: vec![loss],
            ..Legs::default()
        };
        for coupon in cdo.premium_leg() {
            if coupon.has_occurred(today, None, None) {
                legs.expected_losses.push(0.0);
                continue;
            }
            let end = coupon.date();
            let mut date = coupon.accrual_start_date();
            while date < end {
                let next = (date.max(today) + self.step).min(end);
                let previous = std::mem::replace(&mut loss, market.expected_loss(cdo, next)?);
                let discount = scale * curve.discount(next, false)?;
                legs.premium += (tranche - loss)
                    * terms.running_rate
                    * terms.day_counter.year_fraction(date, next)
                    * discount;
                legs.protection -= (loss - previous) * discount;
                date = next;
            }
            legs.expected_losses.push(loss);
        }
        market.finish(cdo, legs)
    }
}

/// The correlation at which the large homogeneous pool with the given
/// `recoveries` and a [`MidPointCdoEngine`] give `cdo` the value
/// `target_npv` (`SyntheticCDO::implicitCorrelation`; C++'s default accuracy
/// is 1e-3).
///
/// The value of a mezzanine tranche is not monotonic in the correlation, so
/// that there may be two solutions, or none.
///
/// # Errors
/// Returns an error if the swap cannot be priced or the solver does not
/// bracket or converge.
pub fn cdo_implied_correlation(
    cdo: &SyntheticCdo,
    target_npv: Real,
    recoveries: &[Real],
    discount_curve: &Arc<dyn YieldTermStructure>,
    accuracy: Real,
    evaluation_date: Date,
) -> Result<Real> {
    let value = |correlation: Real| -> Result<Real> {
        let model = GaussianLhpLossModel::new(correlation, recoveries.to_vec())?;
        let engine =
            MidPointCdoEngine::new(Arc::new(model), Arc::clone(discount_curve), evaluation_date);
        Ok(engine.calculate(cdo)?.value)
    };
    let mut error = None;
    let solution = Brent::new().solve_with_bracket(
        |correlation| match value(correlation) {
            Ok(value) => value - target_npv,
            Err(e) => {
                error.get_or_insert(e);
                Real::NAN
            }
        },
        accuracy,
        0.001,
        QL_EPSILON,
        1.0 - QL_EPSILON,
    );
    error.map_or(solution, Err)
}
