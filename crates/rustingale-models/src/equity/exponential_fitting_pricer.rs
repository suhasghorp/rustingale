//! Heston prices by exponentially fitted Gauss-Laguerre quadrature
//! (`ql/pricingengines/vanilla/exponentialfittinghestonengine.{hpp,cpp}`).

use std::sync::{Arc, PoisonError, RwLock};

use rustingale_core::constants::M_PI;
use rustingale_core::{OptionType, Real, Result, Time, ql_require};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::Date;

use super::analytic_pricers::ComplexLogFormula;
use super::exponential_fitting_rules::{FittedRule, RULES};
use super::heston_control_variate::{HestonControlVariate, HestonParameters};
use super::heston_model::HestonModel;
use super::heston_model_helper::HestonOptionPricer;

/// Prices European options under the Heston model with a 64-point
/// Gauss-Laguerre rule fitted to the integrand's oscillation
/// (`QuantLib::ExponentialFittingHestonEngine`), as in Conte, Ixaru,
/// Paternoster and Santomauro, *Exponentially-fitted Gauss-Laguerre
/// quadrature rule for integrals over an unbounded interval* (2014). It
/// stays accurate far from the money.
#[derive(Debug, Clone)]
pub struct ExponentialFittingHestonPricer {
    model: Arc<RwLock<HestonModel>>,
    control_variate: ComplexLogFormula,
    scaling: Option<Real>,
    alpha: Real,
}

impl ExponentialFittingHestonPricer {
    /// Pricer with C++'s defaults: the best control variate and the contour
    /// shifted by -0.5.
    #[must_use]
    pub const fn new(model: Arc<RwLock<HestonModel>>) -> Self {
        Self {
            model,
            control_variate: ComplexLogFormula::OptimalCV,
            scaling: None,
            alpha: -0.5,
        }
    }

    /// Sets the control variate; Gatheral's formula and the branch
    /// correction have none, and make the price fail.
    #[must_use]
    pub const fn with_control_variate(mut self, control_variate: ComplexLogFormula) -> Self {
        self.control_variate = control_variate;
        self
    }

    /// Sets the integration variable's scale, instead of that of the control
    /// variate.
    #[must_use]
    pub const fn with_scaling(mut self, scaling: Real) -> Self {
        self.scaling = Some(scaling);
        self
    }

    /// Sets the shift of the contour.
    #[must_use]
    pub const fn with_alpha(mut self, alpha: Real) -> Self {
        self.alpha = alpha;
        self
    }
}

/// The rule whose frequency is the nearest to `omega`.
fn nearest_rule(omega: Real) -> &'static FittedRule {
    let above = RULES
        .partition_point(|rule| rule.omega < omega)
        .min(RULES.len() - 1);
    if above > 0 && (omega - RULES[above].omega).abs() > (omega - RULES[above - 1].omega).abs() {
        &RULES[above - 1]
    } else {
        &RULES[above]
    }
}

impl HestonOptionPricer for ExponentialFittingHestonPricer {
    fn risk_free_rate(&self) -> Arc<dyn YieldTermStructure> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        Arc::clone(model.process().risk_free_rate())
    }

    fn npv(
        &self,
        option_type: OptionType,
        strike: Real,
        _maturity_date: Date,
        tau: Time,
    ) -> Result<Real> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let process = model.process();
        let spot = process.s0().value()?;
        ql_require!(spot > 0.0, "negative or null underlying ({spot}) given");
        let discount = process.risk_free_rate().discount_time(tau, false)?;
        let forward = spot * process.dividend_yield().discount_time(tau, false)? / discount;

        let split = HestonControlVariate::new(
            HestonParameters::from(&*model),
            tau,
            forward,
            strike,
            self.control_variate,
            self.alpha,
        )?;
        let scaling = self.scaling.unwrap_or_else(|| split.scaling());
        let frequency = (forward / strike).ln();
        let (rule, scale) = if frequency.abs() < 0.1 {
            (&RULES[0], scaling)
        } else {
            let rule = nearest_rule((scaling * frequency).abs());
            (rule, (rule.omega / frequency).abs())
        };
        let integral: Real = rule
            .nodes
            .iter()
            .zip(&rule.weights)
            .map(|(x, weight)| weight * scale * split.integrand(scale * x))
            .sum();

        let call = split.value()? + integral * forward / M_PI;
        Ok(match option_type {
            OptionType::Call => call * discount,
            OptionType::Put => (call - (forward - strike)) * discount,
        })
    }
}
