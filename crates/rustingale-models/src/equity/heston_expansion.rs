//! Expansions of the implied volatility under the Heston model
//! (`ql/pricingengines/vanilla/hestonexpansionengine.{hpp,cpp}`).

use std::sync::{Arc, PoisonError, RwLock};

use rustingale_core::{OptionType, Real, Result, Time, Volatility, ql_require};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::black_formula;
use rustingale_time::Date;

use super::heston_control_variate::HestonParameters;
use super::heston_expansion_formulas::{
    Inputs, lpp2_z0, lpp2_z1, lpp2_z2, lpp3_z0, lpp3_z1, lpp3_z2, lpp3_z3,
};
use super::heston_model::HestonModel;
use super::heston_model_helper::HestonOptionPricer;

/// An approximation of the implied volatilities of one maturity
/// (`QuantLib::HestonExpansion`): built once per maturity, then cheap for
/// each strike.
pub trait HestonExpansion: Send + Sync {
    /// The implied volatility of an option struck at `strike`.
    fn implied_volatility(&self, strike: Real, forward: Real) -> Volatility;
}

/// `c[0] + c[1] x + c[2] x^2 + ...`
fn polynomial(coefficients: &[Real], x: Real) -> Real {
    coefficients.iter().rev().fold(0.0, |sum, c| c + x * sum)
}

/// The expansion of Lorig, Pagliarani and Pascucci, *Explicit implied vols
/// for multifactor local-stochastic vol models* (2014), to the second or
/// third order (`QuantLib::LPP2HestonExpansion`,
/// `QuantLib::LPP3HestonExpansion`).
#[derive(Debug, Clone)]
pub struct LppHestonExpansion {
    coefficients: Vec<Real>,
}

impl LppHestonExpansion {
    const fn inputs(parameters: &HestonParameters, term: Time) -> Inputs {
        Inputs {
            t: term,
            kappa: parameters.kappa,
            theta: parameters.theta,
            sigma: parameters.sigma,
            v0: parameters.v0,
            rho: parameters.rho,
        }
    }

    /// The second-order expansion at `term`.
    #[must_use]
    pub fn second_order(parameters: &HestonParameters, term: Time) -> Self {
        let inputs = Self::inputs(parameters, term);
        Self {
            coefficients: vec![lpp2_z0(&inputs), lpp2_z1(&inputs), lpp2_z2(&inputs)],
        }
    }

    /// The third-order expansion at `term`.
    #[must_use]
    pub fn third_order(parameters: &HestonParameters, term: Time) -> Self {
        let inputs = Self::inputs(parameters, term);
        Self {
            coefficients: vec![
                lpp3_z0(&inputs),
                lpp3_z1(&inputs),
                lpp3_z2(&inputs),
                lpp3_z3(&inputs),
            ],
        }
    }
}

impl HestonExpansion for LppHestonExpansion {
    fn implied_volatility(&self, strike: Real, forward: Real) -> Volatility {
        polynomial(&self.coefficients, (strike / forward).ln()).max(1e-8)
    }
}

/// The small-time expansion of Forde, Jacquier and Lee, *The small-time
/// smile and term structure of implied volatility under the Heston model*
/// (2012) (`QuantLib::FordeHestonExpansion`). It breaks down at long
/// maturities.
#[derive(Debug, Clone)]
pub struct FordeHestonExpansion {
    /// Of the variance.
    coefficients: [Real; 5],
}

impl FordeHestonExpansion {
    /// The expansion at `term`.
    #[must_use]
    pub fn new(parameters: &HestonParameters, term: Time) -> Self {
        let HestonParameters {
            kappa,
            theta,
            sigma,
            rho,
            v0,
        } = *parameters;
        let (sigma2, rho2) = (sigma * sigma, rho * rho);
        // the volatility at time 0, by powers of the log-moneyness
        let s0 = v0.sqrt();
        let s1 = s0 * (rho * sigma / (4.0 * v0));
        let s2 = s0 * ((1.0 - 5.0 * rho2 / 2.0) / 24.0 * sigma2 / (v0 * v0));
        // the variance's slope in time
        let a0 = -sigma2 / 12.0 * (1.0 - rho2 / 4.0)
            + v0 * rho * sigma / 4.0
            + kappa / 2.0 * (theta - v0);
        let a1 = rho * sigma / (24.0 * v0)
            * (sigma2 * (1.0 - rho2) - 2.0 * kappa * (theta + v0) + v0 * rho * sigma);
        let a2 = (176.0 * sigma2 - 480.0 * kappa * theta - 712.0 * rho2 * sigma2
            + 521.0 * rho2 * rho2 * sigma2
            + 40.0 * sigma * rho2 * rho * v0
            + 1040.0 * kappa * theta * rho2
            - 80.0 * v0 * kappa * rho2)
            * sigma2
            / (v0 * v0 * 7680.0);
        Self {
            coefficients: [
                s0 * s0 + a0 * term,
                s0 * s1 * 2.0 + a1 * term,
                s0 * s2 * 2.0 + s1 * s1 + a2 * term,
                s1 * s2 * 2.0,
                s2 * s2,
            ],
        }
    }
}

impl HestonExpansion for FordeHestonExpansion {
    fn implied_volatility(&self, strike: Real, forward: Real) -> Volatility {
        polynomial(&self.coefficients, (strike / forward).ln())
            .max(1e-8)
            .sqrt()
    }
}

/// Which expansion to use
/// (`QuantLib::HestonExpansionEngine::HestonExpansionFormula`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum HestonExpansionFormula {
    /// [`LppHestonExpansion::second_order`].
    Lpp2,
    /// [`LppHestonExpansion::third_order`].
    Lpp3,
    /// [`FordeHestonExpansion`].
    Forde,
}

impl HestonExpansionFormula {
    /// The expansion at `term`.
    #[must_use]
    pub fn expansion(self, parameters: &HestonParameters, term: Time) -> Box<dyn HestonExpansion> {
        match self {
            Self::Lpp2 => Box::new(LppHestonExpansion::second_order(parameters, term)),
            Self::Lpp3 => Box::new(LppHestonExpansion::third_order(parameters, term)),
            Self::Forde => Box::new(FordeHestonExpansion::new(parameters, term)),
        }
    }
}

/// Prices European options at the implied volatility that an expansion
/// gives (`QuantLib::HestonExpansionEngine`).
#[derive(Debug, Clone)]
pub struct HestonExpansionPricer {
    model: Arc<RwLock<HestonModel>>,
    formula: HestonExpansionFormula,
}

impl HestonExpansionPricer {
    /// Pricer on `model` with the given expansion.
    #[must_use]
    pub const fn new(model: Arc<RwLock<HestonModel>>, formula: HestonExpansionFormula) -> Self {
        Self { model, formula }
    }
}

impl HestonOptionPricer for HestonExpansionPricer {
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
        let volatility = self
            .formula
            .expansion(&HestonParameters::from(&*model), tau)
            .implied_volatility(strike, forward);
        black_formula(
            option_type,
            strike,
            forward,
            volatility * tau.sqrt(),
            discount,
            0.0,
        )
    }
}
