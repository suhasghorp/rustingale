//! Interest-rate model trait and measure definitions (`QuantExt::IrModel`).

use crate::models::parametrization::Parametrization;
use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_methods::StochasticProcess;
use rustingale_termstructures::YieldTermStructure;
use std::sync::Arc;

/// Probability measure under which an interest-rate model is evolved (`QuantExt::IrModel::Measure`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum IrMeasure {
    /// Linear Gauss-Markov measure (numeraire $N(t) = \frac{1}{P(0,t)} \exp(H(t)x + \frac{1}{2}H(t)^2\zeta(t))$).
    #[default]
    Lgm,
    /// Bank-account measure with auxiliary state variable.
    Ba,
}

/// Discretization scheme for standalone LGM models (`QuantExt::LinearGaussMarkovModel::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum LgmDiscretization {
    /// Standard Euler step.
    #[default]
    Euler,
    /// Exact step.
    Exact,
    /// Exact global step including auxiliary bank-account Brownian.
    ExactGlobal,
}

/// Base interface for interest-rate components inside `CrossAssetModel` (`QuantExt::IrModel`).
pub trait IrModel: Send + Sync + std::fmt::Debug {
    /// Measure under which the model operates.
    fn measure(&self) -> IrMeasure;

    /// Base parametrization reference.
    fn parametrization_base(&self) -> &dyn Parametrization;

    /// Mutable base parametrization reference.
    fn parametrization_base_mut(&mut self) -> &mut dyn Parametrization;

    /// Initial yield curve to which the model is anchored.
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure>;

    /// Dimension of primary state variables (excluding auxiliary states).
    fn n(&self) -> Size;

    /// Number of primary Brownian drivers.
    fn m(&self) -> Size;

    /// Dimension of auxiliary state variables.
    fn n_aux(&self) -> Size;

    /// Number of auxiliary Brownian drivers.
    fn m_aux(&self) -> Size;

    /// Initial state vector of length `n() + n_aux()`.
    fn initial_value(&self) -> Array {
        Array::new(self.n() + self.n_aux())
    }

    /// Standalone stochastic process (if supported in the current measure).
    fn state_process(&self) -> Option<Arc<dyn StochasticProcess>>;

    /// Zero-coupon bond price $P(t, T)$ given state `x`.
    fn discount_bond(
        &self,
        t: Time,
        maturity: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real>;

    /// Numeraire $N(t)$ given state `x`.
    fn numeraire(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real>;

    /// Instantaneous short rate $r(t)$ given state `x`.
    fn short_rate(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real>;

    /// Performs a marginal step from `(t0, x0)` over `dt` with normal innovations `dw`.
    fn marginal_step(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array>;

    /// Updates internal parametrization caches after parameter edits.
    fn update(&mut self) {
        self.parametrization_base_mut().update();
    }

    /// Clones the boxed `IrModel`.
    fn clone_box(&self) -> Box<dyn IrModel>;
}
