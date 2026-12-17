//! 1-factor Linear Gauss-Markov interest-rate model (`QuantExt::LinearGaussMarkovModel` / `LGM`)
//! and its standalone state process (`QuantExt::IrLgm1fStateProcess`).

use crate::models::ir_lgm1f::IrLgm1fParametrization;
use crate::models::ir_model::{IrMeasure, IrModel, LgmDiscretization};
use crate::models::parametrization::Parametrization;
use rustingale_core::{OptionType, Real, Result, Size, Time, close_enough, ql_require};
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{Integrator, PiecewiseIntegral, SimpsonIntegral};
use rustingale_math::{Array, Matrix};
use rustingale_methods::{StochasticProcess, StochasticProcess1D};
use rustingale_termstructures::YieldTermStructure;
use std::sync::Arc;

/// Standalone 1-D stochastic process for the LGM state variable $x(t)$
/// (`QuantExt::IrLgm1fStateProcess`).
#[derive(Debug)]
pub struct IrLgm1fStateProcess {
    parametrization: Box<dyn IrLgm1fParametrization>,
}

impl IrLgm1fStateProcess {
    /// Creates a new LGM1F state process from a parametrization.
    pub fn new(parametrization: Box<dyn IrLgm1fParametrization>) -> Self {
        Self { parametrization }
    }
}

impl StochasticProcess1D for IrLgm1fStateProcess {
    fn x0(&self) -> Real {
        0.0
    }

    fn drift(&self, _t: Time, _x: Real) -> Real {
        0.0
    }

    fn diffusion(&self, t: Time, _x: Real) -> Real {
        self.parametrization.alpha(t)
    }

    fn expectation(&self, _t0: Time, x0: Real, _dt: Time) -> Real {
        x0
    }

    fn variance(&self, t0: Time, _x0: Real, dt: Time) -> Real {
        self.parametrization.zeta(t0 + dt) - self.parametrization.zeta(t0)
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).max(0.0).sqrt()
    }
}

impl StochasticProcess for IrLgm1fStateProcess {
    fn size(&self) -> Size {
        1
    }

    fn factors(&self) -> Size {
        1
    }

    fn initial_values(&self) -> Array {
        Array::from_vec(vec![0.0])
    }

    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }

    fn drift(&self, _t: Time, _x: &Array) -> Result<Array> {
        Ok(Array::from_vec(vec![0.0]))
    }

    fn diffusion(&self, t: Time, _x: &Array) -> Result<Matrix> {
        let mut m = Matrix::zeros(1, 1);
        m[(0, 0)] = self.parametrization.alpha(t);
        Ok(m)
    }

    fn expectation(&self, _t0: Time, x0: &Array, _dt: Time) -> Result<Array> {
        Ok(x0.clone())
    }

    fn std_deviation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut m = Matrix::zeros(1, 1);
        m[(0, 0)] = StochasticProcess1D::std_deviation(self, t0, x0.as_slice()[0], dt);
        Ok(m)
    }

    fn covariance(&self, t0: Time, x0: &Array, dt: Time) -> Result<Matrix> {
        let mut m = Matrix::zeros(1, 1);
        m[(0, 0)] = StochasticProcess1D::variance(self, t0, x0.as_slice()[0], dt);
        Ok(m)
    }

    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let s = StochasticProcess1D::std_deviation(self, t0, x0.as_slice()[0], dt);
        Ok(Array::from_vec(vec![x0.as_slice()[0] + s * dw.as_slice()[0]]))
    }
}

/// 1-factor Linear Gauss-Markov interest-rate model (`QuantExt::LinearGaussMarkovModel`).
pub struct LinearGaussMarkovModel {
    parametrization: Box<dyn IrLgm1fParametrization>,
    integrator: Arc<dyn Integrator>,
    measure: IrMeasure,
    discretization: LgmDiscretization,
    evaluate_bank_account: bool,
}

impl std::fmt::Debug for LinearGaussMarkovModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LinearGaussMarkovModel")
            .field("parametrization", &self.parametrization)
            .field("measure", &self.measure)
            .field("discretization", &self.discretization)
            .field("evaluate_bank_account", &self.evaluate_bank_account)
            .finish_non_exhaustive()
    }
}

/// Type alias matching ORE's `QuantExt::LGM`.
pub type Lgm = LinearGaussMarkovModel;

impl Clone for LinearGaussMarkovModel {
    fn clone(&self) -> Self {
        Self {
            parametrization: self.parametrization.clone_box(),
            integrator: Arc::clone(&self.integrator),
            measure: self.measure,
            discretization: self.discretization,
            evaluate_bank_account: self.evaluate_bank_account,
        }
    }
}

impl LinearGaussMarkovModel {
    /// Creates a new `LinearGaussMarkovModel`.
    pub fn new(
        parametrization: Box<dyn IrLgm1fParametrization>,
        measure: IrMeasure,
        discretization: LgmDiscretization,
        evaluate_bank_account: bool,
        integrator: Option<Arc<dyn Integrator>>,
    ) -> Result<Self> {
        let base_int: Arc<dyn Integrator> = match integrator {
            Some(i) => i,
            None => Arc::new(SimpsonIntegral::new(1.0e-8, 16)?),
        };
        let mut all_times = Vec::new();
        for i in 0..2 {
            all_times.extend_from_slice(parametrization.parameter_times(i));
        }
        let pw_int: Arc<dyn Integrator> =
            Arc::new(PiecewiseIntegral::new(base_int, all_times, true)?);
        Ok(Self {
            parametrization,
            integrator: pw_int,
            measure,
            discretization,
            evaluate_bank_account,
        })
    }

    /// Creates a new LGM model with default `Lgm` measure, `Euler` discretization, and bank account disabled.
    pub fn with_defaults(parametrization: Box<dyn IrLgm1fParametrization>) -> Result<Self> {
        Self::new(parametrization, IrMeasure::Lgm, LgmDiscretization::Euler, true, None)
    }

    /// Returns the underlying LGM1F parametrization.
    #[inline]
    pub fn parametrization(&self) -> &dyn IrLgm1fParametrization {
        self.parametrization.as_ref()
    }

    /// Mutable access to the underlying LGM1F parametrization.
    #[inline]
    pub fn parametrization_mut(&mut self) -> &mut dyn IrLgm1fParametrization {
        self.parametrization.as_mut()
    }

    /// Returns the LGM numeraire $N(t, x)$ for scalar state `x`.
    pub fn numeraire_scalar(
        &self,
        t: Time,
        x: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        ql_require!(t >= 0.0, "t ({t}) >= 0 required in LGM::numeraire");
        let ht = self.parametrization.h(t);
        let df = match discount_curve {
            Some(c) => c.discount_time(t, true)?,
            None => self.parametrization.term_structure().discount_time(t, true)?,
        };
        let c1 = (0.5 * ht * ht * self.parametrization.zeta(t)).exp() / df;
        let c2 = ht.exp();
        Ok(c1 * c2.powf(x))
    }

    /// Returns the bank-account measure numeraire $B(t, x, y)$.
    pub fn bank_account_numeraire(
        &self,
        t: Time,
        x: Real,
        y: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        ql_require!(t >= 0.0, "t ({t}) >= 0 required in LGM::bank_account_numeraire");
        let ht = self.parametrization.h(t);
        let zeta0 = self.parametrization.zeta(t);
        let zeta2 = self.parametrization.zetan(2, t, &self.integrator)?;
        let vt = f64::midpoint(ht * ht * zeta0, zeta2);
        let df = match discount_curve {
            Some(c) => c.discount_time(t, true)?,
            None => self.parametrization.term_structure().discount_time(t, true)?,
        };
        Ok((ht * x - y + vt).exp() / df)
    }

    /// Returns the zero-coupon bond price $P(t, T, x)$ for scalar state `x`.
    pub fn discount_bond_scalar(
        &self,
        t: Time,
        maturity: Time,
        x: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        if close_enough(t, maturity) {
            return Ok(1.0);
        }
        ql_require!(
            maturity >= t && t >= 0.0,
            "T ({maturity}) >= t ({t}) >= 0 required in LGM::discount_bond"
        );
        let ht = self.parametrization.h(t);
        let h_mat = self.parametrization.h(maturity);
        let (df_t, df_mat) = match discount_curve {
            Some(c) => (c.discount_time(t, true)?, c.discount_time(maturity, true)?),
            None => (
                self.parametrization.term_structure().discount_time(t, true)?,
                self.parametrization.term_structure().discount_time(maturity, true)?,
            ),
        };
        let c1 = (df_mat / df_t)
            * (-0.5 * (h_mat * h_mat - ht * ht) * self.parametrization.zeta(t)).exp();
        let c2 = (-(h_mat - ht)).exp();
        Ok(c1 * c2.powf(x))
    }

    /// Returns the numeraire-deflated zero-coupon bond price $P(t, T, x) / N(t, x)$.
    pub fn reduced_discount_bond(
        &self,
        t: Time,
        maturity: Time,
        x: Real,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        if close_enough(t, maturity) {
            return Ok(1.0 / self.numeraire_scalar(t, x, discount_curve)?);
        }
        ql_require!(
            maturity >= t && t >= 0.0,
            "T ({maturity}) >= t ({t}) >= 0 required in LGM::reduced_discount_bond"
        );
        let h_mat = self.parametrization.h(maturity);
        let df_mat = match discount_curve {
            Some(c) => c.discount_time(maturity, true)?,
            None => self.parametrization.term_structure().discount_time(maturity, true)?,
        };
        Ok(df_mat * (-h_mat * x - 0.5 * h_mat * h_mat * self.parametrization.zeta(t)).exp())
    }

    /// Closed-form zero-coupon bond option price at $t$ for option expiry $S$ and bond maturity $T$.
    pub fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        t: Time,
        expiry: Time,
        maturity: Time,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        ql_require!(
            maturity > expiry && expiry >= t && t >= 0.0,
            "T ({maturity}) > S ({expiry}) >= t ({t}) >= 0 required in LGM::discount_bond_option"
        );
        let w = match option_type {
            OptionType::Call => 1.0,
            OptionType::Put => -1.0,
        };
        let (p_s, p_t) = match discount_curve {
            Some(c) => (
                c.discount_time(expiry, true)?,
                c.discount_time(maturity, true)?,
            ),
            None => (
                self.parametrization.term_structure().discount_time(expiry, true)?,
                self.parametrization.term_structure().discount_time(maturity, true)?,
            ),
        };
        let sigma = self.parametrization.zeta(t).sqrt()
            * (self.parametrization.h(maturity) - self.parametrization.h(expiry));
        let dp = (p_t / (strike * p_s)).ln() / sigma + 0.5 * sigma * sigma;
        let dm = dp - sigma;
        let cnd = CumulativeNormalDistribution::standard();
        Ok(w * (p_t * cnd.value(w * dp) - p_s * strike * cnd.value(w * dm)))
    }
}

impl IrModel for LinearGaussMarkovModel {
    fn measure(&self) -> IrMeasure {
        self.measure
    }

    fn parametrization_base(&self) -> &dyn Parametrization {
        self.parametrization.as_ref()
    }

    fn parametrization_base_mut(&mut self) -> &mut dyn Parametrization {
        self.parametrization.as_mut()
    }

    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        self.parametrization.term_structure()
    }

    fn n(&self) -> Size {
        1
    }

    fn m(&self) -> Size {
        1
    }

    fn n_aux(&self) -> Size {
        usize::from(self.evaluate_bank_account && self.measure == IrMeasure::Ba)
    }

    fn m_aux(&self) -> Size {
        usize::from(
            self.evaluate_bank_account
                && self.measure == IrMeasure::Ba
                && self.discretization == LgmDiscretization::ExactGlobal,
        )
    }

    fn state_process(&self) -> Option<Arc<dyn StochasticProcess>> {
        if self.measure == IrMeasure::Lgm {
            Some(Arc::new(IrLgm1fStateProcess::new(
                self.parametrization.clone_box(),
            )))
        } else {
            None
        }
    }

    fn discount_bond(
        &self,
        t: Time,
        maturity: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        self.discount_bond_scalar(t, maturity, x.as_slice()[0], discount_curve)
    }

    fn numeraire(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        let s = x.as_slice();
        match self.measure {
            IrMeasure::Lgm => self.numeraire_scalar(t, s[0], discount_curve),
            IrMeasure::Ba => self.bank_account_numeraire(t, s[0], s[self.n()], discount_curve),
        }
    }

    fn short_rate(
        &self,
        t: Time,
        x: &Array,
        discount_curve: Option<&dyn YieldTermStructure>,
    ) -> Result<Real> {
        let curve = discount_curve.unwrap_or_else(|| self.parametrization.term_structure().as_ref());
        let fwd = curve
            .forward_rate_time(t, t, rustingale_core::Compounding::Continuous, rustingale_time::Frequency::Annual, true)?
            .rate();
        Ok(fwd
            + x.as_slice()[0] * self.parametrization.h_prime(t)
            + self.parametrization.zeta(t)
                * self.parametrization.h_prime(t)
                * self.parametrization.h(t))
    }

    fn marginal_step(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        let x0s = x0.as_slice();
        let dws = dw.as_slice();
        let dz = (self.parametrization.zeta(t0 + dt) - self.parametrization.zeta(t0))
            .max(0.0)
            .sqrt();
        match (self.measure, self.evaluate_bank_account) {
            (IrMeasure::Lgm, _) | (IrMeasure::Ba, false) => {
                Ok(Array::from_vec(vec![x0s[0] + dz * dws[0]]))
            }
            (IrMeasure::Ba, true) => {
                let h = self.parametrization.h(t0);
                let alpha = self.parametrization.alpha(t0);
                Ok(Array::from_vec(vec![
                    x0s[0] - dt * h * alpha * alpha + dz * dws[0],
                    x0s[1] + alpha * h * dt.sqrt() * dws[0],
                ]))
            }
        }
    }

    fn clone_box(&self) -> Box<dyn IrModel> {
        Box::new(self.clone())
    }
}
