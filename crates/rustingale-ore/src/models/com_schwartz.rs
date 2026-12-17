//! Schwartz (1997) 1-factor commodity model, price term structure, and parametrizations
//! (`QuantExt::PriceTermStructure`, `CommoditySchwartzParametrization`,
//! `CommoditySchwartzConstantParametrization`, `CommoditySchwartzPiecewiseConstantParametrization`,
//! `CommoditySchwartzModel`, `CommoditySchwartzStateProcess`).

use crate::models::parametrization::{Parametrization, PiecewiseConstantHelper1};
use rustingale_core::{QL_EPSILON, Quote, Real, Result, Size, Time, ql_require};
use rustingale_currencies::Currency;
use rustingale_math::optimization::{Constraint, NoConstraint};
use rustingale_math::{Array, Matrix};
use rustingale_methods::{StochasticProcess, StochasticProcess1D};
use rustingale_models::calibration::Parameter;
use rustingale_models::calibration::parameter::NullParameterImpl;
use rustingale_time::{Date, DayCounter};
use std::fmt;
use std::sync::Arc;

/// Discretization scheme for [`CommoditySchwartzModel`]
/// (`QuantExt::CommoditySchwartzModel::Discretization`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum CommoditySchwartzDiscretization {
    /// Euler-Maruyama discretization.
    #[default]
    Euler,
    /// Exact Gaussian transition discretization.
    Exact,
}

/// Commodity forward price term structure interface (`QuantExt::PriceTermStructure`).
pub trait PriceTermStructure: Send + Sync + fmt::Debug {
    /// Valuation reference date of the price curve.
    fn reference_date(&self) -> Date;

    /// Day counter mapping dates to year fractions from `reference_date()`.
    fn day_counter(&self) -> &DayCounter;

    /// Currency in which commodity prices are denominated.
    fn currency(&self) -> &Currency;

    /// Forward commodity price at time `t` from `reference_date()`.
    fn price_time(&self, t: Time) -> Result<Real>;

    /// Forward commodity price on date `d`.
    fn price(&self, d: Date) -> Result<Real> {
        let t = self.day_counter().year_fraction(self.reference_date(), d);
        self.price_time(t)
    }
}

/// Flat forward price curve for commodity models.
#[derive(Debug, Clone)]
pub struct FlatPriceTermStructure {
    reference_date: Date,
    day_counter: DayCounter,
    currency: Currency,
    price: Real,
}

impl FlatPriceTermStructure {
    /// Creates a flat commodity price curve with constant forward price `price`.
    pub fn new(
        reference_date: Date,
        day_counter: DayCounter,
        currency: Currency,
        price: Real,
    ) -> Result<Self> {
        ql_require!(price > 0.0, "FlatPriceTermStructure: price ({price}) must be positive");
        Ok(Self {
            reference_date,
            day_counter,
            currency,
            price,
        })
    }
}

impl PriceTermStructure for FlatPriceTermStructure {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn price_time(&self, _t: Time) -> Result<Real> {
        Ok(self.price)
    }
}

/// Log-linearly interpolated forward commodity price curve with flat extrapolation.
#[derive(Debug, Clone)]
pub struct InterpolatedPriceTermStructure {
    reference_date: Date,
    day_counter: DayCounter,
    currency: Currency,
    times: Vec<Time>,
    prices: Vec<Real>,
}

impl InterpolatedPriceTermStructure {
    /// Creates a forward price curve from pillar `dates` and positive `prices`.
    pub fn new(
        reference_date: Date,
        day_counter: DayCounter,
        currency: Currency,
        dates: &[Date],
        prices: Vec<Real>,
    ) -> Result<Self> {
        ql_require!(
            !dates.is_empty() && dates.len() == prices.len(),
            "InterpolatedPriceTermStructure: dates ({}) and prices ({}) must match and be non-empty",
            dates.len(),
            prices.len()
        );
        let mut times = Vec::with_capacity(dates.len());
        for (idx, (&d, &p)) in dates.iter().zip(prices.iter()).enumerate() {
            ql_require!(p > 0.0, "InterpolatedPriceTermStructure: price[{idx}] ({p}) must be positive");
            let t = day_counter.year_fraction(reference_date, d);
            if idx > 0 {
                ql_require!(
                    t > times[idx - 1],
                    "InterpolatedPriceTermStructure: dates must be strictly increasing"
                );
            }
            times.push(t);
        }
        Ok(Self {
            reference_date,
            day_counter,
            currency,
            times,
            prices,
        })
    }
}

impl PriceTermStructure for InterpolatedPriceTermStructure {
    fn reference_date(&self) -> Date {
        self.reference_date
    }

    fn day_counter(&self) -> &DayCounter {
        &self.day_counter
    }

    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn price_time(&self, t: Time) -> Result<Real> {
        if t <= self.times[0] {
            return Ok(self.prices[0]);
        }
        let last = self.times.len() - 1;
        if t >= self.times[last] {
            return Ok(self.prices[last]);
        }
        let idx = self.times.partition_point(|&ti| ti <= t).min(last);
        let i0 = idx.saturating_sub(1);
        let t0 = self.times[i0];
        let t1 = self.times[idx];
        let w = (t - t0) / (t1 - t0);
        let lp = self.prices[i0].ln() * (1.0 - w) + self.prices[idx].ln() * w;
        Ok(lp.exp())
    }
}

/// Interface for Schwartz (1997) 1-factor commodity parametrizations
/// (`QuantExt::CommoditySchwartzParametrization`).
pub trait CommoditySchwartzParametrization: Parametrization {
    /// Cumulative state variable variance on `[0, t]`.
    fn variance(&self, t: Time) -> Real;

    /// State diffusion coefficient at time `t` ($\sigma$ or $\sigma e^{\kappa t}$).
    fn sigma(&self, t: Time) -> Real;

    /// Direct volatility parameter $\sigma$.
    fn sigma_parameter(&self) -> Real;

    /// Direct mean-reversion parameter $\kappa$.
    fn kappa_parameter(&self) -> Real;

    /// Seasonality exponent $a(t)$.
    fn a(&self, t: Time) -> Real;

    /// Seasonality multiplier $m(t) = \exp(a(t))$.
    fn m(&self, t: Time) -> Real {
        self.a(t).exp()
    }

    /// Forward variance integral $V(t, T)$ used to compute $F(t, T)$.
    fn v_t_t(&self, t: Time, maturity: Time) -> Real;

    /// Underlying forward price curve $F(0, T)$.
    fn price_curve(&self) -> &Arc<dyn PriceTermStructure>;

    /// Spot FX quote (domestic per unit commodity currency) as of today.
    fn fx_spot_today(&self) -> &Arc<dyn Quote>;

    /// Whether the state variable is stored in drift-free coordinates $Y(t) = e^{\kappa t} X(t)$.
    fn drift_free_state(&self) -> bool;

    /// Clones the boxed parametrization.
    fn clone_box(&self) -> Box<dyn CommoditySchwartzParametrization>;
}

/// Constant-parameter Schwartz 1-factor commodity parametrization
/// (`QuantExt::CommoditySchwartzConstantParametrization`).
#[derive(Debug, Clone)]
pub struct CommoditySchwartzConstantParametrization {
    currency: Currency,
    name: String,
    price_curve: Arc<dyn PriceTermStructure>,
    fx_spot_today: Arc<dyn Quote>,
    drift_free_state: bool,
    sigma: Parameter,
    kappa: Parameter,
    a: Parameter,
}

impl CommoditySchwartzConstantParametrization {
    /// Creates a constant Schwartz 1-factor commodity parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CommoditySchwartzConstantParametrization")]
    pub fn new(
        currency: Currency,
        name: impl Into<String>,
        price_curve: Arc<dyn PriceTermStructure>,
        fx_spot_today: Arc<dyn Quote>,
        sigma: Real,
        kappa: Real,
        a: Real,
        drift_free_state: bool,
    ) -> Result<Self> {
        let mut p_sig = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_kap = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_a = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        p_sig.set_param(0, sigma.max(0.0).sqrt())?;
        p_kap.set_param(0, kappa.max(0.0).sqrt())?;
        p_a.set_param(0, a.max(0.0).sqrt())?;
        Ok(Self {
            currency,
            name: name.into(),
            price_curve,
            fx_spot_today,
            drift_free_state,
            sigma: p_sig,
            kappa: p_kap,
            a: p_a,
        })
    }
}

impl Parametrization for CommoditySchwartzConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        3
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.sigma),
            1 => Some(&self.kappa),
            2 => Some(&self.a),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.sigma),
            1 => Some(&mut self.kappa),
            2 => Some(&mut self.a),
            _ => None,
        }
    }

    fn direct(&self, _i: Size, x: Real) -> Real {
        x * x
    }

    fn inverse(&self, _i: Size, y: Real) -> Real {
        y.max(0.0).sqrt()
    }
}

impl CommoditySchwartzParametrization for CommoditySchwartzConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        if kap < QL_EPSILON {
            sig * sig * t
        } else if self.drift_free_state {
            sig * sig * ((2.0 * kap * t).exp() - 1.0) / (2.0 * kap)
        } else {
            sig * sig * (1.0 - (-2.0 * kap * t).exp()) / (2.0 * kap)
        }
    }

    fn sigma(&self, t: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        if self.drift_free_state {
            sig * (kap * t).exp()
        } else {
            sig
        }
    }

    fn sigma_parameter(&self) -> Real {
        self.direct(0, self.sigma.params().as_slice()[0])
    }

    fn kappa_parameter(&self) -> Real {
        self.direct(1, self.kappa.params().as_slice()[0])
    }

    fn a(&self, _t: Time) -> Real {
        self.direct(2, self.a.params().as_slice()[0])
    }

    fn v_t_t(&self, t: Time, maturity: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        let season = self.m(maturity);
        if kap.abs() < QL_EPSILON {
            sig * sig * season * season * (maturity - t)
        } else {
            sig * sig * season * season * (1.0 - (-2.0 * kap * (maturity - t)).exp()) / (2.0 * kap)
        }
    }

    fn price_curve(&self) -> &Arc<dyn PriceTermStructure> {
        &self.price_curve
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn drift_free_state(&self) -> bool {
        self.drift_free_state
    }

    fn clone_box(&self) -> Box<dyn CommoditySchwartzParametrization> {
        Box::new(self.clone())
    }
}

/// Piecewise-constant seasonality Schwartz 1-factor commodity parametrization
/// (`QuantExt::CommoditySchwartzPiecewiseConstantParametrization`).
#[derive(Debug, Clone)]
pub struct CommoditySchwartzPiecewiseConstantParametrization {
    currency: Currency,
    name: String,
    price_curve: Arc<dyn PriceTermStructure>,
    fx_spot_today: Arc<dyn Quote>,
    drift_free_state: bool,
    sigma: Parameter,
    kappa: Parameter,
    a_helper: PiecewiseConstantHelper1,
}

impl CommoditySchwartzPiecewiseConstantParametrization {
    /// Creates a piecewise-constant seasonality Schwartz commodity parametrization.
    #[expect(clippy::too_many_arguments, reason = "matches QuantExt CommoditySchwartzPiecewiseConstantParametrization")]
    pub fn new(
        currency: Currency,
        name: impl Into<String>,
        price_curve: Arc<dyn PriceTermStructure>,
        fx_spot_today: Arc<dyn Quote>,
        sigma: Real,
        kappa: Real,
        a_times: Vec<Real>,
        a: &[Real],
        a_constraint: Option<Arc<dyn Constraint>>,
        drift_free_state: bool,
    ) -> Result<Self> {
        let mut a_helper = PiecewiseConstantHelper1::new(a_times, a_constraint, false, true)?;
        ql_require!(
            a_helper.t().len() == a.len(),
            "a size ({}) inconsistent with times size ({})",
            a.len(),
            a_helper.t().len()
        );
        for (i, &val) in a.iter().enumerate() {
            let inv = a_helper.inverse(val);
            a_helper.p_mut().set_param(i, inv)?;
        }
        a_helper.update();
        let mut p_sig = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        let mut p_kap = Parameter::new(1, Arc::new(NullParameterImpl), Arc::new(NoConstraint));
        p_sig.set_param(0, sigma.max(0.0).sqrt())?;
        p_kap.set_param(0, kappa.max(0.0).sqrt())?;
        Ok(Self {
            currency,
            name: name.into(),
            price_curve,
            fx_spot_today,
            drift_free_state,
            sigma: p_sig,
            kappa: p_kap,
            a_helper,
        })
    }
}

impl Parametrization for CommoditySchwartzPiecewiseConstantParametrization {
    fn currency(&self) -> &Currency {
        &self.currency
    }

    fn name(&self) -> &str {
        &self.name
    }

    fn number_of_parameters(&self) -> Size {
        3
    }

    fn parameter_times(&self, _i: Size) -> &[Real] {
        self.a_helper.t()
    }

    fn parameter(&self, i: Size) -> Option<&Parameter> {
        match i {
            0 => Some(&self.sigma),
            1 => Some(&self.kappa),
            2 => Some(self.a_helper.p()),
            _ => None,
        }
    }

    fn parameter_mut(&mut self, i: Size) -> Option<&mut Parameter> {
        match i {
            0 => Some(&mut self.sigma),
            1 => Some(&mut self.kappa),
            2 => Some(self.a_helper.p_mut()),
            _ => None,
        }
    }

    fn direct(&self, i: Size, x: Real) -> Real {
        if i == 0 || i == 1 {
            x * x
        } else {
            self.a_helper.direct(x)
        }
    }

    fn inverse(&self, i: Size, y: Real) -> Real {
        if i == 0 || i == 1 {
            y.max(0.0).sqrt()
        } else {
            self.a_helper.inverse(y)
        }
    }

    fn update(&mut self) {
        self.a_helper.update();
    }
}

impl CommoditySchwartzParametrization for CommoditySchwartzPiecewiseConstantParametrization {
    fn variance(&self, t: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        if kap < QL_EPSILON {
            sig * sig * t
        } else if self.drift_free_state {
            sig * sig * ((2.0 * kap * t).exp() - 1.0) / (2.0 * kap)
        } else {
            sig * sig * (1.0 - (-2.0 * kap * t).exp()) / (2.0 * kap)
        }
    }

    fn sigma(&self, t: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        if self.drift_free_state {
            sig * (kap * t).exp()
        } else {
            sig
        }
    }

    fn sigma_parameter(&self) -> Real {
        self.direct(0, self.sigma.params().as_slice()[0])
    }

    fn kappa_parameter(&self) -> Real {
        self.direct(1, self.kappa.params().as_slice()[0])
    }

    fn a(&self, t: Time) -> Real {
        self.a_helper.y(t)
    }

    fn v_t_t(&self, t: Time, maturity: Time) -> Real {
        let sig = self.sigma_parameter();
        let kap = self.kappa_parameter();
        let season = self.m(maturity);
        if kap.abs() < QL_EPSILON {
            sig * sig * season * season * (maturity - t)
        } else {
            sig * sig * season * season * (1.0 - (-2.0 * kap * (maturity - t)).exp()) / (2.0 * kap)
        }
    }

    fn price_curve(&self) -> &Arc<dyn PriceTermStructure> {
        &self.price_curve
    }

    fn fx_spot_today(&self) -> &Arc<dyn Quote> {
        &self.fx_spot_today
    }

    fn drift_free_state(&self) -> bool {
        self.drift_free_state
    }

    fn clone_box(&self) -> Box<dyn CommoditySchwartzParametrization> {
        Box::new(self.clone())
    }
}

/// Standalone 1-D stochastic process for the Schwartz commodity state variable
/// (`QuantExt::CommoditySchwartzStateProcess`).
#[derive(Debug)]
pub struct CommoditySchwartzStateProcess {
    parametrization: Box<dyn CommoditySchwartzParametrization>,
    discretization: CommoditySchwartzDiscretization,
}

impl CommoditySchwartzStateProcess {
    /// Creates a Schwartz commodity state process.
    pub fn new(
        parametrization: Box<dyn CommoditySchwartzParametrization>,
        discretization: CommoditySchwartzDiscretization,
    ) -> Self {
        Self {
            parametrization,
            discretization,
        }
    }
}

impl StochasticProcess1D for CommoditySchwartzStateProcess {
    fn x0(&self) -> Real {
        0.0
    }

    fn drift(&self, _t: Time, x0: Real) -> Real {
        if self.parametrization.drift_free_state() {
            0.0
        } else {
            -x0 * self.parametrization.kappa_parameter()
        }
    }

    fn diffusion(&self, t: Time, _x: Real) -> Real {
        self.parametrization.sigma(t)
    }

    fn expectation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        match self.discretization {
            CommoditySchwartzDiscretization::Euler => {
                x0 + StochasticProcess1D::drift(self, t0, x0) * dt
            }
            CommoditySchwartzDiscretization::Exact => {
                if self.parametrization.drift_free_state() {
                    x0
                } else {
                    x0 * (-self.parametrization.kappa_parameter() * dt).exp()
                }
            }
        }
    }

    fn variance(&self, t0: Time, _x0: Real, dt: Time) -> Real {
        match self.discretization {
            CommoditySchwartzDiscretization::Euler => {
                let sig = self.parametrization.sigma(t0);
                sig * sig * dt
            }
            CommoditySchwartzDiscretization::Exact => {
                if self.parametrization.drift_free_state() {
                    (self.parametrization.variance(t0 + dt) - self.parametrization.variance(t0)).max(0.0)
                } else {
                    let kap = self.parametrization.kappa_parameter();
                    let sig = self.parametrization.sigma_parameter();
                    if kap < QL_EPSILON {
                        sig * sig * dt
                    } else {
                        sig * sig * (1.0 - (-2.0 * kap * dt).exp()) / (2.0 * kap)
                    }
                }
            }
        }
    }

    fn std_deviation(&self, t0: Time, x0: Real, dt: Time) -> Real {
        self.variance(t0, x0, dt).max(0.0).sqrt()
    }
}

impl StochasticProcess for CommoditySchwartzStateProcess {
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

    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        Ok(Array::from_vec(vec![StochasticProcess1D::drift(
            self,
            t,
            x.as_slice()[0],
        )]))
    }

    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        let mut m = Matrix::zeros(1, 1);
        m[(0, 0)] = StochasticProcess1D::diffusion(self, t, x.as_slice()[0]);
        Ok(m)
    }

    fn expectation(&self, t0: Time, x0: &Array, dt: Time) -> Result<Array> {
        Ok(Array::from_vec(vec![StochasticProcess1D::expectation(
            self,
            t0,
            x0.as_slice()[0],
            dt,
        )]))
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
        let x0s = x0.as_slice()[0];
        let mu = StochasticProcess1D::expectation(self, t0, x0s, dt);
        let sd = StochasticProcess1D::std_deviation(self, t0, x0s, dt);
        Ok(Array::from_vec(vec![mu + sd * dw.as_slice()[0]]))
    }
}

/// Schwartz (1997) 1-factor commodity forward model (`QuantExt::CommoditySchwartzModel`).
#[derive(Debug)]
pub struct CommoditySchwartzModel {
    parametrization: Box<dyn CommoditySchwartzParametrization>,
    discretization: CommoditySchwartzDiscretization,
    process: Arc<CommoditySchwartzStateProcess>,
}

impl Clone for CommoditySchwartzModel {
    fn clone(&self) -> Self {
        Self::new(self.parametrization.clone_box(), self.discretization)
    }
}

impl CommoditySchwartzModel {
    /// Creates a Schwartz 1-factor commodity model.
    pub fn new(
        parametrization: Box<dyn CommoditySchwartzParametrization>,
        discretization: CommoditySchwartzDiscretization,
    ) -> Self {
        let process = Arc::new(CommoditySchwartzStateProcess::new(
            parametrization.clone_box(),
            discretization,
        ));
        Self {
            parametrization,
            discretization,
            process,
        }
    }

    /// Model parametrization reference.
    pub fn parametrization(&self) -> &dyn CommoditySchwartzParametrization {
        self.parametrization.as_ref()
    }

    /// Mutable reference to model parametrization.
    pub fn parametrization_mut(&mut self) -> &mut dyn CommoditySchwartzParametrization {
        self.parametrization.as_mut()
    }

    /// Model currency.
    pub fn currency(&self) -> &Currency {
        self.parametrization.currency()
    }

    /// Underlying forward price curve.
    pub fn term_structure(&self) -> &Arc<dyn PriceTermStructure> {
        self.parametrization.price_curve()
    }

    /// State dimension (`1`).
    pub fn n(&self) -> Size {
        1
    }

    /// Brownian factor count (`1`).
    pub fn m(&self) -> Size {
        1
    }

    /// Standalone stochastic process.
    pub fn state_process(&self) -> Arc<dyn StochasticProcess> {
        self.process.clone()
    }

    /// Discretization scheme.
    pub fn discretization(&self) -> CommoditySchwartzDiscretization {
        self.discretization
    }

    /// Evaluates the implied forward commodity price $F(t, T)$ given `state` at time `t`.
    pub fn forward_price(
        &self,
        t: Time,
        maturity: Time,
        state: &Array,
        price_curve: Option<&dyn PriceTermStructure>,
    ) -> Result<Real> {
        ql_require!(
            maturity >= t && t >= 0.0,
            "T ({maturity}) >= t ({t}) >= 0 required in CommoditySchwartzModel::forward_price"
        );
        let f0t = match price_curve {
            Some(c) => c.price_time(maturity)?,
            None => self.parametrization.price_curve().price_time(maturity)?,
        };
        let v_tt = self.parametrization.v_t_t(t, maturity);
        let v_0t = self.parametrization.v_t_t(0.0, maturity);
        let m_t = self.parametrization.m(maturity);
        let k = self.parametrization.kappa_parameter();
        let x = state.as_slice()[0];
        let expo = if self.parametrization.drift_free_state() {
            x * m_t * (-k * maturity).exp() - 0.5 * (v_0t - v_tt)
        } else {
            x * m_t * (-k * (maturity - t)).exp() - 0.5 * (v_0t - v_tt)
        };
        Ok(f0t * expo.exp())
    }

    /// Updates internal parametrization caches.
    pub fn update(&mut self) {
        self.parametrization.update();
        self.process = Arc::new(CommoditySchwartzStateProcess::new(
            self.parametrization.clone_box(),
            self.discretization,
        ));
    }
}
