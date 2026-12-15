//! Discount curve fitted to a set of bond prices and nonlinear fitting methods matching
//! `ql/termstructures/yield/fittedbonddiscountcurve.{hpp,cpp}` and
//! `ql/termstructures/yield/nonlinearfittingmethods.{hpp,cpp}`.

use crate::bootstrap::BootstrapHelper;
use crate::termstructure::{TermStructureHeader, impl_term_structure_boilerplate};
use crate::yields::yield_term_structure::YieldTermStructure;
use rustingale_core::{
    Compounding, DiscountFactor, Natural, QL_EPSILON, QL_MAX_REAL, QlError, Quote, Rate, Real,
    Result, Size, Time, close_enough, ql_require,
};
use rustingale_math::array::Array;
use rustingale_math::functions::{BSpline, BernsteinPolynomial};
use rustingale_math::interpolations::{CubicInterpolation, CubicNaturalSpline};
use rustingale_math::optimization::{
    Constraint, CostFunction, EndCriteria, EndCriteriaType, NoConstraint, OptimizationMethod,
    Problem, Simplex,
};
use rustingale_math::solvers1d::NewtonSafe;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::{Calendar, Date, DayCounter, Frequency, InterestRate};
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

/// Bond price quote convention (`QuantLib::Bond::Price::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum BondPriceType {
    /// Clean price (excluding accrued interest).
    #[default]
    Clean,
    /// Dirty price (including accrued interest).
    Dirty,
}

/// Single deterministic cash flow in a [`BondCashFlowSchedule`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BondCashFlow {
    /// Cash flow payment date.
    pub payment_date: Date,
    /// Cash flow amount (in currency units matching notional).
    pub amount: Real,
    /// Optional reference period start date (for coupon day-count calculations).
    pub ref_start: Option<Date>,
    /// Optional reference period end date (for coupon day-count calculations).
    pub ref_end: Option<Date>,
}

impl BondCashFlow {
    /// Creates a cash flow without custom reference dates.
    #[must_use]
    pub const fn new(payment_date: Date, amount: Real) -> Self {
        Self {
            payment_date,
            amount,
            ref_start: None,
            ref_end: None,
        }
    }

    /// Creates a coupon cash flow with explicit reference period dates.
    #[must_use]
    pub const fn with_ref_period(
        payment_date: Date,
        amount: Real,
        ref_start: Date,
        ref_end: Date,
    ) -> Self {
        Self {
            payment_date,
            amount,
            ref_start: Some(ref_start),
            ref_end: Some(ref_end),
        }
    }
}

/// Concrete bond cash-flow schedule decoupled from `ql-instruments` so
/// [`FittedBondDiscountCurve`] can evaluate bond dirty/clean prices, YTM, and
/// modified duration directly.
#[derive(Debug, Clone)]
pub struct BondCashFlowSchedule {
    settlement_date: Date,
    maturity_date: Date,
    notional: Real,
    accrued_amount: Real,
    cashflows: Vec<BondCashFlow>,
}

impl BondCashFlowSchedule {
    /// Creates a `BondCashFlowSchedule` from cash flows, settlement date, maturity date,
    /// current notional at settlement, and accrued interest (per 100 face value).
    pub fn new(
        settlement_date: Date,
        maturity_date: Date,
        notional: Real,
        accrued_amount: Real,
        cashflows: Vec<BondCashFlow>,
    ) -> Result<Self> {
        ql_require!(!cashflows.is_empty(), "bond cashflows cannot be empty");
        ql_require!(
            notional > 0.0,
            "bond notional ({notional}) must be positive"
        );
        Ok(Self {
            settlement_date,
            maturity_date,
            notional,
            accrued_amount,
            cashflows,
        })
    }

    /// Creates a zero-coupon bond schedule paying `redemption` (per 100 face) at `maturity_date`.
    pub fn zero_coupon(
        settlement_date: Date,
        maturity_date: Date,
        face_amount: Real,
        redemption: Real,
    ) -> Result<Self> {
        let cf = BondCashFlow::new(maturity_date, face_amount * redemption / 100.0);
        Self::new(settlement_date, maturity_date, face_amount, 0.0, vec![cf])
    }

    /// Returns the bond's settlement date.
    #[inline]
    pub const fn settlement_date(&self) -> Date {
        self.settlement_date
    }

    /// Returns the bond's maturity date.
    #[inline]
    pub const fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    /// Returns the bond's last cash flow date (used as the helper pillar date).
    #[inline]
    pub fn last_cashflow_date(&self) -> Date {
        self.cashflows[self.cashflows.len() - 1].payment_date
    }

    /// Returns the notional at settlement.
    #[inline]
    pub const fn notional(&self) -> Real {
        self.notional
    }

    /// Returns the accrued interest per 100 face value at settlement.
    #[inline]
    pub const fn accrued_amount(&self) -> Real {
        self.accrued_amount
    }

    /// Returns the bond cash flows.
    #[inline]
    pub fn cashflows(&self) -> &[BondCashFlow] {
        &self.cashflows
    }

    /// Returns `true` if the bond has at least one cash flow strictly after `settlement_date`.
    pub fn is_tradable(&self, settlement_date: Date) -> bool {
        self.notional > 0.0
            && self
                .cashflows
                .iter()
                .any(|cf| cf.payment_date > settlement_date)
    }

    /// Computes the implied dirty price (per 100 face) using `curve`.
    pub fn dirty_price(&self, curve: &dyn YieldTermStructure) -> Result<Real> {
        let extrap = curve.allows_extrapolation();
        let sett_df = curve.discount(self.settlement_date, extrap)?;
        let mut npv = 0.0;
        for cf in &self.cashflows {
            if cf.payment_date > self.settlement_date {
                npv += cf.amount * curve.discount(cf.payment_date, extrap)?;
            }
        }
        Ok((npv / sett_df) * 100.0 / self.notional)
    }

    /// Computes the implied clean price (per 100 face) using `curve`.
    pub fn clean_price(&self, curve: &dyn YieldTermStructure) -> Result<Real> {
        Ok(self.dirty_price(curve)? - self.accrued_amount)
    }

    /// Computes the bond's implied price of type `price_type` using `curve`.
    pub fn price(&self, curve: &dyn YieldTermStructure, price_type: BondPriceType) -> Result<Real> {
        match price_type {
            BondPriceType::Clean => self.clean_price(curve),
            BondPriceType::Dirty => self.dirty_price(curve),
        }
    }

    /// Computes the bond's yield-to-maturity and modified duration under `yield_dc`,
    /// `Compounding::Compounded`, `Frequency::Annual`, matching `BondFunctions::yield`
    /// and `BondFunctions::duration(Duration::Modified)`.
    pub fn ytm_and_modified_duration(
        &self,
        quoted_price: Real,
        price_type: BondPriceType,
        yield_dc: &DayCounter,
    ) -> Result<(Rate, Time)> {
        let dirty = match price_type {
            BondPriceType::Clean => quoted_price + self.accrued_amount,
            BondPriceType::Dirty => quoted_price,
        };
        let target_npv = dirty * self.notional / 100.0;

        let active: Vec<(Real, Time, bool)> = self.collect_active_flows(yield_dc);
        ql_require!(!active.is_empty(), "no cashflows to compute bond yield");

        let mut solver = NewtonSafe::new();
        solver.set_max_evaluations(100);
        let ytm = solver.solve_with_step(
            (
                |y: Real| Self::irr_eval(&active, yield_dc, y).0 - target_npv,
                |y: Real| Self::irr_eval(&active, yield_dc, y).1,
            ),
            1e-10,
            0.05,
            0.005,
        )?;
        // Note: `irr_eval` returns `(p, dp_dy)`, so for `f(y) = target_npv - p(y)`,
        // `f' = -dp_dy`. Check: `solve_with_step` solves `f(y) = p(y) - target_npv = 0`
        // whose derivative is `dp_dy`.

        let mod_dur = self.modified_duration_at_yield(ytm, yield_dc)?;
        Ok((ytm, mod_dur))
    }

    fn collect_active_flows(&self, dc: &DayCounter) -> Vec<(Real, Time, bool)> {
        let mut out = Vec::new();
        let mut last_date = self.settlement_date;
        for (i, cf) in self.cashflows.iter().enumerate() {
            if cf.payment_date <= self.settlement_date {
                continue;
            }
            let d = cf.payment_date;
            let (ref_start, ref_end) = (
                Some(cf.ref_start.unwrap_or(last_date)),
                Some(cf.ref_end.unwrap_or(d)),
            );
            if i > 0 && d < last_date {
                let dt_npv = dc.year_fraction_with_ref(self.settlement_date, d, ref_start, ref_end);
                out.push((cf.amount, dt_npv, true));
            } else {
                let dt = dc.year_fraction_with_ref(last_date, d, ref_start, ref_end);
                out.push((cf.amount, dt, false));
                last_date = d;
            }
        }
        out
    }

    fn irr_eval(flows: &[(Real, Time, bool)], dc: &DayCounter, y: Rate) -> (Real, Real) {
        let Ok(ir) = InterestRate::new(y, dc.clone(), Compounding::Compounded, Frequency::Annual)
        else {
            return (Real::NAN, 0.0);
        };
        let mut p = 0.0;
        let mut dp = 0.0;
        let mut discount = 1.0;
        let mut d_discount = 0.0;
        for &(amount, dt, from_npv) in flows {
            let Ok(b) = ir.discount_factor(dt) else {
                return (Real::NAN, 0.0);
            };
            let Ok(db) = ir.discount_factor_first_derivative(dt) else {
                return (Real::NAN, 0.0);
            };
            if from_npv {
                p += amount * b;
                dp += amount * db;
            } else {
                d_discount = d_discount * b + discount * db;
                discount *= b;
                p += amount * discount;
                dp += amount * d_discount;
            }
        }
        (p, dp)
    }

    fn modified_duration_at_yield(&self, ytm: Rate, dc: &DayCounter) -> Result<Time> {
        let ir = InterestRate::new(ytm, dc.clone(), Compounding::Compounded, Frequency::Annual)?;
        let mut p = 0.0;
        let mut dp_dy = 0.0;
        let mut discount = 1.0;
        let mut d_discount = 0.0;
        let mut last_date = self.settlement_date;

        for (i, cf) in self.cashflows.iter().enumerate() {
            if cf.payment_date <= self.settlement_date || cf.amount == 0.0 {
                continue;
            }
            let d = cf.payment_date;
            let (ref_start, ref_end) = (
                Some(cf.ref_start.unwrap_or(last_date)),
                Some(cf.ref_end.unwrap_or(d)),
            );
            if i > 0 && d < last_date {
                let dt_npv = dc.year_fraction_with_ref(self.settlement_date, d, ref_start, ref_end);
                let b = ir.discount_factor(dt_npv)?;
                let db = ir.discount_factor_first_derivative(dt_npv)?;
                p += cf.amount * b;
                dp_dy += cf.amount * db;
                continue;
            }
            let dt = dc.year_fraction_with_ref(last_date, d, ref_start, ref_end);
            let b = ir.discount_factor(dt)?;
            let db = ir.discount_factor_first_derivative(dt)?;
            d_discount = d_discount * b + discount * db;
            discount *= b;
            p += cf.amount * discount;
            dp_dy += cf.amount * d_discount;
            last_date = d;
        }
        Ok(if p == 0.0 { 0.0 } else { -dp_dy / p })
    }
}

/// Helper trait for bonds used inside [`FittedBondDiscountCurve`].
pub trait FittedBondHelper: BootstrapHelper<dyn YieldTermStructure> {
    /// Returns the bond price quote convention (`Clean` or `Dirty`).
    fn price_type(&self) -> BondPriceType;

    /// Returns the underlying bond cash-flow schedule.
    fn schedule(&self) -> &BondCashFlowSchedule;
}

/// Concrete bond bootstrap helper backed by [`BondCashFlowSchedule`]
/// (`QuantLib::BondHelper`).
#[derive(Clone)]
pub struct BondHelper {
    quote: Arc<dyn Quote>,
    schedule: BondCashFlowSchedule,
    price_type: BondPriceType,
    earliest_date: Date,
    pillar_date: Date,
}

impl std::fmt::Debug for BondHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BondHelper")
            .field("price_type", &self.price_type)
            .field("earliest_date", &self.earliest_date)
            .field("pillar_date", &self.pillar_date)
            .finish_non_exhaustive()
    }
}

impl BondHelper {
    /// Creates a `BondHelper` for a bond `schedule` and market `price` quote.
    pub fn new(
        price: Arc<dyn Quote>,
        schedule: BondCashFlowSchedule,
        price_type: BondPriceType,
    ) -> Result<Self> {
        let sett = schedule.settlement_date();
        let earliest_date = schedule
            .cashflows()
            .iter()
            .map(|cf| cf.payment_date)
            .find(|&d| d > sett)
            .unwrap_or_else(|| schedule.last_cashflow_date());
        let pillar_date = schedule.last_cashflow_date();
        Ok(Self {
            quote: price,
            schedule,
            price_type,
            earliest_date,
            pillar_date,
        })
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for BondHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        self.schedule.price(ts, self.price_type)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn maturity_date(&self) -> Date {
        self.schedule.maturity_date()
    }

    fn latest_relevant_date(&self) -> Date {
        self.pillar_date
    }

    fn pillar_date(&self) -> Date {
        self.pillar_date
    }
}

impl FittedBondHelper for BondHelper {
    fn price_type(&self) -> BondPriceType {
        self.price_type
    }

    fn schedule(&self) -> &BondCashFlowSchedule {
        &self.schedule
    }
}

/// Shared configuration stored by all [`BondFittingMethod`] implementations.
#[derive(Clone)]
pub struct BondFittingConfig {
    /// Whether $d(0) = 1$ is enforced automatically.
    pub constrain_at_zero: bool,
    /// Optional explicit per-bond weights (empty means inverse-duration weighting).
    pub weights: Array,
    /// Optional L2 regularization weights around the initial guess.
    pub l2: Array,
    /// Lower cutoff time below which flat-forward extrapolation is applied.
    pub min_cutoff_time: Real,
    /// Upper cutoff time above which flat-forward extrapolation is applied.
    pub max_cutoff_time: Real,
    /// Parameter constraint (defaults to [`NoConstraint`]).
    pub constraint: Arc<dyn Constraint>,
    /// Optional custom optimization method (defaults to [`Simplex`]).
    pub optimization_method: Option<Arc<Mutex<Box<dyn OptimizationMethod>>>>,
}

impl std::fmt::Debug for BondFittingConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BondFittingConfig")
            .field("constrain_at_zero", &self.constrain_at_zero)
            .field("weights", &self.weights)
            .field("l2", &self.l2)
            .field("min_cutoff_time", &self.min_cutoff_time)
            .field("max_cutoff_time", &self.max_cutoff_time)
            .field("has_custom_optimizer", &self.optimization_method.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for BondFittingConfig {
    fn default() -> Self {
        Self {
            constrain_at_zero: true,
            weights: Array::default(),
            l2: Array::default(),
            min_cutoff_time: 0.0,
            max_cutoff_time: QL_MAX_REAL,
            constraint: Arc::new(NoConstraint),
            optimization_method: None,
        }
    }
}

impl BondFittingConfig {
    /// Creates a `BondFittingConfig` with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets whether $d(0) = 1$ is enforced.
    #[must_use]
    pub const fn with_constrain_at_zero(mut self, constrain: bool) -> Self {
        self.constrain_at_zero = constrain;
        self
    }

    /// Sets explicit per-bond weights.
    #[must_use]
    pub fn with_weights(mut self, weights: Array) -> Self {
        self.weights = weights;
        self
    }

    /// Sets per-parameter L2 regularization penalties.
    #[must_use]
    pub fn with_l2(mut self, l2: Array) -> Self {
        self.l2 = l2;
        self
    }

    /// Sets cutoff times `[min_cutoff_time, max_cutoff_time]` for flat-forward extrapolation.
    #[must_use]
    pub const fn with_cutoff_times(mut self, min_cutoff_time: Real, max_cutoff_time: Real) -> Self {
        self.min_cutoff_time = min_cutoff_time;
        self.max_cutoff_time = max_cutoff_time;
        self
    }

    /// Sets the parameter [`Constraint`].
    #[must_use]
    pub fn with_constraint<C: Constraint + 'static>(mut self, constraint: C) -> Self {
        self.constraint = Arc::new(constraint);
        self
    }

    /// Sets a custom [`OptimizationMethod`].
    #[must_use]
    pub fn with_optimization_method<M: OptimizationMethod + 'static>(mut self, method: M) -> Self {
        self.optimization_method = Some(Arc::new(Mutex::new(Box::new(method))));
        self
    }
}

/// Parametric discount-function fitting method trait
/// (`QuantLib::FittedBondDiscountCurve::FittingMethod`).
pub trait BondFittingMethod: Send + Sync {
    /// Number of free optimization parameters.
    fn size(&self) -> Size;

    /// Evaluates the raw parametric discount factor $d(t)$ at parameter vector `x`.
    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor>;

    /// Returns the shared fitting configuration.
    fn config(&self) -> &BondFittingConfig;

    /// Optional hook called prior to optimization (used by [`SpreadFittingMethod`]).
    fn init(&mut self, _curve_ref_date: Date) -> Result<()> {
        Ok(())
    }

    /// Evaluates the cutoff-adjusted discount factor at parameter vector `x` and time `t`.
    fn discount(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        let cfg = self.config();
        if t < cfg.min_cutoff_time {
            let d_min = self.discount_function(x, cfg.min_cutoff_time)?;
            Ok((d_min.ln() / cfg.min_cutoff_time * t).exp())
        } else if t > cfg.max_cutoff_time {
            let d0 = self.discount_function(x, cfg.max_cutoff_time)?;
            let d1 = self.discount_function(x, cfg.max_cutoff_time + 1e-4)?;
            Ok(d0 * ((d1.ln() - d0.ln()) * 1e4 * (t - cfg.max_cutoff_time)).exp())
        } else {
            self.discount_function(x, t)
        }
    }

    /// Evaluates cutoff-adjusted discount factors for all `times` at parameter vector `x`,
    /// writing results into `out` (which must have length `times.len()`).
    fn discounts(&self, x: &Array, times: &[Time], out: &mut [DiscountFactor]) -> Result<()> {
        ql_require!(
            out.len() == times.len(),
            "output length ({}) must match times length ({})",
            out.len(),
            times.len()
        );
        for (dst, &t) in out.iter_mut().zip(times) {
            *dst = self.discount(x, t)?;
        }
        Ok(())
    }

    /// Clones this fitting method into a boxed trait object.
    fn clone_box(&self) -> Box<dyn BondFittingMethod>;
}

/// Applies `min_cutoff_time` / `max_cutoff_time` flat-forward extrapolation across `times`,
/// caching boundary evaluations of `eval_raw` across all elements in the batch.
fn eval_discounts_with_cutoff(
    cfg: &BondFittingConfig,
    times: &[Time],
    out: &mut [DiscountFactor],
    mut eval_raw: impl FnMut(Time) -> Result<DiscountFactor>,
) -> Result<()> {
    ql_require!(
        out.len() == times.len(),
        "output length ({}) must match times length ({})",
        out.len(),
        times.len()
    );
    let mut min_rate: Option<Real> = None;
    let mut max_pair: Option<(DiscountFactor, Real)> = None;
    for (dst, &t) in out.iter_mut().zip(times) {
        if t < cfg.min_cutoff_time {
            let slope = if let Some(r) = min_rate {
                r
            } else {
                let r = eval_raw(cfg.min_cutoff_time)?.ln() / cfg.min_cutoff_time;
                min_rate = Some(r);
                r
            };
            *dst = (slope * t).exp();
        } else if t > cfg.max_cutoff_time {
            let (d0, slope) = if let Some(p) = max_pair {
                p
            } else {
                let d0 = eval_raw(cfg.max_cutoff_time)?;
                let d1 = eval_raw(cfg.max_cutoff_time + 1e-4)?;
                let slope = (d1.ln() - d0.ln()) * 1e4;
                max_pair = Some((d0, slope));
                (d0, slope)
            };
            *dst = d0 * (slope * (t - cfg.max_cutoff_time)).exp();
        } else {
            *dst = eval_raw(t)?;
        }
    }
    Ok(())
}

/// Exponential-splines fitting method (`QuantLib::ExponentialSplinesFitting`).
///
/// Fits $d(t) = \sum_{i=1}^{N} c_i e^{-i \kappa t}$.
#[derive(Debug, Clone)]
pub struct ExponentialSplinesFitting {
    config: BondFittingConfig,
    num_coeffs: Size,
    fixed_kappa: Option<Real>,
}

impl Default for ExponentialSplinesFitting {
    fn default() -> Self {
        Self {
            config: BondFittingConfig::default(),
            num_coeffs: 9,
            fixed_kappa: None,
        }
    }
}

impl ExponentialSplinesFitting {
    /// Creates an `ExponentialSplinesFitting` with default 9 coefficients, free $\kappa$,
    /// and $d(0) = 1$ constraint.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates an `ExponentialSplinesFitting` with explicit parameters.
    pub fn with_params(
        config: BondFittingConfig,
        num_coeffs: Size,
        fixed_kappa: Option<Real>,
    ) -> Result<Self> {
        let n = if config.constrain_at_zero {
            num_coeffs
        } else {
            num_coeffs + 1
        };
        let sz = if fixed_kappa.is_some() {
            n.saturating_sub(1)
        } else {
            n
        };
        ql_require!(sz > 0, "at least 1 unconstrained coefficient required");
        Ok(Self {
            config,
            num_coeffs,
            fixed_kappa,
        })
    }
}

impl BondFittingMethod for ExponentialSplinesFitting {
    fn size(&self) -> Size {
        let n = if self.config.constrain_at_zero {
            self.num_coeffs
        } else {
            self.num_coeffs + 1
        };
        if self.fixed_kappa.is_some() { n - 1 } else { n }
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        let n = self.size();
        ql_require!(
            x.len() == n,
            "ExponentialSplinesFitting parameter size mismatch: expected {n}, got {}",
            x.len()
        );
        let kappa = self.fixed_kappa.unwrap_or(x[n - 1]);
        let mut d = 0.0;
        if self.config.constrain_at_zero {
            let mut coeff = 0.0;
            for i in 0..(n - 1) {
                d += x[i] * (-kappa * ((i + 2) as Real) * t).exp();
                coeff += x[i];
            }
            coeff = 1.0 - coeff;
            d += coeff * (-kappa * t).exp();
        } else {
            for i in 0..(n - 1) {
                d += x[i] * (-kappa * ((i + 1) as Real) * t).exp();
            }
        }
        Ok(d)
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Nelson-Siegel parametric fitting method (`QuantLib::NelsonSiegelFitting`).
#[derive(Debug, Clone, Default)]
pub struct NelsonSiegelFitting {
    config: BondFittingConfig,
}

impl NelsonSiegelFitting {
    /// Creates a `NelsonSiegelFitting` with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `NelsonSiegelFitting` with custom `config` (enforcing `constrain_at_zero = true`).
    #[must_use]
    pub fn with_config(mut config: BondFittingConfig) -> Self {
        config.constrain_at_zero = true;
        Self { config }
    }
}

impl BondFittingMethod for NelsonSiegelFitting {
    fn size(&self) -> Size {
        4
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        ql_require!(
            x.len() == 4,
            "NelsonSiegelFitting expects 4 parameters, got {}",
            x.len()
        );
        let kappa = x[3];
        let zero_rate = x[0]
            + (x[1] + x[2]) * (1.0 - (-kappa * t).exp())
                / ((kappa + QL_EPSILON) * (t + QL_EPSILON))
            - x[2] * (-kappa * t).exp();
        Ok((-zero_rate * t).exp())
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Svensson parametric fitting method (`QuantLib::SvenssonFitting`).
#[derive(Debug, Clone, Default)]
pub struct SvenssonFitting {
    config: BondFittingConfig,
}

impl SvenssonFitting {
    /// Creates a `SvenssonFitting` with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Creates a `SvenssonFitting` with custom `config` (enforcing `constrain_at_zero = true`).
    #[must_use]
    pub fn with_config(mut config: BondFittingConfig) -> Self {
        config.constrain_at_zero = true;
        Self { config }
    }
}

impl BondFittingMethod for SvenssonFitting {
    fn size(&self) -> Size {
        6
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        ql_require!(
            x.len() == 6,
            "SvenssonFitting expects 6 parameters, got {}",
            x.len()
        );
        let kappa = x[4];
        let kappa_1 = x[5];
        let zero_rate = x[0]
            + (x[1] + x[2]) * (1.0 - (-kappa * t).exp())
                / ((kappa + QL_EPSILON) * (t + QL_EPSILON))
            - x[2] * (-kappa * t).exp()
            + x[3]
                * (((1.0 - (-kappa_1 * t).exp()) / ((kappa_1 + QL_EPSILON) * (t + QL_EPSILON)))
                    - (-kappa_1 * t).exp());
        Ok((-zero_rate * t).exp())
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Cubic B-splines fitting method (`QuantLib::CubicBSplinesFitting`).
#[derive(Debug, Clone)]
pub struct CubicBSplinesFitting {
    config: BondFittingConfig,
    splines: BSpline,
    size: Size,
    n_idx: Natural,
    zero_basis: Vec<Real>,
    n_zero: Real,
}

impl CubicBSplinesFitting {
    /// Creates a `CubicBSplinesFitting` from knot vector `knots` (at least 8 knots required).
    pub fn new(knots: &[Time], config: BondFittingConfig) -> Result<Self> {
        ql_require!(knots.len() >= 8, "at least 8 knots are required");
        let splines = BSpline::new(3, (knots.len() - 5) as Natural, knots.to_vec())?;
        let basis_functions = knots.len() - 4;
        let (size, n_idx, zero_basis, n_zero) = if config.constrain_at_zero {
            let n_idx = 1;
            let n_zero = splines.value(n_idx, 0.0)?;
            ql_require!(
                n_zero.abs() > QL_EPSILON,
                "N_th cubic B-spline must be nonzero at t=0"
            );
            let sz = basis_functions - 1;
            let mut zb = Vec::with_capacity(sz);
            for i in 0..sz {
                let basis_idx = if i < n_idx as usize { i } else { i + 1 } as Natural;
                zb.push(splines.value(basis_idx, 0.0)?);
            }
            (sz, n_idx, zb, n_zero)
        } else {
            (basis_functions, 0, Vec::new(), 0.0)
        };
        Ok(Self {
            config,
            splines,
            size,
            n_idx,
            zero_basis,
            n_zero,
        })
    }

    /// Evaluates the `i`-th cubic B-spline basis function at time `t`.
    pub fn basis_function(&self, i: Natural, t: Time) -> Result<Real> {
        self.splines.value(i, t)
    }

    fn coeff_at_zero(&self, x: &Array) -> Real {
        let sum: Real = (0..self.size).map(|i| x[i] * self.zero_basis[i]).sum();
        (1.0 - sum) / self.n_zero
    }

    fn eval_with_coeff(&self, x: &Array, coeff: Option<Real>, t: Time) -> Result<DiscountFactor> {
        let mut d = 0.0;
        if let Some(c) = coeff {
            let n_usize = self.n_idx as usize;
            for i in 0..self.size {
                let basis_idx = if i < n_usize { i } else { i + 1 } as Natural;
                d += x[i] * self.splines.value(basis_idx, t)?;
            }
            d += c * self.splines.value(self.n_idx, t)?;
        } else {
            for i in 0..self.size {
                d += x[i] * self.splines.value(i as Natural, t)?;
            }
        }
        Ok(d)
    }
}

impl BondFittingMethod for CubicBSplinesFitting {
    fn size(&self) -> Size {
        self.size
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        let coeff = self.config.constrain_at_zero.then(|| self.coeff_at_zero(x));
        self.eval_with_coeff(x, coeff, t)
    }

    fn discounts(&self, x: &Array, times: &[Time], out: &mut [DiscountFactor]) -> Result<()> {
        let coeff = self.config.constrain_at_zero.then(|| self.coeff_at_zero(x));
        eval_discounts_with_cutoff(&self.config, times, out, |t| {
            self.eval_with_coeff(x, coeff, t)
        })
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Natural cubic spline discount-factor fitting method (`QuantLib::NaturalCubicFitting`).
#[derive(Debug, Clone)]
pub struct NaturalCubicFitting {
    config: BondFittingConfig,
    knot_times: Vec<Time>,
    size: Size,
}

impl NaturalCubicFitting {
    /// Creates a `NaturalCubicFitting` over `knot_times` (automatically including `0.0`).
    pub fn new(knot_times: &[Time], mut config: BondFittingConfig) -> Result<Self> {
        config.constrain_at_zero = true;
        let mut kt = knot_times.to_vec();
        kt.push(0.0);
        kt.sort_by(Real::total_cmp);
        kt.dedup_by(|a, b| (*a - *b).abs() <= 1e-14);
        ql_require!(
            kt.len() >= 2,
            "NaturalCubicFitting: at least two knot times required"
        );
        for i in 0..(kt.len() - 1) {
            let h = kt[i + 1] - kt[i];
            ql_require!(
                h > 1e-14 && h.is_finite(),
                "NaturalCubicFitting: knot times must be strictly increasing and finite"
            );
        }
        let size = kt.len() - 1;
        Ok(Self {
            config,
            knot_times: kt,
            size,
        })
    }
    fn build_spline(&self, x: &Array) -> Result<CubicInterpolation> {
        let n = self.knot_times.len();
        ql_require!(
            x.len() == self.size,
            "NaturalCubicFitting::discount_function(): parameter size mismatch: expected {}, got {}",
            self.size,
            x.len()
        );
        let mut y = Vec::with_capacity(n);
        y.push(1.0);
        for i in 1..n {
            let val = x[i - 1];
            ql_require!(
                val.is_finite(),
                "NaturalCubicFitting::discount_function(): non-finite nodal value"
            );
            y.push(val);
        }
        CubicNaturalSpline::new(self.knot_times.clone(), y)
    }
}

impl BondFittingMethod for NaturalCubicFitting {
    fn size(&self) -> Size {
        self.size
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        let spline = self.build_spline(x)?;
        let n = self.knot_times.len();
        let clamped_t = t.clamp(self.knot_times[0], self.knot_times[n - 1]);
        spline.value(clamped_t)
    }

    fn discounts(&self, x: &Array, times: &[Time], out: &mut [DiscountFactor]) -> Result<()> {
        let spline = self.build_spline(x)?;
        let n = self.knot_times.len();
        let lo = self.knot_times[0];
        let hi = self.knot_times[n - 1];
        eval_discounts_with_cutoff(&self.config, times, out, |t| spline.value(t.clamp(lo, hi)))
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Simple polynomial fitting method (`QuantLib::SimplePolynomialFitting`).
#[derive(Debug, Clone)]
pub struct SimplePolynomialFitting {
    config: BondFittingConfig,
    size: Size,
}

impl SimplePolynomialFitting {
    /// Creates a `SimplePolynomialFitting` of polynomial `degree`.
    #[must_use]
    pub fn new(degree: Natural, config: BondFittingConfig) -> Self {
        let size = if config.constrain_at_zero {
            degree as Size
        } else {
            degree as Size + 1
        };
        Self { config, size }
    }
}

impl BondFittingMethod for SimplePolynomialFitting {
    fn size(&self) -> Size {
        self.size
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        ql_require!(
            x.len() == self.size,
            "SimplePolynomialFitting parameter size mismatch: expected {}, got {}",
            self.size,
            x.len()
        );
        let mut d = if self.config.constrain_at_zero {
            1.0
        } else {
            0.0
        };
        if self.config.constrain_at_zero {
            for i in 0..self.size {
                let deg = (i + 1) as Natural;
                d += x[i] * BernsteinPolynomial::get(deg, deg, t);
            }
        } else {
            for i in 0..self.size {
                let deg = i as Natural;
                d += x[i] * BernsteinPolynomial::get(deg, deg, t);
            }
        }
        Ok(d)
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Spread fitting method fitting a parametric spread curve over a base
/// [`YieldTermStructure`] (`QuantLib::SpreadFittingMethod`).
pub struct SpreadFittingMethod {
    config: BondFittingConfig,
    method: Box<dyn BondFittingMethod>,
    discounting_curve: Arc<dyn YieldTermStructure>,
    rebase: DiscountFactor,
}

impl std::fmt::Debug for SpreadFittingMethod {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SpreadFittingMethod")
            .field("rebase", &self.rebase)
            .finish_non_exhaustive()
    }
}

impl Clone for SpreadFittingMethod {
    fn clone(&self) -> Self {
        Self {
            config: self.config.clone(),
            method: self.method.clone_box(),
            discounting_curve: Arc::clone(&self.discounting_curve),
            rebase: self.rebase,
        }
    }
}

impl SpreadFittingMethod {
    /// Creates a `SpreadFittingMethod` layering `method` on top of `discounting_curve`.
    #[must_use]
    pub fn new(
        method: Box<dyn BondFittingMethod>,
        discounting_curve: Arc<dyn YieldTermStructure>,
        min_cutoff_time: Real,
        max_cutoff_time: Real,
    ) -> Self {
        let mut config = method.config().clone();
        config.min_cutoff_time = min_cutoff_time;
        config.max_cutoff_time = max_cutoff_time;
        Self {
            config,
            method,
            discounting_curve,
            rebase: 1.0,
        }
    }
}

impl BondFittingMethod for SpreadFittingMethod {
    fn size(&self) -> Size {
        self.method.size()
    }

    fn init(&mut self, curve_ref_date: Date) -> Result<()> {
        if curve_ref_date == self.discounting_curve.reference_date() {
            self.rebase = 1.0;
        } else {
            self.rebase = self.discounting_curve.discount(curve_ref_date, true)?;
        }
        self.method.init(curve_ref_date)
    }

    fn discount_function(&self, x: &Array, t: Time) -> Result<DiscountFactor> {
        Ok(
            self.method.discount(x, t)? * self.discounting_curve.discount_time(t, true)?
                / self.rebase,
        )
    }

    fn discounts(&self, x: &Array, times: &[Time], out: &mut [DiscountFactor]) -> Result<()> {
        ql_require!(
            out.len() == times.len(),
            "output length ({}) must match times length ({})",
            out.len(),
            times.len()
        );
        if times
            .iter()
            .all(|&t| t >= self.config.min_cutoff_time && t <= self.config.max_cutoff_time)
        {
            self.method.discounts(x, times, out)?;
            for (dst, &t) in out.iter_mut().zip(times) {
                *dst = (*dst * self.discounting_curve.discount_time(t, true)?) / self.rebase;
            }
            return Ok(());
        }
        for (dst, &t) in out.iter_mut().zip(times) {
            *dst = self.discount(x, t)?;
        }
        Ok(())
    }

    fn config(&self) -> &BondFittingConfig {
        &self.config
    }

    fn clone_box(&self) -> Box<dyn BondFittingMethod> {
        Box::new(self.clone())
    }
}

/// Diagnostic results produced by [`FittedBondDiscountCurve`].
#[derive(Debug, Clone)]
pub struct FitResults {
    /// Fitted parameter vector.
    pub solution: Array,
    /// Number of cost-function evaluations performed.
    pub number_of_iterations: Size,
    /// Minimum cost value achieved (`None` when constructed directly from precomputed parameters).
    pub minimum_cost_value: Option<Real>,
    /// Optimization termination criterion.
    pub error_code: EndCriteriaType,
    /// Normalized per-bond weights used in the objective.
    pub weights: Array,
    /// L2 regularization weights used in the objective.
    pub l2: Array,
}

/// Configuration for [`FittedBondDiscountCurve`] optimization.
#[derive(Debug, Clone)]
pub struct FittedBondConfig {
    /// Target optimization accuracy (default `1e-10`).
    pub accuracy: Real,
    /// Maximum optimizer evaluations (default `10_000`).
    pub max_evaluations: Size,
    /// Optional initial parameter guess.
    pub guess: Option<Array>,
    /// Characteristic simplex step scale when using default [`Simplex`] (default `1.0`).
    pub simplex_lambda: Real,
    /// Maximum stationary iterations before stopping (default `100`).
    pub max_stationary_state_iterations: Size,
}

impl Default for FittedBondConfig {
    fn default() -> Self {
        Self {
            accuracy: 1.0e-10,
            max_evaluations: 10_000,
            guess: None,
            simplex_lambda: 1.0,
            max_stationary_state_iterations: 100,
        }
    }
}

impl FittedBondConfig {
    /// Creates a `FittedBondConfig` with default settings.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets the target accuracy.
    #[must_use]
    pub const fn with_accuracy(mut self, accuracy: Real) -> Self {
        self.accuracy = accuracy;
        self
    }

    /// Sets the maximum evaluations.
    #[must_use]
    pub const fn with_max_evaluations(mut self, max_evaluations: Size) -> Self {
        self.max_evaluations = max_evaluations;
        self
    }

    /// Sets the initial parameter guess.
    #[must_use]
    pub fn with_guess(mut self, guess: Array) -> Self {
        self.guess = Some(guess);
        self
    }

    /// Sets the simplex characteristic scale $\lambda$.
    #[must_use]
    pub const fn with_simplex_lambda(mut self, lambda: Real) -> Self {
        self.simplex_lambda = lambda;
        self
    }

    /// Sets the maximum stationary iterations.
    #[must_use]
    pub const fn with_max_stationary_state_iterations(mut self, iters: Size) -> Self {
        self.max_stationary_state_iterations = iters;
        self
    }
}

/// Discount curve fitted to a set of bond prices (`QuantLib::FittedBondDiscountCurve`).
pub struct FittedBondDiscountCurve {
    header: TermStructureHeader,
    max_date: Date,
    bond_helpers: Vec<Arc<dyn FittedBondHelper>>,
    fitting_method: Box<dyn BondFittingMethod>,
    config: FittedBondConfig,
    fit_results: FitResults,
}

impl std::fmt::Debug for FittedBondDiscountCurve {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FittedBondDiscountCurve")
            .field("reference_date", &self.header.reference_date())
            .field("max_date", &self.max_date)
            .field("n_bonds", &self.bond_helpers.len())
            .field("fit_results", &self.fit_results)
            .finish_non_exhaustive()
    }
}

impl Clone for FittedBondDiscountCurve {
    fn clone(&self) -> Self {
        Self {
            header: self.header.clone(),
            max_date: self.max_date,
            bond_helpers: self.bond_helpers.clone(),
            fitting_method: self.fitting_method.clone_box(),
            config: self.config.clone(),
            fit_results: self.fit_results.clone(),
        }
    }
}

impl FittedBondDiscountCurve {
    /// Fits a discount curve with a fixed `reference_date`.
    pub fn from_reference_date(
        reference_date: Date,
        bond_helpers: Vec<Arc<dyn FittedBondHelper>>,
        day_counter: DayCounter,
        fitting_method: Box<dyn BondFittingMethod>,
        config: FittedBondConfig,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        Self::fit_with_header(header, bond_helpers, fitting_method, config)
    }

    /// Fits a discount curve computing `reference_date` from `(eval_date, settlement_days, calendar)`.
    pub fn from_settlement_days(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        bond_helpers: Vec<Arc<dyn FittedBondHelper>>,
        day_counter: DayCounter,
        fitting_method: Box<dyn BondFittingMethod>,
        config: FittedBondConfig,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Self::fit_with_header(header, bond_helpers, fitting_method, config)
    }

    /// Creates a non-fitted parametric curve evaluator from precalculated `parameters`
    /// and a fixed `reference_date`.
    pub fn from_parameters(
        reference_date: Date,
        mut fitting_method: Box<dyn BondFittingMethod>,
        parameters: Array,
        max_date: Date,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_reference_date(
            reference_date,
            Calendar::new(NullCalendar::new()),
            day_counter,
        );
        Self::from_parameters_header(&header, &mut *fitting_method, &parameters)?;
        let l2 = fitting_method.config().l2.clone();
        Ok(Self {
            header,
            max_date,
            bond_helpers: Vec::new(),
            fitting_method,
            config: FittedBondConfig {
                max_evaluations: 0,
                guess: Some(parameters.clone()),
                ..FittedBondConfig::default()
            },
            fit_results: FitResults {
                solution: parameters,
                number_of_iterations: 0,
                minimum_cost_value: None,
                error_code: EndCriteriaType::None,
                weights: Array::default(),
                l2,
            },
        })
    }

    /// Creates a non-fitted parametric curve evaluator from precalculated `parameters`
    /// and `(eval_date, settlement_days, calendar)`.
    pub fn from_settlement_days_and_parameters(
        eval_date: Date,
        settlement_days: Natural,
        calendar: Calendar,
        mut fitting_method: Box<dyn BondFittingMethod>,
        parameters: Array,
        max_date: Date,
        day_counter: DayCounter,
    ) -> Result<Self> {
        let header = TermStructureHeader::from_settlement_days(
            eval_date,
            settlement_days,
            calendar,
            day_counter,
        )?;
        Self::from_parameters_header(&header, &mut *fitting_method, &parameters)?;
        let l2 = fitting_method.config().l2.clone();
        Ok(Self {
            header,
            max_date,
            bond_helpers: Vec::new(),
            fitting_method,
            config: FittedBondConfig {
                max_evaluations: 0,
                guess: Some(parameters.clone()),
                ..FittedBondConfig::default()
            },
            fit_results: FitResults {
                solution: parameters,
                number_of_iterations: 0,
                minimum_cost_value: None,
                error_code: EndCriteriaType::None,
                weights: Array::default(),
                l2,
            },
        })
    }

    fn from_parameters_header(
        header: &TermStructureHeader,
        method: &mut dyn BondFittingMethod,
        parameters: &Array,
    ) -> Result<()> {
        ql_require!(
            parameters.len() == method.size(),
            "wrong number of parameters (expected {}, got {})",
            method.size(),
            parameters.len()
        );
        method.init(header.reference_date())?;
        Ok(())
    }

    fn fit_with_header(
        header: TermStructureHeader,
        bond_helpers: Vec<Arc<dyn FittedBondHelper>>,
        mut fitting_method: Box<dyn BondFittingMethod>,
        config: FittedBondConfig,
    ) -> Result<Self> {
        ql_require!(!bond_helpers.is_empty(), "no bond helpers given");

        let ref_date = header.reference_date();
        let mut max_date = Date::min_date();
        for (i, helper) in bond_helpers.iter().enumerate() {
            let sched = helper.schedule();
            ql_require!(
                helper.is_valid_quote(),
                "bond #{} (maturity: {}) has an invalid price quote",
                i + 1,
                sched.maturity_date()
            );
            let bond_sett = sched.settlement_date();
            ql_require!(
                bond_sett >= ref_date,
                "bond #{} settlement date ({bond_sett}) before curve reference date ({ref_date})",
                i + 1
            );
            ql_require!(
                sched.is_tradable(bond_sett),
                "bond #{} non tradable at {bond_sett} settlement date (maturity being {})",
                i + 1,
                sched.maturity_date()
            );
            max_date = max_date.max(helper.pillar_date());
        }

        fitting_method.init(ref_date)?;

        let mut curve = Self {
            header,
            max_date,
            bond_helpers,
            fitting_method,
            config,
            fit_results: FitResults {
                solution: Array::default(),
                number_of_iterations: 0,
                minimum_cost_value: None,
                error_code: EndCriteriaType::None,
                weights: Array::default(),
                l2: Array::default(),
            },
        };
        curve.perform_fit()?;
        Ok(curve)
    }

    /// Re-fits the curve starting from a new initial parameter `guess`.
    pub fn reset_guess(&mut self, guess: Array) -> Result<()> {
        ql_require!(
            guess.is_empty() || guess.len() == self.fitting_method.size(),
            "guess is of wrong size (expected {}, got {})",
            self.fitting_method.size(),
            guess.len()
        );
        self.config.guess = if guess.is_empty() { None } else { Some(guess) };
        self.perform_fit()
    }

    /// Returns the number of bonds used to fit the curve.
    #[inline]
    pub fn number_of_bonds(&self) -> Size {
        self.bond_helpers.len()
    }

    /// Returns the maximum curve date.
    #[inline]
    pub const fn max_date(&self) -> Date {
        self.max_date
    }

    /// Returns the fitting results and diagnostics.
    #[inline]
    pub const fn fit_results(&self) -> &FitResults {
        &self.fit_results
    }

    fn perform_fit(&mut self) -> Result<()> {
        let n = self.bond_helpers.len();
        let yield_dc = self.header.day_counter().clone();
        let cfg = self.fitting_method.config();

        let weights = if cfg.weights.is_empty() {
            let mut w = Vec::with_capacity(n);
            let mut squared_sum = 0.0;
            for helper in &self.bond_helpers {
                let quote_val = helper.quote()?;
                let (_, dur) = helper.schedule().ytm_and_modified_duration(
                    quote_val,
                    helper.price_type(),
                    &yield_dc,
                )?;
                let wi = 1.0 / dur;
                squared_sum += wi * wi;
                w.push(wi);
            }
            let norm = squared_sum.sqrt();
            for wi in &mut w {
                *wi /= norm;
            }
            Array::from_vec(w)
        } else {
            ql_require!(
                cfg.weights.len() == n,
                "given weights ({}) do not cover all bootstrapping helpers ({n})",
                cfg.weights.len()
            );
            cfg.weights.clone()
        };

        let l2 = cfg.l2.clone();
        let size = self.fitting_method.size();
        if !l2.is_empty() {
            ql_require!(
                l2.len() == size,
                "given penalty factors ({}) do not cover all parameters ({size})",
                l2.len()
            );
            ql_require!(
                self.config.guess.as_ref().is_some_and(|g| !g.is_empty()),
                "L2 penalty requires a guess"
            );
        }

        let guess_arr = if let Some(ref g) = self.config.guess {
            ql_require!(
                g.len() == size,
                "wrong size for guess (expected {size}, got {})",
                g.len()
            );
            g.clone()
        } else {
            Array::new(size)
        };

        let end_criteria = EndCriteria::with_all(
            self.config.max_evaluations,
            self.config.max_stationary_state_iterations,
            self.config.accuracy,
            self.config.accuracy,
            self.config.accuracy,
        )?;

        let cost = BondFittingCost::new(
            &self.header,
            self.max_date,
            &self.bond_helpers,
            &*self.fitting_method,
            &weights,
            &l2,
            &guess_arr,
        )?;

        let mut problem = Problem::new(&cost, &*cfg.constraint, guess_arr.clone());
        let error_code = if let Some(ref opt_arc) = cfg.optimization_method {
            let mut opt = opt_arc
                .lock()
                .map_err(|_| QlError::InvalidOperation("optimizer mutex poisoned".into()))?;
            opt.minimize(&mut problem, &end_criteria)?
        } else {
            let mut opt = Simplex::new(self.config.simplex_lambda);
            opt.minimize(&mut problem, &end_criteria)?
        };

        let solution = problem.current_value().clone();
        let iterations = problem.function_evaluation();
        let min_cost = problem.function_value();

        self.config.guess = Some(solution.clone());
        self.fit_results = FitResults {
            solution,
            number_of_iterations: iterations,
            minimum_cost_value: Some(min_cost),
            error_code,
            weights,
            l2,
        };

        Ok(())
    }
}

impl_term_structure_boilerplate!(FittedBondDiscountCurve);

impl YieldTermStructure for FittedBondDiscountCurve {
    fn snapshot(&self) -> Option<Arc<dyn YieldTermStructure>> {
        Some(Arc::new(self.clone()))
    }

    fn discount_impl(&self, t: Time) -> Result<DiscountFactor> {
        self.fitting_method.discount(&self.fit_results.solution, t)
    }
}

struct PreparedBond {
    quote: Real,
    price_type: BondPriceType,
    accrued_amount: Real,
    notional: Real,
    sett_idx: usize,
    flows: Vec<(usize, Real)>,
}

struct BondFittingCost<'a> {
    method: &'a dyn BondFittingMethod,
    unique_times: Vec<Time>,
    bonds: Vec<PreparedBond>,
    weights: &'a Array,
    l2: &'a Array,
    guess: &'a Array,
}

impl<'a> BondFittingCost<'a> {
    fn new(
        header: &TermStructureHeader,
        max_date: Date,
        helpers: &[Arc<dyn FittedBondHelper>],
        method: &'a dyn BondFittingMethod,
        weights: &'a Array,
        l2: &'a Array,
        guess: &'a Array,
    ) -> Result<Self> {
        let dc = header.day_counter();
        let ref_date = header.reference_date();
        let extrap = header.allows_extrapolation();
        let max_time = dc.year_fraction(ref_date, max_date);

        let mut date_to_idx: BTreeMap<Date, usize> = BTreeMap::new();
        let mut unique_times: Vec<Time> = Vec::new();
        let mut index_of = |d: Date| -> Result<usize> {
            if let Some(&idx) = date_to_idx.get(&d) {
                return Ok(idx);
            }
            let t = dc.year_fraction(ref_date, d);
            ql_require!(t >= 0.0, "negative time ({t}) given");
            if !extrap && t > max_time && !close_enough(t, max_time) {
                return Err(QlError::OutOfRange(format!(
                    "time ({t}) is past max curve time ({max_time})"
                )));
            }
            let idx = unique_times.len();
            unique_times.push(t);
            date_to_idx.insert(d, idx);
            Ok(idx)
        };

        let mut bonds = Vec::with_capacity(helpers.len());
        for helper in helpers {
            let sched = helper.schedule();
            let sett_date = sched.settlement_date();
            let sett_idx = index_of(sett_date)?;
            let mut flows = Vec::new();
            for cf in sched.cashflows() {
                if cf.payment_date > sett_date {
                    flows.push((index_of(cf.payment_date)?, cf.amount));
                }
            }
            bonds.push(PreparedBond {
                quote: helper.quote()?,
                price_type: helper.price_type(),
                accrued_amount: sched.accrued_amount(),
                notional: sched.notional(),
                sett_idx,
                flows,
            });
        }

        Ok(Self {
            method,
            unique_times,
            bonds,
            weights,
            l2,
            guess,
        })
    }

    #[inline]
    fn bond_error(bond: &PreparedBond, dfs: &[DiscountFactor]) -> Real {
        let sett_df = dfs[bond.sett_idx];
        let mut npv = 0.0;
        for &(idx, amount) in &bond.flows {
            npv += amount * dfs[idx];
        }
        let dirty = (npv / sett_df) * 100.0 / bond.notional;
        let implied = match bond.price_type {
            BondPriceType::Clean => dirty - bond.accrued_amount,
            BondPriceType::Dirty => dirty,
        };
        bond.quote - implied
    }

    fn with_discounts<T>(&self, x: &Array, f: impl FnOnce(&[DiscountFactor]) -> T) -> Result<T> {
        let len = self.unique_times.len();
        let mut stack_buf = [0.0; 128];
        let mut heap_buf;
        let dfs: &mut [DiscountFactor] = if len <= stack_buf.len() {
            &mut stack_buf[..len]
        } else {
            heap_buf = vec![0.0; len];
            &mut heap_buf
        };
        self.method.discounts(x, &self.unique_times, dfs)?;
        Ok(f(dfs))
    }
}

impl CostFunction for BondFittingCost<'_> {
    fn value(&self, x: &Array) -> Result<Real> {
        self.with_discounts(x, |dfs| {
            let mut sum = 0.0;
            for (i, bond) in self.bonds.iter().enumerate() {
                let weighted = self.weights[i] * Self::bond_error(bond, dfs);
                sum += weighted * weighted;
            }
            for i in 0..self.l2.len() {
                let diff = x[i] - self.guess[i];
                sum += self.l2[i] * diff * diff;
            }
            sum
        })
    }

    fn values(&self, x: &Array) -> Result<Array> {
        let n = self.bonds.len();
        let m = self.l2.len();
        self.with_discounts(x, |dfs| {
            let mut out = Vec::with_capacity(n + m);
            for (i, bond) in self.bonds.iter().enumerate() {
                let weighted = self.weights[i] * Self::bond_error(bond, dfs);
                out.push(weighted * weighted);
            }
            for i in 0..m {
                let diff = x[i] - self.guess[i];
                out.push(self.l2[i] * diff * diff);
            }
            Array::from_vec(out)
        })
    }
}
