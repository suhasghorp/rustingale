//! Two-factor additive Gaussian G2++ short-rate model matching
//! `ql/models/shortrate/twofactormodels/g2.{hpp,cpp}`.

use crate::calibration::model::{
    AffineModel, CalibratedModel, CalibratedModelBase, CalibrationResult, ShortRateModel,
    TermStructureConsistentModel,
};
use crate::calibration::parameter::{ConstantParameter, G2FittingParameter, Parameter};
use crate::processes::short_rate::OrnsteinUhlenbeckProcess;
use crate::shortrate::calibration_helpers::{SwapType, SwaptionArguments, SwaptionPricer};
use crate::shortrate::two_factor::{TwoFactorModel, TwoFactorShortRateDynamics};
use rustingale_cashflows::CashFlows;
use rustingale_core::{
    DiscountFactor, OptionType, QlError, Rate, Real, Result, Size, Time, ql_require,
};
use rustingale_math::Array;
use rustingale_math::distributions::CumulativeNormalDistribution;
use rustingale_math::integrals::{Integrator, SegmentIntegral};
use rustingale_math::optimization::{BoundaryConstraint, Constraint, PositiveConstraint};
use rustingale_math::solvers1d::Brent;
use rustingale_methods::lattices::Lattice;
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::{YieldTermStructure, black_formula};
use rustingale_time::TimeGrid;
use std::f64::consts::PI;
use std::sync::{Arc, PoisonError, RwLock};

/// Short-rate dynamics in the [`G2`] model (`QuantLib::G2::Dynamics`).
#[derive(Debug, Clone)]
pub struct G2Dynamics {
    x_process: Arc<OrnsteinUhlenbeckProcess>,
    y_process: Arc<OrnsteinUhlenbeckProcess>,
    rho: Real,
    fitting: Parameter,
}

impl G2Dynamics {
    /// Creates `G2Dynamics` for fitting parameter `fitting` and parameters `(a, sigma, b, eta, rho)`.
    pub fn new(
        fitting: Parameter,
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
    ) -> Result<Self> {
        let x_process = Arc::new(OrnsteinUhlenbeckProcess::with_defaults(a, sigma)?);
        let y_process = Arc::new(OrnsteinUhlenbeckProcess::with_defaults(b, eta)?);
        Ok(Self {
            x_process,
            y_process,
            rho,
            fitting,
        })
    }
}

impl TwoFactorShortRateDynamics for G2Dynamics {
    fn short_rate(&self, t: Time, x: Real, y: Real) -> Rate {
        self.fitting.value(t) + x + y
    }

    fn x_process(&self) -> Arc<dyn StochasticProcess1D> {
        self.x_process.clone()
    }

    fn y_process(&self) -> Arc<dyn StochasticProcess1D> {
        self.y_process.clone()
    }

    fn correlation(&self) -> Real {
        self.rho
    }
}

struct SwaptionPricingFunction {
    b: Real,
    eta: Real,
    w: Real,
    t_start: Time,
    pay_times: Vec<Time>,
    rate: Rate,
    a_factors: Vec<Real>,
    ba_factors: Vec<Real>,
    bb_factors: Vec<Real>,
    mux: Real,
    muy: Real,
    sigmax: Real,
    sigmay: Real,
    rhoxy: Real,
}

impl SwaptionPricingFunction {
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib::G2::SwaptionPricingFunction"
    )]
    fn new(
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
        w: Real,
        start: Time,
        pay_times: Vec<Time>,
        fixed_rate: Rate,
        model: &G2,
    ) -> Result<Self> {
        let sigmax = sigma * (0.5 * (1.0 - (-2.0 * a * start).exp()) / a).sqrt();
        let sigmay = eta * (0.5 * (1.0 - (-2.0 * b * start).exp()) / b).sqrt();
        let rhoxy =
            rho * eta * sigma * (1.0 - (-(a + b) * start).exp()) / ((a + b) * sigmax * sigmay);

        let temp_a = sigma * sigma / (a * a);
        let mux = -((temp_a + rho * sigma * eta / (a * b)) * (1.0 - (-a * start).exp())
            - 0.5 * temp_a * (1.0 - (-2.0 * a * start).exp())
            - rho * sigma * eta / (b * (a + b)) * (1.0 - (-(b + a) * start).exp()));

        let temp_b = eta * eta / (b * b);
        let muy = -((temp_b + rho * sigma * eta / (a * b)) * (1.0 - (-b * start).exp())
            - 0.5 * temp_b * (1.0 - (-2.0 * b * start).exp())
            - rho * sigma * eta / (a * (a + b)) * (1.0 - (-(b + a) * start).exp()));

        let size = pay_times.len();
        let mut a_factors = Vec::with_capacity(size);
        let mut ba_factors = Vec::with_capacity(size);
        let mut bb_factors = Vec::with_capacity(size);
        for &t_i in &pay_times {
            a_factors.push(model.a_factor(start, t_i)?);
            ba_factors.push(G2::b_factor(a, t_i - start));
            bb_factors.push(G2::b_factor(b, t_i - start));
        }

        Ok(Self {
            b,
            eta,
            w,
            t_start: start,
            pay_times,
            rate: fixed_rate,
            a_factors,
            ba_factors,
            bb_factors,
            mux,
            muy,
            sigmax,
            sigmay,
            rhoxy,
        })
    }

    fn eval(&self, x: Real) -> Result<Real> {
        let _ = (self.b, self.eta);
        let phi = CumulativeNormalDistribution::standard();
        let temp = (x - self.mux) / self.sigmax;
        let txy = (1.0 - self.rhoxy * self.rhoxy).sqrt();
        let size = self.pay_times.len();

        let mut lambda = Vec::with_capacity(size);
        for i in 0..size {
            let tau = if i == 0 {
                self.pay_times[0] - self.t_start
            } else {
                self.pay_times[i] - self.pay_times[i - 1]
            };
            let c = if i == size - 1 {
                1.0 + self.rate * tau
            } else {
                self.rate * tau
            };
            lambda.push(c * self.a_factors[i] * (-self.ba_factors[i] * x).exp());
        }

        let mut solver = Brent::new();
        solver.set_max_evaluations(1000);
        let search_bound = (10.0 * self.sigmay).max(1.0);
        let yb = solver.solve_with_bracket(
            |y| {
                let mut val = 1.0;
                for (&lam, &bb) in lambda.iter().zip(self.bb_factors.iter()) {
                    val -= lam * (-bb * y).exp();
                }
                val
            },
            1e-6,
            0.0,
            -search_bound,
            search_bound,
        )?;

        let h1 = (yb - self.muy) / (self.sigmay * txy)
            - self.rhoxy * (x - self.mux) / (self.sigmax * txy);
        let mut value = phi.value(-self.w * h1);

        for i in 0..size {
            let h2 = h1 + self.bb_factors[i] * self.sigmay * txy;
            let kappa = -self.bb_factors[i]
                * (self.muy - 0.5 * txy * txy * self.sigmay * self.sigmay * self.bb_factors[i]
                    + self.rhoxy * self.sigmay * (x - self.mux) / self.sigmax);
            value -= lambda[i] * kappa.exp() * phi.value(-self.w * h2);
        }

        Ok((-0.5 * temp * temp).exp() * value / (self.sigmax * (2.0 * PI).sqrt()))
    }
}

/// Two-factor additive Gaussian G2++ short-rate model (`QuantLib::G2`):
/// $$r_t = \varphi(t) + x_t + y_t.$$
#[derive(Clone)]
pub struct G2 {
    base: CalibratedModelBase,
    term_structure: Arc<dyn YieldTermStructure>,
    phi: Parameter,
}

impl std::fmt::Debug for G2 {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("G2")
            .field("a", &self.a())
            .field("sigma", &self.sigma())
            .field("b", &self.b())
            .field("eta", &self.eta())
            .field("rho", &self.rho())
            .finish_non_exhaustive()
    }
}

impl G2 {
    /// Creates a `G2` model fitted to `term_structure` with parameters `(a, sigma, b, eta, rho)`.
    pub fn new(
        term_structure: Arc<dyn YieldTermStructure>,
        a: Real,
        sigma: Real,
        b: Real,
        eta: Real,
        rho: Real,
    ) -> Result<Self> {
        let mut base = CalibratedModelBase::new(5);
        base.set_argument(
            0,
            ConstantParameter::with_value(a, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            1,
            ConstantParameter::with_value(sigma, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            2,
            ConstantParameter::with_value(b, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            3,
            ConstantParameter::with_value(eta, Arc::new(PositiveConstraint))?.into_parameter(),
        )?;
        base.set_argument(
            4,
            ConstantParameter::with_value(rho, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
                .into_parameter(),
        )?;
        let phi =
            G2FittingParameter::new(term_structure.clone(), a, sigma, b, eta, rho).into_parameter();
        Ok(Self {
            base,
            term_structure,
            phi,
        })
    }

    /// Creates a `G2` model with QuantLib defaults
    /// (`a = 0.1, sigma = 0.01, b = 0.1, eta = 0.01, rho = -0.75`).
    pub fn with_defaults(term_structure: Arc<dyn YieldTermStructure>) -> Result<Self> {
        Self::new(term_structure, 0.1, 0.01, 0.1, 0.01, -0.75)
    }

    /// Returns parameter $a$.
    #[must_use]
    pub fn a(&self) -> Real {
        self.base.arguments()[0].value(0.0)
    }

    /// Returns parameter $\sigma$.
    #[must_use]
    pub fn sigma(&self) -> Real {
        self.base.arguments()[1].value(0.0)
    }

    /// Returns parameter $b$.
    #[must_use]
    pub fn b(&self) -> Real {
        self.base.arguments()[2].value(0.0)
    }

    /// Returns parameter $\eta$.
    #[must_use]
    pub fn eta(&self) -> Real {
        self.base.arguments()[3].value(0.0)
    }

    /// Returns correlation $\rho$.
    #[must_use]
    pub fn rho(&self) -> Real {
        self.base.arguments()[4].value(0.0)
    }

    /// Evaluates the deterministic term-structure fitting function $\varphi(t)$.
    #[must_use]
    pub fn phi(&self, t: Time) -> Real {
        self.phi.value(t)
    }

    /// Prices a zero-coupon bond given two state factors `(x, y)`.
    pub fn discount_bond_two_factors(
        &self,
        t: Time,
        maturity: Time,
        x: Real,
        y: Real,
    ) -> Result<Real> {
        let a_fac = self.a_factor(t, maturity)?;
        let bx = Self::b_factor(self.a(), maturity - t);
        let by = Self::b_factor(self.b(), maturity - t);
        Ok(a_fac * (-bx * x - by * y).exp())
    }

    /// Prices a European swaption semi-analytically (`QuantLib::G2::swaption`).
    pub fn swaption(
        &self,
        arguments: &SwaptionArguments,
        fixed_rate: Rate,
        range: Real,
        intervals: Size,
    ) -> Result<Real> {
        ql_require!(
            !arguments.floating_reset_dates.is_empty(),
            "swaption has empty floating leg"
        );
        let settlement = self.term_structure.reference_date();
        let day_counter = self.term_structure.day_counter();
        let start = day_counter.year_fraction(settlement, arguments.floating_reset_dates[0]);
        let w = match arguments.swap_type {
            SwapType::Payer => 1.0,
            SwapType::Receiver => -1.0,
        };
        let fixed_pay_times: Vec<Time> = arguments
            .fixed_pay_dates
            .iter()
            .map(|&d| day_counter.year_fraction(settlement, d))
            .collect();

        let func = SwaptionPricingFunction::new(
            self.a(),
            self.sigma(),
            self.b(),
            self.eta(),
            self.rho(),
            w,
            start,
            fixed_pay_times,
            fixed_rate,
            self,
        )?;
        let upper = func.mux + range * func.sigmax;
        let lower = func.mux - range * func.sigmax;
        let integrator = SegmentIntegral::new(intervals)?;
        let integral =
            integrator.integrate(&|x| func.eval(x).unwrap_or(Real::NAN), lower, upper)?;
        Ok(arguments.nominal * w * self.term_structure.discount_time(start, false)? * integral)
    }

    fn v_factor(&self, t: Time) -> Real {
        let a = self.a();
        let b = self.b();
        let expat = (-a * t).exp();
        let expbt = (-b * t).exp();
        let cx = self.sigma() / a;
        let cy = self.eta() / b;
        let valuex = cx * cx * (t + (2.0 * expat - 0.5 * expat * expat - 1.5) / a);
        let valuey = cy * cy * (t + (2.0 * expbt - 0.5 * expbt * expbt - 1.5) / b);
        let value = 2.0
            * self.rho()
            * cx
            * cy
            * (t + (expat - 1.0) / a + (expbt - 1.0) / b - (expat * expbt - 1.0) / (a + b));
        valuex + valuey + value
    }

    fn a_factor(&self, t: Time, maturity: Time) -> Result<Real> {
        let dt = self.term_structure.discount_time(t, false)?;
        let d_mat = self.term_structure.discount_time(maturity, false)?;
        Ok((d_mat / dt)
            * f64::midpoint(
                self.v_factor(maturity - t) - self.v_factor(maturity),
                self.v_factor(t),
            )
            .exp())
    }

    fn b_factor(x: Real, t: Time) -> Real {
        (1.0 - (-x * t).exp()) / x
    }

    fn sigma_p(&self, t: Time, s: Time) -> Real {
        let a = self.a();
        let b = self.b();
        let sigma = self.sigma();
        let eta = self.eta();
        let temp = 1.0 - (-(a + b) * t).exp();
        let temp1 = 1.0 - (-a * (s - t)).exp();
        let temp2 = 1.0 - (-b * (s - t)).exp();
        let a3 = a * a * a;
        let b3 = b * b * b;
        let sigma2 = sigma * sigma;
        let eta2 = eta * eta;
        let value = 0.5 * sigma2 * temp1 * temp1 * (1.0 - (-2.0 * a * t).exp()) / a3
            + 0.5 * eta2 * temp2 * temp2 * (1.0 - (-2.0 * b * t).exp()) / b3
            + 2.0 * self.rho() * sigma * eta / (a * b * (a + b)) * temp1 * temp2 * temp;
        value.max(0.0).sqrt()
    }
}

/// Semi-analytic European swaption pricer on the [`G2`] model
/// (`QuantLib::G2SwaptionEngine`).
///
/// It takes the swap to start on the exercise date. A spread on the floating
/// leg is turned into a lower fixed rate.
#[derive(Debug, Clone)]
pub struct G2SwaptionPricer {
    model: Arc<RwLock<G2>>,
    range: Real,
    intervals: Size,
}

impl G2SwaptionPricer {
    /// A pricer integrating over `range` standard deviations in `intervals`
    /// steps.
    pub const fn new(model: Arc<RwLock<G2>>, range: Real, intervals: Size) -> Self {
        Self {
            model,
            range,
            intervals,
        }
    }
}

impl SwaptionPricer for G2SwaptionPricer {
    fn npv(&self, args: &SwaptionArguments) -> Result<Real> {
        let model = self.model.read().unwrap_or_else(PoisonError::into_inner);
        let curve = model.term_structure.as_ref();
        let first = args.fixed_leg.first().and_then(|cf| cf.as_coupon());
        let coupon =
            first.ok_or_else(|| QlError::InvalidArgument("expected fixed coupon".into()))?;
        let mut fixed_rate = coupon.rate(curve.reference_date())?;
        if args.spread != 0.0 {
            let bps = |leg| {
                CashFlows::npvbps(leg, curve, false, None, None, curve.reference_date())
                    .map(|(_, bps)| bps)
            };
            fixed_rate -= args.spread * (bps(&args.floating_leg)? / bps(&args.fixed_leg)?).abs();
        }
        model.swaption(args, fixed_rate, self.range, self.intervals)
    }
}

impl CalibratedModel for G2 {
    fn params(&self) -> Array {
        self.base.params()
    }

    fn set_params(&mut self, params: &Array) -> Result<()> {
        self.base.set_params_only(params)?;
        self.generate_arguments()
    }

    fn constraint_test(&self, params: &Array) -> bool {
        self.base.constraint_test(params)
    }

    fn constraint(&self) -> Arc<dyn Constraint> {
        self.base.constraint()
    }

    fn generate_arguments(&mut self) -> Result<()> {
        self.phi = G2FittingParameter::new(
            self.term_structure.clone(),
            self.a(),
            self.sigma(),
            self.b(),
            self.eta(),
            self.rho(),
        )
        .into_parameter();
        Ok(())
    }

    fn record_calibration_result(&mut self, result: &CalibrationResult) {
        self.base.record_calibration_result(result);
    }
}

impl TermStructureConsistentModel for G2 {
    fn term_structure(&self) -> &Arc<dyn YieldTermStructure> {
        &self.term_structure
    }
}

impl ShortRateModel for G2 {
    fn tree(&self, grid: &TimeGrid) -> Result<Arc<dyn Lattice>> {
        self.default_two_factor_tree(grid)
    }
}

impl TwoFactorModel for G2 {
    fn dynamics(&self) -> Result<Arc<dyn TwoFactorShortRateDynamics>> {
        Ok(Arc::new(G2Dynamics::new(
            self.phi.clone(),
            self.a(),
            self.sigma(),
            self.b(),
            self.eta(),
            self.rho(),
        )?))
    }
}

impl AffineModel for G2 {
    fn discount(&self, t: Time) -> Result<DiscountFactor> {
        self.term_structure.discount_time(t, false)
    }

    fn discount_bond(&self, now: Time, maturity: Time, factors: &Array) -> Result<Real> {
        ql_require!(
            factors.len() > 1,
            "G2 model needs two factors to compute discount bond"
        );
        self.discount_bond_two_factors(now, maturity, factors[0], factors[1])
    }

    fn discount_bond_option(
        &self,
        option_type: OptionType,
        strike: Real,
        maturity: Time,
        bond_maturity: Time,
    ) -> Result<Real> {
        let v = self.sigma_p(maturity, bond_maturity);
        let f = self.term_structure.discount_time(bond_maturity, false)?;
        let k = self.term_structure.discount_time(maturity, false)? * strike;
        black_formula(option_type, k, f, v, 1.0, 0.0)
    }
}
