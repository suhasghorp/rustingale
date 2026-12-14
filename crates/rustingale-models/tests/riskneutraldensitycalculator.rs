//! Integration tests for risk-neutral terminal probability density calculators
//! (`BsmRndCalculator`, `GbsmRndCalculator`, `CevRndCalculator`,
//! `SquareRootProcessRndCalculator`, `HestonRndCalculator`,
//! `SmileSectionRndCalculator`, `LocalVolRndCalculator`).
//!
//! Ported from `reference/QuantLib/test-suite/riskneutraldensitycalculator.cpp`.

use rustingale_core::constants::M_SQRT2;
use rustingale_core::{
    Compounding, OptionType, QL_EPSILON, QL_MAX_REAL, Quote, Rate, Real, Result, SimpleQuote, Size,
    Time, Volatility,
};
use rustingale_math::Array;
use rustingale_math::distributions::{
    CumulativeNormalDistribution, InverseCumulativeNormal, NormalDistribution,
};
use rustingale_math::integrals::{GaussHermiteIntegration, GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_math::solvers1d::Brent;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, Fdm1dMesher, FdmBackwardSolver, FdmBoundaryConditionSet,
    FdmInnerValueCalculator, FdmLinearOp, FdmLinearOpComposite, FdmLogInnerValue, FdmMesher,
    FdmMesherComposite, FdmSchemeDesc, TripleBandLinearOp, first_derivative_op,
    second_derivative_op,
};
use rustingale_models::equity::{
    AnalyticHestonPricer, ComplexLogFormula, FourierIntegration, HestonModel, HestonOptionPricer,
};
use rustingale_models::processes::{GeneralizedBlackScholesProcess, HestonProcess};
use rustingale_models::rnd::{
    BsmRndCalculator, CevRndCalculator, GbsmRndCalculator, HestonRndCalculator,
    LocalVolRndCalculator, RiskNeutralDensityCalculator, SmileSectionRndCalculator,
    SquareRootProcessRndCalculator,
};
use rustingale_termstructures::TermStructure;
use rustingale_termstructures::black_formula::{black_formula, black_formula_cash_itm_probability};
use rustingale_termstructures::volatility::{
    AtmSmileSection, BlackConstantVol, BlackVolSmileSection, BlackVolTermStructure,
    FlatSmileSection, LocalConstantVol, LocalVolSurface, LocalVolTermStructure, SmileSection,
    SviSmileSection, VolatilityTermStructure, VolatilityType,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Month, Period, TimeGrid, TimeUnit,
};
use std::f64::consts::PI;
use std::sync::{Arc, RwLock};

fn today_date() -> Date {
    Date::new(15, Month::May, 2025).unwrap()
}

fn flat_rate(today: Date, r: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc).unwrap())
}

fn flat_vol(today: Date, v: Volatility, dc: DayCounter) -> Arc<BlackConstantVol> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::from(NullCalendar::new()),
        v,
        dc,
    ))
}

#[derive(Clone)]
struct DumasParametricVolSurface {
    b1: Real,
    b2: Real,
    b3: Real,
    b4: Real,
    b5: Real,
    spot: Arc<dyn Quote>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    calendar: Calendar,
    extrapolate: bool,
}

impl DumasParametricVolSurface {
    #[expect(
        clippy::too_many_arguments,
        reason = "Dumas parametric volatility surface parameters"
    )]
    fn new(
        b1: Real,
        b2: Real,
        b3: Real,
        b4: Real,
        b5: Real,
        spot: Arc<dyn Quote>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            b1,
            b2,
            b3,
            b4,
            b5,
            spot,
            r_ts,
            q_ts,
            calendar: Calendar::from(NullCalendar::new()),
            extrapolate: false,
        }
    }
}

impl Extrapolator for DumasParametricVolSurface {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }
    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }
    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for DumasParametricVolSurface {
    fn day_counter(&self) -> &DayCounter {
        self.r_ts.day_counter()
    }
    fn reference_date(&self) -> Date {
        self.r_ts.reference_date()
    }
    fn max_date(&self) -> Date {
        Date::max_date()
    }
    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for DumasParametricVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }
    fn min_strike(&self) -> Rate {
        0.0
    }
    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for DumasParametricVolSurface {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        let v = self.black_vol_impl(t, strike)?;
        Ok(v * v * t)
    }
    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        if t < QL_EPSILON {
            return Ok(self.b1);
        }
        let fwd = self.spot.value()? * self.q_ts.discount_time(t, false)?
            / self.r_ts.discount_time(t, false)?;
        let mn = (fwd / strike).ln() / t.sqrt();
        Ok(self.b1 + self.b2 * mn + self.b3 * mn * mn + self.b4 * t + self.b5 * mn * t)
    }
}

#[derive(Clone)]
struct NoExceptLocalVolSurface {
    inner: LocalVolSurface,
    overwrite: Volatility,
    calendar: Calendar,
    dc: DayCounter,
    ref_date: Date,
    extrapolate: bool,
}

impl NoExceptLocalVolSurface {
    fn new(
        black_ts: Arc<dyn BlackVolTermStructure>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        spot: Arc<dyn Quote>,
        overwrite: Volatility,
    ) -> Self {
        let dc = black_ts.day_counter().clone();
        let ref_date = black_ts.reference_date();
        let inner = LocalVolSurface::with_quote(black_ts, r_ts, q_ts, spot);
        Self {
            inner,
            overwrite,
            calendar: Calendar::from(NullCalendar::new()),
            dc,
            ref_date,
            extrapolate: false,
        }
    }
}

impl Extrapolator for NoExceptLocalVolSurface {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }
    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }
    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for NoExceptLocalVolSurface {
    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn max_date(&self) -> Date {
        Date::max_date()
    }
    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for NoExceptLocalVolSurface {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }
    fn min_strike(&self) -> Rate {
        0.0
    }
    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl LocalVolTermStructure for NoExceptLocalVolSurface {
    fn local_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        Ok(self
            .inner
            .local_vol_impl(t, strike)
            .unwrap_or(self.overwrite))
    }
}

#[derive(Clone)]
struct HestonBlackVolSurfaceTest {
    model: Arc<RwLock<HestonModel>>,
    pricer: AnalyticHestonPricer,
    dc: DayCounter,
    ref_date: Date,
    calendar: Calendar,
    extrapolate: bool,
}

impl HestonBlackVolSurfaceTest {
    fn new(
        model: Arc<RwLock<HestonModel>>,
        cpx_log: ComplexLogFormula,
        integration: FourierIntegration,
    ) -> Self {
        let g = model.read().unwrap();
        let rf = Arc::clone(g.process().risk_free_rate());
        let dc = rf.day_counter().clone();
        let ref_date = rf.reference_date();
        drop(g);
        let pricer = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            cpx_log,
            integration,
            1.0e-12,
            -0.5,
        )
        .unwrap();
        Self {
            model,
            pricer,
            dc,
            ref_date,
            calendar: Calendar::from(NullCalendar::new()),
            extrapolate: false,
        }
    }
}

impl Extrapolator for HestonBlackVolSurfaceTest {
    fn enable_extrapolation(&mut self) {
        self.extrapolate = true;
    }
    fn disable_extrapolation(&mut self) {
        self.extrapolate = false;
    }
    fn allows_extrapolation(&self) -> bool {
        self.extrapolate
    }
}

impl TermStructure for HestonBlackVolSurfaceTest {
    fn day_counter(&self) -> &DayCounter {
        &self.dc
    }
    fn reference_date(&self) -> Date {
        self.ref_date
    }
    fn max_date(&self) -> Date {
        Date::max_date()
    }
    fn calendar(&self) -> &Calendar {
        &self.calendar
    }
}

impl VolatilityTermStructure for HestonBlackVolSurfaceTest {
    fn business_day_convention(&self) -> BusinessDayConvention {
        BusinessDayConvention::Following
    }
    fn min_strike(&self) -> Rate {
        0.0
    }
    fn max_strike(&self) -> Rate {
        QL_MAX_REAL
    }
}

impl BlackVolTermStructure for HestonBlackVolSurfaceTest {
    fn black_variance_impl(&self, t: Time, strike: Real) -> Result<Real> {
        let v = self.black_vol_impl(t, strike)?;
        Ok(v * v * t)
    }

    fn black_vol_impl(&self, t: Time, strike: Real) -> Result<Volatility> {
        let (dr, dq, spot, theta) = {
            let g = self.model.read().unwrap();
            let p = g.process();
            (
                p.risk_free_rate().discount_time(t, true)?,
                p.dividend_yield().discount_time(t, true)?,
                p.s0().value()?,
                g.theta(),
            )
        };
        let fwd = spot * dq / dr;
        let opt_type = if fwd > strike {
            OptionType::Put
        } else {
            OptionType::Call
        };
        let npv = self.pricer.npv(opt_type, strike, self.ref_date, t)?;
        if npv <= 0.0 {
            return Ok(theta.sqrt());
        }
        let mut solver = Brent::new();
        solver.set_max_evaluations(10_000);
        let guess = theta.sqrt();
        solver.solve_with_step(
            |v| {
                black_formula(opt_type, strike, fwd, v.max(0.0) * t.sqrt(), dr, 0.0)
                    .unwrap_or(Real::NAN)
                    - npv
            },
            QL_EPSILON,
            guess,
            0.01,
        )
    }
}

struct LocalVolBlackScholesBackwardOp {
    mesher: Arc<dyn FdmMesher>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    local_vol: Arc<dyn LocalVolTermStructure>,
    x: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
}

impl LocalVolBlackScholesBackwardOp {
    fn new(
        mesher: Arc<dyn FdmMesher>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        local_vol: Arc<dyn LocalVolTermStructure>,
    ) -> Result<Self> {
        let mut x_vals = Vec::with_capacity(mesher.layout().size());
        for iter in mesher.layout() {
            x_vals.push(mesher.location(&iter, 0).exp());
        }
        let dx_map = first_derivative_op(0, &mesher)?;
        let dxx_map = second_derivative_op(0, &mesher)?;
        let map_t = TripleBandLinearOp::new(0, Arc::clone(&mesher))?;
        Ok(Self {
            mesher,
            r_ts,
            q_ts,
            local_vol,
            x: Array::from_vec(x_vals),
            dx_map,
            dxx_map,
            map_t,
        })
    }
}

impl FdmLinearOp for LocalVolBlackScholesBackwardOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.map_t.apply(r)
    }
    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for LocalVolBlackScholesBackwardOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .r_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .q_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let t_mid = f64::midpoint(t1, t2);
        let n = self.mesher.layout().size();
        let mut v = Array::new(n);
        for iter in self.mesher.layout() {
            let i = iter.index();
            let vol = self.local_vol.local_vol_time(t_mid, self.x[i], true)?;
            v[i] = vol * vol;
        }
        let half_v = &v * 0.5;
        let drift = &(&half_v * -1.0) + (r - q);
        let lhs = self.dxx_map.mult(&half_v)?;
        self.map_t
            .axpyb(&drift, &self.dx_map, &lhs, &Array::from_vec(vec![-r]))
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }
    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == 0 {
            self.map_t.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }
    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == 0 {
            self.map_t.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }
    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(0, r, dt)
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "local-vol FDM test helper matching QuantLib testLocalVolatilityRND setup"
)]
fn price_local_vol_fdm(
    spot: Real,
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    black_vol: &Arc<dyn BlackVolTermStructure>,
    local_vol: &Arc<dyn LocalVolTermStructure>,
    option_type: OptionType,
    strike: Real,
    expiry: Time,
    t_grid: Size,
    x_grid: Size,
) -> Result<Real> {
    let x0 = spot.ln();
    let dr = r_ts.discount_time(expiry, true)?;
    let dq = q_ts.discount_time(expiry, true)?;
    let fwd = spot * dq / dr;
    let norm_inv_eps = InverseCumulativeNormal::standard().value(1.0 - 1.0e-4);
    let sigma_sqrt_t = black_vol.black_vol_time(expiry, strike, true)? * expiry.sqrt();
    let min_s = x0.min(fwd.ln()) - sigma_sqrt_t * norm_inv_eps * 1.5;
    let max_s = x0.max(fwd.ln()) + sigma_sqrt_t * norm_inv_eps * 1.5;
    let c_point = if strike.ln() >= min_s && strike.ln() <= max_s {
        Some((strike.ln(), 0.1))
    } else {
        None
    };

    let mesher_1d: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::single_point(
        min_s, max_s, x_grid, c_point, false,
    )?);
    let mesher = Arc::new(FdmMesherComposite::from_1d(mesher_1d)?);
    let payoff = Arc::new(move |s: Real| match option_type {
        OptionType::Call => (s - strike).max(0.0),
        OptionType::Put => (strike - s).max(0.0),
    });
    let calc = FdmLogInnerValue::new(payoff.clone(), Arc::clone(&mesher) as Arc<dyn FdmMesher>, 0);
    let n = mesher.layout().size();
    let mut rhs = Array::new(n);
    for iter in mesher.layout() {
        let i = iter.index();
        let x_i = mesher.location(&iter, 0);
        let a = match mesher.dminus(&iter, 0) {
            Some(dm) => x_i - 0.5 * dm,
            None => x_i,
        };
        let b = match mesher.dplus(&iter, 0) {
            Some(dp) => x_i + 0.5 * dp,
            None => x_i,
        };
        if b > a && strike.ln() > a && strike.ln() < b {
            let mut sum = 0.0;
            let m = 8_usize;
            let h = (b - a) / m as Real;
            for k in 0..=m {
                let w = if k == 0 || k == m {
                    1.0
                } else if k % 2 == 1 {
                    4.0
                } else {
                    2.0
                };
                sum += w * payoff((a + k as Real * h).exp());
            }
            rhs[i] = (sum * h / 3.0) / (b - a);
        } else {
            rhs[i] = calc.inner_value(&iter, expiry).unwrap();
        }
    }

    let op = LocalVolBlackScholesBackwardOp::new(
        Arc::clone(&mesher) as Arc<dyn FdmMesher>,
        Arc::clone(r_ts),
        Arc::clone(q_ts),
        Arc::clone(local_vol),
    )?;
    let solver = FdmBackwardSolver::new(
        Box::new(op),
        FdmBoundaryConditionSet::default(),
        None,
        FdmSchemeDesc::douglas(),
    );
    solver.rollback(&mut rhs, expiry, 0.0, t_grid, 0)?;

    let spline = rustingale_math::interpolations::CubicNaturalSpline::new(
        mesher.meshers()[0].locations().to_vec(),
        rhs.as_slice().to_vec(),
    )?;
    spline.value(x0)
}

#[test]
fn test_density_against_option_prices() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let s0 = 100.0;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r = 0.075;
    let q = 0.04;
    let v = 0.27;
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());
    let bsm_process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            spot,
            Arc::clone(&q_ts),
            Arc::clone(&r_ts),
            flat_vol(today, v, dc),
        )
        .unwrap(),
    );
    let bsm = BsmRndCalculator::new(bsm_process);
    let tol = 10.0 * QL_EPSILON.sqrt();

    for &t in &[0.5_f64, 1.0, 2.0] {
        let std_dev = v * t.sqrt();
        let df = r_ts.discount_time(t, false).unwrap();
        let fwd = s0 * q_ts.discount_time(t, false).unwrap() / df;

        for &strike in &[75.0_f64, 100.0, 150.0] {
            let xs = strike.ln();
            let calculated_cdf = bsm.cdf(xs, t).unwrap();
            let expected_cdf =
                black_formula_cash_itm_probability(OptionType::Put, strike, fwd, std_dev, 0.0)
                    .unwrap();
            assert!(
                (calculated_cdf - expected_cdf).abs() <= tol,
                "CDF mismatch t={t} k={strike}: calc={calculated_cdf}, exp={expected_cdf}"
            );

            let dk = strike * QL_EPSILON.sqrt();
            let calculated_pdf = bsm.pdf(xs, t).unwrap();
            let p_hi =
                black_formula_cash_itm_probability(OptionType::Put, strike + dk, fwd, std_dev, 0.0)
                    .unwrap();
            let p_lo =
                black_formula_cash_itm_probability(OptionType::Put, strike - dk, fwd, std_dev, 0.0)
                    .unwrap();
            let expected_pdf = strike * (p_hi - p_lo) / (2.0 * dk);
            assert!(
                (calculated_pdf - expected_pdf).abs() <= tol,
                "PDF mismatch t={t} k={strike}: calc={calculated_pdf}, exp={expected_pdf}"
            );
        }
    }
}

#[test]
fn test_bsm_against_heston_rnd() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let s0 = 10.0;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r = 0.155;
    let q = 0.0721;
    let v = 0.27;
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());

    let bsm_process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            Arc::clone(&spot),
            Arc::clone(&q_ts),
            Arc::clone(&r_ts),
            flat_vol(today, v, dc),
        )
        .unwrap(),
    );
    let bsm = BsmRndCalculator::new(bsm_process);
    let heston_process = Arc::new(HestonProcess::new(
        r_ts,
        q_ts,
        spot,
        v * v,
        1.0,
        v * v,
        0.0001,
        -0.75,
    ));
    let heston = HestonRndCalculator::with_params(heston_process, 1.0e-8, 10_000).unwrap();

    for &t in &[0.5, 1.0, 2.0] {
        for &strike in &[7.5_f64, 10.0, 15.0] {
            let xs = strike.ln();
            let pdf_diff = (bsm.pdf(xs, t).unwrap() - heston.pdf(xs, t).unwrap()).abs();
            assert!(pdf_diff <= 1.0e-4, "PDF diff={pdf_diff}");
            let cdf_diff = (bsm.cdf(xs, t).unwrap() - heston.cdf(xs, t).unwrap()).abs();
            assert!(cdf_diff <= 1.0e-4, "CDF diff={cdf_diff}");
        }
        for &prob in &[1.0e-6, 0.01, 0.5, 0.99, 1.0 - 1.0e-6] {
            let inv_diff = (bsm.invcdf(prob, t).unwrap() - heston.invcdf(prob, t).unwrap()).abs();
            assert!(inv_diff <= 1.0e-3, "invCDF diff={inv_diff}");
        }
    }
}

fn adaptive_time_grid(
    max_steps_per_year: Size,
    min_steps_per_year: Size,
    decay: Real,
    end_time: Time,
) -> Vec<Time> {
    let max_dt = 1.0 / max_steps_per_year as Real;
    let min_dt = 1.0 / min_steps_per_year as Real;
    let mut t = 0.0;
    let mut times = vec![0.0];
    while t < end_time {
        let dt = max_dt * (-decay * t).exp() + min_dt * (1.0 - (-decay * t).exp());
        t += dt;
        times.push(end_time.min(t));
    }
    times
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "QuantLib testLocalVolatilityRND PDE & RND integration test"
)]
fn test_local_volatility_rnd() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = Date::new(28, Month::December, 2012).unwrap();
    let r = 0.015;
    let q = 0.025;
    let s0 = 100.0;
    let v = 0.25;

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());

    let time_grid = TimeGrid::new(1.0, 101).unwrap();
    let local_const: Arc<dyn LocalVolTermStructure> =
        Arc::new(LocalConstantVol::new(today, v, dc.clone()));
    let const_vol_calc = LocalVolRndCalculator::with_time_grid(
        Arc::clone(&spot),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        local_const,
        time_grid.clone(),
        201,
        0.1,
        1.0e-6,
        10_000,
        None,
    )
    .unwrap();

    let r_tol = 0.01;
    let a_tol = 0.005;
    let mut t: Time = 0.1;
    while t < 0.99 {
        let std_dev = v * t.sqrt();
        let xm = -0.5 * std_dev * std_dev
            + (s0 * q_ts.discount_time(t, false).unwrap() / r_ts.discount_time(t, false).unwrap())
                .ln();
        let g_pdf = NormalDistribution::new(xm, std_dev).unwrap();
        let g_cdf = CumulativeNormalDistribution::new(xm, std_dev).unwrap();

        let mut x = xm - 3.0 * std_dev;
        while x < xm + 3.0 * std_dev {
            let exp_pdf = g_pdf.value(x);
            let calc_pdf = const_vol_calc.pdf(x, t).unwrap();
            let diff_pdf = (exp_pdf - calc_pdf).abs();
            assert!(
                diff_pdf <= a_tol && diff_pdf / exp_pdf <= r_tol,
                "PDF mismatch t={t} x={x}: calc={calc_pdf} exp={exp_pdf}"
            );

            let exp_cdf = g_cdf.value(x);
            let calc_cdf = const_vol_calc.cdf(x, t).unwrap();
            assert!(
                (exp_cdf - calc_cdf).abs() <= a_tol,
                "CDF mismatch t={t} x={x}: calc={calc_cdf} exp={exp_cdf}"
            );

            let calc_x = const_vol_calc.invcdf(exp_cdf, t).unwrap();
            let diff_x = (x - calc_x).abs();
            assert!(
                diff_x <= a_tol && (x == 0.0 || diff_x / x <= r_tol),
                "invCDF mismatch t={t} x={x}: calc={calc_x}"
            );

            x += 0.05;
        }
        t += 0.015;
    }

    let tl = time_grid[time_grid.len() - 5];
    let xl = const_vol_calc.mesher(tl).unwrap().locations()[0];
    assert!(const_vol_calc.pdf(xl + 0.0001, tl).unwrap() > 0.0);
    assert_eq!(const_vol_calc.pdf(xl - 0.0001, tl).unwrap(), 0.0);

    let (b1, b2, b3, b4, b5) = (0.25, 0.03, 0.005, -0.02, -0.005);
    let dumas_vol: Arc<dyn BlackVolTermStructure> = Arc::new(DumasParametricVolSurface::new(
        b1,
        b2,
        b3,
        b4,
        b5,
        Arc::clone(&spot),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
    ));
    let local_vol: Arc<dyn LocalVolTermStructure> = Arc::new(NoExceptLocalVolSurface::new(
        Arc::clone(&dumas_vol),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        b1,
    ));
    let dumas_grid = TimeGrid::from_mandatory_times(adaptive_time_grid(400, 50, 5.0, 3.0)).unwrap();
    let dumas_calc = LocalVolRndCalculator::with_time_grid(
        Arc::clone(&spot),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&local_vol),
        dumas_grid.clone(),
        401,
        0.1,
        1.0e-8,
        10_000,
        None,
    )
    .unwrap();

    let cal = Calendar::from(NullCalendar::new());
    let maturities = [
        cal.advance_period(
            today,
            Period::new(1, TimeUnit::Weeks),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(1, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(3, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(6, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(12, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(18, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(2, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
        cal.advance_period(
            today,
            Period::new(3, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap(),
    ];
    let strikes = [25.0, 50.0, 95.0, 100.0, 105.0, 150.0, 200.0, 400.0];
    let integrator = GaussLobattoIntegral::with_defaults(10_000, 1.0e-10).unwrap();

    for maturity in maturities {
        let expiry = dc.year_fraction(today, maturity);
        let t_steps = (expiry * 101.0).floor().max(51.0) as Size;
        let tx = dumas_grid[1].max(dumas_grid.closest_time(expiry));
        let mesher = dumas_calc.mesher(tx).unwrap();
        let x_locs = mesher.locations();
        let x_min = x_locs[0];
        let x_max = x_locs[x_locs.len() - 1];
        let df = r_ts.discount_time(expiry, false).unwrap();

        for &strike in &strikes {
            let opt_type = if strike > s0 {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let expected = price_local_vol_fdm(
                s0, &r_ts, &q_ts, &dumas_vol, &local_vol, opt_type, strike, expiry, t_steps, 201,
            )
            .unwrap();
            let calculated = integrator
                .integrate(
                    &|x| {
                        let s = x.exp();
                        let payoff = match opt_type {
                            OptionType::Call => (s - strike).max(0.0),
                            OptionType::Put => (strike - s).max(0.0),
                        };
                        dumas_calc.pdf(x, expiry).unwrap_or(0.0) * payoff
                    },
                    x_min,
                    x_max,
                )
                .unwrap()
                * df;
            let abs_diff = (expected - calculated).abs();
            assert!(
                abs_diff <= 0.5 * a_tol,
                "Dumas option price mismatch exp={expiry} k={strike}: expected={expected}, calc={calculated}, diff={abs_diff}"
            );
        }
    }
}

#[test]
fn test_square_root_process_rnd() {
    let params = [
        (0.17, 1.0, 0.09, 0.5),
        (1.0, 0.6, 0.1, 0.75),
        (0.005, 0.6, 0.1, 0.05),
    ];

    for (v0, kappa, theta, sigma) in params {
        let rnd = SquareRootProcessRndCalculator::new(v0, kappa, theta, sigma).unwrap();
        let t = 0.75;
        let t_infty = 60.0 / kappa;
        let tol = 1.0e-10;
        let integrator = GaussLobattoIntegral::with_defaults(10_000, 0.01 * tol).unwrap();

        let mut v = 1.0e-5;
        while v < 1.0 {
            let cdf_calc = rnd.cdf(v, t).unwrap();
            let cdf_exp = integrator
                .integrate(&|x| rnd.pdf(x, t).unwrap(), 0.0, v)
                .unwrap();
            assert!(
                (cdf_calc - cdf_exp).abs() <= tol,
                "SQRT cdf mismatch v={v}: calc={cdf_calc} exp={cdf_exp}"
            );

            if cdf_exp > 1.0e-6 && cdf_exp < 1.0 - 1.0e-6 {
                let v_calc = rnd.invcdf(cdf_calc, t).unwrap();
                assert!(
                    (v - v_calc).abs() <= tol,
                    "SQRT invcdf roundtrip v={v}: calc={v_calc}"
                );
            }

            let stat_pdf_calc = rnd.pdf(v, t_infty).unwrap();
            let stat_pdf_exp = rnd.stationary_pdf(v).unwrap();
            assert!((stat_pdf_calc - stat_pdf_exp).abs() <= tol);

            let stat_cdf_calc = rnd.cdf(v, t_infty).unwrap();
            let stat_cdf_exp = rnd.stationary_cdf(v).unwrap();
            assert!((stat_cdf_calc - stat_cdf_exp).abs() <= tol);

            v += if v < theta { 0.005 } else { 0.1 };
        }

        let mut q = 1.0e-5;
        while q < 1.0 {
            let stat_inv_calc = rnd.invcdf(q, t_infty).unwrap();
            let stat_inv_exp = rnd.stationary_invcdf(q).unwrap();
            assert!(
                (stat_inv_calc - stat_inv_exp).abs() <= tol,
                "stationary invcdf q={q}: calc={stat_inv_calc} exp={stat_inv_exp}"
            );
            q += 0.001;
        }
    }
}

#[test]
fn test_black_scholes_with_skew() {
    let today = Date::new(3, Month::October, 2016).unwrap();
    let dc = DayCounter::new(Actual365Fixed::new());
    let cal = Calendar::from(NullCalendar::new());
    let maturity_date = cal
        .advance_period(
            today,
            Period::new(3, TimeUnit::Months),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let maturity = dc.year_fraction(today, maturity_date);

    let (r, q, s0, v0, kappa, theta, sigma, rho) = (0.08, 0.03, 100.0, 0.06, 1.0, 0.06, 0.4, -0.75);
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));

    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));
    let heston_model = Arc::new(RwLock::new(
        HestonModel::new(Arc::clone(&heston_process)).unwrap(),
    ));
    let heston_surface: Arc<dyn BlackVolTermStructure> = Arc::new(HestonBlackVolSurfaceTest::new(
        heston_model,
        ComplexLogFormula::AndersenPiterbarg,
        FourierIntegration::DiscreteTrapezoid(128),
    ));

    let time_grid = TimeGrid::new(maturity, 51).unwrap();
    let local_vol: Arc<dyn LocalVolTermStructure> = Arc::new(NoExceptLocalVolSurface::new(
        Arc::clone(&heston_surface),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        theta.sqrt(),
    ));
    let local_vol_calc = LocalVolRndCalculator::with_time_grid(
        Arc::clone(&spot),
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        local_vol,
        time_grid,
        151,
        0.25,
        1.0e-6,
        10_000,
        None,
    )
    .unwrap();
    let heston_calc = HestonRndCalculator::new(heston_process).unwrap();
    let gbsm_calc = GbsmRndCalculator::new(Arc::new(GeneralizedBlackScholesProcess::new(
        spot,
        q_ts,
        r_ts,
        heston_surface,
    )));

    let strikes = [85.0_f64, 75.0, 90.0, 110.0, 125.0, 150.0];
    for &strike in &strikes {
        let log_k = strike.ln();
        let expected_cdf = heston_calc.cdf(log_k, maturity).unwrap();
        let gbsm_cdf = gbsm_calc.cdf(strike, maturity).unwrap();
        assert!(
            (expected_cdf - gbsm_cdf).abs() <= 1.0e-5,
            "GBSM cdf k={strike}: calc={gbsm_cdf} exp={expected_cdf}"
        );
        let lv_cdf = local_vol_calc.cdf(log_k, maturity).unwrap();
        assert!(
            (expected_cdf - lv_cdf).abs() <= 1.0e-3,
            "LocalVol cdf k={strike}: calc={lv_cdf} exp={expected_cdf}"
        );

        let expected_pdf = heston_calc.pdf(log_k, maturity).unwrap() / strike;
        let gbsm_pdf = gbsm_calc.pdf(strike, maturity).unwrap();
        assert!(
            (expected_pdf - gbsm_pdf).abs() <= 1.0e-5,
            "GBSM pdf k={strike}: calc={gbsm_pdf} exp={expected_pdf}"
        );
        let lv_pdf = local_vol_calc.pdf(log_k, maturity).unwrap() / strike;
        assert!(
            (expected_pdf - lv_pdf).abs() <= 1.0e-4,
            "LocalVol pdf k={strike}: calc={lv_pdf} exp={expected_pdf}"
        );
    }

    for &quantile in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        let expected = heston_calc.invcdf(quantile, maturity).unwrap().exp();
        let gbsm_q = gbsm_calc.invcdf(quantile, maturity).unwrap();
        assert!((expected - gbsm_q).abs() <= 1.0e-3);
        let lv_q = local_vol_calc.invcdf(quantile, maturity).unwrap().exp();
        assert!((expected - lv_q).abs() <= 0.2);
    }
}

#[test]
fn test_mass_at_zero_cev_process_rnd() {
    let f0 = 100.0_f64;
    let t = 2.75_f64;
    let params = [(0.1, 1.6), (0.01, 2.0), (10.0, 0.35), (50.0, 0.1)];
    let integrator = GaussLobattoIntegral::with_defaults(1_000, 1.0e-8).unwrap();

    for (alpha, beta) in params {
        let calc = CevRndCalculator::new(f0, alpha, beta).unwrap();
        let ax = 15.0 * t.sqrt() * alpha * f0.powf(beta);
        let mass = integrator
            .integrate(
                &|x| calc.pdf(x, t).unwrap(),
                QL_EPSILON.max(f0 - ax),
                f0 + ax,
            )
            .unwrap()
            + calc.mass_at_zero(t).unwrap();
        assert!(
            (mass - 1.0).abs() <= 1.0e-4,
            "CEV mass at alpha={alpha} beta={beta}: mass={mass}"
        );
    }
}

#[test]
fn test_cev_cdf() {
    let f0 = 2.1;
    let t = 0.75;
    let alpha = 0.1;
    // Matches C++ riskneutraldensitycalculator.cpp loop `for (Size i = 1; i < std::size(betas); ++i)`
    let betas = [0.45_f64, 1.25];
    for &beta in &betas[1..] {
        let calc = CevRndCalculator::new(f0, alpha, beta).unwrap();
        let mut x = 1.3;
        while x < 3.1 {
            let cdf_val = calc.cdf(x, t).unwrap();
            let round_trip = calc.invcdf(cdf_val, t).unwrap();
            assert!(
                (x - round_trip).abs() <= 1.0e-6,
                "CEV round-trip beta={beta} x={x}: got={round_trip}"
            );
            x += 0.1;
        }
    }
}

#[test]
fn test_smile_section_rnd_vs_bsm() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let cal = Calendar::from(NullCalendar::new());
    let maturity = cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let (s0, r, q, v) = (100.0, 0.05, 0.02, 0.20);
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts = flat_rate(today, r, dc.clone());
    let q_ts = flat_rate(today, q, dc.clone());
    let bsm_process = Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            spot,
            Arc::clone(&q_ts),
            Arc::clone(&r_ts),
            flat_vol(today, v, dc.clone()),
        )
        .unwrap(),
    );
    let bsm_rnd = BsmRndCalculator::new(bsm_process);

    let fwd =
        s0 * q_ts.discount(maturity, false).unwrap() / r_ts.discount(maturity, false).unwrap();
    let smile: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            maturity,
            v,
            dc,
            today,
            Some(fwd),
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let t_exp = smile.exercise_time();
    let smile_rnd = SmileSectionRndCalculator::new(smile).unwrap();
    let log_fwd = fwd.ln();
    let tol = 1.0e-3;

    for &offset in &[-0.30, -0.15, 0.0, 0.15, 0.30] {
        let x = log_fwd + offset;
        assert!((bsm_rnd.cdf(x, t_exp).unwrap() - smile_rnd.cdf(x, t_exp).unwrap()).abs() <= tol);
        assert!((bsm_rnd.pdf(x, t_exp).unwrap() - smile_rnd.pdf(x, t_exp).unwrap()).abs() <= tol);
    }
    for &prob in &[0.05, 0.25, 0.5, 0.75, 0.95] {
        assert!(
            (bsm_rnd.invcdf(prob, t_exp).unwrap() - smile_rnd.invcdf(prob, t_exp).unwrap()).abs()
                <= tol
        );
    }
}

#[test]
fn test_smile_section_rnd_quantile_range() {
    let t = 1.0;
    let fwd = 100.0;
    let vol = 0.20;
    let n_std = 1.0;
    let smile: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_time(
            t,
            vol,
            DayCounter::new(Actual365Fixed::new()),
            Some(fwd),
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let rnd = SmileSectionRndCalculator::with_params(smile, 200, n_std).unwrap();
    let phi = CumulativeNormalDistribution::standard();
    let log_mean = fwd.ln() - 0.5 * vol * vol * t;

    for &sign in &[-1.0, 1.0] {
        let prob = phi.value(sign * 2.0 * n_std);
        let calculated = rnd.invcdf_at_exercise(prob).unwrap();
        let expected = log_mean + sign * n_std * vol * t.sqrt();
        assert!((calculated - expected).abs() <= 1.0e-6);
    }
}

#[test]
fn test_smile_section_rnd_low_vol_fat_wings() {
    let svi = [
        -0.712_456_172_5,
        0.221_052_895,
        3.236_501_381_2,
        -0.017_135_235_2,
        -0.054_725_788_6,
    ];
    let fwd = 50.0;
    let n_std = 8.0;
    let smile: Arc<dyn SmileSection> =
        Arc::new(SviSmileSection::from_time(1.0, fwd, &svi).unwrap());
    let rnd = SmileSectionRndCalculator::with_params(smile, 200, n_std).unwrap();
    let phi = CumulativeNormalDistribution::standard();
    let inv_phi = InverseCumulativeNormal::standard();

    let edge = rnd.invcdf_at_exercise(phi.value(-n_std)).unwrap();
    let reached = inv_phi.value(rnd.cdf_at_exercise(edge).unwrap());
    assert!((reached + n_std).abs() <= 1.0e-3);

    let beyond = rnd.invcdf_at_exercise(phi.value(-n_std - 1.0)).unwrap();
    assert!((beyond - edge).abs() <= 1.0e-3);
}

#[test]
fn test_smile_section_rnd_vs_heston() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let cal = Calendar::from(NullCalendar::new());
    let maturity = cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let s0 = 100.0;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts = flat_rate(today, 0.05, dc.clone());
    let q_ts = flat_rate(today, 0.02, dc);

    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        spot,
        0.04,
        1.0,
        0.04,
        0.3,
        -0.5,
    ));
    let heston_model = Arc::new(RwLock::new(
        HestonModel::new(Arc::clone(&heston_process)).unwrap(),
    ));
    let heston_rnd = HestonRndCalculator::new(heston_process).unwrap();

    let heston_surface: Arc<dyn BlackVolTermStructure> = Arc::new(HestonBlackVolSurfaceTest::new(
        heston_model,
        ComplexLogFormula::OptimalCV,
        FourierIntegration::GaussLaguerre(144),
    ));
    let t_exp = heston_surface.time_from_reference(maturity);
    let fwd =
        s0 * q_ts.discount(maturity, false).unwrap() / r_ts.discount(maturity, false).unwrap();
    let slice: Arc<dyn SmileSection> =
        Arc::new(BlackVolSmileSection::from_time(heston_surface, t_exp, true).unwrap());
    let smile: Arc<dyn SmileSection> = Arc::new(AtmSmileSection::new(slice, Some(fwd)));
    let smile_rnd = SmileSectionRndCalculator::new(smile).unwrap();

    let log_fwd = fwd.ln();
    for &offset in &[-0.30, -0.15, 0.0, 0.15, 0.30] {
        let x = log_fwd + offset;
        assert!(
            (heston_rnd.cdf(x, t_exp).unwrap() - smile_rnd.cdf(x, t_exp).unwrap()).abs() <= 5.0e-3
        );
        assert!(
            (heston_rnd.pdf(x, t_exp).unwrap() - smile_rnd.pdf(x, t_exp).unwrap()).abs() <= 1.0e-3
        );
    }
}

#[test]
fn test_smile_section_rnd_missing_atm_level() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let cal = Calendar::from(NullCalendar::new());
    let maturity = cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let smile: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_date(
            maturity,
            0.20,
            dc,
            today,
            None,
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let rnd = SmileSectionRndCalculator::new(smile.clone()).unwrap();
    let t_exp = smile.exercise_time();
    assert!(rnd.invcdf(0.5, t_exp).is_err());
}

#[test]
fn test_smile_section_rnd_martingale() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let cal = Calendar::from(NullCalendar::new());
    let maturity = cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let t_exp = dc.year_fraction(today, maturity);
    let fwd = 50.0;
    let tol = 5.0e-3;

    let gh = GaussHermiteIntegration::new(64, 0.0).unwrap();
    let nodes = gh.x();
    let weights = gh.weights();
    let phi = CumulativeNormalDistribution::standard();

    for &c in &[0.7, 1.0, 1.5, 2.0, 2.5] {
        let svi = [c * c * 0.1125, c * c * 0.10, 0.10, 0.525, 0.0];
        let smile: Arc<dyn SmileSection> =
            Arc::new(SviSmileSection::from_time(t_exp, fwd, &svi).unwrap());
        let rnd = SmileSectionRndCalculator::new(smile).unwrap();

        let mut mean = 0.0;
        for i in 0..gh.order() {
            let x = nodes[i];
            let u = phi.value(M_SQRT2 * x).clamp(QL_EPSILON, 1.0 - QL_EPSILON);
            mean += weights[i] * (-x * x).exp() * rnd.invcdf_at_exercise(u).unwrap().exp();
        }
        mean /= PI.sqrt();
        let rel_err = (mean - fwd).abs() / fwd;
        assert!(
            rel_err <= tol,
            "Martingale c={c}: mean={mean} fwd={fwd} rel_err={rel_err}"
        );
    }
}

#[test]
fn test_smile_section_rnd_left_tail_cdf() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let today = today_date();
    let cal = Calendar::from(NullCalendar::new());
    let maturity = cal
        .advance_period(
            today,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::Following,
            false,
        )
        .unwrap();
    let t_exp = dc.year_fraction(today, maturity);
    let fwd = 50.0;
    let svi = [0.1125, 0.10, 0.10, 0.525, 0.0];

    let flat_vol = 0.20;
    let std_dev = flat_vol * t_exp.sqrt();
    let flat: Arc<dyn SmileSection> = Arc::new(
        FlatSmileSection::from_time(
            t_exp,
            flat_vol,
            dc,
            Some(fwd),
            VolatilityType::ShiftedLognormal,
            0.0,
        )
        .unwrap(),
    );
    let flat_rnd = SmileSectionRndCalculator::new(flat).unwrap();
    let phi = CumulativeNormalDistribution::standard();

    for &n_std in &[2.0, 3.0, 4.0, 5.0, 6.0] {
        let x = fwd.ln() - n_std * std_dev;
        let d2 = (fwd.ln() - x) / std_dev - 0.5 * std_dev;
        let calculated = flat_rnd.cdf(x, t_exp).unwrap();
        let expected = phi.value(-d2);
        assert!(expected > 0.0);
        let rel_err = (calculated - expected).abs() / expected;
        assert!(rel_err <= 1.0e-4);
    }

    let smile: Arc<dyn SmileSection> =
        Arc::new(SviSmileSection::from_time(t_exp, fwd, &svi).unwrap());
    let rnd = SmileSectionRndCalculator::new(smile.clone()).unwrap();
    for &offset in &[-2.0, -3.0, -4.0, -5.0, -6.0] {
        let x = fwd.ln() + offset;
        let k = x.exp();
        let calculated = rnd.cdf(x, t_exp).unwrap();
        let expected = smile
            .digital_option_price(k, OptionType::Put, 1.0, k.abs() * 2.0e-6)
            .unwrap();
        assert!(expected > 0.0);
        let rel_err = (calculated - expected).abs() / expected;
        assert!(rel_err <= 1.0e-6);
    }
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_rnd_calculators_send_sync() {
    assert_send_sync::<BsmRndCalculator>();
    assert_send_sync::<GbsmRndCalculator>();
    assert_send_sync::<CevRndCalculator>();
    assert_send_sync::<SquareRootProcessRndCalculator>();
    assert_send_sync::<HestonRndCalculator>();
    assert_send_sync::<SmileSectionRndCalculator>();
    assert_send_sync::<LocalVolRndCalculator>();
}
