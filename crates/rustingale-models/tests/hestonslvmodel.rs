//! Integration tests for Heston Stochastic Local Volatility models,
//! Fokker–Planck forward operators, and Brownian generators.
//!
//! Ported from `reference/QuantLib/test-suite/hestonslvmodel.cpp`.

use rustingale_core::constants::M_TWOPI;
use rustingale_core::{
    OptionType, QL_EPSILON, Quote, Rate, Real, Result, SimpleQuote, Size, Time, Volatility,
    close_enough,
};
use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::functions::GammaFunction;
use rustingale_math::integrals::{DiscreteSimpsonIntegral, GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::{Bicubic, CubicNaturalSpline, Extrapolator};
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::DirectionIntegers;
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, DouglasScheme, Fdm1dMesher, FdmBoundaryConditionSet,
    FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmScheme, FdmSchemeDesc,
    HundsdorferScheme, ModifiedCraigSneydScheme, Predefined1dMesher, Uniform1dMesher,
};
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::{
    AnalyticHestonPricer, FdmHestonFwdOp, FdmHestonGreensAlgorithm, FdmHestonGreensFct,
    FdmMesherIntegral, FdmSquareRootFwdOp, FdmSquareRootTransform, HestonModel, HestonOptionPricer,
    HestonSlvFdmModel, HestonSlvFokkerPlanckFdmParams, HestonSlvLogEntry, HestonSlvMcModel,
};
use rustingale_models::finitedifferences::FdmBlackScholesFwdOp;
use rustingale_models::marketmodels::{
    BrownianGenerator, BrownianGeneratorFactory, Burley2020SobolBrownianGenerator,
    Burley2020SobolBrownianGeneratorFactory, MtBrownianGenerator, MtBrownianGeneratorFactory,
    SobolBrownianGenerator, SobolBrownianGeneratorFactory, SobolBrownianOrdering,
};
use rustingale_models::processes::{
    GeneralizedBlackScholesProcess, HestonProcess, HestonSLVProcess,
};
use rustingale_models::rnd::{
    FdmLocalVolFwdOp, HestonRndCalculator, RiskNeutralDensityCalculator,
    SquareRootProcessRndCalculator,
};
use rustingale_termstructures::black_formula::{black_formula, black_formula_implied_std_dev};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTermStructure, FixedLocalVolSurface, LocalConstantVol, LocalVolSurface,
    LocalVolTermStructure, NoExceptLocalVolSurface,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::{NullCalendar, Target};
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Month, Period, TimeGrid, TimeUnit};
use std::sync::{Arc, RwLock};

fn flat_rate(today: Date, r: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today, r, dc).unwrap())
}

fn flat_vol(today: Date, v: Volatility, dc: DayCounter) -> Arc<dyn BlackVolTermStructure> {
    Arc::new(BlackConstantVol::new(
        today,
        Calendar::from(NullCalendar::new()),
        v,
        dc,
    ))
}

fn bs_log_mesher(
    size: Size,
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    v_ts: &Arc<dyn BlackVolTermStructure>,
    maturity: Time,
    s0: Real,
    c_point: Option<(Real, Real)>,
) -> Result<Arc<dyn Fdm1dMesher>> {
    let df_r = r_ts.discount_time(maturity, true)?;
    let df_q = q_ts.discount_time(maturity, true)?;
    let fwd = s0 * df_q / df_r;
    let variance = v_ts.black_variance_time(maturity, s0, true)?;
    let std_dev = variance.sqrt().max(1.0e-4);
    let q_eps = InverseCumulativeNormal::standard().value(1.0 - 1.0e-4);
    let mi = s0.ln().min(fwd.ln()) - 1.5 * q_eps * std_dev - 0.5 * variance;
    let ma = s0.ln().max(fwd.ln()) + 1.5 * q_eps * std_dev;
    if let Some((pt, density)) = c_point {
        Ok(Arc::new(Concentrating1dMesher::single_point(
            mi,
            ma,
            size,
            Some((pt.ln(), density)),
            false,
        )?))
    } else {
        Ok(Arc::new(Uniform1dMesher::new(mi, ma, size)?))
    }
}

fn fokker_planck_evolve_1d(
    mesher: &Arc<dyn FdmMesher>,
    op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>>,
    x0: Real,
    maturity: Time,
    t_grid: Size,
) -> Result<Array> {
    let x = mesher.locations(0);
    let x_slice = x.as_slice();
    let mut p = Array::from_elem(x.len(), 0.0);
    let upper_idx = x_slice.partition_point(|&xi| xi <= x0);
    let lower_idx = upper_idx - 1;

    if close_enough(x_slice[upper_idx], x0) {
        let dx = 0.5 * (x_slice[upper_idx + 1] - x_slice[upper_idx - 1]);
        p[upper_idx] = 1.0 / dx;
    } else if close_enough(x_slice[lower_idx], x0) {
        let dx = 0.5 * (x_slice[lower_idx + 1] - x_slice[lower_idx - 1]);
        p[lower_idx] = 1.0 / dx;
    } else {
        let dx = x_slice[upper_idx] - x_slice[lower_idx];
        let lower_p = (x_slice[upper_idx] - x0) / dx;
        let upper_p = (x0 - x_slice[lower_idx]) / dx;
        let lower_dx = 0.5 * (x_slice[lower_idx + 1] - x_slice[lower_idx - 1]);
        let upper_dx = 0.5 * (x_slice[upper_idx + 1] - x_slice[upper_idx - 1]);
        p[lower_idx] = lower_p / lower_dx;
        p[upper_idx] = upper_p / upper_dx;
    }

    let mut evolver = DouglasScheme::new(
        FdmSchemeDesc::douglas().theta,
        op,
        FdmBoundaryConditionSet::default(),
    );
    let dt = maturity / (t_grid as Real);
    evolver.set_step(dt);
    let mut t = dt;
    while t <= maturity + 20.0 * QL_EPSILON {
        evolver.step(&mut p, t)?;
        t += dt;
    }
    Ok(p)
}

fn fokker_planck_price_1d(
    mesher: &Arc<dyn FdmMesher>,
    op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>>,
    option_type: OptionType,
    strike: Real,
    x0: Real,
    maturity: Time,
    t_grid: Size,
) -> Result<Real> {
    let x = mesher.locations(0);
    let x_slice = x.as_slice();
    let p = fokker_planck_evolve_1d(mesher, op, x0, maturity, t_grid)?;

    let mut integrand = Vec::with_capacity(x.len());
    for i in 0..x.len() {
        let s = x_slice[i].exp();
        let pay = match option_type {
            OptionType::Call => (s - strike).max(0.0),
            OptionType::Put => (strike - s).max(0.0),
        };
        integrand.push(pay * p[i]);
    }
    let spline = CubicNaturalSpline::new(x_slice.to_vec(), integrand)?;
    let integral = GaussLobattoIntegral::with_defaults(1_000, 1.0e-6)?.integrate(
        &|z| spline.value_with_extrapolation(z, true).unwrap_or(0.0),
        x_slice[0],
        x_slice[x_slice.len() - 1],
    )?;
    Ok(integral)
}

fn create_smooth_implied_vol(
    todays_date: Date,
    dc: DayCounter,
    cal: Calendar,
) -> Result<(Vec<Real>, Vec<Date>, Arc<BlackVarianceSurface>)> {
    let day_offsets = [13_i32, 41, 75, 165, 256, 345, 524, 703];
    let dates: Vec<Date> = day_offsets
        .iter()
        .map(|&d| todays_date.checked_add_days(d))
        .collect::<Result<Vec<_>>>()?;

    let strikes = vec![
        2.222_222_222,
        11.111_111_11,
        44.444_444_44,
        75.555_555_56,
        80.0,
        84.444_444_44,
        88.888_888_89,
        93.333_333_33,
        97.777_777_78,
        100.0,
        102.222_222_2,
        106.666_666_7,
        111.111_111_1,
        115.555_555_6,
        120.0,
        124.444_444_4,
        166.666_666_7,
        222.222_222_2,
        444.444_444_4,
        666.666_666_7,
    ];

    let v: [Volatility; 160] = [
        1.015_873, 1.015_873, 0.915_873, 0.897_290, 0.796_493, 0.730_914, 0.631_335, 0.568_895,
        0.851_309, 0.821_309, 0.781_309, 0.641_309, 0.635_593, 0.583_653, 0.508_045, 0.463_182,
        0.686_034, 0.630_534, 0.590_534, 0.500_534, 0.448_706, 0.416_661, 0.375_470, 0.353_442,
        0.526_034, 0.482_263, 0.447_713, 0.387_703, 0.355_064, 0.337_438, 0.316_966, 0.306_859,
        0.497_587, 0.464_373, 0.430_764, 0.374_052, 0.344_336, 0.328_607, 0.310_619, 0.301_865,
        0.479_511, 0.446_815, 0.414_194, 0.361_010, 0.334_204, 0.320_301, 0.304_664, 0.297_180,
        0.461_866, 0.429_645, 0.398_092, 0.348_638, 0.324_680, 0.312_512, 0.299_082, 0.292_785,
        0.444_801, 0.413_014, 0.382_634, 0.337_026, 0.315_788, 0.305_239, 0.293_855, 0.288_660,
        0.428_604, 0.397_219, 0.368_109, 0.326_282, 0.307_555, 0.298_483, 0.288_972, 0.284_791,
        0.420_971, 0.389_782, 0.361_317, 0.321_274, 0.303_697, 0.295_302, 0.286_655, 0.282_948,
        0.413_749, 0.382_754, 0.354_917, 0.316_532, 0.300_016, 0.292_251, 0.284_420, 0.281_164,
        0.400_889, 0.370_272, 0.343_525, 0.307_904, 0.293_204, 0.286_549, 0.280_189, 0.277_767,
        0.390_685, 0.360_399, 0.334_344, 0.300_507, 0.287_149, 0.281_380, 0.276_271, 0.274_588,
        0.383_477, 0.353_434, 0.327_580, 0.294_408, 0.281_867, 0.276_746, 0.272_655, 0.271_617,
        0.379_106, 0.349_214, 0.323_160, 0.289_618, 0.277_362, 0.272_641, 0.269_332, 0.268_846,
        0.377_073, 0.347_258, 0.320_776, 0.286_077, 0.273_617, 0.269_057, 0.266_293, 0.266_265,
        0.399_925, 0.369_232, 0.338_895, 0.289_042, 0.265_509, 0.255_589, 0.249_308, 0.249_665,
        0.423_432, 0.406_891, 0.373_720, 0.314_667, 0.281_009, 0.263_281, 0.246_451, 0.242_166,
        0.453_704, 0.453_704, 0.453_704, 0.381_255, 0.334_578, 0.305_527, 0.268_909, 0.251_367,
        0.517_748, 0.517_748, 0.517_748, 0.416_577, 0.364_770, 0.331_595, 0.287_423, 0.264_285,
    ];

    let mut mat = Matrix::zeros(strikes.len(), dates.len());
    for i in 0..strikes.len() {
        for j in 0..dates.len() {
            mat[(i, j)] = v[i * dates.len() + j];
        }
    }
    let mut vol_ts = BlackVarianceSurface::new(
        todays_date,
        cal,
        &dates,
        strikes.clone(),
        &mat,
        dc,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
    )?;
    vol_ts.set_interpolation(&Bicubic)?;
    Ok((strikes, dates, Arc::new(vol_ts)))
}

type MesherAndFwdOp = (
    Arc<dyn FdmMesher>,
    Arc<RwLock<Box<dyn FdmLinearOpComposite>>>,
);

#[test]
fn test_black_scholes_fokker_planck_fwd_equation() -> Result<()> {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let todays_date = Date::new(28, Month::December, 2012)?;
    let maturity_date = todays_date + Period::new(2, TimeUnit::Years);
    let maturity = dc.year_fraction(todays_date, maturity_date);

    let (s0, r, q, v) = (100.0_f64, 0.035, 0.01, 0.35);
    let x0 = s0.ln();
    let (x_grid, t_grid) = (201, 400);

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let q_ts = flat_rate(todays_date, q, dc.clone());
    let r_ts = flat_rate(todays_date, r, dc.clone());
    let v_ts = flat_vol(todays_date, v, dc);
    let process = GeneralizedBlackScholesProcess::new(
        Arc::clone(&spot),
        Arc::clone(&q_ts),
        Arc::clone(&r_ts),
        Arc::clone(&v_ts),
    );

    let grids = [
        ("uniform", None),
        ("concentrated", Some((s0, 0.1))),
        ("shifted", Some((s0 * 1.1, 0.2))),
    ];
    let ops: Vec<(&str, MesherAndFwdOp)> = grids
        .into_iter()
        .map(|(label, c_pt)| {
            let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(bs_log_mesher(
                x_grid, &r_ts, &q_ts, &v_ts, maturity, s0, c_pt,
            )?)?);
            let op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> = Arc::new(RwLock::new(Box::new(
                FdmBlackScholesFwdOp::new(&mesher, &process, s0, 0)?,
            )));
            Ok((label, (mesher, op)))
        })
        .collect::<Result<Vec<_>>>()?;

    let dr = r_ts.discount_time(maturity, true)?;
    let dq = q_ts.discount_time(maturity, true)?;
    let fwd = s0 * dq / dr;
    let std_dev = v * maturity.sqrt();
    let tol = 0.02;

    for strike in [50.0, 80.0, 100.0, 130.0, 150.0] {
        let expected = black_formula(OptionType::Call, strike, fwd, std_dev, 1.0, 0.0)?;
        for (label, (mesher, op)) in &ops {
            let calc = fokker_planck_price_1d(
                mesher,
                Arc::clone(op),
                OptionType::Call,
                strike,
                x0,
                maturity,
                t_grid,
            )?;
            assert!(
                (expected - calc).abs() <= tol,
                "{label} strike={strike}: calc={calc} exp={expected}"
            );
        }
    }
    Ok(())
}

#[test]
fn test_square_root_zero_flow_bc() -> Result<()> {
    let (kappa, theta, sigma, v_0, t) = (1.0, 0.4, 0.8, 0.1, 1.0);
    let vmin = 0.0005;
    let h = 0.0001;
    let expected: [[Real; 5]; 5] = [
        [0.000_548, -0.000_245, -0.005_657, -0.001_167, -0.000_024],
        [-0.000_595, -0.000_701, -0.003_296, -0.000_883, -0.000_691],
        [-0.001_277, -0.001_320, -0.003_128, -0.001_399, -0.001_318],
        [-0.001_979, -0.002_002, -0.003_425, -0.002_047, -0.002_001],
        [-0.002_715, -0.002_730, -0.003_920, -0.002_760, -0.002_730],
    ];
    let rnd = SquareRootProcessRndCalculator::new(v_0, kappa, theta, sigma)?;
    let tol = 0.000_002;

    for (i, exp_row) in expected.iter().enumerate() {
        let v = vmin + (i as Real) * 0.001;
        let pm2 = rnd.pdf(v - 2.0 * h, t)?;
        let pm1 = rnd.pdf(v - h, t)?;
        let p0 = rnd.pdf(v, t)?;
        let p1 = rnd.pdf(v + h, t)?;
        let p2 = rnd.pdf(v + 2.0 * h, t)?;

        let drift = (kappa * (v - theta) + 0.5 * sigma * sigma) * p0;
        let flow_sym2 = sigma * sigma * v / (4.0 * h) * (p1 - pm1) + drift;
        let flow_sym4 = sigma * sigma * v / (24.0 * h) * (-p2 + 8.0 * p1 - 8.0 * pm1 + pm2) + drift;
        let fwd1 = sigma * sigma * v / (2.0 * h) * (p1 - p0) + drift;
        let fwd2 = sigma * sigma * v / (4.0 * h) * (4.0 * p1 - 3.0 * p0 - p2) + drift;
        let fwd3 = sigma * sigma * v / (12.0 * h) * (-p2 + 6.0 * p1 - 3.0 * p0 - 2.0 * pm1) + drift;

        for (col, calc) in [flow_sym2, flow_sym4, fwd1, fwd2, fwd3]
            .into_iter()
            .enumerate()
        {
            assert!(
                (exp_row[col] - calc).abs() <= tol,
                "zero-flow BC ({i}, {col}): calc={calc}, exp={}",
                exp_row[col]
            );
        }
    }
    Ok(())
}

#[test]
fn test_transformed_zero_flow_bc() -> Result<()> {
    let (kappa, theta, sigma, v_grid) = (1.0, 0.4, 2.0, 100);
    let q_min = 0.01;
    let q_max = 0.99;
    let dq = (q_max - q_min) / ((v_grid - 1) as Real);
    let rnd = SquareRootProcessRndCalculator::new(theta, kappa, theta, sigma)?;
    let mut v_pts = Vec::with_capacity(v_grid);
    for i in 0..v_grid {
        v_pts.push(rnd.stationary_invcdf(q_min + (i as Real) * dq)?);
    }
    let mesher = FdmMesherComposite::from_1d(Arc::new(Predefined1dMesher::new(&v_pts)?))?;
    let v = mesher.locations(0);

    let mut p = Array::new(v_grid);
    for i in 0..v.len() {
        p[i] = rnd.stationary_pdf(v[i])?;
    }
    let alpha = 1.0 - 2.0 * kappa * theta / (sigma * sigma);
    let q = &v.powf(alpha) * &p;

    for i in 0..(v_grid / 2) {
        let hm = v[i + 1] - v[i];
        let hp = v[i + 2] - v[i + 1];
        let eta = 1.0 / (hm * (hm + hp) * hp);
        let a = -eta * ((hm + hp) * (hm + hp) - hm * hm);
        let b = eta * (hm + hp) * (hm + hp);
        let c = -eta * hm * hm;
        let df = a * q[i] + b * q[i + 1] + c * q[i + 2];
        let flow = 0.5 * sigma * sigma * v[i] * df + kappa * v[i] * q[i];
        assert!(
            flow.abs() <= 1.0e-6,
            "transformed zero flow i={i}: flow={flow}"
        );
    }
    Ok(())
}

#[test]
fn test_square_root_evolve_with_stationary_density() -> Result<()> {
    let (kappa, theta, v_grid, eps) = (2.5, 0.2, 100, 1.0e-2);
    let mut sigma = 0.2;
    while sigma < 2.01 {
        let alpha = 1.0 - 2.0 * kappa * theta / (sigma * sigma);
        let rnd = SquareRootProcessRndCalculator::new(theta, kappa, theta, sigma)?;
        let v_min = rnd.stationary_invcdf(eps)?;
        let v_max = rnd.stationary_invcdf(1.0 - eps)?;

        let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(Arc::new(
            Uniform1dMesher::new(v_min, v_max, v_grid)?,
        ))?);
        let v = mesher.locations(0);
        let transform = if sigma < 0.75 {
            FdmSquareRootTransform::Plain
        } else {
            FdmSquareRootTransform::Power
        };
        let vq = v.powf(alpha);
        let mut p = Array::new(v_grid);
        for i in 0..v.len() {
            p[i] = rnd.stationary_pdf(v[i])?;
            if transform == FdmSquareRootTransform::Power {
                p[i] *= vq[i];
            }
        }

        let op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> = Arc::new(RwLock::new(Box::new(
            FdmSquareRootFwdOp::new(&mesher, kappa, theta, sigma, 0, transform)?,
        )));
        let dt = 0.01;
        let mut evolver = DouglasScheme::new(0.5, op, FdmBoundaryConditionSet::default());
        evolver.set_step(dt);
        for i in 1..=100_usize {
            evolver.step(&mut p, (i as Real) * dt)?;
        }
        if transform == FdmSquareRootTransform::Power {
            for i in 0..v.len() {
                p[i] /= vq[i];
            }
        }

        let q_vals = &vq * &p;
        let spline = CubicNaturalSpline::new(v.as_slice().to_vec(), q_vals.as_slice().to_vec())?;
        let calc = GaussLobattoIntegral::with_defaults(1_000_000, 1.0e-6)?.integrate(
            &|x| spline.value_with_extrapolation(x, true).unwrap_or(0.0) * x.powf(-alpha),
            v[0],
            v[v.len() - 1],
        )?;
        let expected = 1.0 - 2.0 * eps;
        assert!(
            (calc - expected).abs() <= 0.005,
            "SQRT stationary sigma={sigma}: calc={calc}, exp={expected}"
        );
        sigma += 0.1;
    }
    Ok(())
}

#[test]
fn test_square_root_log_evolve_with_stationary_density() -> Result<()> {
    let (kappa, theta, v_grid, eps) = (2.5, 0.2, 1_000, 1.0e-2);
    let mut sigma = 0.2;
    while sigma < 2.01 {
        let lower_limit = 0.001_f64;
        let rnd = SquareRootProcessRndCalculator::new(theta, kappa, theta, sigma)?;
        let v_min = lower_limit.max(rnd.stationary_invcdf(eps)?);
        let low_eps = eps.max(rnd.stationary_cdf(lower_limit)?);
        let expected = 1.0 - eps - low_eps;
        let v_max = rnd.stationary_invcdf(1.0 - eps)?;

        let mesher_comp = Arc::new(FdmMesherComposite::from_1d(Arc::new(
            Uniform1dMesher::new(v_min.ln(), v_max.ln(), v_grid)?,
        ))?);
        let v = mesher_comp.locations(0);
        let alpha = 2.0 * kappa * theta / (sigma * sigma);
        let beta = alpha / theta;
        let log_gamma_alpha = GammaFunction.log_value(alpha)?;
        let mut p = Array::new(v_grid);
        for i in 0..v.len() {
            let z = v[i];
            p[i] = beta.powf(alpha) * (z * alpha - beta * z.exp() - log_gamma_alpha).exp();
        }

        let mesher_clone = Arc::clone(&mesher_comp);
        let mesher_dyn: Arc<dyn FdmMesher> = mesher_clone;
        let op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
            Arc::new(RwLock::new(Box::new(FdmSquareRootFwdOp::new(
                &mesher_dyn,
                kappa,
                theta,
                sigma,
                0,
                FdmSquareRootTransform::Log,
            )?)));
        let dt = 0.01;
        let mut evolver = DouglasScheme::new(0.5, op, FdmBoundaryConditionSet::default());
        evolver.set_step(dt);
        for i in 1..=100_usize {
            evolver.step(&mut p, (i as Real) * dt)?;
        }

        let calc = FdmMesherIntegral::new(&mesher_comp, |x, f| {
            DiscreteSimpsonIntegral::new().value(x, f)
        })
        .integrate(&p)?;
        assert!(
            (calc - expected).abs() <= 0.005,
            "SQRT Log stationary sigma={sigma}: calc={calc}, exp={expected}"
        );
        sigma += 0.1;
    }
    Ok(())
}

#[test]
fn test_square_root_fokker_planck_fwd_equation() -> Result<()> {
    let (kappa, theta, sigma) = (1.2_f64, 0.4_f64, 0.7_f64);
    let v0 = theta;
    let alpha = 1.0 - 2.0 * kappa * theta / (sigma * sigma);
    let maturity = 1.0;
    let (x_grid, t_grid) = (1_001, 500);
    let vol = sigma * (theta / (2.0 * kappa)).sqrt();
    let upper_bound = theta + 6.0 * vol;
    let lower_bound = 0.0002_f64.max(theta - 6.0 * vol);

    let mesher: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(Arc::new(
        Uniform1dMesher::new(lower_bound, upper_bound, x_grid)?,
    ))?);
    let x = mesher.locations(0);
    let op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
        Arc::new(RwLock::new(Box::new(FdmSquareRootFwdOp::new(
            &mesher,
            kappa,
            theta,
            sigma,
            0,
            FdmSquareRootTransform::Plain,
        )?)));
    let dt = maturity / Real::from(t_grid);
    let n = 5_usize;

    let rnd = SquareRootProcessRndCalculator::new(v0, kappa, theta, sigma)?;
    let mut p = Array::new(x_grid);
    for i in 0..p.len() {
        p[i] = rnd.pdf(x[i], (n as Real) * dt)?;
    }
    let mut q = &x.powf(alpha) * &p;

    let mut evolver = DouglasScheme::new(0.5, op, FdmBoundaryConditionSet::default());
    evolver.set_step(dt);
    let mut t = ((n + 1) as Real) * dt;
    while t <= maturity + 20.0 * QL_EPSILON {
        evolver.step(&mut p, t)?;
        evolver.step(&mut q, t)?;
        t += dt;
    }

    let tol = 0.002;
    for i in 0..x.len() {
        let expected = rnd.pdf(x[i], maturity)?;
        assert!(
            (expected - p[i]).abs() <= tol,
            "SQRT Fokker-Planck x={}: calc={}, exp={expected}",
            x[i],
            p[i]
        );
    }
    Ok(())
}

struct FokkerPlanckFwdCase {
    s0: Real,
    r: Rate,
    q: Rate,
    v0: Real,
    kappa: Real,
    theta: Real,
    rho: Real,
    sigma: Real,
    x_grid: Size,
    v_grid: Size,
    t_grid_per_year: Size,
    avg_eps: Real,
    eps: Real,
    trafo_type: FdmSquareRootTransform,
    greens_algorithm: FdmHestonGreensAlgorithm,
}

fn build_heston_fokker_planck_mesher(
    case: &FokkerPlanckFwdCase,
    process: &Arc<HestonProcess>,
    maturity: Time,
) -> Result<Arc<FdmMesherComposite>> {
    let rnd = SquareRootProcessRndCalculator::new(case.v0, case.kappa, case.theta, case.sigma)?;
    let (lower_bound, upper_bound, c_points) = match case.trafo_type {
        FdmSquareRootTransform::Log => {
            let up = rnd.stationary_invcdf(0.9995)?.ln();
            let lo = 0.000_01_f64.ln();
            (
                lo,
                up,
                vec![
                    (lo, 1.0, false),
                    (case.v0.ln(), 10.0, true),
                    (up, 100.0, false),
                ],
            )
        }
        FdmSquareRootTransform::Plain => {
            let up = rnd.stationary_invcdf(0.9995)?;
            let lo = rnd.stationary_invcdf(1.0e-5)?;
            (lo, up, vec![(lo, 0.0001, false), (case.v0, 0.1, true)])
        }
        FdmSquareRootTransform::Power => {
            let up = rnd.stationary_invcdf(0.9995)?;
            let lo = 0.000_075;
            (lo, up, vec![(lo, 0.005, false), (case.v0, 1.0, true)])
        }
        _ => unreachable!("unhandled FdmSquareRootTransform variant"),
    };

    let variance_mesher: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::multi_point(
        lower_bound,
        upper_bound,
        case.v_grid,
        &c_points,
        1.0e-12,
    )?);
    let heston_rnd = HestonRndCalculator::with_params(Arc::clone(process), 1.0e-8, 1_000_000)?;
    let s_eps = 1.0e-4;
    let s_lower_bound = heston_rnd.invcdf(s_eps, maturity)?;
    let s_upper_bound = heston_rnd.invcdf(1.0 - s_eps, maturity)?;
    let spot_mesher: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::single_point(
        s_lower_bound,
        s_upper_bound,
        case.x_grid,
        Some((case.s0.ln(), 0.1)),
        true,
    )?);
    Ok(Arc::new(FdmMesherComposite::from_2d(
        spot_mesher,
        variance_mesher,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn integrate_heston_fokker_planck_payoff<F>(
    integrator: &FdmMesherIntegral<F>,
    p: &Array,
    pd: &mut Array,
    s_vals: &[Real],
    v_weights: &[Real],
    nx: usize,
    opt_type: OptionType,
    strike: Real,
    df: Real,
) -> Result<Real>
where
    F: Fn(&Array, &Array) -> Result<Real>,
{
    for (&vw, (p_row, pd_row)) in v_weights.iter().zip(
        p.as_slice()
            .chunks_exact(nx)
            .zip(pd.as_mut_slice().chunks_exact_mut(nx)),
    ) {
        for ((&s, &pv), out) in s_vals.iter().zip(p_row).zip(pd_row.iter_mut()) {
            let pay = match opt_type {
                OptionType::Call => (s - strike).max(0.0),
                OptionType::Put => (strike - s).max(0.0),
            };
            *out = pay * pv * vw;
        }
    }
    Ok(integrator.integrate(pd)? * df)
}

#[allow(clippy::too_many_arguments)]
fn evolve_and_verify_heston_fokker_planck<F>(
    case: &FokkerPlanckFwdCase,
    todays_date: Date,
    dc: &DayCounter,
    maturities: &[Period],
    r_ts: &Arc<dyn YieldTermStructure>,
    analytic_pricer: &AnalyticHestonPricer,
    evolver: &mut ModifiedCraigSneydScheme,
    integrator: &FdmMesherIntegral<F>,
    s_vals: &[Real],
    v_weights: &[Real],
    nx: usize,
    mut p: Array,
) -> Result<()>
where
    F: Fn(&Array, &Array) -> Result<Real>,
{
    let strikes = [50.0, 80.0, 90.0, 100.0, 110.0, 120.0, 150.0, 200.0];
    let mut pd = Array::new(p.len());
    let mut t = 1.0 / 365.0;
    for &mat in maturities {
        let next_date = todays_date + mat;
        let next_time = dc.year_fraction(todays_date, next_date);
        let dt = (next_time - t) / (case.t_grid_per_year as Real);
        evolver.set_step(dt);
        for _ in 0..case.t_grid_per_year {
            evolver.step(&mut p, t + dt)?;
            t += dt;
        }

        let df = r_ts.discount_time(next_time, true)?;
        let mut avg = 0.0;
        for strike in strikes {
            let opt_type = if strike > case.s0 {
                OptionType::Call
            } else {
                OptionType::Put
            };
            let calc = integrate_heston_fokker_planck_payoff(
                integrator, &p, &mut pd, s_vals, v_weights, nx, opt_type, strike, df,
            )?;
            let expected = analytic_pricer.npv(opt_type, strike, next_date, next_time)?;
            let abs_diff = (expected - calc).abs();
            let diff = abs_diff.min(abs_diff / expected.max(QL_EPSILON));
            avg += diff;
            assert!(
                diff <= case.eps,
                "Heston Fokker-Planck {:?} strike={strike} T={next_time}: calc={calc}, exp={expected}, diff={diff}",
                case.trafo_type
            );
        }
        avg /= strikes.len() as Real;
        assert!(
            avg <= case.avg_eps,
            "Heston Fokker-Planck {:?} avg diff={avg} > {}",
            case.trafo_type,
            case.avg_eps
        );
    }
    Ok(())
}

fn run_heston_fokker_planck_case(case: &FokkerPlanckFwdCase) -> Result<()> {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let todays_date = Date::new(28, Month::December, 2014)?;
    let maturities = [
        Period::new(1, TimeUnit::Months),
        Period::new(3, TimeUnit::Months),
        Period::new(6, TimeUnit::Months),
        Period::new(9, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
        Period::new(2, TimeUnit::Years),
        Period::new(3, TimeUnit::Years),
    ];
    let maturity = dc.year_fraction(
        todays_date,
        todays_date + *maturities.last().expect("non-empty"),
    );

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(case.s0));
    let r_ts = flat_rate(todays_date, case.r, dc.clone());
    let q_ts = flat_rate(todays_date, case.q, dc.clone());
    let process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        spot,
        case.v0,
        case.kappa,
        case.theta,
        case.sigma,
        case.rho,
    ));
    let model = Arc::new(RwLock::new(HestonModel::new(Arc::clone(&process))?));
    let analytic_pricer = AnalyticHestonPricer::new(model);
    let alpha = 1.0 - 2.0 * case.kappa * case.theta / (case.sigma * case.sigma);

    let mesher_comp = build_heston_fokker_planck_mesher(case, &process, maturity)?;
    let fwd_op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
        Arc::new(RwLock::new(Box::new(FdmHestonFwdOp::new(
            Arc::clone(&mesher_comp) as Arc<dyn FdmMesher>,
            process.as_ref(),
            case.trafo_type,
            None,
            1.0,
        )?)));
    let mcs_desc = FdmSchemeDesc::modified_craig_sneyd();
    let mut evolver = ModifiedCraigSneydScheme::new(
        mcs_desc.theta,
        mcs_desc.mu,
        fwd_op,
        FdmBoundaryConditionSet::default(),
    );

    let p = FdmHestonGreensFct::new(
        Arc::clone(&mesher_comp) as Arc<dyn FdmMesher>,
        process,
        case.trafo_type,
        1.0,
    )
    .get(1.0 / 365.0, case.greens_algorithm)?;
    let integrator = FdmMesherIntegral::new(&mesher_comp, |x, f| {
        DiscreteSimpsonIntegral::new().value(x, f)
    });
    let nx = mesher_comp.layout().dim()[0];
    let nv = mesher_comp.layout().dim()[1];
    let s_vals: Vec<Real> = mesher_comp.meshers()[0]
        .locations()
        .iter()
        .map(|&x| x.exp())
        .collect();
    let v_weights: Vec<Real> = if case.trafo_type == FdmSquareRootTransform::Power {
        mesher_comp.meshers()[1]
            .locations()
            .iter()
            .map(|&v| v.powf(-alpha))
            .collect()
    } else {
        vec![1.0; nv]
    };

    evolve_and_verify_heston_fokker_planck(
        case,
        todays_date,
        &dc,
        &maturities,
        &r_ts,
        &analytic_pricer,
        &mut evolver,
        &integrator,
        &s_vals,
        &v_weights,
        nx,
        p,
    )
}

#[test]
fn test_heston_fokker_planck_power_gaussian() -> Result<()> {
    run_heston_fokker_planck_case(&FokkerPlanckFwdCase {
        s0: 100.0,
        r: 0.01,
        q: 0.02,
        v0: 0.05,
        kappa: 1.0,
        theta: 0.05,
        rho: -0.75,
        sigma: 0.2_f64.sqrt(),
        x_grid: 101,
        v_grid: 401,
        t_grid_per_year: 25,
        avg_eps: 0.02,
        eps: 0.05,
        trafo_type: FdmSquareRootTransform::Power,
        greens_algorithm: FdmHestonGreensAlgorithm::Gaussian,
    })
}

#[test]
fn test_heston_fokker_planck_log_gaussian() -> Result<()> {
    run_heston_fokker_planck_case(&FokkerPlanckFwdCase {
        s0: 100.0,
        r: 0.01,
        q: 0.02,
        v0: 0.05,
        kappa: 1.0,
        theta: 0.05,
        rho: -0.75,
        sigma: 0.2_f64.sqrt(),
        x_grid: 201,
        v_grid: 501,
        t_grid_per_year: 10,
        avg_eps: 0.005,
        eps: 0.02,
        trafo_type: FdmSquareRootTransform::Log,
        greens_algorithm: FdmHestonGreensAlgorithm::Gaussian,
    })
}

#[test]
fn test_heston_fokker_planck_log_zero_corr() -> Result<()> {
    run_heston_fokker_planck_case(&FokkerPlanckFwdCase {
        s0: 100.0,
        r: 0.01,
        q: 0.02,
        v0: 0.05,
        kappa: 1.0,
        theta: 0.05,
        rho: -0.75,
        sigma: 0.2_f64.sqrt(),
        x_grid: 201,
        v_grid: 301,
        t_grid_per_year: 15,
        avg_eps: 0.01,
        eps: 0.03,
        trafo_type: FdmSquareRootTransform::Log,
        greens_algorithm: FdmHestonGreensAlgorithm::ZeroCorrelation,
    })
}

#[test]
fn test_heston_fokker_planck_plain_gaussian() -> Result<()> {
    run_heston_fokker_planck_case(&FokkerPlanckFwdCase {
        s0: 100.0,
        r: 0.01,
        q: 0.02,
        v0: 0.05,
        kappa: 1.0,
        theta: 0.05,
        rho: -0.75,
        sigma: 0.05_f64.sqrt(),
        x_grid: 201,
        v_grid: 401,
        t_grid_per_year: 5,
        avg_eps: 0.01,
        eps: 0.02,
        trafo_type: FdmSquareRootTransform::Plain,
        greens_algorithm: FdmHestonGreensAlgorithm::Gaussian,
    })
}

fn build_smooth_leverage_surface(
    todays_date: Date,
    dc: DayCounter,
    smooth_bv: Arc<dyn BlackVolTermStructure>,
    dates: &[Date],
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    spot: Arc<dyn Quote>,
) -> Result<Arc<dyn LocalVolTermStructure>> {
    let dense_strikes = vec![
        2.222_222_222,
        11.111_111_11,
        20.0,
        25.0,
        30.0,
        35.0,
        40.0,
        44.444_444_44,
        50.0,
        55.0,
        60.0,
        65.0,
        70.0,
        75.555_555_56,
        80.0,
        84.444_444_44,
        88.888_888_89,
        93.333_333_33,
        97.777_777_78,
        100.0,
        102.222_222_2,
        106.666_666_7,
        111.111_111_1,
        115.555_555_6,
        120.0,
        124.444_444_4,
        166.666_666_7,
        222.222_222_2,
        444.444_444_4,
        666.666_666_7,
    ];
    let local_vol_surf = LocalVolSurface::with_quote(smooth_bv, r_ts, q_ts, spot);
    let mut lv_mat = Matrix::zeros(dense_strikes.len(), dates.len());
    for (i, &k) in dense_strikes.iter().enumerate() {
        for (j, &d) in dates.iter().enumerate() {
            lv_mat[(i, j)] = local_vol_surf.local_vol(d, k, true).unwrap_or(0.2);
        }
    }
    Ok(Arc::new(FixedLocalVolSurface::from_dates(
        todays_date,
        dates,
        &dense_strikes,
        lv_mat,
        dc,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
    )?))
}

#[allow(clippy::too_many_arguments)]
fn verify_log_lv_leverage_digitals(
    mesher_comp: &Arc<FdmMesherComposite>,
    p: &Array,
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    leverage: Arc<dyn LocalVolTermStructure>,
    s0: Real,
    x0: Real,
    maturity: Time,
) -> Result<()> {
    let x1_mesher = Arc::new(Concentrating1dMesher::single_point(
        2.0_f64.ln(),
        600.0_f64.ln(),
        201,
        Some((x0, 0.1)),
        true,
    )?);
    let m1d: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(x1_mesher)?);
    let op1d: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
        Arc::new(RwLock::new(Box::new(FdmLocalVolFwdOp::new(
            Arc::clone(&m1d),
            Arc::new(SimpleQuote::new(s0)),
            Arc::clone(r_ts),
            Arc::clone(q_ts),
            leverage,
            0,
        )?)));

    let p1d = fokker_planck_evolve_1d(&m1d, op1d, x0, maturity, 50)?;
    let x1_locs = m1d.locations(0);
    let pdf_spline_1d =
        CubicNaturalSpline::new(x1_locs.as_slice().to_vec(), p1d.as_slice().to_vec())?;

    let integrator2d = FdmMesherIntegral::new(mesher_comp, |x, f| {
        DiscreteSimpsonIntegral::new().value(x, f)
    });
    let df = r_ts.discount_time(maturity, true)?;

    let mut pd = Array::new(p.len());
    for strike in (5_usize..200).step_by(20) {
        let k_val = strike as Real;
        for iter in mesher_comp.layout() {
            let s = mesher_comp.location(&iter, 0).exp();
            pd[iter.index()] = if s < k_val { p[iter.index()] } else { 0.0 };
        }
        let calculated = integrator2d.integrate(&pd)? * df;
        let expected = pdf_spline_1d.primitive(k_val.ln())? * df;

        assert!(
            (expected - calculated).abs() <= 0.025,
            "LogLV leverage digital put strike={strike}: calc={calculated}, exp={expected}"
        );
    }
    Ok(())
}

#[test]
fn test_heston_fokker_planck_fwd_equation_log_lv_leverage() -> Result<()> {
    let dc = DayCounter::new(Actual365Fixed::new());
    let todays_date = Date::new(28, Month::December, 2012)?;
    let maturity_date = todays_date + Period::new(1, TimeUnit::Years);
    let maturity = dc.year_fraction(todays_date, maturity_date);
    let (s0, r, q) = (100.0_f64, 0.0_f64, 0.0_f64);
    let x0 = s0.ln();
    let (kappa, theta, rho, sigma, v0) = (1.0, 1.0, -0.75, 0.02, 1.0);

    let cal = Calendar::from(Target::new());
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts = flat_rate(todays_date, r, dc.clone());
    let q_ts = flat_rate(todays_date, q, dc.clone());
    let heston_process = HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        Arc::clone(&spot),
        v0,
        kappa,
        theta,
        sigma,
        rho,
    );

    let (x_grid, v_grid, t_grid) = (201, 401, 25);
    let rnd = SquareRootProcessRndCalculator::new(v0, kappa, theta, sigma)?;
    let upper_bound = rnd.stationary_invcdf(0.99)?;
    let lower_bound = rnd.stationary_invcdf(0.01)?;
    let crit_points = [
        (lower_bound, 10.0, true),
        (v0, 0.1, true),
        (upper_bound, 10.0, true),
    ];
    let variance_mesher: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::multi_point(
        lower_bound,
        upper_bound,
        v_grid,
        &crit_points,
        1.0e-8,
    )?);
    let equity_mesher: Arc<dyn Fdm1dMesher> = Arc::new(Concentrating1dMesher::single_point(
        2.0_f64.ln(),
        600.0_f64.ln(),
        x_grid,
        Some((x0 + 0.005, 0.1)),
        true,
    )?);
    let mesher_comp = Arc::new(FdmMesherComposite::from_2d(equity_mesher, variance_mesher)?);

    let (_k, dates, smooth_vol) = create_smooth_implied_vol(todays_date, dc.clone(), cal)?;
    let smooth_bv: Arc<dyn BlackVolTermStructure> = smooth_vol;
    let e_t = 2.0 / 365.0;
    let bs_v0 = smooth_bv.black_vol_time(0.0, s0, true)?.powi(2);

    let mut p = Array::from_elem(mesher_comp.layout().size(), 0.0);
    let mut cached_v: Option<Real> = None;
    let mut p_v = 0.0;
    for iter in mesher_comp.layout() {
        let x = mesher_comp.location(&iter, 0);
        let vi = mesher_comp.location(&iter, 1);
        if cached_v.is_none_or(|prev| (vi - prev).abs() > 0.0) {
            cached_v = Some(vi);
            p_v = if (vi - v0).abs() < 5.0 * sigma * (v0 * e_t).sqrt() {
                rnd.pdf(vi, e_t)?
            } else {
                0.0
            };
        }
        let p_x = 1.0 / (M_TWOPI * bs_v0 * e_t).sqrt()
            * (-0.5 * (x - x0) * (x - x0) / (bs_v0 * e_t)).exp();
        p[iter.index()] = p_v * p_x;
    }

    let leverage = build_smooth_leverage_surface(
        todays_date,
        dc,
        smooth_bv,
        &dates,
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        spot,
    )?;

    let fwd_op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
        Arc::new(RwLock::new(Box::new(FdmHestonFwdOp::new(
            Arc::clone(&mesher_comp) as Arc<dyn FdmMesher>,
            &heston_process,
            FdmSquareRootTransform::Plain,
            Some(Arc::clone(&leverage)),
            1.0,
        )?)));
    let h_desc = FdmSchemeDesc::hundsdorfer();
    let mut evolver = HundsdorferScheme::new(
        h_desc.theta,
        h_desc.mu,
        fwd_op,
        FdmBoundaryConditionSet::default(),
    );

    let dt = (maturity - e_t) / Real::from(t_grid);
    evolver.set_step(dt);
    let mut t = dt;
    for _ in 0..t_grid {
        evolver.step(&mut p, t)?;
        t += dt;
    }

    verify_log_lv_leverage_digitals(&mesher_comp, &p, &r_ts, &q_ts, leverage, s0, x0, maturity)
}

#[test]
fn test_black_scholes_fokker_planck_fwd_equation_local_vol() -> Result<()> {
    let todays_date = Date::new(5, Month::July, 2014)?;
    let cal = Calendar::from(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let (s0, r, q) = (100.0_f64, 0.035_f64, 0.01_f64);
    let x0 = s0.ln();

    let r_ts = flat_rate(todays_date, r, dc.clone());
    let q_ts = flat_rate(todays_date, q, dc.clone());
    let (strikes, dates, smooth_vol) = create_smooth_implied_vol(todays_date, dc.clone(), cal)?;
    let v_ts: Arc<dyn BlackVolTermStructure> = smooth_vol;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let local_vol: Arc<dyn LocalVolTermStructure> = Arc::new(NoExceptLocalVolSurface::new(
        LocalVolSurface::with_quote(
            Arc::clone(&v_ts),
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
            Arc::clone(&spot),
        ),
        0.2,
    ));

    let (x_grid, t_grid) = (101, 51);
    let mut i = 1_usize;
    while i < dates.len() {
        let maturity = dc.year_fraction(todays_date, dates[i]);
        let df_r = r_ts.discount_time(maturity, true)?;
        let df_q = q_ts.discount_time(maturity, true)?;
        let fwd = s0 * df_q / df_r;

        let u_m: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(bs_log_mesher(
            x_grid, &r_ts, &q_ts, &v_ts, maturity, s0, None,
        )?)?);
        let u_op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
            Arc::new(RwLock::new(Box::new(FdmLocalVolFwdOp::new(
                Arc::clone(&u_m),
                Arc::clone(&spot),
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                Arc::clone(&local_vol),
                0,
            )?)));

        let c_m: Arc<dyn FdmMesher> = Arc::new(FdmMesherComposite::from_1d(bs_log_mesher(
            x_grid,
            &r_ts,
            &q_ts,
            &v_ts,
            maturity,
            s0,
            Some((s0, 0.1)),
        )?)?);
        let c_op: Arc<RwLock<Box<dyn FdmLinearOpComposite>>> =
            Arc::new(RwLock::new(Box::new(FdmLocalVolFwdOp::new(
                Arc::clone(&c_m),
                Arc::clone(&spot),
                Arc::clone(&r_ts),
                Arc::clone(&q_ts),
                Arc::clone(&local_vol),
                0,
            )?)));

        let mut j = 3_usize;
        while j < strikes.len() - 3 {
            let k = strikes[j];
            let std_dev = v_ts.black_variance_time(maturity, k, true)?.sqrt();
            let expected = black_formula(OptionType::Call, k, fwd, std_dev, df_r, 0.0)?;
            let calc_u = fokker_planck_price_1d(
                &u_m,
                Arc::clone(&u_op),
                OptionType::Call,
                k,
                x0,
                maturity,
                t_grid,
            )? * df_r;
            let calc_c = fokker_planck_price_1d(
                &c_m,
                Arc::clone(&c_op),
                OptionType::Call,
                k,
                x0,
                maturity,
                t_grid,
            )? * df_r;

            let tol = 0.05;
            assert!(
                (expected - calc_u).abs() <= tol,
                "local-vol uniform i={i} k={k}: calc={calc_u}, exp={expected}"
            );
            assert!(
                (expected - calc_c).abs() <= tol,
                "local-vol concentrated i={i} k={k}: calc={calc_c}, exp={expected}"
            );
            j += 4;
        }
        i += 2;
    }
    Ok(())
}

#[test]
fn test_local_vol_vs_slv_prop_density() -> Result<()> {
    let todays_date = Date::new(5, Month::October, 2015)?;
    let final_date = todays_date + Period::new(1, TimeUnit::Years);
    let cal = Calendar::from(Target::new());
    let dc = DayCounter::new(Actual365Fixed::new());
    let (s0, r, q) = (100.0, 0.01, 0.02);

    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let r_ts = flat_rate(todays_date, r, dc.clone());
    let q_ts = flat_rate(todays_date, q, dc.clone());
    let (_strikes, _dates, smooth_vol) = create_smooth_implied_vol(todays_date, dc, cal)?;
    let v_ts: Arc<dyn BlackVolTermStructure> = smooth_vol;

    let (kappa, theta, rho, sigma, v0) = (2.0, 0.074, -0.51, 0.8, 0.1974);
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
    let heston_model = Arc::new(RwLock::new(HestonModel::new(heston_process)?));

    let mut local_vol_inner =
        NoExceptLocalVolSurface::new(LocalVolSurface::with_quote(v_ts, r_ts, q_ts, spot), 0.3);
    local_vol_inner.enable_extrapolation();
    let local_vol: Arc<dyn LocalVolTermStructure> = Arc::new(local_vol_inner);

    let x_grid = 51;
    let v_grid = 151;
    let fdm_params = HestonSlvFokkerPlanckFdmParams {
        x_grid,
        v_grid,
        t_max_steps_per_year: 500,
        t_min_steps_per_year: 50,
        t_step_number_decay: 100.0,
        n_rannacher_time_steps: 5,
        prediction_correction_steps: 2,
        x0_density: 0.1,
        local_vol_eps_prob: 1.0e-4,
        max_integration_iterations: 10_000,
        v_lower_eps: 1.0e-5,
        v_upper_eps: 1.0e-5,
        v_min: 0.000_002_5,
        v0_density: 1.0,
        v_lower_bound_density: 0.1,
        v_upper_bound_density: 0.9,
        leverage_fct_prop_eps: 1.0e-5,
        greens_algorithm: FdmHestonGreensAlgorithm::ZeroCorrelation,
        trafo_type: FdmSquareRootTransform::Log,
        scheme_desc: FdmSchemeDesc::modified_craig_sneyd(),
    };

    let slv_model = HestonSlvFdmModel::new(
        local_vol,
        heston_model,
        final_date,
        fdm_params,
        true,
        Vec::new(),
        1.0,
    );
    let log_entries: &[HestonSlvLogEntry] = slv_model.log_entries()?;
    assert!(!log_entries.is_empty());
    let lev = slv_model.leverage_function()?;
    assert!(lev.local_vol_time(0.5, s0, true)? > 0.0);

    let sqrt_rnd = SquareRootProcessRndCalculator::new(v0, kappa, theta, sigma)?;
    let simpson = DiscreteSimpsonIntegral::new();

    for entry in log_entries {
        if entry.t > 0.2 {
            let x = Array::from_slice(entry.mesher.meshers()[0].locations());
            let z = entry.mesher.meshers()[1].locations();
            let prob = entry.prob.as_slice();
            for (i, &zi) in z.iter().enumerate() {
                let slice = Array::from_slice(&prob[i * x_grid..(i + 1) * x_grid]);
                let p_calc = simpson.value(&x, &slice)?;
                let expected = sqrt_rnd.pdf(zi.exp(), entry.t)?;
                let calculated = p_calc / zi.exp();
                assert!(
                    (expected - calculated).abs() <= 0.01
                        || ((expected - calculated) / expected).abs() <= 0.04,
                    "SLV FDM density t={} v={}: calc={calculated}, exp={expected}",
                    entry.t,
                    zi.exp()
                );
            }
        }
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn mc_slv_avg_vol_error_bp(
    slv_process: &HestonSLVProcess,
    dc: &DayCounter,
    todays_date: Date,
    maturity_date: Date,
    r_ts: &Arc<dyn YieldTermStructure>,
    q_ts: &Arc<dyn YieldTermStructure>,
    s0: Real,
    v0: Real,
    factory: &Arc<dyn BrownianGeneratorFactory>,
    target_vol: Real,
) -> Result<Real> {
    let (n_eval_sims, eval_steps) = (8_192_usize, 52_usize);
    let t_max = dc.year_fraction(todays_date, maturity_date);
    let grid = TimeGrid::new(t_max, eval_steps)?;
    let mut bg = factory.create(2, eval_steps)?;
    let maturities = [
        todays_date + Period::new(3, TimeUnit::Months),
        todays_date + Period::new(6, TimeUnit::Months),
        todays_date + Period::new(12, TimeUnit::Months),
    ];
    let step_indices: Vec<usize> = maturities
        .iter()
        .map(|&d| grid.closest_index(dc.year_fraction(todays_date, d)))
        .collect();
    let strikes = [50.0, 80.0, 100.0, 120.0, 150.0, 200.0];

    let mut spots_at_mat = vec![Vec::with_capacity(n_eval_sims); maturities.len()];
    let (mut x, mut dw, mut step_vec) = (Array::new(2), Array::new(2), [0.0_f64; 2]);
    for _ in 0..n_eval_sims {
        bg.next_path()?;
        x[0] = s0;
        x[1] = v0;
        let mut mat_cursor = 0;
        for step in 0..eval_steps {
            bg.next_step(&mut step_vec)?;
            dw[0] = step_vec[0];
            dw[1] = step_vec[1];
            x = slv_process.evolve(grid[step], &x, grid.dt(step), &dw)?;
            while mat_cursor < step_indices.len() && step + 1 == step_indices[mat_cursor] {
                spots_at_mat[mat_cursor].push(x[0]);
                mat_cursor += 1;
            }
        }
    }

    let (mut quality_factor, mut n_values) = (0.0, 0_usize);
    for (m_idx, &mat_date) in maturities.iter().enumerate() {
        let tau = dc.year_fraction(todays_date, mat_date);
        let df_r = r_ts.discount_time(tau, true)?;
        let df_q = q_ts.discount_time(tau, true)?;
        let fwd = s0 * df_q / df_r;
        let std_dev = target_vol * tau.sqrt();

        for &strike in &strikes {
            let opt_type = if strike < s0 {
                OptionType::Put
            } else {
                OptionType::Call
            };
            if black_formula(opt_type, strike, fwd, std_dev, df_r, 0.0)? > 0.05 {
                let sum_pay: Real = spots_at_mat[m_idx]
                    .iter()
                    .map(|&s_t| match opt_type {
                        OptionType::Call => (s_t - strike).max(0.0),
                        OptionType::Put => (strike - s_t).max(0.0),
                    })
                    .sum();
                let slv_npv = df_r * (sum_pay / (n_eval_sims as Real));
                let impl_std = black_formula_implied_std_dev(
                    opt_type,
                    strike,
                    fwd,
                    slv_npv,
                    df_r,
                    0.0,
                    Some(std_dev),
                    1.0e-6,
                    100,
                )?;
                quality_factor += ((impl_std / tau.sqrt()) - target_vol).abs() * 1.0e4;
                n_values += 1;
            }
        }
    }
    Ok(quality_factor / (n_values as Real))
}

#[test]
fn test_monte_carlo_calibration() -> Result<()> {
    let dc = DayCounter::new(ActualActual::new(ActualActualConvention::ISDA));
    let todays_date = Date::new(5, Month::January, 2016)?;
    let maturity_date = todays_date + Period::new(1, TimeUnit::Years);
    let s0 = 100.0_f64;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let (r, q) = (0.05, 0.02);
    let r_ts = flat_rate(todays_date, r, dc.clone());
    let q_ts = flat_rate(todays_date, q, dc.clone());
    let local_vol: Arc<dyn LocalVolTermStructure> =
        Arc::new(LocalConstantVol::new(todays_date, 0.3, dc.clone()));

    let (kappa, theta, rho, sigma, v0) = (1.0, 0.06, -0.75, 0.4, 0.09);
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        spot,
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));
    let heston_model = Arc::new(RwLock::new(HestonModel::new(Arc::clone(&heston_process))?));

    let factory: Arc<dyn BrownianGeneratorFactory> = Arc::new(SobolBrownianGeneratorFactory::new(
        SobolBrownianOrdering::Diagonal,
        1234,
        DirectionIntegers::JoeKuoD7,
    ));
    let mc_model = HestonSlvMcModel::new(
        local_vol,
        heston_model,
        Arc::clone(&factory),
        maturity_date,
        91,
        200,
        20_000,
        &[],
        1.0,
    )?;
    let lev_arc: Arc<dyn LocalVolTermStructure> = mc_model.leverage_function()?;
    let slv_process = HestonSLVProcess::new(heston_process, lev_arc);
    let avg_bp = mc_slv_avg_vol_error_bp(
        &slv_process,
        &dc,
        todays_date,
        maturity_date,
        &r_ts,
        &q_ts,
        s0,
        v0,
        &factory,
        0.3,
    )?;
    assert!(
        avg_bp <= 30.0,
        "MC SLV calibration average vol error too large: {avg_bp} bp"
    );

    // Smoke-check MT and Burley2020 factories
    let mut step_vec = [0.0_f64; 2];
    let mut mt_gen = MtBrownianGeneratorFactory::new(42).create(2, 4)?;
    mt_gen.next_path()?;
    mt_gen.next_step(&mut step_vec)?;
    assert!(step_vec.iter().all(|x| x.is_finite()));

    let mut burley_gen =
        Burley2020SobolBrownianGeneratorFactory::with_ordering(SobolBrownianOrdering::Factors)
            .create(2, 4)?;
    burley_gen.next_path()?;
    burley_gen.next_step(&mut step_vec)?;
    assert!(step_vec.iter().all(|x| x.is_finite()));
    Ok(())
}

#[test]
fn test_diffusion_and_drift_slv_process() -> Result<()> {
    let todays_date = Date::new(6, Month::June, 2020)?;
    let dc = DayCounter::new(Actual365Fixed::new());
    let maturity_date = todays_date + Period::new(6, TimeUnit::Months);
    let maturity = dc.year_fraction(todays_date, maturity_date);
    let s0 = 100.0_f64;
    let spot: Arc<dyn Quote> = Arc::new(SimpleQuote::new(s0));
    let (r, q) = (-0.005, 0.04);
    let r_ts = flat_rate(todays_date, r, dc.clone());
    let q_ts = flat_rate(todays_date, q, dc.clone());

    // Local volatility derived from a smooth constant-vol process
    let local_vol: Arc<dyn LocalVolTermStructure> =
        Arc::new(LocalConstantVol::new(todays_date, 0.35, dc));
    let (kappa, theta, rho, sigma, v0) = (2.5, 1.0, -0.75, 2.4, 1.0);
    let heston_process = Arc::new(HestonProcess::new(
        Arc::clone(&r_ts),
        q_ts,
        spot,
        v0,
        kappa,
        theta,
        sigma,
        rho,
    ));
    let slv_process = HestonSLVProcess::new(heston_process, local_vol);

    let n_sims = 8_192_usize;
    let n_steps = 40_usize;
    let dt = maturity / (n_steps as Real);
    let sqrt_dt = dt.sqrt();
    let df = r_ts.discount_time(maturity, true)?;

    let mut sobol_gen = SobolBrownianGenerator::new(
        2,
        n_steps,
        SobolBrownianOrdering::Diagonal,
        12_345,
        DirectionIntegers::JoeKuoD7,
    )?;

    let mut stats_euler = GeneralStatistics::new();
    let mut stats_qe = GeneralStatistics::new();
    let mut x_e = Array::new(2);
    let mut xt = Array::new(2);
    let mut x_q = Array::new(2);
    let mut dw = Array::new(2);
    let mut step_v = [0.0_f64; 2];

    for _ in 0..n_sims {
        sobol_gen.next_path()?;
        x_e[0] = s0;
        x_e[1] = v0;
        x_q[0] = s0;
        x_q[1] = v0;
        let mut t = 0.0;
        for _ in 0..n_steps {
            sobol_gen.next_step(&mut step_v)?;
            dw[0] = step_v[0];
            dw[1] = step_v[1];

            xt[0] = x_e[0];
            xt[1] = x_e[1].max(0.0);
            let drift = slv_process.drift(t, &xt)?;
            let diff = slv_process.diffusion(t, &xt)?;
            let d_mul = &diff * &(sqrt_dt * &dw);
            x_e = slv_process.apply(&x_e, &(&d_mul + &(dt * &drift)))?;

            x_q = slv_process.evolve(t, &x_q, dt, &dw)?;
            t += dt;
        }
        stats_euler.add(df * (x_e[0] - s0).max(0.0));
        stats_qe.add(df * (x_q[0] - s0).max(0.0));
    }

    let calc_euler = stats_euler.mean()?;
    let calc_qe = stats_qe.mean()?;
    let err = stats_euler.error_estimate()?;
    assert!(
        (calc_euler - calc_qe).abs() <= 0.35,
        "Euler vs QE SLV call mismatch: euler={calc_euler} (err={err}), qe={calc_qe}"
    );
    Ok(())
}

#[test]
fn test_heston_slv_send_sync() {
    fn assert_send<T: Send>() {}
    fn assert_sync<T: Sync>() {}

    assert_send::<FdmSquareRootFwdOp>();
    assert_sync::<FdmSquareRootFwdOp>();
    assert_send::<FdmHestonFwdOp>();
    assert_sync::<FdmHestonFwdOp>();
    assert_send::<FdmHestonGreensFct>();
    assert_sync::<FdmHestonGreensFct>();
    assert_send::<HestonSlvFdmModel>();
    assert_sync::<HestonSlvFdmModel>();
    assert_send::<HestonSlvMcModel>();
    assert_sync::<HestonSlvMcModel>();
    assert_send::<MtBrownianGenerator>();
    assert_send::<SobolBrownianGenerator>();
    assert_send::<Burley2020SobolBrownianGenerator>();
    assert_send::<MtBrownianGeneratorFactory>();
    assert_sync::<MtBrownianGeneratorFactory>();
    assert_send::<SobolBrownianGeneratorFactory>();
    assert_sync::<SobolBrownianGeneratorFactory>();
    assert_send::<Burley2020SobolBrownianGeneratorFactory>();
    assert_sync::<Burley2020SobolBrownianGeneratorFactory>();
}
