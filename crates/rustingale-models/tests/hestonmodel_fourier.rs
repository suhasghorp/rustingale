//! The rest of `test-suite/hestonmodel.cpp`: the implied-volatility
//! expansions, control variates, exponentially fitted quadrature, best
//! contour shifts and time-dependent models. The cases that need engines
//! are in `rustingale-engines`.

use std::sync::{Arc, RwLock};

use num_complex::Complex64;
use rustingale_core::OptionType::{Call, Put};
use rustingale_core::constants::M_PI;
use rustingale_core::{OptionType, Payoff, PlainVanillaPayoff, Real, Result, SimpleQuote};
use rustingale_math::distributions::NormalDistribution;
use rustingale_math::optimization::{BoundaryConstraint, PositiveConstraint};
use rustingale_math::randomnumbers::{MersenneTwisterUniformRng, PseudoRandom};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::calibration::{ConstantParameter, PiecewiseConstantParameter};
use rustingale_models::equity::{
    AnalyticHestonPricer, AnalyticPtdHestonPricer, ComplexLogFormula, CosHestonPricer,
    ExponentialFittingHestonPricer, FordeHestonExpansion, FourierIntegration,
    HestonBlackVolSurface, HestonExpansion, HestonExpansionFormula, HestonExpansionPricer,
    HestonModel, HestonOptionPricer, HestonParameters, LppHestonExpansion, OptimalAlpha,
    PiecewiseTimeDependentHestonModel, andersen_piterbarg_integration_limit,
    optimal_control_variate, ptd_heston_ln_chf,
};
use rustingale_models::processes::{HestonDiscretization, HestonProcess};
use rustingale_termstructures::black_formula::{black_formula, black_formula_implied_std_dev};
use rustingale_termstructures::volatility::BlackVolTermStructure;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Date, DayCounter, Month, Period, TimeGrid, TimeUnit};

type Curve = Arc<dyn YieldTermStructure>;

fn date(day: i32, month: Month, year: i32) -> Date {
    Date::new(day, month, year).unwrap()
}

fn flat(today: Date, rate: Real) -> Curve {
    Arc::new(FlatForward::continuous(today, rate, DayCounter::new(Actual365Fixed::new())).unwrap())
}

fn parameters(v0: Real, kappa: Real, theta: Real, sigma: Real, rho: Real) -> HestonParameters {
    HestonParameters {
        kappa,
        theta,
        sigma,
        rho,
        v0,
    }
}

fn model(r_ts: &Curve, q_ts: &Curve, spot: Real, p: HestonParameters) -> Arc<RwLock<HestonModel>> {
    let process = HestonProcess::new(
        Arc::clone(r_ts),
        Arc::clone(q_ts),
        SimpleQuote::new(spot).into_arc(),
        p.v0,
        p.kappa,
        p.theta,
        p.sigma,
        p.rho,
    );
    Arc::new(RwLock::new(HestonModel::new(Arc::new(process)).unwrap()))
}

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, tolerance {tolerance:e}"
    );
}

#[test]
fn test_expansion_on_alan_lewis_reference() -> Result<()> {
    let today = date(5, Month::July, 2002);
    let maturity = date(5, Month::July, 2003);
    let model = model(
        &flat(today, 0.01),
        &flat(today, 0.02),
        100.0,
        parameters(0.04, 4.0, 0.25, 1.0, -0.5),
    );
    // Forde's expansion does not do well here
    let pricers = [
        (HestonExpansionFormula::Lpp2, 1.003e-2),
        (HestonExpansionFormula::Lpp3, 3.645e-3),
    ];
    let expected = [
        (80.0, 7.958_878_113_256_768, 26.774_758_743_998_854),
        (90.0, 12.017_966_707_346_305, 20.933_349_000_596_71),
        (100.0, 17.055_270_961_270_11, 16.070_154_917_028_834),
        (110.0, 23.017_825_898_442_8, 12.132_211_516_709_845),
        (120.0, 29.811_026_202_682_47, 9.024_913_483_457_836),
    ];
    for (strike, put, call) in expected {
        for (option_type, expected) in [(Put, put), (Call, call)] {
            for (formula, tolerance) in pricers {
                let calculated = HestonExpansionPricer::new(Arc::clone(&model), formula).npv(
                    option_type,
                    strike,
                    maturity,
                    1.0,
                )?;
                close(
                    calculated,
                    expected,
                    tolerance * expected,
                    &format!("{formula:?} {option_type:?} {strike}"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_expansion_on_forde_reference() {
    let forward = 100.0;
    let p = parameters(0.04, 1.15, 0.04, 0.2, -0.4);
    let strikes = [60.0, 80.0, 90.0, 100.0, 110.0, 120.0, 140.0];
    // (term, volatilities, tolerances off and at the money by expansion)
    let cases = [
        (
            0.1,
            [
                0.272_846_735_749_244_45,
                0.223_607_582_003_724_77,
                0.210_239_885_470_312_42,
                0.199_067_478_947_158_7,
                0.191_182_306_789_204_61,
                0.187_213_429_193_710_17,
                0.189_986_990_337_850_7,
            ],
            [0.06, 0.15, 0.06],
            [4e-6, 7e-6, 4e-4],
        ),
        (
            1.0,
            [
                0.252_007_751_513_45,
                0.212_727_592_095_315_6,
                0.202_865_281_508_745_91,
                0.194_793_983_581_515_15,
                0.188_725_917_289_676_86,
                0.184_708_579_554_118_24,
                0.182_044_570_609_054_46,
            ],
            [0.03, 0.08, 0.08],
            [7e-4, 4e-4, 3e-2],
        ),
        (
            5.0,
            [
                0.216_378_215_062_299_73,
                0.200_772_271_304_551_72,
                0.197_217_530_432_361_54,
                0.194_223_302_378_415_1,
                0.191_693_211_401_571,
                0.189_552_297_228_967_52,
                0.184_917_275_480_694_95,
            ],
            [0.03, 0.04, 1.0],
            [2e-3, 9e-4, 0.28],
        ),
        (
            10.0,
            [
                0.206_729_259_739_653_42,
                0.198_583_062_164_427,
                0.196_682_744_239_227_46,
                0.195_042_023_135_420_1,
                0.193_610_364_344_706,
                0.192_350_282_788_650_2,
                0.189_343_609_178_570_15,
            ],
            [0.02, 0.02, 1.0],
            [9e-4, 4e-4, 1.0],
        ),
    ];
    for (term, volatilities, off, at) in cases {
        let expansions: [Box<dyn HestonExpansion>; 3] = [
            Box::new(LppHestonExpansion::second_order(&p, term)),
            Box::new(LppHestonExpansion::third_order(&p, term)),
            Box::new(FordeHestonExpansion::new(&p, term)),
        ];
        for (i, (strike, expected)) in strikes.into_iter().zip(volatilities).enumerate() {
            for (k, expansion) in expansions.iter().enumerate() {
                let tolerance = if i == 3 { at[k] } else { off[k] };
                close(
                    expansion.implied_volatility(strike, forward),
                    expected,
                    tolerance * expected,
                    &format!("expansion {k}, term {term}, strike {strike}"),
                );
            }
        }
    }
}

#[test]
fn test_cos_heston_engine_truncation() -> Result<()> {
    let today = date(22, Month::August, 2022);
    let curve = flat(today, 0.0);
    let model = model(
        &curve,
        &curve,
        100.0,
        parameters(0.007, 0.8, 0.007, 0.1, -0.2),
    );
    let value = CosHestonPricer::new(model, 16.0, 200).npv(
        Call,
        200.0,
        date(23, Month::August, 2022),
        1.0 / 365.0,
    )?;
    close(value, 0.0, 1e-7, "beyond the truncation bounds");
    Ok(())
}

#[test]
#[expect(clippy::many_single_char_names, reason = "the test's formulas")]
fn test_andersen_piterbarg_control_variate_integrand() -> Result<()> {
    let today = date(17, Month::April, 2017);
    let maturity_date = date(17, Month::April, 2019);
    let maturity = 2.0;
    let (r, q, spot, strike) = (0.075_f64, 0.05_f64, 100.0_f64, 150.0_f64);
    let df = (-r * maturity).exp();
    let fwd = spot * (-q * maturity).exp() / df;
    let p = parameters(0.08, 4.0, 0.05, 0.5, -0.8);
    let model = model(&flat(today, r), &flat(today, q), spot, p);
    let cos = CosHestonPricer::new(Arc::clone(&model), 16.0, 200);
    let implied = |price: Real| {
        black_formula_implied_std_dev(Call, strike, fwd, price, df, 0.0, None, 1e-6, 100)
    };
    let reference = AnalyticHestonPricer::with_formula(
        model,
        ComplexLogFormula::AndersenPiterbarg,
        FourierIntegration::GaussLaguerre(128),
        1e-25,
        -0.5,
    )?
    .npv(Call, strike, maturity_date, maturity)?;

    let var = cos.var(maturity);
    let s = var.sqrt();
    let d = ((spot / strike).ln() + (r - q) * maturity + 0.5 * var) / s;
    let (skew, kurt) = (cos.skew(maturity), cos.kurtosis(maturity));
    let density = NormalDistribution::standard().value(d);
    let q3 = 1.0 / 6.0 * spot * s * (2.0 * s - d) * density;
    let q4 = 1.0 / 24.0 * spot * s * (d * d - 3.0 * d * s - 1.0) * density;
    let q5 = 1.0 / 72.0
        * spot
        * s
        * (d.powi(4) - 5.0 * d.powi(3) * s - 6.0 * d * d + 15.0 * d * s + 3.0)
        * density;
    let black = black_formula(Call, strike, fwd, s, df, 0.0)?;

    let variances = [
        p.v0 * maturity,
        p.average_variance(maturity) * maturity,
        // the second moment
        var,
        // the third and fourth, by Corrado and Su (1996)
        implied(black + skew * q3)?.powi(2),
        implied(black + skew * q3 + kurt * q4)?.powi(2),
        // Rubinstein's moment matching (1998)
        implied(black + skew * q3 + kurt * q4 + skew * skew * q5)?.powi(2),
        implied(reference)?.powi(2),
        // the rest vanishes at 0
        -8.0 * p.chf(Complex64::new(0.0, -0.5), maturity).re.ln(),
    ];
    for (i, variance) in variances.into_iter().enumerate() {
        let mut u = 0.001_f64;
        while u < 15.0 {
            let z = Complex64::new(u, -0.5);
            let black_chf = (-0.5 * variance * (z * z + Complex64::new(-z.im, z.re))).exp();
            let ex = Complex64::new(0.0, u * (fwd / strike).ln()).exp();
            let rest = (ex * (black_chf - p.chf(z, maturity)) / (u * u + 0.25)).re;
            assert!(rest.abs() <= 0.03, "variance {i}, u {u}: {rest}");
            u *= 1.05;
        }
    }
    Ok(())
}

#[test]
fn test_andersen_piterbarg_convergence() -> Result<()> {
    let today = date(5, Month::July, 2002);
    let model = model(
        &flat(today, 0.01),
        &flat(today, 0.02),
        100.0,
        parameters(0.04, 4.0, 0.25, 1.0, -0.5),
    );
    let cases = [
        (10, 0.089_243_381_461_148_63),
        (20, 0.000_130_961_564_828_169_23),
        (30, 1.341_070_152_705_015e-7),
        (40, 1.229_132_351_454_609_3e-10),
        (50, 1.243_449_787_580_175_3e-13),
    ];
    for (evaluations, difference) in cases {
        let value = AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::AndersenPiterbarg,
            FourierIntegration::DiscreteTrapezoid(evaluations),
            1e-13,
            -0.5,
        )?
        .npv(Call, 100.0, date(5, Month::July, 2003), 1.0)?;
        close(
            value,
            16.070_154_917_028_834,
            1.25 * difference,
            &format!("{evaluations} evaluations"),
        );
    }
    Ok(())
}

#[test]
fn test_piecewise_time_dependent_comparison() -> Result<()> {
    let today = date(5, Month::July, 2017);
    let maturity_date = date(5, Month::July, 2018);
    let (r_ts, q_ts) = (flat(today, 0.05), flat(today, 0.08));
    let (v0, kappa, theta, rho) = (0.1, 1.0, 0.1, -0.75);
    let sigmas = [0.30, 0.15, 1.25];
    let times = [0.25, 0.75];
    let mut sigma = PiecewiseConstantParameter::new(&times, Arc::new(PositiveConstraint));
    for (i, value) in sigmas.into_iter().enumerate() {
        sigma.set_param(i, value)?;
    }
    let positive = |value| {
        ConstantParameter::with_value(value, Arc::new(PositiveConstraint))
            .map(ConstantParameter::into_parameter)
    };
    let model = Arc::new(RwLock::new(PiecewiseTimeDependentHestonModel::new(
        Arc::clone(&r_ts),
        Arc::clone(&q_ts),
        SimpleQuote::new(100.0).into_arc(),
        v0,
        positive(theta)?,
        positive(kappa)?,
        sigma.into_parameter(),
        ConstantParameter::with_value(rho, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))?
            .into_parameter(),
        TimeGrid::from_mandatory_times([0.25, 0.75, 10.0])?,
    )?));
    let gatheral = AnalyticPtdHestonPricer::new(Arc::clone(&model), 144).npv(
        Call,
        100.0,
        maturity_date,
        1.0,
    )?;
    let andersen_piterbarg = AnalyticPtdHestonPricer::with_andersen_piterbarg(
        model,
        FourierIntegration::DiscreteTrapezoid(128),
        1e-12,
    )
    .npv(Call, 100.0, maturity_date, 1.0)?;
    close(gatheral, andersen_piterbarg, 1e-10, "the two formulas");

    let generator = |spot: Real, v0: Real, sigma: Real, grid: &TimeGrid, seed| {
        let process: Arc<dyn StochasticProcess> = Arc::new(HestonProcess::with_discretization(
            Arc::clone(&r_ts),
            Arc::clone(&q_ts),
            SimpleQuote::new(spot).into_arc(),
            v0,
            kappa,
            theta,
            sigma,
            rho,
            HestonDiscretization::QuadraticExponentialMartingale,
        ));
        let numbers = PseudoRandom::make_sequence_generator(2 * (grid.len() - 1), seed)?;
        MultiPathGenerator::new(process, grid, numbers, false)
    };
    let grids = [
        TimeGrid::new(0.25, 6)?,
        TimeGrid::new(0.5, 12)?,
        TimeGrid::new(0.25, 6)?,
    ];
    let mut first = generator(100.0, v0, sigmas[0], &grids[0], 1234)?;
    let mut seeds = MersenneTwisterUniformRng::new(5678);
    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let mut statistics = GeneralStatistics::new();
    let discount = r_ts.discount(maturity_date, false)?;
    for _ in 0..10_000 {
        let mut value = 0.0;
        for antithetic in [false, true] {
            let path = if antithetic {
                first.antithetic()?
            } else {
                first.next_path()?
            };
            let mut spot = path.value[0].values().last().unwrap();
            let mut variance = path.value[1].values().last().unwrap();
            for period in [1, 2] {
                let seed = seeds.next_int32().into();
                let mut next = generator(spot, variance, sigmas[period], &grids[period], seed)?;
                let path = next.next_path()?;
                spot = path.value[0].values().last().unwrap();
                variance = path.value[1].values().last().unwrap();
            }
            value += 0.5 * payoff.value(spot);
        }
        statistics.add(value * discount);
    }
    close(
        statistics.mean()?,
        gatheral,
        3.0 * statistics.error_estimate()?,
        "Monte Carlo",
    );
    Ok(())
}

#[test]
fn test_piecewise_time_dependent_chf_asymptotic() -> Result<()> {
    let today = date(5, Month::July, 2017);
    let maturity_date = date(5, Month::August, 2018);
    let maturity = Real::from(maturity_date - today) / 365.0;
    let curve = flat(today, 0.0);
    let grid = [0.0, 0.01, 0.5, 2.0];
    let v0 = 0.1;
    let sigmas = [0.01, 0.2, 0.6];
    let thetas = [0.16, 0.06, 0.36];
    let kappas = [1.0, 0.3, 4.0];
    let rhos: [Real; 3] = [0.5, -0.75, -0.25];
    let piecewise = |values: [Real; 3], correlation: bool| -> Result<_> {
        let times = &grid[1..3];
        let mut parameter = if correlation {
            PiecewiseConstantParameter::new(times, Arc::new(BoundaryConstraint::new(-1.0, 1.0)))
        } else {
            PiecewiseConstantParameter::new(times, Arc::new(PositiveConstraint))
        };
        for (i, value) in values.into_iter().enumerate() {
            parameter.set_param(i, value)?;
        }
        Ok(parameter.into_parameter())
    };
    let model = PiecewiseTimeDependentHestonModel::new(
        Arc::clone(&curve),
        curve,
        SimpleQuote::new(100.0).into_arc(),
        v0,
        piecewise(thetas, false)?,
        piecewise(kappas, false)?,
        piecewise(sigmas, false)?,
        piecewise(rhos, true)?,
        TimeGrid::from_mandatory_times([0.01, 0.5, 2.0])?,
    )?;

    // ln(chf) tends to (d_inf u + d0) v0 + c_inf u + c0
    let turned = |rho: Real| Complex64::new((1.0 - rho * rho).sqrt(), rho);
    let d_inf = -turned(rhos[0]) / sigmas[0];
    let d0 = Complex64::new(
        kappas[0],
        (2.0 * kappas[0] * rhos[0] - sigmas[0]) / (2.0 * (1.0 - rhos[0] * rhos[0]).sqrt()),
    ) / (sigmas[0] * sigmas[0]);
    let (mut c_inf, mut c0) = (Complex64::ZERO, Complex64::ZERO);
    for i in 0..3 {
        let (kappa, theta, sigma, rho) = (kappas[i], thetas[i], sigmas[i], rhos[i]);
        let tau = maturity.min(grid[i + 1]) - grid[i];
        c_inf += -kappa * theta * tau / sigma * turned(rho);
        c0 += kappa
            * Complex64::new(
                2.0 * kappa,
                (2.0 * kappa * rho - sigma) / (1.0 - rho * rho).sqrt(),
            )
            * tau
            * theta
            / (2.0 * sigma * sigma);
        let next = if i < 2 {
            sigma / sigmas[i + 1] * turned(rhos[i + 1])
        } else {
            Complex64::ZERO
        };
        c0 += 2.0 * kappa * theta / (sigma * sigma)
            * (1.0 - (next - turned(rho)) / (next + turned(rho).conj())).ln();
    }

    let epsilon = 1e-8;
    let limit = andersen_piterbarg_integration_limit(
        -(c_inf + d_inf * v0).re,
        epsilon * M_PI / 100.0,
        v0,
        maturity,
    )?;
    close(limit, 18.691_888_342_7, 1e-5, "integration limit");

    let u = 1e8;
    let expected = ptd_heston_ln_chf(&model, Complex64::new(u, 0.0), maturity)?;
    let asymptotic = (d_inf * u + d0) * v0 + c_inf * u + c0;
    assert!(
        (expected - asymptotic).norm() <= 0.01,
        "{expected} {asymptotic}"
    );

    let value = AnalyticPtdHestonPricer::with_andersen_piterbarg(
        Arc::new(RwLock::new(model)),
        FourierIntegration::DiscreteTrapezoid(128),
        epsilon,
    )
    .npv(Call, 100.0, maturity_date, maturity)?;
    close(value, 17.438_511_625_893_77, 1e-9, "price");
    Ok(())
}

#[test]
fn test_small_sigma_expansion() -> Result<()> {
    let today = date(20, Month::March, 2020);
    let maturity_date = date(20, Month::March, 2022);
    let t = Real::from(maturity_date - today) / 365.0;
    let curve = flat(today, 0.0);
    let sigma = 1e-9;
    let p = parameters(0.03, 1.25, 0.01, sigma, -0.9);
    let model = model(&curve, &curve, 100.0, p);

    let chf = AnalyticHestonPricer::new(Arc::clone(&model)).chf(Complex64::new(0.55, -0.5), t)?;
    let expected = Complex64::new(0.990_463_578_538_352_7, 2.606_934_759_875_211_3e-12);
    assert!((chf - expected).norm() <= 1e-12, "{chf} {expected}");

    let value = AnalyticHestonPricer::with_formula(
        model,
        ComplexLogFormula::AndersenPiterbarg,
        FourierIntegration::GaussLaguerre(192),
        1e-25,
        -0.5,
    )?
    .npv(Call, 120.0, maturity_date, t)?;
    let std_dev = (p.average_variance(t) * t).sqrt();
    let black = black_formula(Call, 120.0, 100.0, std_dev, 1.0, 0.0)?;
    close(value, black, 50.0 * sigma, "price");
    Ok(())
}

#[test]
fn test_small_sigma_expansion_for_exponential_fitting() -> Result<()> {
    let today = date(13, Month::March, 2020);
    let (r_ts, q_ts) = (flat(today, 0.05), flat(today, 0.075));

    let maturity_date = date(14, Month::March, 2021);
    let t = Real::from(maturity_date - today) / 365.0;
    let df = r_ts.discount(maturity_date, false)?;
    let fwd = 100.0 * q_ts.discount(maturity_date, false)? / df;
    let strike = (-0.1 * (0.04 * t).sqrt()).exp() * fwd;
    let expected = black_formula(Call, strike, fwd, (0.04 * t).sqrt(), df, 0.0)?;
    for exponent in 4..=12 {
        let sigma = 0.1_f64.powi(exponent);
        let p = parameters(0.04, 4.0, 0.04, sigma, -0.5);
        let value = ExponentialFittingHestonPricer::new(model(&r_ts, &q_ts, 100.0, p)).npv(
            Call,
            strike,
            maturity_date,
            t,
        )?;
        close(value, expected, 0.01 * sigma, &format!("sigma {sigma:e}"));
    }

    for days in [1, 31, 182, 1850] {
        let maturity_date = today + days;
        let t = Real::from(days) / 365.0;
        let df = r_ts.discount(maturity_date, false)?;
        let fwd = 100.0 * q_ts.discount(maturity_date, false)? / df;
        let mut option_type = Call;
        for kappa in [0.5, 1.0, 4.0] {
            for theta in [0.04, 0.09] {
                for v0 in [0.025, 0.20] {
                    let p = parameters(v0, kappa, theta, 1e-13, -0.8);
                    let pricer = ExponentialFittingHestonPricer::new(model(&r_ts, &q_ts, 100.0, p));
                    let std_dev = (p.average_variance(t) * t).sqrt();
                    let mut strike = 100.0 * (-10.0 * std_dev).exp();
                    while strike < 100.0 * (10.0 * std_dev).exp() {
                        close(
                            pricer.npv(option_type, strike, maturity_date, t)?,
                            black_formula(option_type, strike, fwd, std_dev, df, 0.0)?,
                            1e-10,
                            &format!("{p:?}, {days} days, {option_type:?} {strike}"),
                        );
                        option_type = match option_type {
                            Call => Put,
                            Put => Call,
                        };
                        strike *= 1.2;
                    }
                }
            }
        }
    }
    Ok(())
}

/// Out-of-the-money prices by multi-precision arithmetic
/// (<https://github.com/klausspanderen/HestonExponentialFitting>), for each
/// maturity by moneyness.
const HIGH_PRECISION: [Real; 44] = [
    1.1631865252540813e-58,
    1.06426822273258466e-49,
    6.92896489110422086e-16,
    8.19515526286263236e-06,
    0.000625608178476390504,
    0.00417261379371945684,
    0.000625608178476390504,
    8.19515526286263236e-06,
    1.92308901296741414e-10,
    1.57327901822368115e-23,
    5.7830515043285098e-58,
    3.56081886910098813e-48,
    2.9489071194212509e-23,
    1.54181757781090727e-11,
    0.000367960011879847279,
    0.00493886106106039818,
    0.0227152343265593776,
    0.00493886106106039818,
    0.000367960011879847279,
    3.06653474407784574e-06,
    8.86665241279348934e-11,
    1.51206812371708868e-20,
    4.18506719865401643e-29,
    2.46637786897559908e-15,
    1.75338784910563671e-08,
    0.00284789176080218294,
    0.0199133097064688458,
    0.0776848755698912041,
    0.0199133097064688458,
    0.00284789176080218294,
    0.00012462190796343504,
    2.59755319566692257e-07,
    1.13853114743124721e-12,
    4.27612073892114211e-39,
    1.08387452075906664e-25,
    4.15179522944463802e-11,
    0.00134157732880653131,
    0.029018582813884912,
    0.176405213088554197,
    0.029018582813884912,
    0.00134157732880653131,
    5.43674074281991917e-06,
    6.51443921040230507e-11,
    9.25756999394709285e-21,
];

#[test]
fn test_exponential_fitting_for_strikes_and_maturities() -> Result<()> {
    let today = date(13, Month::May, 2020);
    let (r_ts, q_ts) = (flat(today, 0.0507), flat(today, 0.0469));
    let theta = 0.06;
    let pricer = ExponentialFittingHestonPricer::new(model(
        &r_ts,
        &q_ts,
        1.0,
        parameters(0.04, 2.5, theta, 0.75, -0.6),
    ));
    // C++'s list, in which 2.5 and 1 were meant to be negative
    let moneyness = [-20.0, -10.0, -5.0, 2.5, 1.0, 0.0, 1.0, 2.5, 5.0, 10.0, 20.0];
    let maturities = [
        Period::new(1, TimeUnit::Days),
        Period::new(1, TimeUnit::Months),
        Period::new(1, TimeUnit::Years),
        Period::new(10, TimeUnit::Years),
    ];
    for (maturity, values) in maturities.into_iter().zip(HIGH_PRECISION.chunks(11)) {
        let maturity_date = today + maturity;
        let t = Real::from(maturity_date - today) / 365.0;
        let df = r_ts.discount_time(t, false)?;
        let fwd = q_ts.discount_time(t, false)? / df;
        for (m, out_of_the_money) in moneyness.into_iter().zip(values) {
            let strike = (-m * (theta * t).sqrt()).exp() * fwd;
            for option_type in [Call, Put] {
                let intrinsic = (option_type.sign() * (fwd - strike)).max(0.0) * df;
                close(
                    pricer.npv(option_type, strike, maturity_date, t)?,
                    intrinsic + out_of_the_money,
                    1e-8,
                    &format!("{maturity:?}, moneyness {m}, {option_type:?}"),
                );
            }
        }
    }
    Ok(())
}

#[test]
fn test_heston_engine_integration() -> Result<()> {
    // C++ also takes the upper bound as a function, called when needed
    let integration = FourierIntegration::GaussLobatto {
        rel_tolerance: Some(1e-12),
        abs_tolerance: Some(1e-12),
        max_evaluations: 1000,
    };
    let value = integration.calculate(1.0, |x| x * x, Some(1.0))?;
    close(value, 1.0 / 3.0, 1e-10, "the integral of x^2");
    Ok(())
}

#[test]
fn test_optimal_control_variate_choice() {
    let cases = [
        (0.0225, 2.0, ComplexLogFormula::AsymptoticChF),
        (0.0225, 0.05, ComplexLogFormula::AngledContour),
        (0.5, 2.0, ComplexLogFormula::AngledContour),
    ];
    for (v0, sigma, expected) in cases {
        let p = parameters(v0, 0.1, 0.01, sigma, 0.5);
        assert_eq!(optimal_control_variate(2.0, &p), expected, "{p:?}");
    }
}

#[test]
fn test_asymptotic_control_variate() -> Result<()> {
    let today = date(4, Month::August, 2020);
    let maturity_date = date(4, Month::August, 2022);
    let t = Real::from(maturity_date - today) / 365.0;
    let curve = flat(today, 0.0);
    let theta = 0.01;
    let model = model(
        &curve,
        &curve,
        1.0,
        parameters(0.0225, 0.1, theta, 2.0, 0.5),
    );
    let expected = [
        (-15.0, 0.007_467_642_564_091_8),
        (-10.0, 0.008_680_823_863_233_695),
        (-5.0, 0.010_479_611_906_112_223),
        (0.0, 0.023_590_088_942_038_945),
        (5.0, 0.001_957_578_480_621_170_6),
        (10.0, 0.000_549_031_025_374_890_6),
        (15.0, 0.000_165_711_875_313_469_5),
    ];
    // C++ counts the evaluations, at most 5000; here more are an error
    let optimal = |integration| {
        AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            ComplexLogFormula::OptimalCV,
            integration,
            1e-25,
            -0.5,
        )
    };
    let pricers: [Box<dyn HestonOptionPricer>; 3] = [
        Box::new(optimal(FourierIntegration::GaussLobatto {
            rel_tolerance: Some(1e-10),
            abs_tolerance: Some(1e-10),
            max_evaluations: 5000,
        })?),
        Box::new(optimal(FourierIntegration::GaussLaguerre(96))?),
        Box::new(ExponentialFittingHestonPricer::new(Arc::clone(&model))),
    ];
    for (i, pricer) in pricers.iter().enumerate() {
        for (moneyness, expected) in expected {
            let strike = (-moneyness * (theta * t).sqrt()).exp();
            let option_type = if strike > 1.0 { Call } else { Put };
            close(
                pricer.npv(option_type, strike, maturity_date, t)?,
                expected,
                5e-8,
                &format!("pricer {i}, moneyness {moneyness}"),
            );
        }
    }
    Ok(())
}

#[test]
fn test_optimal_alpha_k_min() -> Result<()> {
    // figure 3 of Andersen and Lake (2018)
    let today = date(1, Month::January, 2023);
    let maturity_date = date(1, Month::April, 2024);
    let t = Real::from(maturity_date - today) / 365.0;
    let curve = flat(today, 0.0);
    let p = parameters(0.01, 0.1, 0.01, 2.0, 0.8);
    let model = model(&curve, &curve, 150.0, p);
    let strike = 100.0;
    let (alpha, _) = OptimalAlpha::new(1.0, 150.0, p).smaller_minus_one(strike)?;
    close(alpha, -3.71, 0.0051, "alpha");

    let lobatto = |formula, max_evaluations| {
        AnalyticHestonPricer::with_formula(
            Arc::clone(&model),
            formula,
            FourierIntegration::GaussLobatto {
                rel_tolerance: None,
                abs_tolerance: Some(1e-12),
                max_evaluations,
            },
            1e-25,
            -0.5,
        )?
        .npv(Call, strike, maturity_date, t)
    };
    let expected = lobatto(ComplexLogFormula::Gatheral, 100_000)?;
    let angled = lobatto(ComplexLogFormula::AngledContour, 5000)?;
    close(angled, expected, 1e-10 * expected, "angled contour");
    let fitted = ExponentialFittingHestonPricer::new(Arc::clone(&model)).npv(
        Call,
        strike,
        maturity_date,
        t,
    )?;
    close(fitted, expected, 1e-8 * expected, "exponential fitting");
    Ok(())
}

#[test]
fn test_optimal_alpha_k_max() -> Result<()> {
    // kappa - sigma rho above 0; below it, before and after the cut-off
    // time; and 0
    let cases = [
        (1.2, 0.2, -0.8, 3.22615),
        (1.2, 1.5, 0.9, 0.31137),
        (1.2, 2.25, 0.9, 0.11940),
        (1.0, 2.0, 0.5, 0.28006),
    ];
    for (kappa, sigma, rho, expected) in cases {
        let p = parameters(0.1, kappa, 0.2, sigma, rho);
        let search = OptimalAlpha::new(2.0, 75.0, p);
        let (alpha, _) = search.greater_zero(100.0)?;
        close(alpha, expected, 1e-4, &format!("{p:?}"));
        // the moments exist up to the bounds, which the maturity sets
        close(search.explosion_time(search.max()? + 1.0), 2.0, 1e-5, "max");
        close(search.explosion_time(search.min()? + 1.0), 2.0, 1e-5, "min");
        assert!(alpha < search.max()?);
    }
    Ok(())
}

#[test]
fn test_heston_black_vol_surface_atm_level() -> Result<()> {
    let today = date(4, Month::March, 2026);
    let (r_ts, q_ts) = (flat(today, 0.05), flat(today, 0.02));
    let surface = HestonBlackVolSurface::new(model(
        &r_ts,
        &q_ts,
        100.0,
        parameters(0.04, 1.0, 0.04, 0.3, -0.5),
    ))?;
    for t in [0.25, 1.0, 5.0] {
        let expected = 100.0 * q_ts.discount_time(t, false)? / r_ts.discount_time(t, false)?;
        let level = BlackVolTermStructure::atm_level(&surface, t);
        close(level.unwrap(), expected, 1e-12, &format!("time {t}"));
    }
    Ok(())
}

#[test]
fn control_variates_are_refused_where_they_do_not_exist() {
    let today = date(1, Month::January, 2022);
    let curve = flat(today, 0.0);
    let model = model(
        &curve,
        &curve,
        100.0,
        parameters(0.04, 1.0, 0.04, 0.3, -0.5),
    );
    let price = |pricer: &ExponentialFittingHestonPricer, kind: OptionType| {
        pricer.npv(kind, 110.0, date(1, Month::January, 2023), 1.0)
    };
    let pricer = ExponentialFittingHestonPricer::new(model);
    for formula in [
        ComplexLogFormula::Gatheral,
        ComplexLogFormula::BranchCorrection,
    ] {
        assert!(price(&pricer.clone().with_control_variate(formula), Call).is_err());
    }
    // another scale or contour gives the same price
    let expected = price(&pricer, Put).unwrap();
    for other in [
        pricer.clone().with_scaling(1.0),
        pricer
            .with_control_variate(ComplexLogFormula::AndersenPiterbarg)
            .with_alpha(-0.4),
    ] {
        close(price(&other, Put).unwrap(), expected, 1e-8, "price");
    }
}
