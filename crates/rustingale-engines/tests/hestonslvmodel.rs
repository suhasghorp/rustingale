//! The cases of `test-suite/hestonslvmodel.cpp` that price with engines; the
//! others are in `rustingale-models/tests/hestonslvmodel.rs`.
//!
//! C++ has four of these commented out. They pass here, but take one to three
//! minutes each, so they run only with `cargo test -- --ignored`:
//! `testFDMCalibration`, `testBarrierPricingMixedModels`,
//! `testForwardSkewSLV` and
//! `testBarrierPricingMixedModelsMonteCarloVsFdmPricing`.

use std::sync::{Arc, RwLock};

use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{
    CashOrNothingPayoff, PlainVanillaPayoff, Quote, Real, SimpleQuote, Size, Time, Volatility,
};
use rustingale_engines::mc_simulation::{McAccuracy, McTimeSteps};
use rustingale_engines::{
    AnalyticDoubleBarrierBinaryEngine, AnalyticEuropeanEngine, AnalyticHestonEngine,
    FdBlackScholesBarrierEngine, FdBlackScholesVanillaEngine, FdHestonBarrierEngine,
    FdHestonDoubleBarrierEngine, FdHestonVanillaEngine, ForwardVanillaEngine,
    McEuropeanHestonEngine,
};
use rustingale_instruments::{
    BarrierOption, BarrierType, DoubleBarrierOption, DoubleBarrierType, ForwardVanillaOption,
    OptionResults, PricingEngine, VanillaOption, implied_volatility,
};
use rustingale_math::interpolations::Extrapolator;
use rustingale_math::matrix::Matrix;
use rustingale_math::randomnumbers::{
    DirectionIntegers, PseudoRandom, SobolBrownianBridgeRsg, SobolBrownianGeneratorOrdering,
};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::finitedifferences::FdmSchemeDesc;
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::stochastic_process::StochasticProcess;
use rustingale_models::equity::{
    AnalyticHestonPricer, ComplexLogFormula, FdmHestonGreensAlgorithm, FdmSquareRootTransform,
    FourierIntegration, HestonBlackVolSurface, HestonModel, HestonSlvFdmModel,
    HestonSlvFokkerPlanckFdmParams, HestonSlvMcModel,
};
use rustingale_models::finitedifferences::FdmBlackScholesVolatility;
use rustingale_models::marketmodels::{
    BrownianGeneratorFactory, MtBrownianGeneratorFactory, SobolBrownianGeneratorFactory,
    SobolBrownianOrdering,
};
use rustingale_models::processes::{
    GeneralizedBlackScholesProcess, HestonProcess, HestonSLVProcess,
};
use rustingale_models::rnd::LocalVolRndCalculator;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceSurfaceExtrapolation, BlackVolTermStructure,
    FixedLocalVolSurface, LocalConstantVol, LocalVolSurface, LocalVolTermStructure,
    NoExceptLocalVolSurface,
};
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

type SharedModel = Arc<RwLock<HestonModel>>;

const SPOT: Real = 100.0;

/// Reference date, day counter and curves of a case.
struct Market {
    today: Date,
    dc: DayCounter,
    spot: Arc<dyn Quote>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
}

impl Market {
    fn new(today: Date, dc: DayCounter, r: Real, q: Real) -> Self {
        let flat = |rate| -> Arc<dyn YieldTermStructure> {
            Arc::new(FlatForward::continuous(today, rate, dc.clone()).unwrap())
        };
        Self {
            today,
            spot: SimpleQuote::new(SPOT).into_arc(),
            r_ts: flat(r),
            q_ts: flat(q),
            dc,
        }
    }

    fn flat_vol(&self, vol: Volatility) -> Arc<dyn BlackVolTermStructure> {
        Arc::new(BlackConstantVol::new(
            self.today,
            Calendar::new(NullCalendar::new()),
            vol,
            self.dc.clone(),
        ))
    }

    fn constant_local_vol(&self, vol: Volatility) -> Arc<dyn LocalVolTermStructure> {
        Arc::new(LocalConstantVol::new(self.today, vol, self.dc.clone()))
    }

    fn black_scholes(
        &self,
        vol: Arc<dyn BlackVolTermStructure>,
    ) -> Arc<GeneralizedBlackScholesProcess> {
        Arc::new(GeneralizedBlackScholesProcess::new(
            Arc::clone(&self.spot),
            Arc::clone(&self.q_ts),
            Arc::clone(&self.r_ts),
            vol,
        ))
    }

    fn heston(&self, parameters: Parameters) -> Arc<HestonProcess> {
        let Parameters {
            v0,
            kappa,
            theta,
            sigma,
            rho,
        } = parameters;
        Arc::new(HestonProcess::new(
            Arc::clone(&self.r_ts),
            Arc::clone(&self.q_ts),
            Arc::clone(&self.spot),
            v0,
            kappa,
            theta,
            sigma,
            rho,
        ))
    }

    fn heston_model(&self, parameters: Parameters) -> SharedModel {
        shared(HestonModel::new(self.heston(parameters)).unwrap())
    }

    /// The local volatility of `black_vol`, `overwrite` where there is none.
    fn local_vol(
        &self,
        black_vol: Arc<dyn BlackVolTermStructure>,
        overwrite: Volatility,
    ) -> NoExceptLocalVolSurface {
        NoExceptLocalVolSurface::new(
            LocalVolSurface::with_quote(
                black_vol,
                Arc::clone(&self.r_ts),
                Arc::clone(&self.q_ts),
                Arc::clone(&self.spot),
            ),
            overwrite,
        )
    }

    /// C++'s `getFixedLocalVolFromHeston`: the local volatility of a Heston
    /// model with mean-reversion level `theta`, on the grid of a local
    /// volatility density.
    fn fixed_local_vol(
        &self,
        model: &SharedModel,
        theta: Real,
        time_grid: &TimeGrid,
    ) -> FixedLocalVolSurface {
        let pricer = AnalyticHestonPricer::with_formula(
            Arc::clone(model),
            ComplexLogFormula::AndersenPiterbarg,
            FourierIntegration::GaussLaguerre(32),
            1e-25,
            -0.5,
        )
        .unwrap();
        let surface = HestonBlackVolSurface::with_pricer(Arc::clone(model), pricer).unwrap();
        let local_vol: Arc<dyn LocalVolTermStructure> =
            Arc::new(self.local_vol(Arc::new(surface), theta.sqrt()));
        let density = LocalVolRndCalculator::with_time_grid(
            Arc::clone(&self.spot),
            Arc::clone(&self.r_ts),
            Arc::clone(&self.q_ts),
            Arc::clone(&local_vol),
            time_grid.clone(),
            101,
            0.1,
            1e-6,
            10_000,
            None,
        )
        .unwrap();
        let times = &time_grid.times()[1..];
        let strikes: Vec<Vec<Real>> = times
            .iter()
            .map(|&t| {
                let mesher = density.mesher(t).unwrap();
                mesher.locations().iter().map(|x| x.exp()).collect()
            })
            .collect();
        let mut values = Matrix::zeros(strikes[0].len(), times.len());
        for (i, (&t, slice)) in times.iter().zip(&strikes).enumerate() {
            for (j, &s) in slice.iter().enumerate() {
                values[(j, i)] = local_vol.local_vol_time(t, s, true).unwrap();
            }
        }
        FixedLocalVolSurface::from_times_and_strikes(
            self.today,
            times,
            strikes,
            values,
            self.dc.clone(),
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
            BlackVarianceSurfaceExtrapolation::ConstantExtrapolation,
        )
        .unwrap()
    }
}

/// Heston parameters.
#[derive(Clone, Copy)]
struct Parameters {
    v0: Real,
    kappa: Real,
    theta: Real,
    sigma: Real,
    rho: Real,
}

fn shared(model: HestonModel) -> SharedModel {
    Arc::new(RwLock::new(model))
}

fn isda() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn years(n: i32) -> Period {
    Period::new(n, TimeUnit::Years)
}

fn vanilla(payoff: PlainVanillaPayoff, expiry: Date) -> VanillaOption {
    VanillaOption::new(payoff, Exercise::european(expiry))
}

fn price<I, E: PricingEngine<I, Results = OptionResults>>(engine: &E, option: &I) -> Real {
    engine.calculate(option).unwrap().value
}

fn sobol_factory() -> Arc<dyn BrownianGeneratorFactory> {
    Arc::new(SobolBrownianGeneratorFactory::new(
        SobolBrownianOrdering::Diagonal,
        1234,
        DirectionIntegers::JoeKuoD7,
    ))
}

/// C++'s `plainParams`.
fn plain_params() -> HestonSlvFokkerPlanckFdmParams {
    HestonSlvFokkerPlanckFdmParams::default()
}

/// C++'s `logParams` of the calibration test; the pricing tests use a
/// smaller grid.
fn log_params() -> HestonSlvFokkerPlanckFdmParams {
    HestonSlvFokkerPlanckFdmParams {
        x_grid: 301,
        v_grid: 601,
        t_max_steps_per_year: 2000,
        t_min_steps_per_year: 30,
        t_step_number_decay: 2.0,
        v_lower_eps: 1e-5,
        v_upper_eps: 1e-5,
        v_min: 0.000_002_5,
        v_lower_bound_density: 0.1,
        v_upper_bound_density: 0.9,
        leverage_fct_prop_eps: 1e-5,
        trafo_type: FdmSquareRootTransform::Log,
        ..plain_params()
    }
}

fn small_log_params() -> HestonSlvFokkerPlanckFdmParams {
    HestonSlvFokkerPlanckFdmParams {
        x_grid: 201,
        v_grid: 401,
        t_max_steps_per_year: 1000,
        ..log_params()
    }
}

/// C++'s `powerParams`.
fn power_params() -> HestonSlvFokkerPlanckFdmParams {
    HestonSlvFokkerPlanckFdmParams {
        x_grid: 401,
        v_grid: 801,
        local_vol_eps_prob: 1e-3,
        v_lower_eps: 1e-6,
        v_upper_eps: 1e-6,
        v_min: 0.001,
        v_lower_bound_density: 0.001,
        v_upper_bound_density: 1.0,
        greens_algorithm: FdmHestonGreensAlgorithm::Gaussian,
        trafo_type: FdmSquareRootTransform::Power,
        ..log_params()
    }
}

/// C++'s `lsvCalibrationTest`: with the leverage function the Heston model
/// gives back vanilla options at the local volatility, 30%.
fn check_fdm_calibration(parameters: Parameters, params: HestonSlvFokkerPlanckFdmParams) {
    const LOCAL_VOL: Volatility = 0.3;
    let market = Market::new(
        Date::new(2, Month::June, 2015).unwrap(),
        DayCounter::new(Actual365Fixed::new()),
        0.035,
        0.01,
    );
    let model = market.heston_model(parameters);
    let leverage = HestonSlvFdmModel::new(
        market.constant_local_vol(LOCAL_VOL),
        Arc::clone(&model),
        Date::new(2, Month::June, 2020).unwrap(),
        params,
        false,
        Vec::new(),
        1.0,
    )
    .leverage_function()
    .unwrap();
    let analytic = AnalyticEuropeanEngine::new(market.black_scholes(market.flat_vol(LOCAL_VOL)));
    for months in [3, 6, 9, 12, 24, 36, 60] {
        let expiry = market.today + Period::new(months, TimeUnit::Months);
        let per_year = 51 * months as Size / 12;
        let (t_grid, x_grid) = if months <= 3 {
            (per_year.max(101), 401)
        } else {
            (per_year.max(51), 201)
        };
        let engine = FdHestonVanillaEngine::new(Arc::clone(&model))
            .with_t_grid(t_grid)
            .with_x_grid(x_grid)
            .with_v_grid(101)
            .with_scheme(FdmSchemeDesc::modified_craig_sneyd())
            .with_leverage_function(Arc::clone(&leverage) as Arc<dyn LocalVolTermStructure>);
        for strike in [50.0, 75.0, 80.0, 90.0, 100.0, 110.0, 125.0, 150.0] {
            let option_type = if strike > SPOT { Call } else { Put };
            let option = vanilla(PlainVanillaPayoff::new(option_type, strike), expiry);
            let calculated = price(&engine, &option);
            let expected = analytic.calculate(&option).unwrap();
            let vol_error = (calculated - expected.value) / expected.vega.unwrap();
            assert!(
                vol_error.abs() <= 0.001,
                "strike {strike}, {months} months: {calculated}, expected {}, {} bp",
                expected.value,
                1e4 * vol_error
            );
        }
    }
}

const fn calibration_parameters(v0: Real, theta: Real, sigma: Real) -> Parameters {
    Parameters {
        v0,
        kappa: 1.0,
        theta,
        sigma,
        rho: -0.75,
    }
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_fdm_calibration_plain() {
    check_fdm_calibration(calibration_parameters(0.09, 0.06, 0.1), plain_params());
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_fdm_calibration_log() {
    let sigma = 0.2_f64.sqrt();
    check_fdm_calibration(calibration_parameters(0.09, 0.06, sigma), log_params());
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_fdm_calibration_log_rising_variance() {
    let sigma = 0.2_f64.sqrt();
    check_fdm_calibration(calibration_parameters(0.06, 0.09, sigma), log_params());
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_fdm_calibration_power() {
    check_fdm_calibration(calibration_parameters(0.09, 0.06, 0.2), power_params());
}

#[test]
fn test_barrier_pricing_via_heston_local_vol() {
    let market = Market::new(
        Date::new(5, Month::November, 2015).unwrap(),
        isda(),
        0.1,
        0.025,
    );
    let model = market.heston_model(Parameters {
        v0: 0.19,
        kappa: 2.0,
        theta: 0.09,
        sigma: 0.8,
        rho: -0.75,
    });
    let surface = HestonBlackVolSurface::new(Arc::clone(&model)).unwrap();
    let heston = AnalyticHestonEngine::with_laguerre(model, 164);

    for strike in [50.0, 75.0, 100.0, 125.0, 150.0, 200.0, 400.0] {
        for months in [1, 2, 3, 4, 5, 6, 9, 12, 18, 24, 36, 60] {
            let expiry = market.today + Period::new(months, TimeUnit::Months);
            let t = market.dc.year_fraction(market.today, expiry);
            let implied_vol = surface.black_vol_time(t, strike, true).unwrap();
            let process = market.black_scholes(market.flat_vol(implied_vol));
            let option_type = if SPOT < strike { Call } else { Put };
            let option = vanilla(PlainVanillaPayoff::new(option_type, strike), expiry);

            let expected = price(&AnalyticEuropeanEngine::new(Arc::clone(&process)), &option);
            let of_heston = price(&heston, &option);
            let local_vol_engine = FdBlackScholesVanillaEngine::new(process)
                .with_t_grid(201)
                .with_x_grid(801)
                .with_scheme(FdmSchemeDesc::douglas())
                .with_volatility(FdmBlackScholesVolatility::Local {
                    illegal_local_vol_overwrite: None,
                });
            let of_local_vol = price(&local_vol_engine, &option);
            for (what, calculated) in [("Heston", of_heston), ("local vol", of_local_vol)] {
                assert!(
                    (calculated - expected).abs() <= 1e-3,
                    "{what}, strike {strike}, {months} months: {calculated}, expected {expected}"
                );
            }
        }
    }
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_barrier_pricing_mixed_models() {
    let market = Market::new(
        Date::new(5, Month::November, 2015).unwrap(),
        isda(),
        0.05,
        0.02,
    );
    let expiry = market.today + years(1);
    let parameters = Parameters {
        v0: 0.19,
        kappa: 2.0,
        theta: 0.09,
        sigma: 0.4,
        rho: -0.75,
    };
    let model = market.heston_model(parameters);
    let surface: Arc<dyn BlackVolTermStructure> =
        Arc::new(HestonBlackVolSurface::new(Arc::clone(&model)).unwrap());
    let local_vol: Arc<dyn LocalVolTermStructure> =
        Arc::new(market.local_vol(Arc::clone(&surface), 0.3));
    let option = BarrierOption::new(
        BarrierType::DownOut,
        10.0,
        0.0,
        PlainVanillaPayoff::new(Put, SPOT),
        Exercise::european(expiry),
    );
    let check = |results: OptionResults, expected: Real, what: &str| {
        let delta = results.delta.unwrap();
        assert!(
            (delta - expected).abs() <= 0.001,
            "{what}: delta {delta}, expected {expected}"
        );
    };

    let heston = FdHestonBarrierEngine::new(model)
        .with_t_grid(26)
        .with_x_grid(101)
        .with_v_grid(51);
    check(heston.calculate(&option).unwrap(), -0.342_059, "Heston");
    let local = FdBlackScholesBarrierEngine::new(market.black_scholes(surface))
        .with_t_grid(26)
        .with_x_grid(101)
        .with_scheme(FdmSchemeDesc::douglas())
        .with_volatility(FdmBlackScholesVolatility::Local {
            illegal_local_vol_overwrite: Some(0.3),
        });
    check(local.calculate(&option).unwrap(), -0.439_068, "local vol");

    let params = HestonSlvFokkerPlanckFdmParams {
        x_grid: 51,
        v_grid: 201,
        t_min_steps_per_year: 100,
        ..plain_params()
    };
    for (eta, expected) in [
        (0.1, -0.429_475),
        (0.2, -0.419_749),
        (0.3, -0.410_055),
        (0.4, -0.400_339),
        (0.5, -0.390_616),
        (0.6, -0.380_888),
        (0.7, -0.371_156),
        (0.8, -0.361_425),
        (0.9, -0.351_699),
        (1.0, -0.341_995),
    ] {
        let mixed = market.heston_model(Parameters {
            sigma: eta * parameters.sigma,
            ..parameters
        });
        let leverage = HestonSlvFdmModel::new(
            Arc::clone(&local_vol),
            Arc::clone(&mixed),
            expiry,
            params,
            false,
            Vec::new(),
            1.0,
        )
        .leverage_function()
        .unwrap();
        let engine = FdHestonBarrierEngine::new(mixed)
            .with_t_grid(201)
            .with_x_grid(801)
            .with_v_grid(201)
            .with_leverage_function(leverage);
        check(
            engine.calculate(&option).unwrap(),
            expected,
            &format!("stochastic local vol, eta {eta}"),
        );
    }
}

#[test]
fn test_monte_carlo_vs_fdm_pricing() {
    let market = Market::new(
        Date::new(5, Month::December, 2015).unwrap(),
        isda(),
        0.05,
        0.02,
    );
    let expiry = market.today + years(1);
    let parameters = Parameters {
        v0: 0.19,
        kappa: 2.0,
        theta: 0.18,
        sigma: 0.8,
        rho: -0.75,
    };
    let leverage = market.constant_local_vol(0.25);
    let process = HestonSLVProcess::new(market.heston(parameters), Arc::clone(&leverage));
    let monte_carlo = McEuropeanHestonEngine::<PseudoRandom, HestonSLVProcess>::new(
        Arc::new(process),
        McTimeSteps::PerYear(100),
        McAccuracy::Samples(10_000),
    )
    .unwrap()
    .with_antithetic_variate(true)
    .with_seed(1234);
    let fdm = |sigma, mixing_factor| {
        FdHestonVanillaEngine::new(market.heston_model(Parameters {
            sigma,
            ..parameters
        }))
        .with_t_grid(51)
        .with_x_grid(401)
        .with_v_grid(101)
        .with_scheme(FdmSchemeDesc::modified_craig_sneyd())
        .with_leverage_function(Arc::clone(&leverage))
        .with_mixing_factor(mixing_factor)
    };
    let plain = fdm(0.8, 1.0);
    let mixed = fdm(8.0, 0.1);
    for strike in [SPOT, 1.1 * SPOT] {
        let option = vanilla(PlainVanillaPayoff::new(Call, strike), expiry);
        let expected = price(&plain, &option);
        let simulated = monte_carlo.calculate(&option).unwrap();
        let error = simulated.error_estimate.unwrap();
        assert!(error <= 0.1, "Monte Carlo error {error}");
        assert!(
            (simulated.value - expected).abs() <= 2.3 * error,
            "strike {strike}: Monte Carlo {} ± {error}, finite differences {expected}",
            simulated.value
        );
        // ten times the vol of vol at a tenth of the mixing factor; C++
        // asks for equality
        let with_mixing = price(&mixed, &option);
        assert!(
            (with_mixing - expected).abs() < 1e-12 * expected,
            "strike {strike}: {with_mixing} with mixing, {expected} without"
        );
    }
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
#[expect(clippy::too_many_lines, reason = "both calibrations, then the pricing")]
fn test_forward_skew_slv() {
    const FLAT_LOCAL_VOL: Volatility = 0.3;
    const PATHS: Size = 40_000;
    let market = Market::new(
        Date::new(5, Month::January, 2017).unwrap(),
        isda(),
        0.05,
        0.02,
    );
    let expiry = market.today + years(2);
    let reset = market.today + years(1);
    let process = market.heston(Parameters {
        v0: 0.09,
        kappa: 2.0,
        theta: 0.06,
        sigma: 0.6,
        rho: -0.75,
    });
    let model = shared(HestonModel::new(Arc::clone(&process)).unwrap());
    let local_vol = market.constant_local_vol(FLAT_LOCAL_VOL);
    let by_monte_carlo = HestonSlvMcModel::new(
        Arc::clone(&local_vol),
        Arc::clone(&model),
        Arc::new(MtBrownianGeneratorFactory::new(1234)),
        expiry,
        182,
        200,
        PATHS,
        &[],
        1.0,
    )
    .unwrap()
    .leverage_function()
    .unwrap();
    let by_finite_differences = HestonSlvFdmModel::new(
        local_vol,
        model,
        expiry,
        small_log_params(),
        false,
        Vec::new(),
        1.0,
    )
    .leverage_function()
    .unwrap();

    let reset_time = market.dc.year_fraction(market.today, reset);
    let maturity = market.dc.year_fraction(market.today, expiry);
    let grid = TimeGrid::from_mandatory_times_with_steps([reset_time, maturity], 100).unwrap();
    let steps = grid.len() - 1;
    let reset_index = grid.closest_index(reset_time);

    let cases = [
        (0.5, 0.37804),
        (0.7, 0.346_608),
        (0.8, 0.330_682),
        (0.9, 0.314_978),
        (1.0, 0.300_399),
        (1.1, 0.287_273),
        (1.25, 0.272_916),
        (1.5, 0.26518),
        (1.75, 0.268_663),
        (2.0, 0.277_052),
    ];
    let payoff = |strike: Real, performance: Real| {
        if strike < 1.0 {
            (strike - performance).max(0.0)
        } else {
            (performance - strike).max(0.0)
        }
    };
    // C++ allows 0.002 for both. Its Monte Carlo calibration extrapolates the
    // leverage function linearly at the grid times where constant
    // extrapolation is asked for; without that fault, which Rust doesn't have,
    // the largest difference is 0.0021 instead of 0.0015.
    for (method, leverage, tolerance) in [
        ("Monte Carlo", by_monte_carlo, 0.0025),
        ("finite differences", by_finite_differences, 0.002),
    ] {
        let slv = Arc::new(HestonSLVProcess::new(Arc::clone(&process), leverage));
        let factors = slv.factors();
        let rsg = SobolBrownianBridgeRsg::new(
            factors,
            steps,
            SobolBrownianGeneratorOrdering::Diagonal,
            0,
            DirectionIntegers::JoeKuoD7,
        )
        .unwrap();
        let mut generator =
            MultiPathGenerator::new(slv as Arc<dyn StochasticProcess>, &grid, rsg, false).unwrap();
        let mut stats = vec![GeneralStatistics::new(); cases.len()];
        for _ in 0..5 * PATHS {
            let mut values = [0.0; 10];
            for antithetic in [false, true] {
                let path = if antithetic {
                    generator.antithetic().unwrap()
                } else {
                    generator.next_path().unwrap()
                };
                // C++ reads the spot one step before either date, and its
                // expected volatilities are those of that reading
                let at_reset = path.value[0][reset_index - 1];
                let performance = path.value[0][steps - 1] / at_reset;
                for (value, (strike, _)) in values.iter_mut().zip(cases) {
                    *value += 0.5 * at_reset * payoff(strike, performance);
                }
            }
            for (stats, value) in stats.iter_mut().zip(values) {
                stats.add(value);
            }
        }
        let discount = market.r_ts.discount_time(maturity, false).unwrap();
        for (stats, (strike, expected)) in stats.iter().zip(cases) {
            let option = ForwardVanillaOption::new(
                strike,
                reset,
                PlainVanillaPayoff::new(if strike < 1.0 { Put } else { Call }, strike),
                Exercise::european(expiry),
            )
            .unwrap();
            let vol = implied_volatility(
                stats.mean().unwrap() * discount,
                1e-8,
                200,
                1e-4,
                2.0,
                |vol| {
                    let process = market.black_scholes(market.flat_vol(vol));
                    Ok(ForwardVanillaEngine::analytic(process)
                        .calculate(&option)?
                        .value)
                },
            )
            .unwrap();
            assert!(
                (vol - expected).abs() <= tolerance,
                "{method}, strike {strike}: {vol}, expected {expected}"
            );
        }
    }
}

/// Figure 8.8 of Iain J. Clark, "Foreign Exchange Option Pricing": the
/// stochastic local volatility price of a double no-touch option less the
/// Black-Scholes one, by the distance of the barriers.
#[test]
fn test_moustache_graph() {
    let market = Market::new(
        Date::new(5, Month::January, 2016).unwrap(),
        isda(),
        0.02,
        0.01,
    );
    let expiry = market.today + years(1);
    let parameters = Parameters {
        v0: 0.09,
        kappa: 1.0,
        theta: 0.06,
        sigma: 0.8,
        rho: -0.8,
    };
    let model = market.heston_model(parameters);
    let at_the_money = vanilla(PlainVanillaPayoff::new(Call, SPOT), expiry);
    let heston = AnalyticHestonEngine::new(Arc::clone(&model));
    let implied_vol =
        implied_volatility(price(&heston, &at_the_money), 1e-4, 100, 1e-7, 4.0, |vol| {
            let process = market.black_scholes(market.flat_vol(vol));
            Ok(AnalyticEuropeanEngine::new(process)
                .calculate(&at_the_money)?
                .value)
        })
        .unwrap();
    let black_scholes =
        AnalyticDoubleBarrierBinaryEngine::new(market.black_scholes(market.flat_vol(implied_vol)));

    let weeks: Vec<Time> = (1..=53)
        .map(|n| market.today + 7 * n)
        .take_while(|&date| date <= expiry)
        .map(|date| market.dc.year_fraction(market.today, date))
        .collect();
    let time_grid = TimeGrid::from_mandatory_times(weeks).unwrap();
    let local_vol = market.fixed_local_vol(&model, parameters.theta, &time_grid);

    let mixed = market.heston_model(Parameters {
        sigma: 0.9 * parameters.sigma,
        ..parameters
    });
    let leverage = HestonSlvMcModel::new(
        Arc::new(local_vol),
        Arc::clone(&mixed),
        sobol_factory(),
        expiry,
        182,
        100,
        20_000,
        &[],
        1.0,
    )
    .unwrap()
    .leverage_function()
    .unwrap();
    let engine = FdHestonDoubleBarrierEngine::new(mixed)
        .with_t_grid(51)
        .with_x_grid(101)
        .with_v_grid(31)
        .with_leverage_function(leverage);

    let expected = [
        0.0334, 0.1141, 0.1319, 0.0957, 0.0464, 0.0058, -0.0192, -0.0293, -0.0297, -0.0251,
        -0.0192, -0.0134, -0.0084, -0.0045, -0.0015, 0.0005, 0.0017, 0.0020,
    ];
    for (i, expected) in expected.into_iter().enumerate() {
        let distance = 10.0 + 5.0 * i as Real;
        let option = DoubleBarrierOption::new(
            DoubleBarrierType::KnockOut,
            (SPOT - distance).max(1e-2),
            SPOT + distance,
            0.0,
            CashOrNothingPayoff::new(Call, 0.0, 1.0),
            Exercise::european(expiry),
        );
        let difference = price(&engine, &option) - price(&black_scholes, &option);
        assert!(
            (difference - expected).abs() <= 1e-2,
            "barriers {distance} away: {difference}, expected {expected}"
        );
    }
}

#[test]
#[ignore = "takes a minute or more; commented out in C++"]
fn test_barrier_pricing_mixed_models_monte_carlo_vs_fdm_pricing() {
    const EPSILON: Real = 0.015;
    let market = Market::new(Date::new(1, Month::July, 2021).unwrap(), isda(), 0.02, 0.01);
    let expiry = market.today + years(2);
    let maturity = market.dc.year_fraction(market.today, expiry);
    let model = market.heston_model(Parameters {
        v0: 0.09,
        kappa: 2.0,
        theta: 0.12,
        sigma: 0.8,
        rho: -0.25,
    });
    // the model of the implied volatilities to calibrate to
    let target = Parameters {
        v0: 0.1,
        kappa: 1.5,
        theta: 0.11,
        sigma: 0.9,
        rho: -0.2,
    };
    let target_model = market.heston_model(target);
    let mut local_vol = market.fixed_local_vol(
        &target_model,
        target.theta,
        &TimeGrid::new(maturity, 20).unwrap(),
    );
    local_vol.enable_extrapolation();
    let local_vol: Arc<dyn LocalVolTermStructure> = Arc::new(local_vol);

    let payoff = PlainVanillaPayoff::new(Call, 100.0);
    let european = vanilla(payoff, expiry);
    let barrier = BarrierOption::new(
        BarrierType::UpOut,
        110.0,
        0.0,
        payoff,
        Exercise::european(expiry),
    );
    let expected = price(&AnalyticHestonEngine::new(target_model), &european);

    for mixing_factor in [1.0, 0.64, 0.3] {
        let by_finite_differences = HestonSlvFdmModel::new(
            Arc::clone(&local_vol),
            Arc::clone(&model),
            expiry,
            small_log_params(),
            false,
            Vec::new(),
            mixing_factor,
        )
        .leverage_function()
        .unwrap();
        let by_monte_carlo = HestonSlvMcModel::new(
            Arc::clone(&local_vol),
            Arc::clone(&model),
            sobol_factory(),
            expiry,
            365,
            201,
            65_536,
            &[],
            mixing_factor,
        )
        .unwrap()
        .leverage_function()
        .unwrap();
        let [(european1, barrier1), (european2, barrier2)] =
            [by_finite_differences, by_monte_carlo].map(|leverage| {
                let of_european = FdHestonVanillaEngine::new(Arc::clone(&model))
                    .with_leverage_function(Arc::clone(&leverage) as Arc<dyn LocalVolTermStructure>)
                    .with_mixing_factor(mixing_factor);
                let of_barrier = FdHestonBarrierEngine::new(Arc::clone(&model))
                    .with_leverage_function(leverage)
                    .with_mixing_factor(mixing_factor);
                (price(&of_european, &european), price(&of_barrier, &barrier))
            });
        for (what, calculated, expected) in [
            ("finite differences", european1, expected),
            ("Monte Carlo", european2, expected),
            ("barrier", barrier1, barrier2),
        ] {
            assert!(
                (calculated - expected).abs() <= EPSILON * expected,
                "{what}, mixing factor {mixing_factor}: {calculated}, expected {expected}"
            );
        }
    }
}
