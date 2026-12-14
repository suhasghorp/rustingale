//! Port of QuantLib `test-suite/swingoption.cpp`.

use std::sync::Arc;

use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, Rate, Real, SimpleQuote, Size, VanillaForwardPayoff,
};
use rustingale_engines::{
    AnalyticEuropeanEngine, FdBlackScholesVanillaEngine, FdSimpleBsSwingEngine,
};
use rustingale_experimental::{
    ExtOuWithJumpsProcess, ExtendedOrnsteinUhlenbeckDiscretization,
    ExtendedOrnsteinUhlenbeckProcess, FdExtOuJumpVanillaEngine, FdSimpleExtOuJumpSwingEngine,
    LogPriceShape,
};
use rustingale_instruments::{
    Instrument, PricingEngine, SwingExercise, VanillaOption, VanillaSwingOption,
};
use rustingale_math::Array;
use rustingale_math::distributions::NormalDistribution;
use rustingale_math::functions::{Factorial, RichardsonExtrapolation};
use rustingale_math::randomnumbers::PseudoRandom;
use rustingale_math::statistics::GeneralStatistics;
use rustingale_methods::finitedifferences::{ExponentialJump1dMesher, FdmSchemeDesc};
use rustingale_methods::montecarlo::MultiPathGenerator;
use rustingale_methods::{StochasticProcess, StochasticProcess1D};
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::BlackConstantVol;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_termstructures::{black_formula, black_formula_implied_std_dev_li_rs};
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::{Actual365Fixed, ActualActual, ActualActualConvention};
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

/// A fixed date, where C++ uses the day of the run.
fn today() -> Date {
    Date::new(18, Month::December, 2011).unwrap()
}

fn act_act() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn curve(date: Date, rate: Rate, dc: DayCounter) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(date, rate, dc).unwrap())
}

fn months(n: i32) -> Date {
    today() + Period::new(n, TimeUnit::Months)
}

/// Monthly from one month to one year.
fn exercise_dates() -> Vec<Date> {
    let mut dates = vec![months(1)];
    while dates[dates.len() - 1] < months(12) {
        dates.push(dates[dates.len() - 1] + Period::new(1, TimeUnit::Months));
    }
    dates
}

fn kluge_process() -> ExtOuWithJumpsProcess {
    let diffusive = ExtendedOrnsteinUhlenbeckProcess::new(1.0, 2.0, 3.0, |_| 3.0).unwrap();
    ExtOuWithJumpsProcess::new(diffusive, 0.0, 5.0, 1.0, 2.0).unwrap()
}

fn black_scholes_process() -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(30.0).into_arc(),
        curve(today(), 0.02, act_act()),
        curve(today(), 0.14, act_act()),
        Arc::new(BlackConstantVol::new(
            today(),
            Calendar::new(NullCalendar::new()),
            0.4,
            act_act(),
        )),
    ))
}

fn put() -> PlainVanillaPayoff {
    PlainVanillaPayoff::new(OptionType::Put, 30.0)
}

fn swing_option(min: Size, max: Size) -> VanillaSwingOption {
    VanillaSwingOption::new(
        VanillaForwardPayoff::new(OptionType::Put, 30.0),
        SwingExercise::new(exercise_dates()).unwrap(),
        min,
        max,
    )
    .unwrap()
}

/// The shape of the oracle's runs.
fn shape() -> LogPriceShape {
    let points = (1..=13).map(|i| (Real::from(i) / 12.0, 0.1 * Real::from(i).sin()));
    LogPriceShape::new(points.collect()).unwrap()
}

fn assert_close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {calculated} vs {expected}"
    );
}

#[test]
fn test_extended_ornstein_uhlenbeck_process() {
    let process = |level: fn(Real) -> Real, discretization| {
        ExtendedOrnsteinUhlenbeckProcess::new(2.5, 0.70, 0.0, level)
            .unwrap()
            .with_discretization(discretization)
            .unwrap()
    };
    let levels: [fn(Real) -> Real; 3] = [|_| 1.43, |t| t + 1.0, Real::sin];
    for level in levels {
        let reference = process(
            level,
            ExtendedOrnsteinUhlenbeckDiscretization::GaussLobatto { accuracy: 1.0e-6 },
        );
        for discretization in [
            ExtendedOrnsteinUhlenbeckDiscretization::MidPoint,
            ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal,
        ] {
            let process = process(level, discretization);
            let steps = 10_000;
            let dt = 10.0 / Real::from(steps);
            let (mut t, mut p, mut q) = (0.0, 0.0, 0.0);
            let mut rng = PseudoRandom::make_rng(1234);
            for _ in 0..steps {
                let dw = rng.next().value;
                q = process.evolve(t, q, dt, dw);
                p = reference.evolve(t, p, dt, dw);
                assert!(
                    (q - p).abs() <= 1.0e-6,
                    "{discretization:?} {t}: {q} vs {p}"
                );
                t += dt;
            }
        }
    }
}

#[test]
fn test_fdm_exponential_jump_1d_mesher() {
    let (beta, eta, jump_intensity) = (100.0, 1.0 / 0.4, 4.0);
    let mesher = ExponentialJump1dMesher::new(2, beta, jump_intensity, eta, 1.0e-3).unwrap();
    let process = ExtOuWithJumpsProcess::new(
        ExtendedOrnsteinUhlenbeckProcess::new(1.0, 1.0, 1.0, |_| 1.0).unwrap(),
        1.0,
        beta,
        jump_intensity,
        eta,
    )
    .unwrap();

    let dt = 1.0 / (10.0 * beta);
    let n: Size = 1_000_000;
    let mut rng = PseudoRandom::make_rng(123);
    let mut x: Array = vec![1.0, 1.0].into();
    let mut path: Vec<Real> = (0..n)
        .map(|_| {
            let dw: Array = vec![rng.next().value, rng.next().value, rng.next().value].into();
            x = process.evolve(0.0, &x, dt, &dw).unwrap();
            x[1]
        })
        .collect();
    path.sort_by(Real::total_cmp);

    let mut x = 1.0e-12;
    while x < 1.0 {
        let expected = mesher.jump_size_distribution(x).unwrap();
        let simulated = path.partition_point(|&y| y < x) as Real / n as Real;
        let error = (simulated - expected).abs();
        assert!(
            error < 2.0e-3 || (expected < 0.9 && error < 2.0e-2),
            "{x}: {simulated} vs {expected}"
        );
        x *= 10.0;
    }
}

#[test]
fn test_ext_ou_jump_vanilla_engine() {
    let process = kluge_process();
    let maturity = act_act().year_fraction(today(), months(12));
    let curve = curve(today(), 0.1, act_act());
    let payoff = PlainVanillaPayoff::new(OptionType::Call, 30.0);
    let option = VanillaOption::new(payoff, Exercise::european(months(12)));
    let fd_npv = FdExtOuJumpVanillaEngine::new(process.clone(), Arc::clone(&curve))
        .with_t_grid(25)
        .with_x_grid(200)
        .with_y_grid(50)
        .calculate(&option)
        .unwrap()
        .value;

    let grid = TimeGrid::new(maturity, 100).unwrap();
    let rsg = PseudoRandom::make_sequence_generator(3 * (grid.len() - 1), 421).unwrap();
    let mut generator = MultiPathGenerator::new(Arc::new(process), &grid, rsg, false).unwrap();
    let discount = curve.discount_time(maturity, false).unwrap();
    let mut npv = GeneralStatistics::new();
    for _ in 0..200_000 {
        let paths = generator.next_path().unwrap().value.paths();
        let log_price = paths[0].back().unwrap() + paths[1].back().unwrap();
        npv.add(payoff.value(log_price.exp()) * discount);
    }
    let (mc_npv, mc_error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
    assert!(
        (fd_npv - mc_npv).abs() <= 3.0 * mc_error,
        "{fd_npv} vs {mc_npv} +/- {mc_error}"
    );
}

#[test]
fn test_fd_bs_swing_option() {
    let process = black_scholes_process();
    let engine = FdSimpleBsSwingEngine::new(Arc::clone(&process)).with_x_grid(200);
    let dates = exercise_dates();
    let bermudan = VanillaOption::new(put(), Exercise::bermudan(dates.clone(), false).unwrap());
    let bermudan_price = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
        .with_t_grid(50)
        .with_x_grid(200)
        .calculate(&bermudan)
        .unwrap()
        .value;
    let european_engine = AnalyticEuropeanEngine::new(process);

    let mut lower_bound = 0.0;
    for (rights, &date) in (1..).zip(dates.iter().rev()) {
        let price = engine.calculate(&swing_option(0, rights)).unwrap().value;
        let upper_bound = rights as Real * bermudan_price;
        assert!(price - upper_bound <= 0.01, "{price} vs {upper_bound}");
        let european = VanillaOption::new(put(), Exercise::european(date));
        lower_bound += european_engine.calculate(&european).unwrap().value;
        assert!(lower_bound - price <= 4.0e-2, "{lower_bound} vs {price}");
    }
}

#[test]
fn test_ext_ou_jump_swing_option() {
    let dates = exercise_dates();
    let times: Vec<Real> = dates
        .iter()
        .map(|&date| act_act().year_fraction(today(), date))
        .collect();
    let grid = TimeGrid::from_mandatory_times_with_steps(times.iter().copied(), 60).unwrap();
    let process = kluge_process();
    let curve = curve(today(), 0.1, act_act());
    let swing_engine = FdSimpleExtOuJumpSwingEngine::new(process.clone(), Arc::clone(&curve))
        .with_t_grid(25)
        .with_x_grid(50)
        .with_y_grid(25);
    let vanilla_engine = FdExtOuJumpVanillaEngine::new(process.clone(), Arc::clone(&curve))
        .with_t_grid(25)
        .with_x_grid(50)
        .with_y_grid(25);
    let vanilla_price = |exercise| {
        let option = VanillaOption::new(put(), exercise);
        vanilla_engine.calculate(&option).unwrap().value
    };
    let bermudan_price = vanilla_price(Exercise::bermudan(dates.clone(), false).unwrap());

    let exercises: Vec<(Size, Real)> = times
        .iter()
        .map(|&t| {
            (
                grid.closest_index(t),
                curve.discount_time(t, false).unwrap(),
            )
        })
        .collect();
    let rsg = PseudoRandom::make_sequence_generator(3 * (grid.len() - 1), 421).unwrap();
    let mut generator = MultiPathGenerator::new(Arc::new(process), &grid, rsg, false).unwrap();

    let mut lower_bound = 0.0;
    for (rights, &date) in (1..).zip(dates.iter().rev()) {
        let price = swing_engine
            .calculate(&swing_option(0, rights))
            .unwrap()
            .value;
        let upper_bound = rights as Real * bermudan_price;
        assert!(price - upper_bound <= 2.0e-2, "{price} vs {upper_bound}");
        lower_bound += vanilla_price(Exercise::european(date));
        assert!(lower_bound - price <= 2.0e-2, "{lower_bound} vs {price}");

        // simulation with perfect foresight gives another upper bound
        let mut npv = GeneralStatistics::new();
        for _ in 0..16_000 {
            let paths = generator.next_path().unwrap().value.paths();
            let mut values: Vec<Real> = exercises
                .iter()
                .map(|&(i, discount)| {
                    put().value((paths[0].value(i) + paths[1].value(i)).exp()) * discount
                })
                .collect();
            values.sort_by(|a, b| b.total_cmp(a));
            npv.add(values[..rights].iter().sum());
        }
        let (mc_bound, mc_error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
        assert!(
            price - mc_bound <= 2.36 * mc_error,
            "{price} vs {mc_bound} +/- {mc_error}"
        );
    }
}

#[test]
#[expect(
    clippy::too_many_lines,
    reason = "ported QuantLib testKlugeChFVanillaPricing"
)]
fn test_kluge_ch_f_vanilla_pricing() {
    let dc = DayCounter::new(Actual365Fixed::new());
    let settlement = Date::new(22, Month::November, 2019).unwrap();
    let maturity = settlement + Period::new(6, TimeUnit::Months);
    let t = dc.year_fraction(settlement, maturity);
    let (f0, beta, eta, lambda, alpha, sig) = (30.0_f64, 5.0, 5.0_f64, 4.0, 4.0, 1.0);
    let strike = f0;

    let process = ExtOuWithJumpsProcess::new(
        ExtendedOrnsteinUhlenbeckProcess::new(alpha, sig, 0.0, |_| 0.0).unwrap(),
        0.0,
        beta,
        lambda,
        eta,
    )
    .unwrap();
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(OptionType::Call, strike),
        Exercise::european(maturity),
    );
    // makes the forward f0
    let ps = f0.ln()
        - sig * sig / (4.0 * alpha) * (1.0 - (-2.0 * alpha * t).exp())
        - lambda / beta * ((eta - (-beta * t).exp()) / (eta - 1.0)).ln();
    let curve = curve(settlement, 0.0, dc);
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss,
        reason = "grid sizes are small and positive"
    )]
    let price = |h: Real| {
        FdExtOuJumpVanillaEngine::new(process.clone(), Arc::clone(&curve))
            .with_shape(LogPriceShape::new(vec![(t, ps)]).unwrap())
            .with_t_grid((100.0 / h) as Size)
            .with_x_grid((200.0 / h) as Size)
            .with_y_grid((100.0 / h) as Size)
            .calculate(&option)
            .unwrap()
            .value
    };
    // the argument 1 of C++'s default step
    let expected = RichardsonExtrapolation::new(price, 1.0, Some(4.0))
        .extrapolate_unknown_order(2.0, 1.5)
        .unwrap();

    let jump_variance = (1.0 - (-2.0 * beta * t).exp()) * lambda / (beta * eta * eta);
    let diffusive_variance = (1.0 - (-2.0 * alpha * t).exp()) * sig * sig / (2.0 * alpha);
    let std_dev = (jump_variance + diffusive_variance).sqrt();
    let bs_npv = black_formula(OptionType::Call, strike, f0, std_dev, 1.0, 0.0).unwrap();
    // skewness and excess kurtosis
    let g1 =
        (2.0 - 2.0 * (-3.0 * beta * t).exp()) * lambda / (beta * eta.powi(3)) / std_dev.powi(3);
    let g2 = 3.0
        * (((alpha + beta) * t).exp()
            * (2.0 * alpha * (2.0 * alpha * t).exp() * (2.0 * beta * t).exp_m1() * lambda
                + beta
                    * (2.0 * beta * t).exp()
                    * (2.0 * alpha * t).exp_m1()
                    * eta
                    * eta
                    * sig
                    * sig)
                .powi(2)
            + 16.0
                * alpha
                * alpha
                * beta
                * ((5.0 * alpha + 3.0 * beta) * t).exp()
                * lambda
                * (2.0 * beta * t).sinh())
        / (4.0 * alpha * alpha * beta * beta * (5.0 * (alpha + beta) * t).exp() * eta.powi(4))
        / std_dev.powi(4)
        - 3.0;

    let d = ((f0 / strike).ln() + 0.5 * std_dev * std_dev) / std_dev;
    let scale = f0 * std_dev * NormalDistribution::standard().value(d);
    let q3 = scale / Factorial::get(3) * (2.0 * std_dev - d);
    let q4 = scale / Factorial::get(4) * (d * d - 3.0 * d * std_dev - 1.0);
    let q5 = 10.0 * scale / Factorial::get(6)
        * (d.powi(4) - 5.0 * d.powi(3) * std_dev - 6.0 * d * d + 15.0 * d * std_dev + 3.0);
    let ccs3 = bs_npv + g1 * q3;
    let ccs4 = ccs3 + g2 * q4;
    let rubinstein = ccs4 + g1 * g1 * q5;

    let implied = |price| {
        black_formula_implied_std_dev_li_rs(
            OptionType::Call,
            strike,
            f0,
            price,
            1.0,
            0.0,
            None,
            1.0,
            1.0e-6,
            100,
        )
        .unwrap()
            / t.sqrt()
    };
    let expected = implied(expected);
    for (price, tolerance) in [
        (bs_npv, 0.01),
        (ccs3, 0.0075),
        (ccs4, 0.005),
        (rubinstein, 0.004),
    ] {
        let calculated = implied(price);
        assert!(
            (calculated - expected).abs() <= tolerance,
            "{calculated} vs {expected}"
        );
    }
}

// Not in QuantLib's suite. Expected values computed with QuantLib 1.44.

#[test]
fn processes_match_quantlib() {
    let season = |t: Real| 3.0 + 0.3 * (6.0 * t).sin();
    for (discretization, expectation, evolved) in [
        (
            ExtendedOrnsteinUhlenbeckDiscretization::MidPoint,
            1.927_323_962_157_96,
            2.101_549_187_756_74,
        ),
        (
            ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal,
            1.909_318_888_192_75,
            2.083_544_113_791_54,
        ),
        (
            ExtendedOrnsteinUhlenbeckDiscretization::GaussLobatto { accuracy: 1.0e-10 },
            1.918_406_900_387_87,
            2.092_632_125_986_66,
        ),
    ] {
        let process = ExtendedOrnsteinUhlenbeckProcess::new(2.5, 0.7, 0.4, season)
            .unwrap()
            .with_discretization(discretization)
            .unwrap();
        assert_close(
            process.drift(0.3, 1.1),
            5.480_385_723_158_65,
            1e-13,
            "drift",
        );
        assert_close(
            process.expectation(0.3, 1.1, 0.2),
            expectation,
            1e-13,
            "mean",
        );
        assert_close(
            process.std_deviation(0.3, 1.1, 0.2),
            0.248_893_179_426_835,
            1e-13,
            "deviation",
        );
        assert_close(process.evolve(0.3, 1.1, 0.2, 0.7), evolved, 1e-13, "evolve");
    }

    let kluge = kluge_process();
    let start: Array = vec![3.1, 0.2].into();
    for (draw, jump_part) in [(-1.0, 0.121_306_131_942_527), (2.5, 0.602_357_541_026_952)] {
        let dw: Array = vec![0.4, draw, -0.3].into();
        let x = kluge.evolve(0.1, &start, 0.1, &dw).unwrap();
        assert_close(x[0], 3.331_328_419_999, 1e-12, "diffusive part");
        assert_close(x[1], jump_part, 1e-12, "jump part");
    }
    assert_eq!(kluge.initial_values().as_slice(), [3.0, 0.0]);
    let diffusion = kluge.diffusion(0.0, &start).unwrap();
    assert_eq!((diffusion.rows(), diffusion.columns()), (2, 3));
    let drift = kluge.drift(0.0, &start).unwrap();
    assert_close(drift[0], -0.1, 1e-13, "drift");
    assert_close(drift[1], -1.0, 1e-13, "decay");
}

/// No mean reversion or no step, where C++'s trapezoidal rule divides by zero.
#[test]
fn trapezoidal_rule_handles_zero_speed_and_step() {
    for (speed, dt) in [(0.0, 0.5), (2.0, 0.0)] {
        let process = ExtendedOrnsteinUhlenbeckProcess::new(speed, 0.2, 1.0, |t| t)
            .unwrap()
            .with_discretization(ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal)
            .unwrap();
        assert_close(process.expectation(1.0, 0.7, dt), 0.7, 1e-14, "mean");
    }
}

#[test]
fn kluge_vanilla_prices_match_quantlib() {
    let payoff = PlainVanillaPayoff::new(OptionType::Call, 30.0);
    let engine = FdExtOuJumpVanillaEngine::new(kluge_process(), curve(today(), 0.1, act_act()))
        .with_t_grid(25)
        .with_x_grid(50)
        .with_y_grid(25);
    let shaped = engine.clone().with_shape(shape());
    for (exercise, plain_price, shaped_price) in [
        (
            Exercise::european(months(12)),
            36.891_094_278_803_7,
            38.957_163_054_641_8,
        ),
        (
            Exercise::american(today(), months(12), false).unwrap(),
            58.909_172_795_318_9,
            59.901_018_651_872_2,
        ),
        (
            Exercise::bermudan(exercise_dates(), false).unwrap(),
            56.066_491_579_449,
            56.787_984_895_972_6,
        ),
    ] {
        let option = VanillaOption::new(payoff, exercise);
        assert_close(
            engine.calculate(&option).unwrap().value,
            plain_price,
            1e-9,
            "plain",
        );
        assert_close(
            shaped.calculate(&option).unwrap().value,
            shaped_price,
            1e-9,
            "shaped",
        );
    }
}

#[test]
fn bs_swing_results_match_quantlib() {
    let engine = FdSimpleBsSwingEngine::new(black_scholes_process());
    for (min, max, value, delta, gamma, theta) in [
        (
            0,
            1,
            3.335_656_239_286_02,
            -0.368_205_211_481_814,
            0.039_916_867_445_772_3,
            -1.081_296_445_963_33,
        ),
        (
            0,
            4,
            12.459_822_774_040_5,
            -1.464_909_091_955_88,
            0.165_612_217_990_743,
            -4.902_710_484_137_99,
        ),
        (
            3,
            4,
            1.533_483_991_297_9,
            -3.350_778_606_381_71,
            0.037_051_944_519_876_2,
            9.615_909_833_011_38,
        ),
        (
            12,
            12,
            -22.165_680_491_369_8,
            -11.870_995_492_895_4,
            0.0,
            39.651_275_770_790_1,
        ),
    ] {
        let results = engine.calculate(&swing_option(min, max)).unwrap();
        assert_close(results.value, value, 1e-9, "value");
        assert_close(results.delta.unwrap(), delta, 1e-8, "delta");
        assert_close(results.gamma.unwrap(), gamma, 1e-5, "gamma");
        assert_close(results.theta.unwrap(), theta, 1e-8, "theta");
    }
}

#[test]
fn kluge_swing_prices_match_quantlib() {
    let engine = FdSimpleExtOuJumpSwingEngine::new(kluge_process(), curve(today(), 0.1, act_act()))
        .with_t_grid(25)
        .with_x_grid(50)
        .with_y_grid(25);
    let shaped = engine.clone().with_shape(shape());
    for (min, max, plain_price, shaped_price) in [
        (0, 1, 14.704_644_930_824_8, 14.714_909_233_296_6),
        (0, 4, 53.349_197_020_417_9, 53.636_032_671_434_7),
        (3, 4, 22.609_292_080_588_5, 21.331_727_868_780_9),
        (12, 12, -171.380_582_708_836, -167.621_216_056_824),
    ] {
        let option = swing_option(min, max);
        assert_close(
            engine.calculate(&option).unwrap().value,
            plain_price,
            1e-9,
            "plain",
        );
        assert_close(
            shaped.calculate(&option).unwrap().value,
            shaped_price,
            1e-9,
            "shaped",
        );
    }
}

/// Exercised at every date a swing option is a strip of forwards.
#[test]
fn full_swing_option_is_a_strip_of_forwards() {
    let engine = FdSimpleBsSwingEngine::new(black_scholes_process()).with_x_grid(400);
    let value = engine.calculate(&swing_option(12, 12)).unwrap().value;
    let expected: Real = exercise_dates()
        .into_iter()
        .map(|date| {
            let t = act_act().year_fraction(today(), date);
            30.0 * (-0.14 * t).exp() - 30.0 * (-0.02 * t).exp()
        })
        .sum();
    assert_close(value, expected, 1e-3, "strip");
}

#[test]
fn swing_exercise_times_include_the_seconds() {
    let exercise = SwingExercise::every(today(), today() + 1, 6 * 3600).unwrap();
    assert_eq!(exercise.dates().len(), 8);
    assert_eq!(exercise.seconds()[..5], [0, 21600, 43200, 64800, 0]);
    let times = exercise.exercise_times(&act_act(), today()).unwrap();
    for (i, t) in (0..8).zip(times) {
        assert_close(t, Real::from(i) / (4.0 * 365.0), 1e-15, "time");
    }
    // longer than a day
    let exercise = SwingExercise::every(today(), today() + 5, 36 * 3600).unwrap();
    assert_eq!(exercise.dates(), [0, 1, 3, 4].map(|days| today() + days));
    assert_eq!(exercise.seconds(), [0, 43200, 0, 43200]);
    let exercise = SwingExercise::every(today(), today() + 5, Size::MAX / 2).unwrap();
    assert_eq!(exercise.dates(), [today()]);
    assert!(exercise.exercise_times(&act_act(), today() + 1).is_err());
}

#[test]
fn swing_options_at_the_last_date() {
    let bs = FdSimpleBsSwingEngine::new(black_scholes_process());
    let kluge = FdSimpleExtOuJumpSwingEngine::new(kluge_process(), curve(today(), 0.1, act_act()));
    let option = |date, min| {
        VanillaSwingOption::new(
            VanillaForwardPayoff::new(OptionType::Call, 32.0),
            SwingExercise::new(vec![date]).unwrap(),
            min,
            1,
        )
        .unwrap()
    };
    for (min, value) in [(0, 0.0), (1, -2.0)] {
        let option = option(today(), min);
        assert_close(bs.calculate(&option).unwrap().value, value, 1e-14, "today");
        let kluge_value = if min == 0 { 0.0 } else { 3.0_f64.exp() - 32.0 };
        assert_close(
            kluge.calculate(&option).unwrap().value,
            kluge_value,
            1e-14,
            "today",
        );
    }
    let past = option(today() - 1, 1);
    assert!(past.is_expired(today()).unwrap());
    assert_close(bs.calculate(&past).unwrap().value, 0.0, 0.0, "past");
    assert_close(kluge.calculate(&past).unwrap().value, 0.0, 0.0, "past");
}

#[test]
fn bad_input_is_rejected() {
    let ou = || ExtendedOrnsteinUhlenbeckProcess::new(1.0, 0.2, 0.0, |_| 0.0).unwrap();
    assert!(ExtendedOrnsteinUhlenbeckProcess::new(-1.0, 0.2, 0.0, |_| 0.0).is_err());
    assert!(ExtendedOrnsteinUhlenbeckProcess::new(1.0, -0.2, 0.0, |_| 0.0).is_err());
    assert!(
        ou().with_discretization(ExtendedOrnsteinUhlenbeckDiscretization::GaussLobatto {
            accuracy: 0.0
        })
        .is_err()
    );
    for (beta, lambda, eta) in [(0.0, 1.0, 1.0), (1.0, 0.0, 1.0), (1.0, 1.0, 0.0)] {
        assert!(ExtOuWithJumpsProcess::new(ou(), 0.0, beta, lambda, eta).is_err());
    }
    let short: Array = vec![0.0].into();
    assert!(kluge_process().drift(0.0, &short).is_err());
    assert!(kluge_process().evolve(0.0, &short, 0.1, &short).is_err());

    assert!(SwingExercise::new(vec![]).is_err());
    assert!(SwingExercise::new(vec![today(), today()]).is_err());
    assert!(SwingExercise::with_seconds(vec![today()], vec![]).is_err());
    assert!(SwingExercise::with_seconds(vec![today()], vec![86_400]).is_err());
    assert!(SwingExercise::with_seconds(vec![today(), today()], vec![60, 60]).is_err());
    assert!(SwingExercise::every(today(), today() + 1, 0).is_err());
    assert!(SwingExercise::every(today(), today() - 1, 60).is_err());

    let option = |min, max| {
        let exercise = SwingExercise::new(exercise_dates()).unwrap();
        VanillaSwingOption::new(put(), exercise, min, max)
    };
    assert!(option(2, 1).is_err());
    assert!(option(0, 0).is_err());
    assert!(option(0, 13).is_err());

    assert!(LogPriceShape::new(vec![]).is_err());
    assert!(LogPriceShape::new(vec![(1.0, 0.0), (1.0, 0.0)]).is_err());
    let short_shape = LogPriceShape::new(vec![(0.5, 0.1)]).unwrap();
    let engine = FdSimpleExtOuJumpSwingEngine::new(kluge_process(), curve(today(), 0.1, act_act()))
        .with_scheme(FdmSchemeDesc::douglas())
        .with_shape(short_shape);
    assert!(engine.calculate(&swing_option(0, 1)).is_err());
}
