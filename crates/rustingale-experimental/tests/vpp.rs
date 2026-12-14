//! Port of QuantLib `test-suite/vpp.cpp`.

use std::sync::Arc;

use rustingale_core::{
    OptionType, Payoff, PlainVanillaPayoff, Rate, Real, Result, Size, Time, VanillaForwardPayoff,
};
use rustingale_experimental::{
    DynProgVppIntrinsicValueEngine, ExtOuWithJumpsProcess, ExtendedOrnsteinUhlenbeckDiscretization,
    ExtendedOrnsteinUhlenbeckProcess, FdKlugeExtOuSpreadEngine, FdSimpleExtOuStorageEngine,
    FdSimpleKlugeExtOuVppEngine, FdmKlugeExtOuOp, FdmVppStepCondition, GemanRoncoroniParameters,
    GemanRoncoroniProcess, KlugeExtOuProcess, LogPriceShape, VanillaVppOption, VppPrices, VppTerms,
};
use rustingale_instruments::{
    BasketOption, BasketPayoff, Instrument, PricingEngine, SwingExercise, VanillaStorageOption,
};
use rustingale_math::linear_least_squares::GeneralLinearLeastSquares;
use rustingale_math::randomnumbers::{MersenneTwisterUniformRng, PseudoRandom};
use rustingale_math::statistics::GeneralStatistics;
use rustingale_math::{Array, Matrix};
use rustingale_methods::finitedifferences::{
    ExponentialJump1dMesher, FdmInnerValueCalculator, FdmLinearOp, FdmLinearOpComposite,
    FdmLinearOpIterator, FdmMesher, FdmMesherComposite, StepCondition, Uniform1dMesher,
    fdm_simple_process_1d_mesher,
};
use rustingale_methods::montecarlo::{
    LsmBasisSystem, MultiPath, MultiPathGenerator, PolynomialType,
};
use rustingale_methods::{StochasticProcess, StochasticProcess1D};
use rustingale_models::processes::StochasticProcessArray;
use rustingale_termstructures::yields::{FlatForward, YieldTermStructure};
use rustingale_time::daycounters::{ActualActual, ActualActualConvention};
use rustingale_time::{Date, DayCounter, Exercise, Month, Period, TimeGrid, TimeUnit};

const HOURS_PER_YEAR: Real = 365.0 * 24.0;

/// Hourly prices of a week from "real" forward curves.
const FUEL_PRICES: [Real; 168] = [
    20.74, 21.65, 20.78, 21.58, 21.43, 20.82, 22.02, 21.52, 21.02, 21.46, 21.75, 20.69, 22.16,
    20.38, 20.82, 20.68, 20.57, 21.92, 22.04, 20.45, 20.75, 21.92, 20.53, 20.67, 20.88, 21.02,
    20.82, 21.67, 21.82, 22.12, 20.45, 20.74, 22.39, 20.95, 21.71, 20.7, 20.94, 21.59, 22.33,
    21.13, 21.5, 21.42, 20.56, 21.23, 21.37, 21.9, 20.62, 21.17, 21.86, 22.04, 22.05, 21.0, 20.7,
    21.12, 21.26, 22.4, 21.31, 22.24, 21.96, 21.02, 21.71, 20.48, 21.36, 21.75, 21.9, 20.44, 21.26,
    22.29, 20.34, 21.79, 21.66, 21.5, 20.76, 20.27, 20.84, 20.24, 21.97, 20.52, 20.98, 21.4, 20.39,
    20.71, 20.78, 20.3, 21.56, 21.72, 20.27, 21.57, 21.82, 20.57, 21.33, 20.51, 22.32, 21.99,
    20.57, 22.11, 21.56, 22.24, 20.62, 21.7, 21.11, 21.19, 21.79, 20.46, 22.21, 20.82, 20.52,
    22.29, 20.71, 21.45, 22.4, 20.63, 20.95, 21.97, 22.2, 20.67, 21.01, 22.25, 20.76, 21.33, 20.49,
    20.33, 21.94, 20.64, 20.99, 21.09, 20.97, 22.17, 20.72, 22.06, 20.86, 21.4, 21.75, 20.78,
    21.79, 20.47, 21.19, 21.6, 20.75, 21.36, 21.61, 20.37, 21.67, 20.28, 22.33, 21.37, 21.33,
    20.87, 21.25, 22.01, 22.08, 20.81, 20.7, 21.84, 21.82, 21.68, 21.24, 22.36, 20.83, 20.64,
    21.03, 20.57, 22.34, 20.96, 21.54, 21.26, 21.43, 22.39,
];
const POWER_PRICES: [Real; 168] = [
    40.4, 36.71, 31.87, 25.81, 31.61, 35.0, 46.22, 60.68, 42.45, 38.01, 33.84, 29.79, 31.84, 38.53,
    49.23, 59.92, 43.85, 37.47, 34.89, 29.99, 30.85, 29.19, 29.25, 38.67, 36.9, 25.93, 22.12,
    20.19, 17.19, 19.29, 13.51, 18.14, 33.76, 30.48, 25.63, 18.01, 23.86, 32.41, 48.56, 64.69,
    38.42, 39.31, 32.73, 29.97, 31.41, 35.02, 46.85, 58.12, 39.14, 35.42, 32.61, 28.76, 29.41,
    35.83, 46.73, 61.41, 61.01, 59.43, 60.43, 66.29, 62.79, 62.66, 57.66, 51.63, 62.18, 60.53,
    61.94, 64.86, 59.57, 58.15, 53.74, 48.36, 45.64, 51.21, 51.54, 50.79, 54.5, 49.92, 41.58,
    39.81, 28.86, 37.42, 39.78, 42.36, 45.67, 36.84, 33.91, 28.75, 62.97, 63.84, 62.91, 68.77,
    64.33, 61.95, 59.12, 54.89, 63.62, 60.9, 66.57, 69.51, 64.71, 59.89, 57.28, 57.1, 65.09, 63.82,
    67.52, 70.51, 65.59, 59.36, 58.22, 54.64, 52.17, 53.02, 57.12, 53.5, 53.16, 49.21, 52.21,
    40.96, 49.01, 47.94, 49.89, 53.83, 52.96, 50.33, 51.72, 46.99, 39.06, 47.99, 47.91, 52.35,
    48.51, 47.39, 50.45, 43.66, 25.62, 35.76, 42.76, 46.51, 45.62, 46.79, 48.76, 41.0, 52.65,
    55.57, 57.67, 56.79, 55.15, 54.74, 50.31, 47.49, 53.72, 55.62, 55.89, 58.11, 54.46, 52.92,
    49.61, 44.68, 51.59, 57.44, 56.5, 55.12, 57.22, 54.61, 49.92, 45.2,
];

fn today() -> Date {
    Date::new(18, Month::December, 2011).unwrap()
}

fn act_act() -> DayCounter {
    DayCounter::new(ActualActual::new(ActualActualConvention::ISDA))
}

fn curve(rate: Rate) -> Arc<dyn YieldTermStructure> {
    Arc::new(FlatForward::continuous(today(), rate, act_act()).unwrap())
}

fn ou(speed: Real, volatility: Real, level: Real) -> ExtendedOrnsteinUhlenbeckProcess {
    ExtendedOrnsteinUhlenbeckProcess::new(speed, volatility, level, move |_| level).unwrap()
}

fn kluge_process() -> ExtOuWithJumpsProcess {
    ExtOuWithJumpsProcess::new(ou(1.0, 2.0, 3.0), 0.0, 5.0, 1.0, 2.0).unwrap()
}

fn plant_process() -> KlugeExtOuProcess {
    let power = ExtOuWithJumpsProcess::new(ou(7.0, 1.4, 0.0), 0.0, 200.0, 4.0, 5.0).unwrap();
    KlugeExtOuProcess::new(0.7, power, ou(4.45, 1.3_f64.sqrt(), 0.0)).unwrap()
}

/// The power and fuel process of the spread options.
fn spread_process() -> KlugeExtOuProcess {
    let fuel = ou(1.0, 1.4_f64.sqrt(), 3.0)
        .with_discretization(ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal)
        .unwrap();
    KlugeExtOuProcess::new(0.5, kluge_process(), fuel).unwrap()
}

/// Call on the power's price less twice the fuel's.
fn spread_payoff() -> BasketPayoff {
    BasketPayoff::average(
        PlainVanillaPayoff::new(OptionType::Call, 0.0),
        vec![1.0, -2.0],
    )
}

fn a_week() -> SwingExercise {
    SwingExercise::every(today(), today() + 6, 3600).unwrap()
}

fn monthly_exercise() -> Exercise {
    let mut dates = vec![today() + Period::new(1, TimeUnit::Months)];
    while dates[dates.len() - 1] < today() + Period::new(12, TimeUnit::Months) {
        dates.push(dates[dates.len() - 1] + Period::new(1, TimeUnit::Months));
    }
    Exercise::bermudan(dates, false).unwrap()
}

fn assert_close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance * expected.abs().max(1.0),
        "{what}: {calculated} vs {expected}"
    );
}

fn geman_roncoroni_parameters() -> GemanRoncoroniParameters {
    GemanRoncoroniParameters {
        x0: 3.3,
        alpha: 3.1,
        beta: 0.05,
        gamma: -0.09,
        delta: 0.07,
        eps: -0.40,
        zeta: -0.40,
        d: 1.6,
        k: 1.0,
        tau: 0.5,
        sig2: 10.0,
        a: -7.0,
        b: -0.3,
        theta1: 35.0,
        theta2: 9.0,
        theta3: 0.10,
        psi: 1.9,
    }
}

#[test]
fn test_geman_roncoroni_process() {
    let curve = curve(0.03);
    let power = GemanRoncoroniProcess::new(geman_roncoroni_parameters(), 1234).unwrap();
    let fuel = ExtendedOrnsteinUhlenbeckProcess::new(5.0, 1.4_f64.sqrt(), 1.1, |t| 1.0 + 0.08 * t)
        .unwrap()
        .with_discretization(ExtendedOrnsteinUhlenbeckDiscretization::Trapezoidal)
        .unwrap();
    let mut correlation = Matrix::zeros(2, 2);
    correlation[(0, 0)] = 1.0;
    correlation[(1, 1)] = 1.0;
    correlation[(0, 1)] = 0.25;
    correlation[(1, 0)] = 0.25;
    let process =
        StochasticProcessArray::new(vec![Arc::new(power), Arc::new(fuel)], &correlation).unwrap();

    let steps = 2500;
    let grid = TimeGrid::new(10.0, steps).unwrap();
    let rsg = PseudoRandom::make_sequence_generator(2 * steps, 421).unwrap();
    let mut generator = MultiPathGenerator::new(Arc::new(process), &grid, rsg, false).unwrap();
    let discounts: Vec<Real> = (0..=steps)
        .map(|i| curve.discount_time(i as Real / 250.0, false).unwrap())
        .collect();

    let (mut npv, mut on_time) = (GeneralStatistics::new(), GeneralStatistics::new());
    for _ in 0..250 {
        let paths = generator.next_path().unwrap().value.paths();
        let mut plant_value = 0.0;
        for (i, discount) in discounts.iter().enumerate().skip(1) {
            let spark_spread = paths[0].value(i).exp() - 8.0 * paths[1].value(i).exp();
            plant_value += spark_spread.max(0.0) * discount;
            on_time.add(if spark_spread > 0.0 { 1.0 } else { 0.0 });
        }
        npv.add(plant_value);
    }
    let (value, error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
    assert!(
        (value - 12_500.0).abs() <= 3.0 * error,
        "{value} +/- {error}"
    );
    let share = on_time.mean().unwrap();
    let error = (share * (1.0 - share)).sqrt() / 250.0;
    assert!((share - 0.43).abs() <= 3.0 * error, "{share} +/- {error}");
}

#[test]
fn test_simple_ext_ou_storage_engine() {
    let maturity = today() + Period::new(12, TimeUnit::Months);
    let dates = (1..=maturity - today()).map(|days| today() + days);
    let option = VanillaStorageOption::new(
        Exercise::bermudan(dates.collect(), false).unwrap(),
        50.0,
        0.0,
        1.0,
    )
    .unwrap();
    let engine = FdSimpleExtOuStorageEngine::new(ou(1.0, 0.5, 3.0), curve(0.1))
        .with_t_grid(1)
        .with_x_grid(25);
    let calculated = engine.calculate(&option).unwrap().value;
    assert!((calculated - 69.5755).abs() <= 5.0e-2, "{calculated}");
}

#[test]
fn test_kluge_ext_ou_spread_option() {
    let maturity_date = today() + Period::new(1, TimeUnit::Years);
    let maturity = act_act().year_fraction(today(), maturity_date);
    let option = BasketOption::new(spread_payoff(), Exercise::european(maturity_date));
    let calculated = FdKlugeExtOuSpreadEngine::new(spread_process(), curve(0.0))
        .with_t_grid(5)
        .with_x_grid(200)
        .with_y_grid(50)
        .with_u_grid(20)
        .calculate(&option)
        .unwrap()
        .value;

    let grid = TimeGrid::new(maturity, 50).unwrap();
    let rsg = PseudoRandom::make_sequence_generator(4 * (grid.len() - 1), 1234).unwrap();
    let mut generator =
        MultiPathGenerator::new(Arc::new(spread_process()), &grid, rsg, false).unwrap();
    let mut npv = GeneralStatistics::new();
    for _ in 0..20_000 {
        let paths = generator.next_path().unwrap().value.paths();
        let last = |i: Size| paths[i].back().unwrap();
        let prices = [(last(0) + last(1)).exp(), last(2).exp()];
        npv.add(spread_payoff().value(&prices).unwrap());
    }
    let (expected, error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
    assert!(
        (calculated - expected).abs() <= 3.0 * error,
        "{calculated} vs {expected} +/- {error}"
    );
}

#[test]
fn test_vpp_intrinsic_value() {
    let engine =
        DynProgVppIntrinsicValueEngine::new(FUEL_PRICES.to_vec(), POWER_PRICES.to_vec(), 3.0)
            .unwrap();
    // calculated by mixed integer programming with the GNU linear
    // programming toolkit
    for (efficiency, expected) in [
        (0.35, 0.0),
        (0.4, 2056.04),
        (0.45, 11_145.577_778),
        (0.5, 26_452.04),
        (0.55, 44_512.461_818),
        (0.6, 62_000.626_667),
        (0.9, 137_591.911_111),
    ] {
        let terms = VppTerms {
            heat_rate: 1.0 / efficiency,
            t_min_up: 2,
            ..plant()
        };
        let option = VanillaVppOption::new(terms, a_week()).unwrap();
        let calculated = engine.calculate(&option).unwrap().value;
        assert!(
            (calculated - expected).abs() <= 1.0e-4,
            "{efficiency}: {calculated} vs {expected}"
        );
    }
}

/// The plant of `testVPPPricing`.
fn plant() -> VppTerms {
    VppTerms {
        heat_rate: 2.5,
        p_min: 8.0,
        p_max: 40.0,
        t_min_up: 6,
        t_min_down: 2,
        start_up_fuel: 20.0,
        start_up_fix_cost: 100.0,
        max_starts: None,
    }
}

/// Shapes making the forward prices those of the curves.
fn plant_shapes() -> [LogPriceShape; 2] {
    let process = plant_process();
    let (power, fuel) = (process.power(), process.fuel());
    let half_variance = |ou: &ExtendedOrnsteinUhlenbeckProcess, t: Real| {
        ou.volatility().powi(2) / (4.0 * ou.speed()) * (1.0 - (-2.0 * ou.speed() * t).exp())
    };
    let jumps = |t: Real| {
        power.jump_intensity() / power.beta()
            * ((power.eta() - (-power.beta() * t).exp()) / (power.eta() - 1.0)).ln()
    };
    let shape = |prices: &[Real], adjustment: &dyn Fn(Real) -> Real| {
        let points = (1..).zip(prices).map(|(hour, price)| {
            let t = Real::from(hour) / HOURS_PER_YEAR;
            (t, price.ln() - adjustment(t))
        });
        LogPriceShape::new(points.collect()).unwrap()
    };
    [
        shape(&FUEL_PRICES, &|t| half_variance(fuel, t)),
        shape(&POWER_PRICES, &|t| {
            half_variance(power.diffusive(), t) + jumps(t)
        }),
    ]
}

/// The fuel's price and the spark spread along a path, by step.
struct PathPrices(Vec<(Real, Real)>);

impl PathPrices {
    fn new(path: &MultiPath, grid: &TimeGrid, shapes: &[LogPriceShape; 2]) -> Self {
        let paths = path.paths();
        let steps = 1..grid.len();
        Self(
            steps
                .map(|i| {
                    let fuel = (shapes[0].value(grid[i]).unwrap() + paths[2].value(i)).exp();
                    let power =
                        (shapes[1].value(grid[i]).unwrap() + paths[0].value(i) + paths[1].value(i))
                            .exp();
                    (fuel, power - plant().heat_rate * fuel)
                })
                .collect(),
        )
    }
}

/// A price at the time of [`vpp_condition`].
struct Constant(Real);

impl FdmInnerValueCalculator for Constant {
    fn inner_value(&self, _iter: &FdmLinearOpIterator, _t: Time) -> Result<Real> {
        Ok(self.0)
    }
}

/// The plant's condition at given prices.
fn vpp_condition((fuel, spark_spread): (Real, Real)) -> FdmVppStepCondition {
    let states = FdmVppStepCondition::number_of_states(&plant());
    let mesher = Uniform1dMesher::new(0.0, 1.0, states).unwrap();
    let prices = VppPrices {
        fuel: Arc::new(Constant(fuel)),
        spark_spread: Arc::new(Constant(spark_spread)),
        fuel_cost_addon: 3.0,
    };
    let mesher = Arc::new(FdmMesherComposite::from_1d(Arc::new(mesher)).unwrap());
    FdmVppStepCondition::new(plant(), prices, mesher, 0).unwrap()
}

/// One step back along a path, deciding on the regressed continuation
/// values instead of the path's own.
fn decide(state: &Array, continuation: &[Real], (fuel, spark_spread): (Real, Real)) -> Array {
    let VppTerms {
        heat_rate,
        p_min,
        p_max,
        t_min_up: up,
        t_min_down: down,
        start_up_fuel,
        start_up_fix_cost,
        ..
    } = plant();
    let start_up_cost = start_up_fix_cost + (fuel + 3.0) * start_up_fuel;
    // (regressed value, the path's value) in each state after the period
    let next: Vec<(Real, Real)> = (0..state.len())
        .map(|i| {
            let load = match i {
                _ if i < up => p_min,
                _ if i < 2 * up => p_max,
                _ => 0.0,
            };
            let flow = load * (spark_spread - heat_rate * 3.0);
            (continuation[i] + flow, state[i] + flow)
        })
        .collect();
    let better = |a: (Real, Real), b: (Real, Real)| if a.0 >= b.0 { a } else { b };
    let started = better(next[up], next[0]);
    let started = (started.0 - start_up_cost, started.1 - start_up_cost);
    let last = 2 * up + down - 1;
    (0..state.len())
        .map(|i| match i {
            _ if i < 2 * up && i % up < up - 1 => better(next[i % up + up + 1], next[i % up + 1]).1,
            _ if i < 2 * up => better(next[2 * up], better(next[up - 1], next[2 * up - 1])).1,
            _ if i < last => next[i + 1].1,
            _ => better(next[last], started).1,
        })
        .collect()
}

#[test]
fn test_vpp_pricing() {
    let option = VanillaVppOption::new(plant(), a_week()).unwrap();
    let shapes = plant_shapes();

    // intrinsic value
    let intrinsic =
        DynProgVppIntrinsicValueEngine::new(FUEL_PRICES.to_vec(), POWER_PRICES.to_vec(), 3.0)
            .unwrap()
            .calculate(&option)
            .unwrap()
            .value;
    assert!((intrinsic - 2056.04).abs() <= 0.1, "{intrinsic}");

    // finite differences
    let fdm_price = FdSimpleKlugeExtOuVppEngine::new(plant_process(), curve(0.0))
        .with_fuel_shape(shapes[0].clone())
        .with_power_shape(shapes[1].clone())
        .with_fuel_cost_addon(3.0)
        .with_t_grid(1)
        .with_x_grid(25)
        .with_y_grid(11)
        .with_u_grid(10)
        .calculate(&option)
        .unwrap()
        .value;
    assert!((fdm_price - 5217.68).abs() <= 0.1, "{fdm_price}");

    // simulation with perfect foresight
    let hours = a_week().dates().len();
    let states = FdmVppStepCondition::number_of_states(&plant());
    let end = act_act().year_fraction(today(), today() + 7);
    let grid = TimeGrid::new(end, hours).unwrap();
    let rsg = PseudoRandom::make_sequence_generator(4 * hours, 1234).unwrap();
    let mut generator =
        MultiPathGenerator::new(Arc::new(plant_process()), &grid, rsg, false).unwrap();
    let trails = 2500;
    let mut npv = GeneralStatistics::new();
    for _ in 0..trails {
        let path = &generator.next_path().unwrap().value;
        let mut state = Array::new(states);
        for &prices in PathPrices::new(path, &grid, &shapes).0.iter().rev() {
            vpp_condition(prices).apply_to(&mut state, 0.0).unwrap();
        }
        npv.add(state[states - 1]);
    }
    let (value, error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
    assert!((value - 5250.0).abs() <= 3.0 * error, "{value} +/- {error}");

    // Longstaff-Schwartz: regresses the value in each state on the spread
    let calibration: Vec<PathPrices> = (0..1000)
        .map(|_| PathPrices::new(&generator.next_path().unwrap().value, &grid, &shapes))
        .collect();
    let basis = LsmBasisSystem::multi_path_basis_system(1, 5, PolynomialType::Monomial).unwrap();
    let regressed = |coefficients: &Array, spread: Real| -> Real {
        let x: Array = vec![spread].into();
        coefficients
            .iter()
            .zip(&basis)
            .map(|(c, v)| c * v(&x))
            .sum()
    };
    let functions: Vec<_> = basis.iter().map(|v| |x: &Array| v(x)).collect();
    let mut values = vec![Array::new(states); calibration.len()];
    let mut coefficients = vec![Vec::new(); hours];
    for hour in (0..hours).rev() {
        let x: Vec<Array> = calibration
            .iter()
            .map(|path| vec![path.0[hour].1].into())
            .collect();
        for state in 0..states {
            let y: Vec<Real> = values.iter().map(|value| value[state]).collect();
            let fit = GeneralLinearLeastSquares::new(&x, &y, &functions).unwrap();
            let fit = fit.coefficients().clone();
            for (value, path) in values.iter_mut().zip(&calibration) {
                value[state] = regressed(&fit, path.0[hour].1);
            }
            coefficients[hour].push(fit);
        }
        for (value, path) in values.iter_mut().zip(&calibration) {
            vpp_condition(path.0[hour]).apply_to(value, 0.0).unwrap();
        }
    }

    let mut npv = GeneralStatistics::new();
    for _ in 0..trails / 2 {
        let mut value = |antithetic: bool| {
            let sample = if antithetic {
                generator.antithetic()
            } else {
                generator.next_path()
            };
            let prices = PathPrices::new(&sample.unwrap().value, &grid, &shapes);
            let mut state = Array::new(states);
            for (hour, &prices) in prices.0.iter().enumerate().rev() {
                let continuation: Vec<Real> = coefficients[hour]
                    .iter()
                    .map(|fit| regressed(fit, prices.1))
                    .collect();
                state = decide(&state, &continuation, prices);
            }
            state[states - 1]
        };
        npv.add(Real::midpoint(value(false), value(true)));
    }
    let (value, error) = (npv.mean().unwrap(), npv.error_estimate().unwrap());
    assert!(
        (value - fdm_price).abs() <= 3.0 * error,
        "{value} +/- {error} vs {fdm_price}"
    );
}

#[test]
fn test_kluge_ext_ou_matrix_decomposition() {
    let process = plant_process();
    let power = process.power();
    let ou_mesher = |size, ou: &ExtendedOrnsteinUhlenbeckProcess| {
        Arc::new(fdm_simple_process_1d_mesher(size, ou, 1.0, 10, 1.0e-4, None).unwrap())
    };
    let jump_mesher = ExponentialJump1dMesher::new(
        20,
        power.beta(),
        power.jump_intensity(),
        power.eta(),
        1.0e-3,
    )
    .unwrap();
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_3d(
            ou_mesher(50, power.diffusive()),
            Arc::new(jump_mesher),
            ou_mesher(20, process.fuel()),
        )
        .unwrap(),
    );
    let mut op = FdmKlugeExtOuOp::new(&mesher, &process, curve(0.0), 16).unwrap();
    op.set_time(0.1, 0.2).unwrap();

    let mut rng = PseudoRandom::make_rng(12345);
    let x: Array = (0..mesher.layout().size())
        .map(|_| rng.next().value)
        .collect();
    let check = |expected: &Array, calculated: &Array| {
        for (expected, calculated) in expected.iter().zip(calculated.iter()) {
            assert_close(*calculated, *expected, 1.0e-9, "product");
        }
    };
    let decomp = op.to_matrix_decomp().unwrap();
    assert_eq!(decomp.len(), 4);
    check(
        &op.apply(&x).unwrap(),
        &op.to_matrix().unwrap().prod(&x).unwrap(),
    );
    check(&op.apply_mixed(&x).unwrap(), &decomp[3].prod(&x).unwrap());
    for (direction, matrix) in decomp[..3].iter().enumerate() {
        check(
            &op.apply_direction(direction, &x).unwrap(),
            &matrix.prod(&x).unwrap(),
        );
    }
    // the splitting solves invert the directions' operators
    for direction in 0..3 {
        let solved = op.solve_splitting(direction, &x, -0.01).unwrap();
        let product = op.apply_direction(direction, &solved).unwrap();
        check(&x, &(&solved + &(-0.01 * &product)));
    }
}

// Not in QuantLib's suite. Expected values computed with QuantLib 1.44.

#[test]
fn geman_roncoroni_steps_match_quantlib() {
    let process = GemanRoncoroniProcess::new(geman_roncoroni_parameters(), 1).unwrap();
    for (dw, x0, drift, evolved) in [
        (0.3, 3.3, -6.107_305_463_756_22, 2.651_263_076_634_48),
        (0.3, 5.9, -97.107_305_463_756_2, 5.154_568_476_825_62),
        (-1.2, 3.3, -6.107_305_463_756_22, 2.129_532_871_768_8),
        (-1.2, 5.9, -97.107_305_463_756_2, 5.156_976_142_031_27),
        (2.0, 3.3, -6.107_305_463_756_22, 3.938_029_023_178_4),
        (2.0, 5.9, -97.107_305_463_756_2, 5.204_528_285_637_18),
    ] {
        assert_close(process.drift(0.7, x0), drift, 1e-13, "drift");
        assert_close(
            process.diffusion(0.7, x0),
            3.045_024_420_541_27,
            1e-13,
            "diffusion",
        );
        assert_close(
            process.std_deviation(0.7, x0, 0.1),
            0.363_784_052_774_139,
            1e-13,
            "deviation",
        );
        // C++'s seed, from the draw
        #[expect(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            reason = "as in C++; the sum is positive"
        )]
        let seed = (1234.0 * dw + 56789.0) as u64;
        let mut rng = MersenneTwisterUniformRng::new(seed);
        let du = [rng.next().value, rng.next().value];
        assert_close(
            process.evolve_with(0.7, x0, 0.1, dw, du),
            evolved,
            1e-13,
            "step",
        );
        // the generator of the process itself
        let seeded = GemanRoncoroniProcess::new(geman_roncoroni_parameters(), seed).unwrap();
        assert_close(
            seeded.evolve(0.7, x0, 0.1, dw),
            evolved,
            1e-13,
            "seeded step",
        );
    }
}

#[test]
fn storage_prices_match_quantlib() {
    // the shape ends at zero: C++ ignores it in the final value
    let shape = (1..=13).map(|i| {
        let value = if i == 13 {
            0.0
        } else {
            0.1 * Real::from(i).sin()
        };
        (Real::from(i) / 12.0, value)
    });
    let shape = LogPriceShape::new(shape.collect()).unwrap();
    let engine = FdSimpleExtOuStorageEngine::new(ou(1.0, 0.5, 3.0), curve(0.1)).with_x_grid(50);
    for (capacity, load, rate, expected) in [
        (
            50.0,
            0.0,
            1.0,
            [
                6.582_078_406_899_35,
                11.994_112_580_676_5,
                6.091_221_814_810_34,
                10.437_538_336_687_4,
            ],
        ),
        (
            10.0,
            4.0,
            2.5,
            [
                91.903_264_633_568_5,
                113.243_235_121_895,
                91.851_023_115_237_7,
                112.996_546_673_805,
            ],
        ),
        (
            10.0,
            3.3,
            4.0,
            [
                78.945_668_376_661_1,
                111.625_768_277_292,
                78.923_869_681_294_8,
                111.344_012_475_159,
            ],
        ),
    ] {
        let option = VanillaStorageOption::new(monthly_exercise(), capacity, load, rate).unwrap();
        let engines = [
            engine.clone(),
            engine.clone().with_shape(shape.clone()),
            engine.clone().with_y_grid(21),
            engine.clone().with_y_grid(21).with_shape(shape.clone()),
        ];
        for (engine, expected) in engines.iter().zip(expected) {
            let calculated = engine.calculate(&option).unwrap().value;
            assert_close(calculated, expected, 1e-9, "storage");
        }
    }
}

/// With a constant price and no interest, trading gains nothing.
#[test]
fn storage_content_is_sold_at_the_shaped_price() {
    let shape = LogPriceShape::new(vec![(2.0, 0.5)]).unwrap();
    let engine = FdSimpleExtOuStorageEngine::new(ou(1.0, 1.0e-4, 3.0), curve(0.0))
        .with_shape(shape)
        .with_x_grid(20);
    let option = VanillaStorageOption::new(monthly_exercise(), 10.0, 4.0, 0.1).unwrap();
    let value = engine.calculate(&option).unwrap().value;
    assert_close(value, 4.0 * 3.5_f64.exp(), 1e-3, "content");
}

#[test]
fn spread_prices_match_quantlib() {
    let shape = (1..=13).map(|i| (Real::from(i) / 12.0, 0.1 * Real::from(i).sin()));
    let shape = LogPriceShape::new(shape.collect()).unwrap();
    let engine = FdKlugeExtOuSpreadEngine::new(spread_process(), curve(0.1))
        .with_t_grid(10)
        .with_x_grid(40)
        .with_y_grid(15)
        .with_u_grid(15);
    let shaped = engine.clone().with_fuel_shape(shape);
    let european = Exercise::european(today() + Period::new(12, TimeUnit::Months));
    for (exercise, plain_price, shaped_price) in [
        (european, 29.942_206_264_158_6, 29.361_780_033_909_1),
        (
            monthly_exercise(),
            51.116_592_788_463_2,
            50.813_678_994_363_8,
        ),
    ] {
        let option = BasketOption::new(spread_payoff(), exercise);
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

    let process = spread_process();
    let start: Array = vec![3.1, 0.2, 2.9].into();
    let dw: Array = vec![0.4, 2.5, -0.3, -0.8].into();
    let x = process.evolve(0.1, &start, 0.1, &dw).unwrap();
    for (x, expected) in x.iter().zip([
        3.331_328_419_999,
        0.602_357_541_026_952,
        2.733_966_718_802_19,
    ]) {
        assert_close(*x, expected, 1e-12, "evolve");
    }
}

/// C++'s diffusion matrix writes out of bounds.
#[test]
fn diffusion_matrix_has_the_correlation() {
    let process = spread_process();
    let diffusion = process.diffusion(0.0, &process.initial_values()).unwrap();
    assert_eq!((diffusion.rows(), diffusion.columns()), (3, 4));
    let covariance = |i, j| -> Real { (0..4).map(|k| diffusion[(i, k)] * diffusion[(j, k)]).sum() };
    assert_close(covariance(0, 0), 4.0, 1e-14, "power");
    assert_close(covariance(2, 2), 1.4, 1e-14, "fuel");
    assert_close(covariance(0, 2), 0.5 * 2.0 * 1.4_f64.sqrt(), 1e-14, "both");
    assert_close(covariance(1, 1), 0.0, 0.0, "jumps");
}

#[test]
fn start_limits_match_quantlib() {
    let exercise = SwingExercise::every(today(), today() + 1, 3600).unwrap();
    let hours = || (0..48).map(Real::from);
    let fuel: Vec<Real> = hours().map(|i| 21.0 + i.sin()).collect();
    let power: Vec<Real> = hours().map(|i| 66.0 + 25.0 * (0.5 * i).sin()).collect();
    let shape = |prices: &[Real]| {
        let points = (1..).zip(prices);
        let points = points.map(|(i, price)| (Real::from(i) / HOURS_PER_YEAR, price.ln()));
        LogPriceShape::new(points.collect()).unwrap()
    };
    let fd_engine = FdSimpleKlugeExtOuVppEngine::new(plant_process(), curve(0.1))
        .with_fuel_shape(shape(&fuel))
        .with_power_shape(shape(&power))
        .with_fuel_cost_addon(3.0)
        .with_x_grid(15)
        .with_y_grid(6)
        .with_u_grid(7);
    let intrinsic_engine = DynProgVppIntrinsicValueEngine::new(fuel, power, 3.0).unwrap();
    for (max_starts, intrinsic, fd_value) in [
        (None, 22_365.185_749_139_7, 23_071.165_038_496),
        (Some(0), 20_972.935_622_474_8, 21_669.246_951_387_8),
        (Some(1), 21_442.125_776_271, 22_141.037_351_291_3),
        (Some(2), 21_905.404_050_549_1, 22_608.052_200_291_3),
    ] {
        let terms = VppTerms {
            t_min_up: 3,
            start_up_fuel: 2.0,
            start_up_fix_cost: 10.0,
            max_starts,
            ..plant()
        };
        let option = VanillaVppOption::new(terms, exercise.clone()).unwrap();
        let value = intrinsic_engine.calculate(&option).unwrap().value;
        assert_close(value, intrinsic, 1e-10, "intrinsic");
        let value = fd_engine.calculate(&option).unwrap().value;
        assert_close(value, fd_value, 1e-9, "finite differences");
    }

    // more time steps do not add periods; C++ gives 38163 here
    let terms = VppTerms {
        t_min_up: 3,
        start_up_fuel: 2.0,
        start_up_fix_cost: 10.0,
        ..plant()
    };
    let option = VanillaVppOption::new(terms, exercise).unwrap();
    let value = fd_engine.with_t_grid(30).calculate(&option).unwrap().value;
    assert_close(value, 23_071.165, 1e-4, "more steps");
}

#[test]
fn past_instruments_are_worthless_and_todays_pay() {
    let exercise = |date| Exercise::bermudan(vec![date], false).unwrap();
    let storage = |date| VanillaStorageOption::new(exercise(date), 10.0, 4.0, 1.0).unwrap();
    let engine = FdSimpleExtOuStorageEngine::new(ou(1.0, 0.5, 3.0), curve(0.1));
    assert!(storage(today() - 1).is_expired(today()).unwrap());
    assert_close(
        engine.calculate(&storage(today() - 1)).unwrap().value,
        0.0,
        0.0,
        "past",
    );
    let value = engine.calculate(&storage(today())).unwrap().value;
    assert_close(value, 4.0 * 3.0_f64.exp(), 1e-14, "today");

    let spread = |date| BasketOption::new(spread_payoff(), Exercise::european(date));
    let engine = FdKlugeExtOuSpreadEngine::new(spread_process(), curve(0.1))
        .with_power_shape(LogPriceShape::new(vec![(1.0, 1.0)]).unwrap());
    assert_close(
        engine.calculate(&spread(today() - 1)).unwrap().value,
        0.0,
        0.0,
        "past",
    );
    let value = engine.calculate(&spread(today())).unwrap().value;
    assert_close(value, 4.0_f64.exp() - 2.0 * 3.0_f64.exp(), 1e-14, "today");

    let past = SwingExercise::new(vec![today() - 1]).unwrap();
    let plant = VanillaVppOption::new(plant(), past).unwrap();
    assert!(plant.is_expired(today()).unwrap());
    let engine = FdSimpleKlugeExtOuVppEngine::new(plant_process(), curve(0.1));
    assert_close(engine.calculate(&plant).unwrap().value, 0.0, 0.0, "past");
}

#[test]
fn bad_input_is_rejected() {
    let changes: [fn(&mut GemanRoncoroniParameters); 7] = [
        |p| p.theta1 = 0.0,
        |p| p.theta2 = -1.0,
        |p| p.theta3 = 0.0,
        |p| p.psi = 0.0,
        |p| p.k = 0.0,
        |p| p.sig2 = -1.0,
        |p| p.a = -11.0,
    ];
    for change in changes {
        let mut parameters = geman_roncoroni_parameters();
        change(&mut parameters);
        assert!(GemanRoncoroniProcess::new(parameters, 1).is_err());
    }
    for rho in [-1.1, 1.1, Real::NAN] {
        assert!(KlugeExtOuProcess::new(rho, kluge_process(), ou(1.0, 1.0, 0.0)).is_err());
    }

    let storage =
        |capacity, load, rate| VanillaStorageOption::new(monthly_exercise(), capacity, load, rate);
    assert!(storage(0.0, 0.0, 1.0).is_err());
    assert!(storage(1.0, 0.0, 0.0).is_err());
    assert!(storage(1.0, -0.1, 1.0).is_err());
    assert!(storage(1.0, 1.1, 1.0).is_err());
    assert!(storage(1.0, 0.0, 1.1).is_err());
    assert!(VanillaStorageOption::new(Exercise::european(today()), 1.0, 0.0, 1.0).is_err());

    let changes: [fn(&mut VppTerms); 6] = [
        |t| t.t_min_up = 0,
        |t| t.t_min_down = 0,
        |t| t.p_min = -1.0,
        |t| t.p_max = 7.0,
        |t| t.heat_rate = -1.0,
        |t| t.start_up_fuel = -1.0,
    ];
    for change in changes {
        let mut terms = plant();
        change(&mut terms);
        assert!(VanillaVppOption::new(terms, a_week()).is_err());
    }

    assert!(DynProgVppIntrinsicValueEngine::new(vec![1.0], vec![], 0.0).is_err());
    let one_price = DynProgVppIntrinsicValueEngine::new(vec![1.0], vec![1.0], 0.0).unwrap();
    let option = VanillaVppOption::new(plant(), a_week()).unwrap();
    assert!(one_price.calculate(&option).is_err());

    let mesher = Uniform1dMesher::new(0.0, 1.0, 3).unwrap();
    let mesher = Arc::new(FdmMesherComposite::from_1d(Arc::new(mesher)).unwrap());
    let prices = VppPrices {
        fuel: Arc::new(Constant(1.0)),
        spark_spread: Arc::new(Constant(1.0)),
        fuel_cost_addon: 0.0,
    };
    assert!(FdmVppStepCondition::new(plant(), prices, mesher, 0).is_err());
}

#[test]
fn forward_payoff_can_be_negative() {
    let put = VanillaForwardPayoff::new(OptionType::Put, 30.0);
    assert_close(put.value(32.0), -2.0, 0.0, "put");
    let call = VanillaForwardPayoff::new(OptionType::Call, 30.0);
    assert_close(call.value(32.0), 2.0, 0.0, "call");
    assert_eq!(call.name(), "ForwardTypePayoff");
}
