//! Variants of the Black-Scholes process against QuantLib, which has no
//! test of its own for them (`ql/experimental/processes/`). Expected values
//! come from `tools/quantlib-defects/processes.cpp`.

use std::sync::Arc;

use rustingale_core::{Real, SimpleQuote};
use rustingale_experimental::{
    ExtendedBlackScholesDiscretization, ExtendedBlackScholesMertonProcess, VegaStress,
};
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_math::matrix::Matrix;
use rustingale_methods::StochasticProcess1D;
use rustingale_models::processes::GeneralizedBlackScholesProcess;
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceSurface, BlackVarianceSurfaceExtrapolation,
    BlackVolTermStructure,
};
use rustingale_termstructures::yields::FlatForward;
use rustingale_time::calendars::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Month};

fn today() -> Date {
    Date::new(15, Month::May, 2023).unwrap()
}

fn act365() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

#[track_caller]
fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "calculated {calculated}, expected {expected}"
    );
}

/// Spot 100, rate 5%, dividend yield 2%.
fn process(volatility: Arc<dyn BlackVolTermStructure>) -> GeneralizedBlackScholesProcess {
    let flat = |rate| Arc::new(FlatForward::continuous(today(), rate, act365()).unwrap());
    GeneralizedBlackScholesProcess::new(
        SimpleQuote::new(100.0).into_arc(),
        flat(0.02),
        flat(0.05),
        volatility,
    )
}

fn constant() -> GeneralizedBlackScholesProcess {
    process(Arc::new(BlackConstantVol::new(
        today(),
        Calendar::new(NullCalendar::new()),
        0.3,
        act365(),
    )))
}

fn smile() -> GeneralizedBlackScholesProcess {
    let mut vols = Matrix::from_elem(3, 2, 0.0);
    for (i, row) in [[0.4, 0.38], [0.3, 0.3], [0.25, 0.26]].iter().enumerate() {
        for (j, &v) in row.iter().enumerate() {
            vols[(i, j)] = v;
        }
    }
    process(Arc::new(
        BlackVarianceSurface::new(
            today(),
            Calendar::new(NullCalendar::new()),
            &[today() + 365, today() + 730],
            vec![50.0, 100.0, 200.0],
            &vols,
            act365(),
            BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
            BlackVarianceSurfaceExtrapolation::InterpolatorDefaultExtrapolation,
        )
        .unwrap(),
    ))
}

fn extended(
    process: GeneralizedBlackScholesProcess,
    discretization: ExtendedBlackScholesDiscretization,
) -> ExtendedBlackScholesMertonProcess {
    ExtendedBlackScholesMertonProcess::new(process, discretization)
}

const SCHEMES: [ExtendedBlackScholesDiscretization; 3] = [
    ExtendedBlackScholesDiscretization::Euler,
    ExtendedBlackScholesDiscretization::Milstein,
    ExtendedBlackScholesDiscretization::PredictorCorrector,
];

#[test]
fn constant_volatility_steps_are_exact() {
    for scheme in SCHEMES {
        let p = extended(constant(), scheme);
        assert_close(p.drift(0.5, 90.0), -0.015, 1e-10);
        assert_close(p.diffusion(0.5, 90.0), 0.3, 1e-13);
        // C++'s predictor-corrector; its Euler lacks -1/2 sigma^2, and its
        // Milstein corrects a volatility that doesn't change
        for (dw, expected) in [
            (0.0, 89.663_132_022_200_8),
            (0.7, 99.589_792_094_782_8),
            (-1.2, 74.892_943_239_980_5),
        ] {
            assert_close(p.evolve(0.5, 90.0, 0.25, dw), expected, 1e-8);
        }
    }
}

#[test]
fn the_mean_is_the_forward_with_a_smile() {
    let gauss = GaussHermiteIntegration::new(32, 0.0).unwrap();
    for scheme in SCHEMES {
        let p = extended(smile(), scheme);
        assert_close(p.drift(0.5, 90.0), -0.021_999_999_999_986_5, 1e-12);
        assert_close(p.diffusion(0.5, 90.0), 0.322_490_309_931_942, 1e-13);
        let dt = 0.01;
        let mean = gauss
            .integrate(|x| p.evolve(0.5, 90.0, dt, std::f64::consts::SQRT_2 * x) * (-x * x).exp())
            / std::f64::consts::PI.sqrt();
        let forward = 90.0 * (0.03_f64 * dt).exp();
        // the steps have an error of order dt^1.5 at worst
        assert_close(mean, forward, 2e-3);
    }
}

#[test]
fn milstein_adds_the_slope_of_the_volatility() {
    let euler = extended(smile(), ExtendedBlackScholesDiscretization::Euler);
    let milstein = extended(smile(), ExtendedBlackScholesDiscretization::Milstein);
    // 1/2 b b' (dW^2 - dt) on the log, with b' the slope in the log
    let (t, x, dt, dw) = (0.5, 90.0, 0.25, 0.7);
    let h = 1e-4_f64;
    let slope =
        (milstein.diffusion(t, x * h.exp()) - milstein.diffusion(t, x * (-h).exp())) / (2.0 * h);
    let expected = 0.5 * milstein.diffusion(t, x) * slope * dt * (dw * dw - 1.0);
    let calculated = (milstein.evolve(t, x, dt, dw) / euler.evolve(t, x, dt, dw)).ln();
    assert!(slope < -0.01, "{slope}");
    assert_close(calculated, expected, 1e-6);
}

#[test]
fn vega_stress_matches_quantlib() {
    let stress = VegaStress {
        times: (0.4, 0.8),
        assets: (80.0, 110.0),
        level: 0.05,
    };
    let flat = stress.apply_to(&constant()).unwrap();
    for (t, x, expected) in [
        (0.5, 90.0, 0.35),
        (0.3, 90.0, 0.3),
        (0.5, 79.0, 0.3),
        (0.8, 110.0, 0.35),
    ] {
        assert_close(flat.diffusion(t, x), expected, 1e-13);
    }
    assert_close(flat.drift(0.5, 90.0), -0.031_25, 1e-10);
    // C++ leaves the stress out here: 99.5898 and 0.15
    assert_close(flat.std_deviation(0.5, 90.0, 0.25), 0.175, 1e-13);
    let step = 90.0 * (0.25 * (0.03 - 0.5 * 0.35 * 0.35) + 0.175 * 0.7_f64).exp();
    assert_close(flat.evolve(0.5, 90.0, 0.25, 0.7), step, 1e-7);

    let smiling = stress.apply_to(&smile()).unwrap();
    for (t, x, expected) in [
        (0.5, 90.0, 0.405_344_722_610_026),
        (0.3, 90.0, 0.350_818_496_719_444),
        (0.5, 79.0, 0.398_725_425_113_589),
        (0.8, 110.0, 0.342_596_832_366_536),
    ] {
        assert_close(smiling.diffusion(t, x), expected, 1e-9);
    }
    assert_close(
        smiling.evolve(0.5, 90.0, 0.25, 0.7),
        102.374_973_183_084,
        1e-6,
    );
    assert_close(
        smiling.std_deviation(0.5, 90.0, 0.25),
        0.202_672_361_305_013,
        1e-9,
    );
    assert_close(smiling.drift(0.5, 90.0), -0.052_152_172_073_885_9, 1e-8);
}

#[test]
fn a_stress_everywhere_shifts_the_volatility() {
    let shifted = VegaStress::everywhere(-0.1).apply_to(&constant()).unwrap();
    assert_close(shifted.diffusion(3.0, 1.0), 0.2, 1e-12);
    let backwards = VegaStress {
        times: (1.0, 0.5),
        ..VegaStress::everywhere(0.1)
    };
    assert!(backwards.apply_to(&constant()).is_err());
}
