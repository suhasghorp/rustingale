//! Port of `test-suite/fdcir.cpp`: the FD engine for a Black-Scholes equity
//! with a Cox-Ingersoll-Ross short rate.
//!
//! C++ checks the value against 4.275 to 3e-4 for six schemes; here the
//! value and Greeks are also checked against C++'s own, printed by a
//! reference program built on QuantLib 1.44. C++ runs on today's date; the
//! port fixes it (the option's time to maturity is one year either way).

use std::sync::Arc;

use rustingale_cashflows::dividend_vector;
use rustingale_core::OptionType::{Call, Put};
use rustingale_core::{PlainVanillaPayoff, Real, SimpleQuote};
use rustingale_engines::{FdBlackScholesVanillaEngine, FdCirVanillaEngine};
use rustingale_instruments::{OptionResults, PricingEngine, VanillaOption};
use rustingale_math::Array;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, FdmMesherComposite, FdmSchemeDesc,
    Uniform1dMesher,
};
use rustingale_models::finitedifferences::{FdmCirOp, FdmQuantoHelper};
use rustingale_models::processes::{CoxIngersollRossProcess, GeneralizedBlackScholesProcess};
use rustingale_termstructures::volatility::{
    BlackConstantVol, BlackVarianceCurve, BlackVolTimeExtrapolation,
};
use rustingale_termstructures::yields::{FlatForward, ZeroCurve};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{Calendar, Date, DayCounter, Exercise, Month, Period, TimeUnit};

fn close(calculated: Real, expected: Real, tolerance: Real, what: &str) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{what}: calculated {calculated}, expected {expected}, difference {:e}, tolerance {tolerance:e}",
        (calculated - expected).abs()
    );
}

fn dc() -> DayCounter {
    DayCounter::new(Actual365Fixed::new())
}

fn today() -> Date {
    Date::new(8, Month::December, 2026).unwrap()
}

fn maturity() -> Date {
    today() + 365
}

fn months(n: i32) -> Date {
    today() + Period::new(n, TimeUnit::Months)
}

fn flat(rate: Real) -> Arc<FlatForward> {
    Arc::new(FlatForward::continuous(today(), rate, dc()).unwrap())
}

/// Spot 36, no dividend yield, 6% risk-free rate, 20% volatility.
fn bsm_process() -> Arc<GeneralizedBlackScholesProcess> {
    Arc::new(
        GeneralizedBlackScholesProcess::with_constant_vol(
            SimpleQuote::new(36.0).into_arc(),
            flat(0.0),
            flat(0.06),
            Arc::new(BlackConstantVol::new(
                today(),
                Calendar::new(NullCalendar::new()),
                0.20,
                dc(),
            )),
        )
        .unwrap(),
    )
}

/// The dividend yield and volatility depend on time: zero rates 1%, 3%,
/// 5% at today, six months and two years; volatilities 15%, 25%, 22% at
/// three months, nine months and two years.
fn term_structure_process() -> Arc<GeneralizedBlackScholesProcess> {
    let q = ZeroCurve::new(
        vec![
            today(),
            months(6),
            today() + Period::new(2, TimeUnit::Years),
        ],
        vec![0.01, 0.03, 0.05],
        dc(),
    )
    .unwrap();
    let vol = BlackVarianceCurve::new(
        today(),
        &[
            months(3),
            months(9),
            today() + Period::new(2, TimeUnit::Years),
        ],
        &[0.15, 0.25, 0.22],
        dc(),
        true,
        BlackVolTimeExtrapolation::default(),
    )
    .unwrap();
    Arc::new(GeneralizedBlackScholesProcess::with_variance_curve(
        SimpleQuote::new(36.0).into_arc(),
        Arc::new(q),
        flat(0.06),
        Arc::new(vol),
    ))
}

const RHO: Real = 0.00789;

/// C++'s market-price-of-risk adjusted CIR process.
fn cir_process() -> Arc<CoxIngersollRossProcess> {
    let (speed, sigma, level, r0, lambda) = (1.2188, 0.02438, 0.0183, 0.06, -0.5726);
    let new_speed = speed + sigma * lambda; // 1.0792
    let new_level = level * speed / new_speed; // 0.0240
    Arc::new(CoxIngersollRossProcess::new(new_speed, sigma, r0, new_level).unwrap())
}

/// `(npv, delta, gamma, theta)`
type Greeks = (Real, Real, Real, Real);

fn check(
    results: &OptionResults,
    expected: Greeks,
    tolerance: Real,
    theta_tolerance: Real,
    case: &str,
) {
    let (npv, delta, gamma, theta) = expected;
    close(results.value, npv, tolerance, &format!("{case}: npv"));
    close(
        results.delta.unwrap(),
        delta,
        tolerance,
        &format!("{case}: delta"),
    );
    close(
        results.gamma.unwrap(),
        gamma,
        tolerance,
        &format!("{case}: gamma"),
    );
    close(
        results.theta.unwrap(),
        theta,
        theta_tolerance,
        &format!("{case}: theta"),
    );
}

#[test]
fn test_fdm_cir_convergence() {
    let option = VanillaOption::european(PlainVanillaPayoff::new(Put, 40.0), maturity());
    let cases: [(&str, FdmSchemeDesc, Greeks); 6] = [
        (
            "Hundsdorfer",
            FdmSchemeDesc::hundsdorfer(),
            (
                4.275_161_306_620_121_1,
                -0.584_654_294_375_682_28,
                0.054_105_557_717_895_755,
                -0.624_731_223_387_389_51,
            ),
        ),
        (
            "ModifiedCraigSneyd",
            FdmSchemeDesc::modified_craig_sneyd(),
            (
                4.275_105_678_383_953_4,
                -0.584_525_310_569_201_98,
                0.054_097_188_312_815_736,
                -0.624_939_411_587_038_92,
            ),
        ),
        (
            "ModifiedHundsdorfer",
            FdmSchemeDesc::modified_hundsdorfer(),
            (
                4.275_124_034_790_335,
                -0.584_576_709_250_051_67,
                0.054_107_980_316_377_91,
                -0.625_050_418_876_818_89,
            ),
        ),
        (
            "CraigSneyd",
            FdmSchemeDesc::craig_sneyd(),
            (
                4.275_278_879_561_997_6,
                -0.584_098_307_347_663_55,
                0.053_810_943_960_152_124,
                -0.621_274_930_077_701_07,
            ),
        ),
        (
            "TrBDF2",
            FdmSchemeDesc::tr_bdf2(),
            (
                4.275_125_945_457_662_4,
                -0.584_581_587_069_132_77,
                0.054_109_974_779_802_172,
                -0.625_069_479_651_896_19,
            ),
        ),
        (
            "CrankNicolson",
            FdmSchemeDesc::crank_nicolson(),
            (
                4.275_283_104_764_507_2,
                -0.584_059_446_862_045_03,
                0.053_784_416_392_578_416,
                -0.620_867_481_459_664_19,
            ),
        ),
    ];
    let (expected, tolerance) = (4.275, 0.0003);
    for (name, scheme, cpp) in cases {
        let results = FdCirVanillaEngine::new(cir_process(), bsm_process(), RHO)
            .with_scheme(scheme)
            .calculate(&option)
            .unwrap();
        close(results.value, expected, tolerance, name);
        // In 2-D, Crank-Nicolson's implicit half step is solved by BiCGStab
        // to a relative residual of 1e-8, which fixes the result only to
        // about 1e-8 (a tighter solve moves it by 5e-8); theta divides that
        // by its 0.0027-year step. The other schemes solve directly.
        let (tolerance, theta_tolerance) = if name == "CrankNicolson" {
            (1e-7, 1e-5)
        } else {
            (1e-11, 1e-11)
        };
        check(
            &results,
            cpp,
            tolerance,
            theta_tolerance,
            &format!("{name} against C++"),
        );
    }
}

#[test]
fn test_early_exercise_and_term_structures() {
    let put = PlainVanillaPayoff::new(Put, 40.0);
    let american = VanillaOption::new(put, Exercise::american(today(), maturity(), false).unwrap());
    let european = VanillaOption::european(put, maturity());
    // rho = -0.3 is near the scheme's stability limit with this narrow rate
    // grid (0.5 diverges in C++ too): rounding is amplified to 3e-11, and
    // to 3.5e-10 in theta
    let engine = FdCirVanillaEngine::new(cir_process(), term_structure_process(), -0.3);
    let cases: [(&str, &VanillaOption, Greeks); 2] = [
        (
            "American put",
            &american,
            (
                5.619_665_020_721_942_7,
                -0.495_496_804_918_227_73,
                -0.126_952_334_896_663_08,
                -2.150_102_185_175_853_7,
            ),
        ),
        (
            "European put",
            &european,
            (
                5.513_824_769_811_071_4,
                -0.599_199_554_771_988_39,
                0.043_535_609_731_398_174,
                0.047_414_273_053_197_731,
            ),
        ),
    ];
    for (name, option, cpp) in cases {
        let results = engine.calculate(option).unwrap();
        check(
            &results,
            cpp,
            1e-10,
            1e-9,
            &format!("{name}, time-dependent q and vol"),
        );
    }

    let bermudan = VanillaOption::new(
        PlainVanillaPayoff::new(Call, 35.0),
        Exercise::bermudan(vec![months(4), months(8), maturity()], false).unwrap(),
    );
    let results = FdCirVanillaEngine::new(cir_process(), term_structure_process(), RHO)
        .with_t_grid(20)
        .with_x_grid(50)
        .with_r_grid(30)
        .with_damping_steps(2)
        .calculate(&bermudan)
        .unwrap();
    check(
        &results,
        (
            3.910_330_849_957_554_6,
            0.593_909_121_810_320_96,
            0.044_943_466_638_349_062,
            -1.027_869_456_630_096_8,
        ),
        1e-11,
        1e-11,
        "Bermudan call, damping steps",
    );
    let results = FdCirVanillaEngine::new(cir_process(), term_structure_process(), RHO)
        .with_t_grid(40)
        .with_x_grid(60)
        .with_r_grid(20)
        .with_scheme(FdmSchemeDesc::douglas())
        .calculate(&bermudan)
        .unwrap();
    check(
        &results,
        (
            3.911_141_491_843_473_7,
            0.593_829_253_882_812_49,
            0.044_924_770_800_183_27,
            -1.028_316_257_404_033_4,
        ),
        1e-11,
        1e-11,
        "Bermudan call, Douglas",
    );
}

#[test]
fn test_cash_dividend() {
    let option = VanillaOption::european(PlainVanillaPayoff::new(Call, 35.0), maturity());
    let results = FdCirVanillaEngine::new(cir_process(), bsm_process(), RHO)
        .with_dividends(dividend_vector(&[months(6)], &[1.0]).unwrap())
        .calculate(&option)
        .unwrap();
    check(
        &results,
        (
            3.580_970_051_326_957_1,
            0.623_157_412_786_680_8,
            0.053_435_843_644_279_869,
            -1.980_045_407_948_001_9,
        ),
        1e-11,
        1e-11,
        "call with a cash dividend",
    );
}

#[test]
fn test_expired_option() {
    let option = VanillaOption::european(PlainVanillaPayoff::new(Put, 40.0), today() - 1);
    let results = FdCirVanillaEngine::new(cir_process(), bsm_process(), RHO)
        .calculate(&option)
        .unwrap();
    assert_eq!(results.value, 0.0);

    // expiring today: the exercise value, not expired as in C++
    let option = VanillaOption::european(PlainVanillaPayoff::new(Put, 40.0), today());
    let results = FdCirVanillaEngine::new(cir_process(), bsm_process(), RHO)
        .calculate(&option)
        .unwrap();
    close(results.value, 4.0, 1e-14, "expiring today");
    assert!(results.delta.is_none());
}

#[test]
fn test_cir_op() {
    let mesher: Arc<dyn FdmMesher> = Arc::new(
        FdmMesherComposite::from_2d(
            Arc::new(Uniform1dMesher::new(3.0, 4.0, 6).unwrap()),
            Arc::new(Uniform1dMesher::new(0.01, 0.1, 5).unwrap()),
        )
        .unwrap(),
    );
    let mut op = FdmCirOp::new(
        &mesher,
        &cir_process(),
        &term_structure_process(),
        -0.3,
        40.0,
    )
    .unwrap();
    op.set_time(0.2, 0.3).unwrap();
    let u: Array = (0..30)
        .map(|i| (Real::from(i) * 0.37).sin() + 2.0)
        .collect();
    let dt = 0.01;
    assert_eq!(op.size(), 2);
    assert!(op.apply_direction(2, &u).is_err());
    assert!(op.solve_splitting(2, &u, dt).is_err());
    let sum = &(&op.apply_direction(0, &u).unwrap() + &op.apply_direction(1, &u).unwrap())
        + &op.apply_mixed(&u).unwrap();
    let applied = op.apply(&u).unwrap();
    for (a, b) in applied.iter().zip(sum.iter()) {
        close(*a, *b, 1e-14, "apply is the sum of its parts");
    }
    let matrix = op.to_matrix().unwrap().prod(&u).unwrap();
    for (a, b) in applied.iter().zip(matrix.iter()) {
        close(*a, *b, 1e-12, "matrix against apply");
    }
    let decomposition = op.to_matrix_decomp().unwrap();
    assert_eq!(decomposition.len(), 3);
    let mixed = op.apply_mixed(&u).unwrap();
    for (a, b) in decomposition[2].prod(&u).unwrap().iter().zip(mixed.iter()) {
        close(*a, *b, 1e-12, "mixed matrix against apply_mixed");
    }
    let split = op
        .solve_splitting(1, &op.solve_splitting(0, &u, dt).unwrap(), dt)
        .unwrap();
    assert_eq!(op.preconditioner(&u, dt).unwrap(), split);
    assert_ne!(split, op.solve_splitting(0, &u, dt).unwrap());
}

/// With a nearly deterministic rate, flat at its level, the quanto price is
/// that of the Black-Scholes engine with the same helper.
#[test]
fn quanto_adjustment_agrees_with_black_scholes() {
    let process = bsm_process();
    let cir = Arc::new(CoxIngersollRossProcess::new(1.0, 1e-4, 0.06, 0.06).unwrap());
    let helper = Arc::new(FdmQuantoHelper::new(
        flat(0.06),
        flat(0.02),
        Arc::new(BlackConstantVol::new(
            today(),
            Calendar::new(NullCalendar::new()),
            0.15,
            dc(),
        )),
        0.5,
        1.0,
    ));
    let option = VanillaOption::new(
        PlainVanillaPayoff::new(Put, 40.0),
        Exercise::european(maturity()),
    );
    let expected = FdBlackScholesVanillaEngine::new(Arc::clone(&process))
        .with_x_grid(400)
        .with_quanto_helper(Arc::clone(&helper))
        .calculate(&option)
        .unwrap()
        .value;
    let engine = FdCirVanillaEngine::new(cir, process, 0.0)
        .with_t_grid(50)
        .with_x_grid(400)
        .with_r_grid(20);
    let plain = engine.calculate(&option).unwrap().value;
    let quanto = engine
        .with_quanto_helper(helper)
        .calculate(&option)
        .unwrap()
        .value;
    close(quanto, expected, 2e-3, "quanto");
    assert!(quanto > plain + 0.5, "quanto {quanto}, plain {plain}");
}
