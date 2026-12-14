//! Port of `reference/QuantLib/test-suite/interpolations.cpp` (QuantLib v1.44).

#![allow(
    clippy::cast_lossless,
    clippy::cast_precision_loss,
    clippy::excessive_precision,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::needless_range_loop,
    clippy::similar_names,
    clippy::too_many_lines,
    clippy::unreadable_literal,
    reason = "QuantLib test port preserves upstream test suite formatting"
)]

use rustingale_core::constants::M_PI;
use rustingale_core::{Integer, Natural, QL_EPSILON, Real, Size, Time, close_enough, close_n};
use rustingale_math::array::Array;
use rustingale_math::functions::{BSpline, GaussianKernel, RichardsonExtrapolation};
use rustingale_math::integrals::{Integrator, SimpsonIntegral};
use rustingale_math::interpolations::{
    Abcd, AbcdFunction, AbcdInterpolation, AkimaCubicInterpolation, BackwardFlat,
    BackwardFlatInterpolation, BackwardflatLinear, BackwardflatLinearInterpolation, Bicubic,
    BicubicSpline, Bilinear, BilinearInterpolation, BoundaryCondition, ChebyshevInterpolation,
    ConvexMonotone, ConvexMonotoneInterpolation, Cubic, CubicInterpolation, CubicNaturalSpline,
    DataTable, DerivativeApprox, Extrapolator, FlatExtrapolator, FlatExtrapolator2D, ForwardFlat,
    ForwardFlatInterpolation, FritschButlandCubic, HarmonicCubic, Interpolation, Interpolation1D,
    Interpolation2D, Interpolation2DTrait, InterpolationImpl, Interpolator, KernelInterpolation,
    KernelInterpolation2D, KrugerCubic, LagrangeInterpolation, LaplaceInterpolation, Linear,
    LinearInterpolation, LogCubic, LogCubicInterpolation, LogCubicNaturalSpline, LogLinear,
    LogLinearInterpolation, LogMixedLinearCubic, LogMixedLinearCubicInterpolation, MixedBehavior,
    MixedLinearCubic, MixedLinearCubicInterpolation, MixedLinearCubicNaturalSpline,
    MonotonicCubicNaturalSpline, MultiCubicSpline, NoArbSabr, NoArbSabrInterpolation,
    NoArbSabrModel, NoArbSabrSmileSection, NoArbSabrSpecs, Parabolic, PointsType, Sabr,
    SabrInterpolation, SabrSpecs, SplineGrid, VolatilityType, XabrSpecs, Zabr, ZabrInterpolation,
    ZabrShortMaturityLognormal, ZabrSmileSection, interpolate_without_update,
    laplace_interpolation, laplace_interpolation_default, noarb_sabr::bounds as noarb_bounds,
    sabr_floch_kennedy_volatility, sabr_guess, sabr_volatility, shifted_sabr_volatility,
    validate_sabr_parameters,
};
use rustingale_math::matrix::Matrix;
use rustingale_math::optimization::{EndCriteria, LevenbergMarquardt, OptimizationMethod, Simplex};
use rustingale_math::randomnumbers::{HaltonRsg, SobolRsg};
use std::sync::{Arc, Mutex};

// ---------------------------------------------------------------------------
// Shared C++ test helpers (lines 63-296 of test-suite/interpolations.cpp)
// ---------------------------------------------------------------------------

fn x_range(start: Real, finish: Real, points: Size) -> Vec<Real> {
    let mut x = vec![0.0; points];
    let dx = (finish - start) / (points - 1) as Real;
    for i in 0..points - 1 {
        x[i] = start + (i as Real) * dx;
    }
    x[points - 1] = finish;
    x
}

fn gaussian_vec(x: &[Real]) -> Vec<Real> {
    x.iter().map(|&xi| (-xi * xi).exp()).collect()
}

fn parabolic_vec(x: &[Real]) -> Vec<Real> {
    x.iter().map(|&xi| -xi * xi).collect()
}

fn check_values(kind: &str, cubic: &CubicInterpolation, x: &[Real], y: &[Real]) {
    let tolerance = 2.0e-15;
    for (&xi, &yi) in x.iter().zip(y.iter()) {
        let interpolated = cubic.value(xi).unwrap();
        let err = (interpolated - yi).abs();
        assert!(
            err <= tolerance,
            "{kind} interpolation failed at x = {xi}: interpolated={interpolated}, expected={yi}, error={err:e}"
        );
    }
}

fn check_1st_derivative_value(kind: &str, cubic: &CubicInterpolation, x: Real, value: Real) {
    let tolerance = 1.0e-14;
    let interpolated = cubic.derivative(x).unwrap();
    let error = (interpolated - value).abs();
    assert!(
        error <= tolerance,
        "{kind} interpolation first derivative failure at x = {x}: interpolated={interpolated}, expected={value}, error={error:e}"
    );
}

fn check_2nd_derivative_value(kind: &str, cubic: &CubicInterpolation, x: Real, value: Real) {
    let tolerance = 1.0e-13;
    let interpolated = cubic.second_derivative(x).unwrap();
    let error = (interpolated - value).abs();
    assert!(
        error <= tolerance,
        "{kind} interpolation second derivative failure at x = {x}: interpolated={interpolated}, expected={value}, error={error:e}"
    );
}

fn check_not_a_knot_condition(kind: &str, cubic: &CubicInterpolation) {
    let tolerance = 1.0e-14;
    let c = cubic.c_coefficients();
    assert!(
        (c[0] - c[1]).abs() <= tolerance,
        "{kind} interpolation failure: c[0]={} vs c[1]={}",
        c[0],
        c[1]
    );
    let n = c.len();
    assert!(
        (c[n - 2] - c[n - 1]).abs() <= tolerance,
        "{kind} interpolation failure: c[n-2]={} vs c[n-1]={}",
        c[n - 2],
        c[n - 1]
    );
}

fn check_symmetry(kind: &str, cubic: &CubicInterpolation, x_min: Real) {
    let tolerance = 1.0e-15;
    let mut x = x_min;
    while x < 0.0 {
        let y1 = cubic.value(x).unwrap();
        let y2 = cubic.value(-x).unwrap();
        let err = (y1 - y2).abs();
        assert!(
            err <= tolerance,
            "{kind} interpolation not symmetric at x={x}: g(x)={y1}, g(-x)={y2}, error={err:e}"
        );
        x += 0.1;
    }
}

/// Boost `BOOST_CHECK_CLOSE(left, right, pct)` equivalent (`pct` is percentage!).
fn ql_check_close(left: Real, right: Real, tol_pct: Real, label: &str) {
    if left == 0.0 && right == 0.0 {
        return;
    }
    let frac = tol_pct / 100.0;
    let diff = (left - right).abs();
    assert!(
        diff <= frac * left.abs() && diff <= frac * right.abs(),
        "{label}: left={left:.16e}, right={right:.16e}, diff={diff:.16e}, tol_pct={tol_pct:.16e}"
    );
}

fn multif(s: Real, t: Real, u: Real, v: Real, w: Real) -> Real {
    (s * t.ln().sinh() + (u.sin() * (3.0 * v).sin()).exp() + (v * w).ln().sinh()).sqrt()
}

fn epanechnikov_kernel(u: Real) -> Real {
    if u.abs() <= 1.0 {
        0.75 * (1.0 - u * u)
    } else {
        0.0
    }
}

fn sign(y1: Real, y2: Real) -> Integer {
    if y1 == y2 {
        0
    } else if y1 < y2 {
        1
    } else {
        -1
    }
}

fn gf(exponent: Real, factor: Real) -> impl Fn(Real) -> Real {
    move |h: Real| M_PI + factor * h.powf(exponent) + (factor * h).powf(exponent + 1.0)
}

fn lim_cos(h: Real) -> Real {
    -h.cos()
}

fn f_richardson(h: Real) -> Real {
    (1.0 + h).powf(1.0 / h)
}

fn lagrange_test_fct(x: Real) -> Real {
    x.abs() + 0.5 * x - x * x
}

#[derive(Debug, Clone)]
struct TestInterpolationImpl {
    x: Vec<Real>,
    y: Vec<Real>,
    update_calls: Size,
}

impl TestInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>) -> Self {
        Self {
            x,
            y,
            update_calls: 0,
        }
    }
}

impl InterpolationImpl for TestInterpolationImpl {
    fn update(&mut self) -> rustingale_core::Result<()> {
        self.update_calls += 1;
        Ok(())
    }

    fn x_min(&self) -> Real {
        self.x[0]
    }

    fn x_max(&self) -> Real {
        self.x[self.x.len() - 1]
    }

    fn x_values(&self) -> &[Real] {
        &self.x
    }

    fn y_values(&self) -> &[Real] {
        &self.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        x >= self.x_min() && x <= self.x_max()
    }

    fn value(&self, _x: Real) -> rustingale_core::Result<Real> {
        Ok(self.update_calls as Real)
    }

    fn primitive(&self, _x: Real) -> rustingale_core::Result<Real> {
        Ok(0.0)
    }

    fn derivative(&self, _x: Real) -> rustingale_core::Result<Real> {
        Ok(0.0)
    }

    fn second_derivative(&self, _x: Real) -> rustingale_core::Result<Real> {
        Ok(0.0)
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> rustingale_core::Result<()> {
        self.y = y;
        Ok(())
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

fn test_interpolation(x: Vec<Real>, y: Vec<Real>, update: bool) -> Interpolation {
    let mut imp = TestInterpolationImpl::new(x, y);
    if update {
        imp.update().unwrap();
    }
    Interpolation::from_impl(Box::new(imp))
}

struct TestInterpOld;

impl Interpolator for TestInterpOld {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> rustingale_core::Result<Interpolation> {
        Ok(test_interpolation(x, y, true))
    }

    fn is_global(&self) -> bool {
        true
    }

    fn required_points(&self) -> Size {
        2
    }
}

struct TestInterpNew;

impl Interpolator for TestInterpNew {
    fn interpolate(&self, x: Vec<Real>, y: Vec<Real>) -> rustingale_core::Result<Interpolation> {
        Ok(test_interpolation(x, y, true))
    }

    fn interpolate_without_update(
        &self,
        x: Vec<Real>,
        y: Vec<Real>,
    ) -> rustingale_core::Result<Interpolation> {
        Ok(test_interpolation(x, y, false))
    }

    fn is_global(&self) -> bool {
        true
    }

    fn required_points(&self) -> Size {
        2
    }
}

// ---------------------------------------------------------------------------
// Ported BOOST_AUTO_TEST_CASEs (1..=40)
// ---------------------------------------------------------------------------

#[test]
fn test_interpolate_without_update() {
    let x = x_range(-2.0, 2.0, 4);
    let y = parabolic_vec(&x);

    let mut interp = interpolate_without_update(&TestInterpOld, x.clone(), y.clone()).unwrap();
    assert_eq!(interp.value(0.0).unwrap(), 1.0);
    interp.update().unwrap();
    assert_eq!(interp.value(0.0).unwrap(), 2.0);

    let mut interp = interpolate_without_update(&TestInterpNew, x, y).unwrap();
    assert_eq!(interp.value(0.0).unwrap(), 0.0);
    interp.update().unwrap();
    assert_eq!(interp.value(0.0).unwrap(), 1.0);
}

#[test]
fn test_spline_error_on_gaussian_values() {
    let points: [Size; 4] = [5, 9, 17, 33];
    let tabulated_errors = [3.5e-2, 2.0e-3, 4.0e-5, 1.8e-6];
    let tolerance_on_tab_err = [0.1e-2, 0.1e-3, 0.1e-5, 0.1e-6];
    let tabulated_mc_errors = [1.7e-2, 2.0e-3, 4.0e-5, 1.8e-6];
    let tolerance_on_tab_mc_err = [0.1e-2, 0.1e-3, 0.1e-5, 0.1e-6];

    let integral = SimpsonIntegral::new(1e-12, 10000).unwrap();
    let scale_factor = 1.9;

    for i in 0..points.len() {
        let n = points[i];
        let x = x_range(-1.7, 1.9, n);
        let y = gaussian_vec(&x);

        // Not-a-knot
        let f = CubicInterpolation::new(
            x.clone(),
            y.clone(),
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        )
        .unwrap();
        let err_fn = |t: Real| {
            let diff = f.value(t).unwrap() - (-t * t).exp();
            diff * diff
        };
        let result = integral.integrate(&err_fn, -1.7, 1.9).unwrap().sqrt() / scale_factor;
        assert!(
            (result - tabulated_errors[i]).abs() <= tolerance_on_tab_err[i],
            "Not-a-knot spline interpolation n={n}: norm={result}, expected={}",
            tabulated_errors[i]
        );

        // MC not-a-knot
        let f = CubicInterpolation::new(
            x,
            y,
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        )
        .unwrap();
        let err_fn = |t: Real| {
            let diff = f.value(t).unwrap() - (-t * t).exp();
            diff * diff
        };
        let result = integral.integrate(&err_fn, -1.7, 1.9).unwrap().sqrt() / scale_factor;
        assert!(
            (result - tabulated_mc_errors[i]).abs() <= tolerance_on_tab_mc_err[i],
            "MC Not-a-knot spline interpolation n={n}: norm={result}, expected={}",
            tabulated_mc_errors[i]
        );
    }
}

#[test]
fn test_spline_on_gaussian_values() {
    let n = 5;
    let x1_bad = -1.7;
    let x2_bad = 1.7;

    let mut start = -1.9;
    for _j in 0..2 {
        let x = x_range(start, start + 3.6, n);
        let y = gaussian_vec(&x);

        // Not-a-knot spline
        let f = CubicInterpolation::new(
            x.clone(),
            y.clone(),
            DerivativeApprox::Spline,
            false,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        )
        .unwrap();
        check_values("Not-a-knot spline", &f, &x, &y);
        check_not_a_knot_condition("Not-a-knot spline", &f);
        let interpolated = f.value(x1_bad).unwrap();
        let interpolated2 = f.value(x2_bad).unwrap();
        assert!(
            !(interpolated > 0.0 && interpolated2 > 0.0),
            "Not-a-knot spline bad performance unverified: f({x1_bad})={interpolated}, f({x2_bad})={interpolated2}"
        );

        // MC not-a-knot spline
        let f = CubicInterpolation::new(
            x.clone(),
            y.clone(),
            DerivativeApprox::Spline,
            true,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        )
        .unwrap();
        check_values("MC not-a-knot spline", &f, &x, &y);
        let interpolated = f.value(x1_bad).unwrap();
        assert!(
            interpolated >= 0.0,
            "MC not-a-knot at {x1_bad}: {interpolated} < 0"
        );
        let interpolated = f.value(x2_bad).unwrap();
        assert!(
            interpolated >= 0.0,
            "MC not-a-knot at {x2_bad}: {interpolated} < 0"
        );

        start += 0.2;
    }
}

#[test]
fn test_spline_on_rpn15a_values() {
    let rpn15a_x = vec![7.99, 8.09, 8.19, 8.7, 9.2, 10.0, 12.0, 15.0, 20.0];
    let rpn15a_y = vec![
        0.0, 2.76429e-5, 4.37498e-5, 0.169183, 0.469428, 0.943740, 0.998636, 0.999919, 0.999994,
    ];
    let x_bad = 11.0;

    // Natural spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    )
    .unwrap();
    check_values("Natural spline", &f, &rpn15a_x, &rpn15a_y);
    check_2nd_derivative_value("Natural spline", &f, rpn15a_x[0], 0.0);
    check_2nd_derivative_value("Natural spline", &f, rpn15a_x[rpn15a_x.len() - 1], 0.0);
    assert!(f.value(x_bad).unwrap() >= 1.0);

    // Clamped spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::FirstDerivative,
        0.0,
        BoundaryCondition::FirstDerivative,
        0.0,
    )
    .unwrap();
    check_values("Clamped spline", &f, &rpn15a_x, &rpn15a_y);
    check_1st_derivative_value("Clamped spline", &f, rpn15a_x[0], 0.0);
    check_1st_derivative_value("Clamped spline", &f, rpn15a_x[rpn15a_x.len() - 1], 0.0);
    assert!(f.value(x_bad).unwrap() >= 1.0);

    // Not-a-knot spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::NotAKnot,
        0.0,
        BoundaryCondition::NotAKnot,
        0.0,
    )
    .unwrap();
    check_values("Not-a-knot spline", &f, &rpn15a_x, &rpn15a_y);
    check_not_a_knot_condition("Not-a-knot spline", &f);
    assert!(f.value(x_bad).unwrap() >= 1.0);

    // MC natural spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    )
    .unwrap();
    check_values("MC natural spline", &f, &rpn15a_x, &rpn15a_y);
    assert!(f.value(x_bad).unwrap() <= 1.0);

    // MC clamped spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::FirstDerivative,
        0.0,
        BoundaryCondition::FirstDerivative,
        0.0,
    )
    .unwrap();
    check_values("MC clamped spline", &f, &rpn15a_x, &rpn15a_y);
    check_1st_derivative_value("MC clamped spline", &f, rpn15a_x[0], 0.0);
    check_1st_derivative_value("MC clamped spline", &f, rpn15a_x[rpn15a_x.len() - 1], 0.0);
    assert!(f.value(x_bad).unwrap() <= 1.0);

    // MC not-a-knot spline
    let f = CubicInterpolation::new(
        rpn15a_x.clone(),
        rpn15a_y.clone(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::NotAKnot,
        0.0,
        BoundaryCondition::NotAKnot,
        0.0,
    )
    .unwrap();
    check_values("MC not-a-knot spline", &f, &rpn15a_x, &rpn15a_y);
    assert!(f.value(x_bad).unwrap() <= 1.0);
}

#[test]
fn test_spline_on_generic_values() {
    let generic_x = vec![0.0, 1.0, 3.0, 4.0];
    let generic_y = vec![0.0, 0.0, 2.0, 2.0];
    let generic_natural_y2 = [0.0, 1.5, -1.5, 0.0];
    let n = generic_x.len();
    let mut x35 = [0.0; 3];

    // Natural spline
    let f = CubicInterpolation::new(
        generic_x.clone(),
        generic_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        generic_natural_y2[0],
        BoundaryCondition::SecondDerivative,
        generic_natural_y2[n - 1],
    )
    .unwrap();
    check_values("Natural spline", &f, &generic_x, &generic_y);
    for i in 0..n {
        let interpolated = f.second_derivative(generic_x[i]).unwrap();
        let error = (interpolated - generic_natural_y2[i]).abs();
        assert!(
            error <= 3e-16,
            "Natural spline second derivative failed at x={}: interpolated={interpolated}, expected={}, error={error:e}",
            generic_x[i],
            generic_natural_y2[i]
        );
    }
    x35[1] = f.value(3.5).unwrap();

    // Clamped spline
    let f = CubicInterpolation::new(
        generic_x.clone(),
        generic_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::FirstDerivative,
        0.0,
        BoundaryCondition::FirstDerivative,
        0.0,
    )
    .unwrap();
    check_values("Clamped spline", &f, &generic_x, &generic_y);
    check_1st_derivative_value("Clamped spline", &f, generic_x[0], 0.0);
    check_1st_derivative_value("Clamped spline", &f, generic_x[n - 1], 0.0);
    x35[0] = f.value(3.5).unwrap();

    // Not-a-knot spline
    let f = CubicInterpolation::new(
        generic_x.clone(),
        generic_y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::NotAKnot,
        0.0,
        BoundaryCondition::NotAKnot,
        0.0,
    )
    .unwrap();
    check_values("Not-a-knot spline", &f, &generic_x, &generic_y);
    check_not_a_knot_condition("Not-a-knot spline", &f);
    x35[2] = f.value(3.5).unwrap();

    assert!(
        x35[0] <= x35[1] && x35[1] <= x35[2],
        "Spline interpolation failure at x=3.5: {x35:?}"
    );
}

#[test]
fn test_symmetric_end_conditions() {
    let n = 9;
    let x = x_range(-1.8, 1.8, n);
    let y = gaussian_vec(&x);

    // Not-a-knot spline
    let f = CubicInterpolation::new(
        x.clone(),
        y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::NotAKnot,
        0.0,
        BoundaryCondition::NotAKnot,
        0.0,
    )
    .unwrap();
    check_values("Not-a-knot spline", &f, &x, &y);
    check_not_a_knot_condition("Not-a-knot spline", &f);
    check_symmetry("Not-a-knot spline", &f, x[0]);

    // MC not-a-knot spline
    let f = CubicInterpolation::new(
        x.clone(),
        y.clone(),
        DerivativeApprox::Spline,
        true,
        BoundaryCondition::NotAKnot,
        0.0,
        BoundaryCondition::NotAKnot,
        0.0,
    )
    .unwrap();
    check_values("MC not-a-knot spline", &f, &x, &y);
    check_symmetry("MC not-a-knot spline", &f, x[0]);
}

#[test]
fn test_derivative_end_conditions() {
    let n = 4;
    let x = x_range(-2.0, 2.0, n);
    let y = parabolic_vec(&x);

    for (name, monotonic, left_cond, left_val, right_cond, right_val) in [
        (
            "Not-a-knot spline",
            false,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        ),
        (
            "Clamped spline",
            false,
            BoundaryCondition::FirstDerivative,
            4.0,
            BoundaryCondition::FirstDerivative,
            -4.0,
        ),
        (
            "SecondDerivative spline",
            false,
            BoundaryCondition::SecondDerivative,
            -2.0,
            BoundaryCondition::SecondDerivative,
            -2.0,
        ),
        (
            "MC Not-a-knot spline",
            true,
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        ),
        (
            "MC Clamped spline",
            true,
            BoundaryCondition::FirstDerivative,
            4.0,
            BoundaryCondition::FirstDerivative,
            -4.0,
        ),
        (
            "MC SecondDerivative spline",
            true,
            BoundaryCondition::SecondDerivative,
            -2.0,
            BoundaryCondition::SecondDerivative,
            -2.0,
        ),
    ] {
        let f = CubicInterpolation::new(
            x.clone(),
            y.clone(),
            DerivativeApprox::Spline,
            monotonic,
            left_cond,
            left_val,
            right_cond,
            right_val,
        )
        .unwrap();
        check_values(name, &f, &x, &y);
        check_1st_derivative_value(name, &f, x[0], 4.0);
        check_1st_derivative_value(name, &f, x[n - 1], -4.0);
        check_2nd_derivative_value(name, &f, x[0], -2.0);
        check_2nd_derivative_value(name, &f, x[n - 1], -2.0);
    }
}

#[test]
fn test_non_restrictive_hyman_filter() {
    let n = 4;
    let x = x_range(-2.0, 2.0, n);
    let y = parabolic_vec(&x);
    let zero = 0.0;
    let expected = 0.0;

    for (name, lc, lv, rc, rv) in [
        (
            "MC not-a-knot spline",
            BoundaryCondition::NotAKnot,
            0.0,
            BoundaryCondition::NotAKnot,
            0.0,
        ),
        (
            "MC clamped spline",
            BoundaryCondition::FirstDerivative,
            4.0,
            BoundaryCondition::FirstDerivative,
            -4.0,
        ),
        (
            "MC SecondDerivative spline",
            BoundaryCondition::SecondDerivative,
            -2.0,
            BoundaryCondition::SecondDerivative,
            -2.0,
        ),
    ] {
        let f = CubicInterpolation::new(
            x.clone(),
            y.clone(),
            DerivativeApprox::Spline,
            true,
            lc,
            lv,
            rc,
            rv,
        )
        .unwrap();
        let interpolated = f.value(zero).unwrap();
        let err = (interpolated - expected).abs();
        assert!(err <= 1e-15, "{name} failed at 0: err={err:e}");
    }
}

#[test]
fn test_multi_spline() {
    let dim = [6, 5, 5, 6, 4];
    let offsets = [1.005, 14.0, 33.005, 35.025, 19.025];
    let r = 0.15;

    let mut grid: SplineGrid = vec![Vec::new(); 5];
    for i in 0..5 {
        let mut temp = offsets[i];
        for _ in 0..dim[i] {
            grid[i].push(temp);
            temp += r;
        }
    }

    let mut y5 = DataTable::new(&dim).unwrap();
    for i in 0..dim[0] {
        for j in 0..dim[1] {
            for k in 0..dim[2] {
                for l in 0..dim[3] {
                    for m in 0..dim[4] {
                        y5[[i, j, k, l, m].as_slice()] =
                            multif(grid[0][i], grid[1][j], grid[2][k], grid[3][l], grid[4][m]);
                    }
                }
            }
        }
    }

    let cs = MultiCubicSpline::new(grid.clone(), y5.clone(), vec![false; 5]).unwrap();

    for i in 1..dim[0] - 1 {
        for j in 1..dim[1] - 1 {
            for k in 1..dim[2] - 1 {
                for l in 1..dim[3] - 1 {
                    for m in 1..dim[4] - 1 {
                        let args = [grid[0][i], grid[1][j], grid[2][k], grid[3][l], grid[4][m]];
                        let interpolated = cs.value(&args).unwrap();
                        let expected = y5[[i, j, k, l, m].as_slice()];
                        let error = (interpolated - expected).abs();
                        assert!(
                            error <= 1e-16,
                            "At {args:?}: interpolated={interpolated}, expected={expected}, err={error:e}"
                        );
                    }
                }
            }
        }
    }

    let mut rsg = SobolRsg::with_seed(5, 42).unwrap();
    let tolerance = 1.7e-4;
    for _ in 0..1023 {
        let next = &rsg.next_sequence().value;
        let s = grid[0][0] + next[0] * (grid[0][dim[0] - 1] - grid[0][0]);
        let t = grid[1][0] + next[1] * (grid[1][dim[1] - 1] - grid[1][0]);
        let u = grid[2][0] + next[2] * (grid[2][dim[2] - 1] - grid[2][0]);
        let v = grid[3][0] + next[3] * (grid[3][dim[3] - 1] - grid[3][0]);
        let w = grid[4][0] + next[4] * (grid[4][dim[4] - 1] - grid[4][0]);
        let interpolated = cs.value(&[s, t, u, v, w]).unwrap();
        let expected = multif(s, t, u, v, w);
        let error = (interpolated - expected).abs();
        assert!(
            error <= tolerance,
            "At ({s},{t},{u},{v},{w}): interpolated={interpolated}, expected={expected}, err={error:e}"
        );
    }
}

#[test]
fn test_as_functor() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = vec![5.0, 4.0, 3.0, 2.0, 1.0];

    let mut f = LinearInterpolation::new(x, y).unwrap().into_interpolation();
    let x2 = [-2.0, -1.0, 0.0, 1.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let tolerance = 1.0e-12;

    // case 1: extrapolation not allowed
    let mut err_seen = false;
    for &xi in &x2 {
        if f.value(xi).is_err() {
            err_seen = true;
            break;
        }
    }
    assert!(
        err_seen,
        "failed to return error when trying to extrapolate"
    );

    // case 2: enable extrapolation
    f.enable_extrapolation();
    for (i, &xi) in x2.iter().enumerate() {
        let calc = f.value(xi).unwrap();
        let expected = 5.0 - xi;
        assert!(
            (calc - expected).abs() <= tolerance,
            "failed at index {i}: expected={expected}, calc={calc}"
        );
    }
}

#[test]
fn test_fritsch_butland() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let ys = [
        vec![1.0, 2.0, 1.0, 1.0, 2.0],
        vec![1.0, 2.0, 1.0, 1.0, 1.0],
        vec![2.0, 1.0, 0.0, 2.0, 3.0],
    ];

    for (i, y) in ys.iter().enumerate() {
        let f = FritschButlandCubic::new(x.clone(), y.clone())
            .unwrap()
            .into_interpolation();
        for j in 0..4 {
            let left_knot = x[j];
            let expected_sign = sign(y[j], y[j + 1]);
            for k in 0..10 {
                let x1 = left_knot + (k as Real) * 0.1;
                let x2 = left_knot + ((k + 1) as Real) * 0.1;
                let y1 = f.value(x1).unwrap();
                let y2 = f.value(x2).unwrap();
                assert!(!y1.is_nan(), "NaN detected in case {i}: f({x1}) = {y1}");
                assert_eq!(
                    sign(y1, y2),
                    expected_sign,
                    "interpolation is not monotonic in case {i}: f({x1})={y1}, f({x2})={y2}"
                );
            }
        }
    }
}

#[test]
fn test_akima_with_few_points() {
    let x3 = vec![0.0, 1.0, 2.0];
    let y3 = vec![1.0, 2.0, 0.5];
    let err = AkimaCubicInterpolation::new(x3, y3).unwrap_err();
    assert!(
        err.to_string()
            .contains("Akima approximation requires at least 4 points"),
        "unexpected error message: {err}"
    );

    let x4 = vec![0.0, 1.0, 2.0, 3.0];
    let y4 = vec![1.0, 2.0, 0.5, 1.5];
    let f = AkimaCubicInterpolation::new(x4.clone(), y4.clone()).unwrap();
    for i in 0..4 {
        ql_check_close(f.value(x4[i]).unwrap(), y4[i], 1.0e-12, "akima knot");
    }
}

#[test]
fn test_backward_flat() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = vec![5.0, 4.0, 3.0, 2.0, 1.0];
    let mut f = BackwardFlatInterpolation::new(x.clone(), y.clone())
        .unwrap()
        .into_interpolation();
    let n = x.len();
    let tolerance = 1.0e-12;

    for i in 0..n {
        let calc = f.value(x[i]).unwrap();
        assert!((y[i] - calc).abs() <= tolerance);
    }
    for i in 0..n - 1 {
        let p = f64::midpoint(x[i], x[i + 1]);
        let calc = f.value(p).unwrap();
        assert!((y[i + 1] - calc).abs() <= tolerance);
    }

    f.enable_extrapolation();
    assert!((y[0] - f.value(x[0] - 0.5).unwrap()).abs() <= tolerance);
    assert!((y[n - 1] - f.value(x[n - 1] + 0.5).unwrap()).abs() <= tolerance);

    assert!((f.primitive(x[0]).unwrap() - 0.0).abs() <= tolerance);
    let mut sum = 0.0;
    for i in 1..n {
        sum += (x[i] - x[i - 1]) * y[i];
        assert!((sum - f.primitive(x[i]).unwrap()).abs() <= tolerance);
    }

    sum = 0.0;
    for i in 0..n - 1 {
        let p = f64::midpoint(x[i], x[i + 1]);
        sum += 0.5 * (x[i + 1] - x[i]) * y[i + 1];
        assert!((sum - f.primitive(p).unwrap()).abs() <= tolerance);
        sum += 0.5 * (x[i + 1] - x[i]) * y[i + 1];
    }
}

#[test]
fn test_forward_flat() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = vec![5.0, 4.0, 3.0, 2.0, 1.0];
    let mut f = ForwardFlatInterpolation::new(x.clone(), y.clone())
        .unwrap()
        .into_interpolation();
    let n = x.len();
    let tolerance = 1.0e-12;

    for i in 0..n {
        assert!((y[i] - f.value(x[i]).unwrap()).abs() <= tolerance);
    }
    for i in 0..n - 1 {
        let p = f64::midpoint(x[i], x[i + 1]);
        assert!((y[i] - f.value(p).unwrap()).abs() <= tolerance);
    }

    f.enable_extrapolation();
    assert!((y[0] - f.value(x[0] - 0.5).unwrap()).abs() <= tolerance);
    assert!((y[n - 1] - f.value(x[n - 1] + 0.5).unwrap()).abs() <= tolerance);

    assert!((f.primitive(x[0]).unwrap() - 0.0).abs() <= tolerance);
    let mut sum = 0.0;
    for i in 1..n {
        sum += (x[i] - x[i - 1]) * y[i - 1];
        assert!((sum - f.primitive(x[i]).unwrap()).abs() <= tolerance);
    }

    sum = 0.0;
    for i in 0..n - 1 {
        let p = f64::midpoint(x[i], x[i + 1]);
        sum += 0.5 * (x[i + 1] - x[i]) * y[i];
        assert!((sum - f.primitive(p).unwrap()).abs() <= tolerance);
        sum += 0.5 * (x[i + 1] - x[i]) * y[i];
    }
}

#[test]
fn test_mixed_linear_cubic_match_derivatives() {
    let n = 6;
    let k = 2;
    let x = x_range(-2.0, 2.0, n);
    let y = parabolic_vec(&x);

    let f = MixedLinearCubicInterpolation::new(
        x.clone(),
        y,
        k,
        MixedBehavior::SplitRanges,
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::FirstDerivative,
        None,
        BoundaryCondition::SecondDerivative,
        Some(0.0),
    )
    .unwrap();

    let tolerance = 1.0e-12;
    let eps = tolerance / 10.0;
    let left_side = f.derivative(x[k] - eps).unwrap();
    let right_side = f.derivative(x[k] + eps).unwrap();
    assert!(
        (left_side - right_side).abs() <= tolerance,
        "derivatives at switch point do not match: left={left_side}, right={right_side}"
    );
}

#[test]
fn test_mixed_linear_cubic_switch_point() {
    let n = 5;
    let x = x_range(-2.0, 2.0, n);
    let y = parabolic_vec(&x);

    let err =
        MixedLinearCubicNaturalSpline::new(x.clone(), y.clone(), n, MixedBehavior::ShareRanges)
            .unwrap_err();
    assert!(
        err.to_string().contains("n is too large"),
        "unexpected error: {err}"
    );

    let f =
        MixedLinearCubicNaturalSpline::new(x.clone(), y.clone(), n - 1, MixedBehavior::ShareRanges)
            .unwrap();
    for i in 0..n {
        let interpolated = f.value(x[i]).unwrap();
        assert!(
            (interpolated - y[i]).abs() <= 1e-12,
            "failed to reproduce knot {i}: expected={}, interpolated={interpolated}",
            y[i]
        );
    }
}

#[test]
fn test_sabr_interpolation() {
    let tolerance = 1.0e-12;
    let strikes = vec![
        0.03, 0.032, 0.034, 0.036, 0.038, 0.04, 0.042, 0.044, 0.046, 0.048, 0.05, 0.052, 0.054,
        0.056, 0.058, 0.06, 0.062, 0.064, 0.066, 0.068, 0.07, 0.072, 0.074, 0.076, 0.078, 0.08,
        0.082, 0.084, 0.086, 0.088, 0.09,
    ];
    let volatilities = vec![
        1.16725837321531,
        1.15226075991385,
        1.13829711098834,
        1.12524190877505,
        1.11299079244474,
        1.10145609357162,
        1.09056348513411,
        1.08024942745106,
        1.07045919457758,
        1.06114533019077,
        1.05226642581503,
        1.04378614411707,
        1.03567243073732,
        1.0278968727451,
        1.02043417226345,
        1.01326171139321,
        1.00635919013311,
        0.999708323124949,
        0.993292584155381,
        0.987096989695393,
        0.98110791455717,
        0.975312934134512,
        0.969700688771689,
        0.964260766651027,
        0.958983602256592,
        0.953860388001395,
        0.948882997029509,
        0.944043915545469,
        0.939336183299237,
        0.934753341079515,
        0.930289384251337,
    ];

    let expiry = 1.0;
    let forward = 0.039;
    let initial_alpha = 0.3;
    let initial_beta = 0.6;
    let initial_nu = 0.02;
    let initial_rho = 0.01;

    for i in 0..strikes.len() {
        let calculated_vol = sabr_volatility(
            strikes[i],
            forward,
            expiry,
            initial_alpha,
            initial_beta,
            initial_nu,
            initial_rho,
            VolatilityType::ShiftedLognormal,
        )
        .unwrap();
        assert!(
            (volatilities[i] - calculated_vol).abs() <= tolerance,
            "SABR vol mismatch at strike {}: expected={}, calc={calculated_vol}",
            strikes[i],
            volatilities[i]
        );
    }

    let alpha_guess = 0.2_f64.sqrt();
    let beta_guess = 0.5;
    let nu_guess = 0.4_f64.sqrt();
    let rho_guess = 0.0;

    let calibration_tolerance = 5.0e-8;
    let methods: Vec<Arc<Mutex<dyn OptimizationMethod>>> = vec![
        Arc::new(Mutex::new(Simplex::new(0.01))),
        Arc::new(Mutex::new(LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false))),
    ];
    let end_criteria = EndCriteria::with_all(100_000, 100, 1e-8, 1e-8, 1e-8).unwrap();

    for method in &methods {
        for vega_weighted in [true, false] {
            for k_a in [true, false] {
                for k_b in [true, false] {
                    for k_n in [true, false] {
                        for k_r in [true, false] {
                            let mut sabr_interp = SabrInterpolation::new(
                                strikes.clone(),
                                volatilities.clone(),
                                expiry,
                                forward,
                                Some(if k_a { initial_alpha } else { alpha_guess }),
                                Some(if k_b { initial_beta } else { beta_guess }),
                                Some(if k_n { initial_nu } else { nu_guess }),
                                Some(if k_r { initial_rho } else { rho_guess }),
                                k_a,
                                k_b,
                                k_n,
                                k_r,
                                vega_weighted,
                                Some(end_criteria),
                                Some(Arc::clone(method)),
                                1e-10,
                                false,
                                50,
                                0.0,
                                VolatilityType::ShiftedLognormal,
                            )
                            .unwrap();
                            sabr_interp.update().unwrap();

                            let cal_a = sabr_interp.alpha();
                            let cal_b = sabr_interp.beta();
                            let cal_n = sabr_interp.nu();
                            let cal_r = sabr_interp.rho();

                            assert!(
                                (initial_alpha - cal_a).abs() <= calibration_tolerance,
                                "alpha failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): exp={initial_alpha}, cal={cal_a}"
                            );
                            assert!(
                                (initial_beta - cal_b).abs() <= calibration_tolerance,
                                "beta failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): exp={initial_beta}, cal={cal_b}"
                            );
                            assert!(
                                (initial_nu - cal_n).abs() <= calibration_tolerance,
                                "nu failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): exp={initial_nu}, cal={cal_n}"
                            );
                            assert!(
                                (initial_rho - cal_r).abs() <= calibration_tolerance,
                                "rho failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): exp={initial_rho}, cal={cal_r}"
                            );
                        }
                    }
                }
            }
        }
    }
}

#[test]
fn test_sabr_guess() {
    struct SabrCase {
        expiry: Time,
        forward: Real,
        alpha: Real,
        beta: Real,
        nu: Real,
        rho: Real,
    }
    let cases = [
        SabrCase {
            expiry: 0.058,
            forward: 2016.0,
            alpha: 0.271,
            beta: 1.0,
            nu: 1.010,
            rho: -0.345,
        },
        SabrCase {
            expiry: 0.153,
            forward: 2016.0,
            alpha: 0.256,
            beta: 1.0,
            nu: 0.933,
            rho: -0.321,
        },
        SabrCase {
            expiry: 0.230,
            forward: 2016.0,
            alpha: 0.256,
            beta: 1.0,
            nu: 0.820,
            rho: -0.346,
        },
        SabrCase {
            expiry: 0.479,
            forward: 2016.0,
            alpha: 0.255,
            beta: 1.0,
            nu: 0.629,
            rho: -0.370,
        },
        SabrCase {
            expiry: 0.729,
            forward: 2016.0,
            alpha: 0.257,
            beta: 1.0,
            nu: 0.528,
            rho: -0.403,
        },
        SabrCase {
            expiry: 1.227,
            forward: 2016.0,
            alpha: 0.260,
            beta: 1.0,
            nu: 0.448,
            rho: -0.429,
        },
        SabrCase {
            expiry: 1.726,
            forward: 2016.0,
            alpha: 0.261,
            beta: 1.0,
            nu: 0.392,
            rho: -0.440,
        },
        SabrCase {
            expiry: 2.244,
            forward: 2016.0,
            alpha: 0.262,
            beta: 1.0,
            nu: 0.355,
            rho: -0.445,
        },
        SabrCase {
            expiry: 2.742,
            forward: 2016.0,
            alpha: 0.262,
            beta: 1.0,
            nu: 0.329,
            rho: -0.445,
        },
        SabrCase {
            expiry: 3.241,
            forward: 2016.0,
            alpha: 0.262,
            beta: 1.0,
            nu: 0.310,
            rho: -0.447,
        },
        SabrCase {
            expiry: 4.239,
            forward: 2016.0,
            alpha: 0.263,
            beta: 1.0,
            nu: 0.284,
            rho: -0.452,
        },
    ];

    for c in &cases {
        for vol_type in [VolatilityType::ShiftedLognormal, VolatilityType::Normal] {
            for shift in [0.0, 0.01, 0.1] {
                let k_m = c.forward * 0.95;
                let k_0 = c.forward;
                let k_p = c.forward * 1.05;
                let vol_m = shifted_sabr_volatility(
                    k_m, c.forward, c.expiry, c.alpha, c.beta, c.nu, c.rho, shift, vol_type,
                )
                .unwrap();
                let vol_0 = shifted_sabr_volatility(
                    k_0, c.forward, c.expiry, c.alpha, c.beta, c.nu, c.rho, shift, vol_type,
                )
                .unwrap();
                let vol_p = shifted_sabr_volatility(
                    k_p, c.forward, c.expiry, c.alpha, c.beta, c.nu, c.rho, shift, vol_type,
                )
                .unwrap();

                let [alpha, beta, nu, rho] = sabr_guess(
                    k_m, vol_m, k_0, vol_0, k_p, vol_p, c.forward, c.expiry, c.beta, shift,
                    vol_type,
                )
                .unwrap();

                assert!(
                    (alpha - c.alpha).abs() <= 0.0001,
                    "alpha={alpha}, expected={}",
                    c.alpha
                );
                assert_eq!(beta, c.beta);
                assert!((nu - c.nu).abs() <= 0.01, "nu={nu}, expected={}", c.nu);
                assert!(
                    (rho - c.rho).abs() <= 0.005,
                    "rho={rho}, expected={}",
                    c.rho
                );
            }
        }
    }
}

#[test]
fn test_kernel_interpolation() {
    let delta_grid = vec![0.10, 0.25, 0.50, 0.75, 0.90];
    let yd = vec![
        vec![11.275, 11.125, 11.250, 11.825, 12.625],
        vec![16.025, 13.450, 11.350, 10.150, 10.075],
        vec![10.300, 9.6375, 9.2000, 9.1125, 9.4000],
    ];
    let lambda_vec = [0.05, 0.50, 0.75, 1.65, 2.55];
    let tolerance = 2.0e-5;

    for &lambda in &lambda_vec {
        let my_kernel = GaussianKernel::new(0.0, lambda).unwrap();
        for curr_y in &yd {
            let f = KernelInterpolation::with_default_epsilon(
                delta_grid.clone(),
                curr_y.clone(),
                my_kernel,
            )
            .unwrap();
            for (d_it, &x) in delta_grid.iter().enumerate() {
                let expected = curr_y[d_it];
                let calc = f.value(x).unwrap();
                assert!(
                    (expected - calc).abs() <= tolerance,
                    "Kernel interpolation failed at x={x}: calc={calc}, expected={expected}"
                );
            }
        }
    }

    let test_delta_grid = [0.121, 0.279, 0.678, 0.790, 0.980];
    let ytd = [
        [11.23847, 11.12003, 11.58932, 11.99168, 13.29650],
        [15.55922, 13.11088, 10.41615, 10.05153, 10.50741],
        [10.17473, 9.557842, 9.09339, 9.149687, 9.779971],
    ];

    let my_kernel = GaussianKernel::new(0.0, 2.05).unwrap();
    for j in 0..ytd.len() {
        let mut f =
            KernelInterpolation::with_default_epsilon(delta_grid.clone(), yd[j].clone(), my_kernel)
                .unwrap();
        f.enable_extrapolation();
        for d_it in 0..test_delta_grid.len() {
            let expected = ytd[j][d_it];
            let calc = f.value(test_delta_grid[d_it]).unwrap();
            assert!(
                (expected - calc).abs() <= tolerance,
                "Kernel interpolation failed at x={}: calc={calc}, expected={expected}",
                test_delta_grid[d_it]
            );
        }
    }
}

#[test]
fn test_kernel_interpolation_2d() {
    let my_kernel = GaussianKernel::new(0.0, 0.18).unwrap();
    let x_vec = vec![0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90, 1.00];
    let y_vec = vec![1.0, 2.0, 3.5];

    let mut m = Matrix::zeros(x_vec.len(), y_vec.len());
    m[(0, 0)] = 0.25;
    m[(1, 0)] = 0.24;
    m[(2, 0)] = 0.23;
    m[(3, 0)] = 0.20;
    m[(4, 0)] = 0.19;
    m[(5, 0)] = 0.20;
    m[(6, 0)] = 0.21;
    m[(7, 0)] = 0.22;
    m[(8, 0)] = 0.26;
    m[(9, 0)] = 0.29;
    m[(0, 1)] = 0.27;
    m[(1, 1)] = 0.26;
    m[(2, 1)] = 0.25;
    m[(3, 1)] = 0.22;
    m[(4, 1)] = 0.21;
    m[(5, 1)] = 0.22;
    m[(6, 1)] = 0.23;
    m[(7, 1)] = 0.24;
    m[(8, 1)] = 0.28;
    m[(9, 1)] = 0.31;
    m[(0, 2)] = 0.21;
    m[(1, 2)] = 0.22;
    m[(2, 2)] = 0.27;
    m[(3, 2)] = 0.29;
    m[(4, 2)] = 0.24;
    m[(5, 2)] = 0.28;
    m[(6, 2)] = 0.25;
    m[(7, 2)] = 0.22;
    m[(8, 2)] = 0.29;
    m[(9, 2)] = 0.30;

    let kernel2d =
        KernelInterpolation2D::new(x_vec.clone(), y_vec.clone(), m.clone(), my_kernel).unwrap();
    let tolerance = 1.0e-10;

    for i in 0..m.rows() {
        for j in 0..m.columns() {
            let calc = kernel2d.value(x_vec[i], y_vec[j]).unwrap();
            let expected = m[(i, j)];
            assert!((expected - calc).abs() <= tolerance);
        }
    }

    let mut x_vec1 = vec![80.0, 90.0, 100.0, 110.0];
    let mut y_vec1 = vec![0.5, 0.7, 1.0, 2.0, 3.5, 4.5, 5.5, 6.5];
    let mut m1 = Matrix::zeros(x_vec1.len(), y_vec1.len());
    m1[(0, 0)] = 10.25;
    m1[(1, 0)] = 12.24;
    m1[(2, 0)] = 14.23;
    m1[(3, 0)] = 17.20;
    m1[(0, 1)] = 12.25;
    m1[(1, 1)] = 15.24;
    m1[(2, 1)] = 16.23;
    m1[(3, 1)] = 16.20;
    m1[(0, 2)] = 12.25;
    m1[(1, 2)] = 13.24;
    m1[(2, 2)] = 13.23;
    m1[(3, 2)] = 17.20;
    m1[(0, 3)] = 13.25;
    m1[(1, 3)] = 15.24;
    m1[(2, 3)] = 12.23;
    m1[(3, 3)] = 19.20;
    m1[(0, 4)] = 14.25;
    m1[(1, 4)] = 16.24;
    m1[(2, 4)] = 13.23;
    m1[(3, 4)] = 12.20;
    m1[(0, 5)] = 15.25;
    m1[(1, 5)] = 17.24;
    m1[(2, 5)] = 14.23;
    m1[(3, 5)] = 12.20;
    m1[(0, 6)] = 16.25;
    m1[(1, 6)] = 13.24;
    m1[(2, 6)] = 15.23;
    m1[(3, 6)] = 10.20;
    m1[(0, 7)] = 14.25;
    m1[(1, 7)] = 14.24;
    m1[(2, 7)] = 16.23;
    m1[(3, 7)] = 19.20;

    let mut kernel2d_ep = KernelInterpolation2D::from_fn(
        x_vec1.clone(),
        y_vec1.clone(),
        m1.clone(),
        epanechnikov_kernel,
    )
    .unwrap();

    for i in 0..m1.rows() {
        for j in 0..m1.columns() {
            let calc = kernel2d_ep.value(x_vec1[i], y_vec1[j]).unwrap();
            assert!((m1[(i, j)] - calc).abs() <= tolerance);
        }
    }

    x_vec1 = vec![60.0, 95.0, 105.0, 135.0];
    y_vec1 = vec![12.5, 13.7, 15.0, 19.0, 26.5, 27.5, 29.2, 36.5];
    kernel2d_ep
        .set_data(x_vec1.clone(), y_vec1.clone(), m1.clone())
        .unwrap();
    kernel2d_ep.update().unwrap();

    for i in 0..m1.rows() {
        for j in 0..m1.columns() {
            let calc = kernel2d_ep.value(x_vec1[i], y_vec1[j]).unwrap();
            assert!((m1[(i, j)] - calc).abs() <= tolerance);
        }
    }
}

#[test]
fn test_bicubic_derivatives() {
    let mut x = vec![0.0; 100];
    let mut y = vec![0.0; 100];
    for i in 0..100 {
        x[i] = (i as Real) / 20.0;
        y[i] = x[i];
    }

    let mut f = Matrix::zeros(100, 100);
    for i in 0..100 {
        for j in 0..100 {
            f[(i, j)] = y[i] / 10.0 * x[j].sin() + y[i].cos();
        }
    }

    let tol = 0.005;
    let spline = BicubicSpline::new(x.clone(), y.clone(), f).unwrap();

    for i in (5..95).step_by(10) {
        for j in (5..95).step_by(10) {
            let f_x = spline.derivative_x(x[j], y[i]).unwrap();
            let f_xx = spline.second_derivative_x(x[j], y[i]).unwrap();
            let f_y = spline.derivative_y(x[j], y[i]).unwrap();
            let f_yy = spline.second_derivative_y(x[j], y[i]).unwrap();
            let f_xy = spline.derivative_xy(x[j], y[i]).unwrap();

            assert!((f_x - y[i] / 10.0 * x[j].cos()).abs() <= tol);
            assert!((f_xx + y[i] / 10.0 * x[j].sin()).abs() <= tol);
            assert!((f_y - (x[j].sin() / 10.0 - y[i].sin())).abs() <= tol);
            assert!((f_yy + y[i].cos()).abs() <= tol);
            assert!((f_xy - x[j].cos() / 10.0).abs() <= tol);
        }
    }
}

#[test]
fn test_bicubic_update() {
    let n = 6;
    let x: Vec<Real> = (0..n).map(|i| (i as Real) * 0.2).collect();
    let y = x.clone();

    let mut f = Matrix::zeros(n, n);
    for i in 0..n {
        for j in 0..n {
            f[(i, j)] = x[j] * (x[j] + y[i]);
        }
    }

    let mut spline = BicubicSpline::new(x.clone(), y.clone(), f).unwrap();
    let old_result = spline.value(x[2] + 0.1, y[4]).unwrap();

    spline.z_data_mut()[(4, 3)] += 1.0;
    spline.update().unwrap();

    let new_result = spline.value(x[2] + 0.1, y[4]).unwrap();
    assert!((old_result - new_result).abs() >= 0.5);
}

#[test]
fn test_unknown_richardson_extrapolation() {
    let step_size = 0.01;
    let test_cases = [
        (1.0, 1.0),
        (1.0, -1.0),
        (2.0, 0.25),
        (2.0, -1.0),
        (3.0, 2.0),
        (3.0, -0.5),
        (4.0, 1.0),
        (4.0, 0.5),
    ];

    for (exp, fac) in test_cases {
        let extrap = RichardsonExtrapolation::new(gf(exp, fac), step_size, None);
        let calculated = extrap.extrapolate_unknown_order(4.0, 2.0).unwrap();
        let diff = (M_PI - calculated).abs();
        let tol = step_size.powf(exp + 1.0);
        assert!(diff <= tol, "exp={exp}, fac={fac}: diff={diff}, tol={tol}");
    }

    let high_order = RichardsonExtrapolation::new(gf(14.0, 1.0), 0.5, None)
        .extrapolate_unknown_order(4.0, 2.0)
        .unwrap();
    assert!((high_order - M_PI).abs() <= 1e-12);

    assert!(
        RichardsonExtrapolation::new(gf(16.0, 1.0), 0.5, None)
            .extrapolate_unknown_order(4.0, 2.0)
            .is_err()
    );

    let lim_cos_value = RichardsonExtrapolation::new(lim_cos, 0.01, None)
        .extrapolate_unknown_order(4.0, 2.0)
        .unwrap();
    assert!((lim_cos_value + 1.0).abs() <= 1e-6);
}

#[test]
fn test_richardson_extrapolation() {
    let step_size = 0.1;
    let order_of_convergence = 1.0;
    let extrap = RichardsonExtrapolation::new(f_richardson, step_size, Some(order_of_convergence));

    let tol = 0.00002;
    let expected = 2.71285;
    let scaling_factor = 2.0;

    let calculated = extrap.extrapolate(scaling_factor).unwrap();
    assert!((expected - calculated).abs() <= tol);

    let calculated = extrap.extrapolate_default().unwrap();
    assert!((expected - calculated).abs() <= tol);

    let expected = 2.721376;
    let scaling_factor2 = 4.0;
    let calculated = extrap
        .extrapolate_unknown_order(scaling_factor2, scaling_factor)
        .unwrap();
    assert!((expected - calculated).abs() <= tol);
}

#[test]
fn test_no_arb_sabr_interpolation() {
    let tolerance = 1.0e-12;
    let strikes = vec![
        0.03, 0.032, 0.034, 0.036, 0.038, 0.04, 0.042, 0.044, 0.046, 0.048, 0.05, 0.052, 0.054,
        0.056, 0.058, 0.06, 0.062, 0.064, 0.066, 0.068, 0.07, 0.072, 0.074, 0.076, 0.078, 0.08,
        0.082, 0.084, 0.086, 0.088, 0.09,
    ];
    let volatilities = vec![
        0.773729077752926,
        0.763916242454194,
        0.754773878663612,
        0.746222305031368,
        0.738193023523582,
        0.730629785825930,
        0.723484825471685,
        0.716716812668892,
        0.710290301049393,
        0.704174528906769,
        0.698342635400901,
        0.692771033345972,
        0.687438902593476,
        0.682327777297265,
        0.677421206991904,
        0.672704476238547,
        0.668164371832768,
        0.663788984329375,
        0.659567547226380,
        0.655490294349232,
        0.651548341349061,
        0.647733583657137,
        0.644038608699086,
        0.640456620061898,
        0.636981371712714,
        0.633607110719560,
        0.630328527192861,
        0.627140710386248,
        0.624039110072250,
        0.621019502453590,
        0.618077959983455,
    ];

    let expiry = 1.0;
    let forward = 0.039;
    let initial_alpha = 0.2;
    let initial_beta = 0.6;
    let initial_nu = 0.02;
    let initial_rho = 0.01;

    let noarb_sabr = NoArbSabrSmileSection::new(
        expiry,
        forward,
        &[initial_alpha, initial_beta, initial_nu, initial_rho],
        0.0,
        VolatilityType::ShiftedLognormal,
    )
    .unwrap();
    for i in 0..strikes.len() {
        let calculated_vol = noarb_sabr.volatility(strikes[i]);
        assert!(
            (volatilities[i] - calculated_vol).abs() <= tolerance,
            "NoArbSabr smile vol mismatch at {}: exp={}, calc={calculated_vol}",
            strikes[i],
            volatilities[i]
        );
    }

    let beta_guess = 0.5;
    let alpha_guess = 0.2 / forward.powf(beta_guess - 1.0);
    let nu_guess = 0.4_f64.sqrt();
    let rho_guess = 0.0;

    let calibration_tolerance = 5.0e-6;
    let lm: Arc<Mutex<dyn OptimizationMethod>> =
        Arc::new(Mutex::new(LevenbergMarquardt::new(1e-8, 1e-8, 1e-8, false)));
    let end_criteria = EndCriteria::with_all(100_000, 100, 1e-8, 1e-8, 1e-8).unwrap();

    for vega_weighted in [true, false] {
        for k_a in [true, false] {
            let k_b = true;
            for k_n in [true, false] {
                for k_r in [true, false] {
                    let mut interp = NoArbSabrInterpolation::new(
                        strikes.clone(),
                        volatilities.clone(),
                        expiry,
                        forward,
                        Some(if k_a { initial_alpha } else { alpha_guess }),
                        Some(if k_b { initial_beta } else { beta_guess }),
                        Some(if k_n { initial_nu } else { nu_guess }),
                        Some(if k_r { initial_rho } else { rho_guess }),
                        k_a,
                        k_b,
                        k_n,
                        k_r,
                        vega_weighted,
                        Some(end_criteria),
                        Some(Arc::clone(&lm)),
                        1e-10,
                        false,
                        50,
                        0.0,
                    )
                    .unwrap();
                    interp.update().unwrap();

                    assert!(
                        (initial_alpha - interp.alpha()).abs() <= calibration_tolerance,
                        "alpha failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): {}",
                        interp.alpha()
                    );
                    assert!(
                        (initial_beta - interp.beta()).abs() <= calibration_tolerance,
                        "beta failed: {}",
                        interp.beta()
                    );
                    assert!(
                        (initial_nu - interp.nu()).abs() <= calibration_tolerance,
                        "nu failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): {}",
                        interp.nu()
                    );
                    assert!(
                        (initial_rho - interp.rho()).abs() <= calibration_tolerance,
                        "rho failed ({k_a},{k_b},{k_n},{k_r},vw={vega_weighted}): {}",
                        interp.rho()
                    );
                }
            }
        }
    }
}

#[test]
fn test_sabr_single_cases() {
    let strikes = vec![0.01, 0.01125, 0.0125, 0.01375, 0.0150];
    let vols = vec![0.1667, 0.2020, 0.2785, 0.3279, 0.3727];
    let tte = 0.3833;
    let forward = 0.011025;

    let mut s0 = SabrInterpolation::new(
        strikes,
        vols,
        tte,
        forward,
        None,
        Some(0.25),
        None,
        None,
        false,
        true,
        false,
        false,
        false,
        None,
        None,
        0.0020,
        false,
        50,
        0.0,
        VolatilityType::ShiftedLognormal,
    )
    .unwrap();
    s0.update().unwrap();

    let max_err = s0.max_error().unwrap();
    let rms_err = s0.rms_error().unwrap();
    assert!(
        max_err <= 0.01 && rms_err <= 0.01,
        "Sabr case #1 failed: max_err={max_err}, rms_err={rms_err}"
    );
}

#[test]
fn test_transformations() {
    let size = 25.0;
    let n = 100_000;
    let fixed = [false; 4];
    let params = [0.0; 4];
    let forward = 0.03;

    let mut h = HaltonRsg::new(4, 42, false, false).unwrap();
    let mut x = Array::new(4);

    let sabr_specs = SabrSpecs;
    let noarb_specs = NoArbSabrSpecs;

    for _ in 0..1_000_000 {
        let s = &h.next_sequence().value;
        for j in 0..4 {
            x[j] = 2.0 * size * s[j] - size;
        }

        // SABR
        let y = sabr_specs.direct(&x, &fixed, &params, forward);
        validate_sabr_parameters(y[0], y[1], y[2], y[3]).unwrap();
        let z = sabr_specs.inverse(&y, &fixed, &params, forward);
        let z = sabr_specs.direct(&z, &fixed, &params, forward);
        assert!(
            close_n(z[0], y[0], n)
                && close_n(z[1], y[1], n)
                && close_n(z[2], y[2], n)
                && close_n(z[3], y[3], n),
            "SabrInterpolation direct(inverse({y:?})) = {z:?}"
        );

        // NoArbSabr
        let y = noarb_specs.direct(&x, &fixed, &params, forward);
        let alpha = y[0];
        let beta = y[1];
        let nu = y[2];
        let rho = y[3];
        assert!((noarb_bounds::BETA_MIN..=noarb_bounds::BETA_MAX).contains(&beta));
        let sigma_i = alpha * forward.powf(beta - 1.0);
        assert!((noarb_bounds::SIGMA_I_MIN..=noarb_bounds::SIGMA_I_MAX).contains(&sigma_i));
        assert!((noarb_bounds::NU_MIN..=noarb_bounds::NU_MAX).contains(&nu));
        assert!((noarb_bounds::RHO_MIN..=noarb_bounds::RHO_MAX).contains(&rho));

        let z = noarb_specs.inverse(&y, &fixed, &params, forward);
        let z = noarb_specs.direct(&z, &fixed, &params, forward);
        assert!(
            close_n(z[0], y[0], n)
                && close_n(z[1], y[1], n)
                && close_n(z[2], y[2], n)
                && close_n(z[3], y[3], n),
            "NoArbSabrInterpolation direct(inverse({y:?})) = {z:?}"
        );
    }
}

#[test]
fn test_floch_kennedy_sabr_is_smooth_around_atm() {
    let f0 = 1.1;
    let alpha = 0.35;
    let nu = 1.1;
    let rho = 0.25;
    let beta = 0.3;
    let strike = f0;
    let t = 2.1;

    let vol = sabr_floch_kennedy_volatility(strike, f0, t, alpha, beta, nu, rho);
    let expected: Real = 0.3963883944;
    let tol = 1e-8;
    assert!((expected - vol).abs() <= tol);

    let mut k = 0.996 * strike;
    let mut v = sabr_floch_kennedy_volatility(k, f0, t, alpha, beta, nu, rho);
    while k < 1.004 * strike {
        let vt = sabr_floch_kennedy_volatility(k, f0, t, alpha, beta, nu, rho);
        let diff = (v - vt).abs();
        assert!(diff <= 1e-5, "SABR spike around ATM at k={k}: diff={diff}");
        v = vt;
        k += 0.0001 * strike;
    }
}

#[test]
fn test_le_floch_kennedy_sabr_example() {
    let f0 = 1.0;
    let alpha = 0.35;
    let nu = 1.0;
    let rho = 0.25;
    let beta = 0.25;
    let strikes = [1.0, 1.5, 0.5];
    let t = 2.0;
    let expected: [Real; 3] = [0.408702473958, 0.428489933046, 0.585701651161];

    for i in 0..strikes.len() {
        let vol = sabr_floch_kennedy_volatility(strikes[i], f0, t, alpha, beta, nu, rho);
        assert!((expected[i] - vol).abs() <= 1e-8);
    }
}

#[test]
fn test_lagrange_interpolation() {
    let x = vec![-1.0, -0.5, -0.25, 0.1, 0.4, 0.75, 0.96];
    let y: Vec<Real> = x.iter().map(|&xi| lagrange_test_fct(xi)).collect();
    let interpl = LagrangeInterpolation::new(x, y).unwrap();

    let references = [
        -0.5000000000000000,
        -0.5392414024347419,
        -0.5591485962711904,
        -0.5629199661387594,
        -0.5534414777017116,
        -0.5333043347921566,
        -0.5048221831582063,
        -0.4700478608272949,
        -0.4307896950846587,
        -0.3886273460669714,
        -0.3449271969711449,
        -0.3008572908782903,
        -0.2574018141928359,
        -0.2153751266968088,
        -0.1754353382192734,
        -0.1380974319209344,
        -0.1037459341938971,
        -0.0726471311765894,
        -0.0449608318838433,
        -0.0207516779521373,
        0.0000000000000000,
        0.0173877793964286,
        0.0315691961126723,
        0.0427562482700356,
        0.0512063534145595,
        0.0572137590808174,
        0.0611014067405497,
        0.0632132491361394,
        0.0639070209989264,
        0.0635474631523613,
        0.0625000000000000,
        0.0611248703983366,
        0.0597717119144768,
        0.0587745984686508,
        0.0584475313615655,
        0.0590803836865967,
        0.0609352981268212,
        0.0642435381368876,
        0.0692027925097279,
        0.0759749333281079,
        0.0846842273010179,
        0.0954160004849021,
        0.1082157563897290,
        0.1230887474699003,
        0.1400000000000001,
        0.1588747923353829,
        0.1795995865576031,
        0.2020234135046815,
        0.2259597111862140,
        0.2511886165833182,
        0.2774597108334206,
        0.3044952177998833,
        0.3319936560264689,
        0.3596339440766487,
        0.3870799592577457,
        0.4139855497299214,
        0.4400000000000001,
        0.4647739498001331,
        0.4879657663513030,
        0.5092483700116673,
        0.5283165133097421,
        0.5448945133624253,
        0.5587444376778583,
        0.5696747433431296,
        0.5775493695968156,
        0.5822972837863635,
        0.5839224807103117,
        0.5825144353453510,
        0.5782590089582251,
        0.5714498086024714,
        0.5625000000000000,
        0.5519545738075141,
        0.5405030652677689,
        0.5289927272456703,
        0.5184421566492137,
        0.5100553742352614,
        0.5052363578001620,
        0.5056040287552059,
        0.5130076920869246,
    ];

    let tol = 50.0 * QL_EPSILON;
    for i in 0..79 {
        let xx = -1.0 + (i as Real) * 0.025;
        let calculated = interpl.value(xx).unwrap();
        assert!(
            !calculated.is_nan() && (references[i] - calculated).abs() <= tol,
            "Lagrange mismatch at i={i}, xx={xx}: calc={calculated}, exp={}",
            references[i]
        );
    }
}

#[test]
fn test_lagrange_interpolation_at_support_point() {
    let n = 5;
    let mut x = vec![0.0; n];
    let mut y = vec![0.0; n];
    for i in 0..n {
        x[i] = (i as Real) / (n as Real);
        y[i] = 1.0 / (1.0 - x[i]);
    }
    let interpl = LagrangeInterpolation::new(x.clone(), y).unwrap();
    let rel_tol = 5e-12;

    for i in 1..n - 1 {
        let mut z = x[i] - 100.0 * QL_EPSILON;
        while z < x[i] + 100.0 * QL_EPSILON {
            let expected = 1.0 / (1.0 - x[i]);
            let calculated = interpl.value(z).unwrap();
            assert!(
                !calculated.is_nan() && (expected - calculated).abs() <= rel_tol,
                "failed near support point x={}: calc={calculated}, exp={expected}",
                x[i]
            );
            z += 2.0 * QL_EPSILON;
        }
    }
}

#[test]
fn test_lagrange_interpolation_derivative() {
    let x = vec![-1.0, -0.3, 0.1, 0.3, 0.9];
    let y = vec![2.0, 3.0, 6.0, 3.0, -1.0];
    let interpl = LagrangeInterpolation::new(x, y).unwrap();

    let eps = QL_EPSILON.sqrt();
    let mut xv = -1.0;
    while xv <= 0.9 {
        let calculated = interpl.derivative_with_extrapolation(xv, true).unwrap();
        let expected = (interpl.value_with_extrapolation(xv + eps, true).unwrap()
            - interpl.value_with_extrapolation(xv - eps, true).unwrap())
            / (2.0 * eps);
        assert!(
            !calculated.is_nan() && (expected - calculated).abs() <= 25.0 * eps,
            "Lagrange deriv mismatch at x={xv}: calc={calculated}, exp={expected}"
        );
        xv += 0.01;
    }
}

#[test]
fn test_lagrange_interpolation_on_chebyshev_points() {
    let n = 50;
    let mut x = vec![0.0; n + 1];
    let mut y = vec![0.0; n + 1];
    for i in 0..=n {
        x[i] = ((2 * i + 1) as Real * M_PI / (2 * n + 2) as Real).cos();
        y[i] = x[i].exp() / x[i].cos();
    }
    let interpl = LagrangeInterpolation::new(x, y).unwrap();
    let tol = 1e-13;
    let tol_deriv = 1e-11;

    let mut xv = -1.0;
    while xv <= 1.0 {
        let calculated = interpl.value_with_extrapolation(xv, true).unwrap();
        let expected = xv.exp() / xv.cos();
        assert!(!calculated.is_nan() && (expected - calculated).abs() <= tol);

        let calc_deriv = interpl.derivative_with_extrapolation(xv, true).unwrap();
        let exp_deriv = xv.exp() * (xv.cos() + xv.sin()) / (xv.cos() * xv.cos());
        assert!(!calc_deriv.is_nan() && (exp_deriv - calc_deriv).abs() <= tol_deriv);

        xv += 0.03;
    }
}

#[test]
fn test_bsplines() {
    let knots = vec![-1.0, 0.5, 0.75, 1.2, 3.0, 4.0, 5.0];
    let p: Natural = 2;
    let bspline = BSpline::new(p, (knots.len() as Natural) - p - 2, knots).unwrap();

    let reference_values: [(Natural, Real, Real); 10] = [
        (0, -0.95, 9.5238095238e-04),
        (0, -0.01, 0.37337142857),
        (0, 0.49, 0.84575238095),
        (0, 1.21, 0.0),
        (1, 1.49, 0.562987654321),
        (1, 1.59, 0.490888888889),
        (2, 1.99, 0.62429409171),
        (3, 1.19, 0.0),
        (3, 1.99, 0.12382936508),
        (3, 3.59, 0.765914285714),
    ];

    let tol = 1e-10;
    for (idx, x, expected) in reference_values {
        let calculated = bspline.value(idx, x).unwrap();
        assert!(
            !calculated.is_nan() && (calculated - expected).abs() <= tol,
            "B-Spline mismatch i={idx}, x={x}: calc={calculated}, exp={expected}"
        );
    }
}

#[test]
fn test_backward_flat_on_single_point() {
    let knots = vec![1.0];
    let values = vec![2.5];
    let impl_interp = BackwardFlat
        .interpolate(knots.clone(), values.clone())
        .unwrap();

    for x in [-1.0, 1.0, 2.0, 3.0] {
        let calculated = impl_interp.value_with_extrapolation(x, true).unwrap();
        assert!(close_enough(calculated, values[0]));

        let expected_prim = values[0] * (x - knots[0]);
        let calc_prim = impl_interp.primitive_with_extrapolation(x, true).unwrap();
        assert!(close_enough(calc_prim, expected_prim));
    }
}

#[test]
fn test_chebyshev_interpolation() {
    let fcts: [(&dyn Fn(Real) -> Real, &str); 3] = [
        (&|x: Real| x.sin(), "sin"),
        (&|x: Real| x.cos(), "cos"),
        (&|x: Real| (-x * x).exp(), "e^(-x*x)"),
    ];
    let tests = [(11_usize, 1e-5), (20_usize, 1e-11)];

    for (order, tol) in tests {
        for (fct, name) in fcts {
            let interp =
                ChebyshevInterpolation::from_fn(order, fct, PointsType::SecondKind).unwrap();
            let mut x = -0.99;
            while x < 1.0 {
                let expected = fct(x);
                let calculated = interp.value(x).unwrap();
                assert!(
                    !calculated.is_nan() && (calculated - expected).abs() <= tol,
                    "Chebyshev {name} order={order} x={x}: calc={calculated}, exp={expected}"
                );
                x += 0.01;
            }
        }
    }
}

#[test]
fn test_chebyshev_interpolation_on_nodes() {
    let tol = 10.0 * QL_EPSILON;
    let test_fct = |x: Real| x.sin();
    let nr_nodes = 7;

    for point_type in [PointsType::FirstKind, PointsType::SecondKind] {
        let nodes = ChebyshevInterpolation::compute_nodes(nr_nodes, point_type).unwrap();
        let y: Array = nodes.iter().map(|&v| test_fct(v)).collect();
        let interp = ChebyshevInterpolation::from_values(&y, point_type).unwrap();

        for &node in &nodes {
            let expected = test_fct(node);
            let calculated = interp.value(node).unwrap();
            assert!(
                (expected - calculated).abs() <= tol,
                "node mismatch: node={node}, calc={calculated}, exp={expected}"
            );

            for i in -50..50 {
                let x = node + (i as Real) * QL_EPSILON;
                let expected = test_fct(x);
                let calculated = interp.value_with_extrapolation(x, true).unwrap();
                assert!(
                    (expected - calculated).abs() <= tol,
                    "around-node mismatch: node={node}, eps={}, calc={calculated}, exp={expected}",
                    x - node
                );
            }
        }
    }
}

#[test]
fn test_chebyshev_interpolation_update_y() {
    let y = Array::from_slice(&[1.0, 4.0, 7.0, 4.0]);
    let mut interp = ChebyshevInterpolation::from_values(&y, PointsType::SecondKind).unwrap();
    let yd = Array::from_slice(&[6.0, 4.0, 5.0, 6.0]);
    interp.update_y(&yd).unwrap();

    let tol = 10.0 * QL_EPSILON;
    for i in 0..y.len() {
        let expected = yd[i];
        let node = interp.nodes()[i];
        let calculated = interp.value_with_extrapolation(node, true).unwrap();
        assert!((calculated - expected).abs() <= tol);
    }
}

#[test]
fn test_laplace_interpolation() {
    let tol = 1e-12;
    let na = Real::NAN;

    // full matrix
    let mut m1 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m1, &[], &[]).unwrap();
    ql_check_close(m1[(0, 0)], 1.0, tol, "m1(0,0)");
    ql_check_close(m1[(0, 2)], 4.0, tol, "m1(0,2)");
    ql_check_close(m1[(2, 0)], 5.0, tol, "m1(2,0)");
    ql_check_close(m1[(2, 1)], 3.0, tol, "m1(2,1)");

    // inner point
    let mut m2 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, na, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m2, &[], &[]).unwrap();
    ql_check_close(m2[(1, 1)], 4.5, tol, "m2(1,1)");
    ql_check_close(m2[(2, 1)], 3.0, tol, "m2(2,1)");

    // boundaries
    let mut m3 = Matrix::from_row_slice(3, 3, &[1.0, na, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m3, &[], &[]).unwrap();
    ql_check_close(m3[(0, 1)], 2.5, tol, "m3(0,1)");

    let mut m4 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, na, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m4, &[], &[]).unwrap();
    ql_check_close(m4[(1, 0)], 3.0, tol, "m4(1,0)");

    let mut m5 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, na, 2.0]);
    laplace_interpolation_default(&mut m5, &[], &[]).unwrap();
    ql_check_close(m5[(2, 1)], 3.5, tol, "m5(2,1)");

    let mut m6 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, na, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m6, &[], &[]).unwrap();
    ql_check_close(m6[(1, 2)], 3.0, tol, "m6(1,2)");

    // corners
    let mut m7 = Matrix::from_row_slice(3, 3, &[na, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m7, &[], &[]).unwrap();
    ql_check_close(m7[(0, 0)], 4.0, tol, "m7(0,0)");

    let mut m8 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, na, 3.0, 2.0]);
    laplace_interpolation_default(&mut m8, &[], &[]).unwrap();
    ql_check_close(m8[(2, 0)], 4.5, tol, "m8(2,0)");

    let mut m9 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, na]);
    laplace_interpolation_default(&mut m9, &[], &[]).unwrap();
    ql_check_close(m9[(2, 2)], 5.0, tol, "m9(2,2)");

    let mut m10 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, na, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m10, &[], &[]).unwrap();
    ql_check_close(m10[(0, 2)], 4.5, tol, "m10(0,2)");

    // one dim (col vector)
    let mut m20 = Matrix::from_row_slice(6, 1, &[na, na, 3.0, 5.0, 7.0, na]);
    laplace_interpolation_default(&mut m20, &[], &[]).unwrap();
    ql_check_close(m20[(0, 0)], 3.0, tol, "m20(0,0)");
    ql_check_close(m20[(1, 0)], 3.0, tol, "m20(1,0)");
    ql_check_close(m20[(5, 0)], 7.0, tol, "m20(5,0)");

    // one dim (row vector)
    let mut m21 = Matrix::from_row_slice(1, 6, &[na, na, 3.0, 5.0, 7.0, na]);
    laplace_interpolation_default(&mut m21, &[], &[]).unwrap();
    ql_check_close(m21[(0, 0)], 3.0, tol, "m21(0,0)");
    ql_check_close(m21[(0, 1)], 3.0, tol, "m21(0,1)");
    ql_check_close(m21[(0, 5)], 7.0, tol, "m21(0,5)");

    // non equidistant grid, inner point
    let mut m30 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, na, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m30, &[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]).unwrap();
    ql_check_close(m30[(1, 1)], 26.0 / 6.0, tol, "m30(1,1)");

    // non equidistant grid, boundaries
    let mut m31 = Matrix::from_row_slice(3, 3, &[1.0, na, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m31, &[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]).unwrap();
    ql_check_close(m31[(0, 1)], 6.0 / 3.0, tol, "m31(0,1)");

    let mut m32 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, na, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m32, &[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]).unwrap();
    ql_check_close(m32[(1, 0)], 7.0 / 3.0, tol, "m32(1,0)");

    let mut m33 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, na, 2.0]);
    laplace_interpolation_default(&mut m33, &[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]).unwrap();
    ql_check_close(m33[(2, 1)], 12.0 / 3.0, tol, "m33(2,1)");

    let mut m34 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, na, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m34, &[1.0, 2.0, 4.0], &[1.0, 2.0, 4.0]).unwrap();
    ql_check_close(m34[(1, 2)], 10.0 / 3.0, tol, "m34(1,2)");

    // non equidistant grid, corners
    let mut m35 = Matrix::from_row_slice(3, 3, &[na, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m35, &[1.0, 2.0, 4.0], &[1.0, 3.0, 7.0]).unwrap();
    ql_check_close(m35[(0, 0)], 10.0 / 3.0, tol, "m35(0,0)");

    let mut m36 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, na, 3.0, 2.0]);
    laplace_interpolation_default(&mut m36, &[1.0, 2.0, 4.0], &[1.0, 3.0, 7.0]).unwrap();
    ql_check_close(m36[(2, 0)], 18.0 / 5.0, tol, "m36(2,0)");

    let mut m37 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, 4.0, 6.0, 6.5, 7.0, 5.0, 3.0, na]);
    laplace_interpolation_default(&mut m37, &[1.0, 2.0, 4.0], &[1.0, 3.0, 7.0]).unwrap();
    ql_check_close(m37[(2, 2)], 13.0 / 3.0, tol, "m37(2,2)");

    let mut m38 = Matrix::from_row_slice(3, 3, &[1.0, 2.0, na, 6.0, 6.5, 7.0, 5.0, 3.0, 2.0]);
    laplace_interpolation_default(&mut m38, &[1.0, 2.0, 4.0], &[1.0, 2.0, 3.0]).unwrap();
    ql_check_close(m38[(0, 2)], 16.0 / 3.0, tol, "m38(0,2)");

    // single point with given value
    let mut m50 = Matrix::from_row_slice(1, 1, &[1.0]);
    laplace_interpolation_default(&mut m50, &[], &[]).unwrap();
    ql_check_close(m50[(0, 0)], 1.0, tol, "m50(0,0)");

    // single point with missing value
    let mut m51 = Matrix::from_row_slice(1, 1, &[na]);
    laplace_interpolation_default(&mut m51, &[], &[]).unwrap();
    ql_check_close(m51[(0, 0)], 0.0, tol, "m51(0,0)");

    // no point
    let l0 = LaplaceInterpolation::with_defaults(|_: &[Size]| None, Vec::new()).unwrap();
    ql_check_close(l0.value(&[]).unwrap(), 0.0, tol, "l0([])");

    // field issue test case
    let tx = [
        0.0849315, 0.257534, 0.509589, 1.00548, 2.00274, 3.00274, 4.00274, 5.00548, 7.00822,
        10.0082, 15.011, 20.0137, 30.0219, 70.0493,
    ];
    let ty = [
        0.25, 1.0, 2.0, 3.0, 4.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 100.0,
    ];
    let mut m52 = Matrix::from_row_slice(
        12,
        14,
        &[
            na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na, na, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, na, na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0,
            1.0, 1.0, na, na, na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na,
            na, na, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na, na, na, na, 1.0, 1.0,
            1.0, 1.0, 1.0, 1.0, 1.0, na, na, na, na, na, na, na, na, na, na, na, na, na, na, na,
            na,
        ],
    );
    laplace_interpolation(&mut m52, &tx, &ty, 1e-6, 100).unwrap();
    for i in 0..m52.rows() {
        for j in 0..m52.columns() {
            ql_check_close(m52[(i, j)], 1.0, 0.1, "m52");
        }
    }
}

#[test]
fn test_flat_extrapolation() {
    let x = vec![0.0, 1.0, 2.0, 3.0, 4.0];
    let y = vec![5.0, 3.0, 4.0, 2.0, 1.0];
    let n = x.len();

    let mut cubic = CubicInterpolation::new(
        x.clone(),
        y.clone(),
        DerivativeApprox::Spline,
        false,
        BoundaryCondition::SecondDerivative,
        0.0,
        BoundaryCondition::SecondDerivative,
        0.0,
    )
    .unwrap();
    cubic.enable_extrapolation();
    let cubic_ref = cubic.clone();

    let mut f = FlatExtrapolator::new(cubic.into_interpolation()).unwrap();
    let tolerance = 1.0e-12;

    assert!(f.value(-1.0).is_err());

    f.enable_extrapolation();

    for i in 0..n {
        assert!((f.value(x[i]).unwrap() - y[i]).abs() <= tolerance);
    }
    for i in 0..n - 1 {
        let mid = f64::midpoint(x[i], x[i + 1]);
        assert!((f.value(mid).unwrap() - cubic_ref.value(mid).unwrap()).abs() <= tolerance);
    }
    for p in [-2.0, -1.0, -0.01] {
        assert!((f.value(p).unwrap() - y[0]).abs() <= tolerance);
    }
    for p in [4.01, 5.0, 10.0] {
        assert!((f.value(p).unwrap() - y[n - 1]).abs() <= tolerance);
    }

    assert!(f.derivative(-1.0).unwrap().abs() <= tolerance);
    assert!(f.derivative(5.0).unwrap().abs() <= tolerance);
    assert!(f.second_derivative(-1.0).unwrap().abs() <= tolerance);
    assert!(f.second_derivative(5.0).unwrap().abs() <= tolerance);

    for p in [0.5, 1.5, 2.5, 3.5] {
        assert!((f.derivative(p).unwrap() - cubic_ref.derivative(p).unwrap()).abs() <= tolerance);
        assert!(
            (f.second_derivative(p).unwrap() - cubic_ref.second_derivative(p).unwrap()).abs()
                <= tolerance
        );
    }

    let expected_below =
        cubic_ref.primitive_with_extrapolation(x[0], true).unwrap() + y[0] * (-1.0 - x[0]);
    assert!((f.primitive(-1.0).unwrap() - expected_below).abs() <= tolerance);

    let expected_above = cubic_ref
        .primitive_with_extrapolation(x[n - 1], true)
        .unwrap()
        + y[n - 1] * (5.0 - x[n - 1]);
    assert!((f.primitive(5.0).unwrap() - expected_above).abs() <= tolerance);

    for p in [0.5, 1.5, 2.5, 3.5] {
        assert!((f.primitive(p).unwrap() - cubic_ref.primitive(p).unwrap()).abs() <= tolerance);
    }

    let xs = f.x_values();
    let ys = f.y_values();
    assert_eq!(xs.len(), n);
    assert_eq!(ys.len(), n);
    for i in 0..n {
        assert!((xs[i] - x[i]).abs() <= tolerance);
        assert!((ys[i] - y[i]).abs() <= tolerance);
    }

    assert!(f.is_in_range(2.0));
    assert!(!f.is_in_range(-1.0));

    f.update().unwrap();
    assert!((f.value(2.0).unwrap() - cubic_ref.value(2.0).unwrap()).abs() <= tolerance);
}

#[test]
fn public_types_are_send_sync() {
    fn assert_send_sync<T: Send + Sync + ?Sized>() {}

    assert_send_sync::<Interpolation>();
    assert_send_sync::<Linear>();
    assert_send_sync::<LinearInterpolation>();
    assert_send_sync::<BackwardFlat>();
    assert_send_sync::<BackwardFlatInterpolation>();
    assert_send_sync::<ForwardFlat>();
    assert_send_sync::<ForwardFlatInterpolation>();
    assert_send_sync::<FlatExtrapolator>();
    assert_send_sync::<Cubic>();
    assert_send_sync::<CubicInterpolation>();
    assert_send_sync::<CubicNaturalSpline>();
    assert_send_sync::<MonotonicCubicNaturalSpline>();
    assert_send_sync::<AkimaCubicInterpolation>();
    assert_send_sync::<KrugerCubic>();
    assert_send_sync::<HarmonicCubic>();
    assert_send_sync::<FritschButlandCubic>();
    assert_send_sync::<Parabolic>();
    assert_send_sync::<MixedLinearCubic>();
    assert_send_sync::<MixedLinearCubicInterpolation>();
    assert_send_sync::<LogLinear>();
    assert_send_sync::<LogLinearInterpolation>();
    assert_send_sync::<LogCubic>();
    assert_send_sync::<LogCubicInterpolation>();
    assert_send_sync::<LogCubicNaturalSpline>();
    assert_send_sync::<LogMixedLinearCubic>();
    assert_send_sync::<LogMixedLinearCubicInterpolation>();
    assert_send_sync::<ConvexMonotone>();
    assert_send_sync::<ConvexMonotoneInterpolation>();
    assert_send_sync::<LagrangeInterpolation>();
    assert_send_sync::<ChebyshevInterpolation>();
    assert_send_sync::<KernelInterpolation>();
    assert_send_sync::<Interpolation2D>();
    assert_send_sync::<Bilinear>();
    assert_send_sync::<BilinearInterpolation>();
    assert_send_sync::<BackwardflatLinear>();
    assert_send_sync::<BackwardflatLinearInterpolation>();
    assert_send_sync::<Bicubic>();
    assert_send_sync::<BicubicSpline>();
    assert_send_sync::<KernelInterpolation2D>();
    assert_send_sync::<FlatExtrapolator2D>();
    assert_send_sync::<DataTable>();
    assert_send_sync::<MultiCubicSpline>();
    assert_send_sync::<LaplaceInterpolation>();
    assert_send_sync::<Abcd>();
    assert_send_sync::<AbcdFunction>();
    assert_send_sync::<AbcdInterpolation>();
    assert_send_sync::<Sabr>();
    assert_send_sync::<SabrInterpolation>();
    assert_send_sync::<NoArbSabr>();
    assert_send_sync::<NoArbSabrModel>();
    assert_send_sync::<NoArbSabrSmileSection>();
    assert_send_sync::<NoArbSabrInterpolation>();
    assert_send_sync::<Zabr<ZabrShortMaturityLognormal>>();
    assert_send_sync::<ZabrSmileSection<ZabrShortMaturityLognormal>>();
    assert_send_sync::<ZabrInterpolation<ZabrShortMaturityLognormal>>();
    assert_send_sync::<dyn Interpolation1D>();
    assert_send_sync::<dyn Interpolation2DTrait>();
    assert_send_sync::<dyn Interpolator>();
}
