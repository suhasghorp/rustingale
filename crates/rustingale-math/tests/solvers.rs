//! Port of QuantLib's `test-suite/solvers.cpp` plus edge-case and API verification tests.

use rustingale_core::{QL_EPSILON, QlError, Real, Result};
use rustingale_math::solvers1d::{
    Bisection, Brent, DerivFunction1D, DerivSolver1D, FalsePosition, FiniteDifferenceNewtonSafe,
    Halley, Newton, NewtonSafe, Ridder, Secant, SecondDerivFunction1D, Solver1D,
};

// ---------------------------------------------------------------------------
// Test functions matching test-suite/solvers.cpp (F1, F2, F3, Probe)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
struct F1;

impl DerivFunction1D for F1 {
    fn value(&mut self, x: Real) -> Real {
        x * x - 1.0
    }
    fn derivative(&mut self, x: Real) -> Real {
        2.0 * x
    }
}

impl SecondDerivFunction1D for F1 {
    fn second_derivative(&mut self, _x: Real) -> Real {
        2.0
    }
}

#[derive(Clone, Copy)]
struct F2;

impl DerivFunction1D for F2 {
    fn value(&mut self, x: Real) -> Real {
        1.0 - x * x
    }
    fn derivative(&mut self, x: Real) -> Real {
        -2.0 * x
    }
}

impl SecondDerivFunction1D for F2 {
    fn second_derivative(&mut self, _x: Real) -> Real {
        -2.0
    }
}

#[derive(Clone, Copy)]
struct F3;

impl DerivFunction1D for F3 {
    fn value(&mut self, x: Real) -> Real {
        (x - 1.0).atan()
    }
    fn derivative(&mut self, x: Real) -> Real {
        1.0 / (1.0 + (x - 1.0) * (x - 1.0))
    }
}

impl SecondDerivFunction1D for F3 {
    fn second_derivative(&mut self, x: Real) -> Real {
        let u = x - 1.0;
        -2.0 * u / ((1.0 + u * u) * (1.0 + u * u))
    }
}

struct Probe<'a> {
    result: &'a mut Real,
    previous: Real,
    offset: Real,
}

impl<'a> Probe<'a> {
    fn new(result: &'a mut Real, offset: Real) -> Self {
        let previous = *result;
        Self {
            result,
            previous,
            offset,
        }
    }
}

impl DerivFunction1D for Probe<'_> {
    fn value(&mut self, x: Real) -> Real {
        *self.result = x;
        self.previous + self.offset - x * x
    }
    fn derivative(&mut self, x: Real) -> Real {
        2.0 * x
    }
}

impl SecondDerivFunction1D for Probe<'_> {
    fn second_derivative(&mut self, _x: Real) -> Real {
        2.0
    }
}

// ---------------------------------------------------------------------------
// Unified harness adapter so one test suite runs across all 9 solver types
// ---------------------------------------------------------------------------

trait TestSolverAdapter {
    fn solve_step<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real>;

    fn solve_bracket<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real>;
}

macro_rules! impl_deriv_free_adapter {
    ($($solver:ty),* $(,)?) => {
        $(
            impl TestSolverAdapter for $solver {
                fn solve_step<F: SecondDerivFunction1D>(
                    &self,
                    mut f: F,
                    accuracy: Real,
                    guess: Real,
                    step: Real,
                ) -> Result<Real> {
                    self.solve_with_step(|x| f.value(x), accuracy, guess, step)
                }

                fn solve_bracket<F: SecondDerivFunction1D>(
                    &self,
                    mut f: F,
                    accuracy: Real,
                    guess: Real,
                    x_min: Real,
                    x_max: Real,
                ) -> Result<Real> {
                    self.solve_with_bracket(|x| f.value(x), accuracy, guess, x_min, x_max)
                }
            }
        )*
    };
}

impl_deriv_free_adapter!(
    Bisection,
    Brent,
    FalsePosition,
    FiniteDifferenceNewtonSafe,
    Ridder,
    Secant,
);

impl TestSolverAdapter for Newton {
    fn solve_step<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real> {
        self.solve_with_step(f, accuracy, guess, step)
    }

    fn solve_bracket<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real> {
        self.solve_with_bracket(f, accuracy, guess, x_min, x_max)
    }
}

impl TestSolverAdapter for NewtonSafe {
    fn solve_step<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real> {
        self.solve_with_step(f, accuracy, guess, step)
    }

    fn solve_bracket<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real> {
        self.solve_with_bracket(f, accuracy, guess, x_min, x_max)
    }
}

impl TestSolverAdapter for Halley {
    fn solve_step<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        step: Real,
    ) -> Result<Real> {
        self.solve_with_step(f, accuracy, guess, step)
    }

    fn solve_bracket<F: SecondDerivFunction1D>(
        &self,
        f: F,
        accuracy: Real,
        guess: Real,
        x_min: Real,
        x_max: Real,
    ) -> Result<Real> {
        self.solve_with_bracket(f, accuracy, guess, x_min, x_max)
    }
}

fn test_not_bracketed<S, F>(solver: &S, name: &str, f: F, guess: Real)
where
    S: TestSolverAdapter,
    F: SecondDerivFunction1D + Copy,
{
    let accuracies = [1.0e-4, 1.0e-6, 1.0e-8];
    let expected = 1.0;
    for &acc in &accuracies {
        let root = solver
            .solve_step(f, acc, guess, 0.1)
            .unwrap_or_else(|e| panic!("{name} solver (not bracketed) failed: {e}"));
        assert!(
            (root - expected).abs() <= acc,
            "{name} solver (not bracketed):\n    expected:   {expected}\n    calculated: {root}\n    accuracy:   {acc}"
        );
    }
}

fn test_bracketed<S, F>(solver: &S, name: &str, f: F, guess: Real)
where
    S: TestSolverAdapter,
    F: SecondDerivFunction1D + Copy,
{
    let accuracies = [1.0e-4, 1.0e-6, 1.0e-8];
    let expected = 1.0;
    for &acc in &accuracies {
        let root = solver
            .solve_bracket(f, acc, guess, 0.0, 2.0)
            .unwrap_or_else(|e| panic!("{name} solver (bracketed) failed: {e}"));
        assert!(
            (root - expected).abs() <= acc,
            "{name} solver (bracketed):\n    expected:   {expected}\n    calculated: {root}\n    accuracy:   {acc}"
        );
    }
}

fn test_last_call_with_root<S: TestSolverAdapter>(
    solver: &S,
    name: &str,
    bracketed: bool,
    accuracy: Real,
) {
    let mins = [3.0, 2.25, 1.5, 1.0];
    let maxs = [7.0, 5.75, 4.5, 3.0];
    let steps = [0.2, 0.2, 0.1, 0.1];
    let offsets = [25.0, 11.0, 5.0, 1.0];
    let guesses = [4.5, 4.5, 2.5, 2.5];

    let mut argument = 0.0;

    for i in 0..4 {
        let result = if bracketed {
            solver.solve_bracket(
                Probe::new(&mut argument, offsets[i]),
                accuracy,
                guesses[i],
                mins[i],
                maxs[i],
            )
        } else {
            solver.solve_step(
                Probe::new(&mut argument, offsets[i]),
                accuracy,
                guesses[i],
                steps[i],
            )
        }
        .unwrap_or_else(|e| panic!("{name} solver (last_call_with_root idx {i}) failed: {e}"));

        let error = (result - argument).abs();
        assert!(
            error <= 2.0 * QL_EPSILON,
            "{name} solver ({}bracketed):\n    index:      {i}\n    expected:   {result}\n    calculated: {argument}\n    error:      {error}",
            if bracketed { "" } else { "not " }
        );
    }
}

fn test_solver<S: TestSolverAdapter>(solver: &S, name: &str, accuracy: Option<Real>) {
    // Guess on the left side of the root, increasing function.
    test_not_bracketed(solver, name, F1, 0.5);
    test_bracketed(solver, name, F1, 0.5);
    // Guess on the right side of the root, increasing function.
    test_not_bracketed(solver, name, F1, 1.5);
    test_bracketed(solver, name, F1, 1.5);
    // Guess on the left side of the root, decreasing function.
    test_not_bracketed(solver, name, F2, 0.5);
    test_bracketed(solver, name, F2, 0.5);
    // Guess on the right side of the root, decreasing function.
    test_not_bracketed(solver, name, F2, 1.5);
    test_bracketed(solver, name, F2, 1.5);
    // Situation where bisection is used in the finite-difference Newton solver
    // as the first step and where the initial guess is equal to the next estimate
    // (which causes an infinite derivative if not handled with special care).
    test_not_bracketed(solver, name, F3, 1.00001);
    // Check that the last function call is made with the root value.
    if let Some(acc) = accuracy {
        test_last_call_with_root(solver, name, false, acc);
        test_last_call_with_root(solver, name, true, acc);
    }
}

// ---------------------------------------------------------------------------
// QuantLib test-suite/solvers.cpp test cases (100% port)
// ---------------------------------------------------------------------------

#[test]
fn test_brent() {
    test_solver(&Brent::new(), "Brent", Some(1.0e-6));
}

#[test]
fn test_bisection() {
    test_solver(&Bisection::new(), "Bisection", Some(1.0e-6));
}

#[test]
fn test_false_position() {
    test_solver(&FalsePosition::new(), "FalsePosition", Some(1.0e-6));
}

#[test]
fn test_newton() {
    test_solver(&Newton::new(), "Newton", Some(1.0e-12));
}

#[test]
fn test_newton_safe() {
    test_solver(&NewtonSafe::new(), "NewtonSafe", Some(1.0e-9));
}

#[test]
fn test_finite_difference_newton_safe() {
    test_solver(
        &FiniteDifferenceNewtonSafe::new(),
        "FiniteDifferenceNewtonSafe",
        None,
    );
}

#[test]
fn test_ridder() {
    test_solver(&Ridder::new(), "Ridder", Some(1.0e-6));
}

#[test]
fn test_secant() {
    test_solver(&Secant::new(), "Secant", Some(1.0e-6));
}

#[test]
fn test_halley() {
    test_solver(&Halley::new(), "Halley", Some(1.0e-6));
}

// ---------------------------------------------------------------------------
// Additional unit tests for bounds, errors, closure APIs, and Send + Sync
// ---------------------------------------------------------------------------

#[test]
fn test_bounds_enforcement_and_validation() {
    // Domain-restricted function sqrt(x) - 2 = 0 (only defined for x >= 0).
    let mut solver = Brent::new();
    solver.set_lower_bound(0.0);
    solver.set_upper_bound(10.0);
    assert_eq!(solver.lower_bound(), Some(0.0));
    assert_eq!(solver.upper_bound(), Some(10.0));

    let root = solver
        .solve_with_step(
            |x| {
                assert!((0.0..=10.0).contains(&x), "x={x} violated bounds");
                x.sqrt() - 2.0
            },
            1.0e-10,
            1.0,
            2.0,
        )
        .unwrap();
    assert!((root - 4.0).abs() <= 1.0e-10);

    // Bracket violating lower bound is rejected.
    let err = solver.solve_with_bracket(|x| x - 1.0, 1.0e-8, 0.5, -1.0, 2.0);
    assert!(matches!(err, Err(QlError::InvalidArgument(_))));

    // Bracket violating upper bound is rejected.
    let err = solver.solve_with_bracket(|x| x - 1.0, 1.0e-8, 5.0, 0.0, 12.0);
    assert!(matches!(err, Err(QlError::InvalidArgument(_))));
}

#[test]
fn test_error_conditions() {
    let solver = Brent::new();

    // Non-positive accuracy.
    assert!(matches!(
        solver.solve_with_step(|x| x - 1.0, 0.0, 0.5, 0.1),
        Err(QlError::InvalidArgument(_))
    ));
    assert!(matches!(
        solver.solve_with_bracket(|x| x - 1.0, -1.0e-6, 0.5, 0.0, 2.0),
        Err(QlError::InvalidArgument(_))
    ));

    // Invalid bracket ordering.
    assert!(matches!(
        solver.solve_with_bracket(|x| x - 1.0, 1.0e-6, 1.0, 2.0, 0.0),
        Err(QlError::InvalidArgument(_))
    ));

    // Root not bracketed.
    assert!(matches!(
        solver.solve_with_bracket(|x| x * x + 1.0, 1.0e-6, 0.5, 0.0, 2.0),
        Err(QlError::InvalidArgument(_))
    ));

    // Guess outside bracket.
    assert!(matches!(
        solver.solve_with_bracket(|x| x - 1.0, 1.0e-6, 2.5, 0.0, 2.0),
        Err(QlError::InvalidArgument(_))
    ));
    assert!(matches!(
        solver.solve_with_bracket(|x| x - 1.0, 1.0e-6, -0.5, 0.0, 2.0),
        Err(QlError::InvalidArgument(_))
    ));

    // Unable to bracket root within max_evaluations.
    let mut limited = Brent::new();
    limited.set_max_evaluations(5);
    assert_eq!(limited.max_evaluations(), 5);
    assert!(matches!(
        limited.solve_with_step(|x| x * x + 1.0, 1.0e-6, 0.5, 0.1),
        Err(QlError::NotConverged(_))
    ));

    // Exceeding max_evaluations during solveImpl.
    let tiny = Bisection::new().with_max_evaluations(3);
    assert!(matches!(
        tiny.solve_with_bracket(|x| x * x - 2.0, 1.0e-12, 1.0, 0.0, 2.0),
        Err(QlError::NotConverged(_))
    ));
}

#[test]
fn test_exact_root_at_guess_and_endpoints() {
    let solver = Brent::new();
    // Exact root at initial guess.
    let r = solver
        .solve_with_step(|x| x - 3.0, 1.0e-8, 3.0, 0.5)
        .unwrap();
    assert!((r - 3.0).abs() <= QL_EPSILON);

    // Exact root at x_min.
    let r = solver
        .solve_with_bracket(|x| x - 1.0, 1.0e-8, 1.5, 1.0, 3.0)
        .unwrap();
    assert!((r - 1.0).abs() <= QL_EPSILON);

    // Exact root at x_max.
    let r = solver
        .solve_with_bracket(|x| x - 3.0, 1.0e-8, 1.5, 1.0, 3.0)
        .unwrap();
    assert!((r - 3.0).abs() <= QL_EPSILON);
}

#[test]
fn test_closure_and_trait_ergonomics() {
    // Generic over Solver1D trait.
    fn solve_sqrt2<S: Solver1D>(solver: &S) -> Real {
        solver
            .solve_with_step(|x| x * x - 2.0, 1.0e-12, 1.0, 0.5)
            .unwrap()
    }

    // Generic over DerivSolver1D trait with tuple of closures.
    fn solve_sqrt2_deriv<S: DerivSolver1D>(solver: &S) -> Real {
        solver
            .solve_with_step(
                (|x: Real| x * x - 2.0, |x: Real| 2.0 * x),
                1.0e-12,
                1.0,
                0.5,
            )
            .unwrap()
    }

    let expected = 2.0_f64.sqrt();
    assert!((solve_sqrt2(&Brent::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2(&Bisection::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2(&Ridder::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2(&Secant::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2(&FalsePosition::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2(&FiniteDifferenceNewtonSafe::new()) - expected).abs() < 1.0e-11);

    assert!((solve_sqrt2_deriv(&Newton::new()) - expected).abs() < 1.0e-11);
    assert!((solve_sqrt2_deriv(&NewtonSafe::new()) - expected).abs() < 1.0e-11);

    // Direct closure convenience methods with full type inference.
    let r_n = Newton::new()
        .solve_fn_with_step(|x| x * x - 2.0, |x| 2.0 * x, 1.0e-12, 1.0, 0.5)
        .unwrap();
    assert!((r_n - expected).abs() < 1.0e-11);

    let r_ns = NewtonSafe::new()
        .solve_fn_with_bracket(|x| x * x - 2.0, |x| 2.0 * x, 1.0e-12, 1.0, 0.0, 2.0)
        .unwrap();
    assert!((r_ns - expected).abs() < 1.0e-11);

    let r_h = Halley::new()
        .solve_fn_with_step(|x| x * x - 2.0, |x| 2.0 * x, |_| 2.0, 1.0e-12, 1.0, 0.5)
        .unwrap();
    assert!((r_h - expected).abs() < 1.0e-11);

    let r_hb = Halley::new()
        .solve_fn_with_bracket(
            |x| x * x - 2.0,
            |x| 2.0 * x,
            |_| 2.0,
            1.0e-12,
            1.0,
            0.0,
            2.0,
        )
        .unwrap();
    assert!((r_hb - expected).abs() < 1.0e-11);
}

#[test]
fn test_solvers_are_send_and_sync() {
    fn assert_send_sync<T: Send + Sync>() {}
    assert_send_sync::<Bisection>();
    assert_send_sync::<Brent>();
    assert_send_sync::<FalsePosition>();
    assert_send_sync::<FiniteDifferenceNewtonSafe>();
    assert_send_sync::<Halley>();
    assert_send_sync::<Newton>();
    assert_send_sync::<NewtonSafe>();
    assert_send_sync::<Ridder>();
    assert_send_sync::<Secant>();
}
