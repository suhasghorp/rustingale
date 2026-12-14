//! Integration tests porting `reference/QuantLib/test-suite/optimizers.cpp`.

use rustingale_core::constants::M_TWOPI;
use rustingale_core::{QL_EPSILON, Real, Result, Size, ql_require};
use rustingale_math::optimization::{
    BFGS, BoundaryConstraint, Cmaes, CmaesConfiguration, ConjugateGradient, Constraint,
    CostFunction, CrossoverType, DifferentialEvolution, DifferentialEvolutionConfiguration,
    EndCriteria, EndCriteriaType, GoldsteinLineSearch, HybridSimulatedAnnealing, LBFGSB,
    LevenbergMarquardt, LocalOptimizeScheme, NoConstraint, NonhomogeneousBoundaryConstraint,
    OptimizationMethod, Probability, ReannealingTrivial, ResetScheme, Sampler, Simplex,
    SteepestDescent, Strategy, Temperature,
};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_math::{Array, Matrix, dot_product, transpose};
use std::sync::Mutex;

struct OneDimensionalPolynomialDegreeN {
    coefficients: Array,
    polynomial_degree: Size,
}

impl OneDimensionalPolynomialDegreeN {
    fn new(coefficients: Array) -> Self {
        let polynomial_degree = coefficients.len() - 1;
        Self {
            coefficients,
            polynomial_degree,
        }
    }
}

impl CostFunction for OneDimensionalPolynomialDegreeN {
    fn value(&self, x: &Array) -> Result<Real> {
        ql_require!(x.len() == 1, "independent variable must be 1 dimensional");
        let mut y = 0.0;
        for i in 0..=self.polynomial_degree {
            y += self.coefficients[i] * x[0].powi(i as i32);
        }
        Ok(y)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        ql_require!(x.len() == 1, "independent variable must be 1 dimensional");
        Ok(Array::from_elem(1, self.value(x)?))
    }
}

struct StationarySampler;
impl Sampler for StationarySampler {
    fn sample(
        &mut self,
        new_point: &mut Array,
        current_point: &Array,
        _temp: &Array,
    ) -> Result<()> {
        *new_point = current_point.clone();
        Ok(())
    }
}

struct ImprovingSampler;
impl Sampler for ImprovingSampler {
    fn sample(
        &mut self,
        new_point: &mut Array,
        current_point: &Array,
        _temp: &Array,
    ) -> Result<()> {
        *new_point = current_point / 2.0;
        Ok(())
    }
}

struct RejectAllMoves;
impl Probability for RejectAllMoves {
    fn accept(&mut self, _current_value: Real, _new_value: Real, _temp: &Array) -> bool {
        false
    }
}

struct AcceptAllMoves;
impl Probability for AcceptAllMoves {
    fn accept(&mut self, _current_value: Real, _new_value: Real, _temp: &Array) -> bool {
        true
    }
}

struct StagedCooling;
impl Temperature for StagedCooling {
    fn update(&mut self, new_temp: &mut Array, _curr_temp: &Array, steps: &Array) -> Result<()> {
        for v in new_temp.iter_mut() {
            *v = 0.0;
        }
        if steps[0] <= 2.0 {
            new_temp[1] = 0.5;
        }
        Ok(())
    }
}

struct ConstantTemperature;
impl Temperature for ConstantTemperature {
    fn update(&mut self, new_temp: &mut Array, curr_temp: &Array, _steps: &Array) -> Result<()> {
        *new_temp = curr_temp.clone();
        Ok(())
    }
}

struct MultidimensionalQuadratic;
impl CostFunction for MultidimensionalQuadratic {
    fn value(&self, x: &Array) -> Result<Real> {
        Ok(dot_product(x, x))
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(1, self.value(x)?))
    }
}

fn run_hybrid_annealing<S: Sampler, P: Probability, T: Temperature>(
    sampler: S,
    probability: P,
    temperature: T,
    max_iterations: Size,
    max_stationary_state_iterations: Size,
) -> (EndCriteriaType, Size) {
    let cost_function = MultidimensionalQuadratic;
    let constraint = NoConstraint;
    let mut problem = rustingale_math::optimization::Problem::new(
        &cost_function,
        &constraint,
        Array::from_elem(2, 1.0),
    );
    let end_criteria = EndCriteria::with_all(
        max_iterations,
        max_stationary_state_iterations,
        1e-8,
        1e-8,
        1e-8,
    )
    .unwrap();

    let mut annealing = HybridSimulatedAnnealing::new(
        sampler,
        probability,
        temperature,
        ReannealingTrivial,
        1.0,
        0.5,
        0,
        ResetScheme::NoResetScheme,
        0,
        None,
        LocalOptimizeScheme::NoLocalOptimize,
    );

    let result = annealing.minimize(&mut problem, &end_criteria).unwrap();
    (result, problem.function_evaluation())
}

struct OptimizationBasedCostFunction;
impl CostFunction for OptimizationBasedCostFunction {
    fn value(&self, _x: &Array) -> Result<Real> {
        Ok(1.0)
    }

    fn values(&self, _x: &Array) -> Result<Array> {
        let coefficients = Array::from_elem(3, 1.0);
        let one_d = OneDimensionalPolynomialDegreeN::new(coefficients);
        let constraint = NoConstraint;
        let initial_values = Array::from_elem(1, 100.0);
        let mut problem =
            rustingale_math::optimization::Problem::new(&one_d, &constraint, initial_values);
        let mut optimization_method = LevenbergMarquardt::default();
        let end_criteria = EndCriteria::with_all(1000, 100, 1e-5, 1e-5, 1e-5).unwrap();
        optimization_method
            .minimize(&mut problem, &end_criteria)
            .unwrap();
        Ok(Array::from_elem(1, 0.0))
    }
}

#[derive(Clone, Copy)]
enum OptimizationMethodType {
    Simplex,
    LevenbergMarquardt,
    LevenbergMarquardt2,
    ConjugateGradient,
    #[allow(dead_code, reason = "variant defined for QuantLib enum parity")]
    ConjugateGradientGoldstein,
    #[allow(dead_code, reason = "variant defined for QuantLib enum parity")]
    SteepestDescent,
    #[allow(dead_code, reason = "variant defined for QuantLib enum parity")]
    SteepestDescentGoldstein,
    Bfgs,
    #[allow(dead_code, reason = "variant defined for QuantLib enum parity")]
    BfgsGoldstein,
    Lbfgsb,
}

fn optimization_method_type_name(t: OptimizationMethodType) -> &'static str {
    match t {
        OptimizationMethodType::Simplex => "Simplex",
        OptimizationMethodType::LevenbergMarquardt => "Levenberg Marquardt",
        OptimizationMethodType::LevenbergMarquardt2 => {
            "Levenberg Marquardt (cost function's jacobian)"
        }
        OptimizationMethodType::ConjugateGradient => "Conjugate Gradient",
        OptimizationMethodType::SteepestDescent => "Steepest Descent",
        OptimizationMethodType::Bfgs => "BFGS",
        OptimizationMethodType::Lbfgsb => "L-BFGS-B",
        OptimizationMethodType::ConjugateGradientGoldstein => {
            "Conjugate Gradient (Goldstein line search)"
        }
        OptimizationMethodType::SteepestDescentGoldstein => {
            "Steepest Descent (Goldstein line search)"
        }
        OptimizationMethodType::BfgsGoldstein => "BFGS (Goldstein line search)",
    }
}

fn make_optimization_method(
    t: OptimizationMethodType,
    simplex_lambda: Real,
    lm_epsfcn: Real,
    lm_xtol: Real,
    lm_gtol: Real,
) -> Box<dyn OptimizationMethod> {
    match t {
        OptimizationMethodType::Simplex => Box::new(Simplex::new(simplex_lambda)),
        OptimizationMethodType::LevenbergMarquardt => {
            Box::new(LevenbergMarquardt::new(lm_epsfcn, lm_xtol, lm_gtol, false))
        }
        OptimizationMethodType::LevenbergMarquardt2 => {
            Box::new(LevenbergMarquardt::new(lm_epsfcn, lm_xtol, lm_gtol, true))
        }
        OptimizationMethodType::ConjugateGradient => Box::new(ConjugateGradient::default()),
        OptimizationMethodType::SteepestDescent => Box::new(SteepestDescent::default()),
        OptimizationMethodType::Bfgs => Box::new(BFGS::default()),
        OptimizationMethodType::Lbfgsb => Box::new(LBFGSB::default()),
        OptimizationMethodType::ConjugateGradientGoldstein => Box::new(ConjugateGradient::new(
            Some(Box::new(GoldsteinLineSearch::default())),
        )),
        OptimizationMethodType::SteepestDescentGoldstein => Box::new(SteepestDescent::new(Some(
            Box::new(GoldsteinLineSearch::default()),
        ))),
        OptimizationMethodType::BfgsGoldstein => {
            Box::new(BFGS::new(Some(Box::new(GoldsteinLineSearch::default()))))
        }
    }
}

fn max_difference(a: &Array, b: &Array) -> Real {
    let diff = a - b;
    let mut max_diff: Real = 0.0;
    for &v in &diff {
        max_diff = max_diff.max(v.abs());
    }
    max_diff
}

struct RosenbrockFunction;
impl CostFunction for RosenbrockFunction {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut f = 0.0;
        for i in 0..x.len().saturating_sub(1) {
            f += 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2);
        }
        Ok(f)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(1, self.value(x)?))
    }

    fn gradient(&self, grad: &mut Array, x: &Array) -> Result<()> {
        for v in grad.iter_mut() {
            *v = 0.0;
        }
        for i in 0..x.len().saturating_sub(1) {
            grad[i] += -400.0 * x[i] * (x[i + 1] - x[i] * x[i]) - 2.0 * (1.0 - x[i]);
            grad[i + 1] += 200.0 * (x[i + 1] - x[i] * x[i]);
        }
        Ok(())
    }

    fn value_and_gradient(&self, grad: &mut Array, x: &Array) -> Result<Real> {
        self.gradient(grad, x)?;
        self.value(x)
    }
}

struct WeightedQuadratic {
    center: Array,
    weight: Array,
}

impl CostFunction for WeightedQuadratic {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut f = 0.0;
        for i in 0..x.len() {
            f += self.weight[i] * (x[i] - self.center[i]).powi(2);
        }
        Ok(f)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(1, self.value(x)?))
    }

    fn gradient(&self, grad: &mut Array, x: &Array) -> Result<()> {
        for i in 0..x.len() {
            grad[i] = 2.0 * self.weight[i] * (x[i] - self.center[i]);
        }
        Ok(())
    }

    fn value_and_gradient(&self, grad: &mut Array, x: &Array) -> Result<Real> {
        self.gradient(grad, x)?;
        self.value(x)
    }
}

struct WeightedQuadraticValueOnly {
    center: Array,
    weight: Array,
}

impl CostFunction for WeightedQuadraticValueOnly {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut f = 0.0;
        for i in 0..x.len() {
            f += self.weight[i] * (x[i] - self.center[i]).powi(2);
        }
        Ok(f)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(1, self.value(x)?))
    }
}

fn projected_gradient_norm(x: &Array, g: &Array, lo: &Array, hi: &Array) -> Real {
    let mut norm: Real = 0.0;
    for i in 0..x.len() {
        let proj = (x[i] - g[i]).max(lo[i]).min(hi[i]) - x[i];
        norm = norm.max(proj.abs());
    }
    norm
}

struct FirstDeJong;
impl CostFunction for FirstDeJong {
    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }

    fn value(&self, x: &Array) -> Result<Real> {
        Ok(dot_product(x, x))
    }
}

struct SecondDeJong;
impl CostFunction for SecondDeJong {
    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }

    fn value(&self, x: &Array) -> Result<Real> {
        Ok(100.0 * (x[0] * x[0] - x[1]).powi(2) + (1.0 - x[0]).powi(2))
    }
}

struct ModThirdDeJong;
impl CostFunction for ModThirdDeJong {
    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }

    fn value(&self, x: &Array) -> Result<Real> {
        let mut fx = 0.0;
        for &v in x {
            fx += v.floor() * v.floor();
        }
        Ok(fx)
    }
}

struct ModFourthDeJong {
    uniform_rng: Mutex<MersenneTwisterUniformRng>,
}

impl ModFourthDeJong {
    fn new() -> Self {
        Self {
            uniform_rng: Mutex::new(MersenneTwisterUniformRng::new(4711)),
        }
    }
}

impl CostFunction for ModFourthDeJong {
    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }

    fn value(&self, x: &Array) -> Result<Real> {
        let mut fx = 0.0;
        let mut rng = self.uniform_rng.lock().unwrap();
        for i in 0..x.len() {
            fx += ((i + 1) as Real) * x[i].powf(4.0) + rng.next_real();
        }
        Ok(fx)
    }
}

struct Griewangk;
impl CostFunction for Griewangk {
    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }

    fn value(&self, x: &Array) -> Result<Real> {
        let mut fx = 0.0;
        for &v in x {
            fx += v * v / 4000.0;
        }
        let mut p = 1.0;
        for i in 0..x.len() {
            p *= (x[i] / ((i + 1) as Real).sqrt()).cos();
        }
        Ok(fx - p + 1.0)
    }
}

struct Rastrigin;
impl CostFunction for Rastrigin {
    fn value(&self, x: &Array) -> Result<Real> {
        let mut fx = 10.0 * (x.len() as Real);
        for &xi in x {
            fx += xi * xi - 10.0 * (M_TWOPI * xi).cos();
        }
        Ok(fx)
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }
}

struct QuadraticForm {
    m: Matrix,
}

impl CostFunction for QuadraticForm {
    fn value(&self, x: &Array) -> Result<Real> {
        let mx = &self.m * x;
        Ok(dot_product(x, &mx))
    }

    fn values(&self, x: &Array) -> Result<Array> {
        Ok(Array::from_elem(x.len(), self.value(x)?))
    }
}

#[test]
fn test_optimizers() {
    let a = 1.0;
    let b = 1.0;
    let c = 1.0;
    let coefficients = Array::from_slice(&[c, b, a]);
    let cost_function = OneDimensionalPolynomialDegreeN::new(coefficients);
    let constraint = NoConstraint;
    let initial_value = Array::from_slice(&[-100.0]);
    let end_criteria_base = EndCriteria::with_all(10000, 100, 1e-8, 1e-8, 1e-8).unwrap();

    let method_types = [
        OptimizationMethodType::Simplex,
        OptimizationMethodType::LevenbergMarquardt,
        OptimizationMethodType::LevenbergMarquardt2,
        OptimizationMethodType::ConjugateGradient,
        OptimizationMethodType::Bfgs,
        OptimizationMethodType::Lbfgsb,
    ];

    let x_min_expected = Array::from_slice(&[-b / (2.0 * a)]);
    let y_min_expected = Array::from_slice(&[-(b * b - 4.0 * a * c) / (4.0 * a)]);

    let mut problem = rustingale_math::optimization::Problem::new(
        &cost_function,
        &constraint,
        initial_value.clone(),
    );

    for &mtype in &method_types {
        let mut method = make_optimization_method(mtype, 0.1, 1.0e-8, 1.0e-8, 1.0e-8);
        let root_epsilon = end_criteria_base.root_epsilon();
        problem.set_current_value(initial_value.clone());
        let end_criteria = EndCriteria::with_all(
            end_criteria_base.max_iterations(),
            end_criteria_base.max_stationary_state_iterations(),
            root_epsilon,
            end_criteria_base.function_epsilon(),
            end_criteria_base.gradient_norm_epsilon(),
        )
        .unwrap();

        let ec_result = method.minimize(&mut problem, &end_criteria).unwrap();
        let x_min_calculated = problem.current_value().clone();
        let y_min_calculated = problem.values(&x_min_calculated).unwrap();

        let completed = !matches!(
            ec_result,
            EndCriteriaType::None | EndCriteriaType::MaxIterations | EndCriteriaType::Unknown
        );

        let x_error = max_difference(&x_min_calculated, &x_min_expected);
        let y_error = max_difference(&y_min_calculated, &y_min_expected);
        let correct =
            x_error <= end_criteria.root_epsilon() || y_error <= end_criteria.function_epsilon();

        assert!(
            completed && correct,
            "Optimizer: {}\n  x_error: {x_error}\n  y_error: {y_error}\n  ec_result: {ec_result}",
            optimization_method_type_name(mtype)
        );
    }
}

#[test]
fn nested_optimization_test() {
    let cost_fn = OptimizationBasedCostFunction;
    let constraint = NoConstraint;
    let initial_values = Array::from_elem(1, 0.0);
    let mut problem =
        rustingale_math::optimization::Problem::new(&cost_fn, &constraint, initial_values);
    let mut method = LevenbergMarquardt::default();
    let end_criteria = EndCriteria::with_all(1000, 100, 1e-5, 1e-5, 1e-5).unwrap();
    method.minimize(&mut problem, &end_criteria).unwrap();
}

#[test]
fn test_hybrid_simulated_annealing_temperature_termination() {
    let result = run_hybrid_annealing(StationarySampler, RejectAllMoves, StagedCooling, 100, 50);
    assert_eq!(result.0, EndCriteriaType::None);
    assert_eq!(result.1, 3);
}

#[test]
fn test_hybrid_simulated_annealing_iteration_termination() {
    let result = run_hybrid_annealing(ImprovingSampler, AcceptAllMoves, ConstantTemperature, 3, 2);
    assert_eq!(result.0, EndCriteriaType::MaxIterations);
    assert_eq!(result.1, 4);
}

#[test]
fn test_hybrid_simulated_annealing_stationary_termination() {
    let result = run_hybrid_annealing(
        StationarySampler,
        RejectAllMoves,
        ConstantTemperature,
        100,
        2,
    );
    assert_eq!(result.0, EndCriteriaType::StationaryPoint);
    assert_eq!(result.1, 3);
}

#[test]
fn test_lbfgsb() {
    let end_criteria = EndCriteria::with_all(1000, 100, 1e-12, 1e-12, 1e-10).unwrap();

    for n in [2usize, 10usize] {
        let f = RosenbrockFunction;
        let c = NoConstraint;
        let x0 = Array::from_elem(n, -1.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x = problem.current_value();
        let expected = Array::from_elem(n, 1.0);
        let x_error = max_difference(x, &expected);
        assert!(
            x_error <= 1e-4,
            "L-BFGS-B on unconstrained Rosenbrock-{n}D x_error={x_error}"
        );
        assert!(
            problem.function_value() <= 1e-8,
            "L-BFGS-B Rosenbrock-{n}D f={}",
            problem.function_value()
        );
    }

    let center = Array::from_slice(&[3.0, -2.0, 0.5]);
    let weight = Array::from_slice(&[1.0, 4.0, 0.25]);

    // Interior minimum
    {
        let f = WeightedQuadratic {
            center: center.clone(),
            weight: weight.clone(),
        };
        let lo = Array::from_elem(3, -10.0);
        let hi = Array::from_elem(3, 10.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo, hi).unwrap();
        let x0 = Array::from_elem(3, 0.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x_error = max_difference(problem.current_value(), &center);
        assert!(
            x_error <= 1e-6,
            "L-BFGS-B interior-bound quadratic x_error={x_error}"
        );
    }

    // Active-bound minimum
    {
        let f = WeightedQuadratic { center, weight };
        let lo = Array::from_elem(3, 0.0);
        let hi = Array::from_elem(3, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo.clone(), hi.clone()).unwrap();
        let x0 = Array::from_elem(3, 0.5);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::default();
        let ret = optimizer.minimize(&mut problem, &end_criteria).unwrap();
        assert_eq!(ret, EndCriteriaType::ZeroGradientNorm);
        let x = problem.current_value();
        let expected = Array::from_slice(&[1.0, 0.0, 0.5]);
        let x_error = max_difference(x, &expected);
        assert!(
            x_error <= 1e-7,
            "L-BFGS-B active-bound quadratic x_error={x_error}"
        );
        let mut g = Array::new(3);
        f.gradient(&mut g, x).unwrap();
        let pg = projected_gradient_norm(x, &g, &lo, &hi);
        assert!(
            pg <= 1e-6,
            "L-BFGS-B active-bound projected gradient = {pg}"
        );
    }

    // Bound-constrained Rosenbrock
    {
        let f = RosenbrockFunction;
        let lo = Array::from_elem(2, -2.0);
        let hi = Array::from_elem(2, 0.5);
        let c = NonhomogeneousBoundaryConstraint::new(lo.clone(), hi.clone()).unwrap();
        let x0 = Array::from_elem(2, -1.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x = problem.current_value();
        let expected = Array::from_slice(&[0.5, 0.25]);
        let x_error = max_difference(x, &expected);
        assert!(
            x_error <= 1e-5,
            "L-BFGS-B bound-constrained Rosenbrock x_error={x_error}"
        );
        let mut g = Array::new(2);
        f.gradient(&mut g, x).unwrap();
        let pg = projected_gradient_norm(x, &g, &lo, &hi);
        assert!(pg <= 1e-6, "L-BFGS-B bound-constrained Rosenbrock pg={pg}");
    }
}

#[test]
fn test_lbfgsb_active_bounds() {
    let end_criteria = EndCriteria::with_all(1000, 100, 1e-12, 1e-12, 1e-10).unwrap();

    // All bounds active at a corner
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[5.0, 5.0, 5.0]),
            weight: Array::from_slice(&[1.0, 1.0, 1.0]),
        };
        let lo = Array::from_elem(3, 0.0);
        let hi = Array::from_elem(3, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo.clone(), hi.clone()).unwrap();
        let x0 = Array::from_elem(3, 0.5);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x = problem.current_value();
        let expected = Array::from_elem(3, 1.0);
        let x_error = max_difference(x, &expected);
        let mut g = Array::new(3);
        f.gradient(&mut g, x).unwrap();
        let pg = projected_gradient_norm(x, &g, &lo, &hi);
        assert!(x_error <= 1e-8 && pg <= 1e-8);
    }

    // Two simultaneously active bounds reached through distinct breakpoints
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[10.0, 10.0]),
            weight: Array::from_slice(&[1.0, 100.0]),
        };
        let lo = Array::from_elem(2, 0.0);
        let hi = Array::from_elem(2, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo.clone(), hi.clone()).unwrap();
        let x0 = Array::from_slice(&[0.9, 0.1]);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x = problem.current_value();
        let expected = Array::from_slice(&[1.0, 1.0]);
        let x_error = max_difference(x, &expected);
        let mut g = Array::new(2);
        f.gradient(&mut g, x).unwrap();
        let pg = projected_gradient_norm(x, &g, &lo, &hi);
        assert!(x_error <= 1e-8 && pg <= 1e-8);
    }

    // Single variable (n = 1) with an active bound
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[5.0]),
            weight: Array::from_slice(&[1.0]),
        };
        let lo = Array::from_elem(1, 0.0);
        let hi = Array::from_elem(1, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo.clone(), hi.clone()).unwrap();
        let x0 = Array::from_elem(1, 0.5);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let x = problem.current_value();
        let mut g = Array::new(1);
        f.gradient(&mut g, x).unwrap();
        let x_error = max_difference(x, &Array::from_slice(&[1.0]));
        let pg = projected_gradient_norm(x, &g, &lo, &hi);
        assert!(x_error <= 1e-8 && pg <= 1e-8);
    }

    // Pinned coordinate (lower == upper)
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[3.0, -2.0, 0.5]),
            weight: Array::from_slice(&[1.0, 4.0, 0.25]),
        };
        let lo = Array::from_slice(&[-10.0, -10.0, 0.25]);
        let hi = Array::from_slice(&[10.0, 10.0, 0.25]);
        let c = NonhomogeneousBoundaryConstraint::new(lo, hi).unwrap();
        let x0 = Array::from_elem(3, 0.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let expected = Array::from_slice(&[3.0, -2.0, 0.25]);
        let x_error = max_difference(problem.current_value(), &expected);
        assert!(x_error <= 1e-6);
    }
}

#[test]
fn test_lbfgsb_coverage() {
    let end_criteria = EndCriteria::with_all(1000, 100, 1e-12, 1e-12, 1e-10).unwrap();

    // Small memory m=3 < n=20 on Rosenbrock
    {
        let n = 20;
        let f = RosenbrockFunction;
        let c = NoConstraint;
        let x0 = Array::from_elem(n, -1.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(3, 1e-8, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let expected = Array::from_elem(n, 1.0);
        let x_error = max_difference(problem.current_value(), &expected);
        assert!(x_error <= 1e-4);
        assert!(problem.function_value() <= 1e-8);
    }

    // Infeasible start point
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[3.0, -2.0, 0.5]),
            weight: Array::from_slice(&[1.0, 4.0, 0.25]),
        };
        let lo = Array::from_elem(3, 0.0);
        let hi = Array::from_elem(3, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo, hi).unwrap();
        let x0 = Array::from_elem(3, 5.0);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-10, 1e1 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let expected = Array::from_slice(&[1.0, 0.0, 0.5]);
        let x_error = max_difference(problem.current_value(), &expected);
        assert!(x_error <= 1e-7);
    }

    // Finite-difference gradient with active bounds
    {
        let f = WeightedQuadraticValueOnly {
            center: Array::from_slice(&[3.0, -2.0, 0.7]),
            weight: Array::from_slice(&[1.0, 4.0, 0.25]),
        };
        let lo = Array::from_elem(3, 0.0);
        let hi = Array::from_elem(3, 1.0);
        let c = NonhomogeneousBoundaryConstraint::new(lo, hi).unwrap();
        let x0 = Array::from_elem(3, 0.5);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = LBFGSB::new(10, 1e-6, 1e7 * QL_EPSILON).unwrap();
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        let expected = Array::from_slice(&[1.0, 0.0, 0.7]);
        let x_error = max_difference(problem.current_value(), &expected);
        assert!(x_error <= 1e-5);
    }
}

#[test]
fn test_differential_evolution() {
    let conf = DifferentialEvolutionConfiguration::new()
        .with_stepsize_weight(0.4)
        .unwrap()
        .with_bounds(true)
        .with_crossover_probability(0.35)
        .unwrap()
        .with_population_members(500)
        .unwrap()
        .with_strategy(Strategy::BestMemberWithJitter)
        .with_crossover_type(CrossoverType::Normal)
        .with_adaptive_crossover(true)
        .with_seed(3242);
    let de_optim = DifferentialEvolution::new(conf);

    let conf2 = DifferentialEvolutionConfiguration::new()
        .with_stepsize_weight(1.8)
        .unwrap()
        .with_bounds(true)
        .with_crossover_probability(0.9)
        .unwrap()
        .with_population_members(1000)
        .unwrap()
        .with_strategy(Strategy::Rand1SelfadaptiveWithRotation)
        .with_crossover_type(CrossoverType::Normal)
        .with_adaptive_crossover(true)
        .with_seed(3242);
    let de_optim2 = DifferentialEvolution::new(conf2);

    let mut diff_evol_optimisers = [
        de_optim.clone(),
        de_optim.clone(),
        de_optim.clone(),
        de_optim,
        de_optim2,
    ];

    let f1 = FirstDeJong;
    let f2 = SecondDeJong;
    let f3 = ModThirdDeJong;
    let f4 = ModFourthDeJong::new();
    let f5 = Griewangk;
    let cost_functions: [&dyn CostFunction; 5] = [&f1, &f2, &f3, &f4, &f5];

    let constraints = [
        BoundaryConstraint::new(-10.0, 10.0),
        BoundaryConstraint::new(-10.0, 10.0),
        BoundaryConstraint::new(-10.0, 10.0),
        BoundaryConstraint::new(-10.0, 10.0),
        BoundaryConstraint::new(-600.0, 600.0),
    ];

    let initial_values = [
        Array::from_elem(3, 5.0),
        Array::from_elem(2, 5.0),
        Array::from_elem(5, 5.0),
        Array::from_elem(30, 5.0),
        Array::from_elem(10, 100.0),
    ];

    let end_criteria = [
        EndCriteria::new(100, Some(10), 1e-10, 1e-8, None).unwrap(),
        EndCriteria::new(100, Some(10), 1e-10, 1e-8, None).unwrap(),
        EndCriteria::new(100, Some(10), 1e-10, 1e-8, None).unwrap(),
        EndCriteria::new(500, Some(100), 1e-10, 1e-8, None).unwrap(),
        EndCriteria::new(1000, Some(800), 1e-12, 1e-10, None).unwrap(),
    ];

    let minima = [0.0, 0.0, 0.0, 10.9639796558, 0.0];

    for i in 0..cost_functions.len() {
        let mut problem = rustingale_math::optimization::Problem::new(
            cost_functions[i],
            &constraints[i],
            initial_values[i].clone(),
        );
        diff_evol_optimisers[i]
            .minimize(&mut problem, &end_criteria[i])
            .unwrap();

        if i == 3 {
            assert!(
                problem.function_value() <= 15.0,
                "costFunction # {i}: calculated={}, expected <= 15",
                problem.function_value()
            );
        } else {
            assert!(
                (problem.function_value() - minima[i]).abs() <= 1e-8,
                "costFunction # {i}: calculated={}, expected={}",
                problem.function_value(),
                minima[i]
            );
        }
    }
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_cmaes() {
    // Convex convergence: shifted, ill-conditioned separable quadratics (2D, 10D)
    {
        let end_criteria = EndCriteria::new(5000, Some(100), 1e-14, 1e-14, None).unwrap();
        for n in [2usize, 10usize] {
            let mut center = Array::new(n);
            let mut weight = Array::new(n);
            for i in 0..n {
                center[i] = 1.0 + 0.5 * (i as Real);
                weight[i] = 10.0_f64.powf(2.0 * (i as Real) / (n as Real));
            }

            let f = WeightedQuadratic { center, weight };
            let c = NoConstraint;
            let x0 = Array::from_elem(n, 0.0);
            let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
            let cfg = CmaesConfiguration::new()
                .with_sigma(1.0)
                .unwrap()
                .with_seed(42);
            let mut optimizer = Cmaes::new(cfg);

            optimizer.minimize(&mut problem, &end_criteria).unwrap();
            assert!(
                problem.function_value() <= 1e-8,
                "CMA-ES convex quadratic-{n}D f={}",
                problem.function_value()
            );
        }
    }

    // Non-convex convergence: Rosenbrock (2D, 10D)
    {
        let end_criteria = EndCriteria::new(20000, Some(300), 1e-14, 1e-14, None).unwrap();
        for n in [2usize, 10usize] {
            let f = RosenbrockFunction;
            let c = NoConstraint;
            let x0 = Array::from_elem(n, 0.0);
            let mut cfg = CmaesConfiguration::new()
                .with_sigma(0.5)
                .unwrap()
                .with_seed(123);
            if n >= 10 {
                cfg = cfg.with_population_size(20);
            }
            let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
            Cmaes::new(cfg)
                .minimize(&mut problem, &end_criteria)
                .unwrap();
            let expected = Array::from_elem(n, 1.0);
            let x_error = max_difference(problem.current_value(), &expected);
            assert!(
                problem.function_value() <= 1e-8 && x_error <= 1e-4,
                "CMA-ES Rosenbrock-{n}D f={}, x_error={x_error}",
                problem.function_value()
            );
        }
    }

    // Multimodal global search: Rastrigin 5D
    {
        let n = 5;
        let f = Rastrigin;
        let c = BoundaryConstraint::new(-5.12, 5.12);
        let x0 = Array::from_elem(n, 3.0);
        let end_criteria = EndCriteria::new(2000, Some(200), 1e-12, 1e-12, None).unwrap();

        let cfg = CmaesConfiguration::new()
            .with_sigma(4.0)
            .unwrap()
            .with_population_size(150)
            .with_seed(1);
        let mut cmaes_problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        Cmaes::new(cfg)
            .minimize(&mut cmaes_problem, &end_criteria)
            .unwrap();
        assert!(
            cmaes_problem.function_value() <= 1e-4,
            "CMA-ES Rastrigin-5D f={}",
            cmaes_problem.function_value()
        );
    }

    // Rotational/affine invariance
    {
        let mut a = Matrix::zeros(2, 2);
        a[(0, 0)] = 1.0;
        a[(1, 1)] = 30.0;

        let theta: Real = 0.7;
        let mut q = Matrix::zeros(2, 2);
        q[(0, 0)] = theta.cos();
        q[(0, 1)] = -theta.sin();
        q[(1, 0)] = theta.sin();
        q[(1, 1)] = theta.cos();
        let a_rot = &(&transpose(&q) * &a) * &q;

        let f = QuadraticForm { m: a };
        let f_rot = QuadraticForm { m: a_rot };
        let c = NoConstraint;

        let x0 = Array::from_slice(&[2.0, 2.0]);
        let x0_rot = &transpose(&q) * &x0;

        let end_criteria = EndCriteria::new(5000, Some(100), 1e-14, 1e-14, None).unwrap();
        let cfg = CmaesConfiguration::new()
            .with_sigma(1.0)
            .unwrap()
            .with_seed(99);

        let mut p_a = rustingale_math::optimization::Problem::new(&f, &c, x0);
        Cmaes::new(cfg.clone())
            .minimize(&mut p_a, &end_criteria)
            .unwrap();

        let mut p_rot = rustingale_math::optimization::Problem::new(&f_rot, &c, x0_rot);
        Cmaes::new(cfg).minimize(&mut p_rot, &end_criteria).unwrap();

        assert!(p_a.function_value() <= 1e-8 && p_rot.function_value() <= 1e-8);
        let evals_a = p_a.function_evaluation() as Real;
        let evals_rot = p_rot.function_evaluation() as Real;
        let ratio = evals_a.max(evals_rot) / evals_a.min(evals_rot);
        assert!(
            ratio <= 2.0,
            "CMA-ES rotational invariance: eval budgets differ by {ratio}x ({evals_a} vs {evals_rot})"
        );
    }

    // Determinism check: runs must be bit-identical
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[1.0, -2.0, 0.5]),
            weight: Array::from_slice(&[1.0, 3.0, 7.0]),
        };
        let c = NoConstraint;
        let x0 = Array::from_elem(3, 0.0);
        let end_criteria = EndCriteria::new(500, Some(50), 1e-12, 1e-12, None).unwrap();
        let cfg = CmaesConfiguration::new()
            .with_sigma(1.0)
            .unwrap()
            .with_seed(2024);

        let mut p1 = rustingale_math::optimization::Problem::new(&f, &c, x0.clone());
        Cmaes::new(cfg.clone())
            .minimize(&mut p1, &end_criteria)
            .unwrap();
        let mut p2 = rustingale_math::optimization::Problem::new(&f, &c, x0);
        Cmaes::new(cfg).minimize(&mut p2, &end_criteria).unwrap();

        assert_eq!(p1.function_value(), p2.function_value());
    }

    // Box bounds
    {
        let f = WeightedQuadratic {
            center: Array::from_slice(&[3.0, -2.0]),
            weight: Array::from_slice(&[1.0, 1.0]),
        };
        let c = BoundaryConstraint::new(0.0, 1.0);
        let x0 = Array::from_elem(2, 0.5);
        let end_criteria = EndCriteria::new(3000, Some(100), 1e-14, 1e-14, None).unwrap();
        let cfg = CmaesConfiguration::new()
            .with_sigma(0.3)
            .unwrap()
            .with_seed(5);
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        Cmaes::new(cfg)
            .minimize(&mut problem, &end_criteria)
            .unwrap();

        let x = problem.current_value();
        let expected = Array::from_slice(&[1.0, 0.0]);
        assert!(c.test(x));
        let x_error = max_difference(x, &expected);
        assert!(x_error <= 1e-5);
    }

    // Ill-conditioned covariance (condition 1e12)
    {
        let n = 6;
        let center = Array::from_elem(n, 0.0);
        let mut weight = Array::new(n);
        for i in 0..n {
            weight[i] = 10.0_f64.powf(12.0 * (i as Real) / ((n - 1) as Real));
        }
        let f = WeightedQuadratic { center, weight };
        let c = NoConstraint;
        let x0 = Array::from_elem(n, 1.0);
        let end_criteria = EndCriteria::new(5000, Some(200), 1e-16, 1e-16, None).unwrap();
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = Cmaes::new(
            CmaesConfiguration::new()
                .with_sigma(1.0)
                .unwrap()
                .with_seed(11),
        );
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        assert!(problem.function_value() <= 1e-8);
    }

    // Rank-deficient objective
    {
        let n = 5;
        let center = Array::from_elem(n, 0.0);
        let mut weight = Array::from_elem(n, 1.0);
        weight[n - 1] = 0.0;
        let f = WeightedQuadratic { center, weight };
        let c = NoConstraint;
        let x0 = Array::from_elem(n, 1.0);
        let end_criteria = EndCriteria::new(5000, Some(200), 1e-16, 1e-16, None).unwrap();
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = Cmaes::new(
            CmaesConfiguration::new()
                .with_sigma(0.5)
                .unwrap()
                .with_seed(13),
        );
        let ec_type = optimizer.minimize(&mut problem, &end_criteria).unwrap();
        assert!(problem.function_value() <= 1e-8);
        assert_ne!(ec_type, EndCriteriaType::None);
    }

    // Rotated ill-conditioned quadratic
    {
        let n = 4;
        let mut q = Matrix::identity(n);
        let p = [0usize, 1, 2, 0];
        let qq = [1usize, 2, 3, 3];
        let angle: [Real; 4] = [0.7, 1.1, 0.4, 0.9];
        for k in 0..4 {
            let mut g = Matrix::identity(n);
            g[(p[k], p[k])] = angle[k].cos();
            g[(p[k], qq[k])] = -angle[k].sin();
            g[(qq[k], p[k])] = angle[k].sin();
            g[(qq[k], qq[k])] = angle[k].cos();
            q = &g * &q;
        }
        let mut d = Matrix::zeros(n, n);
        for i in 0..n {
            d[(i, i)] = 1e12_f64.powf((i as Real) / ((n - 1) as Real));
        }

        let f = QuadraticForm {
            m: &(&transpose(&q) * &d) * &q,
        };
        let c = NoConstraint;
        let x0 = Array::from_elem(n, 1.0);
        let end_criteria = EndCriteria::new(3000, Some(500), 1e-18, 1e-18, None).unwrap();
        let mut problem = rustingale_math::optimization::Problem::new(&f, &c, x0);
        let mut optimizer = Cmaes::new(
            CmaesConfiguration::new()
                .with_sigma(0.5)
                .unwrap()
                .with_seed(17),
        );
        optimizer.minimize(&mut problem, &end_criteria).unwrap();
        assert!(problem.function_value() <= 1e-8);
    }
}

/// Rust-only extension: parallel cost evaluation must reproduce the sequential run exactly,
/// whatever the thread count (random draws stay sequential; only evaluations are concurrent).
#[test]
fn test_differential_evolution_parallel_matches_sequential() {
    let strategies = [
        Strategy::Rand1Standard,
        Strategy::BestMemberWithJitter,
        Strategy::CurrentToBest2Diffs,
        Strategy::Rand1DiffWithPerVectorDither,
        Strategy::Rand1DiffWithDither,
        Strategy::EitherOrWithOptimalRecombination,
        Strategy::Rand1SelfadaptiveWithRotation,
    ];
    let constraint = BoundaryConstraint::new(-600.0, 600.0);
    let end_criteria = EndCriteria::new(100, Some(50), 1e-12, 1e-10, None).unwrap();
    // An explicit pool so the test runs concurrently even on single-core machines.
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(3)
        .build()
        .unwrap();

    for strategy in strategies {
        let run = |parallel: bool| {
            let conf = DifferentialEvolutionConfiguration::new()
                .with_population_members(50)
                .unwrap()
                .with_strategy(strategy)
                .with_crossover_type(CrossoverType::Binomial)
                .with_adaptive_crossover(true)
                .with_seed(3242)
                .with_parallel_evaluation(parallel);
            let mut de = DifferentialEvolution::new(conf);
            let mut problem = rustingale_math::optimization::Problem::new(
                &Griewangk,
                &constraint,
                Array::from_elem(6, 100.0),
            );
            de.minimize(&mut problem, &end_criteria).unwrap();
            (
                problem.current_value().clone(),
                problem.function_value().to_bits(),
                problem.function_evaluation(),
            )
        };
        let sequential = run(false);
        let parallel = pool.install(|| run(true));
        assert_eq!(
            sequential
                .0
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            parallel
                .0
                .as_slice()
                .iter()
                .map(|v| v.to_bits())
                .collect::<Vec<_>>(),
            "{strategy:?}: parallel minimum differs from sequential"
        );
        assert_eq!(
            sequential.1, parallel.1,
            "{strategy:?}: function value differs"
        );
        assert_eq!(
            sequential.2, parallel.2,
            "{strategy:?}: evaluation count differs"
        );
    }
}
