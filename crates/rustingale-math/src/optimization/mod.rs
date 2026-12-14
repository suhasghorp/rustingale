//! Optimization methods, cost functions, constraints, and line searches matching `ql/math/optimization/`.

pub mod armijo;
pub mod bfgs;
pub mod brent_minimum;
pub mod cmaes;
pub mod conjugate_gradient;
pub mod constraint;
pub mod cost_function;
pub mod differential_evolution;
pub mod end_criteria;
pub mod firefly;
pub mod goldstein;
pub mod hybrid_simulated_annealing;
pub mod lbfgsb;
pub mod least_square;
pub mod levenberg_marquardt;
pub mod line_search;
pub mod line_search_based_method;
pub mod lmdif;
pub mod method;
pub mod particle_swarm;
mod population;
pub mod problem;
pub mod projected_constraint;
pub mod projected_cost_function;
pub mod projection;
pub mod simplex;
pub mod simulated_annealing;
pub mod sphere_cylinder;
pub mod steepest_descent;

pub use armijo::ArmijoLineSearch;
pub use bfgs::{BFGS, Bfgs};
pub use brent_minimum::brent_minimum;
pub use cmaes::{CMAES, Cmaes, CmaesConfiguration};
pub use conjugate_gradient::ConjugateGradient;
pub use constraint::{
    BoundaryConstraint, CompositeConstraint, Constraint, NoConstraint,
    NonhomogeneousBoundaryConstraint, PositiveConstraint,
};
pub use cost_function::{CostFunction, ParametersTransformation, SimpleCostFunction};
pub use differential_evolution::{
    Candidate, Configuration as DifferentialEvolutionConfiguration, CrossoverType,
    DifferentialEvolution, Strategy,
};
pub use end_criteria::{EndCriteria, EndCriteriaType};
pub use firefly::{
    DecreasingGaussianWalk, DistributionRandomWalk, ExponentialIntensity, FireflyAlgorithm,
    FireflyIntensity, FireflyWalk, GaussianWalk, InverseLawSquareIntensity, LevyFlightWalk,
};
pub use goldstein::GoldsteinLineSearch;
pub use hybrid_simulated_annealing::{
    BoltzmannSampler, CauchySampler, GaussianSampler, GaussianSimulatedAnnealing,
    GaussianSimulatedReAnnealing, HybridSimulatedAnnealing, LocalOptimizeScheme,
    LogNormalSimulatedAnnealing, MirrorGaussianSimulatedAnnealing, Probability,
    ProbabilityAlwaysDownhill, ProbabilityBoltzmann, ProbabilityBoltzmannDownhill, Reannealing,
    ReannealingFiniteDifferences, ReannealingTrivial, ResetScheme, Sampler, SamplerCauchy,
    SamplerGaussian, SamplerLogNormal, SamplerMirrorGaussian, SamplerRingGaussian,
    SamplerVeryFastAnnealing, Temperature, TemperatureBoltzmann, TemperatureCauchy,
    TemperatureCauchy1D, TemperatureExponential, TemperatureVeryFastAnnealing,
    VeryFastSimulatedAnnealing, VeryFastSimulatedReAnnealing,
};
pub use lbfgsb::{LBFGSB, Lbfgsb};
pub use least_square::{LeastSquareFunction, LeastSquareProblem, NonLinearLeastSquare};
pub use levenberg_marquardt::LevenbergMarquardt;
pub use line_search::{LineSearch, LineSearchState, line_search_update};
pub use line_search_based_method::{LineSearchBasedMethod, minimize_with_line_search};
pub use method::OptimizationMethod;
pub use particle_swarm::{
    AdaptiveInertia, ClubsTopology, DecreasingInertia, GlobalTopology, KNeighbors,
    LevyFlightInertia, ParticleSwarmOptimization, SimpleRandomInertia, SwarmInertia, SwarmStart,
    SwarmTopology, TrivialInertia,
};
pub use problem::Problem;
pub use projected_constraint::ProjectedConstraint;
pub use projected_cost_function::ProjectedCostFunction;
pub use projection::Projection;
pub use simplex::Simplex;
pub use simulated_annealing::{Scheme as SimulatedAnnealingScheme, SimulatedAnnealing};
pub use sphere_cylinder::{SphereCylinderOptimizer, sphere_cylinder_optimizer_closest};
pub use steepest_descent::SteepestDescent;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array::{Array, dot_product};
    use crate::matrix::Matrix;
    use crate::randomnumbers::MersenneTwisterUniformRng;
    use rustingale_core::{Real, Result, Size};

    fn assert_send_sync<T: Send + Sync>() {}

    #[test]
    fn public_types_are_send_sync() {
        assert_send_sync::<EndCriteria>();
        assert_send_sync::<EndCriteriaType>();
        assert_send_sync::<NoConstraint>();
        assert_send_sync::<PositiveConstraint>();
        assert_send_sync::<BoundaryConstraint>();
        assert_send_sync::<CompositeConstraint>();
        assert_send_sync::<NonhomogeneousBoundaryConstraint>();
        assert_send_sync::<ProjectedConstraint>();
        assert_send_sync::<Projection>();
        assert_send_sync::<ArmijoLineSearch>();
        assert_send_sync::<GoldsteinLineSearch>();
        assert_send_sync::<SteepestDescent>();
        assert_send_sync::<ConjugateGradient>();
        assert_send_sync::<Bfgs>();
        assert_send_sync::<Lbfgsb>();
        assert_send_sync::<Simplex>();
        assert_send_sync::<LevenbergMarquardt>();
        assert_send_sync::<Cmaes>();
        assert_send_sync::<CmaesConfiguration>();
        assert_send_sync::<DifferentialEvolution>();
        assert_send_sync::<SimulatedAnnealing>();
        assert_send_sync::<GaussianSimulatedAnnealing>();
        assert_send_sync::<SphereCylinderOptimizer>();
    }

    struct Quadratic2D;
    impl CostFunction for Quadratic2D {
        fn value(&self, x: &Array) -> Result<Real> {
            Ok((x[0] - 2.0).powi(2) + (x[1] + 3.0).powi(2))
        }

        fn values(&self, x: &Array) -> Result<Array> {
            Ok(Array::from_slice(&[x[0] - 2.0, x[1] + 3.0]))
        }
    }

    #[test]
    fn steepest_descent_and_goldstein_converge() {
        let f = Quadratic2D;
        let c = NoConstraint;
        let ec = EndCriteria::with_all(1000, 100, 1e-8, 1e-8, 1e-8).unwrap();

        let mut p1 = Problem::new(&f, &c, Array::from_slice(&[-5.0, 5.0]));
        let mut sd = SteepestDescent::default();
        sd.minimize(&mut p1, &ec).unwrap();
        assert!((p1.current_value()[0] - 2.0).abs() < 1e-4);
        assert!((p1.current_value()[1] + 3.0).abs() < 1e-4);

        let mut p2 = Problem::new(&f, &c, Array::from_slice(&[-5.0, 5.0]));
        let mut cg_goldstein =
            ConjugateGradient::new(Some(Box::new(GoldsteinLineSearch::default())));
        cg_goldstein.minimize(&mut p2, &ec).unwrap();
        assert!((p2.current_value()[0] - 2.0).abs() < 1e-4);
        assert!((p2.current_value()[1] + 3.0).abs() < 1e-4);
    }

    #[test]
    fn constraints_and_projection_work() {
        let pos = PositiveConstraint;
        assert!(pos.test(&Array::from_slice(&[0.1, 1.0])));
        assert!(!pos.test(&Array::from_slice(&[0.0, 1.0])));

        let bnd = BoundaryConstraint::new(-1.0, 2.0);
        let comp = CompositeConstraint::new(pos, bnd);
        assert!(comp.test(&Array::from_slice(&[0.5, 1.5])));
        assert!(!comp.test(&Array::from_slice(&[0.5, 2.5])));
        assert!(!comp.test(&Array::from_slice(&[-0.5, 1.5])));

        let f = Quadratic2D;
        let params = Array::from_slice(&[10.0, 0.0]);
        let fix = vec![true, false];
        let pcf = ProjectedCostFunction::new(&f, &params, fix.clone()).unwrap();
        let pc =
            ProjectedConstraint::new(BoundaryConstraint::new(-5.0, 15.0), &params, fix).unwrap();
        let mut prob = Problem::new(&pcf, &pc, Array::from_slice(&[1.0]));
        let ec = EndCriteria::with_all(500, 50, 1e-8, 1e-8, 1e-8).unwrap();
        let mut bfgs = Bfgs::default();
        bfgs.minimize(&mut prob, &ec).unwrap();
        assert!((prob.current_value()[0] + 3.0).abs() < 1e-5);
    }

    struct LinearFitProblem {
        t: Array,
        y: Array,
    }
    impl LeastSquareProblem for LinearFitProblem {
        fn size(&self) -> Size {
            self.t.len()
        }

        fn target_and_value(
            &self,
            x: &Array,
            target: &mut Array,
            fct2fit: &mut Array,
        ) -> Result<()> {
            for i in 0..self.t.len() {
                target[i] = self.y[i];
                fct2fit[i] = x[0] * self.t[i] + x[1];
            }
            Ok(())
        }

        fn target_value_and_gradient(
            &self,
            x: &Array,
            grad_fct2fit: &mut Matrix,
            target: &mut Array,
            fct2fit: &mut Array,
        ) -> Result<()> {
            for i in 0..self.t.len() {
                target[i] = self.y[i];
                fct2fit[i] = x[0] * self.t[i] + x[1];
                grad_fct2fit[(i, 0)] = self.t[i];
                grad_fct2fit[(i, 1)] = 1.0;
            }
            Ok(())
        }
    }

    #[test]
    fn non_linear_least_square_fits_line() {
        let t = Array::from_slice(&[0.0, 1.0, 2.0, 3.0]);
        let y = Array::from_slice(&[1.0, 3.0, 5.0, 7.0]);
        let lsp = LinearFitProblem { t, y };
        let c = NoConstraint;
        let mut nls = NonLinearLeastSquare::with_method(&c, 1e-8, 1000, Box::new(Bfgs::default()));
        nls.set_initial_value(Array::from_slice(&[0.0, 0.0]));
        let res = nls.perform(&lsp).unwrap().clone();
        assert!(
            (res[0] - 2.0).abs() < 1e-4,
            "res={res:?}, residual_norm={}, exit={:?}",
            nls.residual_norm(),
            nls.exit_flag()
        );
        assert!((res[1] - 1.0).abs() < 1e-4);
        assert!(nls.residual_norm() < 1e-7);
    }

    #[test]
    fn simulated_annealing_and_hybrid_samplers() {
        let f = SimpleCostFunction::new(|x: &Array| Ok(Array::from_elem(1, dot_product(x, x))));
        let c = BoundaryConstraint::new(-5.0, 5.0);
        let ec = EndCriteria::with_all(2000, 100, 1e-6, 1e-6, 1e-6).unwrap();

        let mut prob = Problem::new(&f, &c, Array::from_slice(&[2.0, -2.0]));
        let mut sa = SimulatedAnnealing::new_constant_budget(
            0.5,
            10.0,
            1000,
            2.0,
            MersenneTwisterUniformRng::new(42),
        );
        sa.minimize(&mut prob, &ec).unwrap();
        assert!(prob.function_value() < 1e-3);

        let mut prob2 = Problem::new(&f, &c, Array::from_slice(&[1.5, -1.5]));
        let mut hsa = HybridSimulatedAnnealing::new(
            SamplerCauchy::new(7),
            ProbabilityBoltzmann::new(11),
            TemperatureExponential::new(1.0, 2, 0.9),
            ReannealingTrivial,
            1.0,
            1e-3,
            0,
            ResetScheme::ResetToBestPoint,
            50,
            None,
            LocalOptimizeScheme::NoLocalOptimize,
        );
        hsa.minimize(&mut prob2, &ec).unwrap();
        assert!(prob2.function_value() < 1.0);
    }

    #[test]
    fn sphere_cylinder_optimizer_finds_closest_point() {
        let res = sphere_cylinder_optimizer_closest(1.0, 0.5, 0.5, 0.2, 0.3, 0.4, 200, 1e-10, 1.0)
            .unwrap();
        // Point must lie on the sphere x^2 + y^2 + z^2 = r^2 and cylinder (x-alpha)^2 + y^2 = s^2
        let r2 = res[0] * res[0] + res[1] * res[1] + res[2] * res[2];
        let s2 = (res[0] - 0.5).powi(2) + res[1].powi(2);
        assert!((r2 - 1.0).abs() < 1e-8);
        assert!((s2 - 0.25).abs() < 1e-8);
    }
}
