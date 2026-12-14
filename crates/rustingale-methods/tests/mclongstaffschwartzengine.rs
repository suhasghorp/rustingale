//! Port of `reference/QuantLib/test-suite/mclongstaffschwartzengine.cpp`
//! verifying 1-D American put and 2-D American max-call LSM regression and exercise probabilities.

use rustingale_core::{Rate, Real, Result, Size, Time, Volatility};
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::randomnumbers::{
    InverseCumulativeRsg, MersenneTwisterUniformRng, RandomSequenceGenerator,
};
use rustingale_math::{Array, Matrix};
use rustingale_methods::{
    BasisFunction, EarlyExercisePathPricer, LongstaffSchwartzPathPricer, LsmBasisSystem,
    MonteCarloModel, MultiPath, MultiPathGenerator, Path, PathGenerator, PolynomialType,
    StochasticProcess, StochasticProcess1D,
};
use rustingale_time::TimeGrid;
use std::sync::Arc;

struct BsmExactProcess {
    x0: Real,
    r: Rate,
    q: Rate,
    sigma: Volatility,
}

impl StochasticProcess1D for BsmExactProcess {
    fn x0(&self) -> Real {
        self.x0
    }
    fn drift(&self, _t: Time, _x: Real) -> Real {
        self.r - self.q - 0.5 * self.sigma * self.sigma
    }
    fn diffusion(&self, _t: Time, _x: Real) -> Real {
        self.sigma
    }
    fn evolve(&self, _t0: Time, x0: Real, dt: Time, dw: Real) -> Real {
        x0 * ((self.r - self.q - 0.5 * self.sigma * self.sigma) * dt + self.sigma * dt.sqrt() * dw)
            .exp()
    }
}

struct UncorrelatedBsm2D(Arc<BsmExactProcess>);

impl StochasticProcess for UncorrelatedBsm2D {
    fn size(&self) -> Size {
        2
    }
    fn initial_values(&self) -> Array {
        Array::from_vec(vec![self.0.x0, self.0.x0])
    }
    fn drift(&self, t: Time, x: &Array) -> Result<Array> {
        Ok(Array::from_vec(vec![
            self.0.drift(t, x[0]),
            self.0.drift(t, x[1]),
        ]))
    }
    fn diffusion(&self, t: Time, x: &Array) -> Result<Matrix> {
        let mut m = Matrix::zeros(2, 2);
        m[(0, 0)] = self.0.diffusion(t, x[0]);
        m[(1, 1)] = self.0.diffusion(t, x[1]);
        Ok(m)
    }
    fn evolve(&self, t0: Time, x0: &Array, dt: Time, dw: &Array) -> Result<Array> {
        Ok(Array::from_vec(vec![
            self.0.evolve(t0, x0[0], dt, dw[0]),
            self.0.evolve(t0, x0[1], dt, dw[1]),
        ]))
    }
    fn as_process(&self) -> &dyn StochasticProcess {
        self
    }
}

struct AmericanPut1D {
    strike: Real,
    poly_type: PolynomialType,
}

impl EarlyExercisePathPricer<Path, Real> for AmericanPut1D {
    fn exercise_value(&self, path: &Path, t: Size) -> Real {
        (self.strike - path[t]).max(0.0)
    }
    fn state(&self, path: &Path, t: Size) -> Real {
        path[t]
    }
    fn basis_system(&self) -> Vec<BasisFunction<Real>> {
        LsmBasisSystem::path_basis_system(3, self.poly_type)
    }
}

struct AmericanMaxCall2D {
    strike: Real,
}

impl EarlyExercisePathPricer<MultiPath, Array> for AmericanMaxCall2D {
    fn exercise_value(&self, path: &MultiPath, t: Size) -> Real {
        let s_max = path[0][t].max(path[1][t]);
        (s_max - self.strike).max(0.0)
    }
    fn state(&self, path: &MultiPath, t: Size) -> Array {
        Array::from_vec(vec![path[0][t], path[1][t]])
    }
    fn basis_system(&self) -> Vec<BasisFunction<Array>> {
        LsmBasisSystem::multi_path_basis_system(2, 2, PolynomialType::Monomial).unwrap()
    }
}

fn make_rsg(
    dim: Size,
    seed: u64,
) -> InverseCumulativeRsg<RandomSequenceGenerator<MersenneTwisterUniformRng>, InverseCumulativeNormal>
{
    let uniform = RandomSequenceGenerator::new(dim, MersenneTwisterUniformRng::new(seed)).unwrap();
    InverseCumulativeRsg::new(uniform)
}

#[test]
fn american_put_lsm_matches_cached_reference() {
    let underlying: Real = 36.0;
    let r: Rate = 0.06;
    let q: Rate = 0.0;
    let sigma: Volatility = 0.20;
    let maturity: Time = 1.0;
    let steps: Size = 50;
    let time_grid = TimeGrid::new(maturity, steps).unwrap();

    let expected_prices = [[2.105, 3.451, 4.807], [4.505, 5.764, 7.138]];
    let expected_ex_prob = [[0.48013, 0.51678, 0.54598], [0.75549, 0.67569, 0.65562]];
    for i in 0..2 {
        for j in 0..3 {
            let strike = underlying + 4.0 * i as Real;
            let vol = sigma + 0.1 * j as Volatility;
            let proc = Arc::new(BsmExactProcess {
                x0: underlying,
                r,
                q,
                sigma: vol,
            });
            let poly = PolynomialType::Monomial;
            let ee = Arc::new(AmericanPut1D {
                strike,
                poly_type: poly,
            });
            let pricer = Arc::new(
                LongstaffSchwartzPathPricer::new(&time_grid, ee, |t| (-r * t).exp()).unwrap(),
            );
            let rsg = make_rsg(steps, 42);
            let pgen = PathGenerator::new(proc, time_grid.clone(), rsg, false).unwrap();

            let mut mc = MonteCarloModel::new(pgen, pricer.clone(), true);
            mc.add_samples(2048).unwrap();
            pricer.calibrate().unwrap();

            let rsg2 = make_rsg(steps, 4242);
            let gen2 = PathGenerator::new(
                Arc::new(BsmExactProcess {
                    x0: underlying,
                    r,
                    q,
                    sigma: vol,
                }),
                time_grid.clone(),
                rsg2,
                false,
            )
            .unwrap();
            let mut mc2 = MonteCarloModel::new(gen2, pricer.clone(), true);
            mc2.add_samples(4096).unwrap();

            let calculated = mc2.sample_accumulator().mean().unwrap();
            let err_est = mc2.sample_accumulator().error_estimate().unwrap();
            let ex_prob = pricer.exercise_probability().unwrap();
            let expected = expected_prices[i][j];

            assert!(
                (calculated - expected).abs() <= 4.0 * err_est + 0.08,
                "American put K={strike}, v={vol}: calc={calculated} +/- {err_est}, exp={expected}"
            );
            assert!(
                (ex_prob - expected_ex_prob[i][j]).abs() <= 0.04,
                "Exercise prob K={strike}, v={vol}: calc={ex_prob}, exp={}",
                expected_ex_prob[i][j]
            );
        }
    }
}

#[test]
fn american_max_call_2d_glasserman_reference() {
    let strike: Real = 100.0;
    let r: Rate = 0.05;
    let q: Rate = 0.10;
    let sigma: Volatility = 0.20;
    let maturity: Time = 3.0;
    let steps: Size = 25;
    let time_grid = TimeGrid::new(maturity, steps).unwrap();
    let expected = [8.08, 13.90, 21.34];

    for (idx, &s0) in [90.0, 100.0, 110.0].iter().enumerate() {
        let proc1 = Arc::new(BsmExactProcess {
            x0: s0,
            r,
            q,
            sigma,
        });
        let proc2d: Arc<dyn StochasticProcess> = Arc::new(UncorrelatedBsm2D(proc1));
        let ee = Arc::new(AmericanMaxCall2D { strike });
        let pricer =
            Arc::new(LongstaffSchwartzPathPricer::new(&time_grid, ee, |t| (-r * t).exp()).unwrap());

        let rsg_cal = make_rsg(steps * 2, 42);
        let gen_cal = MultiPathGenerator::new(proc2d.clone(), &time_grid, rsg_cal, false).unwrap();
        let mut mc_cal = MonteCarloModel::new(gen_cal, pricer.clone(), true);
        mc_cal.add_samples(1024).unwrap();
        pricer.calibrate().unwrap();

        let rsg_val = make_rsg(steps * 2, 1001 + idx as u64);
        let gen_val = MultiPathGenerator::new(proc2d, &time_grid, rsg_val, false).unwrap();
        let mut mc_val = MonteCarloModel::new(gen_val, pricer, true);
        mc_val.add_samples(4096).unwrap();

        let calc = mc_val.sample_accumulator().mean().unwrap();
        let err_est = mc_val.sample_accumulator().error_estimate().unwrap();
        assert!(
            (calc - expected[idx]).abs() <= 3.5 * err_est + 0.15,
            "Max-call s0={s0}: calc={calc} +/- {err_est}, exp={}",
            expected[idx]
        );
    }
}
