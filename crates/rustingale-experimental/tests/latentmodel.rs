//! Checks of the latent model, its copulas and the convolution of t
//! distributions, which QuantLib tests only through its credit models.

use std::f64::consts::PI;

use rustingale_core::Real;
use rustingale_experimental::{
    BehrensFisherDistribution, Copula, GaussianCopulaPolicy, LatentModel, StudentCopulaOrders,
    StudentCopulaPolicy,
};

fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
    assert!(
        (calculated - expected).abs() <= tolerance,
        "{calculated} against {expected}"
    );
}

#[test]
fn behrens_fisher_matches_quantlib() {
    let distribution = BehrensFisherDistribution::new(&[(5, 0.4), (45, 0.7)]).unwrap();
    for (x, cumulative, density) in [
        (-3.0, 0.0010723613538894394, 0.0024782817154866518),
        (-0.5, 0.27889701538099737, 0.391298199623415),
        (0.2, 0.59292856119738935, 0.45567677426060615),
        (2.0, 0.98696142502279915, 0.03282387357090305),
    ] {
        assert_close(distribution.cumulative(x), cumulative, 1.0e-13);
        assert_close(distribution.density(x), density, 1.0e-13);
    }
    for (p, x) in [
        (0.001, -3.0303645850932326),
        (0.3, -0.4470579931043504),
        (0.9, 1.1073953312477169),
    ] {
        assert_close(distribution.inverse_cumulative(p).unwrap(), x, 1.0e-10);
    }
    assert_eq!(distribution.inverse_cumulative(0.5).unwrap(), 0.0);
}

/// The sum of Cauchy variables with factors that add up to one is Cauchy.
#[test]
fn cauchy_distribution_is_stable() {
    let sum = BehrensFisherDistribution::new(&[(1, 0.5), (1, -0.3), (1, 0.2)]).unwrap();
    for x in [-4.0, -0.3, 0.0, 1.5, 100.0] {
        assert_close(sum.cumulative(x), 0.5 + Real::atan(x) / PI, 1.0e-14);
        assert_close(sum.density(x), 1.0 / (PI * (1.0 + x * x)), 1.0e-14);
    }
    // far in the tail, beyond the first bracket
    let x = sum.inverse_cumulative(1.0e-6).unwrap();
    assert_close(x * (PI * 1.0e-6).tan(), -1.0, 1.0e-6);
}

#[test]
fn bad_convolutions_are_refused() {
    for terms in [
        &[] as &[_],
        &[(4, 1.0)],
        &[(-3, 1.0)],
        &[(3, 0.0)],
        &[(3, Real::NAN)],
    ] {
        assert!(BehrensFisherDistribution::new(terms).is_err(), "{terms:?}");
    }
    let t = BehrensFisherDistribution::new(&[(3, 1.0)]).unwrap();
    for p in [0.0, 1.0, -0.1, 1.1, Real::NAN] {
        assert!(t.inverse_cumulative(p).is_err());
    }
}

/// Weights of three variables on two factors.
fn weights() -> Vec<Vec<Real>> {
    vec![vec![0.5, 0.3], vec![0.2, -0.4], vec![0.0, 0.6]]
}

/// The unconditional distribution is the expectation of the conditional one,
/// and the second moments are the weights'.
fn check_moments<C: Copula>(model: &LatentModel<C>, tolerance: Real) {
    assert_eq!(model.size(), 3);
    assert_eq!(model.factor_count(), 2);
    assert_close(model.expected_value(|_| 1.0).unwrap(), 1.0, tolerance);
    for variable in 0..3 {
        for p in [0.02, 0.4, 0.9] {
            let y = model
                .copula()
                .inverse_cumulative_latent(p, variable)
                .unwrap();
            assert_close(model.copula().cumulative_latent(y, variable), p, 1.0e-7);
            let expected =
                model.expected_value(|factors| model.conditional_cumulative(variable, y, factors));
            assert_close(expected.unwrap(), p, tolerance);
        }
    }
    let product =
        model.expected_value(|m| model.latent_value(0, m, 0.0) * model.latent_value(1, m, 0.0));
    assert_close(product.unwrap(), model.correlation(0, 1), 5.0 * tolerance);
    assert_close(model.correlation(0, 1), 0.5 * 0.2 - 0.3 * 0.4, 1.0e-15);
    assert_eq!(model.correlation(2, 2), 1.0);
}

#[test]
fn latent_variables_have_the_distribution_of_the_copula() {
    let gaussian = LatentModel::<GaussianCopulaPolicy>::new(weights(), &()).unwrap();
    check_moments(&gaussian, 1.0e-7);
    let orders = StudentCopulaOrders {
        systemic: vec![25, 45],
        idiosyncratic: 5,
    };
    let student = LatentModel::<StudentCopulaPolicy>::new(weights(), &orders).unwrap();
    check_moments(&student, 2.0e-4);
}

#[test]
fn factor_distributions_are_consistent() {
    let orders = StudentCopulaOrders::one_factor(5, 7);
    let model = LatentModel::<StudentCopulaPolicy>::one_factor(0.25, 2, &orders).unwrap();
    let copula = model.copula();
    for p in [0.01, 0.3, 0.8] {
        let z = copula.inverse_cumulative_idiosyncratic(p).unwrap();
        assert_close(copula.cumulative_idiosyncratic(z), p, 1.0e-10);
        // the density is the derivative of the distribution
        let m = copula.inverse_cumulative_systemic(p, 0).unwrap();
        let h = 1.0e-5;
        let up = copula.inverse_cumulative_systemic(p + h, 0).unwrap();
        let down = copula.inverse_cumulative_systemic(p - h, 0).unwrap();
        assert_close(copula.density(&[m]) * (up - down) / (2.0 * h), 1.0, 1.0e-5);
    }
    assert_close(model.correlation(0, 1), 0.25, 1.0e-15);
    let value = model.latent_value(0, &[0.8], -0.4);
    assert_close(value, 0.5 * 0.8 - 0.75_f64.sqrt() * 0.4, 1.0e-15);
}

#[test]
fn bad_models_are_refused() {
    let gaussian = |weights| LatentModel::<GaussianCopulaPolicy>::new(weights, &());
    assert!(gaussian(vec![]).is_err());
    assert!(gaussian(vec![vec![]]).is_err());
    assert!(gaussian(vec![vec![0.1], vec![0.1, 0.2]]).is_err());
    assert!(gaussian(vec![vec![0.8, 0.6]]).is_err());
    for correlation in [-0.1, 1.0] {
        assert!(LatentModel::<GaussianCopulaPolicy>::one_factor(correlation, 2, &()).is_err());
    }
    let student = |systemic: Vec<i32>, idiosyncratic| {
        let orders = StudentCopulaOrders {
            systemic,
            idiosyncratic,
        };
        LatentModel::<StudentCopulaPolicy>::one_factor(0.3, 2, &orders)
    };
    assert!(student(vec![5], 5).is_ok());
    assert!(student(vec![1], 5).is_err(), "no finite variance");
    assert!(student(vec![5], 6).is_err(), "even order");
    assert!(student(vec![5, 5], 5).is_err(), "two orders for one factor");
}
