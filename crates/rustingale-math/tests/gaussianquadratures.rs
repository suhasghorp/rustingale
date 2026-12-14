//! Port of `reference/QuantLib/test-suite/gaussianquadratures.cpp`.

use rustingale_core::constants::{M_PI, M_TWOPI};
use rustingale_core::{QL_EPSILON, Real, Size};
use rustingale_math::Array;
use rustingale_math::array::dot_product;
use rustingale_math::distributions::{CumulativeNormalDistribution, NormalDistribution};
use rustingale_math::integrals::{
    GaussChebyshev2ndIntegration, GaussChebyshevIntegration, GaussGegenbauerIntegration,
    GaussHermiteIntegration, GaussHyperbolicIntegration, GaussLaguerreCosinePolynomial,
    GaussLaguerreIntegration, GaussLaguerrePolynomial, GaussLaguerreSinePolynomial,
    GaussLegendreIntegration, GaussNonCentralChiSquaredPolynomial, GaussianOrthogonalPolynomial,
    GaussianQuadrature, MomentBasedGaussianPolynomial, MomentProvider, MultiDimGaussianIntegration,
    TabulatedGaussLegendre, non_central_chi_squared_pdf,
};
use rustingale_math::matrix::{Matrix, determinant, inverse, transpose};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;

fn test_single<F: Fn(Real) -> Real>(quad: &GaussianQuadrature, tag: &str, f: F, expected: Real) {
    let calculated = quad.integrate(f);
    assert!(
        (calculated - expected).abs() <= 1.0e-4,
        "integrating {tag}: calculated={calculated}, expected={expected}"
    );
}

fn inv_exp(x: Real) -> Real {
    (-x).exp()
}

fn x_inv_exp(x: Real) -> Real {
    x * (-x).exp()
}

fn x_normaldistribution(x: Real) -> Real {
    x * NormalDistribution::standard().value(x)
}

fn x_x_normaldistribution(x: Real) -> Real {
    x * x * NormalDistribution::standard().value(x)
}

fn inv_cosh(x: Real) -> Real {
    1.0 / x.cosh()
}

fn x_inv_cosh(x: Real) -> Real {
    x / x.cosh()
}

fn x_x_non_central_chi_squared(x: Real) -> Real {
    x * x * non_central_chi_squared_pdf(4.0, 1.0, x)
}

fn x_sin_exp_non_central_chi_squared(x: Real) -> Real {
    x * (0.1 * x).sin() * (0.3 * x).exp() * non_central_chi_squared_pdf(1.0, 1.0, x)
}

fn test_single_jacobi(quad: &GaussianQuadrature) {
    test_single(quad, "f(x) = 1", |_| 1.0, 2.0);
    test_single(quad, "f(x) = x", |x| x, 0.0);
    test_single(quad, "f(x) = x^2", |x| x * x, 2.0 / 3.0);
    test_single(quad, "f(x) = sin(x)", Real::sin, 0.0);
    test_single(
        quad,
        "f(x) = cos(x)",
        Real::cos,
        1.0_f64.sin() - (-1.0_f64).sin(),
    );
    let normal = NormalDistribution::standard();
    let cnd = CumulativeNormalDistribution::standard();
    test_single(
        quad,
        "f(x) = Gaussian(x)",
        |x| normal.value(x),
        cnd.value(1.0) - cnd.value(-1.0),
    );
}

fn test_single_laguerre(quad: &GaussianQuadrature) {
    test_single(quad, "f(x) = exp(-x)", inv_exp, 1.0);
    test_single(quad, "f(x) = x*exp(-x)", x_inv_exp, 1.0);
    let normal = NormalDistribution::standard();
    test_single(quad, "f(x) = Gaussian(x)", |x| normal.value(x), 0.5);
}

fn test_single_tabulated<F: Fn(Real) -> Real>(f: F, tag: &str, expected: Real, tolerance: Real) {
    let orders: [Size; 4] = [6, 7, 12, 20];
    let mut quad = TabulatedGaussLegendre::default();
    for &order in &orders {
        quad.set_order(order).unwrap();
        let realised = quad.integrate(&f);
        assert!(
            (realised - expected).abs() <= tolerance,
            "integrating {tag}, order {order}: realised={realised}, expected={expected}"
        );
    }
}

struct MomentBasedGaussLaguerreMoments;

impl MomentProvider for MomentBasedGaussLaguerreMoments {
    fn moment(&self, i: Size) -> Real {
        if i == 0 {
            1.0
        } else {
            (i as Real) * self.moment(i - 1)
        }
    }

    fn w(&self, x: Real) -> Real {
        (-x).exp()
    }
}

#[test]
fn test_jacobi() {
    test_single_jacobi(GaussLegendreIntegration::new(16).unwrap().as_quadrature());
    test_single_jacobi(GaussChebyshevIntegration::new(130).unwrap().as_quadrature());
    test_single_jacobi(
        GaussChebyshev2ndIntegration::new(130)
            .unwrap()
            .as_quadrature(),
    );
    test_single_jacobi(
        GaussGegenbauerIntegration::new(50, 0.55)
            .unwrap()
            .as_quadrature(),
    );
}

#[test]
fn test_laguerre() {
    test_single_laguerre(
        GaussLaguerreIntegration::with_order(16)
            .unwrap()
            .as_quadrature(),
    );
    test_single_laguerre(
        GaussLaguerreIntegration::new(150, 0.01)
            .unwrap()
            .as_quadrature(),
    );

    test_single(
        GaussLaguerreIntegration::new(16, 1.0)
            .unwrap()
            .as_quadrature(),
        "f(x) = x*exp(-x)",
        x_inv_exp,
        1.0,
    );
    test_single(
        GaussLaguerreIntegration::new(32, 0.9)
            .unwrap()
            .as_quadrature(),
        "f(x) = x*exp(-x)",
        x_inv_exp,
        1.0,
    );
}

#[test]
fn test_laguerre_large_order() {
    for n in (184..=400).step_by(8) {
        let quad = GaussLaguerreIntegration::with_order(n).unwrap();
        let calculated = quad.integrate(inv_exp);
        assert!(
            calculated.is_finite(),
            "GaussLaguerreIntegration({n}) returned non-finite result: {calculated}"
        );
        test_single(quad.as_quadrature(), "f(x) = exp(-x)", inv_exp, 1.0);
    }
}

#[test]
fn test_hermite() {
    let normal = NormalDistribution::standard();
    test_single(
        GaussHermiteIntegration::with_order(16)
            .unwrap()
            .as_quadrature(),
        "f(x) = Gaussian(x)",
        |x| normal.value(x),
        1.0,
    );
    test_single(
        GaussHermiteIntegration::new(16, 0.5)
            .unwrap()
            .as_quadrature(),
        "f(x) = x*Gaussian(x)",
        x_normaldistribution,
        0.0,
    );
    test_single(
        GaussHermiteIntegration::new(64, 0.9)
            .unwrap()
            .as_quadrature(),
        "f(x) = x*x*Gaussian(x)",
        x_x_normaldistribution,
        1.0,
    );
}

#[test]
fn test_hyperbolic() {
    test_single(
        GaussHyperbolicIntegration::new(16).unwrap().as_quadrature(),
        "f(x) = 1/cosh(x)",
        inv_cosh,
        M_PI,
    );
    test_single(
        GaussHyperbolicIntegration::new(16).unwrap().as_quadrature(),
        "f(x) = x/cosh(x)",
        x_inv_cosh,
        0.0,
    );
}

#[test]
fn test_tabulated() {
    test_single_tabulated(|x| x, "f(x) = x", 0.0, 1.0e-13);
    test_single_tabulated(|x| x * x, "f(x) = x^2", 2.0 / 3.0, 1.0e-13);
    test_single_tabulated(|x| x * x * x, "f(x) = x^3", 0.0, 1.0e-13);
    test_single_tabulated(|x| x * x * x * x, "f(x) = x^4", 2.0 / 5.0, 1.0e-13);
}

#[test]
fn test_moment_based_gaussian_polynomial() {
    let g = GaussLaguerrePolynomial::default();
    let k = MomentBasedGaussianPolynomial::new(MomentBasedGaussLaguerreMoments);

    let tol = 1e-12;
    for i in 0..10 {
        let diff_alpha = (k.alpha(i) - g.alpha(i)).abs();
        let diff_beta = (k.beta(i) - g.beta(i)).abs();
        assert!(
            diff_alpha <= tol,
            "failed to reproduce alpha({i}): calc={}, exp={}, diff={diff_alpha}",
            k.alpha(i),
            g.alpha(i)
        );
        if i > 0 {
            assert!(
                diff_beta <= tol,
                "failed to reproduce beta({i}): calc={}, exp={}, diff={diff_beta}",
                k.beta(i),
                g.beta(i)
            );
        }
    }
}

#[test]
fn test_gauss_laguerre_cosine_polynomial() {
    let cos_poly = GaussLaguerreCosinePolynomial::new(0.2);
    let quad_cosine = GaussianQuadrature::new(16, &cos_poly).unwrap();
    test_single(&quad_cosine, "f(x) = exp(-x)", inv_exp, 1.0);
    test_single(&quad_cosine, "f(x) = x*exp(-x)", x_inv_exp, 1.0);

    let sin_poly = GaussLaguerreSinePolynomial::new(0.2);
    let quad_sine = GaussianQuadrature::new(16, &sin_poly).unwrap();
    test_single(&quad_sine, "f(x) = exp(-x)", inv_exp, 1.0);
    test_single(&quad_sine, "f(x) = x*exp(-x)", x_inv_exp, 1.0);
}

#[test]
fn test_non_central_chi_squared() {
    let poly1 = GaussNonCentralChiSquaredPolynomial::new(4.0, 1.0);
    let quad1 = GaussianQuadrature::new(2, &poly1).unwrap();
    test_single(
        &quad1,
        "f(x) = x^2 * nonCentralChiSquared(4, 1)(x)",
        x_x_non_central_chi_squared,
        37.0,
    );

    let poly2 = GaussNonCentralChiSquaredPolynomial::new(1.0, 1.0);
    let quad2 = GaussianQuadrature::new(14, &poly2).unwrap();
    test_single(
        &quad2,
        "f(x) = x * sin(0.1*x)*exp(0.3*x)*nonCentralChiSquared(1, 1)(x)",
        x_sin_exp_non_central_chi_squared,
        17.408_092,
    );
}

#[test]
fn test_non_central_chi_squared_sum_of_nodes() {
    let expected: [Real; 6] = [
        47.534_917_867_302_93,
        70.610_329_541_963_34,
        98.059_340_684_944_16,
        129.853_401_537_905_34,
        165.969_635_826_639_12,
        206.389_183_233_992_04,
    ];

    let nu = 4.0;
    let lambda = 1.0;
    let orth_poly = GaussNonCentralChiSquaredPolynomial::new(nu, lambda);
    let tol = 1e-5;

    for n in 4..10 {
        let quad = GaussianQuadrature::new(n, &orth_poly).unwrap();
        let calculated: Real = quad.x().as_slice().iter().sum();
        assert!(
            (calculated - expected[n - 4]).abs() <= tol,
            "failed to reproduce rule of sum (n={n}): calc={calculated}, exp={}",
            expected[n - 4]
        );
    }
}

/// Nodes from the recurrence in exact rational arithmetic. C++ gives
/// 100.6135 for the first one at `lambda = 176`.
#[test]
fn non_central_chi_squared_nodes_are_accurate_for_large_lambda() {
    #[rustfmt::skip]
    let cases: [(Real, [Real; 8]); 2] = [
        (0.05, [100.620458040413, 128.608946876211, 155.776217013457, 183.77473296719, 213.578659287367, 246.257810512269, 283.570381075601, 329.829846085012]),
        (2.0, [2.7683773903445, 6.21448765098576, 10.9027015268328, 16.9801247463668, 24.6725603484096, 34.3690435180614, 46.8327798832032, 64.0402912318842]),
    ];
    for (t, expected) in cases {
        // a square-root process of unit speed
        let decay = Real::exp(-t);
        let lambda = 9.0 * decay / (1.0 - decay);
        let polynomial = GaussNonCentralChiSquaredPolynomial::new(9.0, lambda);
        let quadrature = GaussianQuadrature::new(8, &polynomial).unwrap();
        let mut x = quadrature.x().as_slice().to_vec();
        x.sort_by(Real::total_cmp);
        for (x, expected) in x.iter().zip(expected) {
            assert!(
                (x / expected - 1.0).abs() < 1.0e-11,
                "{x} against {expected}"
            );
        }
        // the rule integrates the density and the mean
        let density = |x| non_central_chi_squared_pdf(9.0, lambda, x);
        assert!((quadrature.integrate(density) - 1.0).abs() < 1.0e-9);
        let mean = quadrature.integrate(|x| x * density(x));
        assert!((mean / (9.0 + lambda) - 1.0).abs() < 1.0e-9);
        assert!((polynomial.moment(1).unwrap() - 9.0 - lambda).abs() < 1.0e-12);
    }
}

#[test]
fn test_multi_dimensional_gauss_integration() {
    let normal = |x: &Array| -> Real { (-dot_product(x, x)).exp() };

    for n in 1..5 {
        let ns: Vec<Size> = (1..=n).collect();
        let quad = MultiDimGaussianIntegration::new(&ns, |ord| {
            Ok(GaussHermiteIntegration::with_order(ord)?.into_quadrature())
        })
        .unwrap();

        let tol = 1e4 * QL_EPSILON;
        let calculated = quad.integrate(normal);
        let expected = M_PI.powf(n as Real).sqrt();
        let diff = (expected - calculated).abs();
        assert!(
            diff <= tol,
            "failed multi-dim normal (n={n}): calc={calculated:.12}, exp={expected:.12}, diff={diff}"
        );
    }

    let mut rng = MersenneTwisterUniformRng::new(1234);
    let ns: [Size; 4] = [20, 28, 16, 22];
    let tols: [Real; 4] = [1e-8, 1e-6, 1e-2, 5e-2];

    for n in 1..5 {
        let mut a = Matrix::zeros(n, n);
        for i in 0..n {
            for j in 0..n {
                a[(i, j)] = if i == j {
                    (i + 1) as Real
                } else {
                    rng.next_real()
                };
            }
        }

        let big_a = &a * &transpose(&a);
        let inv_a = inverse(&big_a).unwrap();
        let det_2pi_a = determinant(&(&inv_a * M_TWOPI)).unwrap().sqrt();

        let quad = MultiDimGaussianIntegration::new(&ns[..n], |ord| {
            Ok(GaussHermiteIntegration::with_order(ord)?.into_quadrature())
        })
        .unwrap();

        let calculated = quad.integrate(|x| (-0.5 * dot_product(x, &(&big_a * x))).exp());
        let diff = (calculated - det_2pi_a).abs();
        assert!(
            diff <= tols[n - 1],
            "failed multi-dim SPD (dim={n}): calc={calculated:.12}, exp={det_2pi_a:.12}, diff={diff}, tol={}",
            tols[n - 1]
        );
    }

    let mut a = Matrix::zeros(3, 3);
    for i in 0..3 {
        for j in 0..3 {
            a[(i, j)] = if i == j {
                (i + 1) as Real
            } else {
                rng.next_real()
            };
        }
    }

    let big_a = &a * &transpose(&a);
    let inv_a = inverse(&big_a).unwrap();
    let sqrt_det_2pi_a = determinant(&(&inv_a * M_TWOPI)).unwrap().sqrt();

    let quad_high = MultiDimGaussianIntegration::new(&[22, 18, 26], |ord| {
        Ok(GaussHermiteIntegration::with_order(ord)?.into_quadrature())
    })
    .unwrap();
    let quad2 = MultiDimGaussianIntegration::new(&[2, 2, 2], |ord| {
        Ok(GaussHermiteIntegration::with_order(ord)?.into_quadrature())
    })
    .unwrap();

    for i in 0..3 {
        for j in 0..3 {
            let expected = sqrt_det_2pi_a * inv_a[(i, j)];

            let calculated =
                quad_high.integrate(|x| x[i] * x[j] * (-0.5 * dot_product(x, &(&big_a * x))).exp());
            let diff = (calculated - expected).abs();
            let tol = 1e-4;
            assert!(
                diff <= tol,
                "failed quad_high ({i},{j}): calc={calculated:.12}, exp={expected:.12}, diff={diff}"
            );

            let inv_a_t = inverse(&transpose(&a)).unwrap();
            let scaled = &inv_a_t * std::f64::consts::SQRT_2;
            let mut calculated2 = quad2.integrate(|x| {
                let f = &scaled * x;
                f[i] * f[j] * (-dot_product(x, x)).exp()
            });
            calculated2 *= determinant(&scaled).unwrap();
            let diff2 = (calculated2 - expected).abs();
            let tol2 = QL_EPSILON * 1e4;
            assert!(
                diff2 <= tol2,
                "failed quad2 ({i},{j}): calc={calculated2:.12}, exp={expected:.12}, diff={diff2}"
            );
        }
    }
}

#[test]
fn test_high_order_weights_stay_finite() {
    for n in [200, 300, 400, 500] {
        let laguerre = GaussLaguerreIntegration::with_order(n).unwrap();
        let l = laguerre.integrate(|x| (-x).exp());
        assert!(
            l.is_finite() && (l - 1.0).abs() <= 1e-12,
            "GaussLaguerre({n}): calc={l:.16}, exp=1.0"
        );

        let hermite = GaussHermiteIntegration::with_order(n).unwrap();
        let h = hermite.integrate(|x| (-x * x).exp());
        assert!(
            h.is_finite() && (h - M_PI.sqrt()).abs() <= 1e-12,
            "GaussHermite({n}): calc={h:.16}, exp={:.16}",
            M_PI.sqrt()
        );

        let hyperbolic = GaussHyperbolicIntegration::new(n).unwrap();
        let y = hyperbolic.integrate(|x| 1.0 / x.cosh());
        assert!(
            y.is_finite() && (y - M_PI).abs() <= 1e-12,
            "GaussHyperbolic({n}): calc={y:.16}, exp={M_PI:.16}"
        );
    }
}
