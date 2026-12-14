//! Port of `reference/QuantLib/test-suite/copulas.cpp` (QuantLib v1.44),
//! plus coverage of all 13 bivariate copulas in `rustingale_math::copulas`.

use rustingale_core::{BigNatural, Real, Size};
use rustingale_math::copulas::{
    AliMikhailHaqCopula, ClaytonCopula, ClaytonCopulaRng, Copula, FarlieGumbelMorgensternCopula,
    FarlieGumbelMorgensternCopulaRng, FrankCopula, FrankCopulaRng, GalambosCopula, GaussianCopula,
    GumbelCopula, HuslerReissCopula, IndependentCopula, MarshallOlkinCopula, MaxCopula, MinCopula,
    PlackettCopula,
};
use rustingale_math::randomnumbers::MersenneTwisterUniformRng;
use rustingale_math::statistics::Sample;

const SEED: BigNatural = 42;

/// Draws from a copula random-number generator and compares the empirical
/// copula against the analytical one on a grid of the unit square.
fn check_samples<F, C>(name: &str, theta: Real, mut next_fn: F, copula: &C)
where
    F: FnMut() -> Sample<Vec<Real>>,
    C: Copula,
{
    const SAMPLES: Size = 50_000;
    const GRID_POINTS: Size = 4;
    // The empirical CDF has a standard error sqrt(p(1-p)/n) < 0.5/sqrt(samples),
    // i.e. < 0.0023 here. The tolerance is about four times that.
    const TOLERANCE: Real = 0.01;

    let mut u = Vec::with_capacity(SAMPLES);
    let mut v = Vec::with_capacity(SAMPLES);
    let mut mean_u = 0.0;
    let mut mean_v = 0.0;

    for _ in 0..SAMPLES {
        let s = next_fn();
        assert_eq!(
            s.value.len(),
            2,
            "{name}: expected a 2-dimensional sample, got {} dimensions",
            s.value.len()
        );
        let su = s.value[0];
        let sv = s.value[1];
        assert!(
            (0.0..=1.0).contains(&su) && (0.0..=1.0).contains(&sv),
            "{name} with theta = {theta}: sample ({su}, {sv}) lies outside the unit square"
        );
        u.push(su);
        v.push(sv);
        mean_u += su;
        mean_v += sv;
    }
    mean_u /= SAMPLES as Real;
    mean_v /= SAMPLES as Real;

    assert!(
        (mean_u - 0.5).abs() <= TOLERANCE && (mean_v - 0.5).abs() <= TOLERANCE,
        "{name} with theta = {theta}: non-uniform marginals (means: {mean_u}, {mean_v})"
    );

    let grid_step = 1.0 / ((GRID_POINTS + 1) as Real);

    for i in 1..=GRID_POINTS {
        for j in 1..=GRID_POINTS {
            let x = grid_step * (i as Real);
            let y = grid_step * (j as Real);
            let count = u
                .iter()
                .zip(v.iter())
                .filter(|&(&ui, &vi)| ui <= x && vi <= y)
                .count();
            let empirical = (count as Real) / (SAMPLES as Real);
            let expected = copula.value(x, y);
            assert!(
                (empirical - expected).abs() <= TOLERANCE,
                "{name} with theta = {theta}: wrong copula at ({x}, {y}): empirical={empirical}, expected={expected}"
            );
        }
    }
}

#[test]
fn test_farlie_gumbel_morgenstern_copula_rng() {
    for theta in [-1.0, -0.5, 0.0, 0.5, 1.0] {
        let mut rng =
            FarlieGumbelMorgensternCopulaRng::new(MersenneTwisterUniformRng::new(SEED), theta)
                .unwrap();
        let copula = FarlieGumbelMorgensternCopula::new(theta).unwrap();
        check_samples(
            "Farlie-Gumbel-Morgenstern copula",
            theta,
            || rng.next(),
            &copula,
        );
    }
}

#[test]
fn test_clayton_copula_rng() {
    // The conditional-inversion algorithm is only valid for positive theta.
    for theta in [0.5, 2.0, 5.0] {
        let mut rng = ClaytonCopulaRng::new(MersenneTwisterUniformRng::new(SEED), theta).unwrap();
        let copula = ClaytonCopula::new(theta).unwrap();
        check_samples("Clayton copula", theta, || rng.next(), &copula);
    }
}

#[test]
fn test_frank_copula_rng() {
    for theta in [-5.0, -1.0, 1.0, 5.0] {
        let mut rng = FrankCopulaRng::new(MersenneTwisterUniformRng::new(SEED), theta).unwrap();
        let copula = FrankCopula::new(theta).unwrap();
        check_samples("Frank copula", theta, || rng.next(), &copula);
    }
}

#[test]
fn test_all_bivariate_copulas_properties_and_bounds() {
    let copulas: Vec<(&str, Box<dyn Copula>)> = vec![
        (
            "AliMikhailHaq(0.5)",
            Box::new(AliMikhailHaqCopula::new(0.5).unwrap()),
        ),
        ("Clayton(2.0)", Box::new(ClaytonCopula::new(2.0).unwrap())),
        (
            "FGM(0.5)",
            Box::new(FarlieGumbelMorgensternCopula::new(0.5).unwrap()),
        ),
        ("Frank(3.0)", Box::new(FrankCopula::new(3.0).unwrap())),
        ("Galambos(1.5)", Box::new(GalambosCopula::new(1.5).unwrap())),
        ("Gaussian(0.6)", Box::new(GaussianCopula::new(0.6).unwrap())),
        ("Gumbel(2.0)", Box::new(GumbelCopula::new(2.0).unwrap())),
        (
            "HuslerReiss(1.5)",
            Box::new(HuslerReissCopula::new(1.5).unwrap()),
        ),
        ("Independent", Box::new(IndependentCopula::new())),
        (
            "MarshallOlkin(0.4, 0.7)",
            Box::new(MarshallOlkinCopula::new(0.4, 0.7).unwrap()),
        ),
        ("Max", Box::new(MaxCopula::new())),
        ("Min", Box::new(MinCopula::new())),
        ("Plackett(2.5)", Box::new(PlackettCopula::new(2.5).unwrap())),
    ];

    let min_c = MinCopula::new();
    let max_c = MaxCopula::new();

    for (name, c) in &copulas {
        for &u in &[0.0, 0.2, 0.5, 0.8, 1.0] {
            assert!((c.value(0.0, u) - 0.0).abs() <= 1.0e-12, "{name}(0, {u})");
            assert!((c.value(u, 0.0) - 0.0).abs() <= 1.0e-12, "{name}({u}, 0)");
            assert!((c.value(1.0, u) - u).abs() <= 1.0e-12, "{name}(1, {u})");
            assert!((c.value(u, 1.0) - u).abs() <= 1.0e-12, "{name}({u}, 1)");
        }
        for &x in &[0.1, 0.3, 0.7, 0.9] {
            for &y in &[0.1, 0.4, 0.6, 0.9] {
                let val = c.value(x, y);
                let lo = min_c.value(x, y);
                let hi = max_c.value(x, y);
                assert!(
                    val >= lo - 1.0e-12 && val <= hi + 1.0e-12,
                    "{name}({x}, {y}) = {val} outside Frechet-Hoeffding bounds [{lo}, {hi}]"
                );
            }
        }
        assert!(
            c.try_value(-0.1, 0.5).is_err(),
            "{name} should reject x < 0"
        );
        assert!(c.try_value(0.5, 1.1).is_err(), "{name} should reject y > 1");
    }
}

#[test]
fn test_copula_parameter_validation() {
    assert!(AliMikhailHaqCopula::new(-1.1).is_err());
    assert!(AliMikhailHaqCopula::new(1.1).is_err());
    assert!(ClaytonCopula::new(-1.1).is_err());
    assert!(ClaytonCopula::new(0.0).is_err());
    assert!(FarlieGumbelMorgensternCopula::new(1.5).is_err());
    assert!(FrankCopula::new(0.0).is_err());
    assert!(GalambosCopula::new(-0.1).is_err());
    assert!(GaussianCopula::new(-1.1).is_err());
    assert!(GaussianCopula::new(1.1).is_err());
    assert!(GumbelCopula::new(0.9).is_err());
    assert!(HuslerReissCopula::new(-0.1).is_err());
    assert!(MarshallOlkinCopula::new(-0.1, 0.5).is_err());
    assert!(MarshallOlkinCopula::new(0.5, -0.1).is_err());
    assert!(PlackettCopula::new(-0.1).is_err());
    assert!(PlackettCopula::new(1.0).is_err());

    assert!(ClaytonCopulaRng::new(MersenneTwisterUniformRng::new(SEED), 0.0).is_err());
    assert!(ClaytonCopulaRng::new(MersenneTwisterUniformRng::new(SEED), -1.5).is_err());
    assert!(
        FarlieGumbelMorgensternCopulaRng::new(MersenneTwisterUniformRng::new(SEED), 1.5).is_err()
    );
    assert!(FrankCopulaRng::new(MersenneTwisterUniformRng::new(SEED), 0.0).is_err());
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_copulas_are_send_sync() {
    assert_send_sync::<AliMikhailHaqCopula>();
    assert_send_sync::<ClaytonCopula>();
    assert_send_sync::<FarlieGumbelMorgensternCopula>();
    assert_send_sync::<FrankCopula>();
    assert_send_sync::<GalambosCopula>();
    assert_send_sync::<GaussianCopula>();
    assert_send_sync::<GumbelCopula>();
    assert_send_sync::<HuslerReissCopula>();
    assert_send_sync::<IndependentCopula>();
    assert_send_sync::<MarshallOlkinCopula>();
    assert_send_sync::<MaxCopula>();
    assert_send_sync::<MinCopula>();
    assert_send_sync::<PlackettCopula>();
    assert_send_sync::<ClaytonCopulaRng<MersenneTwisterUniformRng>>();
    assert_send_sync::<FarlieGumbelMorgensternCopulaRng<MersenneTwisterUniformRng>>();
    assert_send_sync::<FrankCopulaRng<MersenneTwisterUniformRng>>();
}
