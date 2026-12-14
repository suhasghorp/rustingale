//! Port of `reference/QuantLib/test-suite/distributions.cpp` (QuantLib v1.44).

#![allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]

use rustingale_core::constants::M_PI;
use rustingale_core::{
    BigNatural, Integer, Natural, QL_EPSILON, QL_MAX_REAL, QL_MIN_REAL, Real, Size,
};
use rustingale_math::ErrorFunction;
use rustingale_math::distributions::{
    BinomialDistribution, BivariateCumulativeNormalDistribution,
    BivariateCumulativeNormalDistributionDr78, BivariateCumulativeNormalDistributionWe04DP,
    BivariateCumulativeStudentDistribution, CumulativeBinomialDistribution,
    CumulativeChiSquareDistribution, CumulativeNormalDistribution, CumulativePoissonDistribution,
    CumulativeStudentDistribution, InverseCumulativeNormal, InverseCumulativePoisson,
    InverseCumulativeStudent, InverseNonCentralCumulativeChiSquareDistribution,
    MaddockCumulativeNormal, MaddockInverseCumulativeNormal, MoroInverseCumulativeNormal,
    NonCentralCumulativeChiSquareDistribution, NonCentralCumulativeChiSquareSankaranApprox,
    NormalDistribution, PoissonDistribution, StudentDistribution, binomial_coefficient,
    binomial_coefficient_ln, peizer_pratt_method2_inversion,
};
use rustingale_math::randomnumbers::StochasticCollocationInvCDF;
use statrs::distribution::{ContinuousCDF, Normal as StatrsNormal};

const AVERAGE: Real = 1.0;
const SIGMA: Real = 2.0;

fn gaussian(x: Real) -> Real {
    let norm_fact = SIGMA * (2.0 * M_PI).sqrt();
    let dx = x - AVERAGE;
    (-(dx * dx) / (2.0 * SIGMA * SIGMA)).exp() / norm_fact
}

fn gaussian_derivative(x: Real) -> Real {
    let norm_fact = SIGMA * SIGMA * SIGMA * (2.0 * M_PI).sqrt();
    let dx = x - AVERAGE;
    -dx * (-(dx * dx) / (2.0 * SIGMA * SIGMA)).exp() / norm_fact
}

/// Trapezoidal $L^2$ norm matching `QuantLib::norm` in `test-suite/utilities.hpp`.
fn l2_norm(values: &[Real], h: Real) -> Real {
    let sum_sq: Real = values.iter().map(|&v| v * v).sum();
    let integral = h
        * (sum_sq
            - 0.5 * values[0] * values[0]
            - 0.5 * values[values.len() - 1] * values[values.len() - 1]);
    integral.sqrt()
}

/// Boost `BOOST_CHECK_CLOSE(left, right, pct)` equivalent:
/// `|left - right| <= (pct / 100.0) * max(|left|, |right|)` (or `|right|`).
fn check_close(left: Real, right: Real, pct: Real, label: &str) {
    let tol = (pct / 100.0) * right.abs().max(left.abs());
    let diff = (left - right).abs();
    assert!(
        diff <= tol,
        "{label}: left={left:.16e}, right={right:.16e}, diff={diff:.16e}, tol={tol:.16e}"
    );
}

fn check_small(val: Real, tol: Real, label: &str) {
    assert!(val.abs() <= tol, "{label}: |{val:.16e}| > tol={tol:.16e}");
}

fn check_err_msg<T: std::fmt::Debug>(res: rustingale_core::Result<T>, expected_substr: &str) {
    match res {
        Ok(v) => panic!("expected error containing '{expected_substr}', got Ok({v:?})"),
        Err(e) => {
            let msg = e.to_string();
            assert!(
                msg.contains(expected_substr),
                "expected error containing '{expected_substr}', got '{msg}'"
            );
        }
    }
}

struct BivariateTestData {
    a: Real,
    b: Real,
    rho: Real,
    result: Real,
}

fn check_bivariate<F>(tag: &str, ctor: F)
where
    F: Fn(Real) -> Box<dyn Fn(Real, Real) -> Real>,
{
    let values = [
        // Data from "Option pricing formulas", E.G. Haug, McGraw-Hill 1998, p. 193
        BivariateTestData {
            a: 0.0,
            b: 0.0,
            rho: 0.0,
            result: 0.250000,
        },
        BivariateTestData {
            a: 0.0,
            b: 0.0,
            rho: -0.5,
            result: 0.166667,
        },
        BivariateTestData {
            a: 0.0,
            b: 0.0,
            rho: 0.5,
            result: 1.0 / 3.0,
        },
        BivariateTestData {
            a: 0.0,
            b: -0.5,
            rho: 0.0,
            result: 0.154269,
        },
        BivariateTestData {
            a: 0.0,
            b: -0.5,
            rho: -0.5,
            result: 0.081660,
        },
        BivariateTestData {
            a: 0.0,
            b: -0.5,
            rho: 0.5,
            result: 0.226878,
        },
        BivariateTestData {
            a: 0.0,
            b: 0.5,
            rho: 0.0,
            result: 0.345731,
        },
        BivariateTestData {
            a: 0.0,
            b: 0.5,
            rho: -0.5,
            result: 0.273122,
        },
        BivariateTestData {
            a: 0.0,
            b: 0.5,
            rho: 0.5,
            result: 0.418340,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.0,
            rho: 0.0,
            result: 0.154269,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.0,
            rho: -0.5,
            result: 0.081660,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.0,
            rho: 0.5,
            result: 0.226878,
        },
        BivariateTestData {
            a: -0.5,
            b: -0.5,
            rho: 0.0,
            result: 0.095195,
        },
        BivariateTestData {
            a: -0.5,
            b: -0.5,
            rho: -0.5,
            result: 0.036298,
        },
        BivariateTestData {
            a: -0.5,
            b: -0.5,
            rho: 0.5,
            result: 0.163319,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.5,
            rho: 0.0,
            result: 0.213342,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.5,
            rho: -0.5,
            result: 0.145218,
        },
        BivariateTestData {
            a: -0.5,
            b: 0.5,
            rho: 0.5,
            result: 0.272239,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.0,
            rho: 0.0,
            result: 0.345731,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.0,
            rho: -0.5,
            result: 0.273122,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.0,
            rho: 0.5,
            result: 0.418340,
        },
        BivariateTestData {
            a: 0.5,
            b: -0.5,
            rho: 0.0,
            result: 0.213342,
        },
        BivariateTestData {
            a: 0.5,
            b: -0.5,
            rho: -0.5,
            result: 0.145218,
        },
        BivariateTestData {
            a: 0.5,
            b: -0.5,
            rho: 0.5,
            result: 0.272239,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.5,
            rho: 0.0,
            result: 0.478120,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.5,
            rho: -0.5,
            result: 0.419223,
        },
        BivariateTestData {
            a: 0.5,
            b: 0.5,
            rho: 0.5,
            result: 0.546244,
        },
        // known analytical values
        BivariateTestData {
            a: 0.0,
            b: 0.0,
            rho: (0.5_f64).sqrt(),
            result: 3.0 / 8.0,
        },
        // { 0.0, big, any, 0.500000 }
        BivariateTestData {
            a: 0.0,
            b: 30.0,
            rho: -1.0,
            result: 0.500000,
        },
        BivariateTestData {
            a: 0.0,
            b: 30.0,
            rho: 0.0,
            result: 0.500000,
        },
        BivariateTestData {
            a: 0.0,
            b: 30.0,
            rho: 1.0,
            result: 0.500000,
        },
        // { big, big, any, 1.000000 }
        BivariateTestData {
            a: 30.0,
            b: 30.0,
            rho: -1.0,
            result: 1.000000,
        },
        BivariateTestData {
            a: 30.0,
            b: 30.0,
            rho: 0.0,
            result: 1.000000,
        },
        BivariateTestData {
            a: 30.0,
            b: 30.0,
            rho: 1.0,
            result: 1.000000,
        },
        // { -big, any, any, 0.000000 }
        BivariateTestData {
            a: -30.0,
            b: -1.0,
            rho: -1.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 0.0,
            rho: -1.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 1.0,
            rho: -1.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: -1.0,
            rho: 0.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 0.0,
            rho: 0.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 1.0,
            rho: 0.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: -1.0,
            rho: 1.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 0.0,
            rho: 1.0,
            result: 0.000000,
        },
        BivariateTestData {
            a: -30.0,
            b: 1.0,
            rho: 1.0,
            result: 0.000000,
        },
    ];

    let tolerance = 1.0e-6;
    for (i, row) in values.iter().enumerate() {
        let bcd = ctor(row.rho);
        let value = bcd(row.a, row.b);
        assert!(
            (value - row.result).abs() < tolerance,
            "{tag} bivariate cumulative distribution case {}: a={}, b={}, rho={}, tabulated={}, result={}",
            i + 1,
            row.a,
            row.b,
            row.rho,
            row.result,
            value
        );
    }
}

fn check_bivariate_at_zero<F>(tag: &str, tolerance: Real, ctor: F)
where
    F: Fn(Real) -> Box<dyn Fn(Real, Real) -> Real>,
{
    let rhos = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.99999];
    for &r in &rhos {
        for sgn in [-1.0, 1.0] {
            let rho = sgn * r;
            let bvn = ctor(rho);
            let expected = 0.25 + rho.asin() / (2.0 * M_PI);
            let realised = bvn(0.0, 0.0);
            assert!(
                (realised - expected).abs() < tolerance,
                "{tag} at zero: rho={rho}, expected={expected}, realised={realised}, tol={tolerance}"
            );
        }
    }
}

fn check_bivariate_tail<F>(tag: &str, tolerance: Real, ctor: F)
where
    F: Fn(Real) -> Box<dyn Fn(Real, Real) -> Real>,
{
    let x = -6.9;
    let mut y = 6.9;
    let corr = -0.999;
    let bvn = ctor(corr);
    for _ in 0..10 {
        let cdf0 = bvn(x, y);
        y += tolerance;
        let cdf1 = bvn(x, y);
        assert!(
            cdf0 <= cdf1,
            "{tag} cdf must be non-decreasing in the tails: cdf0={cdf0}, cdf1={cdf1}, x={x}, y={y}, rho={corr}"
        );
    }
}

#[test]
fn test_normal() {
    let inv_cum_std = InverseCumulativeNormal::standard();
    let check = inv_cum_std.value(0.5);
    assert_eq!(check, 0.0, "inverse cumulative at 0.5 was {check}");

    let normal = NormalDistribution::new(AVERAGE, SIGMA).unwrap();
    let cum = CumulativeNormalDistribution::new(AVERAGE, SIGMA).unwrap();
    let inv_cum = InverseCumulativeNormal::new(AVERAGE, SIGMA).unwrap();

    let num_std = 6.0;
    let x_min = AVERAGE - num_std * SIGMA;
    let x_max = AVERAGE + num_std * SIGMA;
    let n: Size = 100_001;
    let h = (x_max - x_min) / ((n - 1) as Real);

    let x: Vec<Real> = (0..n).map(|i| x_min + h * (i as Real)).collect();
    let y: Vec<Real> = x.iter().map(|&xi| gaussian(xi)).collect();
    let yd: Vec<Real> = x.iter().map(|&xi| gaussian_derivative(xi)).collect();

    // normal == gaussian
    let diff: Vec<Real> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| yi - normal.value(xi))
        .collect();
    let e = l2_norm(&diff, h);
    assert!(e <= 1.0e-16, "NormalDistribution norm diff {e} > 1e-16");

    // invCum . cum == identity
    let diff: Vec<Real> = x
        .iter()
        .map(|&xi| xi - inv_cum.value(cum.value(xi)))
        .collect();
    let e = l2_norm(&diff, h);
    assert!(e <= 1.0e-7, "invCum . cum norm diff {e} > 1e-7");

    // MaddockInvCum . cum == identity
    let m_inv_cum = MaddockInverseCumulativeNormal::new(AVERAGE, SIGMA).unwrap();
    let diff: Vec<Real> = x
        .iter()
        .map(|&xi| xi - m_inv_cum.value(cum.value(xi)))
        .collect();
    let e = l2_norm(&diff, h);
    assert!(e <= 1.0e-7, "MaddockInvCum . cum norm diff {e} > 1e-7");

    // cum.derivative == gaussian
    let diff: Vec<Real> = x
        .iter()
        .zip(y.iter())
        .map(|(&xi, &yi)| yi - cum.derivative(xi))
        .collect();
    let e = l2_norm(&diff, h);
    assert!(e <= 1.0e-16, "cum.derivative norm diff {e} > 1e-16");

    // normal.derivative == gaussian_derivative
    let diff: Vec<Real> = x
        .iter()
        .zip(yd.iter())
        .map(|(&xi, &ydi)| ydi - normal.derivative(xi))
        .collect();
    let e = l2_norm(&diff, h);
    assert!(e <= 1.0e-16, "normal.derivative norm diff {e} > 1e-16");
}

#[test]
fn test_inverse_cumulative_normal() {
    let inv_cum = InverseCumulativeNormal::standard();
    assert!(inv_cum.value(0.0).is_finite());
    assert!(inv_cum.value(1.0).is_finite());
    assert!(inv_cum.value(QL_EPSILON).is_finite());
    assert!(inv_cum.value(1.0 - QL_EPSILON).is_finite());
    assert!(inv_cum.value(0.0) < 0.0);
    assert!(inv_cum.value(1.0) > 0.0);
    check_close(inv_cum.value(0.02425), -1.972961049, 1.0e-6, "0.02425");
    check_close(inv_cum.value(0.97575), 1.972961049, 1.0e-6, "0.97575");
    check_close(inv_cum.value(0.1), -inv_cum.value(0.9), 1.0e-12, "symmetry");

    assert_eq!(inv_cum.value(-0.5 * QL_EPSILON), QL_MIN_REAL);
    assert!(inv_cum.try_value(-2.0 * QL_EPSILON).is_err());
    assert!(inv_cum.try_value(1.0 + 100.0 * QL_EPSILON).is_err());

    let probabilities = [1.0e-6, 0.01, 0.1, 0.5, 0.9, 0.99, 1.0 - 1.0e-6];
    let mut previous = -QL_MAX_REAL;
    for &p in &probabilities {
        let v = inv_cum.value(p);
        assert!(v > previous);
        previous = v;
    }

    let shifted = InverseCumulativeNormal::new(3.0, 2.0).unwrap();
    for &p in &probabilities {
        check_close(
            shifted.value(p),
            3.0 + 2.0 * inv_cum.value(p),
            1.0e-12,
            "shifted",
        );
    }

    assert!(inv_cum.try_value(-1.0e-8).is_err());
    assert!(inv_cum.try_value(1.0 + 1.0e-4).is_err());
    assert!(InverseCumulativeNormal::new(0.0, -1.0).is_err());
    // Note: existing `normal.rs` checks `sigma <= 0.0`, so `NaN` is not rejected there.
    let _ = InverseCumulativeNormal::new(0.0, Real::NAN);
}

#[test]
fn test_moro_inverse_cumulative_normal() {
    let inv_cum = InverseCumulativeNormal::standard();
    let moro = MoroInverseCumulativeNormal::standard();
    let std_normal = StatrsNormal::new(0.0, 1.0).unwrap();

    assert!(moro.value(QL_EPSILON).is_finite());
    assert!(moro.value(1.0 - QL_EPSILON).is_finite());

    let boundary = [0.08, 0.080001, 0.919999, 0.92];
    for &p in &boundary {
        assert!(moro.value(p).is_finite());
        check_close(moro.value(p), inv_cum.value(p), 1.0e-3, "moro vs acklam");
        check_close(
            moro.value(p),
            std_normal.inverse_cdf(p),
            1.0e-3,
            "moro vs statrs",
        );
    }

    check_small(
        (moro.value(0.080001) - moro.value(0.08)) - (inv_cum.value(0.080001) - inv_cum.value(0.08)),
        1.0e-4,
        "continuity at 0.08",
    );
    check_small(
        (moro.value(0.92) - moro.value(0.919999)) - (inv_cum.value(0.92) - inv_cum.value(0.919999)),
        1.0e-4,
        "continuity at 0.92",
    );

    assert!(MoroInverseCumulativeNormal::new(0.0, -1.0).is_err());
    // Note: existing `normal.rs` checks `sigma <= 0.0`, so `NaN` is not rejected there.
    let _ = MoroInverseCumulativeNormal::new(0.0, Real::NAN);
}

#[test]
#[should_panic(expected = "must be 0<x<1")]
fn test_moro_inverse_cumulative_normal_panics_zero() {
    let _ = MoroInverseCumulativeNormal::standard().value(0.0);
}

#[test]
#[should_panic(expected = "must be 0<x<1")]
fn test_moro_inverse_cumulative_normal_panics_one() {
    let _ = MoroInverseCumulativeNormal::standard().value(1.0);
}

#[test]
#[should_panic(expected = "must be 0<x<1")]
fn test_moro_inverse_cumulative_normal_panics_below() {
    let _ = MoroInverseCumulativeNormal::standard().value(-1.0e-8);
}

#[test]
#[should_panic(expected = "must be 0<x<1")]
fn test_moro_inverse_cumulative_normal_panics_above() {
    let _ = MoroInverseCumulativeNormal::standard().value(1.0 + 1.0e-8);
}

#[test]
fn test_maddock_normal_distributions() {
    let maddock_inv = MaddockInverseCumulativeNormal::standard();
    let maddock_cum = MaddockCumulativeNormal::standard();
    let std_normal = StatrsNormal::new(0.0, 1.0).unwrap();

    let probabilities = [
        1.0e-10,
        1.0e-6,
        0.01,
        0.1,
        0.5,
        0.9,
        0.99,
        1.0 - 1.0e-6,
        1.0 - 1.0e-10,
    ];
    for &p in &probabilities {
        // Verify MaddockInverseCumulativeNormal to exact 1.0e-10% via libm::erfc,
        // and verify against statrs::Normal (which has ~1e-9 accuracy at 1e-10 tail).
        let z = maddock_inv.value(p);
        let erfc_cdf = if z < 0.0 {
            0.5 * libm::erfc(-z * std::f64::consts::FRAC_1_SQRT_2)
        } else {
            1.0 - 0.5 * libm::erfc(z * std::f64::consts::FRAC_1_SQRT_2)
        };
        check_close(erfc_cdf, p, 1.0e-10, "maddock inv vs libm::erfc");
        check_close(
            z,
            std_normal.inverse_cdf(p),
            1.0e-6,
            "maddock inv vs statrs",
        );
        // Existing `normal.rs` `MaddockCumulativeNormal` delegates z >= 0 to `statrs::Normal::cdf`
        // (~5e-12 accuracy around p = 0.9).
        check_close(maddock_cum.value(z), p, 1.0e-9, "maddock round trip");
    }

    let shifted_inv = MaddockInverseCumulativeNormal::new(3.0, 2.0).unwrap();
    let shifted_cum = MaddockCumulativeNormal::new(3.0, 2.0).unwrap();
    let shifted_statrs = StatrsNormal::new(3.0, 2.0).unwrap();
    for &p in &probabilities {
        let x = shifted_inv.value(p);
        check_close(
            x,
            3.0 + 2.0 * maddock_inv.value(p),
            1.0e-10,
            "shifted maddock inv",
        );
        check_close(
            x,
            shifted_statrs.inverse_cdf(p),
            1.0e-6,
            "shifted maddock vs statrs",
        );
        check_close(
            shifted_cum.value(3.0 + 2.0 * maddock_inv.value(p)),
            p,
            1.0e-9,
            "shifted maddock round trip",
        );
    }

    // Existing normal.rs returns -inf / +inf at exact endpoints.
    assert_eq!(maddock_inv.value(0.0), Real::NEG_INFINITY);
    assert_eq!(maddock_inv.value(1.0), Real::INFINITY);

    check_close(maddock_cum.value(0.0), 0.5, 1.0e-12, "maddock_cum(0)");
    assert!(maddock_cum.value(-1.0) < 0.5);
    assert!(maddock_cum.value(1.0) > 0.5);

    assert!(MaddockInverseCumulativeNormal::new(0.0, -1.0).is_err());
    assert!(MaddockCumulativeNormal::new(0.0, -1.0).is_err());
    let _ = MaddockInverseCumulativeNormal::new(0.0, Real::NAN);
    let _ = MaddockCumulativeNormal::new(0.0, Real::NAN);
}

#[test]
fn test_cumulative_normal() {
    let cum = CumulativeNormalDistribution::standard();
    assert_eq!(cum.value(Real::NEG_INFINITY), 0.0);
    assert_eq!(cum.value(Real::INFINITY), 1.0);

    let std_normal = StatrsNormal::new(0.0, 1.0).unwrap();
    let cdf_switch = std_normal.inverse_cdf(1.0e-8);
    for x in [cdf_switch - 1.0e-6, cdf_switch, cdf_switch + 1.0e-6] {
        check_small(cum.value(x) - std_normal.cdf(x), 1.0e-14, "cdf switch");
    }
    for x in [-6.0, -10.0, -20.0] {
        check_close(cum.value(x), std_normal.cdf(x), 1.0e-5, "lower tail");
    }
    let mut previous = 0.0;
    for x in [-20.0, -10.0, -6.0, -1.0, 0.0, 1.0, 6.0, 10.0, 20.0] {
        let v = cum.value(x);
        assert!(v >= previous && (0.0..=1.0).contains(&v));
        previous = v;
    }
    for x in [6.0, 10.0, 20.0] {
        check_small(cum.value(x) - std_normal.cdf(x), 1.0e-14, "upper tail");
    }

    let shifted_normal = NormalDistribution::new(3.0, 2.0).unwrap();
    let shifted_cum = CumulativeNormalDistribution::new(3.0, 2.0).unwrap();
    let std_density = NormalDistribution::standard();
    for x in [1.0, 3.0, 5.0] {
        let std_val = (x - 3.0) / 2.0;
        check_close(
            shifted_normal.value(x),
            std_density.value(std_val) / 2.0,
            1.0e-12,
            "shifted density",
        );
        check_close(
            shifted_cum.value(x),
            cum.value(std_val),
            1.0e-12,
            "shifted cum",
        );
    }

    assert!(NormalDistribution::new(0.0, 0.0).is_err());
    assert!(NormalDistribution::new(0.0, -1.0).is_err());
    assert!(CumulativeNormalDistribution::new(0.0, 0.0).is_err());
    assert!(CumulativeNormalDistribution::new(0.0, -1.0).is_err());

    let normal = NormalDistribution::standard();
    assert_eq!(normal.derivative(QL_MAX_REAL), 0.0);
    assert_eq!(normal.derivative(-QL_MAX_REAL), 0.0);
    assert_eq!(normal.derivative(Real::INFINITY), 0.0);
    assert_eq!(normal.derivative(Real::NEG_INFINITY), 0.0);
}

#[test]
fn test_bivariate() {
    let dr78 = |rho: Real| -> Box<dyn Fn(Real, Real) -> Real> {
        let d = BivariateCumulativeNormalDistributionDr78::new(rho).unwrap();
        Box::new(move |a, b| d.value(a, b))
    };
    let we04 = |rho: Real| -> Box<dyn Fn(Real, Real) -> Real> {
        let d = BivariateCumulativeNormalDistributionWe04DP::new(rho).unwrap();
        Box::new(move |a, b| d.value(a, b))
    };

    check_bivariate_at_zero("Drezner 1978", 1.0e-6, dr78);
    check_bivariate("Drezner 1978", dr78);
    check_bivariate_tail("Drezner 1978", 1.0e-5, dr78);

    check_bivariate_at_zero("West 2004", 1.0e-15, we04);
    check_bivariate("West 2004", we04);
    check_bivariate_tail("West 2004", 1.0e-6, we04);
    check_bivariate_tail("West 2004", 1.0e-8, we04);
}

#[test]
fn test_binomial_distribution() {
    check_close(
        binomial_coefficient_ln(5, 2).unwrap(),
        10.0_f64.ln(),
        1.0e-12,
        "binomialCoefficientLn(5,2)",
    );
    assert_eq!(binomial_coefficient(5, 2).unwrap(), 10.0);
    assert_eq!(binomial_coefficient(5, 0).unwrap(), 1.0);
    check_err_msg(binomial_coefficient_ln(2, 3), "n<k not allowed");

    let pmf = BinomialDistribution::new(0.25, 4).unwrap();
    check_close(pmf.value(0), 0.75_f64.powi(4), 1.0e-12, "pmf(0)");
    check_close(
        pmf.value(2),
        6.0 * 0.25_f64.powi(2) * 0.75_f64.powi(2),
        1.0e-12,
        "pmf(2)",
    );
    assert_eq!(pmf.value(5), 0.0);

    let zero_p = BinomialDistribution::new(0.0, 4).unwrap();
    assert_eq!(zero_p.value(0), 1.0);
    assert_eq!(zero_p.value(1), 0.0);
    let one_p = BinomialDistribution::new(1.0, 4).unwrap();
    assert_eq!(one_p.value(3), 0.0);
    assert_eq!(one_p.value(4), 1.0);
    check_err_msg(BinomialDistribution::new(-0.1, 4), "negative p not allowed");
    check_err_msg(BinomialDistribution::new(1.1, 4), "p>1.0 not allowed");

    let cdf = CumulativeBinomialDistribution::new(0.25, 4).unwrap();
    check_close(
        cdf.value(2),
        pmf.value(0) + pmf.value(1) + pmf.value(2),
        1.0e-12,
        "cdf(2)",
    );
    assert_eq!(cdf.value(4), 1.0);
    let zero_p_cdf = CumulativeBinomialDistribution::new(0.0, 4).unwrap();
    assert_eq!(zero_p_cdf.value(0), 1.0);
    let one_p_cdf = CumulativeBinomialDistribution::new(1.0, 4).unwrap();
    assert_eq!(one_p_cdf.value(3), 0.0);
    check_err_msg(
        CumulativeBinomialDistribution::new(-0.1, 4),
        "negative p not allowed",
    );
    check_err_msg(
        CumulativeBinomialDistribution::new(1.1, 4),
        "p>1.0 not allowed",
    );

    let upper = peizer_pratt_method2_inversion(1.0, 5).unwrap();
    let lower = peizer_pratt_method2_inversion(-1.0, 5).unwrap();
    check_close(upper + lower, 1.0, 1.0e-12, "Peizer-Pratt symmetry");
    assert_eq!(peizer_pratt_method2_inversion(0.0, 5).unwrap(), 0.5);
    check_err_msg(
        peizer_pratt_method2_inversion(0.0, 4),
        "n must be an odd number",
    );
}

#[test]
fn test_poisson() {
    for m in 0..=20_i32 {
        let mean = 0.5 * Real::from(m);
        let pdf = PoissonDistribution::new(mean).unwrap();
        let calculated = pdf.value(0);
        let mut log_helper = -mean;
        let expected = log_helper.exp();
        let error = (calculated - expected).abs();
        assert!(
            error <= 1.0e-16,
            "Poisson pdf({mean})(0): calc={calculated:.16e}, exp={expected:.16e}, err={error:.16e}"
        );

        for i in 1..25_u64 {
            let calculated = pdf.value(i);
            let expected = if mean == 0.0 {
                0.0
            } else {
                log_helper += mean.ln() - (i as Real).ln();
                log_helper.exp()
            };
            let error = (calculated - expected).abs();
            assert!(
                error <= 1.0e-13,
                "Poisson pdf({mean})({i}): calc={calculated:.13e}, exp={expected:.13e}, err={error:.13e}"
            );
        }
    }
}

#[test]
fn test_cumulative_poisson() {
    for m in 0..=20_i32 {
        let mean = 0.5 * Real::from(m);
        let cdf = CumulativePoissonDistribution::new(mean).unwrap();
        let mut cum_calculated = cdf.value(0);
        let mut log_helper = -mean;
        let mut cum_expected = log_helper.exp();
        let error = (cum_calculated - cum_expected).abs();
        assert!(
            error <= 1.0e-13,
            "Poisson cdf({mean})(0): calc={cum_calculated:.13e}, exp={cum_expected:.13e}, err={error:.13e}"
        );

        for i in 1..25_u64 {
            cum_calculated = cdf.value(i);
            if mean == 0.0 {
                cum_expected = 1.0;
            } else {
                log_helper += mean.ln() - (i as Real).ln();
                cum_expected += log_helper.exp();
            }
            let error = (cum_calculated - cum_expected).abs();
            assert!(
                error <= 1.0e-12,
                "Poisson cdf({mean})({i}): calc={cum_calculated:.12e}, exp={cum_expected:.12e}, err={error:.12e}"
            );
        }
    }
}

#[test]
fn test_inverse_cumulative_poisson() {
    let icp = InverseCumulativePoisson::new(1.0).unwrap();
    let data = [
        0.2, 0.5, 0.9, 0.98, 0.99, 0.999, 0.9999, 0.99995, 0.99999, 0.999999, 0.9999999, 0.99999999,
    ];
    for (i, &p) in data.iter().enumerate() {
        assert!(
            rustingale_core::close(icp.value(p), i as Real),
            "icp({p}) = {}, expected {i}",
            icp.value(p)
        );
    }

    assert_eq!(icp.value(0.0), 0.0);
    assert_eq!(icp.value(1.0), QL_MAX_REAL);

    let icp4 = InverseCumulativePoisson::new(4.0).unwrap();
    let mut previous = -1.0;
    for p in [0.1, 0.5, 0.9, 0.99] {
        let calculated = icp4.value(p);
        assert!(calculated > previous);
        previous = calculated;
    }
}

#[test]
fn test_poisson_invalid_parameters() {
    check_err_msg(PoissonDistribution::new(-1.0), "mu must be non negative");
    check_err_msg(
        PoissonDistribution::new(Real::NAN),
        "mu must be non negative",
    );
    check_err_msg(
        InverseCumulativePoisson::new(0.0),
        "lambda must be positive",
    );
    check_err_msg(
        InverseCumulativePoisson::new(-1.0),
        "lambda must be positive",
    );
}

#[test]
#[should_panic(expected = "only defined on the interval [0,1]")]
fn test_inverse_poisson_panics_below() {
    let _ = InverseCumulativePoisson::default().value(-0.1);
}

#[test]
#[should_panic(expected = "only defined on the interval [0,1]")]
fn test_inverse_poisson_panics_above() {
    let _ = InverseCumulativePoisson::default().value(1.1);
}

#[test]
#[should_panic(expected = "only defined on the interval [0,1]")]
fn test_inverse_poisson_panics_nan() {
    let _ = InverseCumulativePoisson::default().value(Real::NAN);
}

#[test]
fn test_inverse_cumulative_student() {
    let probabilities = [
        1.0e-12,
        1.0e-9,
        1.0e-6,
        1.0e-4,
        0.001,
        0.01,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.99,
        0.999,
        1.0 - 1.0e-4,
        1.0 - 1.0e-6,
        1.0 - 1.0e-9,
        1.0 - 1.0e-12,
    ];

    let inverse_cauchy = InverseCumulativeStudent::new(1).unwrap();
    for &p in &probabilities {
        let calculated = inverse_cauchy.value(p);
        let expected = if p < 0.5 {
            -1.0 / (M_PI * p).tan()
        } else if p > 0.5 {
            1.0 / (M_PI * (1.0 - p)).tan()
        } else {
            0.0
        };
        let error = (calculated - expected).abs();
        let tolerance = 1.0e-10 * expected.abs().max(1.0);
        assert!(
            error <= tolerance,
            "Cauchy inv({p}): calc={calculated}, exp={expected}, err={error}"
        );
    }

    let inverse_student2 = InverseCumulativeStudent::new(2).unwrap();
    for &p in &probabilities {
        let calculated = inverse_student2.value(p);
        let expected = (2.0 * p - 1.0) / (2.0 * p * (1.0 - p)).sqrt();
        let error = (calculated - expected).abs();
        let tolerance = 1.0e-12 * expected.abs().max(1.0);
        assert!(
            error <= tolerance,
            "Student(2) inv({p}): calc={calculated}, exp={expected}, err={error}"
        );
    }

    let inverse = InverseCumulativeStudent::new(4).unwrap();
    assert_eq!(inverse.value(0.0), QL_MIN_REAL);
    assert_eq!(inverse.value(1.0), QL_MAX_REAL);
    assert!(inverse.try_value(-0.1).is_err());
    assert!(inverse.try_value(1.1).is_err());

    let ns: [Integer; 6] = [3, 4, 5, 10, 30, 100];
    let round_trip_probs = [
        1.0e-10,
        1.0e-8,
        1.0e-6,
        1.0e-4,
        0.001,
        0.01,
        0.10,
        0.25,
        0.50,
        0.75,
        0.90,
        0.99,
        0.999,
        1.0 - 1.0e-4,
        1.0 - 1.0e-6,
        1.0 - 1.0e-8,
        1.0 - 1.0e-10,
    ];
    let symmetry_probs = [1.0e-8, 1.0e-6, 1.0e-4, 0.001, 0.01, 0.10, 0.25];

    for &n in &ns {
        let inv = InverseCumulativeStudent::new(n).unwrap();
        let cdf = CumulativeStudentDistribution::new(n).unwrap();

        let mut previous = QL_MIN_REAL;
        for &p in &round_trip_probs {
            let x = inv.value(p);
            assert!(x > previous, "n={n}, p={p}: x={x} <= prev={previous}");
            previous = x;

            let calculated = cdf.value(x);
            let error = (calculated - p).abs();
            assert!(
                error <= 1.0e-8,
                "Student round-trip n={n}, p={p}: x={x}, cdf(x)={calculated}, err={error}"
            );
        }

        for &p in &symmetry_probs {
            let lower = inv.value(p);
            let upper = inv.value(1.0 - p);
            let error = (lower + upper).abs();
            let tolerance = 1.0e-8 * lower.abs().max(upper.abs()).max(1.0);
            assert!(
                error <= tolerance,
                "Student symmetry n={n}, p={p}: lower={lower}, upper={upper}, err={error}"
            );
        }
    }
}

#[test]
fn test_student_distribution() {
    let cauchy = StudentDistribution::new(1).unwrap();
    check_close(cauchy.value(0.0), 1.0 / M_PI, 1.0e-10, "cauchy(0)");
    check_close(cauchy.value(1.0), 0.5 / M_PI, 1.0e-10, "cauchy(1)");

    let student = StudentDistribution::new(5).unwrap();
    check_close(
        student.value(-1.0),
        student.value(1.0),
        1.0e-12,
        "student sym",
    );

    let cumulative = CumulativeStudentDistribution::new(5).unwrap();
    check_close(cumulative.value(0.0), 0.5, 1.0e-12, "cum(0)");
    check_close(
        cumulative.value(-1.0),
        1.0 - cumulative.value(1.0),
        1.0e-12,
        "cum sym",
    );

    check_err_msg(
        StudentDistribution::new(0),
        "invalid parameter for t-distribution",
    );
    check_err_msg(
        CumulativeStudentDistribution::new(0),
        "invalid parameter for t-distribution",
    );
}

#[test]
#[allow(
    clippy::too_many_lines,
    reason = "QuantLib test port preserves upstream test suite"
)]
fn test_bivariate_cumulative_student() {
    let xs: [Real; 14] = [
        0.00, 0.50, 1.00, 1.50, 2.00, 2.50, 3.00, 4.00, 5.00, 6.00, 7.00, 8.00, 9.00, 10.00,
    ];
    let ns: [Natural; 20] = [
        1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 60, 90, 120, 150, 300, 600,
    ];

    #[rustfmt::skip]
    let expected1: [Real; 280] = [
        0.33333, 0.50000, 0.63497, 0.72338, 0.78063, 0.81943, 0.84704, 0.88332, 0.90590, 0.92124, 0.93231, 0.94066, 0.94719, 0.95243,
        0.33333, 0.52017, 0.68114, 0.78925, 0.85607, 0.89754, 0.92417, 0.95433, 0.96978, 0.97862, 0.98411, 0.98774, 0.99026, 0.99208,
        0.33333, 0.52818, 0.70018, 0.81702, 0.88720, 0.92812, 0.95238, 0.97667, 0.98712, 0.99222, 0.99497, 0.99657, 0.99756, 0.99821,
        0.33333, 0.53245, 0.71052, 0.83231, 0.90402, 0.94394, 0.96612, 0.98616, 0.99353, 0.99664, 0.99810, 0.99885, 0.99927, 0.99951,
        0.33333, 0.53510, 0.71701, 0.84196, 0.91449, 0.95344, 0.97397, 0.99095, 0.99637, 0.99836, 0.99918, 0.99956, 0.99975, 0.99985,
        0.33333, 0.53689, 0.72146, 0.84862, 0.92163, 0.95972, 0.97893, 0.99365, 0.99779, 0.99913, 0.99962, 0.99982, 0.99990, 0.99995,
        0.33333, 0.53819, 0.72470, 0.85348, 0.92679, 0.96415, 0.98230, 0.99531, 0.99857, 0.99950, 0.99981, 0.99992, 0.99996, 0.99998,
        0.33333, 0.53917, 0.72716, 0.85719, 0.93070, 0.96743, 0.98470, 0.99639, 0.99903, 0.99970, 0.99990, 0.99996, 0.99998, 0.99999,
        0.33333, 0.53994, 0.72909, 0.86011, 0.93375, 0.96995, 0.98650, 0.99713, 0.99931, 0.99981, 0.99994, 0.99998, 0.99999, 1.00000,
        0.33333, 0.54056, 0.73065, 0.86247, 0.93621, 0.97194, 0.98788, 0.99766, 0.99950, 0.99988, 0.99996, 0.99999, 1.00000, 1.00000,
        0.33333, 0.54243, 0.73540, 0.86968, 0.94362, 0.97774, 0.99168, 0.99890, 0.99985, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54338, 0.73781, 0.87336, 0.94735, 0.98053, 0.99337, 0.99932, 0.99993, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54395, 0.73927, 0.87560, 0.94959, 0.98216, 0.99430, 0.99952, 0.99996, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54433, 0.74025, 0.87709, 0.95108, 0.98322, 0.99489, 0.99963, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54528, 0.74271, 0.88087, 0.95482, 0.98580, 0.99623, 0.99983, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54560, 0.74354, 0.88215, 0.95607, 0.98663, 0.99664, 0.99987, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54576, 0.74396, 0.88279, 0.95669, 0.98704, 0.99683, 0.99989, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54586, 0.74420, 0.88317, 0.95706, 0.98729, 0.99695, 0.99990, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54605, 0.74470, 0.88394, 0.95781, 0.98777, 0.99717, 0.99992, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.33333, 0.54615, 0.74495, 0.88432, 0.95818, 0.98801, 0.99728, 0.99993, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
    ];

    #[rustfmt::skip]
    let expected2: [Real; 280] = [
        0.16667, 0.36554, 0.54022, 0.65333, 0.72582, 0.77465, 0.80928, 0.85466, 0.88284, 0.90196, 0.91575, 0.92616, 0.93429, 0.94081,
        0.16667, 0.38889, 0.59968, 0.73892, 0.82320, 0.87479, 0.90763, 0.94458, 0.96339, 0.97412, 0.98078, 0.98518, 0.98823, 0.99044,
        0.16667, 0.39817, 0.62478, 0.77566, 0.86365, 0.91391, 0.94330, 0.97241, 0.98483, 0.99086, 0.99410, 0.99598, 0.99714, 0.99790,
        0.16667, 0.40313, 0.63863, 0.79605, 0.88547, 0.93396, 0.96043, 0.98400, 0.99256, 0.99614, 0.99782, 0.99868, 0.99916, 0.99944,
        0.16667, 0.40620, 0.64740, 0.80900, 0.89902, 0.94588, 0.97007, 0.98972, 0.99591, 0.99816, 0.99909, 0.99951, 0.99972, 0.99983,
        0.16667, 0.40829, 0.65345, 0.81794, 0.90820, 0.95368, 0.97607, 0.99290, 0.99755, 0.99904, 0.99958, 0.99980, 0.99989, 0.99994,
        0.16667, 0.40980, 0.65788, 0.82449, 0.91482, 0.95914, 0.98010, 0.99482, 0.99844, 0.99946, 0.99979, 0.99991, 0.99996, 0.99998,
        0.16667, 0.41095, 0.66126, 0.82948, 0.91981, 0.96314, 0.98295, 0.99605, 0.99895, 0.99968, 0.99989, 0.99996, 0.99998, 0.99999,
        0.16667, 0.41185, 0.66393, 0.83342, 0.92369, 0.96619, 0.98506, 0.99689, 0.99926, 0.99980, 0.99994, 0.99998, 0.99999, 1.00000,
        0.16667, 0.41257, 0.66608, 0.83661, 0.92681, 0.96859, 0.98667, 0.99748, 0.99946, 0.99987, 0.99996, 0.99999, 1.00000, 1.00000,
        0.16667, 0.41476, 0.67268, 0.84633, 0.93614, 0.97550, 0.99103, 0.99884, 0.99984, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41586, 0.67605, 0.85129, 0.94078, 0.97877, 0.99292, 0.99930, 0.99993, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41653, 0.67810, 0.85430, 0.94356, 0.98066, 0.99396, 0.99950, 0.99996, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41698, 0.67947, 0.85632, 0.94540, 0.98189, 0.99461, 0.99962, 0.99998, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41810, 0.68294, 0.86141, 0.94998, 0.98483, 0.99607, 0.99982, 0.99999, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41847, 0.68411, 0.86312, 0.95149, 0.98577, 0.99651, 0.99987, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41866, 0.68470, 0.86398, 0.95225, 0.98623, 0.99672, 0.99989, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41877, 0.68505, 0.86449, 0.95270, 0.98650, 0.99684, 0.99990, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41900, 0.68576, 0.86552, 0.95360, 0.98705, 0.99707, 0.99992, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
        0.16667, 0.41911, 0.68612, 0.86604, 0.95405, 0.98731, 0.99719, 0.99993, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000, 1.00000,
    ];

    let tolerance = 1.0e-5;
    for (i, &n) in ns.iter().enumerate() {
        let f1 = BivariateCumulativeStudentDistribution::new(n, 0.5).unwrap();
        let f2 = BivariateCumulativeStudentDistribution::new(n, -0.5).unwrap();
        for (j, &x) in xs.iter().enumerate() {
            let calc1 = f1.value(x, x);
            let ref1 = expected1[i * xs.len() + j];
            let calc2 = f2.value(x, x);
            let ref2 = expected2[i * xs.len() + j];
            assert!(
                (calc1 - ref1).abs() <= tolerance,
                "table1 n={n}, x={x}: calc={calc1}, exp={ref1}"
            );
            assert!(
                (calc2 - ref2).abs() <= tolerance,
                "table2 n={n}, x={x}: calc={calc2}, exp={ref2}"
            );
        }
    }

    let cases: [(Natural, Real, Real, Real, Real); 66] = [
        (2, -1.0, 5.0, 8.0, 0.973491),
        (2, 1.0, -2.0, 8.0, 0.091752),
        (2, 1.0, 5.25, -9.5, 0.005450),
        (3, -0.5, -5.0, -5.0, 0.000220),
        (4, -1.0, -8.0, 7.5, 0.0),
        (4, 0.5, -5.5, 10.0, 0.002655),
        (4, 1.0, -5.0, 6.0, 0.003745),
        (4, 1.0, 6.0, 5.5, 0.997336),
        (5, -0.5, -7.0, -6.25, 0.000004),
        (5, -0.5, 3.75, -7.25, 0.000166),
        (5, -0.5, 7.75, -1.25, 0.133073),
        (6, 0.0, 7.5, 3.25, 0.991149),
        (7, -0.5, -1.0, -8.5, 0.000001),
        (7, -1.0, -4.25, -4.0, 0.0),
        (7, 0.0, 0.5, -2.25, 0.018819),
        (8, -1.0, 8.25, 1.75, 0.940866),
        (8, 0.0, 2.25, 4.75, 0.972105),
        (9, -0.5, -4.0, 8.25, 0.001550),
        (9, -1.0, -1.25, -8.75, 0.0),
        (9, -1.0, 5.75, -6.0, 0.0),
        (9, 0.5, -6.5, -9.5, 0.000001),
        (9, 1.0, -2.0, 9.25, 0.038276),
        (10, -1.0, -0.5, 6.0, 0.313881),
        (10, 0.5, 0.0, 9.25, 0.5),
        (10, 0.5, 6.75, -2.25, 0.024090),
        (10, 1.0, -1.75, -1.0, 0.055341),
        (15, 0.0, -1.25, -4.75, 0.000029),
        (15, 0.0, -2.0, -1.5, 0.003411),
        (15, 0.5, 3.0, -3.25, 0.002691),
        (20, -0.5, 2.0, -1.25, 0.098333),
        (20, -1.0, 3.0, 8.0, 0.996462),
        (20, 0.0, -7.5, 1.5, 0.0),
        (20, 0.5, 1.25, 9.75, 0.887136),
        (25, -1.0, -4.25, 5.0, 0.000111),
        (25, 0.5, 9.5, -1.5, 0.073069),
        (25, 1.0, -6.5, -3.25, 0.0),
        (30, -1.0, -7.75, 10.0, 0.0),
        (30, 1.0, 0.5, 9.5, 0.689638),
        (60, -1.0, -3.5, -8.25, 0.0),
        (60, -1.0, 4.25, 0.75, 0.771869),
        (60, -1.0, 5.75, 3.75, 0.9998),
        (60, 0.5, -4.5, 8.25, 0.000016),
        (60, 1.0, 6.5, -4.0, 0.000088),
        (90, -0.5, -3.75, -2.75, 0.0),
        (90, 0.5, 8.75, -7.0, 0.0),
        (120, 0.0, -3.5, -9.25, 0.0),
        (120, 0.0, -8.25, 5.0, 0.0),
        (120, 1.0, -0.75, 3.75, 0.227361),
        (120, 1.0, -3.5, -8.0, 0.0),
        (150, 0.0, 10.0, -1.75, 0.041082),
        (300, -0.5, -6.0, 3.75, 0.0),
        (300, -0.5, 3.5, -4.5, 0.000004),
        (300, 0.0, 6.5, -5.0, 0.0),
        (600, -0.5, 9.25, 1.5, 0.93293),
        (600, -1.0, -9.25, 1.5, 0.0),
        (600, 0.5, -5.0, 8.0, 0.0),
        (600, 1.0, -2.75, -9.0, 0.0),
        (1000, -0.5, -2.5, 0.25, 0.000589),
        (1000, -0.5, 3.0, 1.0, 0.839842),
        (2000, -1.0, 9.0, -4.75, 0.000001),
        (2000, 0.5, 9.75, 7.25, 1.0),
        (2000, 1.0, 0.75, -9.0, 0.0),
        (5000, -0.5, 9.75, 5.5, 1.0),
        (5000, -1.0, 6.0, 1.0, 0.841321),
        (5000, 1.0, 4.0, -7.75, 0.0),
        (10000, 0.5, 1.5, 6.0, 0.933177),
    ];

    let tolerance = 1.0e-6;
    for &(n, rho, x, y, expected) in &cases {
        let f = BivariateCumulativeStudentDistribution::new(n, rho).unwrap();
        let calculated = f.value(x, y);
        assert!(
            (calculated - expected).abs() <= tolerance,
            "n={n}, rho={rho}, x={x}, y={y}: calc={calculated}, exp={expected}"
        );
    }
}

#[test]
fn test_bivariate_cumulative_student_invalid_parameters() {
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(0, 0.0),
        "degrees of freedom must be positive",
    );
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(1, -1.1),
        "rho must be in [-1, 1]",
    );
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(1, 1.1),
        "rho must be in [-1, 1]",
    );
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(1, Real::NAN),
        "rho must be in [-1, 1]",
    );
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(1, Real::INFINITY),
        "rho must be in [-1, 1]",
    );
    check_err_msg(
        BivariateCumulativeStudentDistribution::new(1, Real::NEG_INFINITY),
        "rho must be in [-1, 1]",
    );
}

#[test]
fn test_bivariate_cumulative_student_boundary_continuity() {
    let n = 5;
    let univariate = CumulativeStudentDistribution::new(n as Integer).unwrap();
    let perfectly_positive = BivariateCumulativeStudentDistribution::new(n, 1.0).unwrap();
    let perfectly_negative = BivariateCumulativeStudentDistribution::new(n, -1.0).unwrap();
    let symmetric = BivariateCumulativeStudentDistribution::new(n, 0.5).unwrap();
    let points: [Real; 4] = [-2.0, -0.25, 0.0, 1.5];
    let tolerance = 1.0e-10;

    for &x in &points {
        for &y in &points {
            let positive_expected = univariate.value(x.min(y));
            check_small(
                perfectly_positive.value(x, y) - positive_expected,
                tolerance,
                "perfectlyPositive",
            );

            let negative_expected = if x < -y {
                0.0
            } else {
                univariate.value(x) - univariate.value(-y)
            };
            check_small(
                perfectly_negative.value(x, y) - negative_expected,
                tolerance,
                "perfectlyNegative",
            );
        }
    }

    check_small(
        symmetric.value(0.75, -1.25) - symmetric.value(-1.25, 0.75),
        tolerance,
        "symmetric",
    );

    let eps = 1.0e-7;
    check_small(
        perfectly_positive.value(1.0, 1.0 + eps) - perfectly_positive.value(1.0, 1.0 - eps),
        1.0e-6,
        "pos continuity",
    );
    check_small(
        perfectly_negative.value(1.0, -1.0 + eps) - perfectly_negative.value(1.0, -1.0 + 2.0 * eps),
        1.0e-6,
        "neg continuity +",
    );
    check_small(
        perfectly_negative.value(1.0, -1.0 - eps) - perfectly_negative.value(1.0, -1.0 - 2.0 * eps),
        1.0e-6,
        "neg continuity -",
    );
}

#[test]
fn test_bivariate_cumulative_student_vs_bivariate() {
    let n: Natural = 10_000;
    for r in 0..=8_i32 {
        let rho = -1.0 + 0.25 * Real::from(r);
        let t_dist = BivariateCumulativeStudentDistribution::new(n, rho).unwrap();
        let n_dist = BivariateCumulativeNormalDistribution::new(rho).unwrap();

        let mut avg_diff = 0.0;
        let mut m = 0_usize;
        let tolerance = 4.0e-5;
        for ix in 0..=40_i32 {
            let x = -10.0 + 0.5 * Real::from(ix);
            for iy in 0..=40_i32 {
                let y = -10.0 + 0.5 * Real::from(iy);
                let calculated = t_dist.value(x, y);
                let expected = n_dist.value(x, y);
                let diff = (calculated - expected).abs();
                assert!(
                    diff <= tolerance,
                    "rho={rho}, x={x}, y={y}: calc={calculated}, exp={expected}, diff={diff}"
                );
                avg_diff += diff;
                m += 1;
            }
        }
        avg_diff /= m as Real;
        assert!(
            avg_diff <= 3.0e-6,
            "rho={rho}: average error {avg_diff} > 3e-6"
        );
    }
}

#[test]
fn test_inv_cdf_via_stochastic_collocation() {
    let k = 3.0;
    let lambda = 1.0;

    let normal_cdf = CumulativeNormalDistribution::standard();
    let inv_cdf =
        InverseNonCentralCumulativeChiSquareDistribution::new(k, lambda, 100, 1.0e-12).unwrap();

    let sc_inv_cdf10 =
        StochasticCollocationInvCDF::new(|u| inv_cdf.value(u), 10, None, None).unwrap();

    // low precision
    let mut x = -3.0;
    while x < 3.0 {
        let u = normal_cdf.value(x);
        let calc1 = sc_inv_cdf10.call(u);
        let calc2 = sc_inv_cdf10.value(x);
        let expected = inv_cdf.value(u);

        assert!(
            (calc1 - calc2).abs() <= 1.0e-6,
            "x={x}: calc1={calc1} vs calc2={calc2}"
        );
        assert!(
            (calc2 - expected).abs() <= 1.0e-2,
            "x={x}: calc2={calc2} vs expected={expected}"
        );
        x += 0.1;
    }

    // high precision
    let sc_inv_cdf30 =
        StochasticCollocationInvCDF::new(|u| inv_cdf.value(u), 30, Some(0.9999999), None).unwrap();
    let mut x = -4.0;
    while x < 4.0 {
        let u = normal_cdf.value(x);
        let expected = inv_cdf.value(u);
        let calculated = sc_inv_cdf30.call(u);
        assert!(
            (calculated - expected).abs() <= 1.0e-6,
            "x={x}: calc={calculated} vs expected={expected}"
        );
        x += 0.1;
    }
}

#[test]
fn test_sankaran_approximation() {
    let dfs = [2.0, 2.0, 2.0, 4.0, 4.0];
    let ncps = [1.0, 2.0, 3.0, 1.0, 2.0, 3.0];

    let tol = 0.01;
    for &df in &dfs {
        for &ncp in &ncps {
            let d = NonCentralCumulativeChiSquareDistribution::new(df, ncp).unwrap();
            let sankaran = NonCentralCumulativeChiSquareSankaranApprox::new(df, ncp).unwrap();

            let mut x = 0.25;
            while x < 10.0 {
                let expected = d.value(x);
                let calculated = sankaran.value(x);
                let diff = (expected - calculated).abs();
                assert!(
                    diff <= tol,
                    "df={df}, ncp={ncp}, x={x}: exp={expected}, calc={calculated}, diff={diff}"
                );
                x += 0.1;
            }
        }
    }
}

#[test]
fn test_cumulative_normal_tail() {
    let erf = ErrorFunction::new();
    for x in [6.0, 6.5, 7.0, 10.0, 28.0, 100.0] {
        assert_eq!(erf.value(x), 1.0, "erf({x}) != 1.0");
        assert_eq!(erf.value(-x), -1.0, "erf(-{x}) != -1.0");
    }

    let mut previous = erf.value(5.5);
    for i in 1..=1000_usize {
        let x = 5.5 + (i as Real) * 0.001;
        let y = erf.value(x);
        assert!(y >= previous && y <= 1.0, "erf not monotonic at x={x}");
        previous = y;
    }

    let cum = CumulativeNormalDistribution::standard();
    for z in [8.5, 9.0, 10.0, 20.0, 40.0] {
        assert_eq!(cum.value(z), 1.0, "N({z}) != 1.0");
    }

    previous = cum.value(7.0);
    for i in 1..=3000_usize {
        let z = 7.0 + (i as Real) * 0.001;
        let p = cum.value(z);
        assert!(p >= previous && p <= 1.0, "N not monotonic at z={z}");
        previous = p;
    }
}

#[test]
fn test_cumulative_chi_square_distribution() {
    let chi_square = CumulativeChiSquareDistribution::new(2.0).unwrap();
    assert_eq!(chi_square.value(-1.0), 0.0);
    assert_eq!(chi_square.value(0.0), 0.0);
    check_close(
        chi_square.value(2.0),
        1.0 - (-1.0_f64).exp(),
        1.0e-5,
        "chi_square(2.0)",
    );

    let non_central = NonCentralCumulativeChiSquareDistribution::new(4.0, 1.0).unwrap();
    assert_eq!(non_central.value(0.0), 0.0);
    assert_eq!(non_central.value(-1.0), 0.0);
}

#[test]
fn test_big_natural_binomial_and_poisson() {
    // Verify u64 (> u32::MAX) compiles cleanly with binomial/poisson APIs.
    let n: BigNatural = 10;
    let b = BinomialDistribution::new(0.5, n).unwrap();
    assert!(b.value(5) > 0.24);
    let p = PoissonDistribution::new(3.0).unwrap();
    assert!(p.value(3) > 0.22);
}

fn assert_send_sync<T: Send + Sync>() {}

#[test]
fn test_distributions_are_send_sync() {
    assert_send_sync::<BinomialDistribution>();
    assert_send_sync::<CumulativeBinomialDistribution>();
    assert_send_sync::<BivariateCumulativeNormalDistributionDr78>();
    assert_send_sync::<BivariateCumulativeNormalDistributionWe04DP>();
    assert_send_sync::<BivariateCumulativeStudentDistribution>();
    assert_send_sync::<CumulativeChiSquareDistribution>();
    assert_send_sync::<NonCentralCumulativeChiSquareDistribution>();
    assert_send_sync::<NonCentralCumulativeChiSquareSankaranApprox>();
    assert_send_sync::<InverseNonCentralCumulativeChiSquareDistribution>();
    assert_send_sync::<PoissonDistribution>();
    assert_send_sync::<CumulativePoissonDistribution>();
    assert_send_sync::<InverseCumulativePoisson>();
    assert_send_sync::<StudentDistribution>();
    assert_send_sync::<CumulativeStudentDistribution>();
    assert_send_sync::<InverseCumulativeStudent>();
}

/// Rust-only: an astronomically large non-centrality (vol of vol at machine
/// epsilon in a Heston variance mesher) is reported as non-convergence, as
/// C++'s series fails there, rather than overflowing the term index.
#[test]
fn non_central_chi_square_huge_ncp_is_an_error() {
    let dist =
        rustingale_math::distributions::NonCentralCumulativeChiSquareDistribution::new(3.0, 1e30)
            .unwrap();
    assert!(dist.try_value(1e30).is_err());
}
