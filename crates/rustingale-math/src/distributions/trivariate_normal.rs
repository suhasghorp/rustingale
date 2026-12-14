//! Trivariate cumulative normal distribution, after the routines in
//! `ql/experimental/barrieroption/perturbativebarrieroptionengine.cpp`.

use std::f64::consts::{FRAC_PI_2, PI};

use rustingale_core::{Real, Result, Size, ql_require};

use crate::distributions::{
    BivariateCumulativeNormalDistributionWe04DP, CumulativeNormalDistribution,
};

/// Absolute accuracy asked of the integral, C++'s `epsi`.
const ACCURACY: Real = 1.0e-12;

/// Below this the correlations are taken as zero or one.
const EPSILON: Real = 1.0e-14;

/// Most intervals the integral is split into, C++'s `NL`.
const MAX_INTERVALS: Size = 100;

/// Cumulative distribution of three correlated standard normal variables.
///
/// Integrates Plackett's formula (A. Genz, "Numerical computation of
/// rectangular bivariate and trivariate normal and t probabilities",
/// *Statistics and Computing* 14, 2004) with an adaptive 23-point Kronrod
/// rule, to about twelve decimal places.
///
/// C++ keeps this function (`tvtl`) private to its perturbative barrier
/// engine, with two slips in the integrand that Genz's original doesn't
/// have: the exponent takes `sqrt(h1 - r h2)` for `(h1 - r h2)^2`, and where
/// the integrand should vanish it is a half. Both are corrected here.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct TrivariateCumulativeNormalDistribution {
    r12: Real,
    r13: Real,
    r23: Real,
}

impl TrivariateCumulativeNormalDistribution {
    /// Distribution with correlations `r12`, `r13` and `r23`.
    ///
    /// # Errors
    /// Returns an error if a correlation is outside `[-1, 1]` or if the three
    /// do not make a correlation matrix.
    pub fn new(r12: Real, r13: Real, r23: Real) -> Result<Self> {
        for rho in [r12, r13, r23] {
            ql_require!(
                (-1.0..=1.0).contains(&rho),
                "correlation must be in [-1, 1] ({rho} not allowed)"
            );
        }
        let determinant = 1.0 - r12 * r12 - r13 * r13 - r23 * r23 + 2.0 * r12 * r13 * r23;
        ql_require!(
            determinant >= -1.0e-12,
            "correlations {r12}, {r13} and {r23} do not make a positive semidefinite matrix"
        );
        Ok(Self { r12, r13, r23 })
    }

    /// Evaluates $P(X_1 \le x_1, X_2 \le x_2, X_3 \le x_3)$.
    #[must_use]
    pub fn value(&self, x1: Real, x2: Real, x3: Real) -> Real {
        if x1.is_nan() || x2.is_nan() || x3.is_nan() {
            return Real::NAN;
        }
        if x1 == Real::NEG_INFINITY || x2 == Real::NEG_INFINITY || x3 == Real::NEG_INFINITY {
            return 0.0;
        }
        if x1 == Real::INFINITY {
            return bivariate(x2, x3, self.r23);
        }
        if x2 == Real::INFINITY {
            return bivariate(x1, x3, self.r13);
        }
        if x3 == Real::INFINITY {
            return bivariate(x1, x2, self.r12);
        }

        // reorder the variables for r23 to be the largest correlation
        let (mut h1, mut h2, mut h3) = (x1, x2, x3);
        let (mut r12, mut r13, mut r23) = (self.r12, self.r13, self.r23);
        if r12.abs() > r13.abs() {
            std::mem::swap(&mut h2, &mut h3);
            std::mem::swap(&mut r12, &mut r13);
        }
        if r13.abs() > r23.abs() {
            std::mem::swap(&mut h1, &mut h2);
            std::mem::swap(&mut r13, &mut r23);
        }

        let probability = if r12.abs() + r13.abs() < EPSILON {
            phi(h1) * bivariate(h2, h3, r23)
        } else if 1.0 - r23 < EPSILON {
            bivariate(h1, h2.min(h3), r12)
        } else if 1.0 + r23 < EPSILON {
            if h2 > -h3 {
                bivariate(h1, h2, r12) - bivariate(h1, -h3, r12)
            } else {
                0.0
            }
        } else {
            let (a12, a13) = (r12.asin(), r13.asin());
            let integral = integrate(|x| {
                let (r12, rr12) = sine_and_cosine_squared(a12 * x);
                let (r13, rr13) = sine_and_cosine_squared(a13 * x);
                a12 * plackett([h1, h2, h3], r13, r23, r12, rr12)
                    + a13 * plackett([h1, h3, h2], r12, r23, r13, rr13)
            });
            phi(h1) * bivariate(h2, h3, r23) + integral / (2.0 * PI)
        };
        probability.clamp(0.0, 1.0)
    }
}

fn phi(x: Real) -> Real {
    CumulativeNormalDistribution::standard().value(x)
}

/// The bivariate distribution at a correlation already checked to be in
/// `[-1, 1]`.
fn bivariate(x: Real, y: Real, rho: Real) -> Real {
    BivariateCumulativeNormalDistributionWe04DP::new(rho).map_or(Real::NAN, |d| d.value(x, y))
}

/// `(sin x, cos^2 x)`, by series for `|x|` near `pi/2` (C++ `SINCS`).
fn sine_and_cosine_squared(x: Real) -> (Real, Real) {
    let ee = (FRAC_PI_2 - x.abs()).powi(2);
    if ee < 5.0e-5 {
        (
            (1.0 - ee * (1.0 - ee / 12.0) / 2.0).copysign(x),
            ee * (1.0 - ee * (1.0 - 2.0 * ee / 15.0) / 3.0),
        )
    } else {
        let sine = x.sin();
        (sine, 1.0 - sine * sine)
    }
}

/// The integrand of Plackett's formula (C++ `PNTGND`): correlation `r` moves
/// between the first two limits, `ra` and `rb` tie them to the third, and
/// `rr = 1 - r^2`.
fn plackett([ba, bb, bc]: [Real; 3], ra: Real, rb: Real, r: Real, rr: Real) -> Real {
    let dt = rr * (rr - (ra - rb).powi(2) - 2.0 * ra * rb * (1.0 - r));
    if dt <= 0.0 {
        return 0.0;
    }
    let bt = (bc * rr + ba * (r * rb - ra) + bb * (r * ra - rb)) / dt.sqrt();
    let ft = (ba - r * bb).powi(2) / rr + bb * bb;
    if bt <= -10.0 || ft >= 100.0 {
        return 0.0;
    }
    let density = (-ft / 2.0).exp();
    if bt < 10.0 {
        density * phi(bt)
    } else {
        density
    }
}

/// Integral of `f` over `[0, 1]`, splitting the interval with the largest
/// error in two until the error is small (C++ `ADONET`).
fn integrate(f: impl Fn(Real) -> Real) -> Real {
    struct Interval {
        start: Real,
        end: Real,
        integral: Real,
        error: Real,
    }
    let rule = |start: Real, end: Real| {
        let (integral, error) = kronrod(&f, start, end);
        Interval {
            start,
            end,
            integral,
            error,
        }
    };

    let mut intervals = vec![rule(0.0, 0.5), rule(0.5, 1.0)];
    loop {
        let error = intervals.iter().map(|i| i.error * i.error).sum::<Real>();
        if 4.0 * error.sqrt() <= ACCURACY || intervals.len() >= MAX_INTERVALS {
            return intervals.iter().map(|i| i.integral).sum();
        }
        let worst = intervals
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.error.total_cmp(&b.error))
            .map_or(0, |(i, _)| i);
        let Interval { start, end, .. } = intervals[worst];
        let middle = f64::midpoint(start, end);
        intervals[worst] = rule(start, middle);
        intervals.push(rule(middle, end));
    }
}

/// Weight of the 11-point Gauss rule at the centre, then at every other
/// abscissa of [`KRONROD`] from the second.
const GAUSS_WEIGHTS: [Real; 6] = [
    0.272_925_086_777_900_7,
    0.055_668_567_116_174_49,
    0.125_580_369_464_904_8,
    0.186_290_210_927_735_2,
    0.233_193_764_591_991_4,
    0.262_804_544_510_247_8,
];

/// Weight of the 23-point Kronrod rule at the centre.
const KRONROD_CENTRE: Real = 0.136_577_794_711_118_3;

/// Positive abscissae and weights of the 23-point Kronrod rule.
const KRONROD: [(Real, Real); 11] = [
    (0.996_369_613_889_542_7, 0.009_765_441_045_961_29),
    (0.978_228_658_146_057, 0.027_156_554_682_104_43),
    (0.941_677_108_578_068_1, 0.045_829_378_564_426_71),
    (0.887_062_599_768_095_3, 0.063_097_424_750_374_84),
    (0.816_057_456_656_221_1, 0.078_664_571_932_227_64),
    (0.730_152_005_574_049_2, 0.092_953_098_596_900_74),
    (0.630_599_520_161_965_1, 0.105_872_074_481_389_4),
    (0.519_096_129_206_811_8, 0.116_739_502_461_047_2),
    (0.397_944_140_952_377_6, 0.125_158_799_100_319_5),
    (0.269_543_155_952_345, 0.131_280_684_229_805_7),
    (0.136_113_000_799_361_7, 0.135_193_572_799_884_5),
];

/// Integral of `f` over `[start, end]` by the Kronrod rule, and its distance
/// from the Gauss one (C++ `KRNRDT`).
fn kronrod(f: impl Fn(Real) -> Real, start: Real, end: Real) -> (Real, Real) {
    let half_width = (end - start) / 2.0;
    let centre = f64::midpoint(start, end);
    let at_centre = f(centre);
    let mut gauss = at_centre * GAUSS_WEIGHTS[0];
    let mut total = at_centre * KRONROD_CENTRE;
    for (j, &(abscissa, weight)) in KRONROD.iter().enumerate() {
        let t = half_width * abscissa;
        let values = f(centre - t) + f(centre + t);
        total += weight * values;
        if j % 2 == 1 {
            gauss += GAUSS_WEIGHTS[j.div_ceil(2)] * values;
        }
    }
    (half_width * total, (half_width * (total - gauss)).abs())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn distribution(r12: Real, r13: Real, r23: Real) -> TrivariateCumulativeNormalDistribution {
        TrivariateCumulativeNormalDistribution::new(r12, r13, r23).unwrap()
    }

    fn assert_close(calculated: Real, expected: Real, tolerance: Real) {
        assert!(
            (calculated - expected).abs() <= tolerance,
            "expected {expected}, calculated {calculated}"
        );
    }

    #[test]
    fn quadrature_is_exact_on_polynomials() {
        assert_close(kronrod(|_| 1.0, 0.0, 1.0).0, 1.0, 1e-14);
        let (integral, error) = kronrod(|x| x.powi(20), -1.0, 1.0);
        assert_close(integral, 2.0 / 21.0, 1e-14);
        assert_close(error, 0.0, 1e-14);
        assert_close(
            integrate(|x| (30.0 * x).cos()),
            30.0_f64.sin() / 30.0,
            1e-13,
        );
    }

    /// The probability of the negative orthant is known in closed form.
    #[test]
    fn orthant_probabilities() {
        for (r12, r13, r23) in [
            (0.5, 0.5, 0.5),
            (0.3, -0.2, 0.7),
            (-0.6, 0.1, 0.4),
            (0.9, 0.8, 0.95),
            (0.0, 0.0, 0.4),
            (0.0, 0.5, 0.0),
        ] {
            let angles: Real = [r12, r13, r23].iter().map(|r: &Real| r.asin()).sum();
            let expected = 0.125 + angles / (4.0 * PI);
            assert_close(
                distribution(r12, r13, r23).value(0.0, 0.0, 0.0),
                expected,
                1e-13,
            );
        }
    }

    /// Three times of a Brownian motion: given the middle one the others are
    /// independent, which leaves a single integral.
    #[test]
    fn markov_correlations() {
        let (a, b): (Real, Real) = (0.6, -0.8);
        let joint = distribution(a, a * b, b);
        for (x, y, z) in [(0.3, -0.5, 1.2), (-1.0, 0.4, 0.2), (2.5, 1.5, -0.7)] {
            let n = 20_000;
            let (low, step) = (-9.0, (y + 9.0) / Real::from(n));
            let expected: Real = (0..n)
                .map(|i| {
                    let m = low + (Real::from(i) + 0.5) * step;
                    let density = (-0.5 * m * m).exp() / (2.0 * PI).sqrt();
                    density
                        * phi((x - a * m) / (1.0 - a * a).sqrt())
                        * phi((z - b * m) / (1.0 - b * b).sqrt())
                        * step
                })
                .sum();
            assert_close(joint.value(x, y, z), expected, 1e-8);
        }
    }

    #[test]
    fn order_of_the_variables_does_not_matter() {
        let (x, y, z) = (0.4, -0.3, 0.9);
        let (r12, r13, r23) = (0.5, -0.2, 0.3);
        let expected = distribution(r12, r13, r23).value(x, y, z);
        assert_close(distribution(r12, r23, r13).value(y, x, z), expected, 1e-13);
        assert_close(distribution(r23, r13, r12).value(z, y, x), expected, 1e-13);
        assert_close(distribution(r13, r12, r23).value(x, z, y), expected, 1e-13);
    }

    #[test]
    fn limits() {
        let joint = distribution(0.5, 0.2, 0.3);
        let infinity = Real::INFINITY;
        assert_close(
            joint.value(infinity, 0.1, 0.2),
            bivariate(0.1, 0.2, 0.3),
            0.0,
        );
        assert_close(
            joint.value(0.1, infinity, 0.2),
            bivariate(0.1, 0.2, 0.2),
            0.0,
        );
        assert_close(
            joint.value(0.1, 0.2, infinity),
            bivariate(0.1, 0.2, 0.5),
            0.0,
        );
        assert_close(joint.value(0.1, 0.2, 12.0), bivariate(0.1, 0.2, 0.5), 1e-13);
        assert_close(joint.value(-infinity, 0.2, 0.1), 0.0, 0.0);
        assert!(joint.value(Real::NAN, 0.0, 0.0).is_nan());
        // equal and opposite variables
        assert_close(
            distribution(0.5, 0.5, 1.0).value(0.1, 0.7, 0.4),
            bivariate(0.1, 0.4, 0.5),
            1e-15,
        );
        assert_close(
            distribution(0.5, -0.5, -1.0).value(0.1, 0.7, 0.4),
            bivariate(0.1, 0.7, 0.5) - bivariate(0.1, -0.4, 0.5),
            1e-15,
        );
        assert_close(
            distribution(0.5, -0.5, -1.0).value(0.1, -0.7, 0.4),
            0.0,
            0.0,
        );
    }

    #[test]
    fn impossible_correlations() {
        assert!(TrivariateCumulativeNormalDistribution::new(1.1, 0.0, 0.0).is_err());
        assert!(TrivariateCumulativeNormalDistribution::new(Real::NAN, 0.0, 0.0).is_err());
        assert!(TrivariateCumulativeNormalDistribution::new(0.9, 0.9, -0.9).is_err());
    }
}
