//! Real and complex exponential, sine, and cosine integrals matching
//! `ql/math/integrals/exponentialintegrals.{hpp,cpp}`.

use num_complex::Complex64;
use rustingale_core::constants::{M_PI, M_PI_2};
use rustingale_core::{QL_EPSILON, QL_MAX_REAL, QlError, Real, Result, ql_require};

/// Euler-Mascheroni constant $\gamma$.
pub const M_EULER_MASCHERONI: Real = 0.577_215_664_901_532_9;

#[inline]
fn boost_sign(x: Real) -> Real {
    if x == 0.0 {
        0.0
    } else if x > 0.0 {
        1.0
    } else {
        -1.0
    }
}

#[inline]
fn horner(x: Real, coeffs: &[Real]) -> Real {
    let mut acc = coeffs[coeffs.len() - 1];
    for &c in coeffs[..coeffs.len() - 1].iter().rev() {
        acc = c + x * acc;
    }
    acc
}

fn helper_f(x: Real) -> Real {
    const NUM: [Real; 11] = [
        1.0,
        7.444_370_681_619_367e2,
        1.963_963_728_951_468_7e5,
        2.377_503_101_254_318_3e7,
        1.430_734_038_212_746_4e9,
        4.337_362_388_704_325e10,
        6.405_338_305_740_22e11,
        4.209_681_805_710_769_4e12,
        1.007_951_829_803_685_7e13,
        4.948_166_881_999_52e12,
        -4.947_011_686_454_159_6e11,
    ];
    const DEN: [Real; 10] = [
        1.0,
        7.464_370_681_619_277e2,
        1.978_652_470_315_839_5e5,
        2.415_356_701_651_268_5e7,
        1.474_789_521_929_854_6e9,
        4.585_951_158_477_658e10,
        7.085_013_081_495_154e11,
        5.060_844_645_934_751e12,
        1.434_685_491_715_810_2e13,
        1.115_354_935_099_142_5e13,
    ];
    let x2 = 1.0 / (x * x);
    horner(x2, &NUM) / (x * horner(x2, &DEN))
}

fn helper_g(x: Real) -> Real {
    const NUM: [Real; 11] = [
        1.0,
        8.135_952_011_516_861_5e2,
        2.352_391_816_264_782e5,
        3.125_575_707_957_787_3e7,
        2.062_975_951_467_633_5e9,
        6.830_522_054_236_25e10,
        1.090_495_284_503_627_9e12,
        7.576_645_832_578_343_5e12,
        1.810_044_874_646_645_8e13,
        6.432_916_131_430_495e12,
        -1.365_171_376_708_716_9e12,
    ];
    const DEN: [Real; 10] = [
        1.0,
        8.195_952_011_514_516e2,
        2.400_367_528_355_787_8e5,
        3.260_266_616_470_908e7,
        2.233_555_432_780_993_6e9,
        7.874_650_173_418_299e10,
        1.398_667_106_964_145_7e12,
        1.171_647_233_717_366e13,
        4.018_390_873_076_566e13,
        3.996_532_578_874_908e13,
    ];
    let x2 = 1.0 / (x * x);
    x2 * horner(x2, &NUM) / horner(x2, &DEN)
}

/// Real sine integral $\operatorname{Si}(x) = \int_0^x \frac{\sin t}{t}\,dt$
/// (`QuantLib::ExponentialIntegral::Si`).
pub fn si(x: Real) -> Real {
    const NUM: [Real; 8] = [
        1.0,
        -4.543_934_098_163_3e-2,
        1.154_572_257_510_166_8e-3,
        -1.410_185_368_213_302_5e-5,
        9.432_808_094_387_13e-8,
        -3.532_019_789_971_683_6e-10,
        7.082_402_822_748_759e-13,
        -6.053_382_120_104_225e-16,
    ];
    const DEN: [Real; 7] = [
        1.0,
        1.011_621_457_392_255_7e-2,
        4.991_751_161_697_551e-5,
        1.556_549_863_087_456_1e-7,
        3.280_675_710_557_897_3e-10,
        4.504_909_757_538_658e-13,
        3.211_070_511_937_121_7e-16,
    ];
    if x < 0.0 {
        -si(-x)
    } else if x <= 4.0 {
        let x2 = x * x;
        x * horner(x2, &NUM) / horner(x2, &DEN)
    } else {
        M_PI_2 - helper_f(x) * x.cos() - helper_g(x) * x.sin()
    }
}

/// Real cosine integral $\operatorname{Ci}(x) = -\int_x^\infty \frac{\cos t}{t}\,dt$
/// for $x \ge 0$ (`QuantLib::ExponentialIntegral::Ci`).
pub fn ci(x: Real) -> Result<Real> {
    const NUM: [Real; 7] = [
        -0.25,
        7.518_515_244_388_983e-3,
        -1.275_283_422_402_676_9e-4,
        1.052_973_638_462_391_8e-6,
        -4.688_895_081_448_48e-9,
        1.064_808_028_911_892_4e-11,
        -9.937_284_888_575_854e-15,
    ];
    const DEN: [Real; 8] = [
        1.0,
        1.159_260_568_911_073_5e-2,
        6.721_268_008_142_544e-5,
        2.555_332_770_861_296_4e-7,
        6.970_712_957_609_59e-10,
        1.385_363_527_727_786_2e-12,
        1.891_060_547_130_597_6e-15,
        1.397_596_167_313_768_6e-18,
    ];
    ql_require!(x >= 0.0, "x < 0 => Ci(x) = Ci(-x) + i*pi");
    if x <= 4.0 {
        let x2 = x * x;
        Ok(M_EULER_MASCHERONI + x.ln() + x2 * horner(x2, &NUM) / horner(x2, &DEN))
    } else {
        Ok(helper_f(x) * x.sin() - helper_g(x) * x.cos())
    }
}

const DIST: Real = 4.5;
const MAX_ERROR: Real = 5.0 * QL_EPSILON;

fn ei_with_acc(z: Complex64, acc: Complex64) -> Result<Complex64> {
    if z.re == 0.0 && z.im == 0.0 {
        return Ok(Complex64::new(-Real::INFINITY, 0.0));
    }

    let z_inf = (0.01 * QL_MAX_REAL).ln() + 100.0_f64.ln();
    ql_require!(z.re < z_inf, "argument error {z}");

    let z_asym = 2.0 - 1.035 * MAX_ERROR.ln();
    let abs_z = z.norm();

    let match_tol = |z1: Complex64, z2: Complex64| -> bool {
        let d = z1 - z2;
        d.re.abs() <= MAX_ERROR * z1.re.abs() && d.im.abs() <= MAX_ERROR * z1.im.abs()
    };

    if z.re > z_inf {
        return Ok(z.exp() / z + acc);
    }

    if abs_z > 1.1 * z_asym {
        let mut ei_val = acc + Complex64::new(0.0, boost_sign(z.im) * M_PI);
        let mut s = z.exp() / z;
        let max_i = (abs_z.floor() as usize) + 1;
        for i in 1..=max_i {
            if match_tol(ei_val + s, ei_val) {
                return Ok(ei_val + s);
            }
            ei_val += s;
            s *= (i as Real) / z;
        }
        return Err(QlError::NotConverged(format!(
            "series conversion issue for Ei({z})"
        )));
    }

    if abs_z > DIST && (z.re < 0.0 || z.im.abs() > DIST) {
        let mut ei_val = Complex64::new(0.0, 0.0);
        for k in (1..=47_usize).rev() {
            let kf = k as Real;
            ei_val =
                -Complex64::new(kf * kf, 0.0) / (Complex64::new(2.0 * kf + 1.0, 0.0) - z + ei_val);
        }
        return Ok((acc + Complex64::new(0.0, boost_sign(z.im) * M_PI))
            - z.exp() / (Complex64::new(1.0, 0.0) - z + ei_val));
    }

    let mut s = Complex64::new(0.0, 0.0);
    let mut sn = z;
    let mut nn = 1.0;

    let mut n = 2_usize;
    while n < 1000 && s + sn * nn != s {
        s += sn * nn;
        if n % 2 != 0 {
            nn += 1.0 / (2.0 * ((n / 2) as Real) + 1.0);
        }
        sn *= -z / ((2 * n) as Real);
        n += 1;
    }

    ql_require!(n < 1000, "series conversion issue for Ei({z})");

    let r = (Complex64::new(M_EULER_MASCHERONI, 0.0) + acc) + z.ln() + (0.5 * z).exp() * s;
    if z.im == 0.0 {
        Ok(Complex64::new(r.re, acc.im))
    } else {
        Ok(r)
    }
}

/// Complex exponential integral $\operatorname{Ei}(z)$
/// (`QuantLib::ExponentialIntegral::Ei`).
pub fn ei(z: Complex64) -> Result<Complex64> {
    ei_with_acc(z, Complex64::new(0.0, 0.0))
}

/// Complex exponential integral $E_1(z) = \int_z^\infty \frac{e^{-t}}{t}\,dt$
/// (`QuantLib::ExponentialIntegral::E1`).
pub fn e1(z: Complex64) -> Result<Complex64> {
    if z.im < 0.0 {
        Ok(-ei_with_acc(-z, Complex64::new(0.0, -M_PI))?)
    } else if z.im > 0.0 || z.re < 0.0 {
        Ok(-ei_with_acc(-z, Complex64::new(0.0, M_PI))?)
    } else {
        Ok(-ei(-z)?)
    }
}

/// Complex sine integral $\operatorname{Si}(z)$
/// (`QuantLib::ExponentialIntegral::Si`).
pub fn si_complex(z: Complex64) -> Result<Complex64> {
    if z.norm() <= 0.2 {
        let mut s = Complex64::new(0.0, 0.0);
        let mut nn = z;
        let mut k = 2_usize;
        while k < 100 && s != s + nn {
            s += nn;
            let kf = k as Real;
            nn *= -z * z / ((2.0 * kf - 2.0) * (2.0 * kf - 1.0) * (2.0 * kf - 1.0))
                * (2.0 * kf - 3.0);
            k += 1;
        }
        ql_require!(k < 100, "series conversion issue for Si({z})");
        Ok(s)
    } else {
        let i = Complex64::new(0.0, 1.0);
        let shift = if (z.re >= 0.0 && z.im >= 0.0) || (z.re > 0.0 && z.im < 0.0) {
            M_PI
        } else {
            -M_PI
        };
        Ok(0.5 * i * (e1(-i * z)? - e1(i * z)? - Complex64::new(0.0, shift)))
    }
}

/// Complex cosine integral $\operatorname{Ci}(z)$
/// (`QuantLib::ExponentialIntegral::Ci`).
pub fn ci_complex(z: Complex64) -> Result<Complex64> {
    let i = Complex64::new(0.0, 1.0);
    let mut acc = Complex64::new(0.0, 0.0);
    if z.re < 0.0 && z.im >= 0.0 {
        acc.im = M_PI;
    } else if z.re <= 0.0 && z.im <= 0.0 {
        acc.im = -M_PI;
    }
    Ok(-0.5 * (e1(-i * z)? + e1(i * z)?) + acc)
}

/// Namespace-style wrapper for QuantLib's `ExponentialIntegral` functions (`Si`, `Ci`, `Ei`, `E1`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Expint;

impl Expint {
    /// Real sine integral $\operatorname{Si}(x)$.
    pub fn si(x: Real) -> Real {
        si(x)
    }

    /// Real cosine integral $\operatorname{Ci}(x)$ for $x \ge 0$.
    pub fn ci(x: Real) -> Result<Real> {
        ci(x)
    }

    /// Complex sine integral $\operatorname{Si}(z)$.
    pub fn si_complex(z: Complex64) -> Result<Complex64> {
        si_complex(z)
    }

    /// Complex cosine integral $\operatorname{Ci}(z)$.
    pub fn ci_complex(z: Complex64) -> Result<Complex64> {
        ci_complex(z)
    }

    /// Complex exponential integral $\operatorname{Ei}(z)$.
    pub fn ei(z: Complex64) -> Result<Complex64> {
        ei(z)
    }

    /// Complex exponential integral $E_1(z)$.
    pub fn e1(z: Complex64) -> Result<Complex64> {
        e1(z)
    }
}
