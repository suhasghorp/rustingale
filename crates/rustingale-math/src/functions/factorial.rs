//! Factorial numbers calculator matching `ql/math/factorial.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use rustingale_core::{Natural, Real};

const FIRST_FACTORIALS: [Real; 28] = [
    1.0,
    1.0,
    2.0,
    6.0,
    24.0,
    120.0,
    720.0,
    5_040.0,
    40_320.0,
    362_880.0,
    3_628_800.0,
    39_916_800.0,
    479_001_600.0,
    6_227_020_800.0,
    87_178_291_200.0,
    1_307_674_368_000.0,
    20_922_789_888_000.0,
    355_687_428_096_000.0,
    6_402_373_705_728_000.0,
    121_645_100_408_832_000.0,
    2_432_902_008_176_640_000.0,
    51_090_942_171_709_440_000.0,
    1_124_000_727_777_607_680_000.0,
    25_852_016_738_884_976_640_000.0,
    620_448_401_733_239_439_360_000.0,
    15_511_210_043_330_985_984_000_000.0,
    403_291_461_126_605_635_584_000_000.0,
    10_888_869_450_418_352_160_768_000_000.0,
];

/// Factorial numbers calculator (`QuantLib::Factorial`).
///
/// Uses an exact lookup table for $n \le 27$ and falls back to
/// [`GammaFunction::log_value`] for larger $n$.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Factorial;

impl Factorial {
    /// Returns $n!$ as a floating-point value.
    pub fn get(n: Natural) -> Real {
        let idx = n as usize;
        if idx < FIRST_FACTORIALS.len() {
            FIRST_FACTORIALS[idx]
        } else {
            GammaFunction
                .log_value(Real::from(n) + 1.0)
                .map_or(Real::INFINITY, Real::exp)
        }
    }

    /// Returns $\ln(n!)$.
    pub fn ln(n: Natural) -> Real {
        let idx = n as usize;
        if idx < FIRST_FACTORIALS.len() {
            FIRST_FACTORIALS[idx].ln()
        } else {
            GammaFunction
                .log_value(Real::from(n) + 1.0)
                .unwrap_or(Real::INFINITY)
        }
    }
}
