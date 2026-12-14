//! Bivariate cumulative normal distributions matching
//! `ql/math/distributions/bivariatenormaldistribution.{hpp,cpp}`.

use crate::distributions::CumulativeNormalDistribution;
use rustingale_core::constants::M_PI;
use rustingale_core::{Real, Result, ql_require};

// ── Drezner (1978) ──────────────────────────────────────────────────────────

const DR78_X: [Real; 5] = [
    0.248_406_15,
    0.392_331_07,
    0.211_418_19,
    0.033_246_66,
    0.000_824_853_34,
];

const DR78_Y: [Real; 5] = [
    0.100_242_15,
    0.482_813_97,
    1.060_949_80,
    1.779_729_40,
    2.669_760_400_00,
];

/// Cumulative bivariate normal distribution function using Drezner's (1978) algorithm
/// (`QuantLib::BivariateCumulativeNormalDistributionDr78`).
///
/// Provides approximately six decimal places of accuracy.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BivariateCumulativeNormalDistributionDr78 {
    rho: Real,
    rho2: Real,
}

impl BivariateCumulativeNormalDistributionDr78 {
    /// Creates a bivariate cumulative normal evaluator for correlation `rho` in `[-1, 1]`.
    pub fn new(rho: Real) -> Result<Self> {
        ql_require!(rho >= -1.0, "rho must be >= -1.0 ({rho} not allowed)");
        ql_require!(rho <= 1.0, "rho must be <= 1.0 ({rho} not allowed)");
        Ok(Self {
            rho,
            rho2: rho * rho,
        })
    }

    /// Correlation parameter $\rho$.
    #[must_use]
    pub const fn rho(&self) -> Real {
        self.rho
    }

    /// Evaluates $P(X \le a, Y \le b)$ for standard normal $(X, Y)$ with correlation $\rho$.
    #[must_use]
    pub fn value(&self, a: Real, b: Real) -> Real {
        let cum_normal = CumulativeNormalDistribution::standard();
        let cum_a = cum_normal.value(a);
        let cum_b = cum_normal.value(b);
        let max_ab = cum_a.max(cum_b);
        let min_ab = cum_a.min(cum_b);

        if 1.0 - max_ab < 1.0e-15 || min_ab < 1.0e-15 {
            return min_ab;
        }

        let denom = (2.0 * (1.0 - self.rho2)).sqrt();
        let a1 = a / denom;
        let b1 = b / denom;

        if a <= 0.0 && b <= 0.0 && self.rho <= 0.0 {
            let mut sum = 0.0;
            for i in 0..5 {
                for j in 0..5 {
                    sum += DR78_X[i]
                        * DR78_X[j]
                        * (a1 * (2.0 * DR78_Y[i] - a1)
                            + b1 * (2.0 * DR78_Y[j] - b1)
                            + 2.0 * self.rho * (DR78_Y[i] - a1) * (DR78_Y[j] - b1))
                            .exp();
                }
            }
            (1.0 - self.rho2).sqrt() / M_PI * sum
        } else if a <= 0.0 && b >= 0.0 && self.rho >= 0.0 {
            let neg = Self {
                rho: -self.rho,
                rho2: self.rho2,
            };
            cum_a - neg.value(a, -b)
        } else if a >= 0.0 && b <= 0.0 && self.rho >= 0.0 {
            let neg = Self {
                rho: -self.rho,
                rho2: self.rho2,
            };
            cum_b - neg.value(-a, b)
        } else if a >= 0.0 && b >= 0.0 && self.rho <= 0.0 {
            cum_a + cum_b - 1.0 + self.value(-a, -b)
        } else if a * b * self.rho > 0.0 {
            let r_denom = (a * a - 2.0 * self.rho * a * b + b * b).sqrt();
            let sgn_a = if a > 0.0 { 1.0 } else { -1.0 };
            let sgn_b = if b > 0.0 { 1.0 } else { -1.0 };
            let rho1 = ((self.rho * a - b) * sgn_a / r_denom).clamp(-1.0, 1.0);
            let rho2 = ((self.rho * b - a) * sgn_b / r_denom).clamp(-1.0, 1.0);
            let cbnd1 = Self {
                rho: rho1,
                rho2: rho1 * rho1,
            };
            let cbnd2 = Self {
                rho: rho2,
                rho2: rho2 * rho2,
            };
            let delta = (1.0 - sgn_a * sgn_b) / 4.0;
            cbnd1.value(a, 0.0) + cbnd2.value(b, 0.0) - delta
        } else {
            // Only reachable if an input is NaN; propagate NaN without panicking.
            Real::NAN
        }
    }
}

// ── West (2004) / Genz (2004) ───────────────────────────────────────────────

// Abscissas and Weights from Abramowitz and Stegun (TabulatedGaussLegendre)
const X6: [Real; 3] = [0.238619186083197, 0.661209386466265, 0.932469514203152];
const W6: [Real; 3] = [0.467913934572691, 0.360761573048139, 0.171324492379170];

const X12: [Real; 6] = [
    0.125233408511469,
    0.367831498998180,
    0.587317954286617,
    0.769902674194305,
    0.904117256370475,
    0.981560634246719,
];
const W12: [Real; 6] = [
    0.249147045813403,
    0.233492536538355,
    0.203167426723066,
    0.160078328543346,
    0.106939325995318,
    0.047175336386512,
];

const X20: [Real; 10] = [
    0.076526521133497,
    0.227785851141645,
    0.373706088715420,
    0.510867001950827,
    0.636053680726515,
    0.746331906460151,
    0.839116971822219,
    0.912234428251326,
    0.963971927277914,
    0.993128599185095,
];
const W20: [Real; 10] = [
    0.152753387130726,
    0.149172986472604,
    0.142096109318382,
    0.131688638449177,
    0.118194531961518,
    0.101930119817240,
    0.083276741576704,
    0.062672048334109,
    0.040601429800387,
    0.017614007139152,
];

#[inline]
fn gauss_legendre_integrate<F: Fn(Real) -> Real>(abs_rho: Real, f: F) -> Real {
    let (xs, ws): (&[Real], &[Real]) = if abs_rho < 0.3 {
        (&X6, &W6)
    } else if abs_rho < 0.75 {
        (&X12, &W12)
    } else {
        (&X20, &W20)
    };
    let mut val = 0.0;
    for (&x, &w) in xs.iter().zip(ws.iter()) {
        val += w * f(x) + w * f(-x);
    }
    val
}

/// Cumulative bivariate normal distribution function using West's (2004) / Genz's (2004)
/// double-precision hybrid numerical integration algorithm
/// (`QuantLib::BivariateCumulativeNormalDistributionWe04DP`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct BivariateCumulativeNormalDistributionWe04DP {
    correlation: Real,
    cumnorm: CumulativeNormalDistribution,
}

impl BivariateCumulativeNormalDistributionWe04DP {
    /// Creates a bivariate cumulative normal evaluator for correlation `rho` in `[-1, 1]`.
    pub fn new(rho: Real) -> Result<Self> {
        ql_require!(rho >= -1.0, "rho must be >= -1.0 ({rho} not allowed)");
        ql_require!(rho <= 1.0, "rho must be <= 1.0 ({rho} not allowed)");
        Ok(Self {
            correlation: rho,
            cumnorm: CumulativeNormalDistribution::standard(),
        })
    }

    /// Correlation parameter $\rho$.
    #[must_use]
    pub const fn correlation(&self) -> Real {
        self.correlation
    }

    /// Evaluates $P(X \le x, Y \le y)$ for standard normal $(X, Y)$ with correlation $\rho$.
    #[must_use]
    pub fn value(&self, x: Real, y: Real) -> Real {
        if x.is_nan() || y.is_nan() {
            return Real::NAN;
        }
        let cum_x = self.cumnorm.value(x);
        let cum_y = self.cumnorm.value(y);
        if cum_x == 0.0 || cum_y == 0.0 {
            return 0.0;
        }
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if cum_x == 1.0 && !x.is_finite() {
            return cum_y;
        }
        #[expect(
            clippy::float_cmp,
            reason = "exact sentinel or endpoint float comparison"
        )]
        if cum_y == 1.0 && !y.is_finite() {
            return cum_x;
        }
        let abs_rho = self.correlation.abs();
        let h = -x;
        let mut k = -y;
        let mut hk = h * k;
        let mut bvn = 0.0;

        if abs_rho < 0.925 {
            if abs_rho > 0.0 {
                let asr = self.correlation.asin();
                let hs = f64::midpoint(h * h, k * k);
                bvn = gauss_legendre_integrate(abs_rho, |t| {
                    let sn = (asr * (-t + 1.0) * 0.5).sin();
                    ((sn * hk - hs) / (1.0 - sn * sn)).exp()
                });
                bvn *= asr * (0.25 / M_PI);
            }
            bvn += self.cumnorm.value(-h) * self.cumnorm.value(-k);
        } else {
            if self.correlation < 0.0 {
                k *= -1.0;
                hk *= -1.0;
            }
            if abs_rho < 1.0 {
                let ass = (1.0 - self.correlation) * (1.0 + self.correlation);
                let mut a = ass.sqrt();
                let bs = (h - k) * (h - k);
                let c = (4.0 - hk) / 8.0;
                let d = (12.0 - hk) / 16.0;
                let asr = -(bs / ass + hk) / 2.0;
                if asr > -100.0 {
                    bvn = a
                        * asr.exp()
                        * (1.0 - c * (bs - ass) * (1.0 - d * bs / 5.0) / 3.0
                            + c * d * ass * ass / 5.0);
                }
                if -hk < 100.0 {
                    let b = bs.sqrt();
                    bvn -= (-hk / 2.0).exp()
                        * 2.506_628_274_631
                        * self.cumnorm.value(-b / a)
                        * b
                        * (1.0 - c * bs * (1.0 - d * bs / 5.0) / 3.0);
                }
                a /= 2.0;
                bvn += gauss_legendre_integrate(abs_rho, |t| {
                    let mut xs = a * (-t + 1.0);
                    xs = (xs * xs).abs();
                    let rs = (1.0 - xs).sqrt();
                    let asr_inner = -(bs / xs + hk) / 2.0;
                    if asr_inner > -100.0 {
                        a * asr_inner.exp()
                            * ((-hk * (1.0 - rs) / (2.0 * (1.0 + rs))).exp() / rs
                                - (1.0 + c * xs * (1.0 + d * xs)))
                    } else {
                        0.0
                    }
                });
                bvn /= -2.0 * M_PI;
            }

            if self.correlation > 0.0 {
                bvn += self.cumnorm.value(-h.max(k));
            } else {
                bvn *= -1.0;
                if k > h {
                    // Evaluate cumnorm in the lower tail for double accuracy.
                    if h >= 0.0 {
                        bvn += self.cumnorm.value(-h) - self.cumnorm.value(-k);
                    } else {
                        bvn += self.cumnorm.value(k) - self.cumnorm.value(h);
                    }
                }
            }
        }
        bvn
    }
}

/// Default bivariate cumulative normal distribution (`QuantLib::BivariateCumulativeNormalDistribution`).
pub type BivariateCumulativeNormalDistribution = BivariateCumulativeNormalDistributionWe04DP;
