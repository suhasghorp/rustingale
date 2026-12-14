//! Central and non-central chi-square cumulative distributions and inverse
//! matching `ql/math/distributions/chisquaredistribution.{hpp,cpp}`.

use crate::distributions::CumulativeNormalDistribution;
use crate::functions::gamma::{CumulativeGammaDistribution, GammaFunction};
use crate::functions::incomplete_gamma::incomplete_gamma_function;
use crate::randomnumbers::InverseCumulative;
use crate::solvers1d::Brent;
use rustingale_core::constants::M_PI;
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};

/// Cumulative central chi-square distribution
/// (`QuantLib::CumulativeChiSquareDistribution`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct CumulativeChiSquareDistribution {
    df: Real,
}

impl CumulativeChiSquareDistribution {
    /// Creates a cumulative chi-square distribution with `df > 0` degrees of freedom.
    pub fn new(df: Real) -> Result<Self> {
        ql_require!(
            df > 0.0,
            "degrees of freedom must be positive ({df} not allowed)"
        );
        Ok(Self { df })
    }

    /// Degrees of freedom.
    #[must_use]
    pub const fn df(&self) -> Real {
        self.df
    }

    /// Evaluates the cumulative chi-square distribution at `x`.
    pub fn try_value(&self, x: Real) -> Result<Real> {
        CumulativeGammaDistribution::new(0.5 * self.df)?.value(0.5 * x)
    }

    /// Evaluates the cumulative chi-square distribution at `x`.
    ///
    /// # Panics
    /// Panics if the underlying gamma series fails to converge.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        self.try_value(x)
            .expect("CumulativeChiSquareDistribution evaluation failed")
    }
}

/// Cumulative non-central chi-square distribution
/// (`QuantLib::NonCentralCumulativeChiSquareDistribution`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NonCentralCumulativeChiSquareDistribution {
    df: Real,
    ncp: Real,
}

impl NonCentralCumulativeChiSquareDistribution {
    /// Creates a non-central cumulative chi-square distribution with `df > 0` degrees
    /// of freedom and non-centrality parameter `ncp >= 0`.
    pub fn new(df: Real, ncp: Real) -> Result<Self> {
        ql_require!(
            df > 0.0,
            "degrees of freedom must be positive ({df} not allowed)"
        );
        ql_require!(
            ncp >= 0.0,
            "non-centrality parameter must be non-negative ({ncp} not allowed)"
        );
        Ok(Self { df, ncp })
    }

    /// Degrees of freedom.
    #[must_use]
    pub const fn df(&self) -> Real {
        self.df
    }

    /// Non-centrality parameter.
    #[must_use]
    pub const fn ncp(&self) -> Real {
        self.ncp
    }

    /// Evaluates the non-central cumulative chi-square distribution at `x`.
    #[expect(
        clippy::too_many_lines,
        reason = "Ding's and Benton-Krishnamoorthy's series side by side"
    )]
    pub fn try_value(&self, x: Real) -> Result<Real> {
        const ERR_MAX: Real = 1.0e-15;
        const ITR_MAX: Size = 10_000;
        if x <= 0.0 {
            return Ok(0.0);
        }

        let lam = 0.5 * self.ncp;
        let x2 = 0.5 * x;
        let f2 = 0.5 * self.df;

        if self.ncp == 0.0 {
            return CumulativeGammaDistribution::new(f2)?.value(x2);
        }

        let t_log = f2 * x2.ln() - x2 - GammaFunction.log_value(f2 + 1.0)?;

        // Use Benton & Krishnamoorthy (2003) central-term Poisson recurrence for large non-centrality
        // or whenever Ding's starting term would enter/approach subnormal range (t_log < -500.0),
        // avoiding subnormal precision loss and huge forward-recurrence amplification.
        if lam > 100.0 || t_log < -500.0 {
            // past 2^52 the term index overflows; C++'s series fails there too
            if lam >= 4_503_599_627_370_496.0 {
                return Err(QlError::NotConverged("non-centrality too large".into()));
            }
            #[expect(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                reason = "lam > 0 is finite"
            )]
            let m = lam.floor() as Size;
            let mf = m as Real;
            let p_m = (-lam + mf * lam.ln() - GammaFunction.log_value(mf + 1.0)?).exp();
            let mut cdf_f = incomplete_gamma_function(f2 + mf, x2, 1.0e-13, 10_000)?;
            let mut g_f =
                ((f2 + mf) * x2.ln() - x2 - GammaFunction.log_value(f2 + mf + 1.0)?).exp();
            let mut p_f = p_m;
            let mut ans = p_m * cdf_f;

            let mut cdf_b = cdf_f;
            let mut g_b = g_f;
            let mut p_b = p_m;

            for k in (m + 1)..=(m + 10_000) {
                let kf = k as Real;
                p_f *= lam / kf;
                cdf_f -= g_f;
                g_f *= x2 / (f2 + kf);
                let term = p_f * cdf_f;
                ans += term;
                if p_f <= 1.0e-16 * p_m && g_f <= 1.0e-16 {
                    break;
                }
                if k == m + 10_000 && p_f > ERR_MAX {
                    return Err(QlError::NotConverged("didn't converge".to_string()));
                }
            }

            for k in (0..m).rev() {
                let kp1 = (k + 1) as Real;
                p_b *= kp1 / lam;
                if g_b == 0.0 && (f2 + kp1 - x2).abs() < 40.0 * (x2 + 1.0).sqrt() {
                    g_b = ((f2 + kp1) * x2.ln() - x2 - GammaFunction.log_value(f2 + kp1 + 1.0)?)
                        .exp();
                } else {
                    g_b *= (f2 + kp1) / x2;
                }
                cdf_b += g_b;
                ans += p_b * cdf_b;
                if p_b <= 1.0e-16 * p_m {
                    break;
                }
            }

            return Ok(ans.clamp(0.0, 1.0));
        }

        let mut u = (-lam).exp();
        let mut v = u;
        let mut f_x_2n = self.df - x;

        let mut t = if f2 * QL_EPSILON > 0.125 && (x2 - f2).abs() < QL_EPSILON.sqrt() * f2 {
            (2.0_f64).exp() / (2.0 * M_PI * (f2 + 1.0)).sqrt()
        } else {
            t_log.exp()
        };

        let mut ans = v * t;

        let mut flag = false;
        let mut n: Size = 1;
        let mut f_2n = self.df + 2.0;
        f_x_2n += 2.0;

        let mut bound: Real;
        loop {
            if f_x_2n > 0.0 {
                flag = true;
            }
            if flag {
                bound = t * x / f_x_2n;
                if bound <= ERR_MAX || n > ITR_MAX {
                    break;
                }
            }
            u *= lam / (n as Real);
            v += u;
            t *= x / f_2n;
            ans += v * t;
            n += 1;
            f_2n += 2.0;
            f_x_2n += 2.0;
            if !flag && n > ITR_MAX {
                bound = t * x / f_x_2n;
                break;
            }
        }

        if bound > ERR_MAX {
            return Err(QlError::NotConverged("didn't converge".to_string()));
        }
        Ok(ans)
    }

    /// Evaluates the non-central cumulative chi-square distribution at `x`.
    ///
    /// # Panics
    /// Panics if the series fails to converge within 10,000 iterations.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        self.try_value(x)
            .expect("NonCentralCumulativeChiSquareDistribution didn't converge")
    }
}

/// Sankaran's normal approximation for the non-central cumulative chi-square distribution
/// (`QuantLib::NonCentralCumulativeChiSquareSankaranApprox`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct NonCentralCumulativeChiSquareSankaranApprox {
    df: Real,
    ncp: Real,
}

impl NonCentralCumulativeChiSquareSankaranApprox {
    /// Creates Sankaran's approximation with `df > 0` degrees of freedom and
    /// non-centrality parameter `ncp >= 0`.
    pub fn new(df: Real, ncp: Real) -> Result<Self> {
        ql_require!(
            df > 0.0,
            "degrees of freedom must be positive ({df} not allowed)"
        );
        ql_require!(
            ncp >= 0.0,
            "non-centrality parameter must be non-negative ({ncp} not allowed)"
        );
        Ok(Self { df, ncp })
    }

    /// Evaluates Sankaran's approximation at `x`.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        let sum1 = self.df + self.ncp;
        let sum2 = self.df + 2.0 * self.ncp;
        let sum3 = self.df + 3.0 * self.ncp;
        let h = 1.0 - 2.0 * sum1 * sum3 / (3.0 * sum2 * sum2);
        let p = sum2 / (sum1 * sum1);
        let m = (h - 1.0) * (1.0 - 3.0 * h);

        let u = ((x / sum1).powf(h) - (1.0 + h * p * (h - 1.0 - 0.5 * (2.0 - h) * m * p)))
            / (h * (2.0 * p).sqrt() * (1.0 + 0.5 * m * p));

        CumulativeNormalDistribution::standard().value(u)
    }
}

/// Inverse non-central cumulative chi-square distribution
/// (`QuantLib::InverseNonCentralCumulativeChiSquareDistribution`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct InverseNonCentralCumulativeChiSquareDistribution {
    non_central_dist: NonCentralCumulativeChiSquareDistribution,
    guess: Real,
    max_evaluations: Size,
    accuracy: Real,
}

impl InverseNonCentralCumulativeChiSquareDistribution {
    /// Creates an inverse non-central chi-square distribution with explicit solver settings
    /// (`max_evaluations`, `accuracy`).
    pub fn new(df: Real, ncp: Real, max_evaluations: Size, accuracy: Real) -> Result<Self> {
        let non_central_dist = NonCentralCumulativeChiSquareDistribution::new(df, ncp)?;
        Ok(Self {
            non_central_dist,
            guess: df + ncp,
            max_evaluations,
            accuracy,
        })
    }

    /// Creates an inverse non-central chi-square distribution with QuantLib's defaults
    /// (`max_evaluations = 10`, `accuracy = 1e-8`).
    pub fn with_defaults(df: Real, ncp: Real) -> Result<Self> {
        Self::new(df, ncp, 10, 1.0e-8)
    }

    /// Evaluates the quantile at probability `x` in `(0, 1)`.
    pub fn try_value(&self, x: Real) -> Result<Real> {
        let mut upper = self.guess;
        let mut evaluations = self.max_evaluations;
        while self.non_central_dist.try_value(upper)? < x && evaluations > 0 {
            upper *= 2.0;
            evaluations -= 1;
        }

        let mut solver = Brent::new();
        solver.set_max_evaluations(evaluations);
        let lower = if evaluations == self.max_evaluations {
            0.0
        } else {
            0.5 * upper
        };
        solver.solve_with_bracket(
            |y| self.non_central_dist.value(y) - x,
            self.accuracy,
            0.75 * upper,
            lower,
            upper,
        )
    }

    /// Evaluates the quantile at probability `x`.
    ///
    /// # Panics
    /// Panics if root finding fails to converge.
    #[must_use]
    pub fn value(&self, x: Real) -> Real {
        self.try_value(x)
            .expect("InverseNonCentralCumulativeChiSquareDistribution failed to converge")
    }
}

impl InverseCumulative for InverseNonCentralCumulativeChiSquareDistribution {
    #[inline]
    fn value(&self, x: Real) -> Real {
        Self::value(self, x)
    }
}
