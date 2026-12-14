//! Piecewise-constant forward-rate correlation structures
//! (`ql/models/marketmodels/piecewiseconstantcorrelation.hpp` and `correlations/`).

use std::fmt;

use rustingale_core::{Real, Result, Size, Spread, Time, close, ql_require};
use rustingale_math::Matrix;
use rustingale_math::matrix_utilities::CovarianceDecomposition;

use super::curve_state::CurveState;
use super::swap_forward_mappings::coterminal_swap_zed_matrix;

use super::utilities::check_increasing_times;

/// Correlation matrices constant between consecutive `times`
/// (`QuantLib::PiecewiseConstantCorrelation`).
pub trait PiecewiseConstantCorrelation: Send + Sync + fmt::Debug {
    /// End times of the constant-correlation periods.
    fn times(&self) -> &[Time];
    /// Rate times of the forwards being correlated.
    fn rate_times(&self) -> &[Time];
    /// One correlation matrix per period.
    fn correlations(&self) -> &[Matrix];
    /// Number of correlated rates.
    fn number_of_rates(&self) -> Size;

    /// Correlation matrix of period `i`.
    ///
    /// # Panics
    /// Panics if `i` is not below `correlations().len()`.
    fn correlation(&self, i: Size) -> &Matrix {
        &self.correlations()[i]
    }
}

/// `ρ_ij = L + (1 − L) exp(−β |(T_i − t)^γ − (T_j − t)^γ|)` among the rates alive at
/// time `t` (`QuantLib::exponentialCorrelations`).
///
/// # Errors
/// Returns an error if `rate_times` is not strictly increasing and positive, or
/// `long_term_corr ∉ [0, 1]`, `beta < 0`, `gamma ∉ [0, 1]`.
pub fn exponential_correlations(
    rate_times: &[Time],
    long_term_corr: Real,
    beta: Real,
    gamma: Real,
    time: Time,
) -> Result<Matrix> {
    check_increasing_times(rate_times)?;
    ql_require!(
        (0.0..=1.0).contains(&long_term_corr),
        "Long term correlation ({long_term_corr}) outside [0;1] interval"
    );
    ql_require!(beta >= 0.0, "beta ({beta}) must be greater than zero");
    ql_require!(
        (0.0..=1.0).contains(&gamma),
        "gamma ({gamma}) outside [0;1] interval"
    );
    let n = rate_times.len() - 1;
    let mut c = Matrix::zeros(n, n);
    for i in 0..n {
        if time <= rate_times[i] {
            c[(i, i)] = 1.0;
            for j in 0..i {
                if time <= rate_times[j] {
                    let v = long_term_corr
                        + (1.0 - long_term_corr)
                            * (-beta
                                * ((rate_times[i] - time).powf(gamma)
                                    - (rate_times[j] - time).powf(gamma))
                                .abs())
                            .exp();
                    c[(i, j)] = v;
                    c[(j, i)] = v;
                }
            }
        }
    }
    Ok(c)
}

/// Time-homogeneous correlation: the matrix seen at step `k` is the top-left block of
/// the forward correlation shifted by `k` (`QuantLib::TimeHomogeneousForwardCorrelation`).
#[derive(Debug, Clone, PartialEq)]
pub struct TimeHomogeneousForwardCorrelation {
    rate_times: Vec<Time>,
    times: Vec<Time>,
    correlations: Vec<Matrix>,
}

impl TimeHomogeneousForwardCorrelation {
    /// Creates the structure from the forward correlation at time zero.
    ///
    /// # Errors
    /// Returns an error on invalid rate times or a correlation not `n × n`.
    pub fn new(fwd_correlation: &Matrix, rate_times: Vec<Time>) -> Result<Self> {
        check_increasing_times(&rate_times)?;
        ql_require!(
            rate_times.len() >= 2,
            "Rate times must contain at least two values"
        );
        let n = rate_times.len() - 1;
        ql_require!(
            n == fwd_correlation.rows() && n == fwd_correlation.columns(),
            "mismatch between number of rates ({n}) and fwdCorrelation ({}x{})",
            fwd_correlation.rows(),
            fwd_correlation.columns()
        );
        Ok(Self {
            times: rate_times[..n].to_vec(),
            correlations: Self::evolved_matrices(fwd_correlation),
            rate_times,
        })
    }

    /// Step correlations implied by a time-homogeneous forward correlation
    /// (`TimeHomogeneousForwardCorrelation::evolvedMatrices`).
    pub fn evolved_matrices(fwd_correlation: &Matrix) -> Vec<Matrix> {
        let n = fwd_correlation.rows();
        (0..n)
            .map(|k| {
                let mut m = Matrix::zeros(n, n);
                for i in k..n {
                    m[(i, i)] = 1.0;
                    for j in k..i {
                        let v = fwd_correlation[(i - k, j - k)];
                        m[(i, j)] = v;
                        m[(j, i)] = v;
                    }
                }
                m
            })
            .collect()
    }
}

impl PiecewiseConstantCorrelation for TimeHomogeneousForwardCorrelation {
    fn times(&self) -> &[Time] {
        &self.times
    }
    fn rate_times(&self) -> &[Time] {
        &self.rate_times
    }
    fn correlations(&self) -> &[Matrix] {
        &self.correlations
    }
    fn number_of_rates(&self) -> Size {
        self.rate_times.len() - 1
    }
}

/// Exponential forward correlation, time-homogeneous when `gamma == 1`
/// (`QuantLib::ExponentialForwardCorrelation`).
#[derive(Debug, Clone, PartialEq)]
pub struct ExponentialForwardCorrelation {
    rate_times: Vec<Time>,
    times: Vec<Time>,
    correlations: Vec<Matrix>,
}

impl ExponentialForwardCorrelation {
    /// Creates the structure; empty `times` means every rate time but the last.
    ///
    /// # Errors
    /// Returns an error on invalid times or parameters (see [`exponential_correlations`]).
    pub fn new(
        rate_times: Vec<Time>,
        long_term_corr: Real,
        beta: Real,
        gamma: Real,
        times: Vec<Time>,
    ) -> Result<Self> {
        ql_require!(
            rate_times.len() > 2,
            "Rate times must contain at least two values"
        );
        check_increasing_times(&rate_times)?;
        let n = rate_times.len() - 1;
        let times = if times.is_empty() {
            rate_times[..n].to_vec()
        } else {
            check_increasing_times(&times)?;
            times
        };
        let correlations = if close(gamma, 1.0) {
            ql_require!(
                times.as_slice() == &rate_times[..n],
                "corr times {times:?} must be equal to (all) rate times (but the last) {:?}",
                &rate_times[..n]
            );
            let c = exponential_correlations(&rate_times, long_term_corr, beta, 1.0, 0.0)?;
            TimeHomogeneousForwardCorrelation::evolved_matrices(&c)
        } else {
            ql_require!(
                times[times.len() - 1] <= rate_times[n],
                "last corr time {} is after next-to-last rate time {}",
                times[times.len() - 1],
                rate_times[n]
            );
            let mut prev = 0.0;
            times
                .iter()
                .map(|&t| {
                    let mid = Real::midpoint(t, prev);
                    prev = t;
                    exponential_correlations(&rate_times, long_term_corr, beta, gamma, mid)
                })
                .collect::<Result<Vec<_>>>()?
        };
        Ok(Self {
            rate_times,
            times,
            correlations,
        })
    }
}

impl PiecewiseConstantCorrelation for ExponentialForwardCorrelation {
    fn times(&self) -> &[Time] {
        &self.times
    }
    fn rate_times(&self) -> &[Time] {
        &self.rate_times
    }
    fn correlations(&self) -> &[Matrix] {
        &self.correlations
    }
    fn number_of_rates(&self) -> Size {
        self.rate_times.len() - 1
    }
}

/// Coterminal swap-rate correlations implied by forward-rate correlations
/// (`QuantLib::CotSwapFromFwdCorrelation`).
///
/// Each period's forward correlation is mapped through the coterminal swap zed matrix
/// $Z$ of `curve_state` and renormalised: $\rho_{\text{swap}} = \text{corr}(Z \rho Z^\top)$.
/// Correlations of rates that have expired by the start of a period are set to zero.
#[derive(Debug, Clone)]
pub struct CotSwapFromFwdCorrelation {
    times: Vec<Time>,
    rate_times: Vec<Time>,
    correlations: Vec<Matrix>,
}

impl CotSwapFromFwdCorrelation {
    /// Maps `fwd_corr` to swap-rate correlations on `curve_state` with a common
    /// `displacement`.
    ///
    /// # Errors
    /// Returns an error if `fwd_corr` and `curve_state` have different numbers of
    /// rates, or a mapped covariance cannot be decomposed.
    pub fn new(
        fwd_corr: &dyn PiecewiseConstantCorrelation,
        curve_state: &dyn CurveState,
        displacement: Spread,
    ) -> Result<Self> {
        let n = fwd_corr.number_of_rates();
        ql_require!(
            n == curve_state.number_of_rates(),
            "mismatch between number of rates in fwdCorr ({n}) and curveState ({})",
            curve_state.number_of_rates()
        );
        let zed = coterminal_swap_zed_matrix(curve_state, displacement);
        let zed_t = zed.transpose();
        let rate_times = curve_state.rate_times();
        let correlations = fwd_corr
            .correlations()
            .iter()
            .zip(fwd_corr.times())
            .map(|(fwd, &t)| {
                let covariance = &(&zed * fwd) * &zed_t;
                let mut swap = CovarianceDecomposition::new(&covariance)?
                    .correlation_matrix()
                    .clone();
                // zero expired rates' correlation coefficients
                for i in 0..n {
                    for (j, &rate_time) in rate_times.iter().enumerate().take(i + 1) {
                        if t > rate_time {
                            swap[(i, j)] = 0.0;
                            swap[(j, i)] = 0.0;
                        }
                    }
                }
                Ok(swap)
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(Self {
            times: fwd_corr.times().to_vec(),
            rate_times: fwd_corr.rate_times().to_vec(),
            correlations,
        })
    }
}

impl PiecewiseConstantCorrelation for CotSwapFromFwdCorrelation {
    fn times(&self) -> &[Time] {
        &self.times
    }
    fn rate_times(&self) -> &[Time] {
        &self.rate_times
    }
    fn correlations(&self) -> &[Matrix] {
        &self.correlations
    }
    fn number_of_rates(&self) -> Size {
        self.rate_times.len() - 1
    }
}
