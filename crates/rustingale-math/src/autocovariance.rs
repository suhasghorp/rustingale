//! Convolutions, autocovariances, and autocorrelations via FFT matching
//! `ql/math/autocovariance.hpp`.

use crate::Array;
use crate::fft::FastFourierTransform;
use num_complex::Complex64;
use rustingale_core::{Real, Result, Size, ql_require};

/// Outputs double FT for a given input: `input -> FFT -> |.|^2 -> FFT -> out`.
fn double_ft(data: &[Real]) -> Result<Vec<Complex64>> {
    let n_data = data.len();
    let order = FastFourierTransform::min_order(n_data) + 1;
    let fft = FastFourierTransform::new(order)?;
    let mut ft = vec![Complex64::new(0.0, 0.0); fft.output_size()];
    fft.transform(data, &mut ft)?;

    let tmp: Vec<Real> = ft.iter().map(Complex64::norm_sqr).collect();
    ft.fill(Complex64::new(0.0, 0.0));
    fft.transform(&tmp, &mut ft)?;
    Ok(ft)
}

/// Calculates the sample mean and writes the centered sequence into `out`.
fn remove_mean_into(data: &[Real], out: &mut [Real]) -> Real {
    let mut mean = 0.0;
    for (idx, &val) in data.iter().enumerate() {
        let n = (idx + 1) as Real;
        mean = (mean * (n - 1.0) + val) / n;
    }
    for (o, &val) in out.iter_mut().zip(data.iter()) {
        *o = val - mean;
    }
    mean
}

/// Calculates the sample mean and subtracts it from `data` in place.
fn remove_mean_in_place(data: &mut [Real]) -> Real {
    let mut mean = 0.0;
    for (idx, &val) in data.iter().enumerate() {
        let n = (idx + 1) as Real;
        mean = (mean * (n - 1.0) + val) / n;
    }
    for val in data.iter_mut() {
        *val -= mean;
    }
    mean
}

/// Convolutions of the input sequence (`QuantLib::convolutions`).
///
/// Calculates $\sum_i x_i x_{i+n}$ for $n = 0, 1, \ldots, \text{max\_lag}$ via FFT.
/// Returns an [`Array`] of length `max_lag + 1`.
pub fn convolutions(data: &[Real], max_lag: Size) -> Result<Array> {
    let n_data = data.len();
    ql_require!(max_lag < n_data, "maxLag must be less than data size");

    let ft = double_ft(data)?;
    let w = 1.0 / (ft.len() as Real);
    Ok(Array::from_fn(max_lag + 1, |k| ft[k].re * w))
}

/// Alias for [`convolutions`].
pub fn convolve(data: &[Real], max_lag: Size) -> Result<Array> {
    convolutions(data, max_lag)
}

/// Unbiased auto-covariances for already centered (zero-mean) data via FFT
/// (`QuantLib::autocovariances`).
///
/// Returns an [`Array`] of length `max_lag + 1`.
pub fn autocovariances_centered(data: &[Real], max_lag: Size) -> Result<Array> {
    let n_data = data.len();
    ql_require!(
        max_lag < n_data,
        "number of covariances must be less than data size"
    );

    let ft = double_ft(data)?;
    let w1 = 1.0 / (ft.len() as Real);
    let mut w2 = n_data as Real;
    let mut out = Array::new(max_lag + 1);
    for k in 0..=max_lag {
        out[k] = ft[k].re * w1 / w2;
        w2 -= 1.0;
    }
    Ok(out)
}

/// Unbiased auto-covariances for non-centered data via FFT (`QuantLib::autocovariances`,
/// `reuse = false`).
///
/// Removes the sample mean on an internal buffer and returns `(mean, acovf)`.
pub fn autocovariances(data: &[Real], max_lag: Size) -> Result<(Real, Array)> {
    let mut tmp = vec![0.0; data.len()];
    let mean = remove_mean_into(data, &mut tmp);
    let acovf = autocovariances_centered(&tmp, max_lag)?;
    Ok((mean, acovf))
}

/// Unbiased auto-covariances for non-centered data via FFT (`QuantLib::autocovariances`,
/// `reuse = true`).
///
/// Centers `data` in place by subtracting the sample mean, then returns `(mean, acovf)`.
pub fn autocovariances_in_place(data: &mut [Real], max_lag: Size) -> Result<(Real, Array)> {
    let mean = remove_mean_in_place(data);
    let acovf = autocovariances_centered(data, max_lag)?;
    Ok((mean, acovf))
}

/// Unbiased auto-correlations for already centered (zero-mean) data via FFT
/// (`QuantLib::autocorrelations`).
///
/// The first element (index 0) is the unbiased sample variance; subsequent elements
/// $k = 1, \ldots, \text{max\_lag}$ are the lag-$k$ autocorrelations.
pub fn autocorrelations_centered(data: &[Real], max_lag: Size) -> Result<Array> {
    let n_data = data.len();
    ql_require!(
        max_lag < n_data,
        "number of correlations must be less than data size"
    );

    let ft = double_ft(data)?;
    let w1 = 1.0 / (ft.len() as Real);
    let mut w2 = n_data as Real;
    let variance = ft[0].re * w1 / w2;

    let mut out = Array::new(max_lag + 1);
    out[0] = variance * w2 / (w2 - 1.0);
    w2 -= 1.0;
    for k in 1..=max_lag {
        out[k] = ft[k].re * w1 / (variance * w2);
        w2 -= 1.0;
    }
    Ok(out)
}

/// Unbiased auto-correlations for non-centered data via FFT (`QuantLib::autocorrelations`,
/// `reuse = false`).
///
/// Removes the sample mean on an internal buffer and returns `(mean, acorf)`.
pub fn autocorrelations(data: &[Real], max_lag: Size) -> Result<(Real, Array)> {
    let mut tmp = vec![0.0; data.len()];
    let mean = remove_mean_into(data, &mut tmp);
    let acorf = autocorrelations_centered(&tmp, max_lag)?;
    Ok((mean, acorf))
}

/// Unbiased auto-correlations for non-centered data via FFT (`QuantLib::autocorrelations`,
/// `reuse = true`).
///
/// Centers `data` in place by subtracting the sample mean, then returns `(mean, acorf)`.
pub fn autocorrelations_in_place(data: &mut [Real], max_lag: Size) -> Result<(Real, Array)> {
    let mean = remove_mean_in_place(data);
    let acorf = autocorrelations_centered(data, max_lag)?;
    Ok((mean, acorf))
}
