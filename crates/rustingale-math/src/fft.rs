//! Fast Fourier Transform matching `ql/math/fastfouriertransform.hpp`.

use num_complex::Complex64;
use rustingale_core::constants::M_PI;
use rustingale_core::{Real, Result, Size, ql_require};

/// Radix-2 Fast Fourier Transform (`QuantLib::FastFourierTransform`).
///
/// Based on public domain code by Christopher Diggins, as ported in QuantLib.
///
/// # Examples
///
/// ```
/// use num_complex::Complex64;
/// use rustingale_math::FastFourierTransform;
///
/// let fft = FastFourierTransform::new(2)?;
/// let out = fft.transform_vec(&[1.0, 2.0, 3.0, 4.0])?;
/// assert_eq!(out[0], Complex64::new(10.0, 0.0));
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FastFourierTransform {
    cs: Vec<Real>,
    sn: Vec<Real>,
}

impl FastFourierTransform {
    /// Returns the minimum power-of-two order required for `input_size`.
    #[must_use]
    pub const fn min_order(input_size: Size) -> Size {
        if input_size <= 1 {
            0
        } else {
            (input_size - 1).ilog2() as Size + 1
        }
    }

    /// Constructs a radix-2 FFT planner for transform size $N = 2^{\text{order}}$.
    ///
    /// # Errors
    ///
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `order >= usize::BITS as usize`.
    pub fn new(order: Size) -> Result<Self> {
        ql_require!(
            order < usize::BITS as usize,
            "FFT order ({order}) must be less than {}",
            usize::BITS
        );
        let mut cs = vec![0.0; order];
        let mut sn = vec![0.0; order];

        if order == 0 {
            return Ok(Self { cs, sn });
        }

        let m = 1_usize << order;
        let angle = 2.0 * M_PI / (m as Real);
        cs[order - 1] = angle.cos();
        sn[order - 1] = angle.sin();
        for i in (1..order).rev() {
            cs[i - 1] = cs[i] * cs[i] - sn[i] * sn[i];
            sn[i - 1] = 2.0 * sn[i] * cs[i];
        }

        Ok(Self { cs, sn })
    }

    /// Returns the required output vector length $2^{\text{order}}$.
    pub fn output_size(&self) -> Size {
        1_usize << self.cs.len()
    }

    /// Returns the FFT order.
    pub fn order(&self) -> Size {
        self.cs.len()
    }

    /// Computes the forward FFT of `input`, writing `self.output_size()` values into `output`.
    ///
    /// Accepts either real (`&[Real]`) or complex (`&[Complex64]`) inputs. If `input.len()` is
    /// smaller than `self.output_size()`, the remaining entries are zero-padded.
    pub fn transform<T: Into<Complex64> + Copy>(
        &self,
        input: &[T],
        output: &mut [Complex64],
    ) -> Result<()> {
        self.transform_impl(input, output, false)
    }

    /// Computes the unnormalized inverse FFT of `input`, writing `self.output_size()` values
    /// into `output`.
    ///
    /// Accepts either real (`&[Real]`) or complex (`&[Complex64]`) inputs. If `input.len()` is
    /// smaller than `self.output_size()`, the remaining entries are zero-padded.
    pub fn inverse_transform<T: Into<Complex64> + Copy>(
        &self,
        input: &[T],
        output: &mut [Complex64],
    ) -> Result<()> {
        self.transform_impl(input, output, true)
    }

    /// Convenience method allocating and returning the forward FFT output vector.
    pub fn transform_vec<T: Into<Complex64> + Copy>(&self, input: &[T]) -> Result<Vec<Complex64>> {
        let mut out = vec![Complex64::new(0.0, 0.0); self.output_size()];
        self.transform(input, &mut out)?;
        Ok(out)
    }

    /// Convenience method allocating and returning the unnormalized inverse FFT output vector.
    pub fn inverse_transform_vec<T: Into<Complex64> + Copy>(
        &self,
        input: &[T],
    ) -> Result<Vec<Complex64>> {
        let mut out = vec![Complex64::new(0.0, 0.0); self.output_size()];
        self.inverse_transform(input, &mut out)?;
        Ok(out)
    }

    fn transform_impl<T: Into<Complex64> + Copy>(
        &self,
        input: &[T],
        output: &mut [Complex64],
        inverse: bool,
    ) -> Result<()> {
        let order = self.cs.len();
        let n = 1_usize << order;

        ql_require!(input.len() <= n, "FFT order is too small");
        ql_require!(output.len() >= n, "FFT output buffer is too small");

        output[..n].fill(Complex64::new(0.0, 0.0));
        for (i, &val) in input.iter().enumerate() {
            output[Self::bit_reverse(i, order)] = val.into();
        }

        for s in 1..=order {
            let m = 1_usize << s;
            let half_m = m / 2;
            let mut w = Complex64::new(1.0, 0.0);
            let wm = Complex64::new(
                self.cs[s - 1],
                if inverse {
                    self.sn[s - 1]
                } else {
                    -self.sn[s - 1]
                },
            );
            for j in 0..half_m {
                let mut k = j;
                while k < n {
                    let t = w * output[k + half_m];
                    let u = output[k];
                    output[k] = u + t;
                    output[k + half_m] = u - t;
                    k += m;
                }
                w *= wm;
            }
        }

        Ok(())
    }

    #[inline]
    fn bit_reverse(x: Size, order: Size) -> Size {
        if order == 0 {
            0
        } else {
            x.reverse_bits() >> (usize::BITS as usize - order)
        }
    }
}
