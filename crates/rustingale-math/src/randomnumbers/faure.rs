//! Faure low-discrepancy sequence generator matching
//! `ql/math/randomnumbers/faurersg.{hpp,cpp}`.

use crate::functions::prime_numbers::PrimeNumbers;
use crate::randomnumbers::SequenceGenerator;
use crate::statistics::Sample;
use rustingale_core::{Real, Result, Size, ql_require};

/// Faure low-discrepancy sequence generator (`QuantLib::FaureRsg`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct FaureRsg {
    dimensionality: Size,
    sequence: Sample<Vec<Real>>,
    integer_sequence: Vec<i64>,
    bary: Vec<i64>,
    gray: Vec<i64>,
    gray_stride: Size,
    base: Size,
    mbit: Size,
    pow_base: Vec<i64>,
    pow_stride: Size,
    add_one: Vec<i64>,
    pascal_3d: Vec<i64>,
    pascal_row_stride: Size,
    pascal_mat_stride: Size,
    normalization_factor: Real,
}

impl FaureRsg {
    /// Creates a new `FaureRsg` of `dimensionality > 0`.
    pub fn new(dimensionality: Size) -> Result<Self> {
        ql_require!(dimensionality > 0, "dimensionality must be greater than 0");

        // base is the lowest prime number >= dimensionality
        let mut base = 2usize;
        let mut k = 1usize;
        while base < dimensionality {
            base = PrimeNumbers::get(k) as Size;
            k += 1;
        }

        let mbit = ((i64::MAX as Real).ln() / (base as Real).ln()) as Size;
        let gray_stride = mbit + 1;
        let gray = vec![0i64; dimensionality * gray_stride];
        let bary = vec![0i64; mbit + 1];

        let pow_stride = 2 * base - 1;
        let mut pow_base = vec![0i64; mbit * pow_stride];
        pow_base[(mbit - 1) * pow_stride + base] = 1;
        for i2 in (0..(mbit - 1)).rev() {
            pow_base[i2 * pow_stride + base] =
                pow_base[(i2 + 1) * pow_stride + base] * (base as i64);
        }
        for i2 in 0..mbit {
            let row = &mut pow_base[i2 * pow_stride..(i2 + 1) * pow_stride];
            let step = row[base];
            for j1 in (base + 1)..pow_stride {
                row[j1] = row[j1 - 1] + step;
            }
            for j2 in (0..base).rev() {
                row[j2] = row[j2 + 1] - step;
            }
        }

        let add_one: Vec<i64> = (0..base).map(|j| ((j + 1) % base) as i64).collect();

        let pascal_row_stride = mbit;
        let pascal_mat_stride = (dimensionality + 1) * pascal_row_stride;
        let mut pascal_3d = vec![0i64; mbit * pascal_mat_stride];
        let p_idx =
            |k: usize, r: usize, c: usize| k * pascal_mat_stride + r * pascal_row_stride + c;
        for k in 0..mbit {
            pascal_3d[p_idx(k, 0, k)] = 1;
            pascal_3d[p_idx(k, 1, 0)] = 1;
            pascal_3d[p_idx(k, 1, k)] = 1;
        }

        for k in 2..mbit {
            for i in 1..k {
                let p1 = pascal_3d[p_idx(k - 1, 1, i - 1)];
                let p2 = pascal_3d[p_idx(k - 1, 1, i)];
                pascal_3d[p_idx(k, 1, i)] = (p1 + p2) % (base as i64);
            }
        }

        let base_i64 = base as i64;
        for j in 2..dimensionality {
            let mut fact = 1i64;
            for kk in (0..mbit).rev() {
                let diag = mbit - kk - 1;
                if diag == 0 {
                    fact = 1;
                } else {
                    fact = (fact * (j as i64)) % base_i64;
                }
                for ii in 0..=kk {
                    let v = pascal_3d[p_idx(diag + ii, 1, ii)];
                    pascal_3d[p_idx(diag + ii, j, ii)] = (fact * v) % base_i64;
                }
            }
        }

        let normalization_factor = (base as Real) * (pow_base[base] as Real);

        Ok(Self {
            dimensionality,
            sequence: Sample::new(vec![0.0; dimensionality], 1.0),
            integer_sequence: vec![0; dimensionality],
            bary,
            gray,
            gray_stride,
            base,
            mbit,
            pow_base,
            pow_stride,
            add_one,
            pascal_3d,
            pascal_row_stride,
            pascal_mat_stride,
            normalization_factor,
        })
    }

    fn generate_next_int_sequence(&mut self) {
        let mut bit = 0usize;
        self.bary[bit] = self.add_one[self.bary[bit] as usize];
        while self.bary[bit] == 0 {
            bit += 1;
            self.bary[bit] = self.add_one[self.bary[bit] as usize];
        }
        assert!(bit != self.mbit, "Error processing Faure sequence.");

        let base_i64 = self.base as i64;
        let bit_base = bit * self.pascal_mat_stride;
        for i in 0..self.dimensionality {
            let g_off = i * self.gray_stride;
            let p_off = bit_base + i * self.pascal_row_stride;
            for j in 0..=bit {
                let tmp = self.gray[g_off + j];
                let g1 = (self.pascal_3d[p_off + j] + tmp) % base_i64;
                self.gray[g_off + j] = g1;
                let g2 = (base_i64 - 1 + g1 - tmp) as usize;
                self.integer_sequence[i] += self.pow_base[j * self.pow_stride + g2];
            }
        }
    }

    /// Returns the next unnormalized integer sequence.
    pub fn next_int_sequence(&mut self) -> &[i64] {
        self.generate_next_int_sequence();
        &self.integer_sequence
    }

    /// Returns the last unnormalized integer sequence.
    pub fn last_int_sequence(&self) -> &[i64] {
        &self.integer_sequence
    }

    /// Returns the next sample sequence in `[0, 1)`.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        self.generate_next_int_sequence();
        for (dst, &v) in self
            .sequence
            .value
            .iter_mut()
            .zip(self.integer_sequence.iter())
        {
            *dst = (v as Real) / self.normalization_factor;
        }
        &self.sequence
    }

    /// Returns the last generated sample sequence.
    pub const fn last_sequence(&self) -> &Sample<Vec<Real>> {
        &self.sequence
    }

    /// Dimensionality of generated sequences.
    pub const fn dimension(&self) -> Size {
        self.dimensionality
    }
}

impl SequenceGenerator for FaureRsg {
    fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        Self::next_sequence(self)
    }

    fn last_sequence(&self) -> &Sample<Vec<Real>> {
        Self::last_sequence(self)
    }

    fn dimension(&self) -> Size {
        Self::dimension(self)
    }
}
