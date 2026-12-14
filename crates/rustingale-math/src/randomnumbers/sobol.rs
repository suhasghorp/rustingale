//! Sobol low-discrepancy sequence generator matching
//! `ql/math/randomnumbers/sobolrsg.{hpp,cpp}`.

use crate::randomnumbers::primitive_polynomials::{PPMT_MAX_DIM, PRIMITIVE_POLYNOMIALS};
use crate::randomnumbers::{MersenneTwisterUniformRng, SequenceGenerator};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Result, Size, ql_require};

const MAX_ALT_DEGREE: Size = 52;

/// Direction-integer initialization schemes (`QuantLib::SobolRsg::DirectionIntegers`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum DirectionIntegers {
    /// Unit initialization (Numerical Recipes).
    Unit,
    /// Peter Jäckel's direction integers (up to dimension 32).
    #[default]
    Jaeckel,
    /// Sobol-Levitan / Bratley-Fox direction integers (up to dimension 40).
    SobolLevitan,
    /// Sobol-Levitan-Lemieux direction integers (up to dimension 360).
    SobolLevitanLemieux,
    /// Joe-Kuo D5 direction integers (up to dimension 2000).
    JoeKuoD5,
    /// Joe-Kuo D6 direction integers (up to dimension 21201).
    JoeKuoD6,
    /// Joe-Kuo D7 direction integers (up to dimension 1900).
    JoeKuoD7,
    /// Kuo direction integers (up to dimension 4926).
    Kuo,
    /// Kuo2 direction integers (up to dimension 3947).
    Kuo2,
    /// Kuo3 direction integers (up to dimension 4587).
    Kuo3,
}

/// Sobol low-discrepancy sequence generator (`QuantLib::SobolRsg`).
///
/// # Examples
///
/// ```
/// use rustingale_math::{SobolRsg, randomnumbers::SequenceGenerator};
///
/// let mut rsg = SobolRsg::default_for_dim(2)?;
/// let sample = rsg.next_sequence();
/// assert_eq!(sample.value.len(), 2);
/// # Ok::<(), rustingale_core::QlError>(())
/// ```
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SobolRsg {
    dimensionality: Size,
    sequence_counter: u32,
    first_draw: bool,
    sequence: Sample<Vec<Real>>,
    integer_sequence: Vec<u32>,
    direction_integers: [Vec<u32>; 32],
    use_gray_code: bool,
}

impl SobolRsg {
    /// Creates a new `SobolRsg` with explicit `dimensionality`, `seed`,
    /// `direction_integers` scheme, and `use_gray_code` flag.
    pub fn new(
        dimensionality: Size,
        seed: BigNatural,
        direction_integers: DirectionIntegers,
        use_gray_code: bool,
    ) -> Result<Self> {
        ql_require!(dimensionality > 0, "dimensionality must be greater than 0");
        ql_require!(
            dimensionality <= PPMT_MAX_DIM,
            "dimensionality {dimensionality} exceeds the number of available              primitive polynomials modulo two ({PPMT_MAX_DIM})"
        );

        let (degree, ppmt) = build_polynomials(dimensionality, direction_integers);
        let direction_ints =
            build_direction_integers(dimensionality, seed, direction_integers, &degree, &ppmt);

        let mut integer_sequence = vec![0u32; dimensionality];
        if use_gray_code {
            integer_sequence.copy_from_slice(&direction_ints[0]);
        }

        Ok(Self {
            dimensionality,
            sequence_counter: 0,
            first_draw: true,
            sequence: Sample::new(vec![0.0; dimensionality], 1.0),
            integer_sequence,
            direction_integers: direction_ints,
            use_gray_code,
        })
    }

    /// Creates a new `SobolRsg` with default `DirectionIntegers::Jaeckel` and Gray code enabled,
    /// matching C++ `SobolRsg(dimensionality, seed)`.
    pub fn with_seed(dimensionality: Size, seed: BigNatural) -> Result<Self> {
        Self::new(dimensionality, seed, DirectionIntegers::Jaeckel, true)
    }

    /// Creates a new `SobolRsg` with default `seed = 0`, `DirectionIntegers::Jaeckel`, and
    /// Gray code enabled.
    pub fn default_for_dim(dimensionality: Size) -> Result<Self> {
        Self::with_seed(dimensionality, 0)
    }

    /// Skips to the `skip`-th sample (0-based) in the low-discrepancy sequence
    /// and returns the corresponding 32-bit integer sequence.
    pub fn skip_to(&mut self, skip: u32) -> &[u32] {
        let n = skip.wrapping_add(1);
        if self.use_gray_code {
            let ops = if n == 0 {
                0
            } else {
                (32 - n.leading_zeros()) as usize
            };
            let g = n ^ (n >> 1);
            self.integer_sequence.fill(0);
            for (index, dir_row) in self.direction_integers.iter().enumerate().take(ops) {
                if ((g >> index) & 1) != 0 {
                    for (dst, &dir) in self.integer_sequence.iter_mut().zip(dir_row.iter()) {
                        *dst ^= dir;
                    }
                }
            }
        } else {
            self.integer_sequence.fill(0);
            let mut mask = 1u32;
            for dir_row in &self.direction_integers {
                if (n & mask) != 0 {
                    for (dst, &dir) in self.integer_sequence.iter_mut().zip(dir_row.iter()) {
                        *dst ^= dir;
                    }
                }
                mask = mask.wrapping_shl(1);
            }
        }
        self.sequence_counter = skip;
        &self.integer_sequence
    }

    /// Returns the next 32-bit unsigned integer sequence.
    pub fn next_int32_sequence(&mut self) -> &[u32] {
        if !self.use_gray_code {
            self.skip_to(self.sequence_counter);
            if self.first_draw {
                self.first_draw = false;
            } else {
                self.sequence_counter = self.sequence_counter.wrapping_add(1);
                assert!(self.sequence_counter != 0, "period exceeded");
            }
            return &self.integer_sequence;
        }

        if self.first_draw {
            self.first_draw = false;
            return &self.integer_sequence;
        }

        self.sequence_counter = self.sequence_counter.wrapping_add(1);
        assert!(self.sequence_counter != 0, "period exceeded");

        let j = self.sequence_counter.trailing_ones() as usize;
        let dir_row = &self.direction_integers[j];
        for (dst, &dir) in self.integer_sequence.iter_mut().zip(dir_row.iter()) {
            *dst ^= dir;
        }
        &self.integer_sequence
    }

    /// Returns the next sample sequence normalized to `(0, 1)`.
    pub fn next_sequence(&mut self) -> &Sample<Vec<Real>> {
        const SCALE: Real = 0.5 / ((1u64 << 31) as Real);
        self.next_int32_sequence();
        for (dst, &v) in self
            .sequence
            .value
            .iter_mut()
            .zip(self.integer_sequence.iter())
        {
            *dst = f64::from(v) * SCALE;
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

impl SequenceGenerator for SobolRsg {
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

fn build_polynomials(
    dimensionality: Size,
    direction_integers: DirectionIntegers,
) -> (Vec<usize>, Vec<i64>) {
    let mut degree = vec![0usize; dimensionality];
    let mut ppmt = vec![0i64; dimensionality];

    let use_alt = matches!(
        direction_integers,
        DirectionIntegers::Kuo
            | DirectionIntegers::Kuo2
            | DirectionIntegers::Kuo3
            | DirectionIntegers::SobolLevitan
            | DirectionIntegers::SobolLevitanLemieux
    );

    let mut current_degree = 1usize;
    let mut k = 1usize;
    let mut index = 0usize;
    let alt_limit = if use_alt {
        dimensionality.min(MAX_ALT_DEGREE)
    } else {
        0
    };

    while k < alt_limit {
        let mut poly = ALT_PRIMITIVE_POLYNOMIALS[current_degree - 1][index];
        if poly == -1 {
            current_degree += 1;
            index = 0;
            poly = ALT_PRIMITIVE_POLYNOMIALS[current_degree - 1][index];
        }
        ppmt[k] = poly;
        degree[k] = current_degree;
        k += 1;
        index += 1;
    }

    while k < dimensionality {
        let mut poly = PRIMITIVE_POLYNOMIALS[current_degree - 1][index];
        if poly == -1 {
            current_degree += 1;
            index = 0;
            poly = PRIMITIVE_POLYNOMIALS[current_degree - 1][index];
        }
        ppmt[k] = poly;
        degree[k] = current_degree;
        k += 1;
        index += 1;
    }

    (degree, ppmt)
}

/// Reads entry `index` of an embedded little-endian `u32` table.
#[inline]
fn table_entry(table: &[u8], index: usize) -> u32 {
    let bytes = &table[4 * index..4 * index + 4];
    u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]])
}

fn init_from_table(
    direction_integers: &mut [Vec<u32>; 32],
    dimensionality: Size,
    data: &[u8],
    offsets: &[u8],
) -> Size {
    let max_tabulated = offsets.len() / 4;
    let limit = dimensionality.min(max_tabulated);
    for k in 1..limit {
        let start = table_entry(offsets, k - 1) as usize;
        let end = table_entry(offsets, k) as usize;
        let rows = direction_integers.iter_mut().zip(start..end);
        for (j, (row, index)) in rows.enumerate() {
            row[k] = table_entry(data, index) << (31 - j);
        }
    }
    max_tabulated
}

fn build_direction_integers(
    dimensionality: Size,
    seed: BigNatural,
    scheme: DirectionIntegers,
    degree: &[usize],
    ppmt: &[i64],
) -> [Vec<u32>; 32] {
    let mut dir: [Vec<u32>; 32] = std::array::from_fn(|_| vec![0u32; dimensionality]);

    // Degenerate first dimension
    for (j, row) in dir.iter_mut().enumerate() {
        row[0] = 1u32 << (31 - j);
    }

    let max_tabulated = match scheme {
        DirectionIntegers::Unit => {
            for k in 1..dimensionality {
                for l in 1..=degree[k] {
                    dir[l - 1][k] = 1u32 << (32 - l);
                }
            }
            dimensionality
        }
        DirectionIntegers::Jaeckel => {
            init_from_table(&mut dir, dimensionality, JAECKEL_DATA, JAECKEL_OFFSETS)
        }
        DirectionIntegers::SobolLevitan => init_from_table(
            &mut dir,
            dimensionality,
            SOBOL_LEVITAN_DATA,
            SOBOL_LEVITAN_OFFSETS,
        ),
        DirectionIntegers::SobolLevitanLemieux => init_from_table(
            &mut dir,
            dimensionality,
            SOBOL_LEVITAN_LEMIEUX_DATA,
            SOBOL_LEVITAN_LEMIEUX_OFFSETS,
        ),
        DirectionIntegers::JoeKuoD5 => init_from_table(
            &mut dir,
            dimensionality,
            JOE_KUO_D5_DATA,
            JOE_KUO_D5_OFFSETS,
        ),
        DirectionIntegers::JoeKuoD6 => init_from_table(
            &mut dir,
            dimensionality,
            JOE_KUO_D6_DATA,
            JOE_KUO_D6_OFFSETS,
        ),
        DirectionIntegers::JoeKuoD7 => init_from_table(
            &mut dir,
            dimensionality,
            JOE_KUO_D7_DATA,
            JOE_KUO_D7_OFFSETS,
        ),
        DirectionIntegers::Kuo => init_from_table(&mut dir, dimensionality, KUO_DATA, KUO_OFFSETS),
        DirectionIntegers::Kuo2 => {
            init_from_table(&mut dir, dimensionality, KUO2_DATA, KUO2_OFFSETS)
        }
        DirectionIntegers::Kuo3 => {
            init_from_table(&mut dir, dimensionality, KUO3_DATA, KUO3_OFFSETS)
        }
    };

    // Random initialization for higher dimensions beyond the tabulated range
    if dimensionality > max_tabulated {
        let mut uniform_rng = MersenneTwisterUniformRng::new(seed);
        for (k, &deg_k) in degree
            .iter()
            .enumerate()
            .take(dimensionality)
            .skip(max_tabulated)
        {
            for l in 1..=deg_k {
                loop {
                    let u = uniform_rng.next().value;
                    let d = (u * ((1u64 << l) as Real)) as u32;
                    if (d & 1) != 0 {
                        dir[l - 1][k] = d << (32 - l);
                        break;
                    }
                }
            }
        }
    }

    // Recurrence relation for l >= degree[k]
    for k in 1..dimensionality {
        let gk = degree[k];
        let poly = ppmt[k];
        for l in gk..32 {
            let mut n = dir[l - gk][k] >> gk;
            for j in 1..gk {
                if ((poly >> (gk - j - 1)) & 1) != 0 {
                    n ^= dir[l - j][k];
                }
            }
            n ^= dir[l - gk][k];
            dir[l][k] = n;
        }
    }

    dir
}

// Direction-integer tables ported from `ql/math/randomnumbers/sobolrsg.cpp`, embedded as
// little-endian `u32` arrays in `sobol_tables/` (kept out of the source to save compile time).
// For each scheme, dimension `k >= 1` takes its initial direction numbers from
// `*_DATA[*_OFFSETS[k - 1]..*_OFFSETS[k]]`; dimension 0 is the degenerate one, so
// `*_OFFSETS[0] == 0` and the scheme tabulates `*_OFFSETS.len()` dimensions.
static JAECKEL_OFFSETS: &[u8] = include_bytes!("sobol_tables/jaeckel_offsets.bin");
static JAECKEL_DATA: &[u8] = include_bytes!("sobol_tables/jaeckel_data.bin");
static SOBOL_LEVITAN_OFFSETS: &[u8] = include_bytes!("sobol_tables/sobol_levitan_offsets.bin");
static SOBOL_LEVITAN_DATA: &[u8] = include_bytes!("sobol_tables/sobol_levitan_data.bin");
static SOBOL_LEVITAN_LEMIEUX_OFFSETS: &[u8] =
    include_bytes!("sobol_tables/sobol_levitan_lemieux_offsets.bin");
static SOBOL_LEVITAN_LEMIEUX_DATA: &[u8] =
    include_bytes!("sobol_tables/sobol_levitan_lemieux_data.bin");
static JOE_KUO_D5_OFFSETS: &[u8] = include_bytes!("sobol_tables/joe_kuo_d5_offsets.bin");
static JOE_KUO_D5_DATA: &[u8] = include_bytes!("sobol_tables/joe_kuo_d5_data.bin");
static JOE_KUO_D6_OFFSETS: &[u8] = include_bytes!("sobol_tables/joe_kuo_d6_offsets.bin");
static JOE_KUO_D6_DATA: &[u8] = include_bytes!("sobol_tables/joe_kuo_d6_data.bin");
static JOE_KUO_D7_OFFSETS: &[u8] = include_bytes!("sobol_tables/joe_kuo_d7_offsets.bin");
static JOE_KUO_D7_DATA: &[u8] = include_bytes!("sobol_tables/joe_kuo_d7_data.bin");
static KUO_OFFSETS: &[u8] = include_bytes!("sobol_tables/kuo_offsets.bin");
static KUO_DATA: &[u8] = include_bytes!("sobol_tables/kuo_data.bin");
static KUO2_OFFSETS: &[u8] = include_bytes!("sobol_tables/kuo2_offsets.bin");
static KUO2_DATA: &[u8] = include_bytes!("sobol_tables/kuo2_data.bin");
static KUO3_OFFSETS: &[u8] = include_bytes!("sobol_tables/kuo3_offsets.bin");
static KUO3_DATA: &[u8] = include_bytes!("sobol_tables/kuo3_data.bin");

const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_01: &[i64] = &[0, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_02: &[i64] = &[1, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_03: &[i64] = &[1, 2, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_04: &[i64] = &[1, 4, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_05: &[i64] = &[2, 13, 7, 14, 11, 4, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_06: &[i64] = &[1, 16, 13, 22, 19, 25, -1];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_07: &[i64] = &[
    1, 32, 4, 8, 7, 56, 14, 28, 19, 50, 21, 42, 31, 62, 37, 41, 55, 59, -1,
];
const ALT_PRIMITIVE_POLYNOMIAL_DEGREE_08: &[i64] = &[
    14, 56, 21, 22, 38, 47, 49, 50, 52, 67, 70, 84, 97, 103, 115, 122, -1,
];

const ALT_PRIMITIVE_POLYNOMIALS: [&[i64]; 8] = [
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_01,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_02,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_03,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_04,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_05,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_06,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_07,
    ALT_PRIMITIVE_POLYNOMIAL_DEGREE_08,
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_tables_are_well_formed() {
        let tables = [
            ("Jaeckel", JAECKEL_DATA, JAECKEL_OFFSETS, 32),
            (
                "SobolLevitan",
                SOBOL_LEVITAN_DATA,
                SOBOL_LEVITAN_OFFSETS,
                40,
            ),
            (
                "SobolLevitanLemieux",
                SOBOL_LEVITAN_LEMIEUX_DATA,
                SOBOL_LEVITAN_LEMIEUX_OFFSETS,
                360,
            ),
            ("JoeKuoD5", JOE_KUO_D5_DATA, JOE_KUO_D5_OFFSETS, 2000),
            ("JoeKuoD6", JOE_KUO_D6_DATA, JOE_KUO_D6_OFFSETS, 21201),
            ("JoeKuoD7", JOE_KUO_D7_DATA, JOE_KUO_D7_OFFSETS, 1900),
            ("Kuo", KUO_DATA, KUO_OFFSETS, 4926),
            ("Kuo2", KUO2_DATA, KUO2_OFFSETS, 3947),
            ("Kuo3", KUO3_DATA, KUO3_OFFSETS, 4587),
        ];
        for (name, data, offsets, dimensions) in tables {
            assert_eq!(data.len() % 4, 0, "{name}: data is not a u32 array");
            assert_eq!(
                offsets.len(),
                4 * dimensions,
                "{name}: wrong dimension count"
            );
            assert_eq!(table_entry(offsets, 0), 0, "{name}: first offset must be 0");
            for k in 1..dimensions {
                let (start, end) = (table_entry(offsets, k - 1), table_entry(offsets, k));
                assert!(
                    start < end && end - start <= 32,
                    "{name}: bad offsets at dimension {k}"
                );
            }
            let last = table_entry(offsets, dimensions - 1) as usize;
            assert_eq!(4 * last, data.len(), "{name}: offsets do not cover data");
        }
    }
}
