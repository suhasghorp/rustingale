//! Knuth subtractive uniform random number generator matching
//! `ql/math/randomnumbers/knuthuniformrng.{hpp,cpp}`.

use crate::randomnumbers::{SeedGenerator, SeedableRng, UniformRng};
use crate::statistics::Sample;
use rustingale_core::{BigNatural, Real, Size};

const KK: Size = 100;
const LL: Size = 37;
const TT: Size = 70;
const QUALITY: Size = 1009;

/// Knuth uniform random number generator (`QuantLib::KnuthUniformRng`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct KnuthUniformRng {
    ranf_arr_buf: Vec<Real>,
    ranf_arr_ptr: Size,
    ranf_arr_sentinel: Size,
    ran_u: Vec<Real>,
}

impl Default for KnuthUniformRng {
    fn default() -> Self {
        Self::new(0)
    }
}

impl KnuthUniformRng {
    /// Creates a Knuth generator seeded with `seed`.
    ///
    /// If `seed == 0`, a seed is drawn from [`SeedGenerator`].
    pub fn new(seed: i64) -> Self {
        let mut rng = Self {
            ranf_arr_buf: vec![0.0; QUALITY],
            ranf_arr_ptr: QUALITY,
            ranf_arr_sentinel: QUALITY,
            ran_u: vec![0.0; QUALITY],
        };
        let actual_seed = if seed != 0 {
            seed
        } else {
            SeedGenerator::get() as i64
        };
        rng.ranf_start(actual_seed);
        rng
    }

    #[inline]
    fn mod_sum(x: Real, y: Real) -> Real {
        let s = x + y;
        s - (s as i32 as Real)
    }

    #[inline]
    const fn is_odd(s: i32) -> bool {
        (s & 1) != 0
    }

    fn ranf_start(&mut self, seed: i64) {
        let mut u = vec![0.0_f64; KK + KK - 1];
        let mut ul = vec![0.0_f64; KK + KK - 1];
        let ulp = (1.0 / ((1i64 << 30) as Real)) / ((1i64 << 22) as Real); // 2^-52
        let mut ss = 2.0 * ulp * (((seed & 0x3fff_ffff) + 2) as Real);

        for j in 0..KK {
            u[j] = ss;
            ul[j] = 0.0;
            ss += ss;
            if ss >= 1.0 {
                ss -= 1.0 - 2.0 * ulp;
            }
        }
        u[1] += ulp;
        ul[1] = ulp;

        let mut s = (seed & 0x3fff_ffff) as i32;
        let mut t = TT - 1;
        while t != 0 {
            for j in (1..KK).rev() {
                ul[j + j] = ul[j];
                u[j + j] = u[j];
            }
            let mut j = KK + KK - 2;
            while j > KK - LL {
                ul[KK + KK - 1 - j] = 0.0;
                u[KK + KK - 1 - j] = u[j] - ul[j];
                j -= 2;
            }
            for j in (KK..=(KK + KK - 2)).rev() {
                if ul[j] != 0.0 {
                    ul[j - (KK - LL)] = ulp - ul[j - (KK - LL)];
                    u[j - (KK - LL)] = Self::mod_sum(u[j - (KK - LL)], u[j]);
                    ul[j - KK] = ulp - ul[j - KK];
                    u[j - KK] = Self::mod_sum(u[j - KK], u[j]);
                }
            }
            if Self::is_odd(s) {
                for j in (1..=KK).rev() {
                    ul[j] = ul[j - 1];
                    u[j] = u[j - 1];
                }
                ul[0] = ul[KK];
                u[0] = u[KK];
                if ul[KK] != 0.0 {
                    ul[LL] = ulp - ul[LL];
                    u[LL] = Self::mod_sum(u[LL], u[KK]);
                }
            }
            if s != 0 {
                s >>= 1;
            } else {
                t -= 1;
            }
        }
        for j in 0..LL {
            self.ran_u[j + KK - LL] = u[j];
        }
        for j in LL..KK {
            self.ran_u[j - LL] = u[j];
        }
    }

    fn ranf_array(&mut self, n: Size) {
        for j in 0..KK {
            self.ranf_arr_buf[j] = self.ran_u[j];
        }
        for j in KK..n {
            self.ranf_arr_buf[j] =
                Self::mod_sum(self.ranf_arr_buf[j - KK], self.ranf_arr_buf[j - LL]);
        }
        let mut j = n;
        for i in 0..LL {
            self.ran_u[i] = Self::mod_sum(self.ranf_arr_buf[j - KK], self.ranf_arr_buf[j - LL]);
            j += 1;
        }
        for i in LL..KK {
            self.ran_u[i] = Self::mod_sum(self.ranf_arr_buf[j - KK], self.ran_u[i - LL]);
            j += 1;
        }
    }

    fn ranf_arr_cycle(&mut self) -> Real {
        self.ranf_array(QUALITY);
        self.ranf_arr_ptr = 1;
        self.ranf_arr_sentinel = 100;
        self.ranf_arr_buf[0]
    }

    /// Returns a random real number in `(0.0, 1.0)`.
    #[inline]
    pub fn next_real(&mut self) -> Real {
        if self.ranf_arr_ptr != self.ranf_arr_sentinel {
            let val = self.ranf_arr_buf[self.ranf_arr_ptr];
            self.ranf_arr_ptr += 1;
            val
        } else {
            self.ranf_arr_cycle()
        }
    }

    /// Returns a sample with weight `1.0` containing a random number in `(0.0, 1.0)`.
    #[inline]
    pub fn next(&mut self) -> Sample<Real> {
        Sample::new(self.next_real(), 1.0)
    }
}

impl UniformRng for KnuthUniformRng {
    #[inline]
    fn next(&mut self) -> Sample<Real> {
        Self::next(self)
    }

    #[inline]
    fn next_real(&mut self) -> Real {
        Self::next_real(self)
    }
}

impl SeedableRng for KnuthUniformRng {
    fn from_seed(seed: BigNatural) -> Self {
        Self::new(seed as i64)
    }
}
