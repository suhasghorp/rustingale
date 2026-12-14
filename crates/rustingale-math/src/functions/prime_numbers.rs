//! Prime numbers calculator matching `ql/math/primenumbers.{hpp,cpp}`.

use rustingale_core::{BigNatural, Real, Size};
use std::sync::{OnceLock, RwLock};

const FIRST_PRIMES: [BigNatural; 15] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37, 41, 43, 47];

static PRIME_NUMBERS: OnceLock<RwLock<Vec<BigNatural>>> = OnceLock::new();

fn table() -> &'static RwLock<Vec<BigNatural>> {
    PRIME_NUMBERS.get_or_init(|| RwLock::new(FIRST_PRIMES.to_vec()))
}

/// Prime numbers calculator (`QuantLib::PrimeNumbers`).
///
/// Taken from Peter Jäckel, *Monte Carlo Methods in Finance*.
/// Caches generated primes in a thread-safe global table.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PrimeNumbers;

impl PrimeNumbers {
    /// Returns the prime number at 0-based `absolute_index` (e.g. `get(0) == 2`, `get(1) == 3`).
    pub fn get(absolute_index: Size) -> BigNatural {
        {
            let primes = table().read().expect("PrimeNumbers lock poisoned");
            if let Some(&p) = primes.get(absolute_index) {
                return p;
            }
        }
        let mut primes = table().write().expect("PrimeNumbers lock poisoned");
        while primes.len() <= absolute_index {
            Self::next_prime_number(&mut primes);
        }
        primes[absolute_index]
    }

    fn next_prime_number(primes: &mut Vec<BigNatural>) -> BigNatural {
        let mut m = *primes.last().expect("prime table initialized");
        loop {
            // Skip even numbers.
            m += 2;
            let n = (m as Real).sqrt() as BigNatural;
            // Start at index 1 since even numbers are skipped.
            let mut i = 1_usize;
            let mut p;
            loop {
                p = primes[i];
                i += 1;
                if (m % p) == 0 || p > n {
                    break;
                }
            }
            if p > n {
                primes.push(m);
                return m;
            }
        }
    }
}
