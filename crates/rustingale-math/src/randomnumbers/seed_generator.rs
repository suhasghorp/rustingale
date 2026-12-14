//! Random seed generator matching `ql/math/randomnumbers/seedgenerator.{hpp,cpp}`.

use crate::randomnumbers::MersenneTwisterUniformRng;
use rustingale_core::BigNatural;
use std::sync::{Mutex, OnceLock};
use std::time::{SystemTime, UNIX_EPOCH};

/// Singleton random seed generator (`QuantLib::SeedGenerator`).
#[derive(Debug)]
pub struct SeedGenerator {
    rng: MersenneTwisterUniformRng,
}

static INSTANCE: OnceLock<Mutex<SeedGenerator>> = OnceLock::new();

impl SeedGenerator {
    fn new() -> Self {
        let mut sg = Self {
            rng: MersenneTwisterUniformRng::new(42),
        };
        sg.initialize();
        sg
    }

    fn initialize(&mut self) {
        // first_seed chosen based on current wall clock time (seconds since epoch)
        let first_seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |d| d.as_secs());
        let first_seed = if first_seed == 0 { 1 } else { first_seed };
        let mut first = MersenneTwisterUniformRng::new(first_seed);

        let second_seed = u64::from(first.next_int32());
        let mut second =
            MersenneTwisterUniformRng::new(if second_seed == 0 { 1 } else { second_seed });

        let skip = u64::from(second.next_int32()) % 1000;
        let init = [
            u64::from(second.next_int32()),
            u64::from(second.next_int32()),
            u64::from(second.next_int32()),
            u64::from(second.next_int32()),
        ];

        self.rng = MersenneTwisterUniformRng::from_seeds(&init);
        for _ in 0..skip {
            let _ = self.rng.next_int32();
        }
    }

    /// Returns the next random seed from the global `SeedGenerator` singleton.
    pub fn get() -> BigNatural {
        let mutex = INSTANCE.get_or_init(|| Mutex::new(Self::new()));
        let mut guard = mutex
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        u64::from(guard.rng.next_int32())
    }
}
