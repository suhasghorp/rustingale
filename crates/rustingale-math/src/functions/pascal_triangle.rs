//! Pascal triangle coefficients calculator matching `ql/math/pascaltriangle.{hpp,cpp}`.

use rustingale_core::{BigNatural, QlError, Result, Size};
use std::sync::{OnceLock, RwLock};

/// Maximum Pascal triangle row order whose coefficients fit in `u64` without overflow.
pub const MAX_PASCAL_ORDER: Size = 66;

static COEFFICIENTS: OnceLock<RwLock<Vec<Vec<BigNatural>>>> = OnceLock::new();

fn table() -> &'static RwLock<Vec<Vec<BigNatural>>> {
    COEFFICIENTS
        .get_or_init(|| RwLock::new(vec![vec![1], vec![1, 1], vec![1, 2, 1], vec![1, 3, 3, 1]]))
}

/// Pascal triangle binomial coefficients calculator (`QuantLib::PascalTriangle`).
///
/// Caches rows in a thread-safe global table and computes higher orders on demand.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PascalTriangle;

impl PascalTriangle {
    /// Returns row `order` of Pascal's triangle, or an error if `order > 66` (`u64` overflow).
    ///
    /// # Errors
    ///
    /// Returns [`QlError::OutOfRange`] if `order > MAX_PASCAL_ORDER` (66).
    pub fn try_get(order: Size) -> Result<Vec<BigNatural>> {
        if order > MAX_PASCAL_ORDER {
            return Err(QlError::OutOfRange(format!(
                "PascalTriangle order {order} exceeds u64 limit ({MAX_PASCAL_ORDER})"
            )));
        }
        {
            let guard = table().read().expect("PascalTriangle lock poisoned");
            if let Some(row) = guard.get(order) {
                return Ok(row.clone());
            }
        }
        let mut guard = table().write().expect("PascalTriangle lock poisoned");
        while guard.len() <= order {
            let next_order = guard.len();
            let mut row = vec![0; next_order + 1];
            row[0] = 1;
            row[next_order] = 1;
            let prev = &guard[next_order - 1];
            for i in 1..=next_order / 2 {
                let val = prev[i - 1].checked_add(prev[i]).ok_or_else(|| {
                    QlError::OutOfRange("PascalTriangle coefficient overflow".into())
                })?;
                row[i] = val;
                row[next_order - i] = val;
            }
            guard.push(row);
        }
        Ok(guard[order].clone())
    }

    /// Returns row `order` of Pascal's triangle:
    /// $\left[\binom{\text{order}}{0}, \binom{\text{order}}{1}, \ldots, \binom{\text{order}}{\text{order}}\right]$.
    ///
    /// # Panics
    ///
    /// Panics if `order > 66` (where binomial coefficients overflow `u64`). Use
    /// [`Self::try_get`] for fallible handling.
    pub fn get(order: Size) -> Vec<BigNatural> {
        Self::try_get(order).unwrap_or_else(|e| panic!("{e}"))
    }
}
