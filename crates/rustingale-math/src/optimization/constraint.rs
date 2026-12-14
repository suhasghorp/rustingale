//! Parameter constraints matching `ql/math/optimization/constraint.{hpp,cpp}`.

use crate::array::Array;
use rustingale_core::{QL_MAX_REAL, QL_MIN_REAL, QlError, Real, Result, ql_require};
use std::sync::Arc;

/// Abstract optimization constraint interface (`QuantLib::Constraint`).
pub trait Constraint: Send + Sync {
    /// Returns `true` if `params` satisfy the constraint.
    fn test(&self, params: &Array) -> bool;

    /// Returns the upper bound vector for `params`.
    fn upper_bound(&self, params: &Array) -> Array {
        Array::from_elem(params.len(), QL_MAX_REAL)
    }

    /// Returns the lower bound vector for `params`.
    fn lower_bound(&self, params: &Array) -> Array {
        Array::from_elem(params.len(), QL_MIN_REAL)
    }

    /// Moves `params` along `direction` by at most `beta`, halving up to 200 times
    /// until [`test`](Self::test) succeeds. Returns the accepted step size.
    fn update(&self, params: &mut Array, direction: &Array, beta: Real) -> Result<Real> {
        let mut diff = beta;
        let mut new_params = &*params + &(direction * diff);
        let mut valid = self.test(&new_params);
        let mut count = 0;
        while !valid {
            if count > 200 {
                return Err(QlError::InvalidOperation(
                    "can't update parameter vector".to_string(),
                ));
            }
            diff *= 0.5;
            count += 1;
            new_params = &*params + &(direction * diff);
            valid = self.test(&new_params);
        }
        *params = new_params;
        Ok(diff)
    }
}

/// Unconstrained parameter space (`QuantLib::NoConstraint`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct NoConstraint;

impl Constraint for NoConstraint {
    fn test(&self, _params: &Array) -> bool {
        true
    }
}

/// Positivity constraint requiring all arguments `> 0.0` (`QuantLib::PositiveConstraint`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct PositiveConstraint;

impl Constraint for PositiveConstraint {
    fn test(&self, params: &Array) -> bool {
        params.iter().all(|&p| p > 0.0)
    }

    fn lower_bound(&self, params: &Array) -> Array {
        Array::new(params.len())
    }
}

/// Box constraint requiring all arguments to lie in `[low, high]` (`QuantLib::BoundaryConstraint`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BoundaryConstraint {
    low: Real,
    high: Real,
}

impl BoundaryConstraint {
    /// Creates a `BoundaryConstraint` enforcing `low <= p <= high` for every parameter.
    pub const fn new(low: Real, high: Real) -> Self {
        Self { low, high }
    }

    /// Lower bound scalar.
    pub const fn low(&self) -> Real {
        self.low
    }

    /// Upper bound scalar.
    pub const fn high(&self) -> Real {
        self.high
    }
}

impl Constraint for BoundaryConstraint {
    fn test(&self, params: &Array) -> bool {
        params.iter().all(|&p| self.low <= p && p <= self.high)
    }

    fn upper_bound(&self, params: &Array) -> Array {
        Array::from_elem(params.len(), self.high)
    }

    fn lower_bound(&self, params: &Array) -> Array {
        Array::from_elem(params.len(), self.low)
    }
}

/// Constraint enforcing two sub-constraints simultaneously (`QuantLib::CompositeConstraint`).
#[derive(Clone)]
pub struct CompositeConstraint {
    c1: Arc<dyn Constraint>,
    c2: Arc<dyn Constraint>,
}

impl std::fmt::Debug for CompositeConstraint {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CompositeConstraint")
            .finish_non_exhaustive()
    }
}

impl CompositeConstraint {
    /// Creates a `CompositeConstraint` from two constraints.
    pub fn new<C1, C2>(c1: C1, c2: C2) -> Self
    where
        C1: Constraint + 'static,
        C2: Constraint + 'static,
    {
        Self {
            c1: Arc::new(c1),
            c2: Arc::new(c2),
        }
    }

    /// Creates a `CompositeConstraint` from two shared trait objects.
    pub fn from_arcs(c1: Arc<dyn Constraint>, c2: Arc<dyn Constraint>) -> Self {
        Self { c1, c2 }
    }
}

impl Constraint for CompositeConstraint {
    fn test(&self, params: &Array) -> bool {
        self.c1.test(params) && self.c2.test(params)
    }

    fn upper_bound(&self, params: &Array) -> Array {
        let ub1 = self.c1.upper_bound(params);
        let ub2 = self.c2.upper_bound(params);
        Array::from_fn(ub1.len(), |i| ub1[i].min(ub2[i]))
    }

    fn lower_bound(&self, params: &Array) -> Array {
        let lb1 = self.c1.lower_bound(params);
        let lb2 = self.c2.lower_bound(params);
        Array::from_fn(lb1.len(), |i| lb1[i].max(lb2[i]))
    }
}

/// Per-coordinate box constraint requiring `low[i] <= p[i] <= high[i]`
/// (`QuantLib::NonhomogeneousBoundaryConstraint`).
#[derive(Debug, Clone, PartialEq)]
pub struct NonhomogeneousBoundaryConstraint {
    low: Array,
    high: Array,
}

impl NonhomogeneousBoundaryConstraint {
    /// Creates a `NonhomogeneousBoundaryConstraint` with elementwise bounds `[low, high]`.
    pub fn new(low: Array, high: Array) -> Result<Self> {
        ql_require!(
            low.len() == high.len(),
            "Upper and lower boundaries sizes are inconsistent."
        );
        Ok(Self { low, high })
    }
}

impl Constraint for NonhomogeneousBoundaryConstraint {
    fn test(&self, params: &Array) -> bool {
        if params.len() != self.low.len() {
            return false;
        }
        for i in 0..params.len() {
            if params[i] < self.low[i] || params[i] > self.high[i] {
                return false;
            }
        }
        true
    }

    fn upper_bound(&self, _params: &Array) -> Array {
        self.high.clone()
    }

    fn lower_bound(&self, _params: &Array) -> Array {
        self.low.clone()
    }
}

impl<C: Constraint + ?Sized> Constraint for Arc<C> {
    fn test(&self, params: &Array) -> bool {
        (**self).test(params)
    }

    fn upper_bound(&self, params: &Array) -> Array {
        (**self).upper_bound(params)
    }

    fn lower_bound(&self, params: &Array) -> Array {
        (**self).lower_bound(params)
    }
}
