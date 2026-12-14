//! Two-dimensional nested numerical integration matching
//! `ql/math/integrals/twodimensionalintegral.hpp`.

use crate::integrals::integrator::Integrator;
use rustingale_core::{QlError, Real, Result};
use std::sync::{Arc, Mutex};

/// Two-dimensional numerical integrator (`QuantLib::TwoDimensionalIntegral`).
///
/// Computes $\int_{a_x}^{b_x} \int_{a_y}^{b_y} f(x, y)\,dy\,dx$ by nesting two
/// one-dimensional [`Integrator`] instances.
#[derive(Clone)]
pub struct TwoDimensionalIntegral {
    integrator_x: Arc<dyn Integrator>,
    integrator_y: Arc<dyn Integrator>,
}

impl std::fmt::Debug for TwoDimensionalIntegral {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TwoDimensionalIntegral")
            .finish_non_exhaustive()
    }
}

impl TwoDimensionalIntegral {
    /// Creates a new `TwoDimensionalIntegral` from outer (`x`) and inner (`y`) integrators.
    pub fn new(integrator_x: Arc<dyn Integrator>, integrator_y: Arc<dyn Integrator>) -> Self {
        Self {
            integrator_x,
            integrator_y,
        }
    }

    /// Evaluates $\int_{a.0}^{b.0} \int_{a.1}^{b.1} f(x, y)\,dy\,dx$.
    pub fn integrate(
        &self,
        f: &dyn Fn(Real, Real) -> Real,
        a: (Real, Real),
        b: (Real, Real),
    ) -> Result<Real> {
        let inner_err: Mutex<Option<QlError>> = Mutex::new(None);
        let result = self.integrator_x.integrate(
            &|x| match self.integrator_y.integrate(&|y| f(x, y), a.1, b.1) {
                Ok(val) => val,
                Err(e) => {
                    if let Ok(mut guard) = inner_err.lock()
                        && guard.is_none()
                    {
                        *guard = Some(e);
                    }
                    0.0
                }
            },
            a.0,
            b.0,
        )?;
        if let Ok(mut guard) = inner_err.lock()
            && let Some(e) = guard.take()
        {
            return Err(e);
        }
        Ok(result)
    }
}
