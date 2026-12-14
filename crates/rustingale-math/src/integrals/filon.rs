//! Filon oscillatory sine and cosine integrators matching
//! `ql/math/integrals/filonintegral.{hpp,cpp}`.

use crate::integrals::integrator::{Integrator, IntegratorState, RunStats};
use rustingale_core::{QL_MAX_REAL, Real, Result, Size, ql_require};

/// Oscillatory kernel type for [`FilonIntegral`] (`QuantLib::FilonIntegral::Type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilonType {
    /// Sine kernel $\int_a^b f(x)\sin(tx)\,dx$.
    Sine,
    /// Cosine kernel $\int_a^b f(x)\cos(tx)\,dx$.
    Cosine,
}

/// Filon oscillatory integrator (`QuantLib::FilonIntegral`).
///
/// Computes $\int_a^b f(x)\sin(tx)\,dx$ or $\int_a^b f(x)\cos(tx)\,dx$
/// using Abramowitz & Stegun's Filon quadrature rules on an even number of intervals.
#[derive(Debug, Clone)]
pub struct FilonIntegral {
    state: IntegratorState,
    kind: FilonType,
    t: Real,
    intervals: Size,
    n: Size,
}

impl FilonIntegral {
    /// Creates a new `FilonIntegral` for the given kernel `kind`, frequency `t`,
    /// and even number of `intervals`.
    ///
    /// # Errors
    ///
    /// Returns an error if `intervals` is zero or odd.
    pub fn new(kind: FilonType, t: Real, intervals: Size) -> Result<Self> {
        ql_require!(
            intervals > 0 && intervals % 2 == 0,
            "number of intervals must be even"
        );
        Ok(Self {
            state: IntegratorState::new_unchecked(QL_MAX_REAL, intervals + 1),
            kind,
            t,
            intervals,
            n: intervals / 2,
        })
    }

    /// Returns the oscillatory kernel type.
    pub const fn kind(&self) -> FilonType {
        self.kind
    }

    /// Returns the frequency parameter `t`.
    pub const fn frequency(&self) -> Real {
        self.t
    }

    /// Returns the number of intervals.
    pub const fn intervals(&self) -> Size {
        self.intervals
    }

    /// Integrates any closure or function pointer `f` over `[a, b]` without dynamic dispatch.
    ///
    /// # Errors
    ///
    /// Returns an error if `a` or `b` is `NaN`.
    pub fn integrate_fn<F: FnMut(Real) -> Real>(&self, mut f: F, a: Real, b: Real) -> Result<Real> {
        self.state.run_local(a, b, |lo, hi, stats: &mut RunStats| {
            let h = (hi - lo) / ((2 * self.n) as Real);
            let x: Vec<Real> = (0..=2 * self.n).map(|i| lo + (i as Real) * h).collect();

            let theta = self.t * h;
            let theta2 = theta * theta;
            let theta3 = theta2 * theta;

            let sin_theta = theta.sin();
            let cos_theta = theta.cos();
            let alpha = 1.0 / theta + (2.0 * theta).sin() / (2.0 * theta2)
                - 2.0 * sin_theta * sin_theta / theta3;
            let beta =
                2.0 * ((1.0 + cos_theta * cos_theta) / theta2 - (2.0 * theta).sin() / theta3);
            let gamma = 4.0 * (sin_theta / theta3 - cos_theta / theta2);

            let v: Vec<Real> = x.iter().map(|&xi| f(xi)).collect();
            stats.evaluations += v.len();

            #[expect(clippy::type_complexity, reason = "clear local type in port")]
            let (f1, f2, sign): (fn(Real) -> Real, fn(Real) -> Real, Real) = match self.kind {
                FilonType::Cosine => (Real::sin, Real::cos, 1.0),
                FilonType::Sine => (Real::cos, Real::sin, -1.0),
            };

            let mut c_2n_1 = 0.0;
            let mut c_2n = v[0] * f2(self.t * lo)
                - f64::midpoint(v[2 * self.n] * f2(self.t * hi), v[0] * f2(self.t * lo));

            for i in 1..=self.n {
                c_2n += v[2 * i] * f2(self.t * x[2 * i]);
                c_2n_1 += v[2 * i - 1] * f2(self.t * x[2 * i - 1]);
            }

            Ok(h * (alpha
                * (v[2 * self.n] * f1(self.t * x[2 * self.n]) - v[0] * f1(self.t * x[0]))
                * sign
                + beta * c_2n
                + gamma * c_2n_1))
        })
    }
}

impl Integrator for FilonIntegral {
    fn integrate(&self, f: &dyn Fn(Real) -> Real, a: Real, b: Real) -> Result<Real> {
        self.integrate_fn(f, a, b)
    }

    fn absolute_accuracy(&self) -> Real {
        self.state.absolute_accuracy()
    }

    fn set_absolute_accuracy(&mut self, accuracy: Real) -> Result<()> {
        self.state.set_absolute_accuracy(accuracy)
    }

    fn max_evaluations(&self) -> Size {
        self.state.max_evaluations()
    }

    fn set_max_evaluations(&mut self, max_evaluations: Size) {
        self.state.set_max_evaluations(max_evaluations);
    }

    fn absolute_error(&self) -> Real {
        self.state.absolute_error()
    }

    fn number_of_evaluations(&self) -> Size {
        self.state.number_of_evaluations()
    }
}
