//! Quadratic polynomial $a x^2 + b x + c$ matching `ql/math/quadratic.{hpp,cpp}`.

use rustingale_core::Real;

/// Quadratic polynomial $f(x) = a x^2 + b x + c$ (`QuantLib::quadratic`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct Quadratic {
    a: Real,
    b: Real,
    c: Real,
}

impl Quadratic {
    /// Creates a new quadratic polynomial $a x^2 + b x + c$.
    pub const fn new(a: Real, b: Real, c: Real) -> Self {
        Self { a, b, c }
    }

    /// Coefficient $a$.
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Coefficient $b$.
    pub const fn b(&self) -> Real {
        self.b
    }

    /// Coefficient $c$.
    pub const fn c(&self) -> Real {
        self.c
    }

    /// Returns the turning point $-b / (2a)$.
    pub fn turning_point(&self) -> Real {
        -self.b / (2.0 * self.a)
    }

    /// Returns the function value at the turning point.
    pub fn value_at_turning_point(&self) -> Real {
        self.value(self.turning_point())
    }

    /// Evaluates $a x^2 + b x + c$.
    pub fn value(&self, x: Real) -> Real {
        x * (x * self.a + self.b) + self.c
    }

    /// Returns the discriminant $b^2 - 4 a c$.
    pub fn discriminant(&self) -> Real {
        self.b * self.b - 4.0 * self.a * self.c
    }

    /// Computes the real roots `(has_real_roots, x, y)`.
    ///
    /// If the discriminant is negative, returns `(false, tp, tp)` where `tp` is
    /// the turning point, matching QuantLib's `quadratic::roots`.
    pub fn roots(&self) -> (bool, Real, Real) {
        let d = self.discriminant();
        if d < 0.0 {
            let tp = self.turning_point();
            return (false, tp, tp);
        }
        let sqrt_d = d.sqrt();
        let x = (-self.b - sqrt_d) / (2.0 * self.a);
        let y = (-self.b + sqrt_d) / (2.0 * self.a);
        (true, x, y)
    }
}
