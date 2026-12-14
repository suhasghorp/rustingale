//! Abcd functional form matching `ql/math/abcdmathfunction.{hpp,cpp}`.

use rustingale_core::{QL_MAX_REAL, Real, Result, Time, ql_require};

/// Rebonato's Abcd functional form (`QuantLib::AbcdMathFunction`):
/// $$f(t) = (a + b t) e^{-c t} + d \quad \text{for } t \ge 0.$$
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct AbcdMathFunction {
    a: Real,
    b: Real,
    c: Real,
    d: Real,
    abcd: Vec<Real>,
    dabcd: Vec<Real>,
    da: Real,
    db: Real,
    pa: Real,
    pb: Real,
    k: Real,
    dibc: Real,
    diacplusbcc: Real,
}

impl Default for AbcdMathFunction {
    fn default() -> Self {
        Self::new(0.002, 0.001, 0.16, 0.0005)
            .expect("default AbcdMathFunction parameters are valid")
    }
}

impl AbcdMathFunction {
    /// Validates parameters `(a, b, c, d)` so that `f(t) >= 0` for all `t >= 0`
    /// and `c > 0`, `d >= 0`, `a + d >= 0`.
    pub fn validate(a: Real, b: Real, c: Real, d: Real) -> Result<()> {
        ql_require!(c > 0.0, "c ({c}) must be positive");
        ql_require!(d >= 0.0, "d ({d}) must be non negative");
        ql_require!(a + d >= 0.0, "a+d ({a}+{d}) must be non negative");

        if b >= 0.0 {
            return Ok(());
        }

        // The one and only stationary point is a minimum if >= 0.
        let zero_first_derivative = 1.0 / c - a / b;
        if zero_first_derivative >= 0.0 {
            let bound = -(d * c) / (c * a / b - 1.0).exp();
            ql_require!(
                b >= bound,
                "b ({b}) less than {bound}: negative function value at stationary point {zero_first_derivative}"
            );
        }
        Ok(())
    }

    /// Creates a new `AbcdMathFunction` with parameters `a`, `b`, `c`, `d`.
    pub fn new(a: Real, b: Real, c: Real, d: Real) -> Result<Self> {
        Self::validate(a, b, c, d)?;

        let da = b - c * a;
        let db = -c * b;
        let pa = -(a + b / c) / c;
        let pb = -b / c;
        let dibc = b / c;
        let diacplusbcc = a / c + dibc / c;

        Ok(Self {
            a,
            b,
            c,
            d,
            abcd: vec![a, b, c, d],
            dabcd: vec![da, db, c, 0.0],
            da,
            db,
            pa,
            pb,
            k: 0.0,
            dibc,
            diacplusbcc,
        })
    }

    /// Creates a new `AbcdMathFunction` from a 4-element vector `[a, b, c, d]`.
    pub fn from_vec(abcd: Vec<Real>) -> Result<Self> {
        ql_require!(abcd.len() == 4, "abcd vector must have 4 elements");
        let (a, b, c, d) = (abcd[0], abcd[1], abcd[2], abcd[3]);
        Self::validate(a, b, c, d)?;

        let da = b - c * a;
        let db = -c * b;
        let pa = -(a + b / c) / c;
        let pb = -b / c;
        let dibc = b / c;
        let diacplusbcc = a / c + dibc / c;

        Ok(Self {
            a,
            b,
            c,
            d,
            abcd,
            dabcd: vec![da, db, c, 0.0],
            da,
            db,
            pa,
            pb,
            k: 0.0,
            dibc,
            diacplusbcc,
        })
    }

    /// Evaluates $f(t)$ at time $t$ (returns `0.0` for $t < 0$).
    pub fn value(&self, t: Time) -> Real {
        if t < 0.0 {
            0.0
        } else {
            (self.a + self.b * t) * (-self.c * t).exp() + self.d
        }
    }

    /// Returns the time at which the function reaches its maximum.
    pub fn maximum_location(&self) -> Time {
        if self.b == 0.0 {
            if self.a >= 0.0 {
                return 0.0;
            }
            return QL_MAX_REAL;
        }
        let zero_first_derivative = 1.0 / self.c - self.a / self.b;
        if zero_first_derivative > 0.0 {
            zero_first_derivative
        } else {
            0.0
        }
    }

    /// Returns the maximum value of the function.
    pub fn maximum_value(&self) -> Real {
        if self.b == 0.0 || self.a <= 0.0 {
            return self.d;
        }
        self.value(self.maximum_location())
    }

    /// Returns the asymptotic long-term value $f(\infty) = d$.
    pub const fn long_term_value(&self) -> Real {
        self.d
    }

    /// Evaluates the first derivative $f'(t)$ at time $t$ (returns `0.0` for $t < 0$).
    pub fn derivative(&self, t: Time) -> Real {
        if t < 0.0 {
            0.0
        } else {
            (self.da + self.db * t) * (-self.c * t).exp()
        }
    }

    /// Evaluates the indefinite integral $\int f(t)\,dt$ at time $t$ (returns `0.0` for $t < 0$).
    pub fn primitive(&self, t: Time) -> Real {
        if t < 0.0 {
            0.0
        } else {
            (self.pa + self.pb * t) * (-self.c * t).exp() + self.d * t + self.k
        }
    }

    /// Evaluates the definite integral $\int_{t_1}^{t_2} f(t)\,dt$.
    pub fn definite_integral(&self, t1: Time, t2: Time) -> Real {
        self.primitive(t2) - self.primitive(t1)
    }

    /// Parameter $a$.
    pub const fn a(&self) -> Real {
        self.a
    }

    /// Parameter $b$.
    pub const fn b(&self) -> Real {
        self.b
    }

    /// Parameter $c$.
    pub const fn c(&self) -> Real {
        self.c
    }

    /// Parameter $d$.
    pub const fn d(&self) -> Real {
        self.d
    }

    /// Returns `[a, b, c, d]`.
    pub fn coefficients(&self) -> &[Real] {
        &self.abcd
    }

    /// Returns the derivative coefficients `[b - c*a, -c*b, c, 0.0]`.
    pub fn derivative_coefficients(&self) -> &[Real] {
        &self.dabcd
    }

    /// Coefficients of an `AbcdMathFunction` defined as definite integral on a
    /// rolling window of length $\tau = t_2 - t$.
    pub fn definite_integral_coefficients(&self, t: Time, t2: Time) -> Vec<Real> {
        let dt = t2 - t;
        let expcdt = (-self.c * dt).exp();
        vec![
            self.diacplusbcc - (self.diacplusbcc + self.dibc * dt) * expcdt,
            self.dibc * (1.0 - expcdt),
            self.c,
            self.d * dt,
        ]
    }

    /// Coefficients of an `AbcdMathFunction` defined as definite derivative on a
    /// rolling window of length $\tau = t_2 - t$.
    pub fn definite_derivative_coefficients(&self, t: Time, t2: Time) -> Vec<Real> {
        let dt = t2 - t;
        let expcdt = (-self.c * dt).exp();
        let r1 = self.b * self.c / (1.0 - expcdt);
        let r0 = (self.a * self.c - self.b + r1 * dt * expcdt) / (1.0 - expcdt);
        vec![r0, r1, self.c, self.d / dt]
    }
}
