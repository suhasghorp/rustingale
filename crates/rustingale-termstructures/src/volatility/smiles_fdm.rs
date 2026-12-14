//! Internal 1-D finite-difference mesher and tridiagonal linear operator helpers
//! shared by ZABR local-vol PDE pricing and Andreasen-Huge volatility interpolation.

use rustingale_core::{QL_EPSILON, Real, Result, Size, close, ql_require};
use rustingale_math::interpolations::LinearInterpolation;

/// 1-D concentrating finite-difference grid matching `QuantLib::Concentrating1dMesher`.
#[derive(Debug, Clone)]
pub(crate) struct ConcentratingMesher1d {
    pub(crate) locations: Vec<Real>,
    pub(crate) dplus: Vec<Real>,
    pub(crate) dminus: Vec<Real>,
}

impl ConcentratingMesher1d {
    /// Builds a 1-D grid in `[start, end]` with `size` points, optionally concentrating
    /// around `(c_point, density)` and optionally forcing `c_point` onto a grid node.
    pub(crate) fn new(
        start: Real,
        end: Real,
        size: Size,
        c_point: Option<(Real, Real)>,
        require_c_point: bool,
    ) -> Result<Self> {
        ql_require!(size >= 2, "mesher size must be at least 2");
        ql_require!(end > start, "end must be larger than start");

        let mut locations = vec![0.0; size];
        let dx = 1.0 / ((size - 1) as Real);

        if let Some((cp, rel_density)) = c_point {
            let density = rel_density * (end - start);
            ql_require!(
                cp >= start && cp <= end,
                "c_point ({cp}) must be between start ({start}) and end ({end})"
            );
            ql_require!(density > 0.0, "density ({density}) must be positive");

            let c1 = ((start - cp) / density).asinh();
            let c2 = ((end - cp) / density).asinh();

            let transform = if require_c_point {
                let mut u = vec![0.0];
                let mut z = vec![0.0];
                if !close(cp, start) && !close(cp, end) {
                    let z0 = -c1 / (c2 - c1);
                    let u0 = ((z0 * ((size - 1) as Real)).round() as isize)
                        .clamp(1, (size as isize) - 2) as Real
                        / ((size - 1) as Real);
                    u.push(u0);
                    z.push(z0);
                }
                u.push(1.0);
                z.push(1.0);
                Some(LinearInterpolation::new(u, z)?)
            } else {
                None
            };

            for (i, loc) in locations.iter_mut().enumerate().take(size - 1).skip(1) {
                let x = (i as Real) * dx;
                let li = match &transform {
                    Some(t) => t.value_with_extrapolation(x, true)?,
                    None => x,
                };
                *loc = cp + density * (c1 * (1.0 - li) + c2 * li).sinh();
            }
        } else {
            ql_require!(
                !require_c_point,
                "c_point is required in grid but not given"
            );
            for (i, loc) in locations.iter_mut().enumerate().take(size - 1).skip(1) {
                *loc = start + (i as Real) * dx * (end - start);
            }
        }

        locations[0] = start;
        locations[size - 1] = end;

        let mut dplus = vec![Real::NAN; size];
        let mut dminus = vec![Real::NAN; size];
        for i in 0..(size - 1) {
            let diff = locations[i + 1] - locations[i];
            dplus[i] = diff;
            dminus[i + 1] = diff;
        }

        Ok(Self {
            locations,
            dplus,
            dminus,
        })
    }
}

/// 1-D tridiagonal linear operator matching `QuantLib::TripleBandLinearOp`.
#[derive(Debug, Clone)]
pub(crate) struct TripleBandOp1d {
    pub(crate) lower: Vec<Real>,
    pub(crate) diag: Vec<Real>,
    pub(crate) upper: Vec<Real>,
}

impl TripleBandOp1d {
    /// Creates a zero tridiagonal operator of dimension `n`.
    pub(crate) fn zeros(n: Size) -> Self {
        Self {
            lower: vec![0.0; n],
            diag: vec![0.0; n],
            upper: vec![0.0; n],
        }
    }

    /// Creates a 1-D first-derivative operator (`QuantLib::FirstDerivativeOp`).
    pub(crate) fn first_derivative(mesher: &ConcentratingMesher1d) -> Self {
        let n = mesher.locations.len();
        let mut op = Self::zeros(n);
        for i in 0..n {
            if i == 0 {
                let hp = mesher.dplus[0];
                op.lower[0] = 0.0;
                op.upper[0] = 1.0 / hp;
                op.diag[0] = -op.upper[0];
            } else if i == n - 1 {
                let hm = mesher.dminus[n - 1];
                op.diag[n - 1] = 1.0 / hm;
                op.lower[n - 1] = -op.diag[n - 1];
                op.upper[n - 1] = 0.0;
            } else {
                let hm = mesher.dminus[i];
                let hp = mesher.dplus[i];
                let zetam1 = hm * (hm + hp);
                let zeta0 = hm * hp;
                let zetap1 = hp * (hm + hp);
                op.lower[i] = -hp / zetam1;
                op.diag[i] = (hp - hm) / zeta0;
                op.upper[i] = hm / zetap1;
            }
        }
        op
    }

    /// Creates a 1-D second-derivative operator (`QuantLib::SecondDerivativeOp`).
    pub(crate) fn second_derivative(mesher: &ConcentratingMesher1d) -> Self {
        let n = mesher.locations.len();
        let mut op = Self::zeros(n);
        for i in 1..(n - 1) {
            let hm = mesher.dminus[i];
            let hp = mesher.dplus[i];
            let zetam1 = hm * (hm + hp);
            let zeta0 = hm * hp;
            let zetap1 = hp * (hm + hp);
            op.lower[i] = 2.0 / zetam1;
            op.diag[i] = -2.0 / zeta0;
            op.upper[i] = 2.0 / zetap1;
        }
        op
    }

    /// Scales each row `i` by `u[i]`.
    pub(crate) fn mult(&self, u: &[Real]) -> Self {
        let n = self.diag.len();
        let mut out = Self::zeros(n);
        for i in 0..n {
            let s = u[i];
            out.lower[i] = self.lower[i] * s;
            out.diag[i] = self.diag[i] * s;
            out.upper[i] = self.upper[i] * s;
        }
        out
    }

    /// Scales each row `i` by a scalar `s`.
    pub(crate) fn scale(&self, s: Real) -> Self {
        let n = self.diag.len();
        let mut out = Self::zeros(n);
        for i in 0..n {
            out.lower[i] = self.lower[i] * s;
            out.diag[i] = self.diag[i] * s;
            out.upper[i] = self.upper[i] * s;
        }
        out
    }

    /// Returns `self + other`.
    pub(crate) fn add(&self, other: &Self) -> Self {
        let n = self.diag.len();
        let mut out = Self::zeros(n);
        for i in 0..n {
            out.lower[i] = self.lower[i] + other.lower[i];
            out.diag[i] = self.diag[i] + other.diag[i];
            out.upper[i] = self.upper[i] + other.upper[i];
        }
        out
    }

    /// Computes `self = a * x + y` elementwise per row.
    pub(crate) fn axpy(&mut self, a: &[Real], x: &Self, y: &Self) {
        let n = self.diag.len();
        for i in 0..n {
            let s = a[i];
            self.lower[i] = y.lower[i] + s * x.lower[i];
            self.diag[i] = y.diag[i] + s * x.diag[i];
            self.upper[i] = y.upper[i] + s * x.upper[i];
        }
    }

    /// Computes `M * r`.
    pub(crate) fn apply(&self, r: &[Real]) -> Result<Vec<Real>> {
        let n = self.diag.len();
        ql_require!(r.len() == n, "inconsistent length of r");
        let mut out = vec![0.0; n];
        if n == 0 {
            return Ok(out);
        }
        if n == 1 {
            out[0] = r[0] * self.diag[0];
            return Ok(out);
        }
        out[0] = r[0] * self.diag[0] + r[1] * self.upper[0];
        for i in 1..(n - 1) {
            out[i] = r[i - 1] * self.lower[i] + r[i] * self.diag[i] + r[i + 1] * self.upper[i];
        }
        out[n - 1] = r[n - 2] * self.lower[n - 1] + r[n - 1] * self.diag[n - 1];
        Ok(out)
    }

    /// Solves `(a * M + b * I) * x = r` via the Thomas algorithm.
    pub(crate) fn solve_splitting(&self, r: &[Real], a: Real, b: Real) -> Result<Vec<Real>> {
        let n = self.diag.len();
        ql_require!(r.len() == n, "inconsistent size of rhs");
        ql_require!(n >= 2, "tridiagonal system requires at least 2 points");

        let mut temp = vec![0.0; n];
        let mut result = vec![0.0; n];

        let mut beta = a * self.diag[0] + b;
        ql_require!(
            beta.abs() > QL_EPSILON * 1e-12,
            "division by zero in tridiagonal solve"
        );
        beta = 1.0 / beta;
        result[0] = r[0] * beta;

        for j in 1..n {
            temp[j] = a * self.upper[j - 1] * beta;
            beta = b + a * (self.diag[j] - temp[j] * self.lower[j]);
            ql_require!(
                beta.abs() > QL_EPSILON * 1e-12,
                "division by zero in tridiagonal solve"
            );
            beta = 1.0 / beta;
            result[j] = (r[j] - a * self.lower[j] * result[j - 1]) * beta;
        }

        for j in (0..=(n - 2)).rev() {
            result[j] -= temp[j + 1] * result[j + 1];
        }

        Ok(result)
    }
}
