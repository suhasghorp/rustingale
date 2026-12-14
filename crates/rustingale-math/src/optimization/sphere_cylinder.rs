//! Sphere-cylinder intersection optimizer matching `ql/math/optimization/spherecylinder.{hpp,cpp}`.

use rustingale_core::{Natural, Real, Result, Size, ql_require};

fn brent_minimize<F: Fn(Real) -> Real>(
    mut low: Real,
    mid: Real,
    mut high: Real,
    tolerance: Real,
    max_it: Size,
    objective_function: F,
) -> Real {
    let w = 0.5 * (3.0 - 5.0_f64.sqrt());
    let mut x = if mid > low && mid < high {
        mid
    } else {
        w * low + (1.0 - w) * high
    };

    let mut mid_value = objective_function(x);
    let mut iterations: Size = 0;

    while high - low > tolerance && iterations < max_it {
        if x - low > high - x {
            let tentative_new_mid = w * low + (1.0 - w) * x;
            let tentative_new_mid_value = objective_function(tentative_new_mid);
            if tentative_new_mid_value < mid_value {
                high = x;
                x = tentative_new_mid;
                mid_value = tentative_new_mid_value;
            } else {
                low = tentative_new_mid;
            }
        } else {
            let tentative_new_mid = w * x + (1.0 - w) * high;
            let tentative_new_mid_value = objective_function(tentative_new_mid);
            if tentative_new_mid_value < mid_value {
                low = x;
                x = tentative_new_mid;
                mid_value = tentative_new_mid_value;
            } else {
                high = tentative_new_mid;
            }
        }
        iterations += 1;
    }
    x
}

/// Finds the closest point on the intersection of a sphere centered at the origin of radius `r`
/// and a vertical cylinder centered at `(alpha, 0)` of radius `s` to a target point `(z1, z2, z3)`
/// (`QuantLib::SphereCylinderOptimizer`).
#[derive(Debug, Clone, Copy)]
pub struct SphereCylinderOptimizer {
    r: Real,
    s: Real,
    alpha: Real,
    z1: Real,
    z2: Real,
    z3: Real,
    top_value: Real,
    bottom_value: Real,
    non_empty: bool,
    zweight: Real,
}

impl SphereCylinderOptimizer {
    /// Creates a `SphereCylinderOptimizer`.
    pub fn new(
        r: Real,
        mut s: Real,
        alpha: Real,
        z1: Real,
        z2: Real,
        z3: Real,
        zweight: Real,
    ) -> Result<Self> {
        ql_require!(r > 0.0, "sphere must have positive radius");
        s = s.max(0.0);
        ql_require!(alpha > 0.0, "cylinder centre must have positive coordinate");

        let non_empty = (alpha - s).abs() <= r;
        let cylinder_inside = r * r - (s + alpha) * (s + alpha);

        let bottom_value = alpha - s;
        let top_value = if cylinder_inside > 0.0 {
            alpha + s
        } else {
            let tmp = r * r - (s * s + alpha * alpha);
            if tmp <= 0.0 {
                let top_value2 = (s * s - tmp * tmp / (4.0 * alpha * alpha)).sqrt();
                alpha - (s * s - top_value2 * top_value2).sqrt()
            } else {
                alpha + tmp / (2.0 * alpha)
            }
        };

        Ok(Self {
            r,
            s,
            alpha,
            z1,
            z2,
            z3,
            top_value,
            bottom_value,
            non_empty,
            zweight,
        })
    }

    /// Returns `true` if the sphere and cylinder intersect.
    pub const fn is_intersection_non_empty(&self) -> bool {
        self.non_empty
    }

    fn objective_function(&self, x1: Real) -> Real {
        let x2_sq = self.s * self.s - (x1 - self.alpha) * (x1 - self.alpha);
        let x2 = if x2_sq >= 0.0 { x2_sq.sqrt() } else { 0.0 };
        let x3 = (self.r * self.r - x1 * x1 - x2 * x2).sqrt();

        (x1 - self.z1) * (x1 - self.z1)
            + (x2 - self.z2) * (x2 - self.z2)
            + (x3 - self.z3) * (x3 - self.z3) * self.zweight
    }

    /// Finds the closest point on the intersection using golden-section Brent minimization.
    pub fn find_closest(&self, max_iterations: Size, tolerance: Real) -> (Real, Real, Real) {
        let (x1, _, _) = self.find_by_projection();
        let y1 = brent_minimize(
            self.bottom_value,
            x1,
            self.top_value,
            tolerance,
            max_iterations,
            |x| self.objective_function(x),
        );
        let y2 = (self.s * self.s - (y1 - self.alpha) * (y1 - self.alpha)).sqrt();
        let y3 = (self.r * self.r - y1 * y1 - y2 * y2).sqrt();
        (y1, y2, y3)
    }

    /// Projects `(z1, z2, z3)` onto the cylinder and clamps onto the sphere if outside.
    ///
    /// Returns `(y1, y2, y3)` and whether the intersection is non-empty (via `find_by_projection_checked`).
    pub fn find_by_projection(&self) -> (Real, Real, Real) {
        self.find_by_projection_checked().0
    }

    /// Projects `(z1, z2, z3)` onto the cylinder and returns `((y1, y2, y3), is_valid)`.
    pub fn find_by_projection_checked(&self) -> ((Real, Real, Real), bool) {
        let z1_moved = self.z1 - self.alpha;
        let distance = (z1_moved * z1_moved + self.z2 * self.z2).sqrt();
        let scale = self.s / distance;
        let y1_moved = z1_moved * scale;
        let y1 = self.alpha + y1_moved;
        let y2 = scale * self.z2;
        let residual = self.r * self.r - y1 * y1 - y2 * y2;
        if residual >= 0.0 {
            return ((y1, y2, residual.sqrt()), true);
        }
        if !self.is_intersection_non_empty() {
            return ((y1, y2, 0.0), false);
        }
        let y1_top = self.top_value;
        let y2_top = (self.r * self.r - y1_top * y1_top).sqrt();
        ((y1_top, y2_top, 0.0), true)
    }
}

/// Convenience function finding the closest point on the sphere-cylinder intersection
/// (`QuantLib::sphereCylinderOptimizerClosest`).
#[expect(clippy::too_many_arguments, reason = "mirrors QuantLib C++ signature")]
pub fn sphere_cylinder_optimizer_closest(
    r: Real,
    s: Real,
    alpha: Real,
    z1: Real,
    z2: Real,
    z3: Real,
    max_iterations: Natural,
    tolerance: Real,
    final_weight: Real,
) -> Result<[Real; 3]> {
    let optimizer = SphereCylinderOptimizer::new(r, s, alpha, z1, z2, z3, final_weight)?;
    ql_require!(
        optimizer.is_intersection_non_empty(),
        "intersection empty so no solution"
    );
    let (y0, y1, y2) = if max_iterations == 0 {
        optimizer.find_by_projection()
    } else {
        optimizer.find_closest(max_iterations as Size, tolerance)
    };
    Ok([y0, y1, y2])
}
