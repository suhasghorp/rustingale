//! Brent's minimization in one dimension, as in Boost's
//! `brent_find_minima`, which QuantLib uses.

use rustingale_core::{Real, Size};

/// The fraction of an interval that a golden-section step covers (Boost's
/// value, in single precision).
const GOLDEN: Real = 0.381_966_024_637_222_3;

/// Finds a local minimum of `f` in `[lower, upper]` by parabolic
/// interpolation, or golden sections where that fails. Returns where it is
/// and its value, after at most `max_evaluations` steps.
///
/// The abscissa has about `bits` correct bits; more than half of a double's
/// 53 cannot be had, and are not tried for.
pub fn brent_minimum(
    mut f: impl FnMut(Real) -> Real,
    lower: Real,
    upper: Real,
    bits: i32,
    max_evaluations: Size,
) -> (Real, Real) {
    let tolerance = Real::from(1 - bits.min(26)).exp2();
    let (mut min, mut max) = (lower, upper);
    // the best point so far, the second best and the third
    let (mut x, mut w, mut v) = (max, max, max);
    let mut fx = f(x);
    let (mut fw, mut fv) = (fx, fx);
    // the last step and the one before
    let (mut step, mut previous) = (0.0_f64, 0.0_f64);

    for _ in 0..max_evaluations {
        let middle = f64::midpoint(min, max);
        let smallest = tolerance * x.abs() + tolerance / 4.0;
        if (x - middle).abs() <= 2.0 * smallest - (max - min) / 2.0 {
            break;
        }

        let mut golden = true;
        if previous.abs() > smallest {
            let r = (x - w) * (fx - fv);
            let mut q = (x - v) * (fx - fw);
            let mut p = (x - v) * q - (x - w) * r;
            q = 2.0 * (q - r);
            if q > 0.0 {
                p = -p;
            }
            q = q.abs();
            let before = previous;
            previous = step;
            if p.abs() < (q * before / 2.0).abs() && p > q * (min - x) && p < q * (max - x) {
                golden = false;
                step = p / q;
                let u = x + step;
                if u - min < 2.0 * smallest || max - u < 2.0 * smallest {
                    step = if middle < x { -smallest } else { smallest };
                }
            }
        }
        if golden {
            previous = if x >= middle { min - x } else { max - x };
            step = GOLDEN * previous;
        }

        let u = if step.abs() >= smallest {
            x + step
        } else if step > 0.0 {
            x + smallest
        } else {
            x - smallest
        };
        let fu = f(u);
        if fu <= fx {
            if u >= x {
                min = x;
            } else {
                max = x;
            }
            (v, w, x) = (w, x, u);
            (fv, fw, fx) = (fw, fx, fu);
        } else {
            if u < x {
                min = u;
            } else {
                max = u;
            }
            #[expect(clippy::float_cmp, reason = "the points are copies of each other")]
            if fu <= fw || w == x {
                (v, w) = (w, u);
                (fv, fw) = (fw, fu);
            } else if fu <= fv || v == x || v == w {
                v = u;
                fv = fu;
            }
        }
    }
    (x, fx)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn smooth_minima_are_found() {
        let (x, value) = brent_minimum(|x| (x - 2.0).powi(2) + 3.0, 0.0, 5.0, 26, 100);
        assert!((x - 2.0).abs() < 1e-7);
        assert!((value - 3.0).abs() < 1e-14);

        let mut evaluations = 0;
        let f = |x: Real| {
            evaluations += 1;
            x.powi(4) - 3.0 * x.powi(3) + 2.0 + x.sin()
        };
        let (x, value) = brent_minimum(f, 0.5, 4.0, 26, 100);
        let slope = 4.0 * x.powi(3) - 9.0 * x * x + x.cos();
        assert!(slope.abs() < 1e-6, "{x} {slope}");
        assert!((value - (x.powi(4) - 3.0 * x.powi(3) + 2.0 + x.sin())).abs() < 1e-15);
        assert!(evaluations < 40);
    }

    #[test]
    fn a_minimum_at_an_end_is_found_and_the_budget_respected() {
        let (x, _) = brent_minimum(|x| x, 1.0, 2.0, 26, 200);
        assert!((x - 1.0).abs() < 1e-6);
        let (x, _) = brent_minimum(|x| x, 1.0, 2.0, 26, 1);
        assert!(x > 1.5);
    }
}
