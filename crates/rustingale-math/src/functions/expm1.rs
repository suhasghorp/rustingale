//! Complex-valued `expm1` and `log1p` matching `ql/math/expm1.{hpp,cpp}`.

use num_complex::Complex64;

/// Evaluates $\exp(z) - 1$ accurately for small complex arguments $z$
/// (`QuantLib::expm1`).
pub fn expm1(z: Complex64) -> Complex64 {
    if z.norm() < 1.0 {
        let a = z.re;
        let b = z.im;
        let exp_1 = a.exp_m1();
        let sin_half_b = (0.5 * b).sin();
        let cos_1 = -2.0 * sin_half_b * sin_half_b;

        Complex64::new(exp_1 * cos_1 + exp_1 + cos_1, b.sin() * a.exp())
    } else {
        z.exp() - 1.0
    }
}

/// Evaluates $\ln(1 + z)$ accurately for small complex arguments $z$
/// (`QuantLib::log1p`).
pub fn log1p(z: Complex64) -> Complex64 {
    let a = z.re;
    let b = z.im;
    if a.abs() < 0.5 && b.abs() < 0.5 {
        Complex64::new(0.5 * (a * a + 2.0 * a + b * b).ln_1p(), (1.0 + z).arg())
    } else {
        (1.0 + z).ln()
    }
}
