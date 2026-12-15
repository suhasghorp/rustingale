//! Modified Bessel functions of the first and second kind matching
//! `ql/math/modifiedbessel.{hpp,cpp}`.

use crate::functions::gamma::GammaFunction;
use num_complex::Complex64;
use rustingale_core::constants::{M_PI, M_PI_2};
use rustingale_core::{QL_EPSILON, QlError, Real, Result, Size, ql_require};
use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub};

/// Euler-Mascheroni constant $\gamma$.
const EULER_MASCHERONI: Real = 0.577_215_664_901_532_860_606_512_090_082_402_43;

/// Digamma function $\psi(m)$ for positive integer $m$:
/// $\psi(1) = -\gamma$ and $\psi(m) = -\gamma + \sum_{j=1}^{m-1} 1/j$.
fn digamma_integer(m: Size) -> Real {
    let mut s = -EULER_MASCHERONI;
    for j in 1..m {
        s += 1.0 / (j as Real);
    }
    s
}

mod sealed {
    use num_complex::Complex64;
    use rustingale_core::Real;

    pub trait Sealed {}
    impl Sealed for Real {}
    impl Sealed for Complex64 {}
}

/// Internal numeric abstraction supporting both [`Real`] and [`Complex64`] in
/// QuantLib's modified Bessel function algorithms.
pub trait ModifiedBesselArg:
    sealed::Sealed
    + Copy
    + Add<Output = Self>
    + AddAssign
    + Sub<Output = Self>
    + Mul<Output = Self>
    + MulAssign
    + Div<Output = Self>
    + Neg<Output = Self>
{
    /// Constructs a value from a real scalar.
    fn from_real(r: Real) -> Self;
    /// Imaginary unit for complex arguments, or `0.0` for real arguments.
    fn imag_unit() -> Self;
    /// Absolute value (magnitude).
    fn abs_val(self) -> Real;
    /// Complex/real exponential $\exp(z)$.
    fn exp_val(self) -> Self;
    /// Complex/real natural logarithm $\ln(z)$.
    fn ln_val(self) -> Self;
    /// Complex/real square root $\sqrt{z}$.
    fn sqrt_val(self) -> Self;
    /// Real power $z^{\nu}$.
    fn pow_real(self, nu: Real) -> Self;
    /// Multiply by a real scalar.
    fn scale_real(self, r: Real) -> Self;
    /// Divide by a real scalar.
    fn div_real(self, r: Real) -> Self;
    /// Evaluates unweighted $I_\nu(x)$.
    fn bessel_i(nu: Real, x: Self) -> Result<Self>;
    /// Evaluates unweighted $K_\nu(x)$.
    fn bessel_k(nu: Real, x: Self) -> Result<Self>;
    /// Evaluates exponentially weighted $e^{-x} I_\nu(x)$.
    fn bessel_i_weighted(nu: Real, x: Self) -> Result<Self>;
    /// Evaluates exponentially weighted $e^{-x} K_\nu(x)$.
    fn bessel_k_weighted(nu: Real, x: Self) -> Result<Self>;
}

trait Weight<T: ModifiedBesselArg> {
    fn weight_small_x(x: T) -> T;
    fn weight1_large_x(x: T) -> T;
    fn weight2_large_x(x: T) -> T;
}

struct Unweighted;
struct ExponentiallyWeighted;

impl<T: ModifiedBesselArg> Weight<T> for Unweighted {
    #[inline]
    fn weight_small_x(_x: T) -> T {
        T::from_real(1.0)
    }

    #[inline]
    fn weight1_large_x(x: T) -> T {
        x.exp_val()
    }

    #[inline]
    fn weight2_large_x(x: T) -> T {
        (-x).exp_val()
    }
}

impl<T: ModifiedBesselArg> Weight<T> for ExponentiallyWeighted {
    #[inline]
    fn weight_small_x(x: T) -> T {
        (-x).exp_val()
    }

    #[inline]
    fn weight1_large_x(_x: T) -> T {
        T::from_real(1.0)
    }

    #[inline]
    fn weight2_large_x(x: T) -> T {
        (x.scale_real(-2.0)).exp_val()
    }
}

fn modified_bessel_i_impl<T: ModifiedBesselArg, W: Weight<T>>(nu: Real, x: T) -> Result<T> {
    if x.abs_val() < 13.0 {
        let alpha = x
            .scale_real(0.5)
            .pow_real(nu)
            .div_real(GammaFunction.value(1.0 + nu));
        let y = (x * x).scale_real(0.25);
        let mut k: Size = 1;
        let mut sum = alpha;
        let mut b_k = alpha;

        loop {
            let kf = k as Real;
            b_k *= y.div_real(kf * (kf + nu));
            if b_k.abs_val() > sum.abs_val() * QL_EPSILON {
                sum += b_k;
                k += 1;
                if k >= 1000 {
                    return Err(QlError::NotConverged("max iterations exceeded".to_string()));
                }
            } else {
                break;
            }
        }
        Ok(sum * W::weight_small_x(x))
    } else {
        let mut na_k = 1.0;
        let mut sign = 1.0;
        let mut da_k = T::from_real(1.0);
        let mut s1 = T::from_real(1.0);
        let mut s2 = T::from_real(1.0);

        for k in 1..30_usize {
            sign *= -1.0;
            let odd = 2.0 * (k as Real) - 1.0;
            na_k *= 4.0 * nu * nu - odd * odd;
            da_k *= x.scale_real(8.0 * (k as Real));
            let a_k = T::from_real(na_k) / da_k;

            s2 += a_k;
            s1 += a_k.scale_real(sign);
        }

        let i = T::imag_unit();
        let inv_sqrt = T::from_real(1.0) / x.scale_real(2.0 * M_PI).sqrt_val();
        Ok(inv_sqrt
            * (W::weight1_large_x(x) * s1
                + i * (i.scale_real(nu * M_PI)).exp_val() * W::weight2_large_x(x) * s2))
    }
}

/// Precomputed evaluator for real-valued exponentially weighted modified Bessel functions
/// $e^{-x} I_\nu(x)$ (`x >= 0`) at a fixed order $\nu$.
#[derive(Debug, Clone)]
pub struct ExponentiallyWeightedBesselI {
    nu: Real,
    inv_gamma_1_plus_nu: Real,
    asymp_coeffs: [Real; 29],
}

impl ExponentiallyWeightedBesselI {
    /// Precomputes constants depending only on order `nu`.
    pub fn new(nu: Real) -> Self {
        let inv_gamma_1_plus_nu = 1.0 / GammaFunction.value(1.0 + nu);
        let four_nu_sq = 4.0 * nu * nu;
        let mut asymp_coeffs = [0.0; 29];
        for (idx, dst) in asymp_coeffs.iter_mut().enumerate() {
            let k = idx + 1;
            let odd = 2.0 * (k as Real) - 1.0;
            *dst = -(four_nu_sq - odd * odd) / (8.0 * (k as Real));
        }
        Self {
            nu,
            inv_gamma_1_plus_nu,
            asymp_coeffs,
        }
    }

    /// Evaluates $e^{-x} I_\nu(x)$ for `x >= 0`.
    #[inline]
    pub fn eval(&self, x: Real) -> Result<Real> {
        let half_x_pow_nu = if x < 13.0 {
            (0.5 * x).powf(self.nu)
        } else {
            0.0
        };
        self.eval_with_half_x_pow(x, half_x_pow_nu)
    }

    /// Evaluates $e^{-x} I_\nu(x)$ for `x >= 0` using a caller-supplied `(x / 2)^nu`
    /// (only read when `x < 13.0`).
    #[inline]
    pub fn eval_with_half_x_pow(&self, x: Real, half_x_pow_nu: Real) -> Result<Real> {
        ql_require!(
            x >= 0.0,
            "negative argument requires complex version of modifiedBesselFunction"
        );
        if x < 13.0 {
            let alpha = half_x_pow_nu * self.inv_gamma_1_plus_nu;
            let y = 0.25 * x * x;
            let mut k: Size = 1;
            let mut sum = alpha;
            let mut b_k = alpha;

            loop {
                let kf = k as Real;
                b_k *= y / (kf * (kf + self.nu));
                if b_k.abs() > sum.abs() * QL_EPSILON {
                    sum += b_k;
                    k += 1;
                    if k >= 1000 {
                        return Err(QlError::NotConverged("max iterations exceeded".to_string()));
                    }
                } else {
                    break;
                }
            }
            Ok(sum * (-x).exp())
        } else {
            let inv_x = 1.0 / x;
            let mut term = 1.0;
            let mut s1 = 1.0;
            for &c in &self.asymp_coeffs {
                term *= c * inv_x;
                s1 += term;
            }
            Ok(s1 / (2.0 * M_PI * x).sqrt())
        }
    }
}

/// $K_n(x)$ for integer $n \ge 0$, Abramowitz & Stegun 9.6.11.
fn modified_bessel_k_integer_impl<T: ModifiedBesselArg, W: Weight<T>>(n: Size, x: T) -> Result<T> {
    let half = x.scale_real(0.5);
    let y = half * half;

    let mut sum1 = T::from_real(0.0);
    if n > 0 {
        let mut coeff = 1.0;
        for j in 1..n {
            coeff *= j as Real;
        }
        let mut minus_y = T::from_real(1.0);
        let mut k_factorial = 1.0;
        for k in 0..n {
            if k > 0 {
                k_factorial *= k as Real;
                coeff /= (n - k) as Real;
                minus_y *= -y;
            }
            sum1 += minus_y.scale_real(coeff / k_factorial);
        }
        sum1 *= half.pow_real(-(n as Real)).scale_real(0.5);
    }

    let sign = if n % 2 == 0 { -1.0 } else { 1.0 };
    let sum2 =
        half.ln_val().scale_real(sign) * modified_bessel_i_impl::<T, Unweighted>(n as Real, x)?;

    let mut sum3 = T::from_real(0.0);
    let mut y_power = T::from_real(1.0);
    let mut k_factorial = 1.0;
    let mut nk_factorial = 1.0;
    for j in 1..=n {
        nk_factorial *= j as Real;
    }
    for k in 0..1000_usize {
        if k > 0 {
            k_factorial *= k as Real;
            nk_factorial *= (n + k) as Real;
            y_power *= y;
        }
        let term = y_power
            .scale_real(digamma_integer(k + 1) + digamma_integer(n + k + 1))
            .div_real(k_factorial * nk_factorial);
        sum3 += term;
        if k > 2 && term.abs_val() <= sum3.abs_val() * QL_EPSILON {
            break;
        }
    }
    sum3 *= half.pow_real(n as Real).scale_real(-sign * 0.5);

    Ok((sum1 + sum2 + sum3) * W::weight_small_x(x))
}

fn modified_bessel_k_impl<T: ModifiedBesselArg, W: Weight<T>>(nu: Real, x: T) -> Result<T> {
    if x.abs_val() >= 13.0 {
        let mut na_k = 1.0;
        let mut da_k = T::from_real(1.0);
        let mut s = T::from_real(1.0);

        for k in 1..30_usize {
            let odd = 2.0 * (k as Real) - 1.0;
            na_k *= 4.0 * nu * nu - odd * odd;
            da_k *= x.scale_real(8.0 * (k as Real));
            s += T::from_real(na_k) / da_k;
        }

        return Ok((T::from_real(M_PI) / x.scale_real(2.0)).sqrt_val() * W::weight2_large_x(x) * s);
    }

    let nearest = (nu.abs() + 0.5).floor();
    if (nu.abs() - nearest).abs() < 1e-9 {
        return modified_bessel_k_integer_impl::<T, W>(nearest as Size, x);
    }

    let diff = modified_bessel_i_impl::<T, W>(-nu, x)? - modified_bessel_i_impl::<T, W>(nu, x)?;
    Ok(diff.scale_real(M_PI_2 / (M_PI * nu).sin()))
}

impl ModifiedBesselArg for Real {
    #[inline]
    fn from_real(r: Real) -> Self {
        r
    }

    #[inline]
    fn imag_unit() -> Self {
        0.0
    }

    #[inline]
    fn abs_val(self) -> Real {
        self.abs()
    }

    #[inline]
    fn exp_val(self) -> Self {
        self.exp()
    }

    #[inline]
    fn ln_val(self) -> Self {
        self.ln()
    }

    #[inline]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }

    #[inline]
    fn pow_real(self, nu: Real) -> Self {
        self.powf(nu)
    }

    #[inline]
    fn scale_real(self, r: Real) -> Self {
        self * r
    }

    #[inline]
    fn div_real(self, r: Real) -> Self {
        self / r
    }

    fn bessel_i(nu: Real, x: Self) -> Result<Self> {
        ql_require!(
            x >= 0.0,
            "negative argument requires complex version of modifiedBesselFunction"
        );
        modified_bessel_i_impl::<Real, Unweighted>(nu, x)
    }

    fn bessel_k(nu: Real, x: Self) -> Result<Self> {
        modified_bessel_k_impl::<Real, Unweighted>(nu, x)
    }

    fn bessel_i_weighted(nu: Real, x: Self) -> Result<Self> {
        ql_require!(
            x >= 0.0,
            "negative argument requires complex version of modifiedBesselFunction"
        );
        modified_bessel_i_impl::<Real, ExponentiallyWeighted>(nu, x)
    }

    fn bessel_k_weighted(nu: Real, x: Self) -> Result<Self> {
        modified_bessel_k_impl::<Real, ExponentiallyWeighted>(nu, x)
    }
}

impl ModifiedBesselArg for Complex64 {
    #[inline]
    fn from_real(r: Real) -> Self {
        Self::new(r, 0.0)
    }

    #[inline]
    fn imag_unit() -> Self {
        Self::new(0.0, 1.0)
    }

    #[inline]
    fn abs_val(self) -> Real {
        self.norm()
    }

    #[inline]
    fn exp_val(self) -> Self {
        self.exp()
    }

    #[inline]
    fn ln_val(self) -> Self {
        self.ln()
    }

    #[inline]
    fn sqrt_val(self) -> Self {
        self.sqrt()
    }

    #[inline]
    fn pow_real(self, nu: Real) -> Self {
        self.powf(nu)
    }

    #[inline]
    fn scale_real(self, r: Real) -> Self {
        self * r
    }

    #[inline]
    fn div_real(self, r: Real) -> Self {
        self / r
    }

    fn bessel_i(nu: Real, z: Self) -> Result<Self> {
        if z.im == 0.0 && z.re >= 0.0 {
            return Ok(Self::new(Real::bessel_i(nu, z.re)?, 0.0));
        }
        modified_bessel_i_impl::<Self, Unweighted>(nu, z)
    }

    fn bessel_k(nu: Real, z: Self) -> Result<Self> {
        if z.im == 0.0 && z.re >= 0.0 {
            return Ok(Self::new(Real::bessel_k(nu, z.re)?, 0.0));
        }
        modified_bessel_k_impl::<Self, Unweighted>(nu, z)
    }

    fn bessel_i_weighted(nu: Real, z: Self) -> Result<Self> {
        if z.im == 0.0 && z.re >= 0.0 {
            return Ok(Self::new(Real::bessel_i_weighted(nu, z.re)?, 0.0));
        }
        modified_bessel_i_impl::<Self, ExponentiallyWeighted>(nu, z)
    }

    fn bessel_k_weighted(nu: Real, z: Self) -> Result<Self> {
        if z.im == 0.0 && z.re >= 0.0 {
            return Ok(Self::new(Real::bessel_k_weighted(nu, z.re)?, 0.0));
        }
        modified_bessel_k_impl::<Self, ExponentiallyWeighted>(nu, z)
    }
}

/// Evaluates the modified Bessel function of the first kind $I_\nu(x)$ for either
/// [`Real`] or [`Complex64`] argument (`QuantLib::modifiedBesselFunction_i`).
pub fn modified_bessel_function_i<T: ModifiedBesselArg>(nu: Real, x: T) -> Result<T> {
    T::bessel_i(nu, x)
}

/// Evaluates the modified Bessel function of the second kind $K_\nu(x)$ for either
/// [`Real`] or [`Complex64`] argument (`QuantLib::modifiedBesselFunction_k`).
pub fn modified_bessel_function_k<T: ModifiedBesselArg>(nu: Real, x: T) -> Result<T> {
    T::bessel_k(nu, x)
}

/// Evaluates the exponentially weighted modified Bessel function of the first kind
/// $e^{-x} I_\nu(x)$ for either [`Real`] or [`Complex64`] argument
/// (`QuantLib::modifiedBesselFunction_i_exponentiallyWeighted`).
pub fn modified_bessel_function_i_exponentially_weighted<T: ModifiedBesselArg>(
    nu: Real,
    x: T,
) -> Result<T> {
    T::bessel_i_weighted(nu, x)
}

/// Evaluates the exponentially weighted modified Bessel function of the second kind
/// $e^{-x} K_\nu(x)$ for either [`Real`] or [`Complex64`] argument
/// (`QuantLib::modifiedBesselFunction_k_exponentiallyWeighted`).
pub fn modified_bessel_function_k_exponentially_weighted<T: ModifiedBesselArg>(
    nu: Real,
    x: T,
) -> Result<T> {
    T::bessel_k_weighted(nu, x)
}
