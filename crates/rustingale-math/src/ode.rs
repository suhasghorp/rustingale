//! Ordinary and fractional differential equation solvers matching `ql/math/ode/`.
//!
//! Includes:
//! - [`AdaptiveRungeKutta`]: 5th-order Cash-Karp adaptive Runge-Kutta ODE integrator
//!   (`ql/math/ode/adaptiverungekutta.hpp`) supporting `Real` and `Complex64` systems.
//! - [`FractionalAdams`], [`RiemannLiouvilleWeights`], and [`riemann_liouville_integral`]
//!   (`ql/math/ode/fractionaladams.hpp`).
//! - [`FractionalKernelApproximation`] (`ql/math/ode/fractionalkernelapproximation.hpp`).

use crate::array::Array;
use num_complex::Complex64;
use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use std::f64::consts::PI;
use std::marker::PhantomData;

/// Scalar field supported by [`AdaptiveRungeKutta`] and [`FractionalAdams`]
/// (`Real` and `Complex64`).
pub trait OdeScalar: Copy + Clone + Default {
    /// Additive identity.
    fn zero() -> Self;
    /// Absolute value / complex modulus.
    fn abs_val(self) -> Real;
    /// Addition.
    fn add(self, rhs: Self) -> Self;
    /// Real scalar multiplication.
    fn scale(self, s: Real) -> Self;
    /// Division by a real scalar.
    fn div_real(self, s: Real) -> Self;
}

impl OdeScalar for Real {
    #[inline]
    fn zero() -> Self {
        0.0
    }
    #[inline]
    fn abs_val(self) -> Real {
        self.abs()
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn scale(self, s: Real) -> Self {
        self * s
    }
    #[inline]
    fn div_real(self, s: Real) -> Self {
        self / s
    }
}

impl OdeScalar for Complex64 {
    #[inline]
    fn zero() -> Self {
        Self::new(0.0, 0.0)
    }
    #[inline]
    fn abs_val(self) -> Real {
        self.norm()
    }
    #[inline]
    fn add(self, rhs: Self) -> Self {
        self + rhs
    }
    #[inline]
    fn scale(self, s: Real) -> Self {
        self * s
    }
    #[inline]
    fn div_real(self, s: Real) -> Self {
        self / s
    }
}

/// Cash-Karp adaptive Runge-Kutta ODE integrator (Numerical Recipes Ch. 16.2),
/// matching `QuantLib::AdaptiveRungeKutta<T>`.
#[derive(Debug, Clone, Copy)]
pub struct AdaptiveRungeKutta<T: OdeScalar = Real> {
    eps: Real,
    h1: Real,
    hmin: Real,
    _marker: PhantomData<T>,
}

impl<T: OdeScalar> Default for AdaptiveRungeKutta<T> {
    fn default() -> Self {
        Self::new(1.0e-6, 1.0e-4, 0.0)
    }
}

impl<T: OdeScalar> AdaptiveRungeKutta<T> {
    const A2: Real = 0.2;
    const A3: Real = 0.3;
    const A4: Real = 0.6;
    const A5: Real = 1.0;
    const A6: Real = 0.875;
    const B21: Real = 0.2;
    const B31: Real = 3.0 / 40.0;
    const B32: Real = 9.0 / 40.0;
    const B41: Real = 0.3;
    const B42: Real = -0.9;
    const B43: Real = 1.2;
    const B51: Real = -11.0 / 54.0;
    const B52: Real = 2.5;
    const B53: Real = -70.0 / 27.0;
    const B54: Real = 35.0 / 27.0;
    const B61: Real = 1631.0 / 55296.0;
    const B62: Real = 175.0 / 512.0;
    const B63: Real = 575.0 / 13824.0;
    const B64: Real = 44275.0 / 110592.0;
    const B65: Real = 253.0 / 4096.0;
    const C1: Real = 37.0 / 378.0;
    const C3: Real = 250.0 / 621.0;
    const C4: Real = 125.0 / 594.0;
    const C6: Real = 512.0 / 1771.0;
    const DC1: Real = Self::C1 - 2825.0 / 27648.0;
    const DC3: Real = Self::C3 - 18575.0 / 48384.0;
    const DC4: Real = Self::C4 - 13525.0 / 55296.0;
    const DC5: Real = -277.0 / 14336.0;
    const DC6: Real = Self::C6 - 0.25;

    const MAXSTP: Size = 10000;
    const TINY: Real = 1.0e-30;
    const SAFETY: Real = 0.9;
    const PGROW: Real = -0.2;
    const PSHRINK: Real = -0.25;
    const ERRCON: Real = 1.89e-4;

    /// Constructs an adaptive Runge-Kutta solver with prescribed error tolerance `eps`,
    /// initial step size `h1`, and minimum allowed step size `hmin`.
    pub fn new(eps: Real, h1: Real, hmin: Real) -> Self {
        Self {
            eps,
            h1,
            hmin,
            _marker: PhantomData,
        }
    }

    /// Integrates the ODE system $y'(x) = F(x, y(x))$ from `x1` to `x2` with initial condition
    /// $y(x_1) = y_1$.
    pub fn integrate<F>(&self, ode: F, y1: &[T], x1: Real, x2: Real) -> Result<Vec<T>>
    where
        F: Fn(Real, &[T]) -> Vec<T>,
    {
        let n = y1.len();
        let mut ak = vec![T::zero(); n];
        self.integrate_into(
            |x, y, out| {
                ak = ode(x, y);
                out.copy_from_slice(&ak);
            },
            y1,
            x1,
            x2,
        )
    }

    /// Allocation-free integration writing each derivative evaluation into `out`.
    pub fn integrate_into<F>(&self, mut ode: F, y1: &[T], x1: Real, x2: Real) -> Result<Vec<T>>
    where
        F: FnMut(Real, &[T], &mut [T]),
    {
        let n = y1.len();
        let mut y = y1.to_vec();
        let mut y_scale = vec![0.0; n];
        let mut dydx = vec![T::zero(); n];
        let mut yerr = vec![T::zero(); n];
        let mut ytemp = vec![T::zero(); n];
        let mut ak2 = vec![T::zero(); n];
        let mut ak3 = vec![T::zero(); n];
        let mut ak4 = vec![T::zero(); n];
        let mut ak5 = vec![T::zero(); n];
        let mut ak6 = vec![T::zero(); n];
        let mut ws = RkWorkspace {
            yerr: &mut yerr,
            ytemp: &mut ytemp,
            ak2: &mut ak2,
            ak3: &mut ak3,
            ak4: &mut ak4,
            ak5: &mut ak5,
            ak6: &mut ak6,
            yout: vec![T::zero(); n],
        };
        let mut x = x1;
        let mut h = self.h1 * if x1 <= x2 { 1.0 } else { -1.0 };

        for _nstp in 1..=Self::MAXSTP {
            ode(x, &y, &mut dydx);
            for i in 0..n {
                y_scale[i] = y[i].abs_val() + dydx[i].scale(h).abs_val() + Self::TINY;
            }
            if (x + h - x2) * (x + h - x1) > 0.0 {
                h = x2 - x;
            }
            let hnext = self.rkqs(&mut y, &dydx, &mut x, h, &y_scale, &mut ode, &mut ws)?;

            if (x - x2) * (x2 - x1) >= 0.0 {
                return Ok(y);
            }

            if hnext.abs() <= self.hmin {
                return Err(QlError::NotConverged(format!(
                    "Step size ({hnext}) too small ({} min) in AdaptiveRungeKutta",
                    self.hmin
                )));
            }
            h = hnext;
        }

        Err(QlError::NotConverged(format!(
            "Too many steps ({}) in AdaptiveRungeKutta",
            Self::MAXSTP
        )))
    }

    /// Integrates a scalar 1-D ODE $y'(x) = f(x, y(x))$ from `x1` to `x2` with $y(x_1) = y_1$
    /// without heap allocations.
    pub fn integrate_1d<F>(&self, mut ode: F, y1: T, x1: Real, x2: Real) -> Result<T>
    where
        F: FnMut(Real, T) -> T,
    {
        let mut y = y1;
        let mut x = x1;
        let mut h = self.h1 * if x1 <= x2 { 1.0 } else { -1.0 };

        for _nstp in 1..=Self::MAXSTP {
            let dydx = ode(x, y);
            let y_scale = y.abs_val() + dydx.scale(h).abs_val() + Self::TINY;
            if (x + h - x2) * (x + h - x1) > 0.0 {
                h = x2 - x;
            }

            let mut step = h;
            let hnext = loop {
                let mut yt = y.add(dydx.scale(Self::B21 * step));
                let ak2 = ode(x + Self::A2 * step, yt);
                yt = y.add(dydx.scale(Self::B31).add(ak2.scale(Self::B32)).scale(step));
                let ak3 = ode(x + Self::A3 * step, yt);
                yt = y.add(
                    dydx.scale(Self::B41)
                        .add(ak2.scale(Self::B42))
                        .add(ak3.scale(Self::B43))
                        .scale(step),
                );
                let ak4 = ode(x + Self::A4 * step, yt);
                yt = y.add(
                    dydx.scale(Self::B51)
                        .add(ak2.scale(Self::B52))
                        .add(ak3.scale(Self::B53))
                        .add(ak4.scale(Self::B54))
                        .scale(step),
                );
                let ak5 = ode(x + Self::A5 * step, yt);
                yt = y.add(
                    dydx.scale(Self::B61)
                        .add(ak2.scale(Self::B62))
                        .add(ak3.scale(Self::B63))
                        .add(ak4.scale(Self::B64))
                        .add(ak5.scale(Self::B65))
                        .scale(step),
                );
                let ak6 = ode(x + Self::A6 * step, yt);

                let yout = y.add(
                    dydx.scale(Self::C1)
                        .add(ak3.scale(Self::C3))
                        .add(ak4.scale(Self::C4))
                        .add(ak6.scale(Self::C6))
                        .scale(step),
                );
                let yerr = dydx
                    .scale(Self::DC1)
                    .add(ak3.scale(Self::DC3))
                    .add(ak4.scale(Self::DC4))
                    .add(ak5.scale(Self::DC5))
                    .add(ak6.scale(Self::DC6))
                    .scale(step);

                let errmax = yerr.div_real(y_scale).abs_val() / self.eps;
                if errmax > 1.0 {
                    let htemp1 = Self::SAFETY * step * errmax.powf(Self::PSHRINK);
                    let htemp2 = step / 10.0;
                    step = if step >= 0.0 {
                        htemp1.max(htemp2)
                    } else {
                        htemp1.min(htemp2)
                    };
                    let xnew = x + step;
                    #[expect(
                        clippy::float_cmp,
                        reason = "exact sentinel or endpoint float comparison"
                    )]
                    if xnew == x {
                        return Err(QlError::NotConverged(format!(
                            "Stepsize underflow ({step} at x = {x}) in AdaptiveRungeKutta::integrate_1d",
                        )));
                    }
                } else {
                    let next = if errmax > Self::ERRCON {
                        Self::SAFETY * step * errmax.powf(Self::PGROW)
                    } else {
                        5.0 * step
                    };
                    x += step;
                    y = yout;
                    break next;
                }
            };

            if (x - x2) * (x2 - x1) >= 0.0 {
                return Ok(y);
            }

            if hnext.abs() <= self.hmin {
                return Err(QlError::NotConverged(format!(
                    "Step size ({hnext}) too small ({} min) in AdaptiveRungeKutta",
                    self.hmin
                )));
            }
            h = hnext;
        }

        Err(QlError::NotConverged(format!(
            "Too many steps ({}) in AdaptiveRungeKutta",
            Self::MAXSTP
        )))
    }

    #[expect(clippy::too_many_arguments, reason = "Runge-Kutta step helper")]
    fn rkqs<F>(
        &self,
        y: &mut [T],
        dydx: &[T],
        x: &mut Real,
        htry: Real,
        y_scale: &[Real],
        derivs: &mut F,
        ws: &mut RkWorkspace<'_, T>,
    ) -> Result<Real>
    where
        F: FnMut(Real, &[T], &mut [T]),
    {
        let n = y.len();
        let mut h = htry;

        loop {
            Self::rkck(y, dydx, *x, h, ws, derivs);
            let mut errmax: Real = 0.0;
            for i in 0..n {
                errmax = errmax.max(ws.yerr[i].div_real(y_scale[i]).abs_val());
            }
            errmax /= self.eps;
            if errmax > 1.0 {
                let htemp1 = Self::SAFETY * h * errmax.powf(Self::PSHRINK);
                let htemp2 = h / 10.0;
                h = if h >= 0.0 {
                    htemp1.max(htemp2)
                } else {
                    htemp1.min(htemp2)
                };
                let xnew = *x + h;
                #[expect(
                    clippy::float_cmp,
                    reason = "exact sentinel or endpoint float comparison"
                )]
                if xnew == *x {
                    return Err(QlError::NotConverged(format!(
                        "Stepsize underflow ({h} at x = {}) in AdaptiveRungeKutta::rkqs",
                        *x
                    )));
                }
            } else {
                let hnext = if errmax > Self::ERRCON {
                    Self::SAFETY * h * errmax.powf(Self::PGROW)
                } else {
                    5.0 * h
                };
                *x += h;
                y.copy_from_slice(&ws.yout);
                return Ok(hnext);
            }
        }
    }

    fn rkck<F>(y: &[T], dydx: &[T], x: Real, h: Real, ws: &mut RkWorkspace<'_, T>, derivs: &mut F)
    where
        F: FnMut(Real, &[T], &mut [T]),
    {
        let n = y.len();
        let RkWorkspace {
            yerr,
            ytemp,
            ak2,
            ak3,
            ak4,
            ak5,
            ak6,
            yout,
        } = ws;

        for i in 0..n {
            ytemp[i] = y[i].add(dydx[i].scale(Self::B21 * h));
        }

        derivs(x + Self::A2 * h, ytemp, ak2);
        for i in 0..n {
            ytemp[i] = y[i].add(
                dydx[i]
                    .scale(Self::B31)
                    .add(ak2[i].scale(Self::B32))
                    .scale(h),
            );
        }

        derivs(x + Self::A3 * h, ytemp, ak3);
        for i in 0..n {
            ytemp[i] = y[i].add(
                dydx[i]
                    .scale(Self::B41)
                    .add(ak2[i].scale(Self::B42))
                    .add(ak3[i].scale(Self::B43))
                    .scale(h),
            );
        }

        derivs(x + Self::A4 * h, ytemp, ak4);
        for i in 0..n {
            ytemp[i] = y[i].add(
                dydx[i]
                    .scale(Self::B51)
                    .add(ak2[i].scale(Self::B52))
                    .add(ak3[i].scale(Self::B53))
                    .add(ak4[i].scale(Self::B54))
                    .scale(h),
            );
        }

        derivs(x + Self::A5 * h, ytemp, ak5);
        for i in 0..n {
            ytemp[i] = y[i].add(
                dydx[i]
                    .scale(Self::B61)
                    .add(ak2[i].scale(Self::B62))
                    .add(ak3[i].scale(Self::B63))
                    .add(ak4[i].scale(Self::B64))
                    .add(ak5[i].scale(Self::B65))
                    .scale(h),
            );
        }

        derivs(x + Self::A6 * h, ytemp, ak6);
        for i in 0..n {
            yout[i] = y[i].add(
                dydx[i]
                    .scale(Self::C1)
                    .add(ak3[i].scale(Self::C3))
                    .add(ak4[i].scale(Self::C4))
                    .add(ak6[i].scale(Self::C6))
                    .scale(h),
            );
            yerr[i] = dydx[i]
                .scale(Self::DC1)
                .add(ak3[i].scale(Self::DC3))
                .add(ak4[i].scale(Self::DC4))
                .add(ak5[i].scale(Self::DC5))
                .add(ak6[i].scale(Self::DC6))
                .scale(h);
        }
    }
}

struct RkWorkspace<'a, T> {
    yerr: &'a mut [T],
    ytemp: &'a mut [T],
    ak2: &'a mut [T],
    ak3: &'a mut [T],
    ak4: &'a mut [T],
    ak5: &'a mut [T],
    ak6: &'a mut [T],
    yout: Vec<T>,
}

/// Precomputed grid weights for [`FractionalAdams`], eliminating repeated power evaluations
/// and temporary weight allocations across solves with the same `(alpha, t_max, steps)`.
#[derive(Debug, Clone)]
pub struct FractionalAdamsPlan {
    dt: Real,
    dt_alpha_g1: Real,
    dt_alpha_g2: Real,
    steps: Size,
    pred_0: Vec<Real>,
    a0: Vec<Real>,
    pred_rev: Vec<Real>,
    corr_rev: Vec<Real>,
}

/// Reusable Struct-of-Arrays workspace for [`FractionalAdamsPlan::solve_complex_into`].
#[derive(Debug, Clone, Default)]
pub struct FractionalAdamsComplexWorkspace {
    y: Vec<Complex64>,
    f_re: Vec<Real>,
    f_im: Vec<Real>,
}

impl FractionalAdamsComplexWorkspace {
    /// Allocates a workspace sized for `steps`.
    pub fn new(steps: Size) -> Self {
        Self {
            y: vec![Complex64::new(0.0, 0.0); steps + 1],
            f_re: vec![0.0; steps + 1],
            f_im: vec![0.0; steps + 1],
        }
    }

    /// Solution trajectory produced by the most recent solve.
    #[inline]
    pub fn y(&self) -> &[Complex64] {
        &self.y
    }

    fn ensure_len(&mut self, len: Size) {
        if self.y.len() != len {
            self.y.resize(len, Complex64::new(0.0, 0.0));
            self.f_re.resize(len, 0.0);
            self.f_im.resize(len, 0.0);
        }
    }
}

impl FractionalAdamsPlan {
    /// Precomputes Adams predictor-corrector weights for order `alpha` in `(0, 1]`,
    /// horizon `t_max > 0`, and `steps > 0`.
    pub fn new(alpha: Real, t_max: Real, steps: Size) -> Result<Self> {
        ql_require!(
            alpha > 0.0 && alpha <= 1.0,
            "fractional order alpha ({alpha}) must be in (0, 1]"
        );
        ql_require!(t_max > 0.0, "t_max ({t_max}) must be positive");
        ql_require!(steps > 0, "at least one step required");

        let dt = t_max / (steps as Real);
        let dt_alpha = dt.powf(alpha);
        let dt_alpha_g1 = dt_alpha / libm::tgamma(alpha + 1.0);
        let dt_alpha_g2 = dt_alpha / libm::tgamma(alpha + 2.0);

        let mut alpha_powers = vec![0.0; steps + 2];
        let mut alpha_plus_one_powers = vec![0.0; steps + 2];
        for k in 0..=(steps + 1) {
            alpha_powers[k] = (k as Real).powf(alpha);
            alpha_plus_one_powers[k] = alpha_powers[k] * (k as Real);
        }

        let mut pred_0 = vec![0.0; steps];
        let mut a0 = vec![0.0; steps];
        let mut pred_rev = vec![0.0; steps];
        let mut corr_rev = vec![0.0; steps];
        for k in 0..steps {
            let pw = alpha_powers[k + 1] - alpha_powers[k];
            let cw = alpha_plus_one_powers[k + 2] + alpha_plus_one_powers[k]
                - 2.0 * alpha_plus_one_powers[k + 1];
            pred_0[k] = pw;
            a0[k] = alpha_plus_one_powers[k] - ((k as Real) - alpha) * alpha_powers[k + 1];
            let rev_idx = steps - 1 - k;
            pred_rev[rev_idx] = pw;
            corr_rev[rev_idx] = cw;
        }

        Ok(Self {
            dt,
            dt_alpha_g1,
            dt_alpha_g2,
            steps,
            pred_0,
            a0,
            pred_rev,
            corr_rev,
        })
    }

    /// Computes solution values on the uniform grid $\{0, \Delta t, \ldots, t_{\max}\}$.
    pub fn solve<T: OdeScalar, F: Fn(Real, T) -> T>(&self, ode: F, y0: T) -> Vec<T> {
        let steps = self.steps;
        let mut y = vec![T::zero(); steps + 1];
        let mut f = vec![T::zero(); steps + 1];
        y[0] = y0;
        f[0] = ode(0.0, y0);

        for n in 0..steps {
            let t_next = ((n + 1) as Real) * self.dt;
            let mut predictor_sum = f[0].scale(self.pred_0[n]);
            let mut corrector_sum = f[0].scale(self.a0[n]);

            let pr = &self.pred_rev[(steps - n)..steps];
            let cr = &self.corr_rev[(steps - n)..steps];
            for ((&f_j, &predictor), &corrector) in f[1..=n].iter().zip(pr).zip(cr) {
                predictor_sum = predictor_sum.add(f_j.scale(predictor));
                corrector_sum = corrector_sum.add(f_j.scale(corrector));
            }

            let y_p = y0.add(predictor_sum.scale(self.dt_alpha_g1));
            corrector_sum = corrector_sum.add(ode(t_next, y_p));

            y[n + 1] = y0.add(corrector_sum.scale(self.dt_alpha_g2));
            f[n + 1] = ode(t_next, y[n + 1]);
        }

        y
    }

    /// Solves a complex-valued scalar FDE into `ws` with zero heap allocations once sized.
    pub fn solve_complex_into<F>(
        &self,
        ode: F,
        y0: Complex64,
        ws: &mut FractionalAdamsComplexWorkspace,
    ) where
        F: Fn(Real, Complex64) -> Complex64,
    {
        let steps = self.steps;
        ws.ensure_len(steps + 1);
        ws.y[0] = y0;
        let f0 = ode(0.0, y0);
        ws.f_re[0] = f0.re;
        ws.f_im[0] = f0.im;

        for n in 0..steps {
            let t_next = ((n + 1) as Real) * self.dt;
            let fr = &ws.f_re[1..=n];
            let fi = &ws.f_im[1..=n];
            let pr = &self.pred_rev[(steps - n)..steps];
            let cr = &self.corr_rev[(steps - n)..steps];

            let mut pr_acc = [0.0_f64; 4];
            let mut pi_acc = [0.0_f64; 4];
            let mut cr_acc = [0.0_f64; 4];
            let mut ci_acc = [0.0_f64; 4];

            let mut chunks_fr = fr.chunks_exact(4);
            let mut chunks_fi = fi.chunks_exact(4);
            let mut chunks_pr = pr.chunks_exact(4);
            let mut chunks_cr = cr.chunks_exact(4);

            for (((fr4, fi4), pr4), cr4) in chunks_fr
                .by_ref()
                .zip(chunks_fi.by_ref())
                .zip(chunks_pr.by_ref())
                .zip(chunks_cr.by_ref())
            {
                for k in 0..4 {
                    let p = pr4[k];
                    let c = cr4[k];
                    let re = fr4[k];
                    let im = fi4[k];
                    pr_acc[k] += p * re;
                    pi_acc[k] += p * im;
                    cr_acc[k] += c * re;
                    ci_acc[k] += c * im;
                }
            }

            let mut p_re = (pr_acc[0] + pr_acc[1]) + (pr_acc[2] + pr_acc[3]);
            let mut p_im = (pi_acc[0] + pi_acc[1]) + (pi_acc[2] + pi_acc[3]);
            let mut c_re = (cr_acc[0] + cr_acc[1]) + (cr_acc[2] + cr_acc[3]);
            let mut c_im = (ci_acc[0] + ci_acc[1]) + (ci_acc[2] + ci_acc[3]);

            for (((&re, &im), &p), &c) in chunks_fr
                .remainder()
                .iter()
                .zip(chunks_fi.remainder())
                .zip(chunks_pr.remainder())
                .zip(chunks_cr.remainder())
            {
                p_re += p * re;
                p_im += p * im;
                c_re += c * re;
                c_im += c * im;
            }

            let f0_re = ws.f_re[0];
            let f0_im = ws.f_im[0];
            let pred_w0 = self.pred_0[n];
            let a0_w = self.a0[n];
            let pred_sum = Complex64::new(f0_re * pred_w0 + p_re, f0_im * pred_w0 + p_im);
            let y_p = y0 + pred_sum * self.dt_alpha_g1;
            let f_pred = ode(t_next, y_p);
            let corr_sum = Complex64::new(
                f0_re * a0_w + c_re + f_pred.re,
                f0_im * a0_w + c_im + f_pred.im,
            );
            let y_next = y0 + corr_sum * self.dt_alpha_g2;
            let f_next = ode(t_next, y_next);
            ws.y[n + 1] = y_next;
            ws.f_re[n + 1] = f_next.re;
            ws.f_im[n + 1] = f_next.im;
        }
    }
}

/// Fractional Adams-Bashforth-Moulton predictor-corrector scheme for Caputo fractional
/// differential equations $D^\alpha y(t) = f(t, y(t))$, $\alpha \in (0, 1]$,
/// matching `QuantLib::FractionalAdams<T>`.
#[derive(Debug, Clone, Copy)]
pub struct FractionalAdams<T: OdeScalar = Real> {
    alpha: Real,
    _marker: PhantomData<T>,
}

impl<T: OdeScalar> FractionalAdams<T> {
    /// Creates a new solver for fractional order `alpha` in `(0, 1]`.
    pub fn new(alpha: Real) -> Result<Self> {
        ql_require!(
            alpha > 0.0 && alpha <= 1.0,
            "fractional order alpha ({alpha}) must be in (0, 1]"
        );
        Ok(Self {
            alpha,
            _marker: PhantomData,
        })
    }

    /// Computes solution values on the uniform grid $\{0, \Delta t, \ldots, t_{\max}\}$.
    pub fn solve<F>(&self, ode: F, y0: T, t_max: Real, steps: Size) -> Result<Vec<T>>
    where
        F: Fn(Real, T) -> T,
    {
        Ok(FractionalAdamsPlan::new(self.alpha, t_max, steps)?.solve(ode, y0))
    }
}

/// Quadrature weights of the product-trapezoidal Riemann-Liouville fractional integral,
/// matching `QuantLib::RiemannLiouvilleWeights`.
#[derive(Debug, Clone)]
pub struct RiemannLiouvilleWeights {
    alpha: Real,
    steps: Size,
    gamma: Real,
    w: Vec<Real>,
}

impl RiemannLiouvilleWeights {
    /// Builds quadrature weights for integration order `alpha >= 0` and `steps > 0`.
    pub fn new(alpha: Real, steps: Size) -> Result<Self> {
        ql_require!(
            alpha >= 0.0,
            "integration order alpha ({alpha}) must be non-negative"
        );
        ql_require!(steps > 0, "at least one grid step required");

        let gamma = libm::tgamma(alpha + 2.0);
        let mut w = vec![0.0; steps];

        let mut pow_alpha_plus_1 = vec![0.0; steps + 2];
        for (m, val) in pow_alpha_plus_1.iter_mut().enumerate() {
            *val = (m as Real).powf(alpha + 1.0);
        }

        w[0] = pow_alpha_plus_1[steps - 1]
            - (((steps - 1) as Real) - alpha) * (steps as Real).powf(alpha);

        for (j, wj) in w.iter_mut().enumerate().skip(1) {
            let k = steps - j;
            *wj = pow_alpha_plus_1[k + 1] + pow_alpha_plus_1[k - 1] - 2.0 * pow_alpha_plus_1[k];
        }

        Ok(Self {
            alpha,
            steps,
            gamma,
            w,
        })
    }

    /// Integration order $\alpha$.
    pub fn alpha(&self) -> Real {
        self.alpha
    }

    /// Computes $I^\alpha y(t_N)$ for uniform grid values `y` with spacing `dt`.
    pub fn integrate<T: OdeScalar>(&self, y: &[T], dt: Real) -> Result<T> {
        ql_require!(
            y.len() == self.steps + 1,
            "grid size ({}) does not match the weights ({} values expected)",
            y.len(),
            self.steps + 1
        );
        ql_require!(dt > 0.0, "grid spacing dt ({dt}) must be positive");

        let mut sum = T::zero();
        for j in 0..self.steps {
            sum = sum.add(y[j].scale(self.w[j]));
        }
        sum = sum.add(y[self.steps]);

        Ok(sum.scale(dt.powf(self.alpha) / self.gamma))
    }
}

/// Computes the product-trapezoidal Riemann-Liouville fractional integral $I^\alpha y(t_N)$,
/// matching `QuantLib::riemannLiouvilleIntegral`.
pub fn riemann_liouville_integral<T: OdeScalar>(y: &[T], alpha: Real, dt: Real) -> Result<T> {
    ql_require!(
        alpha >= 0.0,
        "integration order alpha ({alpha}) must be non-negative"
    );
    ql_require!(y.len() >= 2, "at least two grid values required");
    ql_require!(dt > 0.0, "grid spacing dt ({dt}) must be positive");
    RiemannLiouvilleWeights::new(alpha, y.len() - 1)?.integrate(y, dt)
}

#[inline]
fn expm1_over_x(y: Real) -> Real {
    if y.abs() < 1e-8 {
        1.0 + 0.5 * y
    } else {
        y.exp_m1() / y
    }
}

#[inline]
fn fractional_kernel_norm(b: Real) -> Real {
    let y = PI * b;
    if y.abs() < 1e-8 {
        1.0 - y * y / 6.0
    } else {
        y.sin() / y
    }
}

/// Sum-of-exponentials approximation $K^n(t) = \sum_{i=1}^n c_i e^{-x_i t}$ of the
/// fractional power-law kernel $K(t) = t^{\alpha - 1} / \Gamma(\alpha)$,
/// matching `QuantLib::FractionalKernelApproximation`.
#[derive(Debug, Clone)]
pub struct FractionalKernelApproximation {
    c: Array,
    x: Array,
}

impl FractionalKernelApproximation {
    /// Builds an `n`-factor sum-of-exponentials approximation of order `alpha` in `(0, 1]`
    /// over `[0, t_max]`.
    pub fn new(alpha: Real, n: Size, t_max: Time) -> Result<Self> {
        ql_require!(t_max > 0.0, "t_max ({t_max}) must be positive");
        ql_require!(n > 0, "at least one factor required");
        let eta_lo = 1.0 / ((n as Real).sqrt() * t_max);
        let eta_hi = 4.0 * (n as Real).powf(2.5) / t_max;
        Self::from_endpoints(alpha, n, eta_lo, eta_hi)
    }

    fn from_endpoints(alpha: Real, n: Size, eta_lo: Real, eta_hi: Real) -> Result<Self> {
        ql_require!(
            alpha > 0.0 && alpha <= 1.0,
            "fractional order alpha ({alpha}) must be in (0, 1]"
        );
        ql_require!(n > 0, "at least one factor required");
        ql_require!(
            eta_lo > 0.0 && eta_hi >= eta_lo,
            "partition endpoints ({eta_lo}, {eta_hi}) must satisfy 0 < eta_lo <= eta_hi"
        );

        let b = 1.0 - alpha;
        let norm = fractional_kernel_norm(b);

        let mut c = Array::new(n);
        let mut x = Array::new(n);

        let eta1 = if n == 1 { eta_hi } else { eta_lo };
        c[0] = eta1.powf(b) * norm;
        x[0] = b / (1.0 + b) * eta1;

        if n > 1 {
            let dl = (eta_hi / eta_lo).ln() / ((n - 1) as Real);
            let r = dl.exp();

            let weight_factor = (b * dl).exp_m1() * norm;
            let rate_factor = expm1_over_x((1.0 + b) * dl) / expm1_over_x(b * dl);

            let mut eta = eta1;
            for i in 1..n {
                c[i] = eta.powf(b) * weight_factor;
                x[i] = eta * rate_factor;
                eta *= r;
            }
        }

        Ok(Self { c, x })
    }

    /// Weights $c_i$.
    pub fn weights(&self) -> &Array {
        &self.c
    }

    /// Mean-reversion rates $x_i$.
    pub fn rates(&self) -> &Array {
        &self.x
    }

    /// Number of exponential factors.
    pub fn len(&self) -> Size {
        self.c.len()
    }

    /// Returns `true` if there are zero factors.
    pub fn is_empty(&self) -> bool {
        self.c.is_empty()
    }

    /// Evaluates $K^n(t) = \sum_i c_i e^{-x_i t}$.
    pub fn value(&self, t: Time) -> Real {
        let mut val = 0.0;
        for i in 0..self.c.len() {
            val += self.c[i] * (-self.x[i] * t).exp();
        }
        val
    }
}
