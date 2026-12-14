//! 1-D Kernel interpolation matching `ql/math/interpolations/kernelinterpolation.hpp`.

use crate::array::Array;
use crate::functions::kernel_functions::KernelFunction;
use crate::interpolations::interpolation::{
    GridData, InterpolationImpl, impl_interpolation1d_boilerplate,
};
use crate::matrix::Matrix;
use crate::matrix_utilities::qr_solve;
use rustingale_core::{QlError, Real, Result, Size, ql_require};
use std::fmt;

/// Cloneable, thread-safe kernel object trait for [`KernelInterpolation`] and
/// [`KernelInterpolation2D`](super::KernelInterpolation2D).
pub trait Kernel: Send + Sync {
    /// Evaluates the kernel at distance `x`.
    fn value(&self, x: Real) -> Real;

    /// Clones this kernel into a boxed trait object.
    fn clone_box(&self) -> Box<dyn Kernel>;
}

impl<T: KernelFunction + Clone + Send + Sync + 'static> Kernel for T {
    fn value(&self, x: Real) -> Real {
        KernelFunction::value(self, x)
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

/// Adapter wrapping a function or closure `Fn(Real) -> Real + Clone + Send + Sync` as a [`Kernel`].
#[derive(Debug, Clone)]
pub struct FnKernel<F>(pub F);

impl<F: Fn(Real) -> Real + Clone + Send + Sync + 'static> Kernel for FnKernel<F> {
    fn value(&self, x: Real) -> Real {
        (self.0)(x)
    }

    fn clone_box(&self) -> Box<dyn Kernel> {
        Box::new(self.clone())
    }
}

/// 1-D kernel interpolation implementation.
pub(crate) struct KernelInterpolationImpl {
    grid: GridData,
    x_size: Size,
    inv_prec: Real,
    alpha_vec: Array,
    kernel: Box<dyn Kernel>,
}

impl Clone for KernelInterpolationImpl {
    fn clone(&self) -> Self {
        Self {
            grid: self.grid.clone(),
            x_size: self.x_size,
            inv_prec: self.inv_prec,
            alpha_vec: self.alpha_vec.clone(),
            kernel: self.kernel.clone_box(),
        }
    }
}

impl fmt::Debug for KernelInterpolationImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelInterpolationImpl")
            .field("x_size", &self.x_size)
            .field("inv_prec", &self.inv_prec)
            .finish_non_exhaustive()
    }
}

impl KernelInterpolationImpl {
    fn new(x: Vec<Real>, y: Vec<Real>, kernel: Box<dyn Kernel>, epsilon: Real) -> Result<Self> {
        let grid = GridData::new(x, y, 2)?;
        let x_size = grid.len();
        Ok(Self {
            grid,
            x_size,
            inv_prec: epsilon,
            alpha_vec: Array::new(x_size),
            kernel,
        })
    }

    #[inline]
    fn kernel_abs(&self, x1: Real, x2: Real) -> Real {
        self.kernel.value((x1 - x2).abs())
    }

    fn gamma_func(&self, x: Real) -> Real {
        let mut res = 0.0;
        for i in 0..self.x_size {
            res += self.kernel_abs(x, self.grid.x[i]);
        }
        res
    }

    fn update_alpha_vec(&mut self) -> Result<()> {
        let mut m = Matrix::zeros(self.x_size, self.x_size);
        let mut y_vec = Array::new(self.x_size);

        for row in 0..self.x_size {
            y_vec[row] = self.grid.y[row];
            let tmp = 1.0 / self.gamma_func(self.grid.x[row]);
            for col in 0..self.x_size {
                m[(row, col)] = self.kernel_abs(self.grid.x[row], self.grid.x[col]) * tmp;
            }
        }

        self.alpha_vec = qr_solve(&m, &y_vec, true, None)?;
        let diff_vec = &(&m * &self.alpha_vec) - &y_vec;
        for &d in &diff_vec {
            ql_require!(
                d.abs() < self.inv_prec,
                "Inversion failed in 1d kernel interpolation"
            );
        }
        Ok(())
    }
}

impl InterpolationImpl for KernelInterpolationImpl {
    fn update(&mut self) -> Result<()> {
        self.update_alpha_vec()
    }

    fn x_min(&self) -> Real {
        self.grid.x_min()
    }

    fn x_max(&self) -> Real {
        self.grid.x_max()
    }

    fn x_values(&self) -> &[Real] {
        &self.grid.x
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn is_in_range(&self, x: Real) -> bool {
        self.grid.is_in_range(x)
    }

    fn value(&self, x: Real) -> Result<Real> {
        let mut res = 0.0;
        for i in 0..self.x_size {
            res += self.alpha_vec[i] * self.kernel_abs(x, self.grid.x[i]);
        }
        Ok(res / self.gamma_func(x))
    }

    fn primitive(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Primitive calculation not implemented for kernel interpolation".to_string(),
        ))
    }

    fn derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "First derivative calculation not implemented for kernel interpolation".to_string(),
        ))
    }

    fn second_derivative(&self, _x: Real) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "Second derivative calculation not implemented for kernel interpolation".to_string(),
        ))
    }

    fn set_y_values(&mut self, y: Vec<Real>) -> Result<()> {
        self.grid.set_y(y)
    }

    fn clone_box(&self) -> Box<dyn InterpolationImpl> {
        Box::new(self.clone())
    }
}

/// Kernel interpolation between discrete points (`QuantLib::KernelInterpolation`).
#[derive(Debug, Clone)]
pub struct KernelInterpolation {
    impl_: KernelInterpolationImpl,
    extrapolate: bool,
}

impl KernelInterpolation {
    /// Default inversion verification tolerance (`1.0e-7`).
    pub const DEFAULT_EPSILON: Real = 1.0e-7;

    /// Creates and initializes a `KernelInterpolation` with a [`Kernel`] (such as
    /// [`GaussianKernel`](crate::functions::GaussianKernel)) and inversion tolerance `epsilon`.
    pub fn new<K: Kernel + 'static>(
        x: Vec<Real>,
        y: Vec<Real>,
        kernel: K,
        epsilon: Real,
    ) -> Result<Self> {
        let mut impl_ = KernelInterpolationImpl::new(x, y, Box::new(kernel), epsilon)?;
        impl_.update()?;
        Ok(Self {
            impl_,
            extrapolate: false,
        })
    }

    /// Creates a `KernelInterpolation` with the default tolerance `1.0e-7`.
    pub fn with_default_epsilon<K: Kernel + 'static>(
        x: Vec<Real>,
        y: Vec<Real>,
        kernel: K,
    ) -> Result<Self> {
        Self::new(x, y, kernel, Self::DEFAULT_EPSILON)
    }

    /// Creates a `KernelInterpolation` from a kernel function/closure `Fn(Real) -> Real`.
    pub fn from_fn<F: Fn(Real) -> Real + Clone + Send + Sync + 'static>(
        x: Vec<Real>,
        y: Vec<Real>,
        kernel: F,
        epsilon: Real,
    ) -> Result<Self> {
        Self::new(x, y, FnKernel(kernel), epsilon)
    }
}

impl_interpolation1d_boilerplate!(KernelInterpolation, KernelInterpolationImpl);
