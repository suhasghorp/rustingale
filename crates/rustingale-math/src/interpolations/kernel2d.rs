//! 2-D Kernel interpolation matching `ql/math/interpolations/kernelinterpolation2d.hpp`.

use crate::array::{Array, norm2};
use crate::interpolations::interpolation2d::{
    GridData2D, Interpolation2DImpl, impl_interpolation2d_boilerplate,
};
use crate::interpolations::kernel::{FnKernel, Kernel};
use crate::matrix::Matrix;
use crate::matrix_utilities::qr_solve;
use rustingale_core::{Real, Result, Size, ql_require};
use std::fmt;

/// 2-D kernel interpolation implementation.
pub(crate) struct KernelInterpolation2DImpl {
    grid: GridData2D,
    x_size: Size,
    y_size: Size,
    xy_size: Size,
    inv_prec: Real,
    alpha_vec: Array,
    kernel: Box<dyn Kernel>,
}

impl Clone for KernelInterpolation2DImpl {
    fn clone(&self) -> Self {
        Self {
            grid: self.grid.clone(),
            x_size: self.x_size,
            y_size: self.y_size,
            xy_size: self.xy_size,
            inv_prec: self.inv_prec,
            alpha_vec: self.alpha_vec.clone(),
            kernel: self.kernel.clone_box(),
        }
    }
}

impl fmt::Debug for KernelInterpolation2DImpl {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("KernelInterpolation2DImpl")
            .field("x_size", &self.x_size)
            .field("y_size", &self.y_size)
            .field("inv_prec", &self.inv_prec)
            .finish_non_exhaustive()
    }
}

impl KernelInterpolation2DImpl {
    fn new(x: Vec<Real>, y: Vec<Real>, z: Matrix, kernel: Box<dyn Kernel>) -> Result<Self> {
        let x_size = x.len();
        let y_size = y.len();
        ql_require!(
            z.rows() == x_size,
            "Z value matrix has wrong number of rows"
        );
        ql_require!(
            z.columns() == y_size,
            "Z value matrix has wrong number of columns"
        );
        let grid = GridData2D::new(x, y, z)?;
        let xy_size = x_size * y_size;
        let mut me = Self {
            grid,
            x_size,
            y_size,
            xy_size,
            inv_prec: 1.0e-10,
            alpha_vec: Array::new(xy_size),
            kernel,
        };
        me.calculate()?;
        Ok(me)
    }

    #[inline]
    fn kernel_abs(&self, x: &Array, y: &Array) -> Real {
        let diff = x - y;
        self.kernel.value(norm2(&diff))
    }

    fn gamma_func(&self, x: &Array) -> Real {
        let mut res = 0.0;
        let mut xn = Array::new(2);
        for j in 0..self.y_size {
            for i in 0..self.x_size {
                xn[0] = self.grid.x[i];
                xn[1] = self.grid.y[j];
                res += self.kernel_abs(x, &xn);
            }
        }
        res
    }

    fn update_alpha_vec(&mut self) -> Result<()> {
        let mut xk = Array::new(2);
        let mut xn = Array::new(2);
        let mut y_vec = Array::new(self.xy_size);
        let mut m = Matrix::zeros(self.xy_size, self.xy_size);

        let mut row_cnt = 0;
        for j in 0..self.y_size {
            for i in 0..self.x_size {
                y_vec[row_cnt] = self.grid.z[(i, j)];
                xk[0] = self.grid.x[i];
                xk[1] = self.grid.y[j];
                let tmp_var = 1.0 / self.gamma_func(&xk);
                let mut col_cnt = 0;
                for jm in 0..self.y_size {
                    for im in 0..self.x_size {
                        xn[0] = self.grid.x[im];
                        xn[1] = self.grid.y[jm];
                        m[(row_cnt, col_cnt)] = self.kernel_abs(&xk, &xn) * tmp_var;
                        col_cnt += 1;
                    }
                }
                row_cnt += 1;
            }
        }

        self.alpha_vec = qr_solve(&m, &y_vec, true, None)?;
        let diff_vec = &(&m * &self.alpha_vec) - &y_vec;
        for &d in &diff_vec {
            ql_require!(
                d.abs() < self.inv_prec,
                "inversion failed in 2d kernel interpolation"
            );
        }
        Ok(())
    }
}

impl Interpolation2DImpl for KernelInterpolation2DImpl {
    fn calculate(&mut self) -> Result<()> {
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

    fn locate_x(&self, x: Real) -> Size {
        self.grid.locate_x(x)
    }

    fn y_min(&self) -> Real {
        self.grid.y_min()
    }

    fn y_max(&self) -> Real {
        self.grid.y_max()
    }

    fn y_values(&self) -> &[Real] {
        &self.grid.y
    }

    fn locate_y(&self, y: Real) -> Size {
        self.grid.locate_y(y)
    }

    fn z_data(&self) -> &Matrix {
        &self.grid.z
    }

    fn z_data_mut(&mut self) -> &mut Matrix {
        &mut self.grid.z
    }

    fn set_data(&mut self, x: Vec<Real>, y: Vec<Real>, z: Matrix) -> Result<()> {
        let x_size = x.len();
        let y_size = y.len();
        ql_require!(
            z.rows() == x_size,
            "Z value matrix has wrong number of rows"
        );
        ql_require!(
            z.columns() == y_size,
            "Z value matrix has wrong number of columns"
        );
        self.x_size = x_size;
        self.y_size = y_size;
        self.xy_size = x_size * y_size;
        self.grid = GridData2D::new(x, y, z)?;
        self.alpha_vec = Array::new(self.xy_size);
        Ok(())
    }

    fn is_in_range(&self, x: Real, y: Real) -> bool {
        self.grid.is_in_range(x, y)
    }

    fn value(&self, x1: Real, x2: Real) -> Result<Real> {
        let mut res = 0.0;
        let x = Array::from_slice(&[x1, x2]);
        let mut xn = Array::new(2);
        let mut cnt = 0;
        for j in 0..self.y_size {
            for i in 0..self.x_size {
                xn[0] = self.grid.x[i];
                xn[1] = self.grid.y[j];
                res += self.alpha_vec[cnt] * self.kernel_abs(&x, &xn);
                cnt += 1;
            }
        }
        Ok(res / self.gamma_func(&x))
    }

    fn clone_box(&self) -> Box<dyn Interpolation2DImpl> {
        Box::new(self.clone())
    }
}

/// 2-D kernel interpolation (`QuantLib::KernelInterpolation2D`).
///
/// Note: matching QuantLib C++, `z` has dimensions `x.len() x y.len()`
/// (`z[(i, j)]` corresponds to `(x[i], y[j])`).
#[derive(Debug, Clone)]
pub struct KernelInterpolation2D {
    impl_: KernelInterpolation2DImpl,
    extrapolate: bool,
}

impl KernelInterpolation2D {
    /// Creates and initializes a `KernelInterpolation2D` using a [`Kernel`].
    pub fn new<K: Kernel + 'static>(
        x: Vec<Real>,
        y: Vec<Real>,
        z: Matrix,
        kernel: K,
    ) -> Result<Self> {
        Ok(Self {
            impl_: KernelInterpolation2DImpl::new(x, y, z, Box::new(kernel))?,
            extrapolate: false,
        })
    }

    /// Creates a `KernelInterpolation2D` from a kernel function/closure `Fn(Real) -> Real`.
    pub fn from_fn<F: Fn(Real) -> Real + Clone + Send + Sync + 'static>(
        x: Vec<Real>,
        y: Vec<Real>,
        z: Matrix,
        kernel: F,
    ) -> Result<Self> {
        Self::new(x, y, z, FnKernel(kernel))
    }

    /// Sets the inversion verification tolerance (default `1.0e-10`).
    pub fn set_inverse_result_precision(&mut self, inv_prec: Real) {
        self.impl_.inv_prec = inv_prec;
    }
}

impl_interpolation2d_boilerplate!(KernelInterpolation2D, KernelInterpolation2DImpl);
