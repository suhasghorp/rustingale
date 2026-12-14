//! Backward G2++ finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmg2op.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp, TripleBandLinearOp,
    first_derivative_op, second_derivative_op, second_order_mixed_derivative_op,
};

use crate::shortrate::{G2, TwoFactorModel, TwoFactorShortRateDynamics};

/// The G2++ pricing operator on the factors `x` and `y`
/// (`QuantLib::FdmG2Op`): mean-reverting drifts, the factor variances,
/// their correlation and discounting at `x + y + phi(t)`.
#[derive(Clone)]
pub struct FdmG2Op {
    direction1: Size,
    direction2: Size,
    x: Array,
    y: Array,
    dx_map: TripleBandLinearOp,
    dy_map: TripleBandLinearOp,
    corr_map: NinePointLinearOp,
    map_x: TripleBandLinearOp,
    map_y: TripleBandLinearOp,
    dynamics: Arc<dyn TwoFactorShortRateDynamics>,
}

impl std::fmt::Debug for FdmG2Op {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmG2Op")
            .field("direction1", &self.direction1)
            .field("direction2", &self.direction2)
            .finish_non_exhaustive()
    }
}

impl FdmG2Op {
    /// The operator for `model` with `x` along `direction1` and `y` along
    /// `direction2`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built on
    /// `mesher`.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        model: &G2,
        direction1: Size,
        direction2: Size,
    ) -> Result<Self> {
        let size = mesher.layout().size();
        let x = mesher.locations(direction1);
        let y = mesher.locations(direction2);
        let diffusion = |direction: Size, drift: &Array, vol: Real| -> Result<TripleBandLinearOp> {
            first_derivative_op(direction, mesher)?.mult(drift)?.add_op(
                &second_derivative_op(direction, mesher)?
                    .mult(&Array::from_elem(size, 0.5 * vol * vol))?,
            )
        };
        let dx_map = diffusion(direction1, &(-model.a() * &x), model.sigma())?;
        let dy_map = diffusion(direction2, &(-model.b() * &y), model.eta())?;
        let corr_map = second_order_mixed_derivative_op(direction1, direction2, mesher)?.mult(
            &Array::from_elem(size, model.rho() * model.sigma() * model.eta()),
        )?;
        Ok(Self {
            direction1,
            direction2,
            x,
            y,
            dx_map,
            dy_map,
            corr_map,
            map_x: TripleBandLinearOp::new(direction1, Arc::clone(mesher))?,
            map_y: TripleBandLinearOp::new(direction2, Arc::clone(mesher))?,
            dynamics: model.dynamics()?,
        })
    }
}

impl FdmLinearOp for FdmG2Op {
    fn apply(&self, r: &Array) -> Result<Array> {
        Ok(&(&self.map_x.apply(r)? + &self.map_y.apply(r)?) + &self.apply_mixed(r)?)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let decomp = self.to_matrix_decomp()?;
        let n = decomp[0].rows();
        let mut sum = SparseMatrix::new(n, n);
        for m in decomp {
            for (r, c, value) in m.iter_entries() {
                sum.set(r, c, sum.get(r, c) + value);
            }
        }
        Ok(sum)
    }
}

impl FdmLinearOpComposite for FdmG2Op {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let phi = Real::midpoint(
            self.dynamics.short_rate(t1, 0.0, 0.0),
            self.dynamics.short_rate(t2, 0.0, 0.0),
        );
        // each direction discounts half of the short rate
        let hr = -0.5 * &(&(&self.x + &self.y) + phi);
        self.map_x
            .axpyb(&Array::new(0), &self.dx_map, &self.dx_map, &hr)?;
        self.map_y
            .axpyb(&Array::new(0), &self.dy_map, &self.dy_map, &hr)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        self.corr_map.apply(r)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction1 {
            self.map_x.apply(r)
        } else if direction == self.direction2 {
            self.map_y.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }

    /// Identity in other directions (C++ returns zeros there).
    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == self.direction1 {
            self.map_x.solve_splitting(r, dt, 1.0)
        } else if direction == self.direction2 {
            self.map_y.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(self.direction1, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.map_x.to_matrix()?,
            self.map_y.to_matrix()?,
            self.corr_map.to_matrix()?,
        ])
    }
}
