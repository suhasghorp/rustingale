//! Backward operator of the joint power and fuel process
//! (`ql/experimental/finitedifferences/fdmklugeextouop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp,
    second_order_mixed_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::{FdmExtOuJumpOp, FdmExtendedOrnsteinUhlenbeckOp};
use crate::processes::KlugeExtOuProcess;

/// Backward operator of a [`KlugeExtOuProcess`]
/// (`QuantLib::FdmKlugeExtOUOp`).
///
/// The first three directions of the mesh are the process's state; others
/// do not move.
#[derive(Debug, Clone)]
pub struct FdmKlugeExtOuOp {
    power: FdmExtOuJumpOp,
    fuel: FdmExtendedOrnsteinUhlenbeckOp,
    correlation: NinePointLinearOp,
}

impl FdmKlugeExtOuOp {
    /// Operator of `process` on `mesher`, discounted on `discount_curve`,
    /// with `integration_order` quadrature points for the jumps.
    ///
    /// # Errors
    /// Returns an error if `mesher` has fewer than three directions or a
    /// part of the operator cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &KlugeExtOuProcess,
        discount_curve: Arc<dyn YieldTermStructure>,
        integration_order: Size,
    ) -> Result<Self> {
        ql_require!(
            mesher.layout().dim().len() >= 3,
            "mesher of at least three directions required"
        );
        let covariance =
            process.rho() * process.fuel().volatility() * process.power().diffusive().volatility();
        Ok(Self {
            power: FdmExtOuJumpOp::new(mesher, process.power(), discount_curve, integration_order)?,
            // discounted once, by the power operator
            fuel: FdmExtendedOrnsteinUhlenbeckOp::new(mesher, process.fuel().clone(), None, 2)?,
            correlation: second_order_mixed_derivative_op(0, 2, mesher)?
                .mult(&Array::from_elem(mesher.layout().size(), covariance))?,
        })
    }
}

impl FdmLinearOp for FdmKlugeExtOuOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; u.len()];
        self.apply_into(u, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        self.power.apply_into(u, out)?;
        self.fuel.apply_add_into(u, out)?;
        self.correlation.apply_add_into_slice(u.as_slice(), out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.power
            .to_matrix()?
            .sum(&self.fuel.to_matrix()?)?
            .sum(&self.correlation.to_matrix()?)
    }
}

impl FdmLinearOpComposite for FdmKlugeExtOuOp {
    fn size(&self) -> Size {
        self.power.size()
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.fuel.set_time(t1, t2)?;
        self.power.set_time(t1, t2)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; r.len()];
        self.apply_mixed_into(r, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        self.correlation.apply_into_slice(r.as_slice(), out)?;
        self.power.apply_mixed_add_into(r, out)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == 2 {
            self.fuel.apply_direction(direction, r)
        } else {
            self.power.apply_direction(direction, r)
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        if direction == 2 {
            self.fuel.apply_direction_into(direction, r, out)
        } else {
            self.power.apply_direction_into(direction, r, out)
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        if direction == 2 {
            self.fuel.solve_splitting(direction, r, a)
        } else {
            self.power.solve_splitting(direction, r, a)
        }
    }

    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        a: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        if direction == 2 {
            self.fuel.solve_splitting_into(direction, r, a, out, temp)
        } else {
            self.power.solve_splitting_into(direction, r, a, out, temp)
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.power.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        let mut decomp = self.power.to_matrix_decomp()?;
        let jumps = decomp.split_off(2);
        decomp.push(self.fuel.to_matrix()?);
        decomp.push(
            jumps
                .iter()
                .try_fold(self.correlation.to_matrix()?, |sum, jumps| sum.sum(jumps))?,
        );
        Ok(decomp)
    }
}
