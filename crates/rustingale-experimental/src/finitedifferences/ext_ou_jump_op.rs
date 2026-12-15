//! Backward operator of the Kluge process
//! (`ql/experimental/finitedifferences/fdmextoujumpop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::integrals::GaussLaguerreIntegration;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, TripleBandLinearOp, first_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::FdmExtendedOrnsteinUhlenbeckOp;
use crate::processes::ExtOuWithJumpsProcess;

/// Backward operator of an [`ExtOuWithJumpsProcess`]
/// (`QuantLib::FdmExtOUJumpOp`).
///
/// The first direction of the mesh is the diffusive part and the second the
/// jump part; others do not move. The expectation over the jump's size is a
/// Gauss-Laguerre quadrature, with values linear between the mesh's points.
#[derive(Clone)]
pub struct FdmExtOuJumpOp {
    diffusive: FdmExtendedOrnsteinUhlenbeckOp,
    decay: TripleBandLinearOp,
    /// For each point of the second direction, the points jumped to and
    /// their weights.
    jumps: Vec<Vec<(Size, Real)>>,
    spacing: Size,
}

impl std::fmt::Debug for FdmExtOuJumpOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmExtOuJumpOp")
            .field("diffusive", &self.diffusive)
            .finish_non_exhaustive()
    }
}

impl FdmExtOuJumpOp {
    /// Operator of `process` on `mesher`, discounted on `discount_curve`,
    /// with `integration_order` quadrature points.
    ///
    /// # Errors
    /// Returns an error if `mesher` has fewer than two directions or the
    /// derivative operators or the quadrature cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &ExtOuWithJumpsProcess,
        discount_curve: Arc<dyn YieldTermStructure>,
        integration_order: Size,
    ) -> Result<Self> {
        let layout = mesher.layout();
        ql_require!(
            layout.dim().len() >= 2,
            "mesher of at least two directions required"
        );
        ql_require!(
            layout.dim()[1] >= 2,
            "jump direction requires at least 2 grid points"
        );
        let locations = mesher.locations(1);
        let spacing = layout.spacing()[1];
        let y: Vec<Real> = (0..layout.dim()[1])
            .map(|i| locations[i * spacing])
            .collect();
        Ok(Self {
            diffusive: FdmExtendedOrnsteinUhlenbeckOp::new(
                mesher,
                process.diffusive().clone(),
                Some(discount_curve),
                0,
            )?,
            decay: first_derivative_op(1, mesher)?.mult(&(-process.beta() * &locations))?,
            jumps: jump_weights(&y, process, integration_order)?,
            spacing,
        })
    }

    /// The grid points reached by a jump from `index`, with their weights.
    fn jumps_from(&self, index: Size) -> impl Iterator<Item = (Size, Real)> + '_ {
        let coordinate = (index / self.spacing) % self.jumps.len();
        let origin = index - coordinate * self.spacing;
        self.jumps[coordinate]
            .iter()
            .map(move |&(target, weight)| (origin + target * self.spacing, weight))
    }
}

/// The generator `λ (E[f(y + J)] - f(y))` of the jumps on the points `y`.
fn jump_weights(
    y: &[Real],
    process: &ExtOuWithJumpsProcess,
    integration_order: Size,
) -> Result<Vec<Vec<(Size, Real)>>> {
    let quadrature = GaussLaguerreIntegration::with_order(integration_order)?;
    let lambda = process.jump_intensity();
    let row = |from: Size| {
        let mut row = vec![0.0; y.len()];
        row[from] -= lambda;
        for (&size, &weight) in quadrature.x().iter().zip(quadrature.weights().iter()) {
            let weight = (-size).exp() * weight * lambda;
            // beyond the mesh, extrapolated from the last two points
            let target = y[from] + size / process.eta();
            let i = y.partition_point(|&y| y <= target).clamp(1, y.len() - 1);
            let share = (target - y[i - 1]) / (y[i] - y[i - 1]);
            row[i - 1] += weight * (1.0 - share);
            row[i] += weight * share;
        }
        row.into_iter()
            .enumerate()
            .filter(|&(_, weight)| weight != 0.0)
            .collect()
    };
    Ok((0..y.len()).map(row).collect())
}

impl FdmLinearOp for FdmExtOuJumpOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; u.len()];
        self.apply_into(u, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        let u_s = u.as_slice();
        self.apply_mixed_into(u, out)?;
        self.decay.apply_add_into_slice(u_s, out)?;
        self.diffusive.apply_add_into(u, out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.diffusive
            .to_matrix()?
            .sum(&self.decay.to_matrix()?)?
            .sum(&self.jump_matrix())
    }
}

impl FdmExtOuJumpOp {
    /// The matrix of the jumps.
    pub(super) fn jump_matrix(&self) -> SparseMatrix {
        let size = self.decay.diag().len();
        let mut matrix = SparseMatrix::new(size, size);
        for row in 0..size {
            for (column, weight) in self.jumps_from(row) {
                matrix.set(row, column, weight);
            }
        }
        matrix
    }

    /// Accumulates `out += self.apply_mixed(r)` into `out`.
    pub(super) fn apply_mixed_add_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        let n = self.decay.diag().len();
        ql_require!(r.len() == n, "inconsistent array dimensions");
        ql_require!(
            out.len() == n,
            "inconsistent output buffer length in apply_mixed_add_into"
        );
        let r_s = &r.as_slice()[..n];
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, weight) in self.jumps_from(i) {
                sum += weight * r_s[j];
            }
            *dst += sum;
        }
        Ok(())
    }
}

impl FdmLinearOpComposite for FdmExtOuJumpOp {
    fn size(&self) -> Size {
        self.diffusive.size()
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.diffusive.set_time(t1, t2)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; r.len()];
        self.apply_mixed_into(r, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        let n = self.decay.diag().len();
        ql_require!(r.len() == n, "inconsistent array dimensions");
        ql_require!(
            out.len() == n,
            "inconsistent output buffer length in apply_mixed_into"
        );
        let r_s = &r.as_slice()[..n];
        for (i, dst) in out[..n].iter_mut().enumerate() {
            let mut sum = 0.0;
            for (j, weight) in self.jumps_from(i) {
                sum += weight * r_s[j];
            }
            *dst = sum;
        }
        Ok(())
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.diffusive.apply_direction(0, r),
            1 => self.decay.apply(r),
            _ => Ok(Array::new(r.len())),
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        match direction {
            0 => self.diffusive.apply_direction_into(0, r, out),
            1 => self.decay.apply_into_slice(r.as_slice(), out),
            _ => {
                out.fill(0.0);
                Ok(())
            }
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        match direction {
            0 => self.diffusive.solve_splitting(0, r, a),
            1 => self.decay.solve_splitting(r, a, 1.0),
            _ => Ok(r.clone()),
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
        match direction {
            0 => self.diffusive.solve_splitting_into(0, r, a, out, temp),
            1 => self
                .decay
                .solve_splitting_into(r.as_slice(), a, 1.0, out, temp),
            _ => {
                out.copy_from_slice(r.as_slice());
                Ok(())
            }
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.diffusive.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.diffusive.to_matrix()?,
            self.decay.to_matrix()?,
            self.jump_matrix(),
        ])
    }
}
