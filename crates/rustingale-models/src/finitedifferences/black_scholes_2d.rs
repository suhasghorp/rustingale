//! Two-asset Black-Scholes finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdm2dblackscholesop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp,
    second_order_mixed_derivative_op,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::volatility::LocalVolTermStructure;

use super::{FdmBlackScholesOp, forward_rate};
use crate::processes::GeneralizedBlackScholesProcess;

/// Local volatilities of both assets at the mesh points.
#[derive(Clone)]
struct LocalVols {
    vol1: Arc<dyn LocalVolTermStructure>,
    vol2: Arc<dyn LocalVolTermStructure>,
    /// The asset prices at the mesh points.
    x: Array,
    y: Array,
    illegal_local_vol_overwrite: Option<Real>,
}

/// The backward pricing operator of two correlated Black-Scholes assets on
/// `(ln S1, ln S2)` (`QuantLib::Fdm2dBlackScholesOp`): each asset's
/// one-dimensional operator, the correlation term and discounting once.
#[derive(Clone)]
pub struct Fdm2dBlackScholesOp {
    mesher: Arc<dyn FdmMesher>,
    p1: Arc<GeneralizedBlackScholesProcess>,
    p2: Arc<GeneralizedBlackScholesProcess>,
    local_vols: Option<LocalVols>,
    op_x: FdmBlackScholesOp,
    op_y: FdmBlackScholesOp,
    corr_map: NinePointLinearOp,
    corr_template: NinePointLinearOp,
    current_forward_rate: Real,
}

impl std::fmt::Debug for Fdm2dBlackScholesOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Fdm2dBlackScholesOp")
            .field("local_vol", &self.local_vols.is_some())
            .finish_non_exhaustive()
    }
}

impl Fdm2dBlackScholesOp {
    /// The operator with each process's Black volatility at its spot.
    ///
    /// # Errors
    /// Returns an error if the mesher is not two-dimensional or the
    /// derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        p1: Arc<GeneralizedBlackScholesProcess>,
        p2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
    ) -> Result<Self> {
        let op_x = FdmBlackScholesOp::new(mesher, &p1, p1.x0(), 0)?;
        let op_y = FdmBlackScholesOp::new(mesher, &p2, p2.x0(), 1)?;
        Self::build(mesher, p1, p2, correlation, op_x, op_y, None)
    }

    /// The operator with the processes' local volatilities; where one
    /// cannot be computed, `illegal_local_vol_overwrite` is used if given.
    ///
    /// # Errors
    /// As [`Self::new`].
    pub fn with_local_vol(
        mesher: &Arc<dyn FdmMesher>,
        p1: Arc<GeneralizedBlackScholesProcess>,
        p2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
        illegal_local_vol_overwrite: Option<Real>,
    ) -> Result<Self> {
        let op_x = FdmBlackScholesOp::with_local_vol(mesher, &p1, illegal_local_vol_overwrite, 0)?;
        let op_y = FdmBlackScholesOp::with_local_vol(mesher, &p2, illegal_local_vol_overwrite, 1)?;
        let local_vols = LocalVols {
            vol1: Arc::clone(p1.local_volatility()),
            vol2: Arc::clone(p2.local_volatility()),
            x: mesher.locations(0).exp(),
            y: mesher.locations(1).exp(),
            illegal_local_vol_overwrite,
        };
        Self::build(mesher, p1, p2, correlation, op_x, op_y, Some(local_vols))
    }

    fn build(
        mesher: &Arc<dyn FdmMesher>,
        p1: Arc<GeneralizedBlackScholesProcess>,
        p2: Arc<GeneralizedBlackScholesProcess>,
        correlation: Real,
        op_x: FdmBlackScholesOp,
        op_y: FdmBlackScholesOp,
        local_vols: Option<LocalVols>,
    ) -> Result<Self> {
        ql_require!(
            mesher.layout().dim().len() == 2,
            "two-dimensional mesher expected"
        );
        let size = mesher.layout().size();
        let corr_template = second_order_mixed_derivative_op(0, 1, mesher)?
            .mult(&Array::from_elem(size, correlation))?;
        Ok(Self {
            mesher: Arc::clone(mesher),
            p1,
            p2,
            local_vols,
            op_x,
            op_y,
            corr_map: NinePointLinearOp::new(0, 1, Arc::clone(mesher))?,
            corr_template,
            current_forward_rate: 0.0,
        })
    }
}

/// The local volatility at `(t, s)`, or the overwrite where it fails.
fn local_vol(
    vol: &dyn LocalVolTermStructure,
    t: Time,
    s: Real,
    overwrite: Option<Real>,
) -> Result<Real> {
    match (vol.local_vol_time(t, s, true), overwrite) {
        (Ok(v), _) => Ok(v),
        (Err(_), Some(overwrite)) => Ok(overwrite),
        (Err(e), None) => Err(e),
    }
}

impl FdmLinearOp for Fdm2dBlackScholesOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        Ok(&(&self.op_x.apply(r)? + &self.op_y.apply(r)?) + &self.apply_mixed(r)?)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let size = self.mesher.layout().size();
        let mut sum = SparseMatrix::new(size, size);
        for m in self.to_matrix_decomp()? {
            for (r, c, value) in m.iter_entries() {
                sum.set(r, c, sum.get(r, c) + value);
            }
        }
        Ok(sum)
    }
}

impl FdmLinearOpComposite for Fdm2dBlackScholesOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.op_x.set_time(t1, t2)?;
        self.op_y.set_time(t1, t2)?;
        let size = self.mesher.layout().size();
        let vol_products = if let Some(lv) = &self.local_vols {
            let t = Real::midpoint(t1, t2);
            let mut products = Array::new(size);
            for i in 0..size {
                let vol1 = local_vol(lv.vol1.as_ref(), t, lv.x[i], lv.illegal_local_vol_overwrite)?;
                let vol2 = local_vol(lv.vol2.as_ref(), t, lv.y[i], lv.illegal_local_vol_overwrite)?;
                products[i] = vol1 * vol2;
            }
            products
        } else {
            let vol1 =
                self.p1
                    .black_volatility()
                    .black_forward_vol_time(t1, t2, self.p1.x0(), false)?;
            let vol2 =
                self.p2
                    .black_volatility()
                    .black_forward_vol_time(t1, t2, self.p2.x0(), false)?;
            Array::from_elem(size, vol1 * vol2)
        };
        self.corr_map = self.corr_template.mult(&vol_products)?;
        self.current_forward_rate = forward_rate(self.p1.risk_free_rate().as_ref(), t1, t2)?;
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(&self.corr_map.apply(r)? + &(self.current_forward_rate * r))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.op_x.apply(r),
            1 => self.op_y.apply(r),
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "direction is too large".into(),
            )),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        match direction {
            0 => self.op_x.solve_splitting(direction, r, s),
            1 => self.op_y.solve_splitting(direction, r, s),
            _ => Err(rustingale_core::QlError::InvalidArgument(
                "direction is too large".into(),
            )),
        }
    }

    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array> {
        self.solve_splitting(0, r, s)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        let size = self.mesher.layout().size();
        let mut mixed = self.corr_map.to_matrix()?;
        for i in 0..size {
            mixed.set(i, i, mixed.get(i, i) + self.current_forward_rate);
        }
        Ok(vec![self.op_x.to_matrix()?, self.op_y.to_matrix()?, mixed])
    }
}
