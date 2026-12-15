//! Backward Heston-Hull-White finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmhestonhullwhiteop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp, TripleBandLinearOp,
    first_derivative_op, second_derivative_op, second_order_mixed_derivative_op,
};
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;
use super::hull_white_op::{FdmHullWhiteOp, average_phi};
use crate::processes::{HestonProcess, HullWhiteProcess};
use crate::shortrate::{HullWhite, OneFactorModel, OneFactorShortRateDynamics};

/// The `x = ln S` part (`QuantLib::FdmHestonHullWhiteEquityPart`): drift
/// `r - q - v/2` with the stochastic short rate `r` of the third direction.
#[derive(Clone)]
struct EquityPart {
    /// Hull-White state variable at each grid point.
    rates: Array,
    /// $v/2$, zero on the `x` boundaries (where the second derivative vanishes, so
    /// by Itô's lemma the variance term in the drift must too).
    variance_values: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    drift_buf: Vec<Real>,
    dynamics: Arc<dyn OneFactorShortRateDynamics>,
    q_ts: Arc<dyn YieldTermStructure>,
}

impl EquityPart {
    fn new(
        mesher: &Arc<dyn FdmMesher>,
        dynamics: Arc<dyn OneFactorShortRateDynamics>,
        q_ts: Arc<dyn YieldTermStructure>,
    ) -> Result<Self> {
        let half_v = 0.5 * &mesher.locations(1);
        let mut variance_values = half_v.clone();
        let last = mesher.layout().dim()[0] - 1;
        mesher.layout().for_each_point(|iter| {
            let c = iter.coordinates()[0];
            if c == 0 || c == last {
                variance_values[iter.index()] = 0.0;
            }
        });
        let n = mesher.layout().size();
        Ok(Self {
            rates: mesher.locations(2),
            variance_values,
            dx_map: first_derivative_op(0, mesher)?,
            dxx_map: second_derivative_op(0, mesher)?.mult(&half_v)?,
            map_t: TripleBandLinearOp::new(0, Arc::clone(mesher))?,
            drift_buf: vec![0.0; n],
            dynamics,
            q_ts,
        })
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let phi = average_phi(self.dynamics.as_ref(), t1, t2);
        let q = forward_rate(self.q_ts.as_ref(), t1, t2)?;
        let shift = phi - q;
        let rates = self.rates.as_slice();
        let vars = self.variance_values.as_slice();
        for i in 0..self.drift_buf.len() {
            self.drift_buf[i] = rates[i] + shift - vars[i];
        }
        self.map_t
            .axpyb_scaled(&self.drift_buf, &self.dx_map, &[], &self.dxx_map, &[])
    }
}

/// Backward operator of the Heston model with a Hull-White short rate on a
/// `(ln S, v, r)` mesher (`QuantLib::FdmHestonHullWhiteOp`).
///
/// The Hull-White model is fitted to the Heston process's risk-free curve, with the
/// mean reversion and volatility of `hw_process`; `equity_short_rate_correlation`
/// correlates the equity and the short rate.
#[derive(Clone)]
pub struct FdmHestonHullWhiteOp {
    heston_corr_map: NinePointLinearOp,
    equity_ir_corr_map: NinePointLinearOp,
    dy_map: TripleBandLinearOp,
    equity: EquityPart,
    hull_white_op: FdmHullWhiteOp,
}

impl std::fmt::Debug for FdmHestonHullWhiteOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmHestonHullWhiteOp")
            .finish_non_exhaustive()
    }
}

impl FdmHestonHullWhiteOp {
    /// Operator on `mesher` (directions: `ln S`, `v`, Hull-White state).
    ///
    /// # Errors
    /// Returns an error if the correlations do not form a positive semi-definite
    /// matrix, or an operator or the Hull-White model cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        heston_process: &HestonProcess,
        hw_process: &HullWhiteProcess,
        equity_short_rate_correlation: Real,
    ) -> Result<Self> {
        let (kappa, theta, sigma, rho) = (
            heston_process.kappa(),
            heston_process.theta(),
            heston_process.sigma(),
            heston_process.rho(),
        );
        ql_require!(
            equity_short_rate_correlation * equity_short_rate_correlation + rho * rho <= 1.0,
            "correlation matrix has negative eigenvalues"
        );
        let hw_model = HullWhite::new(
            Arc::clone(heston_process.risk_free_rate()),
            hw_process.a(),
            hw_process.sigma(),
        )?;
        let v = mesher.locations(1);
        let heston_corr_map =
            second_order_mixed_derivative_op(0, 1, mesher)?.mult(&(rho * sigma * &v))?;
        let equity_ir_corr_map = second_order_mixed_derivative_op(0, 2, mesher)?
            .mult(&(hw_process.sigma() * equity_short_rate_correlation * &v.sqrt()))?;
        let dy_map = second_derivative_op(1, mesher)?
            .mult(&(0.5 * sigma * sigma * &v))?
            .add_op(&first_derivative_op(1, mesher)?.mult(&(kappa * &(theta - &v)))?)?;
        Ok(Self {
            heston_corr_map,
            equity_ir_corr_map,
            dy_map,
            equity: EquityPart::new(
                mesher,
                hw_model.dynamics()?,
                Arc::clone(heston_process.dividend_yield()),
            )?,
            hull_white_op: FdmHullWhiteOp::new(mesher, &hw_model, 2)?,
        })
    }
}

impl FdmLinearOp for FdmHestonHullWhiteOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; u.len()];
        self.apply_into(u, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        let u_s = u.as_slice();
        self.dy_map.apply_into_slice(u_s, out)?;
        self.equity.map_t.apply_add_into_slice(u_s, out)?;
        self.hull_white_op.map().apply_add_into_slice(u_s, out)?;
        self.heston_corr_map.apply_add_into_slice(u_s, out)?;
        self.equity_ir_corr_map.apply_add_into_slice(u_s, out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let mut decomp = self.to_matrix_decomp()?.into_iter();
        let first = decomp.next().unwrap_or_else(|| SparseMatrix::new(0, 0));
        decomp.try_fold(first, |acc, m| acc.sum(&m))
    }
}

impl FdmLinearOpComposite for FdmHestonHullWhiteOp {
    fn size(&self) -> Size {
        3
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.equity.set_time(t1, t2)?;
        self.hull_white_op.set_time(t1, t2)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; r.len()];
        self.apply_mixed_into(r, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        let r_s = r.as_slice();
        self.heston_corr_map.apply_into_slice(r_s, out)?;
        self.equity_ir_corr_map.apply_add_into_slice(r_s, out)
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.equity.map_t.apply(r),
            1 => self.dy_map.apply(r),
            2 => self.hull_white_op.apply(r),
            _ => Err(direction_too_large()),
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        match direction {
            0 => self.equity.map_t.apply_into_slice(r.as_slice(), out),
            1 => self.dy_map.apply_into_slice(r.as_slice(), out),
            2 => self.hull_white_op.apply_into(r, out),
            _ => Err(direction_too_large()),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        match direction {
            0 => self.equity.map_t.solve_splitting(r, a, 1.0),
            1 => self.dy_map.solve_splitting(r, a, 1.0),
            2 => self.hull_white_op.solve_splitting(2, r, a),
            _ => Err(direction_too_large()),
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
            0 => self
                .equity
                .map_t
                .solve_splitting_into(r.as_slice(), a, 1.0, out, temp),
            1 => self
                .dy_map
                .solve_splitting_into(r.as_slice(), a, 1.0, out, temp),
            2 => self.hull_white_op.solve_splitting_into(2, r, a, out, temp),
            _ => Err(direction_too_large()),
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(0, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.equity.map_t.to_matrix()?,
            self.dy_map.to_matrix()?,
            self.hull_white_op.map().to_matrix()?,
            self.heston_corr_map
                .to_matrix()?
                .sum(&self.equity_ir_corr_map.to_matrix()?)?,
        ])
    }
}

fn direction_too_large() -> QlError {
    QlError::InvalidArgument("direction too large".into())
}
