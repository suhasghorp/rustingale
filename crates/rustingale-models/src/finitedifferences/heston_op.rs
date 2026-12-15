//! Backward Heston finite-difference operator
//! (`ql/methods/finitedifferences/operators/fdmhestonop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    FdmLinearOp, FdmLinearOpComposite, FdmMesher, NinePointLinearOp, TripleBandLinearOp,
    first_derivative_op, second_derivative_op, second_order_mixed_derivative_op,
};
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;
use super::quanto_helper::FdmQuantoHelper;
use crate::processes::HestonProcess;

/// The `x = ln S` part of the Heston operator (`QuantLib::FdmHestonEquityPart`).
#[derive(Clone)]
struct EquityPart {
    /// $v/2$, zero on the `x` boundaries (where the second derivative vanishes, so
    /// by Itô's lemma the variance term in the drift must too).
    variance_values: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    /// Leverage function slice of the last `set_time`.
    l: Array,
    l_sq_buf: Vec<Real>,
    drift_buf: Vec<Real>,
    mesher: Arc<dyn FdmMesher>,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
}

impl EquityPart {
    fn new(
        mesher: &Arc<dyn FdmMesher>,
        r_ts: Arc<dyn YieldTermStructure>,
        q_ts: Arc<dyn YieldTermStructure>,
        leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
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
            variance_values,
            dx_map: first_derivative_op(0, mesher)?,
            dxx_map: second_derivative_op(0, mesher)?.mult(&half_v)?,
            map_t: TripleBandLinearOp::new(0, Arc::clone(mesher))?,
            l: Array::from_elem(n, 1.0),
            l_sq_buf: vec![0.0; n],
            drift_buf: vec![0.0; n],
            mesher: Arc::clone(mesher),
            r_ts,
            q_ts,
            leverage_fct,
            quanto_helper: None,
        })
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        let q = forward_rate(self.q_ts.as_ref(), t1, t2)?;
        let rq = r - q;
        let vars = self.variance_values.as_slice();
        let n = vars.len();
        if let Some(lev) = &self.leverage_fct {
            let time = lev.max_time().min(Real::midpoint(t1, t2));
            self.mesher.layout().try_for_each_point(|iter| {
                let nx = iter.coordinates()[0];
                if iter.coordinates()[1] == 0 {
                    let x = self.mesher.location(iter, 0).exp();
                    let spot = x.max(lev.min_strike()).min(lev.max_strike());
                    self.l[nx] = lev.local_vol_time(time, spot, true)?.max(0.01);
                } else {
                    self.l[iter.index()] = self.l[nx];
                }
                Ok(())
            })?;
            let l = self.l.as_slice();
            for i in 0..n {
                let l_sq = l[i] * l[i];
                self.l_sq_buf[i] = l_sq;
                self.drift_buf[i] = rq - vars[i] * l_sq;
            }
            if let Some(helper) = &self.quanto_helper {
                // the volatility sqrt(v), zero on the x boundaries, times the leverage
                let volatility = &(2.0 * &self.variance_values).sqrt() * &self.l;
                let adj = helper.quanto_adjustments(&volatility, t1, t2)?;
                for (d, &a) in self.drift_buf.iter_mut().zip(adj.iter()) {
                    *d -= a;
                }
            }
            self.map_t.axpyb_scaled(
                &self.drift_buf,
                &self.dx_map,
                &self.l_sq_buf,
                &self.dxx_map,
                &[-0.5 * r],
            )
        } else {
            for i in 0..n {
                self.drift_buf[i] = rq - vars[i];
            }
            if let Some(helper) = &self.quanto_helper {
                let volatility = (2.0 * &self.variance_values).sqrt();
                let adj = helper.quanto_adjustments(&volatility, t1, t2)?;
                for (d, &a) in self.drift_buf.iter_mut().zip(adj.iter()) {
                    *d -= a;
                }
            }
            self.map_t.axpyb_scaled(
                &self.drift_buf,
                &self.dx_map,
                &[],
                &self.dxx_map,
                &[-0.5 * r],
            )
        }
    }
}

/// The variance part of the Heston operator (`QuantLib::FdmHestonVariancePart`).
#[derive(Clone)]
struct VariancePart {
    dy_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    r_ts: Arc<dyn YieldTermStructure>,
}

impl VariancePart {
    fn new(
        mesher: &Arc<dyn FdmMesher>,
        r_ts: Arc<dyn YieldTermStructure>,
        mixed_sigma: Real,
        kappa: Real,
        theta: Real,
    ) -> Result<Self> {
        let v = mesher.locations(1);
        let diffusion =
            second_derivative_op(1, mesher)?.mult(&(0.5 * mixed_sigma * mixed_sigma * &v))?;
        let drift = first_derivative_op(1, mesher)?.mult(&(kappa * &(theta - &v)))?;
        Ok(Self {
            dy_map: diffusion.add_op(&drift)?,
            map_t: TripleBandLinearOp::new(1, Arc::clone(mesher))?,
            r_ts,
        })
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        self.map_t
            .axpyb_scaled(&[], &self.dy_map, &[], &self.dy_map, &[-0.5 * r])
    }
}

/// Backward Heston operator on a `(ln S, v)` mesher, optionally with a leverage
/// function (stochastic local volatility) (`QuantLib::FdmHestonOp`).
///
/// The discount term $-r$ is split equally between the two directions.
///
/// With a quanto helper the equity drift is lowered by its adjustment.
#[derive(Clone)]
pub struct FdmHestonOp {
    correlation: NinePointLinearOp,
    variance: VariancePart,
    equity: EquityPart,
}

impl std::fmt::Debug for FdmHestonOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmHestonOp")
            .field("leverage", &self.equity.leverage_fct.is_some())
            .finish_non_exhaustive()
    }
}

impl FdmHestonOp {
    /// Operator for `process` on the 2-D `mesher`, with the vol-of-vol scaled by
    /// `mixing_factor` (C++ default `1.0`).
    ///
    /// # Errors
    /// Returns an error if `mesher` is not 2-D or an operator cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &HestonProcess,
        leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
        mixing_factor: Real,
    ) -> Result<Self> {
        ql_require!(
            mesher.layout().dim().len() == 2,
            "FdmHestonOp requires a 2-D mesher"
        );
        let mixed_sigma = process.sigma() * mixing_factor;
        let correlation = second_order_mixed_derivative_op(0, 1, mesher)?
            .mult(&(process.rho() * mixed_sigma * &mesher.locations(1)))?;
        let r_ts = Arc::clone(process.risk_free_rate());
        Ok(Self {
            correlation,
            variance: VariancePart::new(
                mesher,
                Arc::clone(&r_ts),
                mixed_sigma,
                process.kappa(),
                process.theta(),
            )?,
            equity: EquityPart::new(
                mesher,
                r_ts,
                Arc::clone(process.dividend_yield()),
                leverage_fct,
            )?,
        })
    }
}

impl FdmHestonOp {
    /// Lowers the equity drift by the quanto adjustment of `quanto_helper`.
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Option<Arc<FdmQuantoHelper>>) -> Self {
        self.equity.quanto_helper = quanto_helper;
        self
    }
}

impl FdmLinearOp for FdmHestonOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; u.len()];
        self.apply_into(u, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        let u_s = u.as_slice();
        self.variance.map_t.apply_into_slice(u_s, out)?;
        self.equity.map_t.apply_add_into_slice(u_s, out)?;
        if self.equity.leverage_fct.is_some() {
            self.correlation
                .apply_add_scaled_into_slice(u_s, self.equity.l.as_slice(), out)
        } else {
            self.correlation.apply_add_into_slice(u_s, out)
        }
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

impl FdmLinearOpComposite for FdmHestonOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        self.equity.set_time(t1, t2)?;
        self.variance.set_time(t1, t2)
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        let mut out = vec![0.0_f64; r.len()];
        self.apply_mixed_into(r, &mut out)?;
        Ok(Array::from_vec(out))
    }

    fn apply_mixed_into(&self, r: &Array, out: &mut [Real]) -> Result<()> {
        self.correlation.apply_into_slice(r.as_slice(), out)?;
        if self.equity.leverage_fct.is_some() {
            for (dst, &li) in out.iter_mut().zip(self.equity.l.as_slice().iter()) {
                *dst *= li;
            }
        }
        Ok(())
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.equity.map_t.apply(r),
            1 => self.variance.map_t.apply(r),
            _ => Err(direction_too_large()),
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        match direction {
            0 => self.equity.map_t.apply_into_slice(r.as_slice(), out),
            1 => self.variance.map_t.apply_into_slice(r.as_slice(), out),
            _ => Err(direction_too_large()),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, a: Real) -> Result<Array> {
        match direction {
            0 => self.equity.map_t.solve_splitting(r, a, 1.0),
            1 => self.variance.map_t.solve_splitting(r, a, 1.0),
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
                .variance
                .map_t
                .solve_splitting_into(r.as_slice(), a, 1.0, out, temp),
            _ => Err(direction_too_large()),
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(1, &self.solve_splitting(0, r, dt)?, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.equity.map_t.to_matrix()?,
            self.variance.map_t.to_matrix()?,
            self.correlation.to_matrix()?,
        ])
    }
}

fn direction_too_large() -> QlError {
    QlError::InvalidArgument("direction too large".into())
}
