//! Fokker–Planck forward finite-difference operators, Green's functions, and
//! mesher integration utilities matching:
//! - `ql/methods/finitedifferences/operators/fdmsquarerootfwdop.{hpp,cpp}`
//! - `ql/methods/finitedifferences/operators/fdmhestonfwdop.{hpp,cpp}`
//! - `ql/methods/finitedifferences/utilities/fdmhestongreensfct.{hpp,cpp}`
//! - `ql/methods/finitedifferences/utilities/fdmmesherintegral.{hpp,cpp}`

use crate::processes::HestonProcess;
use crate::rnd::{RiskNeutralDensityCalculator, SquareRootProcessRndCalculator};
use rustingale_core::constants::{M_1_SQRTPI, M_SQRT1_2, M_TWOPI};
use rustingale_core::{Compounding, Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Fdm1dMesher, FdmLinearOp, FdmLinearOpComposite, FdmMesher, FdmMesherComposite,
    NinePointLinearOp, TripleBandLinearOp, first_derivative_op, second_derivative_op,
    second_order_mixed_derivative_op,
};
use rustingale_termstructures::volatility::LocalVolTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::Frequency;
use std::sync::Arc;

/// Variance coordinate transformation for Fokker–Planck forward operators
/// (`QuantLib::FdmSquareRootFwdOp::TransformationType`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FdmSquareRootTransform {
    /// Untransformed variance $v$.
    #[default]
    Plain,
    /// Power-transformed density $v^{1-\alpha} p(x,v)$.
    Power,
    /// Log-variance $y = \ln v$.
    Log,
}

/// 1-D Fokker–Planck forward operator for the Feller square-root process with zero-flux BCs
/// (`QuantLib::FdmSquareRootFwdOp`).
#[derive(Clone)]
pub struct FdmSquareRootFwdOp {
    direction: Size,
    kappa: Real,
    theta: Real,
    sigma: Real,
    transform: FdmSquareRootTransform,
    map_x: TripleBandLinearOp,
    v: Array,
}

impl std::fmt::Debug for FdmSquareRootFwdOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmSquareRootFwdOp")
            .field("direction", &self.direction)
            .field("kappa", &self.kappa)
            .field("theta", &self.theta)
            .field("sigma", &self.sigma)
            .field("transform", &self.transform)
            .finish_non_exhaustive()
    }
}

impl FdmSquareRootFwdOp {
    /// Creates an `FdmSquareRootFwdOp` along `direction` on `mesher`.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if the grid along `direction`
    /// has fewer than 2 points or finite-difference construction fails.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        kappa: Real,
        theta: Real,
        sigma: Real,
        direction: Size,
        transform: FdmSquareRootTransform,
    ) -> Result<Self> {
        let dim_dir = mesher.layout().dim()[direction];
        ql_require!(
            dim_dir >= 2,
            "FdmSquareRootFwdOp requires at least 2 grid points along direction {direction}"
        );

        let locs = mesher.locations(direction);
        let sigma2 = sigma * sigma;
        let first_op = first_derivative_op(direction, mesher)?;
        let second_op = second_derivative_op(direction, mesher)?;
        let n_total = mesher.layout().size();

        let map_x = match transform {
            FdmSquareRootTransform::Plain => {
                let drift = locs.map(|v| kappa * (v - theta) + sigma2);
                let diff = locs.map(|v| 0.5 * sigma2 * v);
                first_op
                    .mult(&drift)?
                    .add_op(&second_op.mult(&diff)?)?
                    .add_array(&Array::from_elem(n_total, kappa))?
            }
            FdmSquareRootTransform::Power => {
                let diff = locs.map(|v| 0.5 * sigma2 * v);
                let drift = locs.map(|v| kappa * (v + theta));
                second_op
                    .mult(&diff)?
                    .add_op(&first_op.mult(&drift)?)?
                    .add_array(&Array::from_elem(
                        n_total,
                        2.0 * kappa * kappa * theta / sigma2,
                    ))?
            }
            FdmSquareRootTransform::Log => {
                let exp_neg = locs.map(|y| (-y).exp());
                let drift = exp_neg.map(|e| (-0.5 * sigma2 - kappa * theta) * e + kappa);
                let diff = exp_neg.map(|e| 0.5 * sigma2 * e);
                let react = exp_neg.map(|e| kappa * theta * e);
                first_op
                    .mult(&drift)?
                    .add_op(&second_op.mult(&diff)?)?
                    .add_array(&react)?
            }
        };

        let mut v = Array::new(dim_dir);
        for iter in mesher.layout() {
            v[iter.coordinates()[direction]] = mesher.location(&iter, direction);
        }

        let mut op = Self {
            direction,
            kappa,
            theta,
            sigma,
            transform,
            map_x,
            v,
        };
        op.set_lower_bc(mesher)?;
        op.set_upper_bc(mesher)?;
        Ok(op)
    }

    /// Returns the transformation type.
    #[must_use]
    pub const fn transform(&self) -> FdmSquareRootTransform {
        self.transform
    }

    /// Returns grid point coordinate with 1-based interior indexing `1..=dim` and ghost
    /// boundary values at `0` and `dim + 1`, matching `QuantLib::FdmSquareRootFwdOp::v(Size)`.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `i > dim + 1`.
    pub fn v(&self, i: Size) -> Result<Real> {
        let len = self.v.len();
        if i > 0 && i <= len {
            Ok(self.v[i - 1])
        } else if i == 0 {
            if self.transform == FdmSquareRootTransform::Log {
                Ok(2.0 * self.v[0] - self.v[1])
            } else {
                Ok((0.5 * self.v[0]).max(self.v[0] - 0.01 * (self.v[1] - self.v[0])))
            }
        } else if i == len + 1 {
            Ok(self.v[len - 1] + (self.v[len - 1] - self.v[len - 2]))
        } else {
            Err(rustingale_core::QlError::InvalidArgument(format!(
                "unknown variance grid index {i}"
            )))
        }
    }

    /// Lower zero-flux boundary coupling factor for the active transformation.
    ///
    /// # Errors
    /// Returns an error if ghost-node indexing fails.
    pub fn lower_boundary_factor(&self) -> Result<Real> {
        self.lower_boundary_factor_for(self.transform)
    }

    /// Lower zero-flux boundary coupling factor for explicit `transform`.
    ///
    /// # Errors
    /// Returns an error if ghost-node indexing fails.
    pub fn lower_boundary_factor_for(&self, transform: FdmSquareRootTransform) -> Result<Real> {
        match transform {
            FdmSquareRootTransform::Plain => self.f0_plain(),
            FdmSquareRootTransform::Power => self.f0_power(),
            FdmSquareRootTransform::Log => self.f0_log(),
        }
    }

    /// Upper zero-flux boundary coupling factor for the active transformation.
    ///
    /// # Errors
    /// Returns an error if ghost-node indexing fails.
    pub fn upper_boundary_factor(&self) -> Result<Real> {
        self.upper_boundary_factor_for(self.transform)
    }

    /// Upper zero-flux boundary coupling factor for explicit `transform`.
    ///
    /// # Errors
    /// Returns an error if ghost-node indexing fails.
    pub fn upper_boundary_factor_for(&self, transform: FdmSquareRootTransform) -> Result<Real> {
        match transform {
            FdmSquareRootTransform::Plain => self.f1_plain(),
            FdmSquareRootTransform::Power => self.f1_power(),
            FdmSquareRootTransform::Log => self.f1_log(),
        }
    }

    fn h(&self, i: Size) -> Result<Real> {
        Ok(self.v(i + 1)? - self.v(i)?)
    }

    fn mu(&self, i: Size) -> Result<Real> {
        Ok(self.kappa * (self.v(i)? - self.theta) + self.sigma * self.sigma)
    }

    fn zetam(&self, i: Size) -> Result<Real> {
        let hm = self.h(i - 1)?;
        let hp = self.h(i)?;
        Ok(hm * (hm + hp))
    }

    fn zeta(&self, i: Size) -> Result<Real> {
        Ok(self.h(i - 1)? * self.h(i)?)
    }

    fn zetap(&self, i: Size) -> Result<Real> {
        let hm = self.h(i - 1)?;
        let hp = self.h(i)?;
        Ok(hp * (hm + hp))
    }

    fn get_coeff(&self, n: Size) -> Result<(Real, Real, Real)> {
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zm = self.zetam(n)?;
        let z0 = self.zeta(n)?;
        let zp = self.zetap(n)?;
        let vn = self.v(n)?;
        match self.transform {
            FdmSquareRootTransform::Plain => {
                let mu = self.mu(n)?;
                let alpha = sigma2 * vn / zm - mu * hp / zm;
                let beta = -sigma2 * vn / z0 + mu * (hp - hm) / z0 + self.kappa;
                let gamma = sigma2 * vn / zp + mu * hm / zp;
                Ok((alpha, beta, gamma))
            }
            FdmSquareRootTransform::Power => {
                let mu = self.kappa * (self.theta + vn);
                let alpha = (sigma2 * vn - mu * hp) / zm;
                let beta = (-sigma2 * vn + mu * (hp - hm)) / z0
                    + 2.0 * self.kappa * self.kappa * self.theta / sigma2;
                let gamma = (sigma2 * vn + mu * hm) / zp;
                Ok((alpha, beta, gamma))
            }
            FdmSquareRootTransform::Log => {
                let exp_vn = (-vn).exp();
                let mu = (-self.kappa * self.theta - 0.5 * sigma2) * exp_vn + self.kappa;
                let alpha = sigma2 * exp_vn / zm - mu * hp / zm;
                let beta =
                    -sigma2 * exp_vn / z0 + mu * (hp - hm) / z0 + self.kappa * self.theta * exp_vn;
                let gamma = sigma2 * exp_vn / zp + mu * hm / zp;
                Ok((alpha, beta, gamma))
            }
        }
    }

    fn f0_plain(&self) -> Result<Real> {
        let n = 1;
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zm = self.zetam(n)?;
        let v_prev = self.v(n - 1)?;
        let v_n = self.v(n)?;
        let a = -(2.0 * hm + hp) / zm;
        let alpha = sigma2 * v_n / zm - self.mu(n)? * hp / zm;
        let nu = a * v_prev + (2.0 * self.kappa * (v_prev - self.theta) + sigma2) / sigma2;
        Ok(alpha / nu * v_prev)
    }

    fn f1_plain(&self) -> Result<Real> {
        let n = self.v.len();
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zp = self.zetap(n)?;
        let v_n = self.v(n)?;
        let v_next = self.v(n + 1)?;
        let a = (2.0 * hp + hm) / zp;
        let gamma = sigma2 * v_n / zp + self.mu(n)? * hm / zp;
        let nu = a * v_next + (2.0 * self.kappa * (v_next - self.theta) + sigma2) / sigma2;
        Ok(gamma / nu * v_next)
    }

    fn f0_power(&self) -> Result<Real> {
        let n = 1;
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zm = self.zetam(n)?;
        let v_prev = self.v(n - 1)?;
        let v_n = self.v(n)?;
        let mu = self.kappa * (v_n + self.theta);
        let a = -(2.0 * hm + hp) / zm;
        let alpha = sigma2 * v_n / zm - mu * hp / zm;
        let nu = a * v_prev + 2.0 * (self.kappa * v_prev / sigma2);
        Ok(alpha / nu * v_prev)
    }

    fn f1_power(&self) -> Result<Real> {
        let n = self.v.len();
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zp = self.zetap(n)?;
        let v_n = self.v(n)?;
        let v_next = self.v(n + 1)?;
        let mu = self.kappa * (v_n + self.theta);
        let a = (2.0 * hp + hm) / zp;
        let gamma = sigma2 * v_n / zp + mu * hm / zp;
        let nu = a * v_next + 2.0 * (self.kappa * v_next / sigma2);
        Ok(gamma / nu * v_next)
    }

    fn f0_log(&self) -> Result<Real> {
        let n = 1;
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zm = self.zetam(n)?;
        let exp_prev = (-self.v(n - 1)?).exp();
        let exp_n = (-self.v(n)?).exp();
        let mu = (-self.kappa * self.theta - 0.5 * sigma2) * (-self.v(1)?).exp() + self.kappa;
        let a = -(2.0 * hm + hp) / zm;
        let alpha = sigma2 * exp_n / zm - mu * hp / zm;
        let nu = a * exp_prev + 2.0 * self.kappa * (1.0 - self.theta * exp_prev) / sigma2;
        Ok(alpha / nu * exp_prev)
    }

    fn f1_log(&self) -> Result<Real> {
        let n = self.v.len();
        let sigma2 = self.sigma * self.sigma;
        let hm = self.h(n - 1)?;
        let hp = self.h(n)?;
        let zp = self.zetap(n)?;
        let exp_n = (-self.v(n)?).exp();
        let exp_next = (-self.v(n + 1)?).exp();
        let mu = (-self.kappa * self.theta - 0.5 * sigma2) * exp_n + self.kappa;
        let a = (2.0 * hp + hm) / zp;
        let gamma = sigma2 * exp_n / zp + mu * hm / zp;
        let nu = a * exp_next + 2.0 * self.kappa * (1.0 - self.theta * exp_next) / sigma2;
        Ok(gamma / nu * exp_next)
    }

    fn set_lower_bc(&mut self, mesher: &Arc<dyn FdmMesher>) -> Result<()> {
        let n = 1;
        let (_alpha, beta, gamma) = self.get_coeff(n)?;
        let f = self.lower_boundary_factor()?;
        let b = -(self.h(n - 1)? + self.h(n)?) / self.zeta(n)?;
        let c = self.h(n - 1)? / self.zetap(n)?;

        for iter in mesher.layout() {
            if iter.coordinates()[self.direction] == 0 {
                let idx = iter.index();
                self.map_x.diag_mut()[idx] = beta + f * b;
                self.map_x.upper_mut()[idx] = gamma + f * c;
            }
        }
        Ok(())
    }

    fn set_upper_bc(&mut self, mesher: &Arc<dyn FdmMesher>) -> Result<()> {
        let n = self.v.len();
        let (alpha, beta, _gamma) = self.get_coeff(n)?;
        let f = self.upper_boundary_factor()?;
        let b = (self.h(n)? + self.h(n - 1)?) / self.zeta(n)?;
        let c = -self.h(n)? / self.zetam(n)?;

        for iter in mesher.layout() {
            if iter.coordinates()[self.direction] == n - 1 {
                let idx = iter.index();
                self.map_x.diag_mut()[idx] = beta + f * b;
                self.map_x.lower_mut()[idx] = alpha + f * c;
            }
        }
        Ok(())
    }
}

impl FdmLinearOp for FdmSquareRootFwdOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        self.map_x.apply(r)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_x.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmSquareRootFwdOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, _t1: Time, _t2: Time) -> Result<()> {
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::from_elem(r.len(), 0.0))
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction {
            self.map_x.apply(r)
        } else {
            Ok(Array::from_elem(r.len(), 0.0))
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_x.solve_splitting(r, s, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array> {
        self.solve_splitting(self.direction, r, s)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map_x.to_matrix()?])
    }
}

/// 2-D Heston Fokker–Planck forward Kolmogorov operator (`QuantLib::FdmHestonFwdOp`).
#[derive(Clone)]
pub struct FdmHestonFwdOp {
    transform: FdmSquareRootTransform,
    kappa: Real,
    theta: Real,
    rho: Real,
    mixed_sigma: Real,
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    variance_values: Array,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    boundary: TripleBandLinearOp,
    l_slice: Array,
    map_x: TripleBandLinearOp,
    map_y: FdmSquareRootFwdOp,
    correlation: NinePointLinearOp,
    leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
    mesher: Arc<dyn FdmMesher>,
}

impl std::fmt::Debug for FdmHestonFwdOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmHestonFwdOp")
            .field("transform", &self.transform)
            .field("kappa", &self.kappa)
            .field("theta", &self.theta)
            .field("rho", &self.rho)
            .field("mixed_sigma", &self.mixed_sigma)
            .finish_non_exhaustive()
    }
}

impl FdmHestonFwdOp {
    /// Creates an `FdmHestonFwdOp` on 2-D `mesher` `(x = ln S, v_coord)`.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if `mesher` is not 2-D or operator
    /// construction fails.
    pub fn new(
        mesher: Arc<dyn FdmMesher>,
        process: &HestonProcess,
        transform: FdmSquareRootTransform,
        leverage_fct: Option<Arc<dyn LocalVolTermStructure>>,
        mixing_factor: Real,
    ) -> Result<Self> {
        ql_require!(
            mesher.layout().dim().len() == 2,
            "FdmHestonFwdOp requires a 2-D mesher"
        );
        let kappa = process.kappa();
        let theta = process.theta();
        let sigma = process.sigma();
        let rho = process.rho();
        let mixed_sigma = mixing_factor * sigma;
        let r_ts = Arc::clone(process.risk_free_rate());
        let q_ts = Arc::clone(process.dividend_yield());

        let locs1 = mesher.locations(1);
        let variance_values = 0.5 * &locs1;
        let dx_map = first_derivative_op(0, &mesher)?;
        let dxx_coeff = if transform == FdmSquareRootTransform::Log {
            0.5 * locs1.exp()
        } else {
            variance_values.clone()
        };
        let mut dxx_map = second_derivative_op(0, &mesher)?.mult(&dxx_coeff)?;
        let mut boundary = TripleBandLinearOp::new(0, Arc::clone(&mesher))?;
        let map_x = TripleBandLinearOp::new(0, Arc::clone(&mesher))?;
        let map_y = FdmSquareRootFwdOp::new(&mesher, kappa, theta, mixed_sigma, 1, transform)?;
        let corr_coeff = if transform == FdmSquareRootTransform::Log {
            Array::from_elem(mesher.layout().size(), rho * mixed_sigma)
        } else {
            (rho * mixed_sigma) * &locs1
        };
        let correlation = second_order_mixed_derivative_op(0, 1, &mesher)?.mult(&corr_coeff)?;

        let n = mesher.layout().dim()[1];
        let lower_bf = map_y.lower_boundary_factor_for(transform)?;
        let upper_bf = map_y.upper_boundary_factor_for(transform)?;
        let log_fac_low = if transform == FdmSquareRootTransform::Log {
            map_y.v(0)?.exp()
        } else {
            1.0
        };
        let log_fac_upp = if transform == FdmSquareRootTransform::Log {
            map_y.v(n + 1)?.exp()
        } else {
            1.0
        };
        let alpha = -2.0 * rho / mixed_sigma * lower_bf * log_fac_low;
        let beta = -2.0 * rho / mixed_sigma * upper_bf * log_fac_upp;

        let f_dx = first_derivative_op(0, &mesher)?;
        for iter in mesher.layout() {
            let co_v = iter.coordinates()[1];
            if co_v == 0 || co_v == n - 1 {
                let factor = if co_v == 0 { alpha } else { beta };
                let idx = iter.index();
                let u_v = factor * f_dx.upper()[idx];
                let d_v = factor * f_dx.diag()[idx];
                let l_v = factor * f_dx.lower()[idx];
                if leverage_fct.is_none() {
                    dxx_map.upper_mut()[idx] += u_v;
                    dxx_map.diag_mut()[idx] += d_v;
                    dxx_map.lower_mut()[idx] += l_v;
                }
                boundary.upper_mut()[idx] = u_v;
                boundary.diag_mut()[idx] = d_v;
                boundary.lower_mut()[idx] = l_v;
            }
        }

        let n_total = mesher.layout().size();
        Ok(Self {
            transform,
            kappa,
            theta,
            rho,
            mixed_sigma,
            r_ts,
            q_ts,
            variance_values,
            dx_map,
            dxx_map,
            boundary,
            l_slice: Array::from_elem(n_total, 1.0),
            map_x,
            map_y,
            correlation,
            leverage_fct,
            mesher,
        })
    }

    fn get_leverage_fct_slice(
        &self,
        lev: &Arc<dyn LocalVolTermStructure>,
        t1: Time,
        t2: Time,
    ) -> Result<Array> {
        let mut v = Array::from_elem(self.mesher.layout().size(), 1.0);
        let t = f64::midpoint(t1, t2);
        let time = lev.max_time().min(t);
        let min_k = lev.min_strike();
        let max_k = lev.max_strike();

        for iter in self.mesher.layout() {
            let nx = iter.coordinates()[0];
            if iter.coordinates()[1] == 0 {
                let x = self.mesher.location(&iter, 0).exp();
                let spot = x.clamp(min_k, max_k);
                v[nx] = lev.local_vol_time(time, spot, true)?.max(0.01);
            } else {
                v[iter.index()] = v[nx];
            }
        }
        Ok(v)
    }
}

impl FdmLinearOp for FdmHestonFwdOp {
    fn apply(&self, r: &Array) -> Result<Array> {
        let mixed = self.apply_mixed(r)?;
        Ok(&(&self.map_x.apply(r)? + &self.map_y.apply(r)?) + &mixed)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        let decomp = self.to_matrix_decomp()?;
        let n = self.mesher.layout().size();
        let mut sum = SparseMatrix::new(n, n);
        for m in decomp {
            for (r, c, val) in m.iter_entries() {
                let prev = sum.get(r, c);
                sum.set(r, c, prev + val);
            }
        }
        Ok(sum)
    }
}

impl FdmLinearOpComposite for FdmHestonFwdOp {
    fn size(&self) -> Size {
        2
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = self
            .r_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .q_ts
            .forward_rate_time(
                t1,
                t2,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let empty = Array::new(0);

        if let Some(lev) = &self.leverage_fct {
            let l_vec = self.get_leverage_fct_slice(lev, t1, t2)?;
            let l_sq = &l_vec * &l_vec;
            let base = self
                .dxx_map
                .mult_r(&l_sq)?
                .add_op(&self.boundary.mult_r(&l_vec)?)?;
            let combined = match self.transform {
                FdmSquareRootTransform::Plain => base
                    .add_op(
                        &self
                            .dx_map
                            .mult_r(&((self.rho * self.mixed_sigma) * &l_vec))?,
                    )?
                    .add_op(&self.dx_map.mult(&self.variance_values)?.mult_r(&l_sq)?)?,
                FdmSquareRootTransform::Power => base
                    .add_op(&self.dx_map.mult_r(
                        &((self.rho * 2.0 * self.kappa * self.theta / self.mixed_sigma) * &l_vec),
                    )?)?
                    .add_op(&self.dx_map.mult(&self.variance_values)?.mult_r(&l_sq)?)?,
                FdmSquareRootTransform::Log => {
                    let exp_2y = 0.5 * (2.0 * &self.variance_values).exp();
                    base.add_op(&self.dx_map.mult(&exp_2y)?.mult_r(&l_sq)?)?
                }
            };
            self.map_x.axpyb(
                &Array::from_elem(1, -r + q),
                &self.dx_map,
                &combined,
                &empty,
            )?;
            self.l_slice = l_vec;
        } else {
            let drift = match self.transform {
                FdmSquareRootTransform::Plain => {
                    &self.variance_values + (-r + q + self.rho * self.mixed_sigma)
                }
                FdmSquareRootTransform::Power => {
                    &self.variance_values
                        + (-r + q + self.rho * 2.0 * self.kappa * self.theta / self.mixed_sigma)
                }
                FdmSquareRootTransform::Log => 0.5 * (2.0 * &self.variance_values).exp() + (-r + q),
            };
            self.map_x
                .axpyb(&drift, &self.dx_map, &self.dxx_map, &empty)?;
        }
        Ok(())
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        if self.leverage_fct.is_some() {
            self.correlation.apply(&(&self.l_slice * r))
        } else {
            self.correlation.apply(r)
        }
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        match direction {
            0 => self.map_x.apply(r),
            1 => self.map_y.apply(r),
            _ => Err(rustingale_core::QlError::InvalidArgument(format!(
                "direction {direction} too large for 2-D FdmHestonFwdOp"
            ))),
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, s: Real) -> Result<Array> {
        match direction {
            0 => self.map_x.solve_splitting(r, s, 1.0),
            1 => self.map_y.solve_splitting(1, r, s),
            _ => Err(rustingale_core::QlError::InvalidArgument(format!(
                "direction {direction} too large for 2-D FdmHestonFwdOp"
            ))),
        }
    }

    fn preconditioner(&self, r: &Array, s: Real) -> Result<Array> {
        self.solve_splitting(1, r, s)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![
            self.map_x.to_matrix()?,
            self.map_y.to_matrix()?,
            self.correlation.to_matrix()?,
        ])
    }
}

/// Initialization density algorithm at the first time step
/// (`QuantLib::FdmHestonGreensFct::Algorithm`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum FdmHestonGreensAlgorithm {
    /// Zero-correlation product of Gaussian spot density and CIR transition density.
    ZeroCorrelation,
    /// Bivariate correlated Gaussian approximation.
    Gaussian,
    /// Exact semi-analytical Heston joint PDF `HestonProcess::pdf`.
    #[default]
    SemiAnalytical,
}

/// Short-maturity Heston Fokker–Planck Green's function initializer
/// (`QuantLib::FdmHestonGreensFct`).
#[derive(Clone)]
pub struct FdmHestonGreensFct {
    l0: Real,
    mesher: Arc<dyn FdmMesher>,
    process: Arc<HestonProcess>,
    transform: FdmSquareRootTransform,
}

impl std::fmt::Debug for FdmHestonGreensFct {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmHestonGreensFct")
            .field("l0", &self.l0)
            .field("transform", &self.transform)
            .finish_non_exhaustive()
    }
}

impl FdmHestonGreensFct {
    /// Creates an `FdmHestonGreensFct` for `mesher`, `process`, `transform`, and initial
    /// leverage `l0`.
    #[must_use]
    pub const fn new(
        mesher: Arc<dyn FdmMesher>,
        process: Arc<HestonProcess>,
        transform: FdmSquareRootTransform,
        l0: Real,
    ) -> Self {
        Self {
            l0,
            mesher,
            process,
            transform,
        }
    }

    /// Evaluates the joint density grid at maturity `t` using `algorithm`.
    ///
    /// # Errors
    /// Returns an error if yield curve queries or underlying density evaluations fail.
    pub fn get(&self, t: Time, algorithm: FdmHestonGreensAlgorithm) -> Result<Array> {
        let r = self
            .process
            .risk_free_rate()
            .forward_rate_time(
                0.0,
                t,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();
        let q = self
            .process
            .dividend_yield()
            .forward_rate_time(
                0.0,
                t,
                Compounding::Continuous,
                Frequency::NoFrequency,
                true,
            )?
            .rate();

        let s0 = self.process.s0().value()?;
        let v0 = self.process.v0();
        let x0 = s0.ln() + (r - q - 0.5 * v0 * self.l0 * self.l0) * t;
        let rho = self.process.rho();
        let theta = self.process.theta();
        let kappa = self.process.kappa();
        let sigma = self.process.sigma();

        let sqrt_rnd = if algorithm == FdmHestonGreensAlgorithm::ZeroCorrelation {
            Some(SquareRootProcessRndCalculator::new(
                v0, kappa, theta, sigma,
            )?)
        } else {
            None
        };

        let layout = self.mesher.layout();
        let mut p = Array::new(layout.size());
        for iter in layout {
            let x = self.mesher.location(&iter, 0);
            let v = if self.transform == FdmSquareRootTransform::Log {
                self.mesher.location(&iter, 1).exp()
            } else {
                self.mesher.location(&iter, 1)
            };

            let mut ret = match algorithm {
                FdmHestonGreensAlgorithm::ZeroCorrelation => {
                    let sd_x = self.l0 * (v0 * t).sqrt();
                    let dx = (x - x0) / sd_x;
                    let p_x = M_1_SQRTPI * M_SQRT1_2 / sd_x * (-0.5 * dx * dx).exp();
                    let p_v = sqrt_rnd
                        .as_ref()
                        .expect("constructed above for ZeroCorrelation")
                        .pdf(v, t)?;
                    p_v * p_x
                }
                FdmHestonGreensAlgorithm::SemiAnalytical => self.process.pdf(x, v, t, 1.0e-4)?,
                FdmHestonGreensAlgorithm::Gaussian => {
                    let sd_x = self.l0 * (v0 * t).sqrt();
                    let sd_v = sigma * (v0 * t).sqrt();
                    let z0 = v0 + kappa * (theta - v0) * t;
                    let dx = (x - x0) / sd_x;
                    let dv = (v - z0) / sd_v;
                    let one_minus_r2 = 1.0 - rho * rho;
                    1.0 / (M_TWOPI * sd_x * sd_v * one_minus_r2.sqrt())
                        * (-(dx * dx + dv * dv - 2.0 * rho * dx * dv) / (2.0 * one_minus_r2)).exp()
                }
            };

            match self.transform {
                FdmSquareRootTransform::Log => ret *= v,
                FdmSquareRootTransform::Plain => {}
                FdmSquareRootTransform::Power => {
                    ret *= v.powf(1.0 - 2.0 * kappa * theta / (sigma * sigma));
                }
            }
            p[iter.index()] = ret;
        }
        Ok(p)
    }
}

/// Multi-dimensional quadrature over an [`FdmMesherComposite`] using a 1-D rule
/// (`QuantLib::FdmMesherIntegral`).
pub struct FdmMesherIntegral<F> {
    meshers: Vec<Arc<dyn Fdm1dMesher>>,
    integrator_1d: F,
}

impl<F> std::fmt::Debug for FdmMesherIntegral<F> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmMesherIntegral")
            .field("dimensions", &self.meshers.len())
            .finish_non_exhaustive()
    }
}

impl<F> FdmMesherIntegral<F>
where
    F: Fn(&Array, &Array) -> Result<Real>,
{
    /// Creates an `FdmMesherIntegral` from `mesher` and a 1-D integrator `(x, y) -> Result<Real>`.
    #[must_use]
    pub fn new(mesher: &FdmMesherComposite, integrator_1d: F) -> Self {
        Self {
            meshers: mesher.meshers().to_vec(),
            integrator_1d,
        }
    }

    /// Recursively integrates grid values `f` over all mesher dimensions.
    ///
    /// # Errors
    /// Returns [`rustingale_core::QlError::InvalidArgument`] if the mesher is empty or the array
    /// length mismatches the layout, or propagates errors from the 1-D integrator.
    pub fn integrate(&self, f: &Array) -> Result<Real> {
        self.integrate_slice(&self.meshers, f.as_slice())
    }

    fn integrate_slice(&self, meshers: &[Arc<dyn Fdm1dMesher>], f: &[Real]) -> Result<Real> {
        ql_require!(
            !meshers.is_empty(),
            "FdmMesherIntegral requires >= 1D mesher"
        );
        let last = &meshers[meshers.len() - 1];
        let x = Array::from_slice(last.locations());
        if meshers.len() == 1 {
            let f_arr = Array::from_slice(f);
            return (self.integrator_1d)(&x, &f_arr);
        }

        let sub_meshers = &meshers[..meshers.len() - 1];
        let sub_size: Size = sub_meshers.iter().map(|m| m.size()).product();
        ql_require!(
            f.len() == sub_size * x.len(),
            "inconsistent integrand vector length ({} vs {})",
            f.len(),
            sub_size * x.len()
        );

        let mut g = Array::new(x.len());
        for i in 0..x.len() {
            let chunk = &f[i * sub_size..(i + 1) * sub_size];
            g[i] = self.integrate_slice(sub_meshers, chunk)?;
        }
        (self.integrator_1d)(&x, &g)
    }
}
