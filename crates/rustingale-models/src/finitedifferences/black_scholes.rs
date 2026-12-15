//! Black-Scholes finite-difference mesher and operator
//! (`ql/methods/finitedifferences/meshers/fdmblackscholesmesher.{hpp,cpp}` and
//! `ql/methods/finitedifferences/operators/fdmblackscholesop.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Dividend, QuantoTermStructure};
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::distributions::InverseCumulativeNormal;
use rustingale_math::matrix_utilities::SparseMatrix;
use rustingale_methods::finitedifferences::{
    Concentrating1dMesher, Fdm1dMesher, FdmLinearOp, FdmLinearOpComposite, FdmMesher,
    Predefined1dMesher, TripleBandLinearOp, Uniform1dMesher, first_derivative_op,
    second_derivative_op,
};
use rustingale_methods::stochastic_process::StochasticProcess1D;
use rustingale_termstructures::volatility::{BlackVolTermStructure, LocalVolTermStructure};
use rustingale_termstructures::yields::YieldTermStructure;

use super::forward_rate;
use super::quanto_helper::FdmQuantoHelper;
use crate::processes::GeneralizedBlackScholesProcess;

/// Grid controls of [`fdm_black_scholes_mesher`], with the C++ defaults.
#[derive(Debug, Clone)]
pub struct FdmBlackScholesMesherParams {
    /// Lower bound of `ln S`, overriding the computed one.
    pub x_min_constraint: Option<Real>,
    /// Upper bound of `ln S`, overriding the computed one.
    pub x_max_constraint: Option<Real>,
    /// Tail probability left outside the grid (default `1e-4`).
    pub eps: Real,
    /// Widening of the grid beyond the `1 - eps` quantile (default `1.5`).
    pub scale_factor: Real,
    /// Spot level and density at which to concentrate grid points.
    pub c_point: Option<(Real, Real)>,
    /// Added to the spot before projecting forwards (default `0`).
    pub spot_adjustment: Real,
    /// Quanto adjustment of the dividend curve (default none).
    pub quanto_helper: Option<Arc<FdmQuantoHelper>>,
}

impl Default for FdmBlackScholesMesherParams {
    fn default() -> Self {
        Self {
            x_min_constraint: None,
            x_max_constraint: None,
            eps: 0.0001,
            scale_factor: 1.5,
            c_point: None,
            spot_adjustment: 0.0,
            quanto_helper: None,
        }
    }
}

/// 1-D `ln S` mesher for a Black-Scholes process (`QuantLib::FdmBlackScholesMesher`).
///
/// The grid spans the lowest and highest forward reached up to `maturity`
/// (dividends lower the forward when paid), widened by `scale_factor` times the
/// `1 - eps` normal quantile of the total volatility at `strike`. It concentrates
/// points around `c_point` when that lies inside, and is uniform otherwise.
///
/// With a quanto helper the forwards use the quanto-adjusted dividend curve
/// ([`QuantoTermStructure`] at `strike`).
///
/// # Errors
/// Returns an error if the spot is not positive, or a curve, the volatility or the
/// underlying mesher fails.
pub fn fdm_black_scholes_mesher(
    size: Size,
    process: &GeneralizedBlackScholesProcess,
    maturity: Time,
    strike: Real,
    params: &FdmBlackScholesMesherParams,
    dividends: &[Arc<dyn Dividend>],
) -> Result<Predefined1dMesher> {
    let spot = process.x0();
    ql_require!(spot > 0.0, "negative or null underlying given");

    let mut intermediate_steps: Vec<(Time, Real)> = Vec::new();
    for d in dividends {
        let t = process.time(d.date())?;
        if (0.0..=maturity).contains(&t) {
            intermediate_steps.push((t, d.amount(d.date())?));
        }
    }
    let intermediate_time_steps = ((24.0 * maturity) as Size).max(2);
    for i in 0..intermediate_time_steps {
        intermediate_steps.push((
            (i + 1) as Real * (maturity / intermediate_time_steps as Real),
            0.0,
        ));
    }
    intermediate_steps.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));

    let r_ts = process.risk_free_rate();
    let q_ts: Arc<dyn YieldTermStructure> = match &params.quanto_helper {
        Some(helper) => Arc::new(QuantoTermStructure::new(
            Arc::clone(process.dividend_yield()),
            Arc::clone(r_ts),
            Arc::clone(helper.foreign_risk_free_rate()),
            Arc::clone(process.black_volatility()),
            strike,
            Arc::clone(helper.exchange_rate_volatility()),
            helper.exch_rate_atm_level(),
            helper.equity_fx_correlation(),
            spot,
        )),
        None => Arc::clone(process.dividend_yield()),
    };
    let mut last_div_time = 0.0;
    let mut fwd = spot + params.spot_adjustment;
    let (mut mi, mut ma) = (fwd, fwd);
    for &(div_time, div_amount) in &intermediate_steps {
        fwd = fwd / r_ts.discount_time(div_time, false)?
            * r_ts.discount_time(last_div_time, false)?
            * q_ts.discount_time(div_time, false)?
            / q_ts.discount_time(last_div_time, false)?;
        mi = mi.min(fwd);
        ma = ma.max(fwd);
        fwd -= div_amount;
        mi = mi.min(fwd);
        ma = ma.max(fwd);
        last_div_time = div_time;
    }

    let norm_inv_eps = InverseCumulativeNormal::default().value(1.0 - params.eps);
    let sigma_sqrt_t = process
        .black_volatility()
        .black_vol_time(maturity, strike, false)?
        * maturity.sqrt();
    let width = sigma_sqrt_t * norm_inv_eps * params.scale_factor;
    let x_min = params.x_min_constraint.unwrap_or(mi.ln() - width);
    let x_max = params.x_max_constraint.unwrap_or(ma.ln() + width);

    let locations = match params.c_point {
        Some((level, density)) if (x_min..=x_max).contains(&level.ln()) => {
            Concentrating1dMesher::single_point(
                x_min,
                x_max,
                size,
                Some((level.ln(), density)),
                false,
            )?
            .locations()
            .to_vec()
        }
        _ => Uniform1dMesher::new(x_min, x_max, size)?
            .locations()
            .to_vec(),
    };
    Predefined1dMesher::new(&locations)
}

/// Equity mesher in `ln S` covering several strikes at once
/// (`QuantLib::FdmBlackScholesMultiStrikeMesher`).
///
/// The bounds come from the forwards `S² / K · D` at the largest and smallest
/// strike, so that rescaling a solution by `K / K_i` (the multi-strike result
/// mapping of the Heston engines) stays on the grid. Points are concentrated
/// around `c_point` = `(level, density)` when its log lies inside the grid.
///
/// # Errors
/// Returns an error if the spot or a forward is not positive, `strikes` is
/// empty, or a curve cannot be read.
pub fn fdm_black_scholes_multi_strike_mesher(
    size: Size,
    process: &GeneralizedBlackScholesProcess,
    maturity: Time,
    strikes: &[Real],
    eps: Real,
    scale_factor: Real,
    c_point: Option<(Real, Real)>,
) -> Result<Predefined1dMesher> {
    let spot = process.x0();
    ql_require!(spot > 0.0, "negative or null underlying given");
    ql_require!(!strikes.is_empty(), "no strikes given");
    let d = process.dividend_yield().discount_time(maturity, false)?
        / process.risk_free_rate().discount_time(maturity, false)?;
    let min_strike = strikes.iter().copied().fold(Real::INFINITY, Real::min);
    let max_strike = strikes.iter().copied().fold(Real::NEG_INFINITY, Real::max);
    let f_min = spot * spot / max_strike * d;
    let f_max = spot * spot / min_strike * d;
    ql_require!(f_min > 0.0, "negative forward given");

    let norm_inv_eps = InverseCumulativeNormal::default().value(1.0 - eps);
    let vol = process.black_volatility();
    let sigma_sqrt_t_min = vol.black_vol_time(maturity, min_strike, false)? * maturity.sqrt();
    let sigma_sqrt_t_max = vol.black_vol_time(maturity, max_strike, false)? * maturity.sqrt();
    let x_min = (0.8 * (0.8 * spot * spot / max_strike).ln()).min(
        f_min.ln()
            - sigma_sqrt_t_min * norm_inv_eps * scale_factor
            - sigma_sqrt_t_min * sigma_sqrt_t_min / 2.0,
    );
    let x_max = (1.2 * (0.8 * spot * spot / min_strike).ln()).max(
        f_max.ln() + sigma_sqrt_t_max * norm_inv_eps * scale_factor
            - sigma_sqrt_t_max * sigma_sqrt_t_max / 2.0,
    );
    let locations = match c_point {
        Some((level, density)) if (x_min..=x_max).contains(&level.ln()) => {
            Concentrating1dMesher::single_point(
                x_min,
                x_max,
                size,
                Some((level.ln(), density)),
                false,
            )?
            .locations()
            .to_vec()
        }
        _ => Uniform1dMesher::new(x_min, x_max, size)?
            .locations()
            .to_vec(),
    };
    Predefined1dMesher::new(&locations)
}

/// Where [`FdmBlackScholesOp`] takes its volatility from.
#[derive(Clone)]
pub(super) enum Volatility {
    /// Black forward variance at a fixed strike.
    Black {
        vol_ts: Arc<dyn BlackVolTermStructure>,
        strike: Real,
    },
    /// Local volatility at each grid point.
    Local {
        local_vol: Arc<dyn LocalVolTermStructure>,
        /// Spot level at each grid point.
        x: Array,
        /// Volatility used where the local volatility cannot be computed (`None`:
        /// such points are an error).
        illegal_local_vol_overwrite: Option<Real>,
    },
}

impl Volatility {
    /// The Black forward variance of `process` at `strike`.
    pub(super) fn black(process: &GeneralizedBlackScholesProcess, strike: Real) -> Self {
        Self::Black {
            vol_ts: Arc::clone(process.black_volatility()),
            strike,
        }
    }

    /// The local volatility of `process` at the points of `mesher` along
    /// `direction`.
    pub(super) fn local(
        mesher: &dyn FdmMesher,
        process: &GeneralizedBlackScholesProcess,
        illegal_local_vol_overwrite: Option<Real>,
        direction: Size,
    ) -> Self {
        Self::Local {
            local_vol: Arc::clone(process.local_volatility()),
            x: mesher.locations(direction).exp(),
            illegal_local_vol_overwrite,
        }
    }

    /// Variance per year over `[t1, t2]`: one value for all points under a
    /// Black volatility, one per point under a local one.
    pub(super) fn variances(&self, t1: Time, t2: Time) -> Result<Array> {
        match self {
            Self::Local {
                local_vol,
                x,
                illegal_local_vol_overwrite,
            } => {
                let t = Real::midpoint(t1, t2);
                x.iter()
                    .map(|&x| {
                        let vol = local_vol
                            .local_vol_time(t, x, true)
                            .or_else(|e| illegal_local_vol_overwrite.ok_or(e))?;
                        Ok(vol * vol)
                    })
                    .collect()
            }
            Self::Black { vol_ts, strike } => Ok(Array::from_elem(
                1,
                vol_ts.black_forward_variance_time(t1, t2, *strike, false)? / (t2 - t1),
            )),
        }
    }

    pub(super) fn fill_variances(&self, t1: Time, t2: Time, out: &mut Vec<Real>) -> Result<()> {
        match self {
            Self::Local {
                local_vol,
                x,
                illegal_local_vol_overwrite,
            } => {
                let t = Real::midpoint(t1, t2);
                out.clear();
                out.reserve(x.len());
                for &xi in x {
                    let vol = local_vol
                        .local_vol_time(t, xi, true)
                        .or_else(|e| illegal_local_vol_overwrite.ok_or(e))?;
                    out.push(vol * vol);
                }
                Ok(())
            }
            Self::Black { vol_ts, strike } => {
                out.resize(1, 0.0);
                out[0] = vol_ts.black_forward_variance_time(t1, t2, *strike, false)? / (t2 - t1);
                Ok(())
            }
        }
    }
}

/// Backward Black-Scholes operator in `ln S` (`QuantLib::FdmBlackScholesOp`).
///
/// With a quanto helper the drift is lowered by its adjustment.
#[derive(Clone)]
pub struct FdmBlackScholesOp {
    r_ts: Arc<dyn YieldTermStructure>,
    q_ts: Arc<dyn YieldTermStructure>,
    volatility: Volatility,
    dx_map: TripleBandLinearOp,
    dxx_map: TripleBandLinearOp,
    map_t: TripleBandLinearOp,
    direction: Size,
    quanto_helper: Option<Arc<FdmQuantoHelper>>,
    v_buf: Vec<Real>,
    half_v_buf: Vec<Real>,
    drift_buf: Vec<Real>,
}

impl std::fmt::Debug for FdmBlackScholesOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FdmBlackScholesOp")
            .field("direction", &self.direction)
            .field(
                "local_vol",
                &matches!(self.volatility, Volatility::Local { .. }),
            )
            .finish_non_exhaustive()
    }
}

impl FdmBlackScholesOp {
    /// Operator in `direction` using the Black forward variance at `strike`.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn new(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        strike: Real,
        direction: Size,
    ) -> Result<Self> {
        Self::build(
            mesher,
            process,
            Volatility::black(process, strike),
            direction,
        )
    }

    /// Operator in `direction` using the process's local volatility; where it cannot
    /// be computed, `illegal_local_vol_overwrite` is used if given.
    ///
    /// # Errors
    /// Returns an error if the derivative operators cannot be built.
    pub fn with_local_vol(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        illegal_local_vol_overwrite: Option<Real>,
        direction: Size,
    ) -> Result<Self> {
        let volatility = Volatility::local(
            mesher.as_ref(),
            process,
            illegal_local_vol_overwrite,
            direction,
        );
        Self::build(mesher, process, volatility, direction)
    }

    fn build(
        mesher: &Arc<dyn FdmMesher>,
        process: &GeneralizedBlackScholesProcess,
        volatility: Volatility,
        direction: Size,
    ) -> Result<Self> {
        let buf_cap = match &volatility {
            Volatility::Black { .. } => 1,
            Volatility::Local { x, .. } => x.len(),
        };
        Ok(Self {
            r_ts: Arc::clone(process.risk_free_rate()),
            q_ts: Arc::clone(process.dividend_yield()),
            volatility,
            dx_map: first_derivative_op(direction, mesher)?,
            dxx_map: second_derivative_op(direction, mesher)?,
            map_t: TripleBandLinearOp::new(direction, Arc::clone(mesher))?,
            direction,
            quanto_helper: None,
            v_buf: Vec::with_capacity(buf_cap),
            half_v_buf: Vec::with_capacity(buf_cap),
            drift_buf: Vec::with_capacity(buf_cap),
        })
    }

    /// Lowers the drift by the quanto adjustment of `quanto_helper`.
    #[must_use]
    pub fn with_quanto_helper(mut self, quanto_helper: Option<Arc<FdmQuantoHelper>>) -> Self {
        self.quanto_helper = quanto_helper;
        self
    }
}

impl FdmLinearOp for FdmBlackScholesOp {
    fn apply(&self, u: &Array) -> Result<Array> {
        self.map_t.apply(u)
    }

    fn apply_into(&self, u: &Array, out: &mut [Real]) -> Result<()> {
        self.map_t.apply_into_slice(u.as_slice(), out)
    }

    fn to_matrix(&self) -> Result<SparseMatrix> {
        self.map_t.to_matrix()
    }
}

impl FdmLinearOpComposite for FdmBlackScholesOp {
    fn size(&self) -> Size {
        1
    }

    fn set_time(&mut self, t1: Time, t2: Time) -> Result<()> {
        let r = forward_rate(self.r_ts.as_ref(), t1, t2)?;
        let q = forward_rate(self.q_ts.as_ref(), t1, t2)?;
        self.volatility.fill_variances(t1, t2, &mut self.v_buf)?;
        let len = self.v_buf.len();
        self.half_v_buf.resize(len, 0.0);
        self.drift_buf.resize(len, 0.0);
        let rq = r - q;
        for i in 0..len {
            let hv = 0.5 * self.v_buf[i];
            self.half_v_buf[i] = hv;
            self.drift_buf[i] = rq - hv;
        }
        if let Some(helper) = &self.quanto_helper {
            let v_sqrt: Array = self.v_buf.iter().map(|&v| v.sqrt()).collect();
            let adj = helper.quanto_adjustments(&v_sqrt, t1, t2)?;
            for (d, &a) in self.drift_buf.iter_mut().zip(adj.iter()) {
                *d -= a;
            }
        }
        self.map_t.axpyb_scaled(
            &self.drift_buf,
            &self.dx_map,
            &self.half_v_buf,
            &self.dxx_map,
            &[-r],
        )
    }

    fn apply_mixed(&self, r: &Array) -> Result<Array> {
        Ok(Array::new(r.len()))
    }

    fn apply_mixed_into(&self, _r: &Array, out: &mut [Real]) -> Result<()> {
        out.fill(0.0);
        Ok(())
    }

    fn apply_direction(&self, direction: Size, r: &Array) -> Result<Array> {
        if direction == self.direction {
            self.map_t.apply(r)
        } else {
            Ok(Array::new(r.len()))
        }
    }

    fn apply_direction_into(&self, direction: Size, r: &Array, out: &mut [Real]) -> Result<()> {
        if direction == self.direction {
            self.map_t.apply_into_slice(r.as_slice(), out)
        } else {
            out.fill(0.0);
            Ok(())
        }
    }

    fn solve_splitting(&self, direction: Size, r: &Array, dt: Real) -> Result<Array> {
        if direction == self.direction {
            self.map_t.solve_splitting(r, dt, 1.0)
        } else {
            Ok(r.clone())
        }
    }

    fn solve_splitting_into(
        &self,
        direction: Size,
        r: &Array,
        dt: Real,
        out: &mut [Real],
        temp: &mut Vec<Real>,
    ) -> Result<()> {
        if direction == self.direction {
            self.map_t
                .solve_splitting_into(r.as_slice(), dt, 1.0, out, temp)
        } else {
            out.copy_from_slice(r.as_slice());
            Ok(())
        }
    }

    fn preconditioner(&self, r: &Array, dt: Real) -> Result<Array> {
        self.solve_splitting(self.direction, r, dt)
    }

    fn to_matrix_decomp(&self) -> Result<Vec<SparseMatrix>> {
        Ok(vec![self.map_t.to_matrix()?])
    }
}
