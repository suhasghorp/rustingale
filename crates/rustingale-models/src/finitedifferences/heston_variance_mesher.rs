//! Variance mesher for the Heston model
//! (`ql/methods/finitedifferences/meshers/fdmhestonvariancemesher.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::distributions::{
    InverseCumulativeNormal, InverseNonCentralCumulativeChiSquareDistribution,
    NonCentralCumulativeChiSquareDistribution,
};
use rustingale_math::integrals::{GaussLobattoIntegral, Integrator};
use rustingale_math::interpolations::LinearInterpolation;
use rustingale_methods::finitedifferences::{Fdm1dMesher, Predefined1dMesher};
use rustingale_termstructures::volatility::LocalVolTermStructure;

use crate::processes::HestonProcess;

/// Spot points at which the leverage function is averaged per time step.
const S_AVG_STEPS: Size = 50;

/// Grid controls of [`FdmHestonVarianceMesher`], with the C++ defaults.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FdmHestonVarianceMesherParams {
    /// Number of times in `(0, maturity]` whose variance quantiles are averaged
    /// (default `10`).
    pub t_avg_steps: Size,
    /// Tail probability left above the grid (default `1e-4`).
    pub epsilon: Real,
    /// Factor applied to the vol of vol (default `1`).
    pub mixing_factor: Real,
}

impl Default for FdmHestonVarianceMesherParams {
    fn default() -> Self {
        Self {
            t_avg_steps: 10,
            epsilon: 0.0001,
            mixing_factor: 1.0,
        }
    }
}

/// 1-D mesher of the Heston variance (`QuantLib::FdmHestonVarianceMesher`).
///
/// Points are averaged quantiles of the non-central chi-square distribution of
/// the variance at `t_avg_steps` times up to maturity; if those cannot be computed
/// it falls back to a uniform grid of ±4 standard deviations around `v0` and
/// `theta`. The point nearest `v0` is moved onto `v0`.
#[derive(Debug, Clone)]
pub struct FdmHestonVarianceMesher {
    mesher: Predefined1dMesher,
    vola_estimate: Real,
}

impl FdmHestonVarianceMesher {
    /// Variance mesher of `size` points for `process` up to `maturity`.
    ///
    /// # Errors
    /// Returns an error if `size < 2` or the volatility estimate cannot be
    /// integrated.
    pub fn new(
        size: Size,
        process: &HestonProcess,
        maturity: Time,
        params: &FdmHestonVarianceMesherParams,
    ) -> Result<Self> {
        ql_require!(size >= 2, "variance mesher needs at least two points");
        let mixed_sigma = process.sigma() * params.mixing_factor;
        // C++ falls back to the uniform grid when the non-central chi-square
        // quantiles fail (see `quantile_grid`).
        let v0 = process.v0();
        let (mut v_grid, mut p_grid) = quantile_grid(size, process, maturity, params)
            .unwrap_or_else(|_| fallback_grid(size, process, mixed_sigma));

        let kappa = process.kappa();
        let skew_hint = if kappa == 0.0 {
            1.0
        } else {
            (mixed_sigma / kappa).max(1.0)
        };
        p_grid.sort_by(Real::total_cmp);
        let variance = LinearInterpolation::new(p_grid.clone(), v_grid.clone())?;
        let vol = |x: Real| {
            variance
                .value_with_extrapolation(x, true)
                .map_or(Real::NAN, Real::sqrt)
        };
        let vola_estimate = GaussLobattoIntegral::with_defaults(100_000, 1e-4)?.integrate(
            &vol,
            p_grid[0],
            p_grid[size - 1],
        )? * skew_hint.powf(1.5);

        for i in 1..size {
            if v_grid[i - 1] <= v0 && v_grid[i] >= v0 {
                if (v_grid[i - 1] - v0).abs() < (v_grid[i] - v0).abs() {
                    v_grid[i - 1] = v0;
                } else {
                    v_grid[i] = v0;
                }
            }
        }
        Ok(Self {
            mesher: Predefined1dMesher::new(&v_grid)?,
            vola_estimate,
        })
    }

    /// Variance mesher whose volatility estimate is scaled by the average
    /// of `leverage_fct` over the likely spots up to `maturity`
    /// (`QuantLib::FdmHestonLocalVolatilityVarianceMesher`); with no leverage
    /// function it is [`new`](Self::new).
    ///
    /// # Errors
    /// Returns an error if the mesher cannot be built or the leverage
    /// function cannot be evaluated.
    pub fn with_leverage_function(
        size: Size,
        process: &HestonProcess,
        leverage_fct: Option<&Arc<dyn LocalVolTermStructure>>,
        maturity: Time,
        params: &FdmHestonVarianceMesherParams,
    ) -> Result<Self> {
        let mut mesher = Self::new(size, process, maturity, params)?;
        let Some(leverage_fct) = leverage_fct else {
            return Ok(mesher);
        };
        let s0 = process.s0().value()?;
        let eps = params.epsilon;
        let mut leverage_sum = leverage_fct.local_vol_time(0.0, s0, true)?;
        let mut leverage_count: Real = 1.0;
        let r_ts = process.risk_free_rate();
        let q_ts = process.dividend_yield();
        let inverse_normal = InverseCumulativeNormal::default();
        let u: Vec<Real> = (0..S_AVG_STEPS)
            .map(|i| eps + ((1.0 - 2.0 * eps) / (S_AVG_STEPS - 1) as Real) * i as Real)
            .collect();
        let steps = params.t_avg_steps;
        for l in 1..=steps {
            let t = maturity * l as Real / steps as Real;
            let vol = mesher.vola_estimate * leverage_sum / leverage_count;
            let fwd = s0 * q_ts.discount_time(t, false)? / r_ts.discount_time(t, false)?;
            let sig = u
                .iter()
                .map(|&ui| {
                    let f = fwd * (inverse_normal.value(ui) * vol * t.sqrt()).exp();
                    Ok(leverage_fct.local_vol_time(t, f, true)?.powi(2))
                })
                .collect::<Result<Vec<Real>>>()?;
            let variance = LinearInterpolation::new(u.clone(), sig)?;
            let leverage_vol = |x: Real| {
                variance
                    .value_with_extrapolation(x, true)
                    .map_or(Real::NAN, Real::sqrt)
            };
            let leverage_avg = GaussLobattoIntegral::with_defaults(10_000, 1e-4)?.integrate(
                &leverage_vol,
                u[0],
                u[S_AVG_STEPS - 1],
            )? / (1.0 - 2.0 * eps);
            leverage_sum += leverage_avg;
            leverage_count += 1.0;
        }
        mesher.vola_estimate *= leverage_sum / leverage_count;
        Ok(mesher)
    }

    /// Average volatility over the grid's probability range, scaled up for strong
    /// skew; used to size the equity grid.
    #[must_use]
    pub const fn vola_estimate(&self) -> Real {
        self.vola_estimate
    }
}

/// Averaged variance quantiles and their probabilities.
fn quantile_grid(
    size: Size,
    process: &HestonProcess,
    maturity: Time,
    params: &FdmHestonVarianceMesherParams,
) -> Result<(Vec<Real>, Vec<Real>)> {
    let (kappa, theta, v0, eps) = (
        process.kappa(),
        process.theta(),
        process.v0(),
        params.epsilon,
    );
    let sigma2 = (process.sigma() * params.mixing_factor).powi(2);
    let df = 4.0 * theta * kappa / sigma2;
    let steps = params.t_avg_steps;
    let mut grid: Vec<(Real, Real)> = Vec::with_capacity(size * steps);
    for l in 1..=steps {
        let t = maturity * l as Real / steps as Real;
        let decay = (-kappa * t).exp();
        let ncp = 4.0 * kappa * decay / (sigma2 * (1.0 - decay)) * v0;
        // C++'s CDF series starts from exp(-ncp/2): once that underflows its
        // CDF is zero everywhere, its inverse fails and the mesher falls
        // back. This port's CDF switches series and converges there, so the
        // failure is reproduced here to place the grid as C++ does.
        ql_require!(
            (-0.5 * ncp).exp() > 0.0,
            "non-centrality {ncp} beyond C++'s chi-squared series"
        );
        let k = sigma2 * (1.0 - decay) / (4.0 * kappa);
        let inverse = InverseNonCentralCumulativeChiSquareDistribution::new(df, ncp, 100, 1e-8)?;
        let cumulative = NonCentralCumulativeChiSquareDistribution::new(df, ncp)?;
        let q_min = 0.0;
        let q_max = v0.max(k * inverse.try_value(1.0 - eps)?);
        let min_v_step = (q_max - q_min) / (50 * size) as Real;
        let (mut p, mut v_tmp) = (0.0, q_min);
        grid.push((q_min, eps));
        for i in 1..size {
            p += (1.0 - eps - p) / (size - i) as Real;
            let vx = (v_tmp + min_v_step).max(k * inverse.try_value(p)?);
            p = cumulative.try_value(vx / k)?;
            v_tmp = vx;
            grid.push((vx, p));
        }
    }
    grid.sort_by(|a, b| a.0.total_cmp(&b.0).then(a.1.total_cmp(&b.1)));

    let n = grid.len();
    let (mut v_grid, mut p_grid) = (vec![0.0; size], vec![0.0; size]);
    for i in 0..size {
        let (b, e) = (i * n / size, (i + 1) * n / size);
        for &(v, p) in &grid[b..e] {
            v_grid[i] += v / (e - b) as Real;
            p_grid[i] += p / (e - b) as Real;
        }
    }
    Ok((v_grid, p_grid))
}

/// Uniform grid of ±4 standard deviations of the stationary variance around `v0`
/// and `theta`.
fn fallback_grid(size: Size, process: &HestonProcess, mixed_sigma: Real) -> (Vec<Real>, Vec<Real>) {
    let vol = mixed_sigma * (process.theta() / (2.0 * process.kappa())).sqrt();
    let (v0, mean) = (process.v0(), process.theta());
    let upper = (v0 + 4.0 * vol).max(mean + 4.0 * vol);
    let lower = (v0 - 4.0 * vol).min(mean - 4.0 * vol).max(0.0);
    let n = (size - 1) as Real;
    (0..size)
        .map(|i| (lower + i as Real * (upper - lower) / n, i as Real / n))
        .unzip()
}

impl Fdm1dMesher for FdmHestonVarianceMesher {
    fn size(&self) -> Size {
        self.mesher.size()
    }

    fn dplus(&self, index: Size) -> Option<Real> {
        self.mesher.dplus(index)
    }

    fn dminus(&self, index: Size) -> Option<Real> {
        self.mesher.dminus(index)
    }

    fn location(&self, index: Size) -> Real {
        self.mesher.location(index)
    }

    fn locations(&self) -> &[Real] {
        self.mesher.locations()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use rustingale_core::SimpleQuote;
    use rustingale_termstructures::volatility::{LocalConstantVol, LocalVolTermStructure};
    use rustingale_termstructures::yields::FlatForward;
    use rustingale_time::daycounters::Actual365Fixed;
    use rustingale_time::{Date, DayCounter, Month};

    use super::*;

    #[test]
    fn constant_leverage_scales_the_vola_estimate() {
        let today = Date::new(21, Month::April, 2019).unwrap();
        let dc = DayCounter::new(Actual365Fixed::new());
        let process = HestonProcess::new(
            Arc::new(FlatForward::continuous(today, 0.025, dc.clone()).unwrap()),
            Arc::new(FlatForward::continuous(today, 0.03, dc.clone()).unwrap()),
            SimpleQuote::new(100.0).into_arc(),
            0.0225,
            1.0,
            0.0225,
            0.5,
            0.0,
        );
        let params = FdmHestonVarianceMesherParams::default();
        let plain = FdmHestonVarianceMesher::new(20, &process, 0.75, &params).unwrap();
        let unlevered =
            FdmHestonVarianceMesher::with_leverage_function(20, &process, None, 0.75, &params)
                .unwrap();
        assert!((unlevered.vola_estimate() - plain.vola_estimate()).abs() < 1e-15);

        let leverage: Arc<dyn LocalVolTermStructure> =
            Arc::new(LocalConstantVol::new(today, 2.0, dc));
        let levered = FdmHestonVarianceMesher::with_leverage_function(
            20,
            &process,
            Some(&leverage),
            0.75,
            &params,
        )
        .unwrap();
        // the leverage averages to 2 at every step
        assert!((levered.vola_estimate() - 2.0 * plain.vola_estimate()).abs() < 1e-8);
        assert_eq!(levered.locations(), plain.locations());
    }
}
