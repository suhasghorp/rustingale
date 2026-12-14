//! Collocating local volatility model with an Ornstein-Uhlenbeck kernel
//! (`ql/experimental/models/normalclvmodel.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::constants::M_SQRT2;
use rustingale_core::{Real, Result, Size, Time, ql_require};
use rustingale_math::Array;
use rustingale_math::distributions::{CumulativeNormalDistribution, InverseCumulativeNormal};
use rustingale_math::integrals::GaussHermiteIntegration;
use rustingale_math::interpolations::LagrangeInterpolation;
use rustingale_methods::StochasticProcess1D;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, OrnsteinUhlenbeckProcess};
use rustingale_models::rnd::{GbsmRndCalculator, RiskNeutralDensityCalculator};
use rustingale_time::Date;

/// Grzelak's collocating local volatility model on an Ornstein-Uhlenbeck
/// process `X` (`QuantLib::NormalCLVModel`).
///
/// The asset is `S(t) = g(t, X(t))`, where `g` makes the distribution of
/// `S(t)` the one the smile of a Black-Scholes process implies. At each
/// maturity `g` is a polynomial through the quantiles of both at
/// Gauss-Hermite collocation points; it is linear in time between them.
/// See *The CLV Framework - A Fresh Look at Efficient Pricing with Smile*
/// (2016).
///
/// The model is immutable: [`Self::mapping`] builds `g` (C++'s `g()`).
#[derive(Debug, Clone)]
pub struct NormalClvModel {
    bs_process: Arc<GeneralizedBlackScholesProcess>,
    ou_process: OrnsteinUhlenbeckProcess,
    maturity_dates: Vec<Date>,
    rnd: GbsmRndCalculator,
    /// Gauss-Hermite points for the standard normal density.
    x: Array,
    /// The points are `sigma` times too wide for `X`.
    sigma: Real,
}

impl NormalClvModel {
    /// Model of `bs_process`'s smile on `ou_process`, with `lagrange_order`
    /// collocation points at each of the `maturity_dates`.
    ///
    /// # Errors
    /// Returns an error if the dates are not increasing or `lagrange_order`
    /// is less than 2.
    pub fn new(
        bs_process: Arc<GeneralizedBlackScholesProcess>,
        ou_process: OrnsteinUhlenbeckProcess,
        maturity_dates: Vec<Date>,
        lagrange_order: Size,
    ) -> Result<Self> {
        ql_require!(
            lagrange_order >= 2,
            "at least two collocation points required"
        );
        ql_require!(
            maturity_dates.is_sorted_by(|a, b| a < b),
            "dates must be sorted"
        );
        let mut x: Vec<Real> = GaussHermiteIntegration::with_order(lagrange_order)?
            .x()
            .iter()
            .map(|x| M_SQRT2 * x)
            .collect();
        x.sort_by(Real::total_cmp);
        x.reverse();
        Ok(Self {
            rnd: GbsmRndCalculator::new(Arc::clone(&bs_process)),
            bs_process,
            ou_process,
            maturity_dates,
            x: x.into(),
            sigma: 1.0,
        })
    }

    /// Moves the collocation points so that the largest is the
    /// `p_max` quantile and the smallest the `1 - p_max` one.
    ///
    /// C++'s `pMin` is `1 - p_max`; it ignores it when given both.
    ///
    /// # Errors
    /// Returns an error if `p_max` is not in `(1/2, 1)`.
    pub fn with_max_probability(mut self, p_max: Real) -> Result<Self> {
        ql_require!(
            p_max > 0.5 && p_max < 1.0,
            "maximum probability ({p_max}) must be in (1/2, 1)"
        );
        self.sigma = self.x[0] / InverseCumulativeNormal::standard().value(p_max);
        Ok(self)
    }

    /// Cumulative distribution function of the asset at `date`.
    ///
    /// # Errors
    /// Returns an error if the smile cannot be evaluated.
    pub fn cdf(&self, date: Date, x: Real) -> Result<Real> {
        self.rnd.cdf(x, self.bs_process.time(date)?)
    }

    /// Inverse of [`Self::cdf`].
    ///
    /// # Errors
    /// Returns an error if the quantile cannot be found.
    pub fn inv_cdf(&self, date: Date, q: Real) -> Result<Real> {
        self.rnd.invcdf(q, self.bs_process.time(date)?)
    }

    /// Collocation points of the Ornstein-Uhlenbeck process at `date`, in
    /// decreasing order.
    ///
    /// Deviation: they include the effect of
    /// [`Self::with_max_probability`], so that each is mapped to the
    /// matching one of [`Self::collocation_points_y`]; C++ leaves it out
    /// here, though not in the mapping.
    ///
    /// # Errors
    /// Returns an error if the date cannot be converted to a time.
    pub fn collocation_points_x(&self, date: Date) -> Result<Array> {
        let (mean, deviation) = moments(&self.ou_process, self.bs_process.time(date)?);
        Ok(self
            .x
            .iter()
            .map(|x| mean + deviation * x / self.sigma)
            .collect())
    }

    /// Collocation points of the asset at `date`.
    ///
    /// # Errors
    /// Returns an error if a quantile cannot be found.
    pub fn collocation_points_y(&self, date: Date) -> Result<Array> {
        let normal = CumulativeNormalDistribution::standard();
        self.x
            .iter()
            .map(|x| self.inv_cdf(date, normal.value(x / self.sigma)))
            .collect::<Result<Vec<_>>>()
            .map(Array::from)
    }

    /// The function `g` with `S(t) = g(t, X(t))`.
    ///
    /// # Errors
    /// Returns an error if there are fewer than two maturities or a
    /// quantile cannot be found.
    pub fn mapping(&self) -> Result<NormalClvMapping> {
        ql_require!(
            self.maturity_dates.len() >= 2,
            "at least two maturities required"
        );
        let times = self
            .maturity_dates
            .iter()
            .map(|&date| self.bs_process.time(date))
            .collect::<Result<Vec<_>>>()?;
        ql_require!(
            times[0] > 0.0 && times.is_sorted_by(|a, b| a < b),
            "maturities must be after the reference date"
        );
        // the interpolation needs increasing abscissas
        let increasing = |points: &Array| points.iter().rev().copied().collect::<Vec<_>>();
        let points = self
            .maturity_dates
            .iter()
            .map(|&date| Ok(increasing(&self.collocation_points_y(date)?)))
            .collect::<Result<Vec<_>>>()?;
        Ok(NormalClvMapping {
            ou_process: self.ou_process,
            sigma: self.sigma,
            polynomial: LagrangeInterpolation::new(increasing(&self.x), points[0].clone())?,
            times,
            points,
        })
    }
}

/// Mean and standard deviation of `process` at `t`.
fn moments(process: &OrnsteinUhlenbeckProcess, t: Time) -> (Real, Real) {
    let x0 = process.x0();
    (
        process.expectation(0.0, x0, t),
        process.std_deviation(0.0, x0, t),
    )
}

/// The mapping function of a [`NormalClvModel`]
/// (`QuantLib::NormalCLVModel::MappingFunction`).
///
/// Deviation: C++ interpolates on decreasing abscissas, which its Lagrange
/// interpolation does not support: it gives NaN at a collocation point.
#[derive(Debug, Clone)]
pub struct NormalClvMapping {
    ou_process: OrnsteinUhlenbeckProcess,
    sigma: Real,
    /// Lagrange polynomials on the collocation points.
    polynomial: LagrangeInterpolation,
    times: Vec<Time>,
    /// The asset's collocation points at each time, increasing.
    points: Vec<Vec<Real>>,
}

impl NormalClvMapping {
    /// The asset's value `g(t, x)` for the value `x` of the process at `t`.
    ///
    /// The collocation points are extrapolated linearly before the first
    /// and after the last maturity.
    ///
    /// # Errors
    /// Returns an error if `t` is not positive.
    pub fn value(&self, t: Time, x: Real) -> Result<Real> {
        ql_require!(t > 0.0, "time ({t}) must be positive");
        let i = self
            .times
            .partition_point(|&maturity| maturity <= t)
            .clamp(1, self.times.len() - 1);
        let weight = (t - self.times[i - 1]) / (self.times[i] - self.times[i - 1]);
        let y: Array = self.points[i - 1]
            .iter()
            .zip(self.points[i].iter())
            .map(|(y0, y1)| y0 + weight * (y1 - y0))
            .collect();
        let (mean, deviation) = moments(&self.ou_process, t);
        self.polynomial
            .value_with_y(&y, self.sigma * (x - mean) / deviation)
    }
}
