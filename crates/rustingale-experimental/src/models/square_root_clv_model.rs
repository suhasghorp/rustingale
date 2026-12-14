//! Collocating local volatility model with a square-root kernel
//! (`ql/experimental/models/squarerootclvmodel.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{Probability, Real, Result, Size, Time, close_enough, ql_require};
use rustingale_math::Array;
use rustingale_math::distributions::{
    InverseNonCentralCumulativeChiSquareDistribution, NonCentralCumulativeChiSquareDistribution,
};
use rustingale_math::integrals::{GaussNonCentralChiSquaredPolynomial, GaussianQuadrature};
use rustingale_math::interpolations::LagrangeInterpolation;
use rustingale_methods::StochasticProcess1D;
use rustingale_models::processes::{GeneralizedBlackScholesProcess, SquareRootProcess};
use rustingale_models::rnd::{GbsmRndCalculator, RiskNeutralDensityCalculator};
use rustingale_time::Date;

/// Grzelak's collocating local volatility model on a square-root process
/// (`QuantLib::SquareRootCLVModel`).
///
/// The asset is `S(t) = g(t, X(t))`, where `X(t)` is the square-root process
/// `v(t)` scaled to a non-central chi-squared variable,
/// `4 a v(t) / (sigma² (1 - exp(-a t)))`, and `g` makes the distribution of
/// `S(t)` the one the smile of a Black-Scholes process implies. At each
/// maturity `g` is a polynomial through the quantiles of both at the
/// chi-squared density's Gaussian quadrature points.
///
/// The model is immutable: [`Self::mapping`] builds `g` (C++'s `g()`).
#[derive(Debug, Clone)]
pub struct SquareRootClvModel {
    bs_process: Arc<GeneralizedBlackScholesProcess>,
    sqrt_process: SquareRootProcess,
    maturity_dates: Vec<Date>,
    lagrange_order: Size,
    rnd: GbsmRndCalculator,
    p_min: Option<Probability>,
    p_max: Option<Probability>,
}

impl SquareRootClvModel {
    /// Model of `bs_process`'s smile on `sqrt_process`, with
    /// `lagrange_order` collocation points at each of the `maturity_dates`,
    /// which need not be sorted.
    ///
    /// # Errors
    /// Returns an error if `lagrange_order` is less than 2.
    pub fn new(
        bs_process: Arc<GeneralizedBlackScholesProcess>,
        sqrt_process: SquareRootProcess,
        mut maturity_dates: Vec<Date>,
        lagrange_order: Size,
    ) -> Result<Self> {
        ql_require!(
            lagrange_order >= 2,
            "at least two collocation points required"
        );
        maturity_dates.sort_unstable();
        maturity_dates.dedup();
        Ok(Self {
            rnd: GbsmRndCalculator::new(Arc::clone(&bs_process)),
            bs_process,
            sqrt_process,
            maturity_dates,
            lagrange_order,
            p_min: None,
            p_max: None,
        })
    }

    /// Keeps the collocation points within the `p_min` and `p_max`
    /// quantiles of the process.
    ///
    /// # Errors
    /// Returns an error unless `0 < p_min < p_max < 1`.
    pub fn with_probability_bounds(
        mut self,
        p_min: Probability,
        p_max: Probability,
    ) -> Result<Self> {
        ql_require!(
            0.0 < p_min && p_min < p_max && p_max < 1.0,
            "probability bounds ({p_min}, {p_max}) must satisfy 0 < p_min < p_max < 1"
        );
        self.p_min = Some(p_min);
        self.p_max = Some(p_max);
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

    /// Degrees of freedom and non-centrality of the scaled process at
    /// `date`.
    fn chi_squared_parameters(&self, date: Date) -> Result<(Real, Real)> {
        let t = self.bs_process.time(date)?;
        ql_require!(
            t > 0.0,
            "maturity ({date}) must be after the reference date"
        );
        let kappa = self.sqrt_process.a();
        let theta = self.sqrt_process.b();
        let variance = self.sqrt_process.sigma() * self.sqrt_process.sigma();
        let decay = (-kappa * t).exp();
        Ok((
            4.0 * theta * kappa / variance,
            4.0 * kappa * decay / (variance * (1.0 - decay)) * self.sqrt_process.x0(),
        ))
    }

    /// Collocation points of the scaled process at `date`, in increasing
    /// order.
    ///
    /// Deviation: with [`Self::with_probability_bounds`] the points are
    /// mapped linearly onto the range allowed. C++'s map is off by
    /// `(a - 1)` times the first point, `a` being its slope, so its points
    /// start below the lower bound.
    ///
    /// # Errors
    /// Returns an error if the date is not after the reference date or the
    /// points cannot be found.
    pub fn collocation_points_x(&self, date: Date) -> Result<Array> {
        let (df, ncp) = self.chi_squared_parameters(date)?;
        let polynomial = GaussNonCentralChiSquaredPolynomial::new(df, ncp);
        let mut x = GaussianQuadrature::new(self.lagrange_order, &polynomial)?
            .x()
            .as_slice()
            .to_vec();
        x.sort_by(Real::total_cmp);
        let (first, last) = (x[0], x[x.len() - 1]);

        let inverse = InverseNonCentralCumulativeChiSquareDistribution::new(df, ncp, 200, 1.0e-12)?;
        let quantile = |p: Option<Probability>| p.map(|p| inverse.try_value(p)).transpose();
        let x_min = quantile(self.p_min)?.map_or(first, |q| first.max(q));
        let x_max = quantile(self.p_max)?.map_or(last, |q| last.min(q));
        ql_require!(
            x_min < x_max,
            "no collocation points within the probability bounds"
        );
        let slope = (x_max - x_min) / (last - first);
        Ok(x.iter().map(|x| x_min + slope * (x - first)).collect())
    }

    /// Collocation points of the asset at `date`.
    ///
    /// # Errors
    /// As [`Self::collocation_points_x`], or if a quantile cannot be found.
    pub fn collocation_points_y(&self, date: Date) -> Result<Array> {
        let (df, ncp) = self.chi_squared_parameters(date)?;
        let distribution = NonCentralCumulativeChiSquareDistribution::new(df, ncp)?;
        self.collocation_points_x(date)?
            .iter()
            .map(|&x| self.inv_cdf(date, distribution.try_value(x)?))
            .collect::<Result<Vec<_>>>()
            .map(Array::from)
    }

    /// The function `g` with `S(t) = g(t, X(t))`.
    ///
    /// # Errors
    /// Returns an error if there are no maturities or the collocation
    /// points cannot be found.
    pub fn mapping(&self) -> Result<SquareRootClvMapping> {
        ql_require!(!self.maturity_dates.is_empty(), "no maturities given");
        let polynomials = self
            .maturity_dates
            .iter()
            .map(|&date| {
                let mut polynomial = LagrangeInterpolation::new(
                    self.collocation_points_x(date)?.as_slice().to_vec(),
                    self.collocation_points_y(date)?.as_slice().to_vec(),
                )?;
                polynomial.enable_extrapolation();
                Ok((self.bs_process.time(date)?, polynomial))
            })
            .collect::<Result<Vec<_>>>()?;
        Ok(SquareRootClvMapping { polynomials })
    }
}

/// The mapping function of a [`SquareRootClvModel`]
/// (`QuantLib::SquareRootCLVModel::MappingFunction`).
#[derive(Debug, Clone)]
pub struct SquareRootClvMapping {
    /// The maturities, increasing, each with its polynomial.
    polynomials: Vec<(Time, LagrangeInterpolation)>,
}

impl SquareRootClvMapping {
    /// The asset's value `g(t, x)` for the value `x` of the scaled process
    /// at `t`, linear in time between the maturities.
    ///
    /// # Errors
    /// Returns an error if `t` is before the first or after the last
    /// maturity (undefined behaviour in C++ after the last).
    pub fn value(&self, t: Time, x: Real) -> Result<Real> {
        let after = self
            .polynomials
            .partition_point(|&(maturity, _)| maturity < t && !close_enough(maturity, t));
        ql_require!(
            after < self.polynomials.len(),
            "extrapolation to large t ({t}) is not allowed"
        );
        let (t1, g1) = &self.polynomials[after];
        let y1 = g1.value(x)?;
        if close_enough(*t1, t) {
            return Ok(y1);
        }
        ql_require!(after > 0, "extrapolation to small t ({t}) is not allowed");
        let (t0, g0) = &self.polynomials[after - 1];
        let y0 = g0.value(x)?;
        Ok(y0 + (y1 - y0) / (t1 - t0) * (t - t0))
    }
}
