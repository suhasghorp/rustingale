//! Historical local, constant, and Garman–Klass volatility estimators matching
//! `ql/models/volatility/{constantestimator,simplelocalestimator,garmanklass}.{hpp,cpp}`.

use crate::volatility::{LocalVolatilityEstimator, VolatilityCompositor};
use rustingale_core::{IntervalPrice, QlError, Real, Result, Size, Volatility, ql_require};
use rustingale_time::TimeSeries;

/// Simple close-to-close local volatility estimator (`QuantLib::SimpleLocalEstimator`).
///
/// Computes $|\ln(S_i / S_{i-1})| / \sqrt{\Delta t}$ where $\Delta t$ is `year_fraction`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct SimpleLocalEstimator {
    year_fraction: Real,
}

impl SimpleLocalEstimator {
    /// Creates a `SimpleLocalEstimator` with observation interval `year_fraction` (in years).
    pub fn new(year_fraction: Real) -> Result<Self> {
        ql_require!(
            year_fraction > 0.0,
            "year fraction ({year_fraction}) must be positive"
        );
        Ok(Self { year_fraction })
    }

    /// Returns the observation interval in years.
    #[must_use]
    pub const fn year_fraction(&self) -> Real {
        self.year_fraction
    }
}

impl LocalVolatilityEstimator<Real> for SimpleLocalEstimator {
    fn calculate(&self, quote_series: &TimeSeries<Real>) -> Result<TimeSeries<Volatility>> {
        let mut retval = TimeSeries::new();
        let inv_sqrt_dt = 1.0 / self.year_fraction.sqrt();
        let mut iter = quote_series.iter();
        let Some((_, mut prev_val)) = iter.next() else {
            return Ok(retval);
        };
        for (&date, val) in iter {
            ql_require!(
                *val > 0.0 && *prev_val > 0.0,
                "quote values must be positive for log-return volatility estimation"
            );
            let vol = (val / prev_val).ln().abs() * inv_sqrt_dt;
            retval.insert(date, vol);
            prev_val = val;
        }
        Ok(retval)
    }
}

/// Rolling-window constant volatility estimator (`QuantLib::ConstantEstimator`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ConstantEstimator {
    size: Size,
}

impl ConstantEstimator {
    /// Creates a `ConstantEstimator` using a rolling window of `size` observations.
    pub fn new(size: Size) -> Result<Self> {
        ql_require!(size > 0, "window size must be positive");
        Ok(Self { size })
    }

    /// Returns the rolling window size.
    #[must_use]
    pub const fn size(&self) -> Size {
        self.size
    }
}

impl VolatilityCompositor for ConstantEstimator {
    fn calculate(
        &self,
        volatility_series: &TimeSeries<Volatility>,
    ) -> Result<TimeSeries<Volatility>> {
        let mut retval = TimeSeries::new();
        if volatility_series.len() <= self.size {
            return Ok(retval);
        }
        let dates = volatility_series.dates();
        let u = volatility_series.values();
        let n = self.size as Real;
        for i in self.size..u.len() {
            let mut sum_u = 0.0;
            let mut sum_u2 = 0.0;
            for &val in &u[(i - self.size)..i] {
                sum_u += val;
                sum_u2 += val * val;
            }
            let s = (sum_u2 / n - sum_u * sum_u / n / (n + 1.0)).max(0.0).sqrt();
            retval.insert(dates[i], s);
        }
        Ok(retval)
    }

    fn calibrate(&mut self, _volatility_series: &TimeSeries<Volatility>) -> Result<()> {
        Ok(())
    }
}

/// Pointwise variance kernel for OHLC Garman–Klass volatility estimators
/// (`QuantLib::GarmanKlassAbstract`).
pub trait GarmanKlassPoint: Send + Sync {
    /// Returns the observation period in years.
    fn year_fraction(&self) -> Real;

    /// Computes the single-period variance estimate from `p`.
    fn calculate_point(&self, p: &IntervalPrice) -> Result<Real>;
}

fn require_price(opt: Option<Real>, field: &str) -> Result<Real> {
    let val = opt.ok_or_else(|| QlError::MissingData(format!("missing {field} price")))?;
    ql_require!(val > 0.0, "{field} price ({val}) must be positive");
    Ok(val)
}

fn calculate_garman_klass<T: GarmanKlassPoint + ?Sized>(
    estimator: &T,
    quote_series: &TimeSeries<IntervalPrice>,
) -> Result<TimeSeries<Volatility>> {
    let yf = estimator.year_fraction();
    ql_require!(yf > 0.0, "year fraction ({yf}) must be positive");
    let mut retval = TimeSeries::new();
    for (&date, p) in quote_series {
        let v = (estimator.calculate_point(p)?.abs() / yf).sqrt();
        retval.insert(date, v);
    }
    Ok(retval)
}

/// Close-to-open simple variance Garman–Klass estimator (`QuantLib::GarmanKlassSimpleSigma`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSimpleSigma {
    year_fraction: Real,
}

impl GarmanKlassSimpleSigma {
    /// Creates a `GarmanKlassSimpleSigma` estimator with period `year_fraction`.
    pub fn new(year_fraction: Real) -> Result<Self> {
        ql_require!(
            year_fraction > 0.0,
            "year fraction ({year_fraction}) must be positive"
        );
        Ok(Self { year_fraction })
    }
}

impl GarmanKlassPoint for GarmanKlassSimpleSigma {
    #[inline]
    fn year_fraction(&self) -> Real {
        self.year_fraction
    }

    fn calculate_point(&self, p: &IntervalPrice) -> Result<Real> {
        let open = require_price(p.open(), "open")?;
        let close = require_price(p.close(), "close")?;
        let c = (close / open).ln();
        Ok(c * c)
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSimpleSigma {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        calculate_garman_klass(self, quote_series)
    }
}

/// Parkinson high–low range volatility estimator (`QuantLib::ParkinsonSigma`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct ParkinsonSigma {
    year_fraction: Real,
}

impl ParkinsonSigma {
    /// Creates a `ParkinsonSigma` estimator with period `year_fraction`.
    pub fn new(year_fraction: Real) -> Result<Self> {
        ql_require!(
            year_fraction > 0.0,
            "year fraction ({year_fraction}) must be positive"
        );
        Ok(Self { year_fraction })
    }
}

impl GarmanKlassPoint for ParkinsonSigma {
    #[inline]
    fn year_fraction(&self) -> Real {
        self.year_fraction
    }

    fn calculate_point(&self, p: &IntervalPrice) -> Result<Real> {
        let open = require_price(p.open(), "open")?;
        let high = require_price(p.high(), "high")?;
        let low = require_price(p.low(), "low")?;
        let u = (high / open).ln();
        let d = (low / open).ln();
        Ok((u - d) * (u - d) / 4.0 / 2.0_f64.ln())
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for ParkinsonSigma {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        calculate_garman_klass(self, quote_series)
    }
}

/// Garman–Klass OHLC volatility estimator $\sigma_4$ (`QuantLib::GarmanKlassSigma4`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSigma4 {
    year_fraction: Real,
}

impl GarmanKlassSigma4 {
    /// Creates a `GarmanKlassSigma4` estimator with period `year_fraction`.
    pub fn new(year_fraction: Real) -> Result<Self> {
        ql_require!(
            year_fraction > 0.0,
            "year fraction ({year_fraction}) must be positive"
        );
        Ok(Self { year_fraction })
    }
}

impl GarmanKlassPoint for GarmanKlassSigma4 {
    #[inline]
    fn year_fraction(&self) -> Real {
        self.year_fraction
    }

    fn calculate_point(&self, p: &IntervalPrice) -> Result<Real> {
        let open = require_price(p.open(), "open")?;
        let high = require_price(p.high(), "high")?;
        let low = require_price(p.low(), "low")?;
        let close = require_price(p.close(), "close")?;
        let u = (high / open).ln();
        let d = (low / open).ln();
        let c = (close / open).ln();
        Ok(0.511 * (u - d) * (u - d) - 0.019 * (c * (u + d) - 2.0 * u * d) - 0.383 * c * c)
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSigma4 {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        calculate_garman_klass(self, quote_series)
    }
}

/// Garman–Klass OHLC volatility estimator $\sigma_5$ (`QuantLib::GarmanKlassSigma5`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSigma5 {
    year_fraction: Real,
}

impl GarmanKlassSigma5 {
    /// Creates a `GarmanKlassSigma5` estimator with period `year_fraction`.
    pub fn new(year_fraction: Real) -> Result<Self> {
        ql_require!(
            year_fraction > 0.0,
            "year fraction ({year_fraction}) must be positive"
        );
        Ok(Self { year_fraction })
    }
}

impl GarmanKlassPoint for GarmanKlassSigma5 {
    #[inline]
    fn year_fraction(&self) -> Real {
        self.year_fraction
    }

    fn calculate_point(&self, p: &IntervalPrice) -> Result<Real> {
        let open = require_price(p.open(), "open")?;
        let high = require_price(p.high(), "high")?;
        let low = require_price(p.low(), "low")?;
        let close = require_price(p.close(), "close")?;
        let u = (high / open).ln();
        let d = (low / open).ln();
        let c = (close / open).ln();
        Ok(0.5 * (u - d) * (u - d) - (2.0 * 2.0_f64.ln() - 1.0) * c * c)
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSigma5 {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        calculate_garman_klass(self, quote_series)
    }
}

/// Wrapper combining overnight close-to-open jumps with an intraday [`GarmanKlassPoint`]
/// estimator (`QuantLib::GarmanKlassOpenClose`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassOpenClose<T> {
    inner: T,
    f: Real,
    a: Real,
}

impl<T: GarmanKlassPoint> GarmanKlassOpenClose<T> {
    /// Creates a `GarmanKlassOpenClose` combining `inner` with overnight fraction `f` and weight `a`.
    pub fn new(inner: T, market_open_fraction: Real, a: Real) -> Result<Self> {
        ql_require!(
            market_open_fraction > 0.0 && market_open_fraction < 1.0,
            "market_open_fraction ({market_open_fraction}) must lie in (0, 1)"
        );
        Ok(Self {
            inner,
            f: market_open_fraction,
            a,
        })
    }

    /// Returns the underlying intraday estimator.
    #[must_use]
    pub const fn inner(&self) -> &T {
        &self.inner
    }

    /// Returns the market-open fraction $f$.
    #[must_use]
    pub const fn market_open_fraction(&self) -> Real {
        self.f
    }

    /// Returns the overnight-jump weight $a$.
    #[must_use]
    pub const fn a(&self) -> Real {
        self.a
    }
}

impl<T: GarmanKlassPoint> LocalVolatilityEstimator<IntervalPrice> for GarmanKlassOpenClose<T> {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        let mut retval = TimeSeries::new();
        let mut iter = quote_series.iter();
        let Some((_, mut prev)) = iter.next() else {
            return Ok(retval);
        };
        let yf = self.inner.year_fraction();
        for (&date, cur) in iter {
            let c0 = require_price(prev.close(), "previous close")?.ln();
            let o1 = require_price(cur.open(), "open")?.ln();
            let sigma2 = self.a * (o1 - c0) * (o1 - c0) / self.f
                + (1.0 - self.a) * self.inner.calculate_point(cur)? / (1.0 - self.f);
            retval.insert(date, (sigma2 / yf).sqrt());
            prev = cur;
        }
        Ok(retval)
    }
}

/// Garman–Klass $\sigma_1$ estimator combining close-to-open jumps with [`GarmanKlassSimpleSigma`]
/// (`QuantLib::GarmanKlassSigma1`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSigma1(GarmanKlassOpenClose<GarmanKlassSimpleSigma>);

impl GarmanKlassSigma1 {
    /// Creates a `GarmanKlassSigma1` estimator with period `year_fraction` and overnight fraction `f`.
    pub fn new(year_fraction: Real, market_open_fraction: Real) -> Result<Self> {
        let inner = GarmanKlassSimpleSigma::new(year_fraction)?;
        Ok(Self(GarmanKlassOpenClose::new(
            inner,
            market_open_fraction,
            0.5,
        )?))
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSigma1 {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        self.0.calculate(quote_series)
    }
}

/// Garman–Klass $\sigma_3$ estimator combining close-to-open jumps with [`ParkinsonSigma`]
/// (`QuantLib::GarmanKlassSigma3`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSigma3(GarmanKlassOpenClose<ParkinsonSigma>);

impl GarmanKlassSigma3 {
    /// Creates a `GarmanKlassSigma3` estimator with period `year_fraction` and overnight fraction `f`.
    pub fn new(year_fraction: Real, market_open_fraction: Real) -> Result<Self> {
        let inner = ParkinsonSigma::new(year_fraction)?;
        Ok(Self(GarmanKlassOpenClose::new(
            inner,
            market_open_fraction,
            0.17,
        )?))
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSigma3 {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        self.0.calculate(quote_series)
    }
}

/// Garman–Klass $\sigma_6$ estimator combining close-to-open jumps with [`GarmanKlassSigma4`]
/// (`QuantLib::GarmanKlassSigma6`).
#[derive(Debug, Clone, PartialEq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct GarmanKlassSigma6(GarmanKlassOpenClose<GarmanKlassSigma4>);

impl GarmanKlassSigma6 {
    /// Creates a `GarmanKlassSigma6` estimator with period `year_fraction` and overnight fraction `f`.
    pub fn new(year_fraction: Real, market_open_fraction: Real) -> Result<Self> {
        let inner = GarmanKlassSigma4::new(year_fraction)?;
        Ok(Self(GarmanKlassOpenClose::new(
            inner,
            market_open_fraction,
            0.012,
        )?))
    }
}

impl LocalVolatilityEstimator<IntervalPrice> for GarmanKlassSigma6 {
    fn calculate(
        &self,
        quote_series: &TimeSeries<IntervalPrice>,
    ) -> Result<TimeSeries<Volatility>> {
        self.0.calculate(quote_series)
    }
}
