//! Base correlations (`ql/experimental/credit/{correlationstructure,
//! basecorrelationstructure}.{hpp,cpp}` and `basecorrelationlossmodel.hpp`).

use std::fmt::Debug;
use std::sync::Arc;

use rustingale_core::{Real, Result, ql_require};
use rustingale_math::interpolations::{Interpolation2D, Interpolator2D};
use rustingale_math::matrix::Matrix;
use rustingale_time::{Date, DayCounter};

use super::basket::{Basket, TrancheLossModel};

/// Correlations implied by equity tranches, by maturity and by detachment
/// point (`QuantLib::BaseCorrelationTermStructure`).
#[derive(Debug, Clone)]
pub struct BaseCorrelationSurface {
    reference_date: Date,
    day_counter: DayCounter,
    maturities: Vec<Date>,
    loss_levels: Vec<Real>,
    interpolation: Interpolation2D,
}

impl BaseCorrelationSurface {
    /// Surface with `correlations[i][j]` for the loss level `i`, a fraction
    /// of the portfolio, and the maturity `j`.
    ///
    /// [`Bilinear`](rustingale_math::interpolations::Bilinear) is the usual
    /// `interpolator`; splines might leave the range of correlations.
    ///
    /// The documentation of C++ has the correlations the other way round, but not its
    /// code.
    ///
    /// # Errors
    /// Returns an error if the maturities are not after `reference_date` and
    /// increasing, the loss levels are not in `(0, 1]` and increasing, there are fewer than
    /// two of either, or the correlations are not in `[0, 1]` or not one for
    /// each.
    pub fn new(
        reference_date: Date,
        maturities: Vec<Date>,
        loss_levels: Vec<Real>,
        correlations: &[Vec<Real>],
        day_counter: DayCounter,
        interpolator: &dyn Interpolator2D,
    ) -> Result<Self> {
        ql_require!(
            maturities.len() > 1 && loss_levels.len() > 1,
            "at least two maturities and two loss levels are needed"
        );
        ql_require!(
            reference_date < maturities[0] && maturities.windows(2).all(|pair| pair[0] < pair[1]),
            "maturities must be after the reference date and increasing"
        );
        ql_require!(
            loss_levels[0] > 0.0
                && loss_levels[loss_levels.len() - 1] <= 1.0
                && loss_levels.windows(2).all(|pair| pair[0] < pair[1]),
            "loss levels must be in (0, 1] and increasing"
        );
        ql_require!(
            correlations.len() == loss_levels.len()
                && correlations.iter().all(|row| row.len() == maturities.len()),
            "there must be a row of correlations for each loss level, with one for each maturity"
        );
        ql_require!(
            correlations
                .iter()
                .flatten()
                .all(|c| (0.0..=1.0).contains(c)),
            "correlations must be in [0, 1]"
        );
        let times: Vec<_> = maturities
            .iter()
            .map(|&date| day_counter.year_fraction(reference_date, date))
            .collect();
        let rows: Vec<_> = correlations.iter().map(Vec::as_slice).collect();
        let matrix = Matrix::from_rows(&rows)?;
        let interpolation = interpolator.interpolate(times, loss_levels.clone(), matrix)?;
        Ok(Self {
            reference_date,
            day_counter,
            maturities,
            loss_levels,
            interpolation,
        })
    }

    /// The date times are measured from.
    pub const fn reference_date(&self) -> Date {
        self.reference_date
    }

    /// The maturities.
    pub fn maturities(&self) -> &[Date] {
        &self.maturities
    }

    /// The detachment points.
    pub fn loss_levels(&self) -> &[Real] {
        &self.loss_levels
    }

    /// The correlation for the equity tranche that detaches at `loss_level`
    /// and matures on `date`, extrapolated if needed.
    ///
    /// # Errors
    /// Returns an error if it cannot be interpolated.
    pub fn correlation(&self, date: Date, loss_level: Real) -> Result<Real> {
        let time = self.day_counter.year_fraction(self.reference_date, date);
        self.interpolation
            .value_with_extrapolation(time, loss_level, true)
    }
}

/// What makes the model of an equity tranche from its correlation.
type ModelBuilder = dyn Fn(Real) -> Result<Arc<dyn TrancheLossModel>> + Send + Sync;

/// Losses of a tranche as the difference of those of the equity tranches up
/// to its detachment and attachment points, each with its own correlation
/// (`QuantLib::BaseCorrelationLossModel`).
///
/// See D. O'Kane, "Modelling single-name and multi-name credit derivatives",
/// Wiley (2008), chapters 19 to 21.
#[derive(Clone)]
pub struct BaseCorrelationLossModel {
    surface: Arc<BaseCorrelationSurface>,
    builder: Arc<ModelBuilder>,
}

impl Debug for BaseCorrelationLossModel {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BaseCorrelationLossModel")
            .field("surface", &self.surface)
            .finish_non_exhaustive()
    }
}

impl BaseCorrelationLossModel {
    /// Model with the correlations of `surface`, where `builder` makes the
    /// model of the losses with a given correlation.
    ///
    /// C++ is specialised for four base models; any will do here, such as
    /// [`GaussianLhpLossModel`](super::GaussianLhpLossModel).
    pub fn new(
        surface: Arc<BaseCorrelationSurface>,
        builder: impl Fn(Real) -> Result<Arc<dyn TrancheLossModel>> + Send + Sync + 'static,
    ) -> Self {
        Self {
            surface,
            builder: Arc::new(builder),
        }
    }

    /// The expected loss of the equity tranche up to `amount`.
    fn equity_loss(&self, basket: &Basket, date: Date, amount: Real) -> Result<Real> {
        let fraction = (amount / basket.notional()).min(1.0);
        if fraction <= 0.0 {
            return Ok(0.0);
        }
        let model = (self.builder)(self.surface.correlation(date, fraction)?)?;
        model.expected_tranche_loss(&basket.clone().with_tranche(0.0, fraction)?, date)
    }
}

impl TrancheLossModel for BaseCorrelationLossModel {
    fn expected_tranche_loss(&self, basket: &Basket, date: Date) -> Result<Real> {
        Ok(self.equity_loss(basket, date, basket.detachment_amount())?
            - self.equity_loss(basket, date, basket.attachment_amount())?)
    }
}
