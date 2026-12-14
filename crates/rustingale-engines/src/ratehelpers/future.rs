//! Overnight-index future rate helper
//! (`QuantLib::OvernightIndexFutureRateHelper`, `QuantLib::SofrFutureRateHelper`).

use std::sync::Arc;

use rustingale_core::{QlError, Quote, Real, Result, ql_require};
use rustingale_indexes::OvernightIndex;
use rustingale_instruments::OvernightIndexFuture;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{Date, Frequency, Month, Year};

use super::curve_snapshot;

/// Helper for bootstrapping over the price of an overnight-index future.
#[derive(Clone)]
pub struct OvernightIndexFutureRateHelper {
    price: Arc<dyn Quote>,
    future: OvernightIndexFuture,
    evaluation_date: Date,
    pillar_date: Date,
}

impl std::fmt::Debug for OvernightIndexFutureRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OvernightIndexFutureRateHelper")
            .field("future", &self.future)
            .field("pillar_date", &self.pillar_date)
            .finish_non_exhaustive()
    }
}

impl OvernightIndexFutureRateHelper {
    /// Helper quoting `price` for `future`, traded on `evaluation_date`,
    /// with its pillar at the future's maturity or, under
    /// [`PillarChoice::CustomDate`], at `custom_pillar_date`.
    ///
    /// # Errors
    /// Returns an error if the custom pillar date is missing or outside the
    /// reference period.
    pub fn new(
        price: Arc<dyn Quote>,
        future: OvernightIndexFuture,
        pillar: PillarChoice,
        custom_pillar_date: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let (earliest, latest) = (future.value_date(), future.maturity_date());
        let pillar_date = match pillar {
            PillarChoice::MaturityDate | PillarChoice::LastRelevantDate => latest,
            PillarChoice::CustomDate => {
                let date = custom_pillar_date.ok_or_else(|| {
                    QlError::InvalidArgument("custom pillar date must be provided".into())
                })?;
                ql_require!(
                    date >= earliest,
                    "custom pillar date before start of reference period"
                );
                ql_require!(
                    date <= latest,
                    "custom pillar date after end of reference period"
                );
                date
            }
            other => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown pillar choice ({other})"
                )));
            }
        };
        Ok(Self {
            price,
            future,
            evaluation_date,
            pillar_date,
        })
    }

    /// Helper on the SOFR future of `month` and `year` (`Monthly` or
    /// `Quarterly`), quoting `price`; see [`OvernightIndexFuture::sofr`].
    /// C++ builds its own `Sofr`; `sofr` brings the fixings here.
    ///
    /// # Errors
    /// Returns an error for other frequencies or a bad custom pillar.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn sofr(
        price: Arc<dyn Quote>,
        month: Month,
        year: Year,
        frequency: Frequency,
        sofr: Arc<OvernightIndex>,
        convexity_adjustment: Option<Arc<dyn Quote>>,
        pillar: PillarChoice,
        custom_pillar_date: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let mut future = OvernightIndexFuture::sofr(sofr, month, year, frequency)?;
        if let Some(adjustment) = convexity_adjustment {
            future = future.with_convexity_adjustment(adjustment);
        }
        Self::new(price, future, pillar, custom_pillar_date, evaluation_date)
    }

    /// The future, on the index as given.
    pub const fn future(&self) -> &OvernightIndexFuture {
        &self.future
    }

    /// The future's convexity adjustment.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn convexity_adjustment(&self) -> Result<Real> {
        self.future.convexity_adjustment()
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for OvernightIndexFutureRateHelper {
    fn quote(&self) -> Result<Real> {
        self.price.value()
    }

    /// The future's price with the index forecasting on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let index = self
            .future
            .overnight_index()
            .clone_with_forwarding(Some(curve_snapshot(ts)?));
        self.future
            .clone()
            .with_overnight_index(Arc::new(index))
            .npv(self.evaluation_date)
    }

    fn earliest_date(&self) -> Date {
        self.future.value_date()
    }

    fn maturity_date(&self) -> Date {
        self.future.maturity_date()
    }

    fn latest_relevant_date(&self) -> Date {
        self.future.maturity_date()
    }

    fn pillar_date(&self) -> Date {
        self.pillar_date
    }

    fn latest_date(&self) -> Date {
        self.future.maturity_date()
    }
}
