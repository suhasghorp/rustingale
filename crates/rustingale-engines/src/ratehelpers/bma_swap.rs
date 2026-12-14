//! BMA-swap rate helper (`QuantLib::BMASwapRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, QlError, Quote, Real, Result};
use rustingale_indexes::{BMAIndex, IborIndex, Index, InterestRateIndex};
use rustingale_instruments::{BMASwap, BMASwapTerms, PricingEngine, SwapType};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, MakeSchedule, Period, TimeUnit,
};

use super::curve_snapshot;
use crate::swap::DiscountingSwapEngine;

/// Helper for bootstrapping a BMA forecasting curve over the fair fraction
/// of Libor paid in a BMA swap.
///
/// The swap is discounted on the Libor index's forwarding curve.
#[derive(Clone)]
pub struct BMASwapRateHelper {
    libor_fraction: Arc<dyn Quote>,
    evaluation_date: Date,
    swap: BMASwap,
    earliest_date: Date,
    latest_date: Date,
}

impl std::fmt::Debug for BMASwapRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BMASwapRateHelper")
            .field("earliest_date", &self.earliest_date)
            .field("latest_date", &self.latest_date)
            .finish_non_exhaustive()
    }
}

impl BMASwapRateHelper {
    /// Helper quoting `libor_fraction` for a `tenor` swap starting
    /// `settlement_days` after `evaluation_date`, whose BMA leg pays every
    /// `bma_period`.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    #[expect(clippy::too_many_arguments, reason = "mirrors the C++ constructor")]
    pub fn new(
        libor_fraction: Arc<dyn Quote>,
        tenor: Period,
        settlement_days: Natural,
        calendar: &Calendar,
        bma_period: Period,
        bma_convention: BusinessDayConvention,
        bma_day_count: DayCounter,
        bma_index: Arc<BMAIndex>,
        ibor_index: Arc<IborIndex>,
        evaluation_date: Date,
    ) -> Result<Self> {
        // settlement days count from the evaluation date even when it is a
        // holiday (QuantLib issue #753)
        let earliest_date = calendar.advance(
            evaluation_date,
            settlement_days.try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let maturity = earliest_date.checked_add_period(tenor)?;
        let bma_schedule = MakeSchedule::new()
            .from(earliest_date)
            .to(maturity)
            .with_tenor(bma_period)
            .with_calendar(bma_index.fixing_calendar())
            .with_convention(bma_convention)
            .backwards()
            .build()?;
        let libor_schedule = MakeSchedule::new()
            .from(earliest_date)
            .to(maturity)
            .with_tenor(ibor_index.tenor())
            .with_calendar(ibor_index.fixing_calendar())
            .with_convention(ibor_index.business_day_convention())
            .end_of_month(ibor_index.end_of_month())
            .backwards()
            .build()?;
        let swap = BMASwap::new(BMASwapTerms {
            swap_type: SwapType::Payer,
            nominal: 100.0,
            libor_schedule,
            libor_fraction: 0.75, // arbitrary
            libor_spread: 0.0,
            libor_day_count: ibor_index.day_counter().clone(),
            libor_index: ibor_index,
            bma_schedule,
            bma_index,
            bma_day_count,
        })?;
        Ok(Self {
            latest_date: Self::latest_fixing_end(&swap, calendar)?,
            libor_fraction,
            evaluation_date,
            swap,
            earliest_date,
        })
    }

    /// The value date of the fixing on the first Wednesday after the swap
    /// ends, where the last BMA rate needed stops accruing.
    fn latest_fixing_end(swap: &BMASwap, calendar: &Calendar) -> Result<Date> {
        const WEDNESDAY: i32 = 4;
        let index = &swap.terms().bma_index;
        let end = calendar.adjust(swap.maturity_date()?, BusinessDayConvention::Following);
        let weekday = end.weekday().number();
        let days = if weekday >= WEDNESDAY {
            WEDNESDAY + 7 - weekday
        } else {
            WEDNESDAY - weekday
        };
        index.value_date(index.fixing_calendar().adjust(
            end.checked_add_days(days)?,
            BusinessDayConvention::Following,
        ))
    }

    /// The helper's swap, paying 75% of Libor, with the BMA index as given.
    pub const fn swap(&self) -> &BMASwap {
        &self.swap
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for BMASwapRateHelper {
    fn quote(&self) -> Result<Real> {
        self.libor_fraction.value()
    }

    /// The fraction of Libor making the swap worth zero when the BMA index
    /// forecasts on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let libor_index = &self.swap.terms().libor_index;
        let discount = libor_index.forwarding_term_structure().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                libor_index.name()
            ))
        })?;
        let engine = DiscountingSwapEngine::new(Arc::clone(discount), self.evaluation_date);
        let swap = self.swap.with_bma_forwarding(curve_snapshot(ts)?)?;
        swap.fair_libor_fraction(&engine.calculate(&swap)?)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.latest_date
    }
}
