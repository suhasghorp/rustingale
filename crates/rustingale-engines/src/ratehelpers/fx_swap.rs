//! FX-swap rate helper (`QuantLib::FxSwapRateHelper`).

use std::sync::Arc;

use rustingale_core::{Natural, Quote, Real, Result};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::calendars::{JointCalendar, JointCalendarRule};
use rustingale_time::{BusinessDayConvention, Calendar, Date, Period, TimeUnit};

/// How an FX swap is dated from the trade date.
#[derive(Debug, Clone)]
pub struct FxSwapTenor {
    /// Tenor from the spot date.
    pub tenor: Period,
    /// Days from the trade date to the spot date.
    pub fixing_days: Natural,
    /// Usually the joint calendar of the two currencies.
    pub calendar: Calendar,
    /// Convention adjusting the end date.
    pub convention: BusinessDayConvention,
    /// End-of-month rolling.
    pub end_of_month: bool,
    /// For a cross that doesn't include the currency of the business centre
    /// (usually the US dollar), that centre's calendar: the spot date is
    /// moved to a business day there, and the end date is too.
    pub trading_calendar: Option<Calendar>,
}

/// Helper for bootstrapping the curve of one currency over forward points,
/// given the collateral curve in the other.
///
/// The forward is the spot plus the points. An overnight swap has zero
/// fixing days and a tenor of one day, and a tomorrow-next one has one
/// fixing day. C++ warns against giving those a trading calendar: around a
/// holiday there the trade may last longer, or not exist.
#[derive(Clone)]
pub struct FxSwapRateHelper {
    forward_points: Arc<dyn Quote>,
    spot: Arc<dyn Quote>,
    earliest_date: Date,
    latest_date: Date,
    base_is_collateral: bool,
    collateral_curve: Arc<dyn YieldTermStructure>,
}

impl std::fmt::Debug for FxSwapRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FxSwapRateHelper")
            .field("earliest_date", &self.earliest_date)
            .field("latest_date", &self.latest_date)
            .field("base_is_collateral", &self.base_is_collateral)
            .finish_non_exhaustive()
    }
}

impl FxSwapRateHelper {
    /// Helper quoting `forward_points` over `spot` for a swap traded on
    /// `evaluation_date`, or on the next business day if it is a holiday.
    /// `base_is_collateral` says whether `collateral_curve` is in the base
    /// currency of the pair.
    ///
    /// # Errors
    /// Returns an error if the dates cannot be computed.
    pub fn new(
        forward_points: Arc<dyn Quote>,
        spot: Arc<dyn Quote>,
        swap: &FxSwapTenor,
        base_is_collateral: bool,
        collateral_curve: Arc<dyn YieldTermStructure>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let calendar = &swap.calendar;
        let following = BusinessDayConvention::Following;
        let spot_date = calendar.advance(
            calendar.adjust(evaluation_date, following),
            swap.fixing_days.try_into().unwrap_or(i32::MAX),
            TimeUnit::Days,
            following,
            false,
        )?;
        let end = |calendar: &Calendar, start| {
            calendar.advance_period(start, swap.tenor, swap.convention, swap.end_of_month)
        };
        let (start_date, end_date) = if let Some(trading_calendar) = &swap.trading_calendar {
            let joint: Calendar = JointCalendar::new(
                vec![trading_calendar.clone(), calendar.clone()],
                JointCalendarRule::JoinHolidays,
            )
            .into();
            let start = joint.adjust(spot_date, following);
            (start, end(&joint, start)?)
        } else {
            (spot_date, end(calendar, spot_date)?)
        };
        Ok(Self::from_dates(
            forward_points,
            spot,
            start_date,
            end_date,
            base_is_collateral,
            collateral_curve,
        ))
    }

    /// As [`Self::new`], for a swap from `start_date` to `end_date`.
    pub fn from_dates(
        forward_points: Arc<dyn Quote>,
        spot: Arc<dyn Quote>,
        start_date: Date,
        end_date: Date,
        base_is_collateral: bool,
        collateral_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            forward_points,
            spot,
            earliest_date: start_date,
            latest_date: end_date,
            base_is_collateral,
            collateral_curve,
        }
    }

    /// The spot quote.
    ///
    /// # Errors
    /// Returns an error if the quote is invalid.
    pub fn spot(&self) -> Result<Real> {
        self.spot.value()
    }

    /// Whether the collateral curve is in the base currency of the pair.
    pub const fn is_fx_base_currency_collateral_currency(&self) -> bool {
        self.base_is_collateral
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for FxSwapRateHelper {
    fn quote(&self) -> Result<Real> {
        self.forward_points.value()
    }

    /// The forward points from interest-rate parity between `ts` and the
    /// collateral curve.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let growth = |curve: &dyn YieldTermStructure| -> Result<Real> {
            Ok(curve.discount(self.earliest_date, false)?
                / curve.discount(self.latest_date, false)?)
        };
        let collateral = growth(&*self.collateral_curve)?;
        let other = growth(ts)?;
        let forward_ratio = if self.base_is_collateral {
            other / collateral
        } else {
            collateral / other
        };
        Ok((forward_ratio - 1.0) * self.spot()?)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.latest_date
    }
}
