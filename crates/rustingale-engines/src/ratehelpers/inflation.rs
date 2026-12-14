//! Inflation swap helpers (`ql/termstructures/inflation/inflationhelpers.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_core::{QlError, Quote, Real, Result, ql_require};
use rustingale_indexes::{
    CpiInterpolationType, InflationIndex, YoYInflationIndex, ZeroInflationIndex,
};
use rustingale_instruments::{
    PricingEngine, SwapType, YearOnYearInflationSwap, YearOnYearInflationSwapTerms,
    ZeroCouponInflationSwap, ZeroCouponInflationSwapTerms,
};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::inflation_period;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_termstructures::{YoYInflationTermStructure, ZeroInflationTermStructure};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, MakeSchedule, Period, TimeUnit,
};

use crate::DiscountingSwapEngine;

/// The dates an inflation swap helper needs (C++'s constructors): the
/// fixing period at maturity less the lag; with linear interpolation also
/// the next period's start, the pillar chosen by `pillar`.
#[derive(Debug, Clone, Copy)]
struct InflationDates {
    earliest: Date,
    latest: Date,
    pillar: Date,
}

/// Is `interpolation` linear (C++'s `detail::CPI::isInterpolated`; `AsIndex`
/// counts as flat).
fn is_interpolated(interpolation: CpiInterpolationType) -> bool {
    interpolation == CpiInterpolationType::Linear
}

#[expect(clippy::too_many_arguments, reason = "C++'s constructor arguments")]
fn inflation_dates(
    index: &dyn InflationIndex,
    observation_lag: Period,
    start_date: Option<Date>,
    maturity: Date,
    interpolation: CpiInterpolationType,
    pillar: PillarChoice,
    custom_pillar_date: Option<Date>,
    frequency: Frequency,
) -> Result<InflationDates> {
    let fixing_period = inflation_period(maturity.checked_sub_period(observation_lag)?, frequency)?;
    let dates = if is_interpolated(interpolation) {
        let earliest = fixing_period.0;
        let latest = fixing_period.1 + 1;
        let pillar = match pillar {
            PillarChoice::MaturityDate => latest,
            PillarChoice::LastRelevantDate => {
                // the weight of the left node at the start (or at maturity)
                let weight_date = start_date.unwrap_or(maturity);
                let weight_period = inflation_period(weight_date, frequency)?;
                let dp = Real::from(weight_period.1 + 1 - weight_period.0);
                let dt = Real::from(weight_date - weight_period.0);
                if dt / dp <= 0.5 {
                    fixing_period.0
                } else {
                    latest
                }
            }
            PillarChoice::CustomDate => {
                let pillar = custom_pillar_date.ok_or_else(|| {
                    QlError::InvalidArgument("custom pillar date not given".into())
                })?;
                ql_require!(
                    pillar >= earliest,
                    "pillar date ({pillar}) must be later than or equal to the instrument's \
                     earliest date ({earliest})"
                );
                ql_require!(
                    pillar <= latest,
                    "pillar date ({pillar}) must be before or equal to the instrument's latest \
                     relevant date ({latest})"
                );
                pillar
            }
            other => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown Pillar::Choice({other})"
                )));
            }
        };
        let shift = Period::from_frequency(index.frequency())?;
        let availability = index.availability_lag();
        ql_require!(
            observation_lag.checked_sub(shift)? >= availability,
            "inconsistency between swap observation lag {observation_lag}, index period {shift} \
             and index availability {availability}: need (obsLag-index period) >= availLag"
        );
        InflationDates {
            earliest,
            latest,
            pillar,
        }
    } else {
        InflationDates {
            earliest: fixing_period.0,
            latest: fixing_period.0,
            pillar: fixing_period.0,
        }
    };
    Ok(dates)
}

/// Bootstraps a zero inflation curve on a zero-coupon inflation swap's
/// fair rate (`QuantLib::ZeroCouponInflationSwapHelper`).
///
/// The swap starts on `start_date`, or on the evaluation date when none is
/// given (C++'s relative-date helper). Its fair rate needs no discounting;
/// it forecasts on [`ZeroInflationTermStructure::snapshot`] of the curve
/// being bootstrapped.
#[derive(Clone)]
pub struct ZeroCouponInflationSwapHelper {
    quote: Arc<dyn Quote>,
    evaluation_date: Date,
    terms: ZeroCouponInflationSwapTerms,
    dates: InflationDates,
    swap: ZeroCouponInflationSwap,
}

impl std::fmt::Debug for ZeroCouponInflationSwapHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ZeroCouponInflationSwapHelper")
            .field("evaluation_date", &self.evaluation_date)
            .field("terms", &self.terms)
            .field("dates", &self.dates)
            .finish_non_exhaustive()
    }
}

impl ZeroCouponInflationSwapHelper {
    /// Helper on a swap quoted `quote`, observing `index` with
    /// `observation_lag`, from `start_date` (or `evaluation_date`) to
    /// `maturity`, paying on `calendar` with `payment_convention`, accruing
    /// on `day_counter`; the pillar is chosen by `pillar` (C++'s default:
    /// [`PillarChoice::LastRelevantDate`]).
    ///
    /// # Errors
    /// Returns an error if the lags are inconsistent, the custom pillar is
    /// outside the instrument's dates, or the swap cannot be built.
    #[expect(clippy::too_many_arguments, reason = "C++'s constructor arguments")]
    pub fn new(
        quote: Arc<dyn Quote>,
        observation_lag: Period,
        start_date: Option<Date>,
        maturity: Date,
        calendar: Calendar,
        payment_convention: BusinessDayConvention,
        day_counter: DayCounter,
        index: Arc<ZeroInflationIndex>,
        interpolation: CpiInterpolationType,
        pillar: PillarChoice,
        custom_pillar_date: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let dates = inflation_dates(
            index.as_ref(),
            observation_lag,
            start_date,
            maturity,
            interpolation,
            pillar,
            custom_pillar_date,
            index.frequency(),
        )?;
        let terms = ZeroCouponInflationSwapTerms::new(
            SwapType::Payer,
            1.0,
            start_date.unwrap_or(evaluation_date),
            maturity,
            calendar,
            payment_convention,
            day_counter,
            0.0,
            index,
            observation_lag,
            interpolation,
        );
        let swap = ZeroCouponInflationSwap::new(terms.clone())?;
        Ok(Self {
            quote,
            evaluation_date,
            terms,
            dates,
            swap,
        })
    }

    /// The underlying swap, on the index as given.
    pub const fn swap(&self) -> &ZeroCouponInflationSwap {
        &self.swap
    }
}

impl BootstrapHelper<dyn ZeroInflationTermStructure> for ZeroCouponInflationSwapHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn ZeroInflationTermStructure) -> Result<Real> {
        let curve = ts.snapshot().ok_or_else(|| {
            QlError::InvalidOperation("the zero inflation curve cannot be copied".into())
        })?;
        let mut terms = self.terms.clone();
        terms.index = Arc::new(terms.index.clone_with_ts(Some(curve)));
        ZeroCouponInflationSwap::new(terms)?.fair_rate(self.evaluation_date)
    }

    fn earliest_date(&self) -> Date {
        self.dates.earliest
    }

    fn pillar_date(&self) -> Date {
        self.dates.pillar
    }

    fn latest_date(&self) -> Date {
        self.dates.latest
    }
}

/// Bootstraps a year-on-year inflation curve on a year-on-year inflation
/// swap's fair rate (`QuantLib::YearOnYearInflationSwapHelper`).
///
/// The swap has annual, unadjusted periods rolled back from `maturity` to
/// `start_date` (or the evaluation date), and is priced by
/// [`DiscountingSwapEngine`] on `nominal_curve`, forecasting on
/// [`YoYInflationTermStructure::snapshot`] of the curve being bootstrapped.
#[derive(Clone)]
pub struct YearOnYearInflationSwapHelper {
    quote: Arc<dyn Quote>,
    evaluation_date: Date,
    terms: YearOnYearInflationSwapTerms,
    dates: InflationDates,
    swap: YearOnYearInflationSwap,
    nominal_curve: Arc<dyn YieldTermStructure>,
}

impl std::fmt::Debug for YearOnYearInflationSwapHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YearOnYearInflationSwapHelper")
            .field("evaluation_date", &self.evaluation_date)
            .field("terms", &self.terms)
            .field("dates", &self.dates)
            .finish_non_exhaustive()
    }
}

impl YearOnYearInflationSwapHelper {
    /// Helper on a swap quoted `quote` on `index` (see
    /// [`ZeroCouponInflationSwapHelper::new`]), discounted on
    /// `nominal_curve`.
    ///
    /// # Errors
    /// Returns an error if the lags are inconsistent, the custom pillar is
    /// outside the instrument's dates, or the swap cannot be built.
    #[expect(clippy::too_many_arguments, reason = "C++'s constructor arguments")]
    pub fn new(
        quote: Arc<dyn Quote>,
        observation_lag: Period,
        start_date: Option<Date>,
        maturity: Date,
        calendar: Calendar,
        payment_convention: BusinessDayConvention,
        day_counter: DayCounter,
        index: Arc<YoYInflationIndex>,
        interpolation: CpiInterpolationType,
        nominal_curve: Arc<dyn YieldTermStructure>,
        pillar: PillarChoice,
        custom_pillar_date: Option<Date>,
        evaluation_date: Date,
    ) -> Result<Self> {
        let dates = inflation_dates(
            index.as_ref(),
            observation_lag,
            start_date,
            maturity,
            interpolation,
            pillar,
            custom_pillar_date,
            index.frequency(),
        )?;
        let schedule = MakeSchedule::new()
            .from(start_date.unwrap_or(evaluation_date))
            .to(maturity)
            .with_tenor(Period::new(1, TimeUnit::Years))
            .with_convention(BusinessDayConvention::Unadjusted)
            .with_calendar(calendar.clone())
            .backwards()
            .build()?;
        let terms = YearOnYearInflationSwapTerms {
            swap_type: SwapType::Payer,
            nominal: 1.0,
            fixed_schedule: schedule.clone(),
            fixed_rate: 0.0,
            fixed_day_count: day_counter.clone(),
            yoy_schedule: schedule,
            yoy_index: index,
            observation_lag,
            interpolation,
            spread: 0.0,
            yoy_day_count: day_counter,
            payment_calendar: calendar,
            payment_convention,
        };
        let swap = YearOnYearInflationSwap::new(terms.clone())?;
        Ok(Self {
            quote,
            evaluation_date,
            terms,
            dates,
            swap,
            nominal_curve,
        })
    }

    /// The underlying swap, on the index as given.
    pub const fn swap(&self) -> &YearOnYearInflationSwap {
        &self.swap
    }
}

impl BootstrapHelper<dyn YoYInflationTermStructure> for YearOnYearInflationSwapHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    fn implied_quote(&self, ts: &dyn YoYInflationTermStructure) -> Result<Real> {
        let curve = ts.snapshot().ok_or_else(|| {
            QlError::InvalidOperation("the year-on-year inflation curve cannot be copied".into())
        })?;
        let mut terms = self.terms.clone();
        terms.yoy_index = Arc::new(terms.yoy_index.clone_with_ts(Some(curve)));
        let swap = YearOnYearInflationSwap::new(terms)?;
        let engine =
            DiscountingSwapEngine::new(Arc::clone(&self.nominal_curve), self.evaluation_date);
        swap.fair_rate(&engine.calculate(&swap)?)
    }

    fn earliest_date(&self) -> Date {
        self.dates.earliest
    }

    fn pillar_date(&self) -> Date {
        self.dates.pillar
    }

    fn latest_date(&self) -> Date {
        self.dates.latest
    }
}
