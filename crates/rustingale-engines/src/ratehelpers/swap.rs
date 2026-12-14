//! Vanilla-swap rate helper (`QuantLib::SwapRateHelper`).

use std::sync::Arc;

use rustingale_cashflows::{FloatingRateCouponPricer, IborCoupon, set_coupon_pricer};
use rustingale_core::{Natural, QlError, Quote, Real, Result, ql_require};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::{PricingEngine, SwapResults, VanillaSwap};
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, TimeUnit,
};

use super::{curve_snapshot, pillar_date};
use crate::swap::{DiscountingSwapEngine, MakeVanillaSwap};

const BASIS_POINT: Real = 1.0e-4;

/// The fixed rate that makes a fixed-vs-floating swap worth zero once
/// `spread` is added to its floating leg, from the results of the swap
/// struck at a fixed rate of zero.
pub(crate) fn fair_rate_with_spread(results: &SwapResults, spread: Real) -> Result<Real> {
    let floating = results.leg_npv(1)? + results.leg_bps(1)? / BASIS_POINT * spread;
    Ok(-floating / (results.leg_bps(0)? / BASIS_POINT))
}

/// When the swap of a [`SwapRateHelper`] starts and ends.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SwapDates {
    /// A `tenor` swap starting `forward_start` after the spot date.
    Tenor {
        /// Swap tenor.
        tenor: Period,
        /// Forward start after the spot date.
        forward_start: Period,
        /// Days from the evaluation date to the spot date; `None` takes the
        /// index's.
        settlement_days: Option<Natural>,
    },
    /// A swap between fixed dates.
    Dates {
        /// Start date.
        start: Date,
        /// End date.
        end: Date,
    },
}

/// The terms of a [`SwapRateHelper`] (the arguments of C++'s constructors,
/// with their defaults).
#[derive(Clone)]
pub struct SwapRateHelperTerms {
    /// When the swap starts and ends.
    pub dates: SwapDates,
    /// Calendar of both legs.
    pub calendar: Calendar,
    /// Fixed-leg frequency; [`Frequency::Once`] pays at maturity, and needs
    /// a tenor.
    pub fixed_frequency: Frequency,
    /// Fixed-leg convention.
    pub fixed_convention: BusinessDayConvention,
    /// Fixed-leg day counter.
    pub fixed_day_count: DayCounter,
    /// Spread over the index; `None` is no spread.
    pub spread: Option<Arc<dyn Quote>>,
    /// Exogenous discounting curve; `None` discounts on the curve being
    /// bootstrapped.
    pub discount_curve: Option<Arc<dyn YieldTermStructure>>,
    /// Which date becomes the curve's pillar.
    pub pillar: PillarChoice,
    /// The pillar under [`PillarChoice::CustomDate`].
    pub custom_pillar_date: Option<Date>,
    /// End-of-month rolling on both legs.
    pub end_of_month: bool,
    /// Whether the floating coupons fix over the index tenor rather than at
    /// par; `None` takes the default.
    pub use_indexed_coupons: Option<bool>,
    /// Floating-leg convention; `None` takes the index's.
    pub floating_convention: Option<BusinessDayConvention>,
    /// Pricer of the floating coupons; `None` keeps the leg's default.
    pub coupon_pricer: Option<Arc<dyn FloatingRateCouponPricer>>,
}

impl std::fmt::Debug for SwapRateHelperTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapRateHelperTerms")
            .field("dates", &self.dates)
            .field("calendar", &self.calendar)
            .field("fixed_frequency", &self.fixed_frequency)
            .field("fixed_convention", &self.fixed_convention)
            .field("pillar", &self.pillar)
            .finish_non_exhaustive()
    }
}

impl SwapRateHelperTerms {
    /// A spot-starting `tenor` swap with the given fixed leg and C++'s
    /// defaults.
    pub fn tenor(
        tenor: Period,
        calendar: Calendar,
        fixed_frequency: Frequency,
        fixed_convention: BusinessDayConvention,
        fixed_day_count: DayCounter,
    ) -> Self {
        Self {
            dates: SwapDates::Tenor {
                tenor,
                forward_start: Period::new(0, TimeUnit::Days),
                settlement_days: None,
            },
            calendar,
            fixed_frequency,
            fixed_convention,
            fixed_day_count,
            spread: None,
            discount_curve: None,
            pillar: PillarChoice::LastRelevantDate,
            custom_pillar_date: None,
            end_of_month: false,
            use_indexed_coupons: None,
            floating_convention: None,
            coupon_pricer: None,
        }
    }

    /// A swap from `start` to `end` with the given fixed leg and C++'s
    /// defaults.
    pub fn dates(
        start: Date,
        end: Date,
        calendar: Calendar,
        fixed_frequency: Frequency,
        fixed_convention: BusinessDayConvention,
        fixed_day_count: DayCounter,
    ) -> Self {
        Self {
            dates: SwapDates::Dates { start, end },
            ..Self::tenor(
                Period::default(),
                calendar,
                fixed_frequency,
                fixed_convention,
                fixed_day_count,
            )
        }
    }

    /// The spot-starting swap of `index`, with C++'s defaults.
    ///
    /// # Errors
    /// Returns an error if the index's fixed-leg tenor is not that of a
    /// frequency.
    pub fn from_swap_index(index: &SwapIndex) -> Result<Self> {
        Ok(Self::tenor(
            index.tenor(),
            index.fixing_calendar(),
            index.fixed_leg_tenor().frequency()?,
            index.fixed_leg_convention(),
            index.day_counter().clone(),
        ))
    }

    /// Starts a swap given by its tenor `forward_start` after the spot date;
    /// a swap between fixed dates is left as it is.
    #[must_use]
    pub const fn with_forward_start(mut self, forward_start: Period) -> Self {
        if let SwapDates::Tenor {
            forward_start: start,
            ..
        } = &mut self.dates
        {
            *start = forward_start;
        }
        self
    }

    /// Takes the spot date of a swap given by its tenor `days` after the
    /// evaluation date; a swap between fixed dates is left as it is.
    #[must_use]
    pub const fn with_settlement_days(mut self, days: Natural) -> Self {
        if let SwapDates::Tenor {
            settlement_days, ..
        } = &mut self.dates
        {
            *settlement_days = Some(days);
        }
        self
    }
}

/// Helper for bootstrapping over the fair fixed rate of a vanilla swap.
#[derive(Clone)]
pub struct SwapRateHelper {
    rate: Arc<dyn Quote>,
    terms: SwapRateHelperTerms,
    evaluation_date: Date,
    swap: VanillaSwap,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
    pillar_date: Date,
}

impl std::fmt::Debug for SwapRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapRateHelper")
            .field("index", &self.swap.ibor_index().name())
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("latest_relevant_date", &self.latest_relevant_date)
            .field("pillar_date", &self.pillar_date)
            .finish_non_exhaustive()
    }
}

impl SwapRateHelper {
    /// Helper quoting the fixed rate `rate` of a swap on `ibor_index` with
    /// the given terms, traded on `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built, if a swap between fixed
    /// dates pays its fixed leg once, or if a custom pillar date is missing
    /// or outside the swap's dates.
    pub fn new(
        rate: Arc<dyn Quote>,
        ibor_index: Arc<IborIndex>,
        terms: SwapRateHelperTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        let swap = Self::make_swap(&terms, ibor_index, evaluation_date)?;
        if let Some(pricer) = &terms.coupon_pricer {
            set_coupon_pricer(swap.floating_leg(), Arc::clone(pricer))?;
        }
        let earliest_date = swap.start_date()?;
        let maturity_date = swap.maturity_date()?;
        let last_fixing_end = swap
            .floating_leg()
            .last()
            .and_then(|cf| cf.as_any().downcast_ref::<IborCoupon>())
            .ok_or_else(|| QlError::InvalidOperation("no Ibor coupon".into()))?
            .fixing_end_date()?;
        let latest_relevant_date = maturity_date.max(last_fixing_end);
        Ok(Self {
            rate,
            pillar_date: pillar_date(
                terms.pillar,
                terms.custom_pillar_date,
                earliest_date,
                maturity_date,
                latest_relevant_date,
            )?,
            terms,
            evaluation_date,
            swap,
            earliest_date,
            maturity_date,
            latest_relevant_date,
        })
    }

    /// Helper quoting the fixed rate `rate` of the spot-starting swap of
    /// `index`. For other terms, start from
    /// [`SwapRateHelperTerms::from_swap_index`].
    ///
    /// # Errors
    /// See [`Self::new`].
    pub fn from_swap_index(
        rate: Arc<dyn Quote>,
        index: &SwapIndex,
        evaluation_date: Date,
    ) -> Result<Self> {
        Self::new(
            rate,
            Arc::new(index.ibor_index().clone()),
            SwapRateHelperTerms::from_swap_index(index)?,
            evaluation_date,
        )
    }

    /// The helper's swap, struck at zero.
    fn make_swap(
        terms: &SwapRateHelperTerms,
        ibor_index: Arc<IborIndex>,
        evaluation_date: Date,
    ) -> Result<VanillaSwap> {
        let tenor = match terms.dates {
            SwapDates::Tenor { tenor, .. } => tenor,
            SwapDates::Dates { .. } => Period::default(),
        };
        let fixed_tenor = if terms.fixed_frequency == Frequency::Once {
            tenor
        } else {
            Period::from_frequency(terms.fixed_frequency)?
        };
        let mut make = MakeVanillaSwap::new(tenor, ibor_index, evaluation_date)
            .with_fixed_rate(0.0)
            .with_fixed_leg_day_count(terms.fixed_day_count.clone())
            .with_fixed_leg_tenor(fixed_tenor)
            .with_fixed_leg_convention(terms.fixed_convention)
            .with_fixed_leg_termination_date_convention(terms.fixed_convention)
            .with_fixed_leg_calendar(terms.calendar.clone())
            .with_fixed_leg_end_of_month(terms.end_of_month)
            .with_floating_leg_calendar(terms.calendar.clone())
            .with_floating_leg_end_of_month(terms.end_of_month);
        if let Some(indexed) = terms.use_indexed_coupons {
            make = make.with_at_par_coupons(!indexed);
        }
        if let Some(convention) = terms.floating_convention {
            make = make
                .with_floating_leg_convention(convention)
                .with_floating_leg_termination_date_convention(convention);
        }
        match terms.dates {
            SwapDates::Tenor {
                forward_start,
                settlement_days,
                ..
            } => {
                make = make.with_forward_start(forward_start);
                if let Some(days) = settlement_days {
                    make = make.with_settlement_days(days);
                }
            }
            SwapDates::Dates { start, end } => {
                ql_require!(
                    terms.fixed_frequency != Frequency::Once,
                    "fixedFrequency == Once is not supported when passing explicit startDate \
                     and endDate"
                );
                make = make.with_effective_date(start).with_termination_date(end);
            }
        }
        make.build()
    }

    /// The helper's swap, struck at zero, with the index as given.
    pub const fn swap(&self) -> &VanillaSwap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &SwapRateHelperTerms {
        &self.terms
    }

    /// The spread over the index.
    ///
    /// # Errors
    /// Returns an error if its quote is invalid.
    pub fn spread(&self) -> Result<Real> {
        self.terms.spread.as_ref().map_or(Ok(0.0), Quote::value)
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for SwapRateHelper {
    fn quote(&self) -> Result<Real> {
        self.rate.value()
    }

    /// The fixed rate making the swap, plus the quoted spread, worth zero
    /// when it forecasts on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let curve = curve_snapshot(ts)?;
        let swap = self.swap.with_forwarding(Arc::clone(&curve))?;
        if let Some(pricer) = &self.terms.coupon_pricer {
            set_coupon_pricer(swap.floating_leg(), Arc::clone(pricer))?;
        }
        let discount = self.terms.discount_curve.clone().unwrap_or(curve);
        let results =
            DiscountingSwapEngine::new(discount, self.evaluation_date).calculate(&swap)?;
        fair_rate_with_spread(&results, self.spread()?)
    }

    fn earliest_date(&self) -> Date {
        self.earliest_date
    }

    fn maturity_date(&self) -> Date {
        self.maturity_date
    }

    fn latest_relevant_date(&self) -> Date {
        self.latest_relevant_date
    }

    fn pillar_date(&self) -> Date {
        self.pillar_date
    }
}
