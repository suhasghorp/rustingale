//! Rate helper over the margin of an overnight-indexed funding instrument
//! (`ql/experimental/termstructures/overnightindexedfundingratehelper.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{Leg, OvernightLeg, SimpleCashFlow};
use rustingale_core::{Integer, Natural, QlError, Quote, Real, Result, ql_require};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_engines::ratehelpers::curve_snapshot;
use rustingale_indexes::{Index, OvernightIndex, RateAveragingType};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::{BootstrapHelper, PillarChoice};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, MakeSchedule, Period,
    TimeUnit,
};

use super::basis_swap::last_overnight_fixing_end;

const BASIS_POINT: Real = 1.0e-4;
const NOTIONAL: Real = 100.0;

/// How an [`OvernightIndexedFundingRateHelper`] is dated.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum FundingPeriod {
    /// For `tenor`, from `settlement_days` after the evaluation date.
    Tenor {
        /// The tenor.
        tenor: Period,
        /// Business days to the start.
        settlement_days: Natural,
    },
    /// Between fixed dates.
    Dates {
        /// Start date.
        start: Date,
        /// End date.
        end: Date,
    },
}

/// The terms of an [`OvernightIndexedFundingRateHelper`].
#[derive(Debug, Clone)]
pub struct OvernightFundingTerms {
    /// How the instrument is dated.
    pub period: FundingPeriod,
    /// The calendar of the schedule and payments.
    pub calendar: Calendar,
    /// The rolling convention of the schedule; payments roll forward.
    pub convention: BusinessDayConvention,
    /// End-of-month rolling.
    pub end_of_month: bool,
    /// The tenor of the interest periods.
    pub payment_tenor: Period,
    /// The accrual day counter.
    pub payment_day_counter: DayCounter,
    /// Lag in business days of the coupons and of both exchanges.
    pub payment_lag: Natural,
    /// Telescopic value dates on the overnight coupons.
    pub telescopic_value_dates: bool,
    /// Date-generation rule.
    pub rule: DateGenerationRule,
    /// Which date becomes the curve's pillar.
    pub pillar: PillarChoice,
    /// The pillar under [`PillarChoice::CustomDate`].
    pub custom_pillar_date: Option<Date>,
}

impl OvernightFundingTerms {
    /// Terms with C++'s defaults: no payment lag, all the value dates, a
    /// schedule generated backwards, and the pillar on the last relevant
    /// date.
    pub const fn new(
        period: FundingPeriod,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
        payment_tenor: Period,
        payment_day_counter: DayCounter,
    ) -> Self {
        Self {
            period,
            calendar,
            convention,
            end_of_month,
            payment_tenor,
            payment_day_counter,
            payment_lag: 0,
            telescopic_value_dates: false,
            rule: DateGenerationRule::Backward,
            pillar: PillarChoice::LastRelevantDate,
            custom_pillar_date: None,
        }
    }
}

/// Helper for bootstrapping a funding curve over the margin above a
/// compounded overnight rate
/// (`QuantLib::OvernightIndexedFundingRateHelper`).
///
/// The instrument lends the notional at the start, pays the overnight rate
/// plus the margin, and gives the notional back at the end. The overnight
/// rate is forecast on the index's own curve; the flows are discounted on
/// the curve being bootstrapped.
#[derive(Clone)]
pub struct OvernightIndexedFundingRateHelper {
    margin: Arc<dyn Quote>,
    evaluation_date: Date,
    swap: Swap,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
    pillar_date: Date,
}

impl std::fmt::Debug for OvernightIndexedFundingRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OvernightIndexedFundingRateHelper")
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("latest_relevant_date", &self.latest_relevant_date)
            .field("pillar_date", &self.pillar_date)
            .finish_non_exhaustive()
    }
}

impl OvernightIndexedFundingRateHelper {
    /// Helper quoting `margin` over `index` on the given terms.
    ///
    /// # Errors
    /// Returns an error if the index has no forwarding curve, the payment
    /// tenor is not positive, the dates are not in order, the schedule
    /// cannot be built, or a custom pillar is missing or out of range.
    pub fn new(
        margin: Arc<dyn Quote>,
        index: &Arc<OvernightIndex>,
        terms: &OvernightFundingTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            index.forwarding_term_structure().is_some(),
            "the overnight index ({}) must have a forwarding curve",
            index.name()
        );
        ql_require!(
            terms.payment_tenor.length() > 0,
            "non-positive payment tenor"
        );
        let payment_lag = Integer::try_from(terms.payment_lag).map_err(|_| {
            QlError::InvalidArgument(format!("payment lag {} too large", terms.payment_lag))
        })?;
        let following = |date, days: Integer| {
            terms.calendar.advance(
                date,
                days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )
        };
        let (start, end) = match terms.period {
            FundingPeriod::Tenor {
                tenor,
                settlement_days,
            } => {
                let start = following(evaluation_date, settlement_days as Integer)?;
                (start, start + tenor)
            }
            FundingPeriod::Dates { start, end } => (start, end),
        };
        ql_require!(
            start < end,
            "start date ({start}) must be before end date ({end})"
        );
        let schedule = MakeSchedule::new()
            .from(start)
            .to(end)
            .with_tenor(terms.payment_tenor)
            .with_calendar(terms.calendar.clone())
            .with_convention(terms.convention)
            .with_termination_date_convention(terms.convention)
            .end_of_month(terms.end_of_month)
            .with_rule(terms.rule)
            .build()?;
        let earliest_date = schedule.start_date()?;
        let maturity_date = schedule.end_date()?;
        let overnight_leg = OvernightLeg::new(schedule, Arc::clone(index))
            .with_notional(NOTIONAL)
            .with_payment_day_counter(terms.payment_day_counter.clone())
            .with_payment_calendar(terms.calendar.clone())
            .with_payment_adjustment(BusinessDayConvention::Following)
            .with_payment_lag(payment_lag)
            .with_telescopic_value_dates(terms.telescopic_value_dates)
            .with_averaging_method(RateAveragingType::Compound)
            .build(Some(evaluation_date))?;
        let final_payment_date = overnight_leg
            .last()
            .ok_or_else(|| QlError::InvalidOperation("empty overnight leg".into()))?
            .date();
        let initial_payment_date = following(earliest_date, payment_lag)?;
        let latest_relevant_date =
            final_payment_date.max(last_overnight_fixing_end(index, &overnight_leg)?);
        let pillar_date = match terms.pillar {
            PillarChoice::MaturityDate => maturity_date,
            PillarChoice::LastRelevantDate => latest_relevant_date,
            PillarChoice::CustomDate => {
                let pillar = terms.custom_pillar_date.ok_or_else(|| {
                    QlError::InvalidArgument("custom pillar date not given".into())
                })?;
                ql_require!(
                    (earliest_date..=latest_relevant_date).contains(&pillar),
                    "pillar date ({pillar}) must be between the start date ({earliest_date}) and \
                     the latest relevant date ({latest_relevant_date})"
                );
                pillar
            }
            other => {
                return Err(QlError::InvalidArgument(format!(
                    "unknown pillar choice ({other})"
                )));
            }
        };
        let exchanges: Leg = vec![
            Arc::new(SimpleCashFlow::new(NOTIONAL, initial_payment_date)?),
            Arc::new(SimpleCashFlow::new(-NOTIONAL, final_payment_date)?),
        ];
        Ok(Self {
            margin,
            evaluation_date,
            swap: Swap::new(overnight_leg, exchanges),
            earliest_date,
            maturity_date,
            latest_relevant_date,
            pillar_date,
        })
    }

    /// The instrument without margin: the overnight coupons paid (leg 0)
    /// and the two exchanges received (leg 1).
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for OvernightIndexedFundingRateHelper {
    fn quote(&self) -> Result<Real> {
        self.margin.value()
    }

    /// The margin making the instrument worth zero on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let results = DiscountingSwapEngine::new(curve_snapshot(ts)?, self.evaluation_date)
            .with_include_settlement_date_flows(true)
            .calculate(&self.swap)?;
        Ok(-results.value / results.leg_bps(0)? * BASIS_POINT)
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
