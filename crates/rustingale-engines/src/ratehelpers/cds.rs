//! Credit-default-swap helpers for bootstrapping default probabilities
//! (`ql/termstructures/credit/defaultprobabilityhelpers`).

use std::sync::Arc;

use rustingale_core::{Integer, Natural, QlError, Quote, Rate, Real, Result};
use rustingale_instruments::{
    CdsPricingModel, CreditDefaultSwap, CreditDefaultSwapBuilder, CreditDefaultSwapResults,
    PricingEngine, ProtectionSide,
};
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_termstructures::credit::DefaultProbabilityTermStructure;
use rustingale_termstructures::yields::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Frequency, MakeSchedule,
    Period, Schedule, TimeUnit, cds_maturity,
};

use crate::credit::{AccrualBias, ForwardsInCouponPeriod, NumericalFix};
use crate::{IsdaCdsEngine, MidPointCdsEngine};

/// The terms of the swap behind a [`SpreadCdsHelper`] or an
/// [`UpfrontCdsHelper`], and how it is priced.
#[derive(Clone)]
pub struct CdsHelperTerms {
    /// Length of the swap.
    pub tenor: Period,
    /// Calendar days from the evaluation date to the protection start.
    pub settlement_days: Integer,
    /// Calendar of the schedule.
    pub calendar: Calendar,
    /// Frequency of the coupons.
    pub frequency: Frequency,
    /// Adjustment of the payments.
    pub payment_convention: BusinessDayConvention,
    /// Date generation rule; the CDS rules also fix the maturity.
    pub rule: DateGenerationRule,
    /// Day counter of the coupons.
    pub day_counter: DayCounter,
    /// Fraction of the notional recovered on default.
    pub recovery_rate: Real,
    /// Curve for discounting.
    pub discount_curve: Arc<dyn YieldTermStructure>,
    /// Whether the accrued coupon is paid on default (`true`).
    pub settles_accrual: bool,
    /// Whether the protection pays on default rather than at the end of the
    /// coupon period (`true`).
    pub pays_at_default_time: bool,
    /// Start of the schedule; `None` is the protection start.
    pub start_date: Option<Date>,
    /// Day counter of the last coupon; `None` is that of the others.
    pub last_period_day_counter: Option<DayCounter>,
    /// Whether the accrual up to the trade is rebated (`true`).
    pub rebates_accrual: bool,
    /// The engine (mid-point).
    pub model: CdsPricingModel,
    /// Trade date; `None` is deduced from the protection start.
    pub trade_date: Option<Date>,
}

impl std::fmt::Debug for CdsHelperTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdsHelperTerms")
            .field("tenor", &self.tenor)
            .field("rule", &self.rule)
            .field("recovery_rate", &self.recovery_rate)
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl CdsHelperTerms {
    /// The terms with C++'s defaults for the rest.
    #[expect(clippy::too_many_arguments, reason = "C++'s required arguments")]
    pub fn new(
        tenor: Period,
        settlement_days: Integer,
        calendar: Calendar,
        frequency: Frequency,
        payment_convention: BusinessDayConvention,
        rule: DateGenerationRule,
        day_counter: DayCounter,
        recovery_rate: Real,
        discount_curve: Arc<dyn YieldTermStructure>,
    ) -> Self {
        Self {
            tenor,
            settlement_days,
            calendar,
            frequency,
            payment_convention,
            rule,
            day_counter,
            recovery_rate,
            discount_curve,
            settles_accrual: true,
            pays_at_default_time: true,
            start_date: None,
            last_period_day_counter: None,
            rebates_accrual: true,
            model: CdsPricingModel::Midpoint,
            trade_date: None,
        }
    }

    fn protection_start(&self, evaluation_date: Date) -> Result<Date> {
        evaluation_date.checked_add_days(self.settlement_days)
    }

    fn schedule(&self, evaluation_date: Date) -> Result<Schedule> {
        use DateGenerationRule::{CDS, CDS2015, OldCDS};

        let protection_start = self.protection_start(evaluation_date)?;
        let start = self.start_date.unwrap_or(protection_start);
        let start = if matches!(self.rule, CDS | CDS2015) {
            start
        } else {
            self.calendar.adjust(start, self.payment_convention)
        };
        let end = if matches!(self.rule, CDS | CDS2015 | OldCDS) {
            let trade_date = self.start_date.unwrap_or(evaluation_date);
            cds_maturity(trade_date, self.tenor, self.rule)?.ok_or_else(|| {
                QlError::InvalidArgument(format!(
                    "no CDS maturity for trade date {trade_date}, tenor {} and rule {}",
                    self.tenor, self.rule
                ))
            })?
        } else {
            self.start_date
                .map_or(Ok(protection_start), |start| {
                    start.checked_add_days(self.settlement_days)
                })?
                .checked_add_period(self.tenor)?
        };
        MakeSchedule::new()
            .from(start)
            .to(end)
            .with_frequency(self.frequency)?
            .with_calendar(self.calendar.clone())
            .with_convention(self.payment_convention)
            .with_termination_date_convention(BusinessDayConvention::Unadjusted)
            .with_rule(self.rule)
            .build()
    }
}

/// What both helpers share (C++'s `CdsHelper`): the swap, the engine and
/// the dates.
#[derive(Clone)]
struct CdsHelper {
    quote: Arc<dyn Quote>,
    terms: CdsHelperTerms,
    evaluation_date: Date,
    swap: CreditDefaultSwap,
    earliest_date: Date,
    latest_date: Date,
}

impl std::fmt::Debug for CdsHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CdsHelper")
            .field("terms", &self.terms)
            .field("evaluation_date", &self.evaluation_date)
            .field("earliest_date", &self.earliest_date)
            .field("latest_date", &self.latest_date)
            .finish_non_exhaustive()
    }
}

impl CdsHelper {
    /// The helper on a swap of `running_spread`, with what `customize`
    /// adds to it.
    fn new(
        quote: Arc<dyn Quote>,
        running_spread: Rate,
        terms: CdsHelperTerms,
        evaluation_date: Date,
        customize: impl FnOnce(CreditDefaultSwapBuilder) -> CreditDefaultSwapBuilder,
    ) -> Result<Self> {
        let schedule = terms.schedule(evaluation_date)?;
        let earliest_date = schedule.start_date()?;
        let mut latest_date = terms
            .calendar
            .adjust(schedule.end_date()?, terms.payment_convention);
        if terms.model == CdsPricingModel::Isda {
            latest_date = latest_date.checked_add_days(1)?;
        }

        let mut swap = CreditDefaultSwap::builder(
            ProtectionSide::Buyer,
            100.0,
            running_spread,
            schedule,
            terms.payment_convention,
            terms.day_counter.clone(),
        )
        .settles_accrual(terms.settles_accrual)
        .pays_at_default_time(terms.pays_at_default_time)
        .with_protection_start(terms.protection_start(evaluation_date)?)
        .rebates_accrual(terms.rebates_accrual);
        if let Some(day_counter) = &terms.last_period_day_counter {
            swap = swap.with_last_period_day_counter(day_counter.clone());
        }
        if let Some(date) = terms.trade_date {
            swap = swap.with_trade_date(date);
        }
        Ok(Self {
            swap: customize(swap).build()?,
            quote,
            terms,
            evaluation_date,
            earliest_date,
            latest_date,
        })
    }

    /// The swap's results on `ts`, with the flows of the evaluation date if
    /// `include_todays_cash_flows`.
    fn price(
        &self,
        ts: &dyn DefaultProbabilityTermStructure,
        include_todays_cash_flows: bool,
    ) -> Result<CreditDefaultSwapResults> {
        let probability = ts.snapshot().ok_or_else(|| {
            QlError::InvalidOperation("CDS helper needs a curve that can be snapshotted".into())
        })?;
        let discount_curve = Arc::clone(&self.terms.discount_curve);
        match self.terms.model {
            CdsPricingModel::Midpoint => {
                let mut engine = MidPointCdsEngine::new(
                    probability,
                    self.terms.recovery_rate,
                    discount_curve,
                    self.evaluation_date,
                );
                if include_todays_cash_flows {
                    engine = engine.with_include_todays_cash_flows(true);
                }
                engine.calculate(&self.swap)
            }
            CdsPricingModel::Isda => {
                let mut engine = IsdaCdsEngine::new(
                    probability,
                    self.terms.recovery_rate,
                    discount_curve,
                    self.evaluation_date,
                )
                .with_include_settlement_date_flows(false)
                .with_numerical_fix(NumericalFix::Taylor)
                .with_accrual_bias(AccrualBias::HalfDayBias)
                .with_forwards_in_coupon_period(ForwardsInCouponPeriod::Piecewise);
                if include_todays_cash_flows {
                    engine = engine.with_include_todays_cash_flows(true);
                }
                engine.calculate(&self.swap)
            }
        }
    }
}

/// Helper for bootstrapping over the running spread of a CDS without
/// upfront (`QuantLib::SpreadCdsHelper`).
#[derive(Debug, Clone)]
pub struct SpreadCdsHelper {
    base: CdsHelper,
}

impl SpreadCdsHelper {
    /// A CDS of the given terms, quoted at `running_spread` on
    /// `evaluation_date`.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn new(
        running_spread: Arc<dyn Quote>,
        terms: CdsHelperTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        let base = CdsHelper::new(running_spread, 0.01, terms, evaluation_date, |swap| swap)?;
        Ok(Self { base })
    }

    /// The swap, at a running spread of 1%.
    pub const fn swap(&self) -> &CreditDefaultSwap {
        &self.base.swap
    }
}

impl BootstrapHelper<dyn DefaultProbabilityTermStructure> for SpreadCdsHelper {
    fn quote(&self) -> Result<Real> {
        self.base.quote.value()
    }

    fn implied_quote(&self, ts: &dyn DefaultProbabilityTermStructure) -> Result<Real> {
        self.base.price(ts, false)?.fair_spread()
    }

    fn earliest_date(&self) -> Date {
        self.base.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.base.latest_date
    }
}

/// Helper for bootstrapping over the upfront of a CDS with a fixed running
/// spread (`QuantLib::UpfrontCdsHelper`).
#[derive(Debug, Clone)]
pub struct UpfrontCdsHelper {
    base: CdsHelper,
}

impl UpfrontCdsHelper {
    /// A CDS of the given terms paying `running_spread`, quoted at
    /// `upfront` (a fraction of the notional) on `evaluation_date` and paid
    /// three business days later.
    ///
    /// # Errors
    /// See [`Self::with_upfront_settlement_days`].
    pub fn new(
        upfront: Arc<dyn Quote>,
        running_spread: Rate,
        terms: CdsHelperTerms,
        evaluation_date: Date,
    ) -> Result<Self> {
        Self::with_upfront_settlement_days(upfront, running_spread, terms, evaluation_date, 3)
    }

    /// As [`Self::new`], with the upfront paid after
    /// `upfront_settlement_days` business days.
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn with_upfront_settlement_days(
        upfront: Arc<dyn Quote>,
        running_spread: Rate,
        terms: CdsHelperTerms,
        evaluation_date: Date,
        upfront_settlement_days: Natural,
    ) -> Result<Self> {
        let upfront_date = terms.calendar.advance(
            evaluation_date,
            upfront_settlement_days
                .try_into()
                .map_err(|_| QlError::InvalidArgument("too many settlement days".into()))?,
            TimeUnit::Days,
            terms.payment_convention,
            false,
        )?;
        let base = CdsHelper::new(upfront, running_spread, terms, evaluation_date, |swap| {
            swap.with_upfront(0.01).with_upfront_date(upfront_date)
        })?;
        Ok(Self { base })
    }

    /// The swap, with an upfront of 1%.
    pub const fn swap(&self) -> &CreditDefaultSwap {
        &self.base.swap
    }
}

impl BootstrapHelper<dyn DefaultProbabilityTermStructure> for UpfrontCdsHelper {
    fn quote(&self) -> Result<Real> {
        self.base.quote.value()
    }

    /// The fair upfront. An upfront paid on the evaluation date counts.
    fn implied_quote(&self, ts: &dyn DefaultProbabilityTermStructure) -> Result<Real> {
        self.base.price(ts, true)?.fair_upfront()
    }

    fn earliest_date(&self) -> Date {
        self.base.earliest_date
    }

    fn pillar_date(&self) -> Date {
        self.base.latest_date
    }
}
