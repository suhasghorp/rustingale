//! Rate helpers over single-currency basis swaps
//! (`ql/experimental/termstructures/basisswapratehelpers.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{
    IborCoupon, IborLeg, Leg, OvernightLeg, StubIborCoupon, StubIndexSelection, downcast_cashflow,
};
use rustingale_core::{Integer, Natural, QlError, Quote, Real, Result, Size, ql_require};
use rustingale_engines::DiscountingSwapEngine;
use rustingale_engines::ratehelpers::curve_snapshot;
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, OvernightIndex, RateAveragingType};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_termstructures::YieldTermStructure;
use rustingale_termstructures::bootstrap::BootstrapHelper;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, Frequency, MakeSchedule, Period,
    Schedule, TimeUnit,
};

const BASIS_POINT: Real = 1.0e-4;
const NOTIONAL: Real = 100.0;
const BASE: Size = 0;
const OTHER: Size = 1;

/// What the legs of a [`BasisSwapRateHelper`] have in common.
#[derive(Clone)]
pub struct BasisSwapTerms {
    /// The swap's tenor.
    pub tenor: Period,
    /// Business days from the evaluation date to the start of the swap.
    pub settlement_days: Natural,
    /// The calendar of the schedules and payments.
    pub calendar: Calendar,
    /// The rolling convention of the schedules.
    pub convention: BusinessDayConvention,
    /// End-of-month rolling.
    pub end_of_month: bool,
    /// Date-generation rule.
    pub rule: DateGenerationRule,
    /// Payment lag in business days.
    pub payment_lag: Integer,
    /// Exogenous discounting curve; `None` discounts on the curve being
    /// bootstrapped (not allowed between two Ibor legs).
    pub discount_curve: Option<Arc<dyn YieldTermStructure>>,
    /// Whether the forecast curve of the base leg is the one being
    /// bootstrapped, rather than that of the other leg.
    pub bootstrap_base_curve: bool,
}

impl std::fmt::Debug for BasisSwapTerms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasisSwapTerms")
            .field("tenor", &self.tenor)
            .field("settlement_days", &self.settlement_days)
            .field("calendar", &self.calendar)
            .field("convention", &self.convention)
            .field("end_of_month", &self.end_of_month)
            .field("rule", &self.rule)
            .field("payment_lag", &self.payment_lag)
            .field("has_discount_curve", &self.discount_curve.is_some())
            .field("bootstrap_base_curve", &self.bootstrap_base_curve)
            .finish_non_exhaustive()
    }
}

impl BasisSwapTerms {
    /// Terms with C++'s defaults: schedules generated backwards, no payment
    /// lag, discounting on the curve being bootstrapped, which is that of
    /// the other leg.
    pub const fn new(
        tenor: Period,
        settlement_days: Natural,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        Self {
            tenor,
            settlement_days,
            calendar,
            convention,
            end_of_month,
            rule: DateGenerationRule::Backward,
            payment_lag: 0,
            discount_curve: None,
            bootstrap_base_curve: false,
        }
    }

    const fn bootstrapped_leg(&self) -> Size {
        if self.bootstrap_base_curve {
            BASE
        } else {
            OTHER
        }
    }

    fn earliest_date(&self, evaluation_date: Date) -> Result<Date> {
        self.calendar.advance(
            evaluation_date,
            self.settlement_days as Integer,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )
    }

    /// The schedule from `start`, with an unadjusted termination date to
    /// avoid a spurious stub.
    fn schedule(&self, start: Date, frequency: Period) -> Result<Schedule> {
        MakeSchedule::new()
            .from(start)
            .to(start + self.tenor)
            .with_tenor(frequency)
            .with_calendar(self.calendar.clone())
            .with_convention(self.convention)
            .end_of_month(self.end_of_month)
            .with_rule(self.rule)
            .build()
    }
}

/// The Ibor leg of a basis swap, paying at the tenor of its index.
#[derive(Debug, Clone)]
pub struct IborBasisLeg {
    /// The index. If its curve is being bootstrapped, its forwarding curve
    /// is ignored.
    pub index: Arc<IborIndex>,
    /// Overrides the coupons' indexed/par default.
    pub use_indexed_coupons: Option<bool>,
    /// Index selection for irregular coupons. The candidates keep their own
    /// curves, so this is rejected on the leg being bootstrapped.
    pub stub_index_selection: Option<StubIndexSelection>,
}

impl IborBasisLeg {
    /// A leg with the default coupons.
    pub const fn new(index: Arc<IborIndex>) -> Self {
        Self {
            index,
            use_indexed_coupons: None,
            stub_index_selection: None,
        }
    }
}

/// The overnight leg of a basis swap.
#[derive(Debug, Clone)]
pub struct OvernightBasisLeg {
    /// The index. If its curve is being bootstrapped, its forwarding curve
    /// is ignored.
    pub index: Arc<OvernightIndex>,
    /// Payment frequency, [`Frequency::NoFrequency`] being a single payment
    /// at maturity. `None` takes the tenor of the other leg's index against
    /// an Ibor leg, and annual payments against an overnight one.
    pub payment_frequency: Option<Frequency>,
    /// Compounded or arithmetic averaging.
    pub averaging_method: RateAveragingType,
    /// Telescopic value dates; only used with compounding.
    pub telescopic_value_dates: bool,
}

impl OvernightBasisLeg {
    /// A compounded leg with the default frequency and all its value dates.
    pub const fn new(index: Arc<OvernightIndex>) -> Self {
        Self {
            index,
            payment_frequency: None,
            averaging_method: RateAveragingType::Compound,
            telescopic_value_dates: false,
        }
    }

    fn frequency_or(&self, default: Period) -> Result<Period> {
        self.payment_frequency
            .map_or(Ok(default), Period::from_frequency)
    }
}

#[derive(Debug, Clone)]
enum BasisLeg {
    Ibor(IborBasisLeg),
    Overnight(OvernightBasisLeg),
}

impl BasisLeg {
    fn index_name(&self) -> String {
        match self {
            Self::Ibor(leg) => leg.index.name(),
            Self::Overnight(leg) => leg.index.name(),
        }
    }

    fn has_stub_selection(&self) -> bool {
        match self {
            Self::Ibor(leg) => leg
                .stub_index_selection
                .as_ref()
                .is_some_and(|s| !s.is_empty()),
            Self::Overnight(_) => false,
        }
    }

    /// The same leg forecasting on `curve`.
    fn forecasting_on(&self, curve: &Arc<dyn YieldTermStructure>) -> Self {
        let curve = Some(Arc::clone(curve));
        match self {
            Self::Ibor(leg) => Self::Ibor(IborBasisLeg {
                index: Arc::new(leg.index.clone_with_forwarding(curve)),
                ..leg.clone()
            }),
            Self::Overnight(leg) => Self::Overnight(OvernightBasisLeg {
                index: Arc::new(leg.index.clone_with_forwarding(curve)),
                ..leg.clone()
            }),
        }
    }

    fn coupons(
        &self,
        schedule: &Schedule,
        payment_lag: Integer,
        evaluation_date: Date,
    ) -> Result<Leg> {
        match self {
            Self::Ibor(leg) => {
                let mut builder = IborLeg::new(schedule.clone(), Arc::clone(&leg.index))
                    .with_notional(NOTIONAL)
                    .with_payment_lag(payment_lag)
                    .with_indexed_coupons(leg.use_indexed_coupons);
                if let Some(selection) = &leg.stub_index_selection {
                    builder = builder.with_stub_index_selection(selection.clone());
                }
                builder.build()
            }
            Self::Overnight(leg) => OvernightLeg::new(schedule.clone(), Arc::clone(&leg.index))
                .with_notional(NOTIONAL)
                .with_payment_lag(payment_lag)
                .with_telescopic_value_dates(
                    leg.telescopic_value_dates
                        && leg.averaging_method == RateAveragingType::Compound,
                )
                .with_averaging_method(leg.averaging_method)
                .build(Some(evaluation_date)),
        }
    }

    /// The end of the period underlying the last fixing of `coupons`.
    fn last_fixing_end(&self, coupons: &Leg) -> Result<Date> {
        let last = coupons
            .last()
            .ok_or_else(|| QlError::InvalidOperation("empty basis-swap leg".into()))?;
        match self {
            Self::Ibor(_) => {
                if let Some(coupon) = downcast_cashflow::<IborCoupon>(last.as_ref()) {
                    coupon.fixing_end_date()
                } else if let Some(coupon) = downcast_cashflow::<StubIborCoupon>(last.as_ref()) {
                    coupon.fixing_end_date()
                } else {
                    Err(QlError::InvalidOperation("expected an Ibor coupon".into()))
                }
            }
            Self::Overnight(leg) => last_overnight_fixing_end(&leg.index, coupons),
        }
    }
}

/// The maturity of the last overnight deposit that `coupons` fix on.
pub(super) fn last_overnight_fixing_end(index: &OvernightIndex, coupons: &Leg) -> Result<Date> {
    let fixing_date = coupons
        .last()
        .and_then(|cf| cf.as_floating_coupon())
        .ok_or_else(|| QlError::InvalidOperation("expected an overnight indexed coupon".into()))?
        .fixing_date()?;
    index.maturity_date(index.value_date(fixing_date)?)
}

/// Helper for bootstrapping a forecast curve over the basis of a
/// single-currency floating-for-floating swap.
///
/// One type covers C++'s three helpers, through three constructors:
/// [`Self::ibor_ibor`], [`Self::overnight_ibor`] and
/// [`Self::overnight_overnight`]. The basis is paid over the base leg
/// (leg 0 of [`Self::swap`]) unless it is quoted on the Ibor leg of an
/// overnight-Ibor swap, and makes the swap worth zero. The curve's pillar
/// is the latest date the swap needs: maturity, last payment or end of the
/// last fixing.
#[derive(Clone)]
#[doc(alias = "IborIborBasisSwapRateHelper")]
#[doc(alias = "OvernightIborBasisSwapRateHelper")]
#[doc(alias = "OvernightOvernightBasisSwapRateHelper")]
pub struct BasisSwapRateHelper {
    quote: Arc<dyn Quote>,
    terms: BasisSwapTerms,
    evaluation_date: Date,
    bootstrapped: BasisLeg,
    bootstrapped_schedule: Schedule,
    basis_leg: Size,
    swap: Swap,
    earliest_date: Date,
    maturity_date: Date,
    latest_relevant_date: Date,
}

impl std::fmt::Debug for BasisSwapRateHelper {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BasisSwapRateHelper")
            .field("bootstrapped_index", &self.bootstrapped.index_name())
            .field("tenor", &self.terms.tenor)
            .field("earliest_date", &self.earliest_date)
            .field("maturity_date", &self.maturity_date)
            .field("latest_relevant_date", &self.latest_relevant_date)
            .finish_non_exhaustive()
    }
}

impl BasisSwapRateHelper {
    /// `base` plus the basis against `other`, both on Ibor indices
    /// (`QuantLib::IborIborBasisSwapRateHelper`).
    ///
    /// # Errors
    /// Returns an error if there is no discount curve, if the bootstrapped
    /// leg has a stub index selection, or if the swap cannot be built.
    pub fn ibor_ibor(
        basis: Arc<dyn Quote>,
        terms: BasisSwapTerms,
        base: IborBasisLeg,
        other: IborBasisLeg,
        evaluation_date: Date,
    ) -> Result<Self> {
        ql_require!(
            terms.discount_curve.is_some(),
            "an Ibor-Ibor basis-swap helper needs a discount curve"
        );
        let frequencies = [base.index.tenor(), other.index.tenor()];
        Self::build(
            basis,
            terms,
            [BasisLeg::Ibor(base), BasisLeg::Ibor(other)],
            frequencies,
            BASE,
            evaluation_date,
        )
    }

    /// The overnight leg `base` against the Ibor leg `other`, with the basis
    /// on the Ibor leg if `basis_on_ibor_leg` and on the overnight one
    /// otherwise (`QuantLib::OvernightIborBasisSwapRateHelper`).
    ///
    /// # Errors
    /// Returns an error if the Ibor leg is bootstrapped and has a stub index
    /// selection, or if the swap cannot be built.
    pub fn overnight_ibor(
        basis: Arc<dyn Quote>,
        terms: BasisSwapTerms,
        base: OvernightBasisLeg,
        other: IborBasisLeg,
        basis_on_ibor_leg: bool,
        evaluation_date: Date,
    ) -> Result<Self> {
        let ibor_tenor = other.index.tenor();
        let frequencies = [base.frequency_or(ibor_tenor)?, ibor_tenor];
        Self::build(
            basis,
            terms,
            [BasisLeg::Overnight(base), BasisLeg::Ibor(other)],
            frequencies,
            if basis_on_ibor_leg { OTHER } else { BASE },
            evaluation_date,
        )
    }

    /// `base` plus the basis against `other`, both on overnight indices
    /// (`QuantLib::OvernightOvernightBasisSwapRateHelper`, where both legs
    /// pay at the same frequency).
    ///
    /// # Errors
    /// Returns an error if the swap cannot be built.
    pub fn overnight_overnight(
        basis: Arc<dyn Quote>,
        terms: BasisSwapTerms,
        base: OvernightBasisLeg,
        other: OvernightBasisLeg,
        evaluation_date: Date,
    ) -> Result<Self> {
        let annual = Period::new(1, TimeUnit::Years);
        let frequencies = [base.frequency_or(annual)?, other.frequency_or(annual)?];
        Self::build(
            basis,
            terms,
            [BasisLeg::Overnight(base), BasisLeg::Overnight(other)],
            frequencies,
            BASE,
            evaluation_date,
        )
    }

    fn build(
        quote: Arc<dyn Quote>,
        terms: BasisSwapTerms,
        legs: [BasisLeg; 2],
        frequencies: [Period; 2],
        basis_leg: Size,
        evaluation_date: Date,
    ) -> Result<Self> {
        let bootstrapped_leg = terms.bootstrapped_leg();
        ql_require!(
            !legs[bootstrapped_leg].has_stub_selection(),
            "stub index conventions are not supported on the leg whose forecast curve is being \
             bootstrapped"
        );
        let earliest_date = terms.earliest_date(evaluation_date)?;
        let [base, other] = legs;
        let base_schedule = terms.schedule(earliest_date, frequencies[BASE])?;
        let other_schedule = terms.schedule(earliest_date, frequencies[OTHER])?;
        let maturity_date = base_schedule.end_date()?.max(other_schedule.end_date()?);
        let mut latest_relevant_date = maturity_date;
        let mut coupons = |leg: &BasisLeg, schedule: &Schedule| -> Result<Leg> {
            let coupons = leg.coupons(schedule, terms.payment_lag, evaluation_date)?;
            latest_relevant_date = latest_relevant_date.max(leg.last_fixing_end(&coupons)?);
            if let Some(last) = coupons.last() {
                latest_relevant_date = latest_relevant_date.max(last.date());
            }
            Ok(coupons)
        };
        let swap = Swap::new(
            coupons(&base, &base_schedule)?,
            coupons(&other, &other_schedule)?,
        );
        let (bootstrapped, bootstrapped_schedule) = if bootstrapped_leg == BASE {
            (base, base_schedule)
        } else {
            (other, other_schedule)
        };
        Ok(Self {
            quote,
            terms,
            evaluation_date,
            bootstrapped,
            bootstrapped_schedule,
            basis_leg,
            swap,
            earliest_date,
            maturity_date,
            latest_relevant_date,
        })
    }

    /// The helper's swap without basis, paying the base leg. Its indices
    /// forecast on their own curves, not on the one being bootstrapped.
    pub const fn swap(&self) -> &Swap {
        &self.swap
    }

    /// The terms.
    pub const fn terms(&self) -> &BasisSwapTerms {
        &self.terms
    }
}

impl BootstrapHelper<dyn YieldTermStructure> for BasisSwapRateHelper {
    fn quote(&self) -> Result<Real> {
        self.quote.value()
    }

    /// The basis making the swap worth zero when the bootstrapped leg
    /// forecasts on `ts`.
    fn implied_quote(&self, ts: &dyn YieldTermStructure) -> Result<Real> {
        let curve = curve_snapshot(ts)?;
        let bootstrapped = self.bootstrapped.forecasting_on(&curve).coupons(
            &self.bootstrapped_schedule,
            self.terms.payment_lag,
            self.evaluation_date,
        )?;
        let swap = if self.terms.bootstrap_base_curve {
            Swap::new(bootstrapped, self.swap.leg(OTHER)?.clone())
        } else {
            Swap::new(self.swap.leg(BASE)?.clone(), bootstrapped)
        };
        let discount = self.terms.discount_curve.clone().unwrap_or(curve);
        let results =
            DiscountingSwapEngine::new(discount, self.evaluation_date).calculate(&swap)?;
        Ok(-results.value / results.leg_bps(self.basis_leg)? * BASIS_POINT)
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
        self.latest_relevant_date
    }
}
