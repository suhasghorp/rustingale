//! Constant-maturity swap builder (`ql/instruments/makecms.{hpp,cpp}`).

use std::sync::Arc;

use rustingale_cashflows::{CmsCouponPricer, CmsLeg, IborLeg, set_coupon_pricer};
use rustingale_core::{QlError, Real, Result, Spread};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex, SwapIndex};
use rustingale_instruments::{PricingEngine, Swap};
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::daycounters::Actual360;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
    TimeUnit,
};

use super::DiscountingSwapEngine;

/// Builds a swap of a CMS leg against an Ibor leg (`QuantLib::MakeCms`).
///
/// The evaluation date stands in for C++'s global one: the swap starts on
/// the spot date after it, plus the forward start, unless an effective
/// date is given. C++ attaches a discounting engine on the swap index's
/// forwarding curve (or the curve given); [`Self::pricing_engine`] builds
/// that engine. The swap pays the CMS leg unless [`Self::receive_cms`].
#[derive(Clone)]
pub struct MakeCms {
    swap_tenor: Period,
    swap_index: Arc<SwapIndex>,
    ibor_index: Arc<IborIndex>,
    evaluation_date: Date,
    ibor_spread: Spread,
    use_atm_spread: bool,
    forward_start: Period,
    effective_date: Option<Date>,
    pay_cms: bool,
    nominal: Real,
    cms: LegConventions,
    float: LegConventions,
    discount_curve: Option<Arc<dyn YieldTermStructure>>,
    coupon_pricer: Option<Arc<dyn CmsCouponPricer>>,
}

impl std::fmt::Debug for MakeCms {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MakeCms")
            .field("swap_tenor", &self.swap_tenor)
            .field("evaluation_date", &self.evaluation_date)
            .field("forward_start", &self.forward_start)
            .field("pay_cms", &self.pay_cms)
            .finish_non_exhaustive()
    }
}

/// The schedule and coupon conventions of one leg.
#[derive(Debug, Clone)]
struct LegConventions {
    tenor: Period,
    calendar: Calendar,
    convention: BusinessDayConvention,
    termination_date_convention: BusinessDayConvention,
    rule: DateGenerationRule,
    end_of_month: bool,
    first_date: Option<Date>,
    next_to_last_date: Option<Date>,
    day_count: DayCounter,
}

impl LegConventions {
    fn schedule(&self, start: Date, end: Date) -> Result<Schedule> {
        Schedule::new(
            start,
            end,
            self.tenor,
            self.calendar.clone(),
            self.convention,
            self.termination_date_convention,
            self.rule,
            self.end_of_month,
            self.first_date,
            self.next_to_last_date,
        )
    }
}

macro_rules! leg_setter {
    ($(#[$doc:meta])* $name:ident, $leg:ident.$field:ident: $ty:ty) => {
        $(#[$doc])*
        #[must_use]
        pub fn $name(mut self, value: $ty) -> Self {
            self.$leg.$field = value.into();
            self
        }
    };
}

impl MakeCms {
    /// A `swap_tenor` swap of `swap_index` fixings against `ibor_index`
    /// (the swap index's own Ibor index if `None`), with C++'s defaults:
    /// quarterly Actual/360 CMS coupons, the Ibor index's tenor and
    /// conventions on the floating leg, a nominal of 1 and no spreads.
    pub fn new(
        swap_tenor: Period,
        swap_index: Arc<SwapIndex>,
        ibor_index: Option<Arc<IborIndex>>,
        evaluation_date: Date,
    ) -> Self {
        let ibor_index = ibor_index.unwrap_or_else(|| Arc::new(swap_index.ibor_index().clone()));
        let convention = ibor_index.business_day_convention();
        let float = LegConventions {
            tenor: ibor_index.tenor(),
            calendar: ibor_index.fixing_calendar(),
            convention,
            termination_date_convention: convention,
            rule: DateGenerationRule::Backward,
            end_of_month: false,
            first_date: None,
            next_to_last_date: None,
            day_count: ibor_index.day_counter().clone(),
        };
        let cms = LegConventions {
            tenor: Period::new(3, TimeUnit::Months),
            calendar: swap_index.fixing_calendar(),
            convention: BusinessDayConvention::ModifiedFollowing,
            termination_date_convention: BusinessDayConvention::ModifiedFollowing,
            rule: DateGenerationRule::Backward,
            end_of_month: false,
            first_date: None,
            next_to_last_date: None,
            day_count: DayCounter::new(Actual360::new()),
        };
        Self {
            swap_tenor,
            cms,
            float,
            swap_index,
            ibor_index,
            evaluation_date,
            ibor_spread: 0.0,
            use_atm_spread: false,
            forward_start: Period::new(0, TimeUnit::Days),
            effective_date: None,
            pay_cms: true,
            nominal: 1.0,
            discount_curve: None,
            coupon_pricer: None,
        }
    }

    /// Receive (`true`) or pay (`false`) the CMS leg.
    #[must_use]
    pub const fn receive_cms(mut self, flag: bool) -> Self {
        self.pay_cms = !flag;
        self
    }

    setter!(
        /// Notional of both legs.
        with_nominal, nominal: Real
    );
    setter!(
        /// Spread on the Ibor leg.
        with_ibor_spread, ibor_spread: Spread
    );
    setter!(
        /// Start the swap this long after the spot date.
        with_forward_start, forward_start: Period
    );
    setter!(
        /// The start date, instead of the spot date plus the forward start.
        with_effective_date, effective_date: Date
    );
    leg_setter!(
        /// Tenor of the CMS coupons.
        with_cms_leg_tenor, cms.tenor: Period
    );
    leg_setter!(
        /// Calendar of the CMS schedule.
        with_cms_leg_calendar, cms.calendar: Calendar
    );
    leg_setter!(
        /// Convention of the CMS schedule and payments.
        with_cms_leg_convention, cms.convention: BusinessDayConvention
    );
    leg_setter!(
        /// Termination-date convention of the CMS schedule.
        with_cms_leg_termination_date_convention, cms.termination_date_convention: BusinessDayConvention
    );
    leg_setter!(
        /// Date-generation rule of the CMS schedule.
        with_cms_leg_rule, cms.rule: DateGenerationRule
    );
    leg_setter!(
        /// End-of-month rule of the CMS schedule.
        with_cms_leg_end_of_month, cms.end_of_month: bool
    );
    leg_setter!(
        /// First date of the CMS schedule.
        with_cms_leg_first_date, cms.first_date: Date
    );
    leg_setter!(
        /// Next-to-last date of the CMS schedule.
        with_cms_leg_next_to_last_date, cms.next_to_last_date: Date
    );
    leg_setter!(
        /// Day counter of the CMS coupons.
        with_cms_leg_day_count, cms.day_count: DayCounter
    );
    leg_setter!(
        /// Tenor of the Ibor coupons.
        with_floating_leg_tenor, float.tenor: Period
    );
    leg_setter!(
        /// Calendar of the Ibor schedule.
        with_floating_leg_calendar, float.calendar: Calendar
    );
    leg_setter!(
        /// Convention of the Ibor schedule and payments.
        with_floating_leg_convention, float.convention: BusinessDayConvention
    );
    leg_setter!(
        /// Termination-date convention of the Ibor schedule.
        with_floating_leg_termination_date_convention, float.termination_date_convention: BusinessDayConvention
    );
    leg_setter!(
        /// Date-generation rule of the Ibor schedule.
        with_floating_leg_rule, float.rule: DateGenerationRule
    );
    leg_setter!(
        /// End-of-month rule of the Ibor schedule.
        with_floating_leg_end_of_month, float.end_of_month: bool
    );
    leg_setter!(
        /// First date of the Ibor schedule.
        with_floating_leg_first_date, float.first_date: Date
    );
    leg_setter!(
        /// Next-to-last date of the Ibor schedule.
        with_floating_leg_next_to_last_date, float.next_to_last_date: Date
    );
    leg_setter!(
        /// Day counter of the Ibor coupons.
        with_floating_leg_day_count, float.day_count: DayCounter
    );
    setter!(
        /// Set the Ibor spread that makes the swap worth zero (needs a
        /// coupon pricer).
        with_atm_spread, use_atm_spread: bool
    );
    setter!(
        /// The discount curve, instead of the swap index's forwarding
        /// curve.
        with_discounting_term_structure, discount_curve: Arc<dyn YieldTermStructure>
    );
    setter!(
        /// The pricer of the CMS coupons.
        with_cms_coupon_pricer, coupon_pricer: Arc<dyn CmsCouponPricer>
    );

    /// The curve C++'s engine discounts on: the one given, or the swap
    /// index's forwarding curve.
    ///
    /// # Errors
    /// Returns an error if neither is available.
    pub fn discounting_term_structure(&self) -> Result<Arc<dyn YieldTermStructure>> {
        self.discount_curve
            .clone()
            .or_else(|| self.swap_index.forwarding_term_structure().cloned())
            .ok_or_else(|| {
                QlError::InvalidArgument(format!(
                    "null term structure set to this instance of {}",
                    self.swap_index.name()
                ))
            })
    }

    /// The engine C++ attaches to the swap.
    ///
    /// # Errors
    /// Returns an error if there is no discount curve.
    pub fn pricing_engine(&self) -> Result<DiscountingSwapEngine> {
        Ok(DiscountingSwapEngine::new(
            self.discounting_term_structure()?,
            self.evaluation_date,
        ))
    }

    /// The swap: the CMS leg first.
    ///
    /// # Errors
    /// Returns an error if a schedule or leg cannot be built, or if the ATM
    /// spread is asked for without a pricer or curves.
    pub fn build(&self) -> Result<Swap> {
        let start = if let Some(date) = self.effective_date {
            date
        } else {
            let reference = self
                .float
                .calendar
                .adjust(self.evaluation_date, BusinessDayConvention::Following);
            let spot = self.float.calendar.advance(
                reference,
                i32::try_from(self.ibor_index.fixing_days()).unwrap_or(i32::MAX),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            spot + self.forward_start
        };
        let termination = start + self.swap_tenor;
        let cms_schedule = self.cms.schedule(start, termination)?;
        let float_schedule = self.float.schedule(start, termination)?;

        // C++ fixes the CMS coupons at unit gearing, no spread, cap or floor.
        let cms_leg = CmsLeg::new(cms_schedule, Arc::clone(&self.swap_index))
            .with_notional(self.nominal)
            .with_payment_day_counter(self.cms.day_count.clone())
            .with_payment_adjustment(self.cms.convention)
            .with_fixing_days(self.swap_index.fixing_days())
            .with_gearing(1.0)
            .with_spread(0.0)
            .build()?;
        if let Some(pricer) = &self.coupon_pricer {
            set_coupon_pricer(&cms_leg, Arc::clone(pricer) as _)?;
        }

        let float_leg = |spread: Spread| {
            IborLeg::new(float_schedule.clone(), Arc::clone(&self.ibor_index))
                .with_notional(self.nominal)
                .with_payment_day_counter(self.float.day_count.clone())
                .with_payment_adjustment(self.float.convention)
                .with_fixing_days(self.ibor_index.fixing_days())
                .with_spread(spread)
                .build()
        };
        let spread = if self.use_atm_spread {
            if self.ibor_index.forwarding_term_structure().is_none() {
                return Err(QlError::InvalidArgument(format!(
                    "null term structure set to this instance of {}",
                    self.ibor_index.name()
                )));
            }
            if self.swap_index.forwarding_term_structure().is_none() {
                return Err(QlError::InvalidArgument(format!(
                    "null term structure set to this instance of {}",
                    self.swap_index.name()
                )));
            }
            if self.coupon_pricer.is_none() {
                return Err(QlError::InvalidArgument(
                    "no CmsCouponPricer set (yet)".into(),
                ));
            }
            let temp = Swap::new(cms_leg.clone(), float_leg(0.0)?);
            let results = self.pricing_engine()?.calculate(&temp)?;
            -(results.leg_npv(0)? + results.leg_npv(1)?) / results.leg_bps(1)? * 1e-4
        } else {
            self.ibor_spread
        };
        let float_leg = float_leg(spread)?;
        Ok(if self.pay_cms {
            Swap::new(cms_leg, float_leg)
        } else {
            Swap::new(float_leg, cms_leg)
        })
    }
}
