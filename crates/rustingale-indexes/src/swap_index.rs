//! Swap-rate and overnight indexed swap-rate indexes matching
//! `ql/indexes/swapindex.{hpp,cpp}` without circular dependencies on
//! `ql-instruments`.

use crate::fixing_history::FixingHistory;
use crate::ibor_index::{IborIndex, OvernightIndex};
use crate::index::Index;
use crate::interest_rate_index::{
    InterestRateIndex, InterestRateIndexHeader, RateAveragingType, resolve_interest_rate_fixing,
};
use rustingale_core::{Integer, Natural, QlError, Rate, Real, Result};
use rustingale_currencies::Currency;
use rustingale_termstructures::YieldTermStructure;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DateGenerationRule, DayCounter, Period, Schedule,
    TimeUnit, allows_end_of_month,
};
use std::sync::Arc;

/// Base class for swap-rate indexes (`QuantLib::SwapIndex`).
///
/// Computes swap maturity dates and forward par swap rates directly from
/// [`Schedule`] and [`YieldTermStructure`] discount factors matching QuantLib's
/// `MakeVanillaSwap` + `DiscountingSwapEngine` conventions.
#[derive(Clone)]
pub struct SwapIndex {
    header: InterestRateIndexHeader,
    ibor_index: IborIndex,
    fixed_leg_tenor: Period,
    fixed_leg_convention: BusinessDayConvention,
    exogenous_discount: bool,
    discount: Option<Arc<dyn YieldTermStructure>>,
    fixing_history: FixingHistory,
}

impl std::fmt::Debug for SwapIndex {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SwapIndex")
            .field("name", &self.header.name)
            .field("tenor", &self.header.tenor)
            .field("fixed_leg_tenor", &self.fixed_leg_tenor)
            .field("exogenous_discount", &self.exogenous_discount)
            .field("has_discount_ts", &self.discount.is_some())
            .finish_non_exhaustive()
    }
}

impl SwapIndex {
    /// Creates a `SwapIndex` discounting with the `ibor_index` forwarding curve.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        fixed_leg_tenor: Period,
        fixed_leg_convention: BusinessDayConvention,
        fixed_leg_day_counter: DayCounter,
        ibor_index: impl Into<IborIndex>,
    ) -> Self {
        Self {
            header: InterestRateIndexHeader::new(
                family_name,
                tenor,
                settlement_days,
                currency,
                fixing_calendar,
                fixed_leg_day_counter,
            ),
            ibor_index: ibor_index.into(),
            fixed_leg_tenor,
            fixed_leg_convention,
            exogenous_discount: false,
            discount: None,
            fixing_history: FixingHistory::new(),
        }
    }

    /// Creates a `SwapIndex` with an exogenous discounting [`YieldTermStructure`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn with_discounting(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        fixing_calendar: Calendar,
        fixed_leg_tenor: Period,
        fixed_leg_convention: BusinessDayConvention,
        fixed_leg_day_counter: DayCounter,
        ibor_index: impl Into<IborIndex>,
        discount: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            header: InterestRateIndexHeader::new(
                family_name,
                tenor,
                settlement_days,
                currency,
                fixing_calendar,
                fixed_leg_day_counter,
            ),
            ibor_index: ibor_index.into(),
            fixed_leg_tenor,
            fixed_leg_convention,
            exogenous_discount: true,
            discount,
            fixing_history: FixingHistory::new(),
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.fixing_history = fixing_history;
        self
    }

    /// Returns the fixed-leg payment tenor.
    #[inline]
    pub const fn fixed_leg_tenor(&self) -> Period {
        self.fixed_leg_tenor
    }

    /// Returns the fixed-leg business-day convention.
    #[inline]
    pub const fn fixed_leg_convention(&self) -> BusinessDayConvention {
        self.fixed_leg_convention
    }

    /// Returns a reference to the underlying [`IborIndex`].
    #[inline]
    pub const fn ibor_index(&self) -> &IborIndex {
        &self.ibor_index
    }

    /// Returns the forwarding curve attached to the underlying [`IborIndex`].
    #[inline]
    pub fn forwarding_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.ibor_index.forwarding_term_structure()
    }

    /// Returns the exogenous discounting curve, if set.
    #[inline]
    pub fn discounting_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.discount.as_ref()
    }

    /// Returns `true` if an exogenous discounting curve is used.
    #[inline]
    pub const fn exogenous_discount(&self) -> bool {
        self.exogenous_discount
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        Self {
            header: self.header.clone(),
            ibor_index: self.ibor_index.clone_with_forwarding(forwarding),
            fixed_leg_tenor: self.fixed_leg_tenor,
            fixed_leg_convention: self.fixed_leg_convention,
            exogenous_discount: self.exogenous_discount,
            discount: self.discount.clone(),
            fixing_history: self.fixing_history.clone(),
        }
    }

    /// Returns a clone linked to different forwarding and discounting curves.
    pub fn clone_with_curves(
        &self,
        forwarding: Option<Arc<dyn YieldTermStructure>>,
        discounting: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            header: self.header.clone(),
            ibor_index: self.ibor_index.clone_with_forwarding(forwarding),
            fixed_leg_tenor: self.fixed_leg_tenor,
            fixed_leg_convention: self.fixed_leg_convention,
            exogenous_discount: true,
            discount: discounting,
            fixing_history: self.fixing_history.clone(),
        }
    }

    /// Returns a clone with a different swap `tenor`.
    pub fn clone_with_tenor(&self, tenor: Period) -> Self {
        Self {
            header: InterestRateIndexHeader::new(
                &self.header.family_name,
                tenor,
                self.header.fixing_days,
                self.header.currency.clone(),
                self.header.fixing_calendar.clone(),
                self.header.day_counter.clone(),
            ),
            ibor_index: self.ibor_index.clone(),
            fixed_leg_tenor: self.fixed_leg_tenor,
            fixed_leg_convention: self.fixed_leg_convention,
            exogenous_discount: self.exogenous_discount,
            discount: self.discount.clone(),
            fixing_history: self.fixing_history.clone(),
        }
    }

    /// Returns the fixed-leg and floating-leg schedules for a swap fixing on `fixing_date`.
    pub fn fixed_and_floating_schedules(&self, fixing_date: Date) -> Result<(Schedule, Schedule)> {
        self.build_schedules(fixing_date)
    }

    fn build_schedules(&self, fixing_date: Date) -> Result<(Schedule, Schedule)> {
        let start_date = self.value_date(fixing_date)?;
        let end_date = start_date.checked_add_period(self.header.tenor)?;

        let fixed_schedule = Schedule::new(
            start_date,
            end_date,
            self.fixed_leg_tenor,
            self.header.fixing_calendar.clone(),
            self.fixed_leg_convention,
            self.fixed_leg_convention,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;

        let float_conv = self.ibor_index.business_day_convention();
        let float_schedule = Schedule::new(
            start_date,
            end_date,
            self.ibor_index.tenor(),
            self.ibor_index.fixing_calendar(),
            float_conv,
            float_conv,
            DateGenerationRule::Backward,
            false,
            None,
            None,
        )?;

        Ok((fixed_schedule, float_schedule))
    }
}

impl Index for SwapIndex {
    fn name(&self) -> String {
        self.header.name.clone()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.header.fixing_calendar.clone()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.header.fixing_calendar.is_business_day(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        &self.fixing_history
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        resolve_interest_rate_fixing(self, fixing_date, eval_date, forecast_todays_fixing, false)
    }
}

impl InterestRateIndex for SwapIndex {
    fn family_name(&self) -> &str {
        &self.header.family_name
    }

    fn tenor(&self) -> Period {
        self.header.tenor
    }

    fn fixing_days(&self) -> Natural {
        self.header.fixing_days
    }

    fn currency(&self) -> &Currency {
        &self.header.currency
    }

    fn day_counter(&self) -> &DayCounter {
        &self.header.day_counter
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        let fix_date = self.fixing_date(value_date)?;
        let start_date = self.value_date(fix_date)?;
        let end_date = start_date.checked_add_period(self.header.tenor)?;
        let pay_conv = self.ibor_index.business_day_convention();

        let fixed_cal = &self.header.fixing_calendar;
        let fixed_term = fixed_cal.adjust(end_date, self.fixed_leg_convention);
        let fixed_end = fixed_cal.adjust(fixed_term, pay_conv);

        let float_cal = self.ibor_index.fixing_calendar();
        let float_term = float_cal.adjust(end_date, pay_conv);
        let float_end = float_cal.adjust(float_term, pay_conv);

        Ok(fixed_end.max(float_end))
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        let fwd_ts = self.ibor_index.forwarding_term_structure().ok_or_else(|| {
            QlError::MissingData(format!(
                "null term structure set to this instance of {}",
                self.ibor_index.name()
            ))
        })?;
        let disc = if self.exogenous_discount {
            self.discount.as_ref().ok_or_else(|| {
                QlError::MissingData(format!(
                    "discounting term structure handle is empty for {}",
                    self.header.name
                ))
            })?
        } else {
            fwd_ts
        };
        let ref_date = disc.reference_date();
        let (fixed_sched, float_sched) = self.build_schedules(fixing_date)?;
        let pay_conv = self.ibor_index.business_day_convention();

        let fixed_dates = fixed_sched.dates();
        let mut fixed_annuity = 0.0;
        for w in fixed_dates.windows(2) {
            let (d1, d2) = (w[0], w[1]);
            let pay_date = fixed_sched.calendar().adjust(d2, pay_conv);
            if pay_date > ref_date {
                let tau = self.header.day_counter.year_fraction(d1, d2);
                fixed_annuity += tau * disc.discount(pay_date, false)?;
            }
        }
        if fixed_annuity == 0.0 {
            return Err(QlError::InvalidOperation(format!(
                "zero fixed leg annuity for {} at {fixing_date}",
                self.header.name
            )));
        }

        let float_dates = float_sched.dates();
        let ibor_cal = self.ibor_index.fixing_calendar();
        let ibor_fixing_days = self.ibor_index.fixing_days() as Integer;
        let ibor_dc = self.ibor_index.day_counter();
        let mut float_npv = 0.0;
        for w in float_dates.windows(2) {
            let (d1, d2) = (w[0], w[1]);
            let pay_date = float_sched.calendar().adjust(d2, pay_conv);
            if pay_date > ref_date {
                let f_date = self.ibor_index.fixing_date(d1)?;
                let val_date = ibor_cal.advance(
                    f_date,
                    ibor_fixing_days,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                let next_f_date = ibor_cal.advance(
                    d2,
                    -ibor_fixing_days,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                let end_est = ibor_cal.advance(
                    next_f_date,
                    ibor_fixing_days,
                    TimeUnit::Days,
                    BusinessDayConvention::Following,
                    false,
                )?;
                let fixing_end_date = end_est.max(val_date.checked_add_days(1)?);
                let spanning_time = ibor_dc.year_fraction(val_date, fixing_end_date);
                let fwd = match f_date.cmp(&ref_date) {
                    std::cmp::Ordering::Less => {
                        self.ibor_index.past_fixing(f_date)?.ok_or_else(|| {
                            QlError::MissingData(format!(
                                "Missing {} fixing for {f_date}",
                                self.ibor_index.name()
                            ))
                        })?
                    }
                    std::cmp::Ordering::Equal => match self.ibor_index.past_fixing(f_date)? {
                        Some(past) => past,
                        None => self.ibor_index.forecast_fixing_for_dates(
                            val_date,
                            fixing_end_date,
                            spanning_time,
                        )?,
                    },
                    std::cmp::Ordering::Greater => self.ibor_index.forecast_fixing_for_dates(
                        val_date,
                        fixing_end_date,
                        spanning_time,
                    )?,
                };
                let accrual = ibor_dc.year_fraction(d1, d2);
                float_npv += fwd * accrual * disc.discount(pay_date, false)?;
            }
        }

        Ok(float_npv / fixed_annuity)
    }
}

/// Overnight indexed swap-rate index (`QuantLib::OvernightIndexedSwapIndex`).
#[derive(Debug, Clone)]
pub struct OvernightIndexedSwapIndex {
    base: SwapIndex,
    overnight_index: OvernightIndex,
    telescopic_value_dates: bool,
    averaging_method: RateAveragingType,
}

impl OvernightIndexedSwapIndex {
    /// Creates an `OvernightIndexedSwapIndex`.
    pub fn new(
        family_name: impl Into<String>,
        tenor: Period,
        settlement_days: Natural,
        currency: Currency,
        overnight_index: impl Into<OvernightIndex>,
        telescopic_value_dates: bool,
        averaging_method: RateAveragingType,
    ) -> Self {
        let overnight_index = overnight_index.into();
        let cal = overnight_index.fixing_calendar();
        let dc = overnight_index.day_counter().clone();
        let base = SwapIndex::new(
            family_name,
            tenor,
            settlement_days,
            currency,
            cal,
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::ModifiedFollowing,
            dc,
            overnight_index.clone(),
        );
        Self {
            base,
            overnight_index,
            telescopic_value_dates,
            averaging_method,
        }
    }

    /// Attaches a shared [`FixingHistory`] to this index.
    pub fn with_fixing_history(mut self, fixing_history: FixingHistory) -> Self {
        self.base = self.base.with_fixing_history(fixing_history);
        self
    }

    /// Returns a reference to the underlying [`OvernightIndex`].
    #[inline]
    pub const fn overnight_index(&self) -> &OvernightIndex {
        &self.overnight_index
    }

    /// Returns `true` if telescopic value-date optimization is enabled.
    #[inline]
    pub const fn telescopic_value_dates(&self) -> bool {
        self.telescopic_value_dates
    }

    /// Returns the rate-averaging convention.
    #[inline]
    pub const fn averaging_method(&self) -> RateAveragingType {
        self.averaging_method
    }

    /// Returns the forwarding curve attached to the underlying [`OvernightIndex`].
    #[inline]
    pub fn forwarding_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.overnight_index.forwarding_term_structure()
    }

    /// Returns a clone linked to a different forwarding curve.
    pub fn clone_with_forwarding(&self, forwarding: Option<Arc<dyn YieldTermStructure>>) -> Self {
        let new_on = self.overnight_index.clone_with_forwarding(forwarding);
        let base = SwapIndex::new(
            self.base.family_name(),
            self.base.tenor(),
            self.base.fixing_days(),
            self.base.currency().clone(),
            new_on.fixing_calendar(),
            Period::new(1, TimeUnit::Years),
            BusinessDayConvention::ModifiedFollowing,
            new_on.day_counter().clone(),
            new_on.clone(),
        )
        .with_fixing_history(self.base.fixing_history().clone());
        Self {
            base,
            overnight_index: new_on,
            telescopic_value_dates: self.telescopic_value_dates,
            averaging_method: self.averaging_method,
        }
    }

    fn resolve_ois_past_fixing(&self, f_date: Date, ref_date: Date) -> Result<Option<Rate>> {
        match f_date.cmp(&ref_date) {
            std::cmp::Ordering::Less => {
                let past = self.overnight_index.past_fixing(f_date)?.ok_or_else(|| {
                    QlError::MissingData(format!(
                        "Missing {} fixing for {f_date}",
                        self.overnight_index.name()
                    ))
                })?;
                Ok(Some(past))
            }
            std::cmp::Ordering::Equal => self.overnight_index.past_fixing(f_date),
            std::cmp::Ordering::Greater => Ok(None),
        }
    }

    fn overnight_coupon_amount(
        &self,
        d1: Date,
        d2: Date,
        ref_date: Date,
        cal: &Calendar,
        curve: &Arc<dyn YieldTermStructure>,
    ) -> Result<Real> {
        let dc = self.overnight_index.day_counter();
        let value_dates = cal.business_day_list(
            cal.adjust(d1, BusinessDayConvention::Preceding),
            cal.adjust(d2, BusinessDayConvention::Following),
        );
        if value_dates.len() < 2 {
            return Err(QlError::InvalidOperation("degenerate OIS schedule".into()));
        }
        let n = value_dates.len() - 1;
        let mut interest_dates = value_dates.clone();
        interest_dates[0] = d1;
        interest_dates[n] = d2;

        let fixing_days = self.overnight_index.fixing_days() as Integer;
        let mut i = 0;

        match self.averaging_method {
            RateAveragingType::Compound => {
                let mut compound_factor = 1.0;
                while i < n {
                    let f_date = if fixing_days == 0 {
                        value_dates[i]
                    } else {
                        cal.advance(
                            value_dates[i],
                            -fixing_days,
                            TimeUnit::Days,
                            BusinessDayConvention::Following,
                            false,
                        )?
                    };
                    let Some(past) = self.resolve_ois_past_fixing(f_date, ref_date)? else {
                        break;
                    };
                    let dt = dc.year_fraction(interest_dates[i], interest_dates[i + 1]);
                    compound_factor *= 1.0 + past * dt;
                    i += 1;
                }
                if i < n {
                    let telescopic_start = if i == 0 && value_dates[0] < interest_dates[0] {
                        let dt0 = dc.year_fraction(interest_dates[0], interest_dates[1]);
                        let f0 = self
                            .overnight_index
                            .fixing(value_dates[0], ref_date, false)?;
                        compound_factor *= 1.0 + f0 * dt0;
                        1
                    } else {
                        i
                    };
                    if telescopic_start < n {
                        let d_start = curve.discount(value_dates[telescopic_start], false)?;
                        let d_end = curve.discount(value_dates[n], false)?;
                        compound_factor *= d_start / d_end;
                    }
                }
                Ok(compound_factor - 1.0)
            }
            RateAveragingType::Simple => {
                let mut accum = 0.0;
                while i < n {
                    let f_date = if fixing_days == 0 {
                        value_dates[i]
                    } else {
                        cal.advance(
                            value_dates[i],
                            -fixing_days,
                            TimeUnit::Days,
                            BusinessDayConvention::Following,
                            false,
                        )?
                    };
                    let Some(past) = self.resolve_ois_past_fixing(f_date, ref_date)? else {
                        break;
                    };
                    let dt = dc.year_fraction(interest_dates[i], interest_dates[i + 1]);
                    accum += past * dt;
                    i += 1;
                }
                if i < n {
                    let d_start = curve.discount(value_dates[i], false)?;
                    let d_end = curve.discount(value_dates[n], false)?;
                    accum += (d_start / d_end).ln();
                }
                Ok(accum)
            }
        }
    }

    fn build_ois_schedule(&self, fixing_date: Date) -> Result<Schedule> {
        let start_date = self.value_date(fixing_date)?;
        let cal = self.overnight_index.fixing_calendar();
        let eom = cal.is_end_of_month(start_date);
        let mut end_date = start_date.checked_add_period(self.base.tenor())?;
        if eom && allows_end_of_month(self.base.tenor()) && cal.is_end_of_month(start_date) {
            end_date = cal.end_of_month(end_date);
        }
        Schedule::new(
            start_date,
            end_date,
            Period::new(1, TimeUnit::Years),
            cal,
            BusinessDayConvention::ModifiedFollowing,
            BusinessDayConvention::ModifiedFollowing,
            DateGenerationRule::Backward,
            eom,
            None,
            None,
        )
    }
}

impl Index for OvernightIndexedSwapIndex {
    fn name(&self) -> String {
        self.base.name()
    }

    fn fixing_calendar(&self) -> Calendar {
        self.base.fixing_calendar()
    }

    fn is_valid_fixing_date(&self, fixing_date: Date) -> bool {
        self.base.is_valid_fixing_date(fixing_date)
    }

    fn fixing_history(&self) -> &FixingHistory {
        self.base.fixing_history()
    }

    fn fixing(
        &self,
        fixing_date: Date,
        eval_date: Date,
        forecast_todays_fixing: bool,
    ) -> Result<Real> {
        resolve_interest_rate_fixing(self, fixing_date, eval_date, forecast_todays_fixing, false)
    }
}

impl InterestRateIndex for OvernightIndexedSwapIndex {
    fn family_name(&self) -> &str {
        self.base.family_name()
    }

    fn tenor(&self) -> Period {
        self.base.tenor()
    }

    fn fixing_days(&self) -> Natural {
        self.base.fixing_days()
    }

    fn currency(&self) -> &Currency {
        self.base.currency()
    }

    fn day_counter(&self) -> &DayCounter {
        self.base.day_counter()
    }

    fn maturity_date(&self, value_date: Date) -> Result<Date> {
        let fix_date = self.fixing_date(value_date)?;
        let sched = self.build_ois_schedule(fix_date)?;
        Ok(sched
            .calendar()
            .adjust(sched.end_date()?, BusinessDayConvention::Following))
    }

    fn forecast_fixing(&self, fixing_date: Date) -> Result<Rate> {
        let curve = self
            .overnight_index
            .forwarding_term_structure()
            .ok_or_else(|| {
                QlError::MissingData(format!(
                    "null term structure set to this instance of {}",
                    self.overnight_index.name()
                ))
            })?;
        let ref_date = curve.reference_date();
        let sched = self.build_ois_schedule(fixing_date)?;
        let cal = sched.calendar();
        let dates = sched.dates();

        let mut fixed_annuity = 0.0;
        let mut float_npv = 0.0;

        for w in dates.windows(2) {
            let (d1, d2) = (w[0], w[1]);
            let pay_date = cal.adjust(d2, BusinessDayConvention::Following);
            if pay_date <= ref_date {
                continue;
            }
            let disc_pay = curve.discount(pay_date, false)?;
            let tau = self.day_counter().year_fraction(d1, d2);
            fixed_annuity += tau * disc_pay;

            let amount = self.overnight_coupon_amount(d1, d2, ref_date, cal, curve)?;
            float_npv += amount * disc_pay;
        }

        if fixed_annuity == 0.0 {
            return Err(QlError::InvalidOperation(format!(
                "zero fixed leg annuity for {} at {fixing_date}",
                self.base.family_name()
            )));
        }

        Ok(float_npv / fixed_annuity)
    }
}

/// The ATM strikes and swap lengths of a swaption volatility cube, from a
/// pair of swap indexes (the `swapIndexBase` and `shortSwapIndexBase` of
/// C++'s cube constructors): the short index serves swap tenors up to its
/// own, the other the longer ones, each cloned to the tenor asked for.
#[derive(Debug, Clone)]
pub struct SwapIndexAtmStrikeProvider {
    swap_index_base: SwapIndex,
    short_swap_index_base: SwapIndex,
}

impl SwapIndexAtmStrikeProvider {
    /// The provider on `swap_index_base` and `short_swap_index_base`.
    pub const fn new(swap_index_base: SwapIndex, short_swap_index_base: SwapIndex) -> Self {
        Self {
            swap_index_base,
            short_swap_index_base,
        }
    }

    fn index(&self, swap_tenor: Period) -> SwapIndex {
        if swap_tenor > self.short_swap_index_base.tenor() {
            self.swap_index_base.clone_with_tenor(swap_tenor)
        } else {
            self.short_swap_index_base.clone_with_tenor(swap_tenor)
        }
    }
}

impl rustingale_termstructures::SwaptionAtmStrikeProvider for SwapIndexAtmStrikeProvider {
    fn atm_strike(&self, option_date: Date, swap_tenor: Period) -> Result<Rate> {
        self.index(swap_tenor).forecast_fixing(option_date)
    }

    /// The swap's length in years, rounded to whole months (C++
    /// `SwaptionVolatilityDiscrete::swapLength` on the index's dates).
    fn swap_length(&self, option_date: Date, swap_tenor: Period) -> Result<rustingale_core::Time> {
        let index = self.index(swap_tenor);
        let start = index.value_date(option_date)?;
        let end = index.maturity_date(start)?;
        let months =
            rustingale_core::Rounding::closest(0).round(Real::from(end - start) / 365.25 * 12.0);
        Ok(months / 12.0)
    }

    fn short_swap_tenor(&self) -> Period {
        self.short_swap_index_base.tenor()
    }

    fn adjust_option_date(&self, option_date: Date, swap_tenor: Period) -> Date {
        self.index(swap_tenor)
            .fixing_calendar()
            .adjust(option_date, BusinessDayConvention::Following)
    }
}
