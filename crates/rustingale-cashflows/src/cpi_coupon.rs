//! CPI coupons, CPI cash flows, leg builder, and pricer
//! (C++ `ql/cashflows/cpicoupon.hpp`, `cpicouponpricer.hpp`, and `zeroinflationcashflow.hpp`).

use std::any::Any;
use std::sync::Arc;

use rustingale_core::{Natural, QlError, Rate, Real, Result, Spread, ql_require};
use rustingale_indexes::{Cpi, CpiInterpolationType, InflationIndex, ZeroInflationIndex};
use rustingale_termstructures::{CPIVolatilitySurface, YieldTermStructure};
use rustingale_time::calendars::null_calendar::NullCalendar;
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Frequency, Period, Schedule, TimeUnit,
};

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{schedule_ref_dates, vec_get};
use crate::coupon::Coupon;
use crate::inflation_coupon::{InflationCoupon, InflationCouponHeader, InflationCouponPricer};

/// Pricer for [`CPICoupon`] (C++ `CPICouponPricer`).
#[derive(Clone, Default)]
pub struct CPICouponPricer {
    caplet_vol: Option<Arc<dyn CPIVolatilitySurface>>,
    nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
}

impl std::fmt::Debug for CPICouponPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CPICouponPricer")
            .field("has_caplet_vol", &self.caplet_vol.is_some())
            .field("has_nominal_ts", &self.nominal_term_structure.is_some())
            .finish()
    }
}

impl CPICouponPricer {
    /// Create a new [`CPICouponPricer`].
    pub fn new(
        caplet_vol: Option<Arc<dyn CPIVolatilitySurface>>,
        nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self {
            caplet_vol,
            nominal_term_structure,
        }
    }

    /// Return the CPI caplet volatility surface, if set.
    pub fn caplet_volatility(&self) -> Option<&Arc<dyn CPIVolatilitySurface>> {
        self.caplet_vol.as_ref()
    }

    /// Return the nominal discount curve, if set.
    pub fn nominal_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.nominal_term_structure.as_ref()
    }

    fn discount(&self, cpi_coupon: &CPICoupon) -> Result<Real> {
        let ts = self.nominal_term_structure.as_ref().ok_or_else(|| {
            QlError::MissingData("nominal term structure not set on CPICouponPricer".into())
        })?;
        let payment_date = cpi_coupon.date();
        if payment_date > ts.reference_date() {
            ts.discount(payment_date, false)
        } else {
            Ok(1.0)
        }
    }
}

impl InflationCouponPricer for CPICouponPricer {
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real> {
        let cpi = coupon
            .as_any()
            .downcast_ref::<CPICoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CPICoupon expected".into()))?;
        let discount = self.discount(cpi)?;
        Ok(self.swaplet_rate(coupon, eval_date)? * cpi.accrual_period() * discount)
    }

    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate> {
        let cpi = coupon
            .as_any()
            .downcast_ref::<CPICoupon>()
            .ok_or_else(|| QlError::InvalidArgument("CPICoupon expected".into()))?;
        let base_cpi = cpi.base_cpi_effective(eval_date)?;
        ql_require!(base_cpi > 0.0, "baseCPI must be positive");
        let index_fixing = cpi.index_fixing(eval_date)?;
        Ok(cpi.fixed_rate() * (index_fixing / base_cpi))
    }

    fn caplet_price(
        &self,
        _coupon: &dyn InflationCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "CPICouponPricer::caplet_price is not implemented (use swaplet)".into(),
        ))
    }

    fn caplet_rate(
        &self,
        _coupon: &dyn InflationCoupon,
        _effective_cap: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "CPICouponPricer::caplet_rate is not implemented (use swaplet)".into(),
        ))
    }

    fn floorlet_price(
        &self,
        _coupon: &dyn InflationCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Real> {
        Err(QlError::InvalidOperation(
            "CPICouponPricer::floorlet_price is not implemented (use swaplet)".into(),
        ))
    }

    fn floorlet_rate(
        &self,
        _coupon: &dyn InflationCoupon,
        _effective_floor: Rate,
        _eval_date: Date,
    ) -> Result<Rate> {
        Err(QlError::InvalidOperation(
            "CPICouponPricer::floorlet_rate is not implemented (use swaplet)".into(),
        ))
    }

    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        ql_require!(coupon.as_any().is::<CPICoupon>(), "CPICoupon expected");
        Ok(())
    }
}

/// Coupon paying a fixed rate scaled by the CPI index ratio (C++ `CPICoupon`).
#[derive(Debug)]
pub struct CPICoupon {
    header: InflationCouponHeader,
    base_cpi: Option<Real>,
    fixed_rate: Rate,
    observation_interpolation: CpiInterpolationType,
    cpi_index: Arc<ZeroInflationIndex>,
    base_date: Option<Date>,
}

impl CPICoupon {
    /// Construct a new [`CPICoupon`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ CPI coupon/cashflow constructor"
    )]
    pub fn new(
        base_cpi: Option<Real>,
        base_date: Option<Date>,
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        cpi_index: Arc<ZeroInflationIndex>,
        observation_lag: Period,
        observation_interpolation: CpiInterpolationType,
        day_counter: DayCounter,
        fixed_rate: Rate,
        ref_period_start: Date,
        ref_period_end: Date,
        ex_coupon_date: Option<Date>,
    ) -> Result<Self> {
        ql_require!(
            base_cpi.is_some() || base_date.is_some(),
            "baseCPI or baseDate must be provided"
        );
        if let Some(b) = base_cpi {
            ql_require!(b != 0.0, "baseCPI cannot be zero");
        }
        let header = InflationCouponHeader::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            0,
            observation_lag,
            day_counter,
            ref_period_start,
            ref_period_end,
            ex_coupon_date,
        );
        let coupon = Self {
            header,
            base_cpi,
            fixed_rate,
            observation_interpolation,
            cpi_index,
            base_date,
        };
        coupon.set_pricer(Some(Arc::new(CPICouponPricer::default())))?;
        Ok(coupon)
    }

    /// Return the fixed coupon rate (before CPI scaling).
    pub fn fixed_rate(&self) -> Rate {
        self.fixed_rate
    }

    /// Return the configured base CPI, if explicitly supplied.
    pub fn base_cpi(&self) -> Option<Real> {
        self.base_cpi
    }

    /// Return the configured base date, if any.
    pub fn base_date(&self) -> Option<Date> {
        self.base_date
    }

    /// Return the observation interpolation type.
    pub fn observation_interpolation(&self) -> CpiInterpolationType {
        self.observation_interpolation
    }

    /// Return the underlying [`ZeroInflationIndex`].
    pub fn cpi_index(&self) -> &Arc<ZeroInflationIndex> {
        &self.cpi_index
    }

    /// The index observed at `d` (with the coupon's lag and interpolation)
    /// over the base CPI (`indexRatio`).
    ///
    /// # Errors
    /// Returns an error if either fixing is unavailable.
    pub fn index_ratio(&self, d: Date, eval_date: Date) -> Result<Real> {
        let base = self.base_cpi_effective(eval_date)?;
        let fixing = Cpi::lagged_fixing(
            self.cpi_index.as_ref(),
            d,
            eval_date,
            self.header.observation_lag,
            self.observation_interpolation,
        )?;
        Ok(fixing / base)
    }

    /// Resolve the base CPI value (from explicit `base_cpi` or from `base_date`).
    pub fn base_cpi_effective(&self, eval_date: Date) -> Result<Real> {
        if let Some(b) = self.base_cpi {
            return Ok(b);
        }
        let base_date = self
            .base_date
            .ok_or_else(|| QlError::MissingData("baseCPI and baseDate both unset".into()))?;
        // C++ observes `baseDate + lag` with the coupon's lag, i.e. the
        // index at the base date
        let lag = self.header.observation_lag;
        Cpi::lagged_fixing(
            self.cpi_index.as_ref(),
            base_date.checked_add_period(lag)?,
            eval_date,
            lag,
            self.observation_interpolation,
        )
    }
}

impl CashFlow for CPICoupon {
    fn date(&self) -> Date {
        self.header.coupon.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.header.coupon.ex_coupon_date
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_inflation_coupon(&self) -> Option<&dyn InflationCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for CPICoupon {
    fn nominal(&self) -> Real {
        self.header.coupon.nominal
    }

    fn accrual_start_date(&self) -> Date {
        self.header.coupon.accrual_start_date
    }

    fn accrual_end_date(&self) -> Date {
        self.header.coupon.accrual_end_date
    }

    fn reference_period_start(&self) -> Date {
        self.header.coupon.ref_period_start
    }

    fn reference_period_end(&self) -> Date {
        self.header.coupon.ref_period_end
    }

    fn day_counter(&self) -> &DayCounter {
        &self.header.day_counter
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let p = self
            .pricer()
            .ok_or_else(|| QlError::MissingData("CPICoupon pricer not set".into()))?;
        p.swaplet_rate(self, eval_date)
    }

    /// C++'s `CPICoupon::accruedAmount`: the fixed rate on the index
    /// ratio observed at `d`, over the accrued period.
    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            return Ok(0.0);
        }
        Ok(self.nominal()
            * self.fixed_rate
            * self.index_ratio(d, eval_date)?
            * self.accrued_period(d))
    }
}

impl InflationCoupon for CPICoupon {
    fn observation_lag(&self) -> Period {
        self.header.observation_lag
    }

    fn fixing_days(&self) -> Natural {
        self.header.fixing_days
    }

    fn fixing_date(&self) -> Result<Date> {
        self.header.fixing_date_for(self.cpi_index.as_ref())
    }

    fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        Cpi::lagged_fixing(
            self.cpi_index.as_ref(),
            self.header.coupon.accrual_end_date,
            eval_date,
            self.header.observation_lag,
            self.observation_interpolation,
        )
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn InflationCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            p.check_coupon(self)?;
        }
        if let Ok(mut guard) = self.header.pricer.write() {
            *guard = pricer;
        }
        Ok(())
    }

    fn pricer(&self) -> Option<Arc<dyn InflationCouponPricer>> {
        self.header.pricer.read().ok().and_then(|g| g.clone())
    }

    fn inflation_index(&self) -> &dyn InflationIndex {
        self.cpi_index.as_ref()
    }
}

/// CPI-indexed redemption cash flow (C++ `CPICashFlow`).
#[derive(Debug)]
pub struct CPICashFlow {
    notional: Real,
    index: Arc<ZeroInflationIndex>,
    base_date: Date,
    base_fixing: Option<Real>,
    fixing_date: Date,
    payment_date: Date,
    growth_only: bool,
    interpolation: CpiInterpolationType,
    frequency: Frequency,
}

impl CPICashFlow {
    /// Construct a new [`CPICashFlow`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ CPI coupon/cashflow constructor"
    )]
    pub fn new(
        notional: Real,
        index: Arc<ZeroInflationIndex>,
        base_date: Date,
        fixing_date: Date,
        payment_date: Date,
        growth_only: bool,
        interpolation: CpiInterpolationType,
        frequency: Frequency,
    ) -> Self {
        Self {
            notional,
            index,
            base_date,
            base_fixing: None,
            fixing_date,
            payment_date,
            growth_only,
            interpolation,
            frequency,
        }
    }

    /// Set an explicit base fixing override.
    pub fn with_base_fixing(mut self, base_fixing: Real) -> Self {
        self.base_fixing = Some(base_fixing);
        self
    }

    /// Return the notional.
    pub fn notional(&self) -> Real {
        self.notional
    }

    /// Return the interpolation type.
    pub fn interpolation(&self) -> CpiInterpolationType {
        self.interpolation
    }

    /// Return the frequency.
    pub fn frequency(&self) -> Frequency {
        self.frequency
    }

    /// Return whether only CPI growth is paid.
    pub fn growth_only(&self) -> bool {
        self.growth_only
    }

    /// Return the base date.
    pub fn base_date(&self) -> Date {
        self.base_date
    }

    /// Return the fixing date.
    pub fn fixing_date(&self) -> Date {
        self.fixing_date
    }

    /// Compute the base fixing.
    pub fn base_fixing(&self, eval_date: Date) -> Result<Real> {
        if let Some(b) = self.base_fixing {
            return Ok(b);
        }
        Cpi::lagged_fixing(
            self.index.as_ref(),
            self.base_date,
            eval_date,
            Period::new(0, TimeUnit::Days),
            self.interpolation,
        )
    }

    /// Compute the index fixing at `fixing_date`.
    pub fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        Cpi::lagged_fixing(
            self.index.as_ref(),
            self.fixing_date,
            eval_date,
            Period::new(0, TimeUnit::Days),
            self.interpolation,
        )
    }
}

impl CashFlow for CPICashFlow {
    fn date(&self) -> Date {
        self.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        let i0 = self.base_fixing(eval_date)?;
        ql_require!(i0 != 0.0, "base fixing cannot be zero");
        let i1 = self.index_fixing(eval_date)?;
        let growth = if self.growth_only {
            i1 / i0 - 1.0
        } else {
            i1 / i0
        };
        Ok(self.notional * growth)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builder for a CPI-indexed coupon leg (C++ `CPILeg`).
#[derive(Clone)]
pub struct CPILeg {
    schedule: Schedule,
    index: Arc<ZeroInflationIndex>,
    base_cpi: Option<Real>,
    observation_lag: Period,
    notionals: Vec<Real>,
    fixed_rates: Vec<Rate>,
    payment_day_counter: DayCounter,
    payment_adjustment: BusinessDayConvention,
    payment_calendar: Calendar,
    observation_interpolation: CpiInterpolationType,
    subtract_inflation_nominal: bool,
    spreads: Vec<Spread>,
    caps: Vec<Rate>,
    floors: Vec<Rate>,
    ex_coupon_period: Option<Period>,
    ex_coupon_calendar: Calendar,
    ex_coupon_adjustment: BusinessDayConvention,
    ex_coupon_end_of_month: bool,
    pricer: Option<Arc<dyn InflationCouponPricer>>,
    base_date: Option<Date>,
}

impl std::fmt::Debug for CPILeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CPILeg")
            .field("base_cpi", &self.base_cpi)
            .field("observation_lag", &self.observation_lag)
            .field("notionals_len", &self.notionals.len())
            .field("fixed_rates_len", &self.fixed_rates.len())
            .field("observation_interpolation", &self.observation_interpolation)
            .field(
                "subtract_inflation_nominal",
                &self.subtract_inflation_nominal,
            )
            .finish_non_exhaustive()
    }
}

impl CPILeg {
    /// Start building a [`CPILeg`].
    pub fn new(
        schedule: Schedule,
        index: Arc<ZeroInflationIndex>,
        base_cpi: Option<Real>,
        observation_lag: Period,
    ) -> Self {
        let cal = schedule.calendar().clone();
        Self {
            schedule,
            index,
            base_cpi,
            observation_lag,
            notionals: Vec::new(),
            fixed_rates: Vec::new(),
            payment_day_counter: DayCounter::new(Actual365Fixed::new()),
            payment_adjustment: BusinessDayConvention::Following,
            payment_calendar: cal,
            observation_interpolation: CpiInterpolationType::AsIndex,
            subtract_inflation_nominal: true,
            spreads: Vec::new(),
            caps: Vec::new(),
            floors: Vec::new(),
            ex_coupon_period: None,
            ex_coupon_calendar: Calendar::new(NullCalendar::new()),
            ex_coupon_adjustment: BusinessDayConvention::Unadjusted,
            ex_coupon_end_of_month: false,
            pricer: None,
            base_date: None,
        }
    }

    /// Set a constant notional.
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Set per-coupon notionals.
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Set a constant fixed rate.
    pub fn with_fixed_rate(mut self, rate: Rate) -> Self {
        self.fixed_rates = vec![rate];
        self
    }

    /// Set per-coupon fixed rates.
    pub fn with_fixed_rates(mut self, rates: Vec<Rate>) -> Self {
        self.fixed_rates = rates;
        self
    }

    /// Set the payment day counter.
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = dc;
        self
    }

    /// Set the payment business-day convention.
    pub fn with_payment_adjustment(mut self, bdc: BusinessDayConvention) -> Self {
        self.payment_adjustment = bdc;
        self
    }

    /// Set the payment calendar.
    pub fn with_payment_calendar(mut self, cal: Calendar) -> Self {
        self.payment_calendar = cal;
        self
    }

    /// Set the observation interpolation convention.
    pub fn with_observation_interpolation(mut self, interp: CpiInterpolationType) -> Self {
        self.observation_interpolation = interp;
        self
    }

    /// Control whether the final cash flow subtracts nominal (growth-only redemption).
    pub fn with_subtract_inflation_nominal(mut self, subtract: bool) -> Self {
        self.subtract_inflation_nominal = subtract;
        self
    }

    /// Set the date the base CPI is observed on, when no base CPI is given
    /// (`withBaseDate`; by default the first schedule date less the lag).
    pub fn with_base_date(mut self, base_date: Date) -> Self {
        self.base_date = Some(base_date);
        self
    }

    /// Set ex-coupon period and conventions.
    pub fn with_ex_coupon_period(
        mut self,
        period: Period,
        cal: Calendar,
        adjustment: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        self.ex_coupon_period = Some(period);
        self.ex_coupon_calendar = cal;
        self.ex_coupon_adjustment = adjustment;
        self.ex_coupon_end_of_month = end_of_month;
        self
    }

    /// Attach a custom [`CPICouponPricer`] (or compatible [`InflationCouponPricer`]).
    pub fn with_pricer(mut self, pricer: Arc<dyn InflationCouponPricer>) -> Self {
        self.pricer = Some(pricer);
        self
    }

    /// Build the [`Leg`].
    pub fn build(self) -> Result<Leg> {
        // a single date makes a leg of just the notional flow (C++)
        ql_require!(!self.schedule.is_empty(), "empty schedule");
        let n = self.schedule.len() - 1;
        ql_require!(!self.notionals.is_empty(), "no notionals given");
        ql_require!(
            n == 0 || !self.fixed_rates.is_empty(),
            "no fixed rates given"
        );
        let _ = (&self.spreads, &self.caps, &self.floors);

        let cal = self.payment_calendar;
        // C++ defaults the base date to the start less the lag
        let base_date = match self.base_date {
            Some(d) => d,
            None => self
                .schedule
                .date(0)?
                .checked_sub_period(self.observation_lag)?,
        };
        let pricer = self
            .pricer
            .clone()
            .unwrap_or_else(|| Arc::new(CPICouponPricer::default()));

        let mut leg: Leg = Vec::with_capacity(n + 1);
        for i in 0..n {
            let start = self.schedule.date(i)?;
            let end = self.schedule.date(i + 1)?;
            let (ref_start, ref_end) = schedule_ref_dates(&self.schedule, i, n, start, end)?;
            let payment_date = cal.adjust(end, self.payment_adjustment);
            let nominal = vec_get(&self.notionals, i, 0.0);
            let fixed_rate = vec_get(&self.fixed_rates, i, 0.0);

            let ex_coupon_date = if let Some(p) = self.ex_coupon_period {
                Some(self.ex_coupon_calendar.advance_period(
                    payment_date,
                    Period::new(-p.length(), p.units()),
                    self.ex_coupon_adjustment,
                    self.ex_coupon_end_of_month,
                )?)
            } else {
                None
            };

            let coupon = CPICoupon::new(
                self.base_cpi,
                Some(base_date),
                payment_date,
                nominal,
                start,
                end,
                Arc::clone(&self.index),
                self.observation_lag,
                self.observation_interpolation,
                self.payment_day_counter.clone(),
                fixed_rate,
                ref_start,
                ref_end,
                ex_coupon_date,
            )?;
            coupon.set_pricer(Some(Arc::clone(&pricer)))?;
            leg.push(Arc::new(coupon));
        }

        if let Some(&last_notional) = self.notionals.last() {
            let end = self.schedule.date(n)?;
            let payment_date = cal.adjust(end, self.payment_adjustment);
            let fixing_date = end.checked_sub_period(self.observation_lag)?;
            let mut cf = CPICashFlow::new(
                last_notional,
                Arc::clone(&self.index),
                base_date,
                fixing_date,
                payment_date,
                self.subtract_inflation_nominal,
                self.observation_interpolation,
                self.index.frequency(),
            );
            if let Some(b) = self.base_cpi {
                cf = cf.with_base_fixing(b);
            }
            leg.push(Arc::new(cf));
        }

        Ok(leg)
    }
}
