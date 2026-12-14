//! IBOR coupons, Black IBOR coupon pricer, and `IborLeg` builder
//! matching `ql/cashflows/iborcoupon.{hpp,cpp}` and `ql/cashflows/couponpricer.{hpp,cpp}`.

use crate::cap_floored_coupon::CappedFlooredIborCoupon;
use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::build_floating_leg;
use crate::coupon::Coupon;
use crate::floating_rate_coupon::{
    FloatingCouponData, FloatingRateCoupon, FloatingRateCouponPricer, set_coupon_pricer,
};
use crate::stub_ibor_coupon::{StubIborCoupon, StubIndexSelection};
use rustingale_core::{
    Integer, Natural, OptionType, QlError, Quote, Rate, Real, Result, SimpleQuote, Spread, Time,
    ql_require,
};
use rustingale_indexes::{IborIndex, Index, InterestRateIndex};
use rustingale_termstructures::{
    BlackVolTermStructure, OptionletVolatilityStructure, VolatilityType, bachelier_black_formula,
    black_formula,
};
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, Schedule, TimeUnit,
};
use std::any::Any;
use std::sync::{Arc, OnceLock};

/// Settings controlling par vs. indexed IBOR coupon construction (`QuantLib::IborCoupon::Settings`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct IborCouponSettings {
    /// If `true` (QuantLib default), IBOR coupons use par-coupon end-date approximation.
    pub using_at_par_coupons: bool,
}

impl Default for IborCouponSettings {
    fn default() -> Self {
        Self {
            using_at_par_coupons: true,
        }
    }
}

/// Timing adjustment model for [`BlackIborCouponPricer`]
/// (`QuantLib::BlackIborCouponPricer::TimingAdjustment`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
#[non_exhaustive]
pub enum TimingAdjustment {
    /// Standard Hull (Black-76) timing adjustment.
    #[default]
    Black76,
    /// Bivariate lognormal timing adjustment.
    BivariateLognormal,
}

/// The exchange rate that an index is paid through, for a coupon in another
/// currency.
#[derive(Clone)]
struct QuantoAdjustment {
    fx_volatility: Arc<dyn BlackVolTermStructure>,
    fx_strike: Real,
    correlation: Arc<dyn Quote>,
}

/// Cached IBOR deposit-period dates and year fractions.
#[derive(Debug, Clone, Copy)]
pub(crate) struct IborFixingDates {
    pub(crate) fixing_value_date: Date,
    pub(crate) fixing_end_date: Date,
    pub(crate) fixing_maturity_date: Date,
    pub(crate) spanning_time: Time,
    pub(crate) spanning_time_index_maturity: Time,
}

/// Trait implemented by IBOR-like coupons (`IborCoupon` and `StubIborCoupon`) so
/// [`BlackIborCouponPricer`] can price both uniformly.
pub(crate) trait IborCouponLike: FloatingRateCoupon {
    fn ibor_index_arc(&self) -> &Arc<IborIndex>;
    fn ibor_index_fixing(
        &self,
        eval_date: Date,
        enforce_todays_historic_fixings: bool,
        use_indexed_coupon: bool,
    ) -> Result<Rate>;
    fn enforce_todays_historic_fixings(&self) -> bool;
}

/// Coupon paying a LIBOR/IBOR-type index (`QuantLib::IborCoupon`).
pub struct IborCoupon {
    data: FloatingCouponData,
    ibor_index: Arc<IborIndex>,
    fixing_date: Date,
    enforce_todays_historic_fixings: bool,
    default_use_indexed_coupon: bool,
    cached_par: OnceLock<IborFixingDates>,
    cached_indexed: OnceLock<IborFixingDates>,
}

impl std::fmt::Debug for IborCoupon {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IborCoupon")
            .field("payment_date", &self.data.header.payment_date)
            .field("nominal", &self.data.header.nominal)
            .field("fixing_date", &self.fixing_date)
            .field("index", &self.ibor_index.name())
            .finish_non_exhaustive()
    }
}

impl IborCoupon {
    /// Creates an `IborCoupon`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Option<Natural>,
        ibor_index: Arc<IborIndex>,
        gearing: Real,
        spread: Spread,
        ref_period_start: Option<Date>,
        ref_period_end: Option<Date>,
        day_counter: Option<DayCounter>,
        is_in_arrears: bool,
        ex_coupon_date: Option<Date>,
        fixing_convention: BusinessDayConvention,
    ) -> Result<Self> {
        let index_trait: Arc<dyn InterestRateIndex> = ibor_index.clone();
        let data = FloatingCouponData::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            index_trait,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
            day_counter,
            is_in_arrears,
            ex_coupon_date,
            fixing_convention,
        )?;
        let fixing_date = data.fixing_date()?;
        Ok(Self {
            data,
            ibor_index,
            fixing_date,
            enforce_todays_historic_fixings: false,
            default_use_indexed_coupon: false,
            cached_par: OnceLock::new(),
            cached_indexed: OnceLock::new(),
        })
    }

    /// Configures whether historic fixings are enforced on `eval_date`.
    #[must_use]
    pub const fn with_enforce_todays_historic_fixings(mut self, flag: bool) -> Self {
        self.enforce_todays_historic_fixings = flag;
        self
    }

    /// Configures whether indexed coupons are used by default when no explicit
    /// `use_indexed_coupon` override is set on the pricer.
    #[must_use]
    pub const fn with_indexed_coupon(mut self, use_indexed: bool) -> Self {
        self.default_use_indexed_coupon = use_indexed;
        self
    }

    /// Builder helper to attach a [`FloatingRateCouponPricer`].
    pub fn with_pricer(self, pricer: Arc<dyn FloatingRateCouponPricer>) -> Result<Self> {
        self.set_pricer(Some(pricer))?;
        Ok(self)
    }

    /// Returns the underlying [`IborIndex`].
    #[inline]
    pub fn ibor_index(&self) -> &Arc<IborIndex> {
        &self.ibor_index
    }

    /// Returns `true` if the coupon's fixing has already been determined as of `eval_date`.
    pub fn has_fixed(&self, eval_date: Date, enforce_todays_historic_fixings: bool) -> bool {
        if self.fixing_date > eval_date {
            false
        } else if self.fixing_date < eval_date || enforce_todays_historic_fixings {
            true
        } else {
            self.ibor_index.has_historical_fixing(self.fixing_date)
        }
    }

    fn effective_use_indexed(&self) -> bool {
        if let Some(p) = self.data.pricer_opt()
            && let Some(bp) = p.as_any().downcast_ref::<BlackIborCouponPricer>()
        {
            return bp.use_indexed_coupon();
        }
        self.default_use_indexed_coupon
    }

    pub(crate) fn compute_fixing_dates(&self, use_indexed_coupon: bool) -> Result<IborFixingDates> {
        let cell = if use_indexed_coupon {
            &self.cached_indexed
        } else {
            &self.cached_par
        };
        if let Some(cached) = cell.get() {
            return Ok(*cached);
        }

        let cal = self.ibor_index.fixing_calendar();
        let idx_fixing_days = self.ibor_index.fixing_days() as Integer;
        let fixing_value_date = cal.advance(
            self.fixing_date,
            idx_fixing_days,
            TimeUnit::Days,
            BusinessDayConvention::Following,
            false,
        )?;
        let fixing_maturity_date = self.ibor_index.maturity_date(fixing_value_date)?;
        let fixing_end_date = if use_indexed_coupon || self.data.is_in_arrears {
            fixing_maturity_date
        } else {
            let next_fixing = cal.advance(
                self.data.header.accrual_end_date,
                -(self.data.fixing_days as Integer),
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            let est = cal.advance(
                next_fixing,
                idx_fixing_days,
                TimeUnit::Days,
                BusinessDayConvention::Following,
                false,
            )?;
            est.max(fixing_value_date.checked_add_days(1)?)
        };

        let dc = self.ibor_index.day_counter();
        let spanning_time = dc.year_fraction(fixing_value_date, fixing_end_date);
        ql_require!(
            spanning_time > 0.0,
            "\n cannot calculate forward rate between {fixing_value_date} and {fixing_end_date}:\n non positive time ({spanning_time}) using {} daycounter",
            dc.name()
        );
        let spanning_time_index_maturity =
            dc.year_fraction(fixing_value_date, fixing_maturity_date);

        let computed = IborFixingDates {
            fixing_value_date,
            fixing_end_date,
            fixing_maturity_date,
            spanning_time,
            spanning_time_index_maturity,
        };
        let _ = cell.set(computed);
        Ok(computed)
    }

    /// Returns the start of the deposit period underlying the index fixing.
    pub fn fixing_value_date(&self) -> Result<Date> {
        Ok(self
            .compute_fixing_dates(self.effective_use_indexed())?
            .fixing_value_date)
    }

    /// Returns the end of the deposit period underlying the coupon fixing.
    pub fn fixing_end_date(&self) -> Result<Date> {
        Ok(self
            .compute_fixing_dates(self.effective_use_indexed())?
            .fixing_end_date)
    }

    /// Returns the maturity date of the index fixing.
    pub fn fixing_maturity_date(&self) -> Result<Date> {
        Ok(self
            .compute_fixing_dates(self.effective_use_indexed())?
            .fixing_maturity_date)
    }

    /// Returns the year fraction underlying the coupon fixing.
    pub fn spanning_time(&self) -> Result<Time> {
        Ok(self
            .compute_fixing_dates(self.effective_use_indexed())?
            .spanning_time)
    }

    /// Returns the year fraction underlying the index maturity.
    pub fn spanning_time_index_maturity(&self) -> Result<Time> {
        Ok(self
            .compute_fixing_dates(self.effective_use_indexed())?
            .spanning_time_index_maturity)
    }

    /// Computes the IBOR index fixing using explicit `enforce_todays_historic_fixings` and
    /// `use_indexed_coupon` flags.
    pub fn index_fixing_with_settings(
        &self,
        eval_date: Date,
        enforce_todays_historic_fixings: bool,
        use_indexed_coupon: bool,
    ) -> Result<Rate> {
        let dates = self.compute_fixing_dates(use_indexed_coupon)?;
        if self.has_fixed(eval_date, enforce_todays_historic_fixings) {
            self.ibor_index
                .past_fixing(self.fixing_date)?
                .ok_or_else(|| {
                    QlError::MissingData(format!(
                        "Missing {} fixing for {}",
                        self.ibor_index.name(),
                        self.fixing_date
                    ))
                })
        } else {
            self.ibor_index.forecast_fixing_for_dates(
                dates.fixing_value_date,
                dates.fixing_end_date,
                dates.spanning_time,
            )
        }
    }
}

impl IborCouponLike for IborCoupon {
    fn ibor_index_arc(&self) -> &Arc<IborIndex> {
        &self.ibor_index
    }

    fn ibor_index_fixing(
        &self,
        eval_date: Date,
        enforce_todays_historic_fixings: bool,
        use_indexed_coupon: bool,
    ) -> Result<Rate> {
        self.index_fixing_with_settings(
            eval_date,
            enforce_todays_historic_fixings,
            use_indexed_coupon,
        )
    }

    fn enforce_todays_historic_fixings(&self) -> bool {
        self.enforce_todays_historic_fixings
    }
}

impl CashFlow for IborCoupon {
    fn date(&self) -> Date {
        self.data.header.payment_date
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.data.header.ex_coupon_date
    }

    fn as_coupon(&self) -> Option<&dyn Coupon> {
        Some(self)
    }

    fn as_floating_coupon(&self) -> Option<&dyn FloatingRateCoupon> {
        Some(self)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

impl Coupon for IborCoupon {
    fn nominal(&self) -> Real {
        self.data.header.nominal
    }

    fn accrual_start_date(&self) -> Date {
        self.data.header.accrual_start_date
    }

    fn accrual_end_date(&self) -> Date {
        self.data.header.accrual_end_date
    }

    fn reference_period_start(&self) -> Date {
        self.data.header.ref_period_start
    }

    fn reference_period_end(&self) -> Date {
        self.data.header.ref_period_end
    }

    fn day_counter(&self) -> &DayCounter {
        &self.data.day_counter
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let p = self.data.get_pricer()?;
        p.swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.data.header.accrual_start_date || d > self.data.header.payment_date {
            Ok(0.0)
        } else {
            Ok(self.nominal() * self.rate(eval_date)? * self.accrued_period(d))
        }
    }
}

impl FloatingRateCoupon for IborCoupon {
    fn index(&self) -> &dyn InterestRateIndex {
        &*self.data.index
    }

    fn index_arc(&self) -> Arc<dyn InterestRateIndex> {
        self.data.index.clone()
    }

    fn fixing_days(&self) -> Natural {
        self.data.fixing_days
    }

    fn fixing_date(&self) -> Result<Date> {
        Ok(self.fixing_date)
    }

    fn gearing(&self) -> Real {
        self.data.gearing
    }

    fn spread(&self) -> Spread {
        self.data.spread
    }

    fn is_in_arrears(&self) -> bool {
        self.data.is_in_arrears
    }

    fn fixing_convention(&self) -> BusinessDayConvention {
        self.data.fixing_convention
    }

    fn index_fixing(&self, eval_date: Date) -> Result<Rate> {
        self.index_fixing_with_settings(
            eval_date,
            self.enforce_todays_historic_fixings,
            self.effective_use_indexed(),
        )
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn FloatingRateCouponPricer>>) -> Result<()> {
        if let Some(ref p) = pricer {
            ql_require!(
                p.as_any().is::<BlackIborCouponPricer>(),
                "pricer not compatible with Ibor coupon"
            );
        }
        self.data.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn FloatingRateCouponPricer>> {
        self.data.pricer_opt()
    }
}

/// Black-formula pricer for capped/floored IBOR coupons (`QuantLib::BlackIborCouponPricer`).
#[derive(Clone)]
pub struct BlackIborCouponPricer {
    caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
    timing_adjustment: TimingAdjustment,
    correlation: Arc<dyn Quote>,
    use_indexed_coupon: bool,
    quanto: Option<QuantoAdjustment>,
}

impl std::fmt::Debug for BlackIborCouponPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("BlackIborCouponPricer")
            .field("has_vol", &self.caplet_vol.is_some())
            .field("timing_adjustment", &self.timing_adjustment)
            .field("use_indexed_coupon", &self.use_indexed_coupon)
            .field("is_quanto", &self.quanto.is_some())
            .finish_non_exhaustive()
    }
}

impl Default for BlackIborCouponPricer {
    fn default() -> Self {
        Self::new(None)
    }
}

impl BlackIborCouponPricer {
    /// Creates a `BlackIborCouponPricer` with optional optionlet volatility, `Black76` timing,
    /// correlation `1.0`, and par coupons (`use_indexed_coupon = false`).
    pub fn new(caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>) -> Self {
        Self::with_options(
            caplet_vol,
            TimingAdjustment::Black76,
            Arc::new(SimpleQuote::new(1.0)),
            None,
        )
    }

    /// Creates a `BlackIborCouponPricer` with explicit timing adjustment, correlation, and
    /// par vs. indexed coupon mode.
    pub fn with_options(
        caplet_vol: Option<Arc<dyn OptionletVolatilityStructure>>,
        timing_adjustment: TimingAdjustment,
        correlation: Arc<dyn Quote>,
        use_indexed_coupon: Option<bool>,
    ) -> Self {
        Self {
            caplet_vol,
            timing_adjustment,
            correlation,
            use_indexed_coupon: use_indexed_coupon
                .unwrap_or(!IborCouponSettings::default().using_at_par_coupons),
            quanto: None,
        }
    }

    /// Prices coupons paid in another currency than the index's
    /// (`QuantLib::BlackIborQuantoCouponPricer`).
    ///
    /// The exchange rate, in units of the index's currency for one of the
    /// coupon's, has the volatility `fx_volatility` at `fx_strike`, and
    /// `correlation` with the index: the forward grows at the product of the
    /// three. C++ reads the volatility at the strike equal to the index's
    /// rate, which is no exchange rate.
    #[must_use]
    pub fn with_quanto_adjustment(
        mut self,
        fx_volatility: Arc<dyn BlackVolTermStructure>,
        fx_strike: Real,
        correlation: Arc<dyn Quote>,
    ) -> Self {
        self.quanto = Some(QuantoAdjustment {
            fx_volatility,
            fx_strike,
            correlation,
        });
        self
    }

    /// The forward `fixing` of `coupon`, in the currency of the coupon.
    fn quanto_fixing(&self, coupon: &dyn IborCouponLike, fixing: Rate) -> Result<Rate> {
        let Some(quanto) = &self.quanto else {
            return Ok(fixing);
        };
        let vol = self
            .caplet_vol
            .as_ref()
            .ok_or_else(|| QlError::MissingData("missing optionlet volatility".into()))?;
        let fixing_date = coupon.fixing_date()?;
        if fixing_date <= vol.reference_date() {
            return Ok(fixing);
        }
        let exponent = vol.volatility(fixing_date, fixing, false)?
            * quanto
                .fx_volatility
                .black_vol(fixing_date, quanto.fx_strike, true)?
            * quanto.correlation.value()?
            * vol.time_from_reference(fixing_date);
        if vol.volatility_type() == VolatilityType::Normal {
            Ok(fixing + exponent)
        } else {
            let shift = vol.displacement();
            Ok((fixing + shift) * exponent.exp() - shift)
        }
    }

    /// Returns `true` if indexed coupons are enabled on this pricer.
    #[inline]
    pub const fn use_indexed_coupon(&self) -> bool {
        self.use_indexed_coupon
    }

    /// Returns the attached optionlet volatility structure, if any.
    #[inline]
    pub fn caplet_volatility(&self) -> Option<&Arc<dyn OptionletVolatilityStructure>> {
        self.caplet_vol.as_ref()
    }

    /// Wraps this pricer in an `Arc<dyn FloatingRateCouponPricer>`.
    pub fn into_arc(self) -> Arc<dyn FloatingRateCouponPricer> {
        Arc::new(self)
    }

    fn as_ibor_like(coupon: &dyn FloatingRateCoupon) -> Result<&dyn IborCouponLike> {
        if let Some(c) = coupon.as_any().downcast_ref::<IborCoupon>() {
            Ok(c)
        } else if let Some(c) = coupon.as_any().downcast_ref::<StubIborCoupon>() {
            Ok(c)
        } else {
            Err(QlError::InvalidArgument(
                "IborCouponPricer: expected IborCoupon".into(),
            ))
        }
    }

    fn discount_for(coupon: &dyn IborCouponLike) -> Result<Real> {
        let rate_curve = coupon
            .ibor_index_arc()
            .forwarding_term_structure()
            .ok_or_else(|| QlError::MissingData("no forecast curve provided".into()))?;
        let payment_date = coupon.date();
        if payment_date > rate_curve.reference_date() {
            rate_curve.discount(payment_date, false)
        } else {
            Ok(1.0)
        }
    }

    fn adjusted_fixing_impl(&self, coupon: &dyn IborCouponLike, eval_date: Date) -> Result<Rate> {
        let fixing = coupon.ibor_index_fixing(
            eval_date,
            coupon.enforce_todays_historic_fixings(),
            self.use_indexed_coupon,
        )?;
        let fixing = self.quanto_fixing(coupon, fixing)?;
        if !coupon.is_in_arrears() && self.timing_adjustment == TimingAdjustment::Black76 {
            return Ok(fixing);
        }

        let dates = if let Some(c) = coupon.as_any().downcast_ref::<IborCoupon>() {
            c.compute_fixing_dates(self.use_indexed_coupon)?
        } else if let Some(c) = coupon.as_any().downcast_ref::<StubIborCoupon>() {
            c.inner().compute_fixing_dates(self.use_indexed_coupon)?
        } else {
            return Err(QlError::InvalidArgument(
                "IborCouponPricer: expected IborCoupon".into(),
            ));
        };

        let d1 = coupon.fixing_date()?;
        let d2 = dates.fixing_value_date;
        let d3 = dates.fixing_maturity_date;
        if coupon.date() == d3 {
            return Ok(fixing);
        }

        let vol = self
            .caplet_vol
            .as_ref()
            .ok_or_else(|| QlError::MissingData("missing optionlet volatility".into()))?;
        if d1 <= vol.reference_date() {
            return Ok(fixing);
        }
        let tau = dates.spanning_time_index_maturity;
        let variance = vol.black_variance(d1, fixing, false)?;
        let shift = vol.displacement();
        let shifted_ln = vol.volatility_type() == VolatilityType::ShiftedLognormal;

        let mut adjustment = if shifted_ln {
            (fixing + shift) * (fixing + shift) * variance * tau / (1.0 + fixing * tau)
        } else {
            variance * tau / (1.0 + fixing * tau)
        };

        if self.timing_adjustment == TimingAdjustment::BivariateLognormal {
            let d4 = coupon.date();
            let d5 = if d4 >= d3 { d3 } else { d2 };
            let ibor = coupon.ibor_index_arc();
            let tau2 = ibor.day_counter().year_fraction(d5, d4);
            if d4 >= d3 {
                adjustment = 0.0;
            }
            if tau2 > 0.0 {
                let fwd_ts = ibor
                    .forwarding_term_structure()
                    .ok_or_else(|| QlError::MissingData("no forecast curve provided".into()))?;
                let fixing2 =
                    (fwd_ts.discount(d5, false)? / fwd_ts.discount(d4, false)? - 1.0) / tau2;
                let corr = self.correlation.value()?;
                adjustment -= if shifted_ln {
                    corr * tau2 * variance * (fixing + shift) * (fixing2 + shift)
                        / (1.0 + fixing2 * tau2)
                } else {
                    corr * tau2 * variance / (1.0 + fixing2 * tau2)
                };
            }
        }
        Ok(fixing + adjustment)
    }

    fn optionlet_rate(
        &self,
        coupon: &dyn IborCouponLike,
        option_type: OptionType,
        eff_strike: Real,
        eval_date: Date,
    ) -> Result<Real> {
        let fixing_date = coupon.fixing_date()?;
        if fixing_date <= eval_date {
            let idx_fix = coupon.ibor_index_fixing(
                eval_date,
                coupon.enforce_todays_historic_fixings(),
                self.use_indexed_coupon,
            )?;
            let (a, b) = match option_type {
                OptionType::Call => (idx_fix, eff_strike),
                OptionType::Put => (eff_strike, idx_fix),
            };
            Ok((a - b).max(0.0))
        } else {
            let vol = self
                .caplet_vol
                .as_ref()
                .ok_or_else(|| QlError::MissingData("missing optionlet volatility".into()))?;
            let fwd = self.adjusted_fixing_impl(coupon, eval_date)?;
            let shift = vol.displacement();
            if vol.volatility_type() == VolatilityType::ShiftedLognormal
                && eff_strike + shift <= 0.0
            {
                return Ok(match option_type {
                    OptionType::Call => (fwd - eff_strike).max(0.0),
                    OptionType::Put => 0.0,
                });
            }
            let std_dev = vol.black_variance(fixing_date, eff_strike, false)?.sqrt();
            match vol.volatility_type() {
                VolatilityType::ShiftedLognormal => {
                    black_formula(option_type, eff_strike, fwd, std_dev, 1.0, shift)
                }
                VolatilityType::Normal => {
                    bachelier_black_formula(option_type, eff_strike, fwd, std_dev, 1.0)
                }
                other => Err(QlError::InvalidOperation(format!(
                    "unsupported volatility type: {other}"
                ))),
            }
        }
    }
}

impl FloatingRateCouponPricer for BlackIborCouponPricer {
    fn swaplet_price(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Real> {
        let ibor = Self::as_ibor_like(coupon)?;
        let discount = Self::discount_for(ibor)?;
        let accrual = ibor.accrual_period();
        ql_require!(accrual != 0.0, "null accrual period");
        Ok(self.swaplet_rate(coupon, eval_date)? * accrual * discount)
    }

    fn swaplet_rate(&self, coupon: &dyn FloatingRateCoupon, eval_date: Date) -> Result<Rate> {
        let ibor = Self::as_ibor_like(coupon)?;
        let accrual = ibor.accrual_period();
        ql_require!(accrual != 0.0, "null accrual period");
        Ok(ibor.gearing() * self.adjusted_fixing_impl(ibor, eval_date)? + ibor.spread())
    }

    fn caplet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let ibor = Self::as_ibor_like(coupon)?;
        let discount = Self::discount_for(ibor)?;
        Ok(self.caplet_rate(coupon, effective_cap, eval_date)? * ibor.accrual_period() * discount)
    }

    fn caplet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let ibor = Self::as_ibor_like(coupon)?;
        Ok(ibor.gearing()
            * self.optionlet_rate(ibor, OptionType::Call, effective_cap, eval_date)?)
    }

    fn floorlet_price(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let ibor = Self::as_ibor_like(coupon)?;
        let discount = Self::discount_for(ibor)?;
        Ok(self.floorlet_rate(coupon, effective_floor, eval_date)?
            * ibor.accrual_period()
            * discount)
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn FloatingRateCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let ibor = Self::as_ibor_like(coupon)?;
        Ok(ibor.gearing()
            * self.optionlet_rate(ibor, OptionType::Put, effective_floor, eval_date)?)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }
}

/// Builder for a sequence of IBOR or capped/floored IBOR coupons (`QuantLib::IborLeg`).
#[derive(Clone)]
pub struct IborLeg {
    schedule: Schedule,
    index: Arc<IborIndex>,
    notionals: Vec<Real>,
    payment_day_counter: Option<DayCounter>,
    payment_adjustment: BusinessDayConvention,
    payment_lag: Integer,
    payment_calendar: Option<Calendar>,
    fixing_days: Vec<Option<Natural>>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    caps: Vec<Option<Rate>>,
    floors: Vec<Option<Rate>>,
    in_arrears: bool,
    zero_payments: bool,
    fixing_convention: BusinessDayConvention,
    ex_coupon: Option<(Period, Calendar, BusinessDayConvention, bool)>,
    use_indexed_coupons: Option<bool>,
    stub_index_selection: Option<StubIndexSelection>,
}

impl std::fmt::Debug for IborLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("IborLeg")
            .field("index", &self.index.name())
            .field("in_arrears", &self.in_arrears)
            .field("zero_payments", &self.zero_payments)
            .finish_non_exhaustive()
    }
}

impl IborLeg {
    /// Creates an `IborLeg` builder.
    pub fn new(schedule: Schedule, index: Arc<IborIndex>) -> Self {
        Self {
            schedule,
            index,
            notionals: Vec::new(),
            payment_day_counter: None,
            payment_adjustment: BusinessDayConvention::Following,
            payment_lag: 0,
            payment_calendar: None,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            caps: Vec::new(),
            floors: Vec::new(),
            in_arrears: false,
            zero_payments: false,
            fixing_convention: BusinessDayConvention::Preceding,
            ex_coupon: None,
            use_indexed_coupons: None,
            stub_index_selection: None,
        }
    }

    /// Sets a uniform notional for all coupons.
    #[must_use]
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Sets per-period notionals.
    #[must_use]
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Sets the payment day counter (defaults to the index's day counter).
    #[must_use]
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = Some(dc);
        self
    }

    /// Sets the payment business-day convention (default: `Following`).
    #[must_use]
    pub const fn with_payment_adjustment(mut self, convention: BusinessDayConvention) -> Self {
        self.payment_adjustment = convention;
        self
    }

    /// Sets the payment lag in business days (default: `0`).
    #[must_use]
    pub const fn with_payment_lag(mut self, lag: Integer) -> Self {
        self.payment_lag = lag;
        self
    }

    /// Sets the payment calendar (default: `schedule.calendar()`).
    #[must_use]
    pub fn with_payment_calendar(mut self, calendar: Calendar) -> Self {
        self.payment_calendar = Some(calendar);
        self
    }

    /// Sets uniform fixing days (`None` falls back to the index's fixing days).
    #[must_use]
    pub fn with_fixing_days_opt(mut self, fixing_days: Option<Natural>) -> Self {
        self.fixing_days = vec![fixing_days];
        self
    }

    /// Sets uniform fixing days.
    #[must_use]
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![Some(fixing_days)];
        self
    }

    /// Sets per-period fixing days.
    #[must_use]
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days.into_iter().map(Some).collect();
        self
    }

    /// Sets a uniform gearing.
    #[must_use]
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Sets per-period gearings.
    #[must_use]
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Sets a uniform spread.
    #[must_use]
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread];
        self
    }

    /// Sets per-period spreads.
    #[must_use]
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// Sets a uniform cap rate.
    #[must_use]
    pub fn with_cap(mut self, cap: Rate) -> Self {
        self.caps = vec![Some(cap)];
        self
    }

    /// Sets per-period cap rates.
    #[must_use]
    pub fn with_caps(mut self, caps: Vec<Rate>) -> Self {
        self.caps = caps.into_iter().map(Some).collect();
        self
    }

    /// Sets per-period optional cap rates.
    #[must_use]
    pub fn with_caps_opt(mut self, caps: Vec<Option<Rate>>) -> Self {
        self.caps = caps;
        self
    }

    /// Sets a uniform floor rate.
    #[must_use]
    pub fn with_floor(mut self, floor: Rate) -> Self {
        self.floors = vec![Some(floor)];
        self
    }

    /// Sets per-period floor rates.
    #[must_use]
    pub fn with_floors(mut self, floors: Vec<Rate>) -> Self {
        self.floors = floors.into_iter().map(Some).collect();
        self
    }

    /// Sets per-period optional floor rates.
    #[must_use]
    pub fn with_floors_opt(mut self, floors: Vec<Option<Rate>>) -> Self {
        self.floors = floors;
        self
    }

    /// Sets whether coupons fix in arrears (default: `false`).
    #[must_use]
    pub const fn in_arrears(mut self, flag: bool) -> Self {
        self.in_arrears = flag;
        self
    }

    /// Sets whether all coupons pay on the final maturity date (default: `false`).
    #[must_use]
    pub const fn with_zero_payments(mut self, flag: bool) -> Self {
        self.zero_payments = flag;
        self
    }

    /// Sets the ex-coupon period, calendar, convention, and end-of-month flag.
    #[must_use]
    pub fn with_ex_coupon_period(
        mut self,
        period: Period,
        calendar: Calendar,
        convention: BusinessDayConvention,
        end_of_month: bool,
    ) -> Self {
        self.ex_coupon = Some((period, calendar, convention, end_of_month));
        self
    }

    /// Sets the fixing date business-day convention (default: `Preceding`).
    #[must_use]
    pub const fn with_fixing_convention(mut self, convention: BusinessDayConvention) -> Self {
        self.fixing_convention = convention;
        self
    }

    /// Overrides whether indexed coupons (`Some(true)`) or par coupons (`Some(false)`) are used.
    #[must_use]
    pub const fn with_indexed_coupons(mut self, flag: Option<bool>) -> Self {
        self.use_indexed_coupons = flag;
        self
    }

    /// Selects par coupons (`true`) or indexed coupons (`false`).
    #[must_use]
    pub const fn with_at_par_coupons(mut self, flag: bool) -> Self {
        self.use_indexed_coupons = Some(!flag);
        self
    }

    /// Configures stub index selection for irregular schedule periods.
    #[must_use]
    pub fn with_stub_index_selection(mut self, selection: StubIndexSelection) -> Self {
        self.stub_index_selection = Some(selection);
        self
    }

    /// Builds the IBOR [`Leg`].
    #[expect(
        clippy::too_many_lines,
        reason = "mirrors QuantLib IborLeg::operator Leg"
    )]
    pub fn build(self) -> Result<Leg> {
        let pay_dc = self
            .payment_day_counter
            .unwrap_or_else(|| self.index.day_counter().clone());
        let mut leg = build_floating_leg(
            &self.schedule,
            &self.notionals,
            &pay_dc,
            self.payment_adjustment,
            &self.fixing_days,
            self.index.fixing_days(),
            &self.gearings,
            &self.spreads,
            &self.caps,
            &self.floors,
            self.in_arrears,
            self.zero_payments,
            self.payment_lag,
            self.payment_calendar.as_ref(),
            self.ex_coupon.as_ref(),
            |pay_date, nom, start, end, f_days, gearing, spread, ref_start, ref_end, ex_date| {
                let mut cpn = IborCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.index.clone(),
                    gearing,
                    spread,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    ex_date,
                    self.fixing_convention,
                )?;
                if let Some(use_idx) = self.use_indexed_coupons {
                    cpn = cpn.with_indexed_coupon(use_idx);
                }
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
            |pay_date,
             nom,
             start,
             end,
             f_days,
             gearing,
             spread,
             cap,
             floor,
             ref_start,
             ref_end,
             ex_date| {
                let cpn = CappedFlooredIborCoupon::new(
                    pay_date,
                    nom,
                    start,
                    end,
                    Some(f_days),
                    self.index.clone(),
                    gearing,
                    spread,
                    cap,
                    floor,
                    Some(ref_start),
                    Some(ref_end),
                    Some(pay_dc.clone()),
                    self.in_arrears,
                    ex_date,
                    self.fixing_convention,
                )?;
                Ok(Arc::new(cpn) as Arc<dyn CashFlow>)
            },
        )?;

        if let Some(ref selection) = self.stub_index_selection
            && !selection.is_empty()
        {
            ql_require!(
                self.caps.is_empty() && self.floors.is_empty(),
                "stub index conventions are not supported for capped/floored Ibor legs"
            );
            ql_require!(
                !self.in_arrears,
                "stub index conventions are not supported for in-arrears Ibor legs"
            );
            let use_indexed = self
                .use_indexed_coupons
                .unwrap_or(!IborCouponSettings::default().using_at_par_coupons);
            ql_require!(
                use_indexed,
                "stub index conventions require indexed coupons"
            );
            ql_require!(
                self.schedule.has_is_regular(),
                "schedule does not provide regularity information for stub index selection"
            );

            for (i, item) in leg.iter_mut().enumerate() {
                if self.schedule.is_regular_period(i + 1)? {
                    continue;
                }
                let Some(coupon) = item.as_any().downcast_ref::<IborCoupon>() else {
                    continue;
                };
                let stub = StubIborCoupon::new(
                    coupon.date(),
                    coupon.nominal(),
                    coupon.accrual_start_date(),
                    coupon.accrual_end_date(),
                    Some(coupon.fixing_days()),
                    selection.clone(),
                    coupon.gearing(),
                    coupon.spread(),
                    Some(coupon.reference_period_start()),
                    Some(coupon.reference_period_end()),
                    Some(coupon.day_counter().clone()),
                    coupon.is_in_arrears(),
                    coupon.ex_coupon_date(),
                    coupon.fixing_convention(),
                )?;
                *item = Arc::new(stub);
            }
        }

        if self.caps.is_empty() && self.floors.is_empty() && !self.in_arrears {
            let pricer = BlackIborCouponPricer::with_options(
                None,
                TimingAdjustment::Black76,
                Arc::new(SimpleQuote::new(1.0)),
                self.use_indexed_coupons,
            )
            .into_arc();
            set_coupon_pricer(&leg, pricer)?;
        }

        Ok(leg)
    }
}
