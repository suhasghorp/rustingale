//! Year-on-year inflation coupons, capped/floored YoY coupons, leg builder, and pricers
//! (C++ `ql/cashflows/yoyinflationcoupon.hpp`, `capflooredinflationcoupon.hpp`, `inflationcouponpricer.hpp`).

use std::any::Any;
use std::sync::Arc;

use rustingale_core::{
    Natural, OptionType, QL_EPSILON, QlError, Rate, Real, Result, Spread, ql_require,
};
use rustingale_indexes::{Cpi, CpiInterpolationType, InflationIndex, YoYInflationIndex};
use rustingale_termstructures::{
    YieldTermStructure, YoYOptionletVolatilitySurface, bachelier_black_formula, black_formula,
};
use rustingale_time::daycounters::Actual365Fixed;
use rustingale_time::{
    BusinessDayConvention, Calendar, Date, DayCounter, Period, Schedule, TimeUnit,
};

use crate::cashflow::{CashFlow, Leg};
use crate::cashflow_vectors::{vec_get, vec_get_opt};
use crate::coupon::Coupon;
use crate::inflation_coupon::{InflationCoupon, InflationCouponHeader, InflationCouponPricer};

/// Coupon paying a year-on-year inflation rate (C++ `YoYInflationCoupon`).
#[derive(Debug)]
pub struct YoYInflationCoupon {
    header: InflationCouponHeader,
    yoy_index: Arc<YoYInflationIndex>,
    gearing: Real,
    spread: Spread,
    interpolation: CpiInterpolationType,
}

impl YoYInflationCoupon {
    /// Construct a new [`YoYInflationCoupon`].
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ YoYInflationCoupon constructor"
    )]
    pub fn new(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Natural,
        yoy_index: Arc<YoYInflationIndex>,
        observation_lag: Period,
        interpolation: CpiInterpolationType,
        day_counter: DayCounter,
        gearing: Real,
        spread: Spread,
        ref_period_start: Date,
        ref_period_end: Date,
    ) -> Result<Self> {
        ql_require!(gearing != 0.0, "Null gearing not allowed");
        let header = InflationCouponHeader::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            observation_lag,
            day_counter,
            ref_period_start,
            ref_period_end,
            None,
        );
        Ok(Self {
            header,
            yoy_index,
            gearing,
            spread,
            interpolation,
        })
    }

    /// Return a copy with an explicit ex-coupon date.
    pub fn with_ex_coupon_date(mut self, ex_coupon_date: Option<Date>) -> Self {
        self.header.coupon.ex_coupon_date = ex_coupon_date;
        self
    }

    /// Builder method attaching a pricer.
    pub fn with_pricer(self, pricer: Arc<dyn InflationCouponPricer>) -> Result<Self> {
        self.set_pricer(Some(pricer))?;
        Ok(self)
    }

    /// Return the underlying [`YoYInflationIndex`].
    pub fn yoy_index(&self) -> &Arc<YoYInflationIndex> {
        &self.yoy_index
    }

    /// Return the gearing multiplier.
    pub fn gearing(&self) -> Real {
        self.gearing
    }

    /// Return the additive spread.
    pub fn spread(&self) -> Spread {
        self.spread
    }

    /// Return the interpolation type.
    pub fn interpolation(&self) -> CpiInterpolationType {
        self.interpolation
    }

    /// Adjusted fixing `gearing * index_fixing + spread`.
    pub fn adjusted_fixing(&self, eval_date: Date) -> Result<Rate> {
        Ok(self.gearing * self.index_fixing(eval_date)? + self.spread)
    }
}

impl CashFlow for YoYInflationCoupon {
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

impl Coupon for YoYInflationCoupon {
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
            .ok_or_else(|| QlError::MissingData("YoYInflationCoupon pricer not set".into()))?;
        p.swaplet_rate(self, eval_date)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            return Ok(0.0);
        }
        if self.trading_ex_coupon(d) {
            let end = self.date();
            let period = self.day_counter().year_fraction_with_ref(
                d,
                end.max(d),
                Some(self.reference_period_start()),
                Some(self.reference_period_end()),
            );
            return Ok(-self.nominal() * self.rate(eval_date)? * period);
        }
        let accrual_end = d.min(self.accrual_end_date());
        let period = self.day_counter().year_fraction_with_ref(
            self.accrual_start_date(),
            accrual_end,
            Some(self.reference_period_start()),
            Some(self.reference_period_end()),
        );
        Ok(self.nominal() * self.rate(eval_date)? * period)
    }
}

impl InflationCoupon for YoYInflationCoupon {
    fn observation_lag(&self) -> Period {
        self.header.observation_lag
    }

    fn fixing_days(&self) -> Natural {
        self.header.fixing_days
    }

    fn fixing_date(&self) -> Result<Date> {
        self.header.fixing_date_for(self.yoy_index.as_ref())
    }

    fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        Cpi::lagged_yoy_rate(
            self.yoy_index.as_ref(),
            self.header.coupon.accrual_end_date,
            eval_date,
            self.header.observation_lag,
            self.interpolation,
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
        self.yoy_index.as_ref()
    }
}

/// Capped and/or floored year-on-year inflation coupon
/// (C++ `CappedFlooredYoYInflationCoupon`).
#[derive(Debug)]
pub struct CappedFlooredYoYInflationCoupon {
    underlying: Arc<YoYInflationCoupon>,
    is_capped: bool,
    is_floored: bool,
    cap: Rate,
    floor: Rate,
}

impl CappedFlooredYoYInflationCoupon {
    /// Wrap an underlying [`YoYInflationCoupon`] with optional cap and/or floor.
    pub fn new(
        underlying: Arc<YoYInflationCoupon>,
        cap: Option<Rate>,
        floor: Option<Rate>,
    ) -> Result<Self> {
        if let (Some(c), Some(f)) = (cap, floor) {
            ql_require!(c >= f, "cap level ({c}) less than floor level ({f})");
        }
        let g = underlying.gearing();
        let (is_capped, cap_val, is_floored, floor_val) = if g > 0.0 {
            (
                cap.is_some(),
                cap.unwrap_or(0.0),
                floor.is_some(),
                floor.unwrap_or(0.0),
            )
        } else {
            (
                floor.is_some(),
                floor.unwrap_or(0.0),
                cap.is_some(),
                cap.unwrap_or(0.0),
            )
        };
        Ok(Self {
            underlying,
            is_capped,
            is_floored,
            cap: cap_val,
            floor: floor_val,
        })
    }

    /// Direct constructor creating the underlying [`YoYInflationCoupon`] internally.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors QuantLib C++ YoYInflationCoupon constructor"
    )]
    pub fn with_params(
        payment_date: Date,
        nominal: Real,
        start_date: Date,
        end_date: Date,
        fixing_days: Natural,
        yoy_index: Arc<YoYInflationIndex>,
        observation_lag: Period,
        interpolation: CpiInterpolationType,
        day_counter: DayCounter,
        gearing: Real,
        spread: Spread,
        cap: Option<Rate>,
        floor: Option<Rate>,
        ref_period_start: Date,
        ref_period_end: Date,
    ) -> Result<Self> {
        let underlying = Arc::new(YoYInflationCoupon::new(
            payment_date,
            nominal,
            start_date,
            end_date,
            fixing_days,
            yoy_index,
            observation_lag,
            interpolation,
            day_counter,
            gearing,
            spread,
            ref_period_start,
            ref_period_end,
        )?);
        Self::new(underlying, cap, floor)
    }

    /// Return the underlying [`YoYInflationCoupon`].
    pub fn underlying(&self) -> &Arc<YoYInflationCoupon> {
        &self.underlying
    }

    /// Whether a cap is active.
    pub fn is_capped(&self) -> bool {
        self.is_capped
    }

    /// Whether a floor is active.
    pub fn is_floored(&self) -> bool {
        self.is_floored
    }

    /// Return the cap strike (or `None` if uncapped).
    pub fn cap(&self) -> Option<Rate> {
        let g = self.gearing();
        if g > 0.0 && self.is_capped {
            Some(self.cap)
        } else if g < 0.0 && self.is_floored {
            Some(self.floor)
        } else {
            None
        }
    }

    /// Return the floor strike (or `None` if unfloored).
    pub fn floor(&self) -> Option<Rate> {
        let g = self.gearing();
        if g > 0.0 && self.is_floored {
            Some(self.floor)
        } else if g < 0.0 && self.is_capped {
            Some(self.cap)
        } else {
            None
        }
    }

    /// Return the gearing of the underlying coupon.
    pub fn gearing(&self) -> Real {
        self.underlying.gearing()
    }

    /// Return the spread of the underlying coupon.
    pub fn spread(&self) -> Spread {
        self.underlying.spread()
    }

    /// Effective cap strike passed to the pricer: `(cap - spread) / gearing`.
    pub fn effective_cap(&self) -> Rate {
        (self.cap - self.underlying.spread()) / self.underlying.gearing()
    }

    /// Effective floor strike passed to the pricer: `(floor - spread) / gearing`.
    pub fn effective_floor(&self) -> Rate {
        (self.floor - self.underlying.spread()) / self.underlying.gearing()
    }
}

impl CashFlow for CappedFlooredYoYInflationCoupon {
    fn date(&self) -> Date {
        self.underlying.date()
    }

    fn amount(&self, eval_date: Date) -> Result<Real> {
        Ok(self.rate(eval_date)? * self.accrual_period() * self.nominal())
    }

    fn ex_coupon_date(&self) -> Option<Date> {
        self.underlying.ex_coupon_date()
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

impl Coupon for CappedFlooredYoYInflationCoupon {
    fn nominal(&self) -> Real {
        self.underlying.nominal()
    }

    fn accrual_start_date(&self) -> Date {
        self.underlying.accrual_start_date()
    }

    fn accrual_end_date(&self) -> Date {
        self.underlying.accrual_end_date()
    }

    fn reference_period_start(&self) -> Date {
        self.underlying.reference_period_start()
    }

    fn reference_period_end(&self) -> Date {
        self.underlying.reference_period_end()
    }

    fn day_counter(&self) -> &DayCounter {
        self.underlying.day_counter()
    }

    fn rate(&self, eval_date: Date) -> Result<Rate> {
        let swaplet = self.underlying.rate(eval_date)?;
        if !self.is_capped && !self.is_floored {
            return Ok(swaplet);
        }
        let p = self
            .pricer()
            .ok_or_else(|| QlError::MissingData("YoYInflationCoupon pricer not set".into()))?;
        let floorlet = if self.is_floored {
            p.floorlet_rate(self.underlying.as_ref(), self.effective_floor(), eval_date)?
        } else {
            0.0
        };
        let caplet = if self.is_capped {
            p.caplet_rate(self.underlying.as_ref(), self.effective_cap(), eval_date)?
        } else {
            0.0
        };
        Ok(swaplet + floorlet - caplet)
    }

    fn accrued_amount(&self, d: Date, eval_date: Date) -> Result<Real> {
        if d <= self.accrual_start_date() || d > self.date() {
            return Ok(0.0);
        }
        if self.trading_ex_coupon(d) {
            let end = self.date();
            let period = self.day_counter().year_fraction_with_ref(
                d,
                end.max(d),
                Some(self.reference_period_start()),
                Some(self.reference_period_end()),
            );
            return Ok(-self.nominal() * self.rate(eval_date)? * period);
        }
        let accrual_end = d.min(self.accrual_end_date());
        let period = self.day_counter().year_fraction_with_ref(
            self.accrual_start_date(),
            accrual_end,
            Some(self.reference_period_start()),
            Some(self.reference_period_end()),
        );
        Ok(self.nominal() * self.rate(eval_date)? * period)
    }
}

impl InflationCoupon for CappedFlooredYoYInflationCoupon {
    fn observation_lag(&self) -> Period {
        self.underlying.observation_lag()
    }

    fn fixing_days(&self) -> Natural {
        self.underlying.fixing_days()
    }

    fn fixing_date(&self) -> Result<Date> {
        self.underlying.fixing_date()
    }

    fn index_fixing(&self, eval_date: Date) -> Result<Real> {
        self.underlying.index_fixing(eval_date)
    }

    fn set_pricer(&self, pricer: Option<Arc<dyn InflationCouponPricer>>) -> Result<()> {
        self.underlying.set_pricer(pricer)
    }

    fn pricer(&self) -> Option<Arc<dyn InflationCouponPricer>> {
        self.underlying.pricer()
    }

    fn inflation_index(&self) -> &dyn InflationIndex {
        self.underlying.inflation_index()
    }
}

/// Volatility model flavor for [`YoYInflationCouponPricer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum YoYInflationOptionModel {
    /// Standard Black-76 lognormal model.
    Black,
    /// Unit-displaced Black model (shifted by +1).
    UnitDisplacedBlack,
    /// Normal (Bachelier) model.
    Bachelier,
}

/// Base pricer for [`YoYInflationCoupon`] (C++ `YoYInflationCouponPricer`,
/// `BlackYoYInflationCouponPricer`, `UnitDisplacedBlackYoYInflationCouponPricer`,
/// and `BachelierYoYInflationCouponPricer`).
#[derive(Clone)]
pub struct YoYInflationCouponPricer {
    caplet_vol: Option<Arc<dyn YoYOptionletVolatilitySurface>>,
    nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
    model: YoYInflationOptionModel,
}

impl std::fmt::Debug for YoYInflationCouponPricer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYInflationCouponPricer")
            .field("model", &self.model)
            .finish_non_exhaustive()
    }
}

impl YoYInflationCouponPricer {
    /// Create a base [`YoYInflationCouponPricer`] with the specified option model.
    pub fn new(
        caplet_vol: Option<Arc<dyn YoYOptionletVolatilitySurface>>,
        nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
        model: YoYInflationOptionModel,
    ) -> Self {
        Self {
            caplet_vol,
            nominal_term_structure,
            model,
        }
    }

    /// Return the YoY optionlet volatility surface, if configured.
    pub fn caplet_volatility(&self) -> Option<&Arc<dyn YoYOptionletVolatilitySurface>> {
        self.caplet_vol.as_ref()
    }

    /// Return the nominal discount curve, if configured.
    pub fn nominal_term_structure(&self) -> Option<&Arc<dyn YieldTermStructure>> {
        self.nominal_term_structure.as_ref()
    }

    /// Return the option pricing model.
    pub fn model(&self) -> YoYInflationOptionModel {
        self.model
    }

    fn discount(&self, coupon: &YoYInflationCoupon) -> Result<Real> {
        let nom_ts = self.nominal_term_structure.as_ref().ok_or_else(|| {
            QlError::MissingData(
                "nominal term structure not set on YoYInflationCouponPricer".into(),
            )
        })?;
        let payment_date = coupon.date();
        if payment_date > nom_ts.reference_date() {
            nom_ts.discount(payment_date, false)
        } else {
            Ok(1.0)
        }
    }

    #[expect(
        clippy::unused_self,
        reason = "extensible hook matching C++ YoYInflationCouponPricer"
    )]
    fn adjusted_fixing_and_gearing(
        &self,
        coupon: &YoYInflationCoupon,
        eval_date: Date,
    ) -> Result<(Rate, Real, Real)> {
        let adjusted_fixing = coupon.index_fixing(eval_date)?;
        Ok((adjusted_fixing, coupon.gearing(), coupon.spread()))
    }

    fn optionlet_price_impl(
        &self,
        option_type: OptionType,
        eff_strike: Rate,
        coupon: &YoYInflationCoupon,
        eval_date: Date,
    ) -> Result<Real> {
        let gearing = coupon.gearing();
        let accrual_period = coupon.accrual_period();
        let discount = self.discount(coupon)?;

        let fixing_date = coupon.fixing_date()?;
        let forward = coupon.index_fixing(eval_date)?;

        let vol_surface = self.caplet_vol.as_ref().ok_or_else(|| {
            QlError::MissingData(
                "caplet volatility surface not set on YoYInflationCouponPricer".into(),
            )
        })?;
        let base_date = vol_surface.base_date()?;

        if fixing_date <= base_date {
            let intrinsic = match option_type {
                OptionType::Call => (forward - eff_strike).max(0.0),
                OptionType::Put => (eff_strike - forward).max(0.0),
            };
            return Ok(gearing * accrual_period * discount * intrinsic);
        }

        let total_var = vol_surface.total_variance(
            fixing_date,
            eff_strike,
            Period::new(0, TimeUnit::Days),
            false,
        )?;
        let std_dev = total_var.max(0.0).sqrt();

        let unscaled = match self.model {
            YoYInflationOptionModel::Black => {
                black_formula(option_type, eff_strike, forward, std_dev, 1.0, 0.0)?
            }
            YoYInflationOptionModel::UnitDisplacedBlack => black_formula(
                option_type,
                eff_strike + 1.0,
                forward + 1.0,
                std_dev,
                1.0,
                0.0,
            )?,
            YoYInflationOptionModel::Bachelier => {
                bachelier_black_formula(option_type, eff_strike, forward, std_dev, 1.0)?
            }
        };

        Ok(gearing * accrual_period * discount * unscaled)
    }

    fn optionlet_rate_impl(
        &self,
        option_type: OptionType,
        eff_strike: Rate,
        coupon: &YoYInflationCoupon,
        eval_date: Date,
    ) -> Result<Rate> {
        let accrual = coupon.accrual_period();
        ql_require!(accrual > QL_EPSILON, "zero accrual period");
        let discount = self.discount(coupon)?;
        ql_require!(discount > QL_EPSILON, "zero discount factor");
        Ok(
            self.optionlet_price_impl(option_type, eff_strike, coupon, eval_date)?
                / (accrual * discount),
        )
    }
}

impl InflationCouponPricer for YoYInflationCouponPricer {
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        let discount = self.discount(yoy)?;
        Ok(self.swaplet_rate(coupon, eval_date)? * yoy.accrual_period() * discount)
    }

    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        let (fixing, gearing, spread) = self.adjusted_fixing_and_gearing(yoy, eval_date)?;
        Ok(gearing * fixing + spread)
    }

    fn caplet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        self.optionlet_price_impl(OptionType::Call, effective_cap, yoy, eval_date)
    }

    fn caplet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        self.optionlet_rate_impl(OptionType::Call, effective_cap, yoy, eval_date)
    }

    fn floorlet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        self.optionlet_price_impl(OptionType::Put, effective_floor, yoy, eval_date)
    }

    fn floorlet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        let yoy = coupon
            .as_any()
            .downcast_ref::<YoYInflationCoupon>()
            .ok_or_else(|| QlError::InvalidArgument("expected YoYInflationCoupon".into()))?;
        self.optionlet_rate_impl(OptionType::Put, effective_floor, yoy, eval_date)
    }

    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        ql_require!(
            coupon.as_any().is::<YoYInflationCoupon>(),
            "YoYInflationCoupon expected"
        );
        Ok(())
    }
}

/// Black lognormal YoY inflation coupon pricer (C++ `BlackYoYInflationCouponPricer`).
#[derive(Debug, Clone)]
pub struct BlackYoYInflationCouponPricer(YoYInflationCouponPricer);

impl BlackYoYInflationCouponPricer {
    /// Create a new [`BlackYoYInflationCouponPricer`].
    pub fn new(
        caplet_vol: Option<Arc<dyn YoYOptionletVolatilitySurface>>,
        nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self(YoYInflationCouponPricer::new(
            caplet_vol,
            nominal_term_structure,
            YoYInflationOptionModel::Black,
        ))
    }
}

impl InflationCouponPricer for BlackYoYInflationCouponPricer {
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real> {
        self.0.swaplet_price(coupon, eval_date)
    }
    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate> {
        self.0.swaplet_rate(coupon, eval_date)
    }
    fn caplet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.caplet_price(coupon, effective_cap, eval_date)
    }
    fn caplet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.caplet_rate(coupon, effective_cap, eval_date)
    }
    fn floorlet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.floorlet_price(coupon, effective_floor, eval_date)
    }
    fn floorlet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.floorlet_rate(coupon, effective_floor, eval_date)
    }
    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        self.0.check_coupon(coupon)
    }
}

/// Unit-displaced Black YoY inflation coupon pricer
/// (C++ `UnitDisplacedBlackYoYInflationCouponPricer`).
#[derive(Debug, Clone)]
pub struct UnitDisplacedBlackYoYInflationCouponPricer(YoYInflationCouponPricer);

impl UnitDisplacedBlackYoYInflationCouponPricer {
    /// Create a new [`UnitDisplacedBlackYoYInflationCouponPricer`].
    pub fn new(
        caplet_vol: Option<Arc<dyn YoYOptionletVolatilitySurface>>,
        nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self(YoYInflationCouponPricer::new(
            caplet_vol,
            nominal_term_structure,
            YoYInflationOptionModel::UnitDisplacedBlack,
        ))
    }
}

impl InflationCouponPricer for UnitDisplacedBlackYoYInflationCouponPricer {
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real> {
        self.0.swaplet_price(coupon, eval_date)
    }
    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate> {
        self.0.swaplet_rate(coupon, eval_date)
    }
    fn caplet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.caplet_price(coupon, effective_cap, eval_date)
    }
    fn caplet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.caplet_rate(coupon, effective_cap, eval_date)
    }
    fn floorlet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.floorlet_price(coupon, effective_floor, eval_date)
    }
    fn floorlet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.floorlet_rate(coupon, effective_floor, eval_date)
    }
    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        self.0.check_coupon(coupon)
    }
}

/// Normal (Bachelier) YoY inflation coupon pricer
/// (C++ `BachelierYoYInflationCouponPricer`).
#[derive(Debug, Clone)]
pub struct BachelierYoYInflationCouponPricer(YoYInflationCouponPricer);

impl BachelierYoYInflationCouponPricer {
    /// Create a new [`BachelierYoYInflationCouponPricer`].
    pub fn new(
        caplet_vol: Option<Arc<dyn YoYOptionletVolatilitySurface>>,
        nominal_term_structure: Option<Arc<dyn YieldTermStructure>>,
    ) -> Self {
        Self(YoYInflationCouponPricer::new(
            caplet_vol,
            nominal_term_structure,
            YoYInflationOptionModel::Bachelier,
        ))
    }
}

impl InflationCouponPricer for BachelierYoYInflationCouponPricer {
    fn swaplet_price(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Real> {
        self.0.swaplet_price(coupon, eval_date)
    }
    fn swaplet_rate(&self, coupon: &dyn InflationCoupon, eval_date: Date) -> Result<Rate> {
        self.0.swaplet_rate(coupon, eval_date)
    }
    fn caplet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.caplet_price(coupon, effective_cap, eval_date)
    }
    fn caplet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_cap: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.caplet_rate(coupon, effective_cap, eval_date)
    }
    fn floorlet_price(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Real> {
        self.0.floorlet_price(coupon, effective_floor, eval_date)
    }
    fn floorlet_rate(
        &self,
        coupon: &dyn InflationCoupon,
        effective_floor: Rate,
        eval_date: Date,
    ) -> Result<Rate> {
        self.0.floorlet_rate(coupon, effective_floor, eval_date)
    }
    fn check_coupon(&self, coupon: &dyn InflationCoupon) -> Result<()> {
        self.0.check_coupon(coupon)
    }
}

/// Builder for a year-on-year inflation coupon leg (C++ `yoyInflationLeg`).
#[derive(Clone)]
pub struct YoYInflationLeg {
    schedule: Schedule,
    index: Arc<YoYInflationIndex>,
    observation_lag: Period,
    interpolation: CpiInterpolationType,
    notionals: Vec<Real>,
    payment_day_counter: DayCounter,
    payment_adjustment: BusinessDayConvention,
    payment_calendar: Calendar,
    fixing_days: Vec<Natural>,
    gearings: Vec<Real>,
    spreads: Vec<Spread>,
    caps: Vec<Option<Rate>>,
    floors: Vec<Option<Rate>>,
    pricer: Option<Arc<dyn InflationCouponPricer>>,
}

impl std::fmt::Debug for YoYInflationLeg {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("YoYInflationLeg")
            .field("observation_lag", &self.observation_lag)
            .field("interpolation", &self.interpolation)
            .field("notionals_len", &self.notionals.len())
            .finish_non_exhaustive()
    }
}

impl YoYInflationLeg {
    /// Start building a [`YoYInflationLeg`].
    pub fn new(
        schedule: Schedule,
        calendar: Calendar,
        index: Arc<YoYInflationIndex>,
        observation_lag: Period,
        interpolation: CpiInterpolationType,
    ) -> Self {
        Self {
            schedule,
            index,
            observation_lag,
            interpolation,
            notionals: Vec::new(),
            payment_day_counter: DayCounter::new(Actual365Fixed::new()),
            payment_adjustment: BusinessDayConvention::Following,
            payment_calendar: calendar,
            fixing_days: Vec::new(),
            gearings: Vec::new(),
            spreads: Vec::new(),
            caps: Vec::new(),
            floors: Vec::new(),
            pricer: None,
        }
    }

    /// Set a single notional.
    pub fn with_notional(mut self, notional: Real) -> Self {
        self.notionals = vec![notional];
        self
    }

    /// Set per-coupon notionals.
    pub fn with_notionals(mut self, notionals: Vec<Real>) -> Self {
        self.notionals = notionals;
        self
    }

    /// Set the payment day counter.
    pub fn with_payment_day_counter(mut self, dc: DayCounter) -> Self {
        self.payment_day_counter = dc;
        self
    }

    /// Set the payment business-day adjustment.
    pub fn with_payment_adjustment(mut self, bdc: BusinessDayConvention) -> Self {
        self.payment_adjustment = bdc;
        self
    }

    /// Set the payment calendar.
    pub fn with_payment_calendar(mut self, cal: Calendar) -> Self {
        self.payment_calendar = cal;
        self
    }

    /// Set constant fixing days.
    pub fn with_fixing_days(mut self, fixing_days: Natural) -> Self {
        self.fixing_days = vec![fixing_days];
        self
    }

    /// Set per-coupon fixing days.
    pub fn with_fixing_days_vec(mut self, fixing_days: Vec<Natural>) -> Self {
        self.fixing_days = fixing_days;
        self
    }

    /// Set constant gearing.
    pub fn with_gearing(mut self, gearing: Real) -> Self {
        self.gearings = vec![gearing];
        self
    }

    /// Set per-coupon gearings.
    pub fn with_gearings(mut self, gearings: Vec<Real>) -> Self {
        self.gearings = gearings;
        self
    }

    /// Set constant spread.
    pub fn with_spread(mut self, spread: Spread) -> Self {
        self.spreads = vec![spread];
        self
    }

    /// Set per-coupon spreads.
    pub fn with_spreads(mut self, spreads: Vec<Spread>) -> Self {
        self.spreads = spreads;
        self
    }

    /// Set constant cap.
    pub fn with_cap(mut self, cap: Rate) -> Self {
        self.caps = vec![Some(cap)];
        self
    }

    /// Set per-coupon caps.
    pub fn with_caps(mut self, caps: Vec<Option<Rate>>) -> Self {
        self.caps = caps;
        self
    }

    /// Set constant floor.
    pub fn with_floor(mut self, floor: Rate) -> Self {
        self.floors = vec![Some(floor)];
        self
    }

    /// Set per-coupon floors.
    pub fn with_floors(mut self, floors: Vec<Option<Rate>>) -> Self {
        self.floors = floors;
        self
    }

    /// Attach a default pricer to every generated coupon.
    pub fn with_pricer(mut self, pricer: Arc<dyn InflationCouponPricer>) -> Self {
        self.pricer = Some(pricer);
        self
    }

    /// Build the [`Leg`].
    pub fn build(self) -> Result<Leg> {
        let n = self.schedule.len().saturating_sub(1);
        ql_require!(n > 0, "schedule must contain at least 2 dates");
        ql_require!(!self.notionals.is_empty(), "no notionals given");
        ql_require!(
            self.notionals.len() <= n,
            "more notionals ({}) than coupons ({n})",
            self.notionals.len()
        );

        let cal = self.payment_calendar;
        let has_options =
            self.caps.iter().any(Option::is_some) || self.floors.iter().any(Option::is_some);
        let default_pricer = self
            .pricer
            .clone()
            .unwrap_or_else(|| Arc::new(BlackYoYInflationCouponPricer::new(None, None)));

        let mut leg: Leg = Vec::with_capacity(n);
        for i in 0..n {
            let start = self.schedule.date(i)?;
            let end = self.schedule.date(i + 1)?;
            let payment_date = cal.adjust(end, self.payment_adjustment);
            let nominal = vec_get(&self.notionals, i, 0.0);
            let fixing_days = vec_get(&self.fixing_days, i, 0);
            let gearing = vec_get(&self.gearings, i, 1.0);
            let spread = vec_get(&self.spreads, i, 0.0);
            let cap = vec_get_opt(&self.caps, i);
            let floor = vec_get_opt(&self.floors, i);

            if has_options && (cap.is_some() || floor.is_some()) {
                let c = CappedFlooredYoYInflationCoupon::with_params(
                    payment_date,
                    nominal,
                    start,
                    end,
                    fixing_days,
                    Arc::clone(&self.index),
                    self.observation_lag,
                    self.interpolation,
                    self.payment_day_counter.clone(),
                    gearing,
                    spread,
                    cap,
                    floor,
                    start,
                    end,
                )?;
                c.set_pricer(Some(Arc::clone(&default_pricer)))?;
                leg.push(Arc::new(c));
            } else {
                let c = YoYInflationCoupon::new(
                    payment_date,
                    nominal,
                    start,
                    end,
                    fixing_days,
                    Arc::clone(&self.index),
                    self.observation_lag,
                    self.interpolation,
                    self.payment_day_counter.clone(),
                    gearing,
                    spread,
                    start,
                    end,
                )?;
                c.set_pricer(Some(Arc::clone(&default_pricer)))?;
                leg.push(Arc::new(c));
            }
        }
        Ok(leg)
    }
}
